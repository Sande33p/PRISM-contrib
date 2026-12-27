#!/usr/bin/env python3
"""Offline scorer for the U2 BF16 first-step screen (protocol v2.1).

A pure function of retained evidence: ``result.json``, its hashed sidecars and,
from the CLI, the finalization receipt and the independently identified admission
record. From the CLI a pass also needs the receipt the driver confirmed: its
in-progress marker gone and its times consistent with ``result.json``. It cannot
award acceptance. Its best status is a PASS-screen candidate pending independent
review; evidence that is not from the admitted XPU runtime is labelled synthetic
whatever its numbers say.

Per case, with BF16 logits and FP64 confidences compared in FP64:
S = max|O0-O1|, H = max|P0-P1|, G = max over P0-O0, P0-O1, P1-O0, P1-O1, and
T = min(2*max(S, floor), 2*B). Gates are G <= T and H <= T; calibration is valid
only if S <= 2B.

Verdicts follow v2.1. Absent evidence is UNRESOLVED, never FAIL. An observed
identity, structural, nonfinite, G or H violation is FAIL-screen even when other
evidence is incomplete, provided every file the finding rests on verified against
the manifest. A G or H violation above 2B holds whatever S is; one at or below 2B
needs T, so it also rests on the O0 and O1 values that set S. A finding that rests
on unverified bytes is reported but cannot fail the screen; integrity problems are
reported separately and block a pass.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from src.backends.u2_checkpoint import SOURCE_REVISION, safe_path, sha256
from src.backends.u2_preflight import SOURCE_HASHES
from src.backends.u2_text_renderer import EXPECTED_SPECIAL_TOKEN_IDS, RENDERER_REVISION
from tools.parity import u2_text as v1
from torch import Tensor

PROTOCOL = {"id": "u2-bf16-first-step-screen", "version": "v2.1"}
PROTOCOL_DOCUMENT_REVISION = "0c0c0960-ae5f-42ea-af3b-342e910ce9ea"
PROTOCOL_BODY_SHA256 = "d965ad6bc41dc36028e4a947400993c60834797af843addad3e382e2cdacebd4"
CASES = ("short_final_block", "empty_user")
LABELS = ("O0", "P0", "P1", "O1")
PATH_SEQUENCE = (("O0", "oracle", 0), ("P0", "prism", 0), ("P1", "prism", 1), ("O1", "oracle", 1))
SEQUENCE = tuple(f"{case}-{suffix}" for case in CASES for suffix, _, _ in PATH_SEQUENCE)
FAIL = "FAIL-screen"
UNRESOLVED = "UNRESOLVED"
PASS_PENDING = "PASS-screen-pending-independent-review"
SYNTHETIC = "SYNTHETIC-QUALIFICATION-ONLY"
MEASURED_RUNTIME_ID = "strict-local-u2-v1"
SYNTHETIC_RUNTIME_ID = "synthetic-v2-screen"
MEASURED_EVIDENCE_LEVEL = "measured"
SYNTHETIC_EVIDENCE_LEVEL = "synthetic-qualification"
V1_EVALUATOR_SHA256 = "74366e7678bbefa3d6b7ffd54b76478759e76f6bed07140cee9a8cd961ec691e"
VOCAB = 157184
MASK = 156895
EOA = 157166
SEED = 1729
QUANTITIES = ("logits", "confidence")
FLOORS = {"logits": 0.02, "confidence": 0.002}
CAP_MULTIPLE = 2.0
# B: archived Phase B call-0 oracle rep0-vs-rep1 maxima (result.json sha256 407dcd50...).
CALIBRATION = {
    "short_final_block": {"logits": 0.75, "confidence": 0.03577305730309277},
    "empty_user": {"logits": 0.2265625, "confidence": 0.017387685135133252},
}
SETTINGS = {
    "short_final_block": {
        "block_size": 4,
        "steps_per_block": 3,
        "max_new_tokens": 7,
        "max_model_calls": 32,
        "seed": SEED,
    },
    "empty_user": {
        "block_size": 2,
        "steps_per_block": 4,
        "max_new_tokens": 3,
        "max_model_calls": 32,
        "seed": SEED,
    },
}
SAMPLER = {"temperature": 0.0, "cfg_scale": 0.0, "remasking": "low_confidence"}
# The fixture's checkpoint block (sha256 103aeddaf...), under the result's identity names.
CHECKPOINT = {
    "checkpoint_repository": "internlm/InternLumina-U2",
    "checkpoint_revision": "8e3d57f3cb190323334752952a622bb5b97086c1",
    "checkpoint_variant": "nvidia",
    "checkpoint_asset_manifest_sha256": (
        "55e8b7538fbf3c7d88aa77a229a53dcf7eb6b3dde9287cfd39491349c6e78aad"
    ),
}
# Operational addendum: seconds after the job-start origin. The watchdog and walltime
# entries are enforced outside the driver by the launch template.
SCHEDULE = {
    "setup_complete_by_s": 2100,
    "stop_admitting_forwards_at_s": 2700,
    "final_verification_start_by_s": 3060,
    "finalize_by_s": 3300,
    "watchdog_sigterm_at_s": 3420,
    "watchdog_sigkill_at_s": 3480,
    "pbs_walltime_s": 3600,
}
# v1 BF16 tolerances: reported as diagnostics only, never gates.
V1_TOLERANCES = {
    "logits": {"atol": 0.02, "rtol": 0.02},
    "confidence": {"atol": 0.002, "rtol": 0.02},
}
# |actual - FP64 softmax| allowed for a recorded diagnostic recomputed from logits.
RECOMPUTE_ATOL = 1e-10
REQUIRED_IDENTITY_FIELDS = (
    "prism_commit",
    "prism_tree",
    "prism_tree_clean",
    "oracle_revision",
    "oracle_six_file_manifest",
    "oracle_imported_code_manifest",
    "oracle_instrumentation_diff_and_review",
    "checkpoint_repository",
    "checkpoint_revision",
    "checkpoint_variant",
    "checkpoint_shard_sha256s",
    "checkpoint_index_sha256",
    "checkpoint_config_sha256",
    "checkpoint_bundled_code_sha256s",
    "strict_load_key_shape_dtype_report",
    "loaded_model_binding_provenance",
    "tokenizer_digest",
    "tokenizer_artifact_sha256s",
    "tokenizer_binding_provenance",
    "tokenizer_mutation_check",
    "special_token_ids",
    "renderer_revision",
    "acceptance_sha256",
    "acceptance_document_revision",
)
V2_IDENTITY_FIELDS = (
    "protocol_document_revision",
    "protocol_body_sha256",
    "operational_addendum_revision",
    "operational_addendum_sha256",
    "checkpoint_asset_manifest_sha256",
    "v2_observer_sha256",
    "v2_scorer_sha256",
    "v1_evaluator_sha256",
)
REQUIRED_RUNTIME_FIELDS = (
    "python_version",
    "package_versions",
    "device_type",
    "device_index",
    "device_identity",
    "dtype",
    "modules_in_order",
    "attention_backend",
    "deterministic_settings",
    "seed_and_rng_state_hashes",
    "platform",
    "authorized_job_id",
    "execution_allocation",
)
# The private run context the launch packet admits; the driver refuses without it.
ADMISSION_FIELDS = (
    "prism_commit",
    "prism_tree",
    "acceptance_document_revision",
    "oracle_instrumentation_diff_and_review",
    "modules_in_order",
    "authorized_job_id",
    "execution_allocation",
    "imported_source_manifest",
    "imported_source_manifest_sha256",
    "protocol_document_revision",
    "protocol_body_sha256",
    "operational_addendum_revision",
    "operational_addendum_sha256",
    "v2_observer_sha256",
    "v2_scorer_sha256",
)
# Identities that must equal the admission record's value.
ADMITTED_IDENTITIES = (
    "prism_commit",
    "prism_tree",
    "acceptance_document_revision",
    "oracle_instrumentation_diff_and_review",
    "protocol_document_revision",
    "protocol_body_sha256",
    "operational_addendum_revision",
    "operational_addendum_sha256",
    "v2_observer_sha256",
    "v2_scorer_sha256",
)
ADMITTED_RUNTIME = ("authorized_job_id", "execution_allocation", "modules_in_order")
# Written by the driver for every result; an absent field is missing evidence.
RESULT_FIELDS = (
    "protocol",
    "evidence_level",
    "failure_reasons",
    "driver_failure",
    "identities",
    "runtime",
    "schedule",
    "stage_times",
    "session",
    "session_boundary_verification",
    "termination",
    "artifacts",
    "run_context",
    "allocation_observation",
)
CAPTURE_FIELDS = (
    "label",
    "sequence_index",
    "case_id",
    "path",
    "repetition",
    "request",
    "calls",
    "identity_at_start",
    "rng",
    "context_before",
    "probe_complete",
    "stop",
    "instrumentation_error",
    "refusals",
    "binding_checks_without_forward",
    "context_after",
    "context_restored",
    "observed_usage",
    "first_step_complete",
)
# v1 finish_step records these together after the first step, post_selection_ids last.
STEP_FIELDS = ("transfer_quota", "selected_absolute_indices", "candidate_ids", "post_selection_ids")
SIDECAR_FIELDS = ("relative_path", "shape", "dtype", "byte_order", "size_bytes", "sha256")
TENSOR_DTYPES = ("torch.bfloat16", "torch.float64", "torch.float32", "torch.bool", "torch.int64")
SEMANTIC_FIELDS = (
    "call_index",
    "block_index",
    "step_index",
    "sequence_length",
    "code_start",
    "input_ids",
    "type_ids",
    "turn_ids",
    "block_ids",
    "is_clean",
    "position_ids",
    "infer_mmu",
)
GLOBAL_HOOK_REGISTRIES = (
    "_global_forward_pre_hooks",
    "_global_forward_hooks",
    "_global_forward_hooks_always_called",
    "_global_forward_hooks_with_kwargs",
    "_global_backward_pre_hooks",
    "_global_backward_hooks",
    "_global_buffer_registration_hooks",
    "_global_module_registration_hooks",
    "_global_parameter_registration_hooks",
)
ALLOCATOR_STATS = (
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
)
REQUIRED_STAGES = (
    "admitted",
    "load_start",
    "load_end",
    "pre_session_full_verification_start",
    "pre_session_full_verification_end",
    "post_session_full_verification_start",
    "post_session_full_verification_end",
    "finalize_start",
)
MANIFEST = "artifact-manifest.json"
RECEIPT = "finalization-receipt.json"
# Created when finalization starts; the driver removes it only after the receipt it
# wrote has passed the completion check (see the driver's finalize).
FINALIZING = "finalization-in-progress"
RECEIPT_FIELDS = (
    "schema_version",
    "result_sha256",
    "manifest_sha256",
    "finalize_start_s",
    "scored_s",
    "evidence_written_s",
    "finalize_by_s",
    "termination",
    "complete_within_deadline",
    "withdrawn",
)
ACCEPTANCE_NOTE = "independent Evaluation review required; this scorer cannot award acceptance"
DRIVER_PENDING_NOTE = "independent Evaluation acceptance pending"

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


def _same(a: Any, b: Any) -> bool:
    """Exact JSON equality: True is not 1 and 1.0 is not 1; tuples equal lists."""
    return _canonical(a) == _canonical(b)


def _conflicts(a: Any, b: Any, path: str = "") -> list[str]:
    """Fields recorded in both records with different values; absent fields are skipped.

    Copies and cross-execution comparisons use this, so a field one record lacks is
    reported as missing by that record's own check and never as a difference.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        found: list[str] = []
        for key in sorted(set(a) & set(b), key=str):
            if a[key] is not None and b[key] is not None:
                found += _conflicts(a[key], b[key], f"{path}.{key}" if path else str(key))
        return found
    return [] if _same(a, b) else [path or "value"]


def _copy_differences(copy: Any, record: Any, path: str = "") -> tuple[list[str], list[str]]:
    """A verbatim copy against its record: (fields that differ, fields it lacks).

    New in revision 4. Nested records recurse. A field only the copy has, or a value
    where the record has null, differs. A field the copy lacks, or leaves null where
    the record has a value, is lacking: missing evidence, never a match.
    """
    if isinstance(copy, dict) and isinstance(record, dict):
        differs: list[str] = []
        lacking: list[str] = []
        for key in sorted(set(copy) | set(record), key=str):
            name = f"{path}.{key}" if path else str(key)
            if key not in record:
                differs.append(name)
            elif key not in copy:
                lacking.append(name)
            else:
                more, less = _copy_differences(copy[key], record[key], name)
                differs += more
                lacking += less
        return differs, lacking
    if copy is None and record is not None:
        return [], [path or "value"]
    return ([] if _same(copy, record) else [path or "value"]), []


def _brief(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 120 else f"{text[:117]}..."


def _dig(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_hex(value: Any, digits: int) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{digits}}}", value) is not None


def _is_sha256(value: Any) -> bool:
    return _is_hex(value, 64)


def _is_commit(value: Any) -> bool:
    return _is_hex(value, 40)


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("sha256:") and _is_sha256(value[7:])


def _is_uuid(value: Any) -> bool:
    return isinstance(value, str) and _UUID.fullmatch(value) is not None


def _is_ints(value: Any) -> bool:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _is_floats(value: Any) -> bool:
    return isinstance(value, list) and all(type(item) is float for item in value)


def _is_integral(value: Any) -> bool:
    """Nested lists with integer or boolean leaves, as v1 records tensors."""
    if isinstance(value, list):
        return all(_is_integral(item) for item in value)
    return type(value) in (int, bool)


def _is_texts(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_text(item) for item in value)


def _is_record(value: Any) -> bool:
    return isinstance(value, dict) and bool(value)


def _is_record_or_text(value: Any) -> bool:
    return _is_record(value) or _is_text(value)


def _is_hash_map(value: Any) -> bool:
    return _is_record(value) and all(_is_text(k) and _is_sha256(v) for k, v in value.items())


def _is_unavailable(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("unavailable")


def _is_stat(value: Any) -> bool:
    return _is_count(value) or _is_unavailable(value)


def _is_ties(value: Any) -> bool:
    return isinstance(value, list) and all(_is_ints(item) and bool(item) for item in value)


def _is_code_manifest(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, dict)
            and _is_text(item.get("path"))
            and _is_sha256(item.get("sha256"))
            and _is_count(item.get("bytes"))
            for item in value
        )
    )


def _equals(expected: Any) -> Callable[[Any], bool]:
    return lambda value: _same(value, expected)


LAYOUT_SPEC: dict[str, Any] = {
    "shape": _is_ints,
    "dtype": _is_text,
    "device": _is_text,
    "layout": _is_text,
    "stride": _is_ints,
    "storage_offset": _is_count,
    "is_contiguous": _is_bool,
    "is_inference": _is_bool,
    "requires_grad": _is_bool,
    "is_view": _is_bool,
    "storage_nbytes": _is_stat,
}
CONTEXT_SPEC: dict[str, Any] = {
    "tracer_active": _is_bool,
    "grad_enabled": _is_bool,
    "inference_mode_enabled": _is_bool,
    "deterministic_algorithms": _is_bool,
    "float32_matmul_precision": _is_text,
}
AUTOCAST_SPECS: tuple[dict[str, Any], ...] = (
    {"device_type": _is_text, "enabled": _is_bool, "dtype": _is_text},
    {"device_type": _is_text, "unavailable": _is_text},
)
# The autocast mode v2.1 requires observed (revision 5). The ``unavailable`` form the
# driver writes when the query raises is a diagnostic: the mode is missing evidence,
# and the reason is never compared as a mode.
AUTOCAST_MODE = ("device_type", "enabled", "dtype")
ALLOCATOR_SPECS: tuple[dict[str, Any], ...] = (
    {"unavailable": _is_text},
    dict.fromkeys(ALLOCATOR_STATS, _is_stat),
)
INPUT_LAYOUTS = ("input_ids", "type_position_ids", "attention_mask", "is_clean", "position_ids")
CALL_SPEC: dict[str, Any] = {
    "call_index": _is_count,
    "block_index": _is_count,
    "step_index": _is_count,
    "start_observed": _is_bool,
    "return_observed": _is_bool,
    "admitted_at_s": _is_number,
    "sequence_length": _is_positive,
    "processed_positions_on_return": _is_count,
    "code_start": _is_count,
    "input_ids": _is_integral,
    "type_ids": _is_integral,
    "turn_ids": _is_integral,
    "block_ids": _is_integral,
    "is_clean": _is_integral,
    "position_ids": _is_integral,
    "infer_mmu": _is_bool,
    "binding_checks": dict.fromkeys(("before", "after", "output_identity"), _is_text),
    "model_entry": CONTEXT_SPEC,
    "global_module_hooks": dict.fromkeys(GLOBAL_HOOK_REGISTRIES, _is_count),
    "attention_backend": {
        "effective_hf_attn_implementation": _is_text,
        "kernel_selection": _is_text,
    },
    "input_layouts": {
        **dict.fromkeys(INPUT_LAYOUTS, LAYOUT_SPEC),
        "infer_mmu": {"python_type": _equals("bool"), "value": _is_bool},
    },
    "output_layout": LAYOUT_SPEC,
    "timing": {
        "sync_before": _is_text,
        "sync_after": _is_text,
        "synchronized_forward_ns": _is_positive,
    },
    "selection_observation": _equals("actual sampler locals"),
    "first_step_observation": _equals("actual sampler locals at the step boundary"),
    "diagnostic_candidate_ids": _is_ints,
    "diagnostic_candidate_confidence": _is_floats,
    "argmax_ties": _is_ties,
    "near_tie_margins": {"argmax": _is_floats},
    "selection_boundary_ties": _is_ints,
    "confidence_layouts": {"candidate": LAYOUT_SPEC, "selection": LAYOUT_SPEC},
}
USAGE_SPEC = dict.fromkeys(
    ("forward_starts", "forward_returns", "processed_positions", "second_invocation_attempts"),
    _is_count,
)
# The six fields of a RuntimeIdentity: the bound identity at the start of an execution
# and the identity its PRISM control receipt reports (new in revision 4).
RUNTIME_IDENTITY_SPEC: dict[str, Any] = {
    "runtime_id": _is_text,
    "source_revision": _is_text,
    "tokenizer_digest": _is_digest,
    "vocab_size": _is_positive,
    "eoa_token_id": _is_count,
    "mask_token_id": _is_count,
}
SIDECARS = {
    "attention_mask": "mask",
    "raw_logits": "logits",
    "candidate_confidence_fp64": "candidate-confidence",
    "selection_confidence_fp64": "selection-confidence",
}
FROZEN_IDENTITIES: dict[str, Any] = {
    "oracle_revision": SOURCE_REVISION,
    "oracle_six_file_manifest": dict(SOURCE_HASHES),
    "acceptance_sha256": v1.ACCEPTANCE_SHA256,
    "v1_evaluator_sha256": V1_EVALUATOR_SHA256,
    "protocol_document_revision": PROTOCOL_DOCUMENT_REVISION,
    "protocol_body_sha256": PROTOCOL_BODY_SHA256,
    "special_token_ids": dict(EXPECTED_SPECIAL_TOKEN_IDS),
    "renderer_revision": RENDERER_REVISION,
    **CHECKPOINT,
}
IDENTITY_FORMATS: dict[str, Callable[[Any], bool]] = {
    "prism_commit": _is_commit,
    "prism_tree": _is_commit,
    "prism_tree_clean": _is_bool,
    "oracle_imported_code_manifest": _is_code_manifest,
    "oracle_instrumentation_diff_and_review": _is_record_or_text,
    "checkpoint_shard_sha256s": _is_hash_map,
    "checkpoint_index_sha256": _is_sha256,
    "checkpoint_config_sha256": _is_sha256,
    "checkpoint_bundled_code_sha256s": _is_hash_map,
    "strict_load_key_shape_dtype_report": _is_record,
    "loaded_model_binding_provenance": _is_record,
    "tokenizer_digest": _is_digest,
    "tokenizer_artifact_sha256s": _is_hash_map,
    "tokenizer_binding_provenance": _is_record,
    "tokenizer_mutation_check": _is_text,
    "acceptance_document_revision": _is_uuid,
    "operational_addendum_revision": _is_uuid,
    "operational_addendum_sha256": _is_sha256,
    "v2_observer_sha256": _is_sha256,
    "v2_scorer_sha256": _is_sha256,
}
RUNTIME_FORMATS: dict[str, Any] = {
    "python_version": _is_text,
    "platform": _is_text,
    "package_versions": dict.fromkeys(("torch", "transformers", "safetensors", "numpy"), _is_text),
    "device_type": _is_text,
    "device_index": _is_count,
    "device_identity": _is_text,
    "dtype": _is_text,
    "modules_in_order": _is_texts,
    "authorized_job_id": _is_text,
    "execution_allocation": _is_record,
}


class Findings:
    """Failures with the evidence files they rest on, missing evidence and integrity."""

    def __init__(self) -> None:
        self.fail: list[tuple[str, frozenset[str]]] = []
        self.missing: list[str] = []
        self.integrity: list[str] = []

    def failed(self, message: str, *files: str) -> None:
        self.fail.append((message, frozenset(("result.json", *files))))

    def absent(self, message: str) -> None:
        self.missing.append(message)

    def note(self, failing: bool, message: str, *files: str) -> None:
        if failing:
            self.failed(message, *files)
        else:
            self.absent(message)

    def exact(self, what: str, observed: Any, expected: Any, *files: str) -> bool:
        """Absent is missing; a recorded value other than the frozen one is FAIL.

        A frozen record is compared field by field: an absent field is missing and a
        field outside the frozen record is FAIL.
        """
        if observed is None:
            self.absent(f"{what} not recorded")
            return False
        if isinstance(expected, dict) and isinstance(observed, dict):
            ok = True
            extra = sorted(map(str, set(observed) - set(expected)))
            if extra:
                self.failed(f"{what} has fields outside the frozen record: {extra}", *files)
                ok = False
            for key, value in expected.items():
                ok = self.exact(f"{what}.{key}", observed.get(key), value, *files) and ok
            return ok
        if not _same(observed, expected):
            self.failed(f"{what} is {_brief(observed)}; expected {_brief(expected)}", *files)
            return False
        return True

    def valid(self, what: str, value: Any, rule: Callable[[Any], bool]) -> bool:
        if value is None:
            self.absent(f"{what} not recorded")
            return False
        if not rule(value):
            self.failed(f"{what} is malformed: {_brief(value)}")
            return False
        return True

    def fields(self, what: str, record: Any, spec: dict[str, Any]) -> bool:
        """Every field of ``spec`` present and well formed; nested specs recurse."""
        if record is None:
            self.absent(f"{what} not recorded")
            return False
        if not isinstance(record, dict):
            self.failed(f"{what} is not a record: {_brief(record)}")
            return False
        ok = True
        for key, rule in spec.items():
            name = f"{what}.{key}"
            if isinstance(rule, dict):
                ok = self.fields(name, record.get(key), rule) and ok
            else:
                ok = self.valid(name, record.get(key), rule) and ok
        return ok

    def choice(self, what: str, record: Any, specs: tuple[dict[str, Any], ...]) -> bool:
        """A record checked against the first alternative whose fields are all present."""
        if record is None:
            self.absent(f"{what} not recorded")
            return False
        if not isinstance(record, dict):
            self.failed(f"{what} is not a record: {_brief(record)}")
            return False
        for spec in specs:
            if all(record.get(key) is not None for key in spec):
                return self.fields(what, record, spec)
        self.absent(f"{what} incomplete: needs one of {[sorted(spec) for spec in specs]}")
        return False


_INTEGRITY_KINDS = (
    "manifest integrity mismatch: ",
    "manifest file unreadable: ",
    "artifact record mismatch: ",
    "artifact list mismatch: ",
    "finalization receipt mismatch: ",
    "unlisted file: ",
)


def integrity_file(problem: str) -> str:
    """The evidence file an integrity problem concerns; '*' when it is not one file."""
    for kind in _INTEGRITY_KINDS:
        if problem.startswith(kind):
            name = problem[len(kind) :].split(":", 1)[0].strip()
            return "*" if not name or name == MANIFEST else name
    return "*"


def fail_evidence(
    fail: list[tuple[str, frozenset[str]]], integrity: list[str]
) -> list[dict[str, Any]]:
    """Each failure finding, the files it rests on and whether all of them verified.

    New in revision 4: the report keeps this beside its lists of finding texts.
    """
    unverified = {integrity_file(problem) for problem in integrity}
    return [
        {
            "finding": message,
            "files": sorted(files),
            "verified": not ("*" in unverified or bool(files & unverified)),
        }
        for message, files in fail
    ]


def split(
    fail: list[tuple[str, frozenset[str]]], integrity: list[str]
) -> tuple[list[str], list[str]]:
    """Failure findings whose files all verified, and those resting on unverified bytes."""
    supported: list[str] = []
    unsupported: list[str] = []
    for item in fail_evidence(fail, integrity):
        (supported if item["verified"] else unsupported).append(item["finding"])
    return supported, unsupported


def verdict(findings: Findings) -> tuple[str, list[str], list[str]]:
    """FAIL needs a finding whose files all verified; otherwise UNRESOLVED or a pass."""
    supported, unsupported = split(findings.fail, findings.integrity)
    if supported:
        return FAIL, supported, unsupported
    if findings.missing or unsupported or findings.integrity:
        return UNRESOLVED, supported, unsupported
    return PASS_PENDING, supported, unsupported


class Evidence:
    """The retained files result.json references, checked against its artifact list."""

    def __init__(self, root: Path, result: dict[str, Any], findings: Findings) -> None:
        self.root, self.findings = root, findings
        self.artifacts: dict[str, dict[str, Any]] = {}
        listed = result.get("artifacts")
        for item in listed if isinstance(listed, list) else []:
            if isinstance(item, dict) and isinstance(item.get("relative_path"), str):
                self.artifacts[item["relative_path"]] = item

    def tensor(
        self,
        label: str,
        call: dict[str, Any],
        key: str,
        expected: tuple[str, list[int]] | None,
        what: str,
    ) -> Tensor | None:
        """One sidecar: its record, name, dtype/shape, artifact listing and bytes."""
        f = self.findings
        name = f"{label}-0-{SIDECARS[key]}.bin"
        record = call.get(key)
        if record is None:
            f.absent(f"{what} not recorded")
            return None
        if not isinstance(record, dict):
            f.failed(f"{what} record is malformed: {_brief(record)}")
            return None
        absent = [field for field in SIDECAR_FIELDS if record.get(field) is None]
        if absent:
            f.absent(f"{what} record fields not recorded: {absent}")
            return None
        if record["relative_path"] != name:
            f.failed(f"{what} is stored as {record['relative_path']!r}, not {name!r}")
            return None
        dtype, shape = record["dtype"], record["shape"]
        if dtype not in TENSOR_DTYPES or not _is_ints(shape):
            f.failed(f"{what} has unsupported dtype/shape {_brief(dtype)} {_brief(shape)}")
            return None
        if expected is not None and (dtype, shape) != expected:
            f.failed(f"{what} is {dtype} {shape}; expected {expected[0]} {expected[1]}")
            return None
        listed = self.artifacts.get(name)
        if listed is None:
            f.absent(f"{what} file {name} is not in the hashed artifact list")
            return None
        if (listed.get("size_bytes"), listed.get("sha256")) != (
            record["size_bytes"],
            record["sha256"],
        ):
            f.integrity.append(f"artifact record mismatch: {name}")
            return None
        try:
            return v1.read_tensor(self.root, record)
        except Exception as exc:
            f.absent(f"{what} unreadable: {type(exc).__name__}: {exc}")
            return None


def sidecar(label: str, key: str) -> str:
    return f"{label}-0-{SIDECARS[key]}.bin"


@functools.cache
def own_sha256() -> str:
    return sha256(Path(__file__).resolve().read_bytes())


def first_step_quota(case_id: str) -> tuple[int, int]:
    """Current-block rows and the call-0 reveal quota under the frozen schedule."""
    settings = SETTINGS[case_id]
    rows = min(settings["block_size"], settings["max_new_tokens"])
    steps = settings["steps_per_block"]
    return rows, rows // steps + int(rows % steps > 0)


def threshold(s: float, floor: float, bound: float) -> float:
    """T = min(2*max(S, floor), 2*B)."""
    return min(CAP_MULTIPLE * max(s, floor), CAP_MULTIPLE * bound)


def max_abs(minuend: Tensor, subtrahend: Tensor) -> dict[str, Any]:
    """Largest |a-b| in FP64 with its first row-major location and the scalar count."""
    a = minuend.to(torch.float64).reshape(-1)
    b = subtrahend.to(torch.float64).reshape(-1)
    diff = (a - b).abs()
    index = int(torch.argmax(diff))
    location, rest = [], index
    for size in reversed(minuend.shape):
        location.append(rest % size)
        rest //= size
    return {
        "max_abs": float(diff[index]),
        "location": location[::-1],
        "scalar_count": int(diff.numel()),
        "minuend_value": float(a[index]),
        "subtrahend_value": float(b[index]),
    }


def gate(case_id: str, quantity: str, values: dict[str, Tensor]) -> dict[str, Any]:
    """S, H, G and T with every pair's maximum; values maps O0/P0/P1/O1 to tensors."""
    floor, bound = FLOORS[quantity], CALIBRATION[case_id][quantity]
    cap = CAP_MULTIPLE * bound
    names = {"S": ("O0", "O1"), "H": ("P0", "P1")}
    names.update({f"G:{p}-{o}": (p, o) for p in ("P0", "P1") for o in ("O0", "O1")})
    pairs = {
        name: max_abs(values[a], values[b])
        for name, (a, b) in names.items()
        if a in values and b in values
    }
    s = pairs["S"]["max_abs"] if "S" in pairs else None
    limit = cap if s is None else threshold(s, floor, bound)
    scale = None if s is None else max(s, floor)
    record: dict[str, Any] = {
        "floor": floor,
        "B": bound,
        "cap_2B": cap,
        "S": s,
        "T": None if s is None else limit,
        "limit_applied": limit,
        "limit_kind": "cap 2B (S unavailable)" if s is None else "T",
        "calibration_valid": None if s is None else s <= cap,
        "H": pairs["H"]["max_abs"] if "H" in pairs else None,
        "G": max((v["max_abs"] for k, v in pairs.items() if k.startswith("G:")), default=None),
        "pairs": pairs,
        "violations": [],
        "missing": [f"{quantity} pair {name} unavailable" for name in names if name not in pairs],
    }
    for name, pair in pairs.items():
        if scale is not None:
            pair["ratio_to_max_S_floor"] = pair["max_abs"] / scale
        if name != "S" and pair["max_abs"] > limit:
            # Above 2B a violation holds whatever S is. At or below it the violation
            # needs T, so it rests on the O0 and O1 values that set S as well.
            by_cap = pair["max_abs"] > cap
            rests_on = set(names[name]) if by_cap else {*names[name], *names["S"]}
            record["violations"].append(
                {
                    "pair": name,
                    "max_abs": pair["max_abs"],
                    "limit": limit,
                    "limit_kind": record["limit_kind"],
                    "proved_by": "cap 2B" if by_cap else "T from S",
                    "location": pair["location"],
                    "between": list(names[name]),
                    "rests_on": sorted(rests_on, key=LABELS.index),
                }
            )
    if s is not None and s > cap:
        record["missing"].append(f"{quantity} calibration invalid: S={s!r} > 2B={cap!r}")
    return record


def _state(value: Any) -> str:
    return str(value.get("result", "unobserved")) if isinstance(value, dict) else str(value)


def _integer_tensor(value: Any) -> Tensor | None:
    try:
        return torch.tensor(value, dtype=torch.long)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return None


def check_entry(label: str, call: dict[str, Any], f: Findings) -> None:
    """Binding receipts, hooks, allocator, mode context and attention at model entry."""
    checks = call.get("binding_checks")
    for key in ("before", "after", "output_identity"):
        state = checks.get(key) if isinstance(checks, dict) else None
        if state is not None and _state(state) != "verified":
            f.note(_state(state).startswith("failed"), f"{label}: per-forward {key}: {state}")
    hooks = call.get("global_module_hooks")
    if isinstance(hooks, dict) and any(_is_positive(hooks.get(n)) for n in GLOBAL_HOOK_REGISTRIES):
        f.failed(f"{label}: global module hooks present at model entry: {hooks}")
    allocator = call.get("allocator")
    if allocator is None:
        f.absent(f"{label}: call.allocator not recorded")
    elif not isinstance(allocator, dict):
        f.failed(f"{label}: call.allocator is not a record: {_brief(allocator)}")
    else:
        for side in ("before", "after"):
            f.choice(f"{label}: call.allocator.{side}", allocator.get(side), ALLOCATOR_SPECS)
    entry = call.get("model_entry")
    if isinstance(entry, dict):
        check_autocast(f"{label}: call.model_entry.autocast", entry.get("autocast"), f)
        if entry.get("deterministic_algorithms") is True:
            f.failed(f"{label}: deterministic algorithms enabled at model entry")
        if entry.get("tracer_active") is False:
            f.absent(f"{label}: observer tracer inactive at model entry")
    backend = _dig(call, "attention_backend", "effective_hf_attn_implementation")
    if _is_text(backend) and backend != "sdpa":
        f.failed(f"{label}: attention implementation {backend!r}, not 'sdpa'")
    admitted = call.get("admitted_at_s")
    if _is_number(admitted) and admitted >= SCHEDULE["stop_admitting_forwards_at_s"]:
        f.absent(f"{label}: forward admitted at {admitted!r}s, past the stop-admission time")


def check_shapes(label: str, call: dict[str, Any], inputs: Tensor, rows: int, f: Findings) -> None:
    """Recorded lengths and layouts agree with the [1, L, 8] input IDs."""
    length = int(inputs.shape[1])
    returned = call.get("return_observed") is True
    for key in ("sequence_length", "processed_positions_on_return"):
        value = call.get(key)
        if _is_count(value) and value != length and (returned or key == "sequence_length"):
            f.failed(f"{label}: {key} {value} != input length {length}")
    for key in ("type_ids", "turn_ids", "block_ids", "is_clean", "position_ids"):
        if not _is_integral(call.get(key)):
            continue
        tensor = _integer_tensor(call[key])
        if tensor is None or tensor.ndim == 0 or tensor.shape[-1] != length:
            f.failed(f"{label}: {key} is not a rectangular record over {length} positions")
    layouts = call.get("input_layouts")
    if isinstance(layouts, dict):
        extra = sorted(set(layouts) - {*INPUT_LAYOUTS, "infer_mmu"})
        if extra:
            f.failed(f"{label}: unexpected model inputs at entry: {extra}")
        shape = _dig(layouts, "input_ids", "shape")
        if _is_ints(shape) and shape != list(inputs.shape):
            f.failed(f"{label}: input_ids layout {shape} != recorded IDs {list(inputs.shape)}")
        for name in INPUT_LAYOUTS[1:]:
            shape = _dig(layouts, name, "shape")
            if _is_ints(shape) and (not shape or shape[-1] != length):
                f.failed(f"{label}: {name} layout {shape} does not end in L={length}")
        flag = _dig(layouts, "infer_mmu", "value")
        if isinstance(flag, bool) and isinstance(call.get("infer_mmu"), bool):
            if flag is not call["infer_mmu"]:
                f.failed(f"{label}: infer_mmu layout {flag} != recorded {call['infer_mmu']}")
    output = call.get("output_layout")
    if isinstance(output, dict):
        observed = (output.get("dtype"), output.get("shape"))
        if None not in observed and observed != ("torch.bfloat16", [rows, VOCAB]):
            f.failed(f"{label}: model output is {observed}; expected BF16 [{rows}, {VOCAB}]")
    confidence = call.get("confidence_layouts")
    for name in ("candidate", "selection"):
        shape = _dig(confidence, name, "shape")
        if _is_ints(shape) and shape != [rows]:
            f.failed(f"{label}: {name} confidence layout {shape} != [{rows}]")


def check_diagnostics(
    label: str, call: dict[str, Any], wide: Tensor, rows: int, f: Findings
) -> list[list[int]]:
    """Recorded argmax diagnostics must equal their recomputation from verified logits."""
    logits_file = sidecar(label, "raw_logits")
    argmax = wide.argmax(-1)
    top = torch.topk(wide, k=2, dim=-1).values
    ties = [torch.nonzero(row == row.max()).flatten().tolist() for row in wide]
    recomputed = {
        "argmax_ties": (call.get("argmax_ties"), ties),
        "diagnostic_candidate_ids": (call.get("diagnostic_candidate_ids"), argmax.tolist()),
        "near_tie_margins.argmax": (
            _dig(call, "near_tie_margins", "argmax"),
            (top[:, 0] - top[:, 1]).tolist(),
        ),
    }
    for key, (recorded, value) in recomputed.items():
        if recorded is not None and not _same(recorded, value):
            f.failed(f"{label}: recorded {key} differs from the retained logits", logits_file)
    diagnostic = call.get("diagnostic_candidate_confidence")
    if _is_floats(diagnostic):
        softmax = torch.softmax(wide, -1).gather(1, argmax[:, None]).squeeze(1)
        recorded = torch.tensor(diagnostic, dtype=torch.float64)
        if (
            recorded.shape != softmax.shape
            or not bool(torch.isfinite(recorded).all())
            or float((recorded - softmax).abs().max()) > RECOMPUTE_ATOL
        ):
            f.failed(
                f"{label}: recorded diagnostic candidate confidence differs from the FP64 "
                "softmax of the retained logits",
                logits_file,
            )
    return ties


def check_boundary(
    label: str,
    call: dict[str, Any],
    candidate: Tensor,
    index: Tensor,
    start: int,
    quota: Any,
    f: Findings,
) -> None:
    """v1's top-k boundary and its ties, recomputed from the verified candidate file."""
    margins = call.get("near_tie_margins")
    if not isinstance(margins, dict) or not _is_count(quota):
        return
    if "selection_boundary" not in margins:
        f.absent(f"{label}: call.near_tie_margins.selection_boundary not recorded")
        return
    ranked = torch.sort(candidate[index], descending=True).values
    boundary: dict[str, float] | None = None
    tied: list[int] = []
    if 0 < quota < len(index):
        kth, following = ranked[quota - 1].item(), ranked[quota].item()
        boundary = {"kth": kth, "next": following, "gap": kth - following}
        tied = (index[candidate[index] == kth] + start).tolist()
    files = (sidecar(label, "candidate_confidence_fp64"),)
    recorded_boundary = margins["selection_boundary"]
    if boundary is None:
        # No boundary at this quota: only an explicit null agrees.
        if recorded_boundary is not None:
            f.failed(
                f"{label}: recorded selection boundary differs from the candidate file", *files
            )
    elif recorded_boundary is None:
        f.absent(f"{label}: selection boundary not recorded")
    elif not isinstance(recorded_boundary, dict) or set(recorded_boundary) - set(boundary):
        f.failed(f"{label}: recorded selection boundary is malformed: {_brief(recorded_boundary)}")
    else:
        # A boundary exists, so kth, next and gap must each be a finite number: an
        # absent or null value is missing, and anything else is checked.
        values = {key: recorded_boundary.get(key) for key in boundary}
        unrecorded = [key for key, value in values.items() if value is None]
        malformed = [
            key for key, value in values.items() if value is not None and not _is_number(value)
        ]
        wrong = [
            key
            for key, value in values.items()
            if _is_number(value) and not _same(value, boundary[key])
        ]
        if unrecorded:
            f.absent(f"{label}: selection boundary values not recorded: {unrecorded}")
        if malformed:
            f.failed(f"{label}: selection boundary values are not finite numbers: {malformed}")
        if wrong:
            f.failed(
                f"{label}: recorded selection boundary differs from the candidate file: {wrong}",
                *files,
            )
    recorded = call.get("selection_boundary_ties")
    if recorded is not None and not _same(recorded, tied):
        f.failed(
            f"{label}: recorded selection-boundary ties differ from the candidate file", *files
        )


def check_call(
    case_id: str,
    suffix: str,
    call: Any,
    evidence: Evidence,
    values: dict[str, dict[str, Tensor]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Call 0: full per-call schema and verified sidecars, then the recorded values."""
    label = f"{case_id}-{suffix}"
    f = evidence.findings
    rows, quota = first_step_quota(case_id)
    if call is None:  # an unrecorded forward is missing evidence (revision 4)
        f.absent(f"{label}: forward record not recorded")
        return None
    if not isinstance(call, dict):
        f.failed(f"{label}: forward record is malformed: {_brief(call)}")
        return None
    if not call.get("start_observed") or not call.get("return_observed") or call.get("exception"):
        f.absent(f"{label}: forward did not return: {call.get('exception')}")
    if "exception" not in call:
        f.absent(f"{label}: call.exception not recorded")
    f.fields(f"{label}: call", call, CALL_SPEC)
    path = "oracle" if suffix[0] == "O" else "prism"
    copies = {"label": label, "case_id": case_id, "path": path, "repetition": int(suffix[1])}
    for key, expected in copies.items():
        if call.get(key) is not None and not _same(call[key], expected):
            f.failed(f"{label}: call {key} {_brief(call[key])} != {expected!r}")
    position = tuple(call.get(key) for key in ("call_index", "block_index", "step_index"))
    if all(_is_count(item) for item in position) and position != (0, 0, 0):
        f.failed(f"{label}: capture is not call 0 at block 0, step 0")
    check_entry(label, call, f)
    start = call.get("code_start")
    inputs = _integer_tensor(call["input_ids"]) if _is_integral(call.get("input_ids")) else None
    if _is_integral(call.get("input_ids")) and (
        inputs is None or inputs.ndim != 3 or inputs.shape[0] != 1 or inputs.shape[2] != 8
    ):
        f.failed(f"{label}: input IDs are not [1, L, 8] with a code start")
        inputs = None
    if not _is_count(start):
        inputs = None  # reported by the schema check
    if inputs is not None:
        check_shapes(label, call, inputs, rows, f)
    mask_layout = _dig(call, "input_layouts", "attention_mask")
    expected_mask = None
    if _is_text(_dig(mask_layout, "dtype")) and _is_ints(_dig(mask_layout, "shape")):
        expected_mask = (mask_layout["dtype"], mask_layout["shape"])
    mask = evidence.tensor(label, call, "attention_mask", expected_mask, f"{label}: attention mask")
    if mask is not None and inputs is not None:
        length = int(inputs.shape[1])
        if mask.ndim < 2 or list(mask.shape[-2:]) != [length, length]:
            f.failed(
                f"{label}: attention mask {list(mask.shape)} is not [..., L, L]",
                sidecar(label, "attention_mask"),
            )
            mask = None
    logits = evidence.tensor(
        label, call, "raw_logits", ("torch.bfloat16", [rows, VOCAB]), f"{label}: logits"
    )
    ties: list[list[int]] | None = None
    if logits is not None:
        bad = int((~torch.isfinite(logits)).sum())
        if bad:
            f.failed(f"{label}: {bad} nonfinite raw logits", sidecar(label, "raw_logits"))
        else:
            values["logits"][suffix] = logits
            ties = check_diagnostics(label, call, logits.to(torch.float64), rows, f)
    # Only a recorded step value can show a violation; an unrecorded one is missing.
    step = {key: call[key] for key in STEP_FIELDS if call.get(key) is not None}
    if "post_selection_ids" not in step:
        f.absent(f"{label}: first sampler step not observed")
    elif len(step) < len(STEP_FIELDS):
        absent = [key for key in STEP_FIELDS if key not in step]
        f.absent(f"{label}: first-step fields not recorded: {absent}")
    if "transfer_quota" in step and not _same(step["transfer_quota"], quota):
        f.failed(f"{label}: first-step quota {step['transfer_quota']} != frozen {quota}")
    expected = ("torch.float64", [rows])
    candidate_file = sidecar(label, "candidate_confidence_fp64")
    selection_file = sidecar(label, "selection_confidence_fp64")
    candidate = evidence.tensor(
        label, call, "candidate_confidence_fp64", expected, f"{label}: candidate confidence"
    )
    selection = evidence.tensor(
        label, call, "selection_confidence_fp64", expected, f"{label}: selection confidence"
    )
    if candidate is not None:
        if not bool(torch.isfinite(candidate).all()):
            f.failed(f"{label}: nonfinite candidate confidence", candidate_file)
            candidate = None
        else:
            values["confidence"][suffix] = candidate
            copy = call.get("candidate_confidence")
            if copy is not None and not _same(copy, candidate.tolist()):
                f.failed(
                    f"{label}: JSON candidate confidence differs from its file", candidate_file
                )
    if inputs is None:
        return None
    current = inputs[0, start:, 0]
    if current.numel() != rows:
        f.failed(f"{label}: current block has {current.numel()} rows; expected {rows}")
        return None
    eligible = current == MASK
    selected = step.get("selected_absolute_indices")
    relative: list[int] | None = None
    if _is_ints(selected):
        relative = [i - start for i in selected]
    elif selected is not None:
        f.failed(f"{label}: reveal indices are not a list of integers: {selected!r}")
    valid = (
        relative is not None
        and len(relative) == len(set(relative)) == quota
        and all(0 <= r < rows and bool(eligible[r]) for r in relative)
    )
    if relative is not None and not valid:
        f.failed(f"{label}: invalid reveal indices {selected} for quota {quota}")
    if candidate is not None and selection is not None:
        both = (candidate_file, selection_file)
        if not torch.equal(selection[eligible], candidate[eligible]):
            f.failed(
                f"{label}: selection confidence differs from candidate on eligible rows", *both
            )
        if not bool(torch.isneginf(selection[~eligible]).all()):
            f.failed(f"{label}: ineligible rows are not excluded from selection", selection_file)
        if valid:
            chosen = torch.zeros(rows, dtype=torch.bool)
            chosen[relative] = True
            rest = selection[eligible & ~chosen]
            if rest.numel() and float(selection[chosen].min()) < float(rest.max()):
                f.failed(f"{label}: reveals are not a top-{quota} set of actual confidence", *both)
    if candidate is not None:
        index = torch.nonzero(eligible).flatten()
        check_boundary(label, call, candidate, index, start, step.get("transfer_quota"), f)
    candidates = step.get("candidate_ids")
    candidates_ok = _is_ints(candidates) and len(candidates) == rows
    if candidates is not None and not candidates_ok:
        f.failed(f"{label}: candidate IDs are not one integer per current-block row")
    elif (
        candidates_ok
        and ties is not None
        and any(c not in t for c, t in zip(candidates, ties, strict=True))
    ):
        f.failed(
            f"{label}: candidate IDs are not argmax ties of the retained logits",
            sidecar(label, "raw_logits"),
        )
    observed_ids = call.get("observed_candidate_ids")
    if observed_ids is not None and candidates is not None and not _same(observed_ids, candidates):
        f.failed(f"{label}: observed candidate IDs differ from the recorded candidate IDs")
    post = step.get("post_selection_ids")
    if post is not None and valid and candidates_ok:
        revealed = inputs.clone()
        for r in relative:
            revealed[0, start + r, :] = candidates[r]
        observed = _integer_tensor(post) if _is_integral(post) else None
        if observed is None or observed.shape != revealed.shape:
            f.failed(f"{label}: post-selection IDs are not a [1, L, 8] integer record")
        elif not torch.equal(observed, revealed):
            f.failed(f"{label}: post-selection IDs are not the 8-codebook reveal of candidates")
    reconstruction = call.get("diagnostic_candidate_confidence")
    recon_diff = None
    if candidate is not None and _is_floats(reconstruction) and len(reconstruction) == rows:
        recon = torch.tensor(reconstruction, dtype=torch.float64)
        if bool(torch.isfinite(recon).all()):
            recon_diff = float((candidate - recon).abs().max())
    margins = call.get("near_tie_margins") if isinstance(call.get("near_tie_margins"), dict) else {}
    discrete = {
        "candidate_ids": candidates,
        "selected_absolute_indices": selected,
        "revealed_ids": [candidates[r] for r in relative] if valid and candidates_ok else None,
        "transfer_quota": step.get("transfer_quota"),
        "argmax_ties_recomputed": ties,
        "argmax_margins": margins.get("argmax"),
        "selection_boundary": margins.get("selection_boundary"),
        "selection_boundary_ties": call.get("selection_boundary_ties"),
        "actual_minus_fp64_reconstruction_max_abs": recon_diff,
        "model_entry": call.get("model_entry"),
        "synchronized_forward_ns": _dig(call, "timing", "synchronized_forward_ns"),
    }
    return comparable_inputs(call, mask is not None), discrete


def comparable_inputs(call: dict[str, Any], mask_verified: bool) -> dict[str, Any]:
    """Semantic inputs compared across a case's executions, from validated records only."""
    comparable = {key: call[key] for key in SEMANTIC_FIELDS if call.get(key) is not None}
    if mask_verified:
        mask = call["attention_mask"]
        comparable["attention_mask"] = {k: mask[k] for k in ("shape", "dtype", "sha256")}
    layouts = call.get("input_layouts")
    if isinstance(layouts, dict) and all(isinstance(v, dict) for v in layouts.values()):
        comparable["input_layouts"] = {
            name: {k: record.get(k) for k in ("shape", "dtype", "device", "python_type", "value")}
            for name, record in sorted(layouts.items())
        }
    output = call.get("output_layout")
    if isinstance(output, dict) and output:
        comparable["output"] = {k: output.get(k) for k in ("shape", "dtype", "device")}
    autocast = _dig(call, "model_entry", "autocast")
    if isinstance(autocast, dict):
        # Observed mode fields only (revision 5): an unavailable reason is not a mode.
        mode = {key: autocast[key] for key in AUTOCAST_MODE if autocast.get(key) is not None}
        if mode:
            comparable["autocast"] = mode
    backend = _dig(call, "attention_backend", "effective_hf_attn_implementation")
    if backend is not None:
        comparable["attention_implementation"] = backend
    return comparable


def check_autocast(what: str, record: Any, f: Findings) -> None:
    """A recorded autocast mode; the ``unavailable`` form is missing evidence (revision 5).

    v2.1 requires the mode observed. The unavailable form passes its format check and
    keeps the query's failure as a diagnostic, but the mode is not evidenced: no pass.
    """
    if f.choice(what, record, AUTOCAST_SPECS) and any(
        record.get(key) is None for key in AUTOCAST_MODE
    ):
        f.absent(f"{what} not observed: {_brief(record['unavailable'])}")


def check_mode(label: str, name: str, record: Any, f: Findings) -> None:
    if f.fields(f"{label}: {name}", record, CONTEXT_SPEC):
        check_autocast(f"{label}: {name}.autocast", record.get("autocast"), f)


def check_receipt_of_prism(label: str, capture: dict[str, Any], f: Findings) -> None:
    """The PRISM control receipt must show the probe as one interrupted call."""
    receipt = capture.get("prism_control_receipt")
    if receipt is None:
        f.absent(f"{label}: PRISM control receipt not recorded")
        return
    if not isinstance(receipt, dict):
        f.failed(f"{label}: PRISM control receipt is not a record: {_brief(receipt)}")
        return
    f.exact(f"{label}: PRISM receipt request_id", receipt.get("request_id"), label)
    f.exact(f"{label}: PRISM receipt seed", receipt.get("seed"), SEED)
    f.exact(f"{label}: PRISM receipt error_code", receipt.get("error_code"), "runtime_interrupted")
    calls = _dig(receipt, "usage", "observed_model_calls")
    f.exact(f"{label}: PRISM receipt usage.observed_model_calls", calls, 1)
    if receipt.get("finish_reason") in ("eoa", "length"):
        f.failed(f"{label}: probe stop reported as a completion terminal")
    # Field by field (revision 4): an empty or partial identity is missing evidence,
    # never a pass, and a field outside the runtime identity is FAIL.
    identity = _dig(capture, "identity_at_start", "runtime_identity")
    recorded = receipt.get("identity")
    what = f"{label}: PRISM receipt identity"
    f.fields(what, recorded, RUNTIME_IDENTITY_SPEC)
    if isinstance(recorded, dict):
        extra = sorted(map(str, set(recorded) - set(RUNTIME_IDENTITY_SPEC)))
        if extra:
            f.failed(f"{what} has fields outside the runtime identity: {extra}")
        if isinstance(identity, dict) and _conflicts(recorded, identity):
            f.failed(f"{label}: PRISM receipt identity differs from the bound runtime identity")


def check_capture(
    case_id: str,
    suffix: str,
    capture: dict[str, Any],
    session: dict[str, Any],
    result: dict[str, Any],
    evidence: Evidence,
    values: dict[str, dict[str, Tensor]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Checks for one execution; returns its comparable inputs and discrete record."""
    label = f"{case_id}-{suffix}"
    f = evidence.findings
    path = "oracle" if suffix[0] == "O" else "prism"
    identities = result.get("identities") if isinstance(result.get("identities"), dict) else {}
    runtime = result.get("runtime") if isinstance(result.get("runtime"), dict) else {}
    absent = [key for key in CAPTURE_FIELDS if key not in capture]
    if absent:
        f.absent(f"{label}: capture fields not recorded: {absent}")
    for key, expected in (
        ("label", label),
        ("case_id", case_id),
        ("path", path),
        ("repetition", int(suffix[1])),
    ):
        if key in capture:
            f.exact(f"{label}: capture {key}", capture[key], expected)
    check_request(label, case_id, capture.get("request"), session, identities, f)
    check_rng(label, capture.get("rng"), runtime.get("device_type"), f)
    check_start_identity(label, capture.get("identity_at_start"), identities, runtime, f)
    if capture.get("probe_complete") is not True or capture.get("stop") != "probe_stop":
        f.absent(
            f"{label}: first-step probe incomplete "
            f"({capture.get('stop')}: {capture.get('exception')})"
        )
    if capture.get("instrumentation_error"):
        f.absent(f"{label}: instrumentation error: {capture['instrumentation_error']}")
    check_mode(label, "context_before", capture.get("context_before"), f)
    check_mode(label, "context_after", capture.get("context_after"), f)
    restored = _same(capture.get("context_before"), capture.get("context_after"))
    if capture.get("context_restored") is not True or not restored:
        f.absent(f"{label}: grad/inference/autocast/tracer context not restored")
    usage = capture.get("observed_usage")
    calls = capture.get("calls")
    if f.fields(f"{label}: observed_usage", usage, USAGE_SPEC):
        if usage["second_invocation_attempts"]:
            complete = capture.get("first_step_complete") is True
            f.note(
                not complete,
                f"{label}: second model invocation attempted "
                f"{'after' if complete else 'before'} first-step completion "
                "(refused, not executed)",
            )
        if usage["forward_returns"] != usage["forward_starts"]:
            f.absent(
                f"{label}: {usage['forward_starts']} forwards started, "
                f"{usage['forward_returns']} returned"
            )
        if isinstance(calls, list) and usage["forward_starts"] != len(calls):
            f.failed(
                f"{label}: usage counts {usage['forward_starts']} forwards; {len(calls)} recorded"
            )
        length = _dig(calls[0] if isinstance(calls, list) and calls else None, "sequence_length")
        if _is_count(length) and usage["forward_returns"] == 1:
            if usage["processed_positions"] != length:
                f.failed(
                    f"{label}: usage processed {usage['processed_positions']} positions; "
                    f"the forward had {length}"
                )
    refusals = capture.get("refusals")
    if refusals is not None and not _is_texts(refusals) and refusals != []:
        f.failed(f"{label}: refusals are malformed: {_brief(refusals)}")
    elif refusals:
        f.missing.extend(f"{label}: refused: {reason}" for reason in refusals)
    unbound = capture.get("binding_checks_without_forward")
    if isinstance(unbound, dict) and unbound:
        failed = any(_state(v).startswith("failed") for v in unbound.values())
        f.note(failed, f"{label}: binding checks without a forward: {unbound}")
    if path == "prism" and capture.get("probe_complete") is True:
        check_receipt_of_prism(label, capture, f)
    if calls is None:
        return None
    if not isinstance(calls, list):
        f.failed(f"{label}: calls are malformed: {_brief(calls)}")
        return None
    if len(calls) != 1:
        f.note(len(calls) > 1, f"{label}: {len(calls)} forwards recorded; exactly 1")
    if not calls:
        return None
    return check_call(case_id, suffix, calls[0], evidence, values)


def check_request(
    label: str,
    case_id: str,
    request: Any,
    session: dict[str, Any],
    identities: dict[str, Any],
    f: Findings,
) -> None:
    """The TextRequest that started this execution, against the frozen settings."""
    if request is None:
        f.absent(f"{label}: request not recorded")
        return
    if not isinstance(request, dict):
        f.failed(f"{label}: request is not a record: {_brief(request)}")
        return
    expected = {
        "request_id": label,
        "prompt_ids": _dig(session, "cases", case_id, "rendered_prefix", "prompt_ids"),
        "tokenizer_digest": identities.get("tokenizer_digest"),
        **SETTINGS[case_id],
        "contract_version": 1,
    }
    for key, value in expected.items():
        if value is not None:
            f.exact(f"{label}: request {key}", request.get(key), value)
    extra = sorted(set(request) - set(expected))
    if extra:
        f.failed(f"{label}: request has fields outside the frozen contract: {extra}")


def check_rng(label: str, rng: Any, device_type: Any, f: Findings) -> None:
    """v1 reset_rng to the frozen seed, with one state hash per seeded stream."""
    spec = {"seed": _is_count, "state_sha256s": _is_hash_map}
    if not f.fields(f"{label}: rng", rng, spec):
        return
    f.exact(f"{label}: rng seed", rng["seed"], SEED)
    if not _is_text(device_type):
        return
    streams = {"cpu", "numpy", "python"}
    if device_type in ("cuda", "xpu"):
        streams.add(device_type)
    recorded = set(rng["state_sha256s"])
    if recorded - streams:
        f.failed(f"{label}: RNG streams outside the frozen reset: {sorted(recorded - streams)}")
    if streams - recorded:
        f.absent(f"{label}: RNG stream hashes not recorded: {sorted(streams - recorded)}")


def runtime_device(runtime: dict[str, Any]) -> str | None:
    kind, index = runtime.get("device_type"), runtime.get("device_index")
    if kind == "cpu":
        return "cpu"
    return f"{kind}:{index}" if _is_text(kind) and _is_count(index) else None


def check_start_identity(
    label: str,
    record: Any,
    identities: dict[str, Any],
    runtime: dict[str, Any],
    f: Findings,
) -> None:
    """The bound runtime identity at the start of the execution."""
    spec = {
        "runtime_identity": RUNTIME_IDENTITY_SPEC,
        "dtype": _is_text,
        "device": _is_text,
        "tokenizer_digest": _is_digest,
        "bound_model_object": _is_count,
    }
    if not f.fields(f"{label}: identity_at_start", record, spec):
        return
    bound = record["runtime_identity"]
    what = f"{label}: identity_at_start"
    f.exact(f"{what} source_revision", bound["source_revision"], SOURCE_REVISION)
    f.exact(f"{what} vocab_size", bound["vocab_size"], VOCAB)
    f.exact(f"{what} eoa_token_id", bound["eoa_token_id"], EOA)
    f.exact(f"{what} mask_token_id", bound["mask_token_id"], MASK)
    f.exact(f"{what} dtype", record["dtype"], "torch.bfloat16")
    digest = identities.get("tokenizer_digest")
    if digest is not None:
        f.exact(f"{what} tokenizer_digest", record["tokenizer_digest"], digest)
        f.exact(f"{what} runtime tokenizer_digest", bound["tokenizer_digest"], digest)
    device = runtime_device(runtime)
    if device is not None:
        f.exact(f"{what} device", record["device"], device)


def discrete_report(case_id: str, discrete: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Within- and cross-path agreement; disagreement is diagnostic, never a gate."""

    def same(a: str, b: str, key: str) -> bool | None:
        if a not in discrete or b not in discrete:
            return None
        left, right = discrete[a][key], discrete[b][key]
        return None if left is None or right is None else left == right

    pairs = [("O0", "O1"), ("P0", "P1")] + [(p, o) for p in ("P0", "P1") for o in ("O0", "O1")]
    agreement = {
        key: {f"{a}-{b}": same(a, b, key) for a, b in pairs}
        for key in ("candidate_ids", "selected_absolute_indices", "revealed_ids")
    }
    keys = ("selected_absolute_indices", "revealed_ids", "candidate_ids")
    negative = [
        {
            "pair": f"{p}-{o}",
            "prism": {k: discrete[p][k] for k in keys},
            "oracle": {k: discrete[o][k] for k in keys},
        }
        for p, o in pairs[2:]
        if same(p, o, "selected_absolute_indices") is False or same(p, o, "revealed_ids") is False
    ]
    report: dict[str, Any] = {
        "per_execution": discrete,
        "agreement": agreement,
        "negative_results": negative,
        "policy": "path disagreement is retained as a negative result; never a pass",
    }
    if case_id == "empty_user":
        report["prior_negative_result"] = (
            "Phase B archive: the oracle revealed absolute position 6 where PRISM revealed 5; "
            "that result stands whatever this screen reports"
        )
    return report


def v1_diagnostics(values: dict[str, dict[str, Tensor]]) -> dict[str, Any]:
    """v1 BF16 atol/rtol summaries for the cross pairs; diagnostics only."""
    return {
        f"{q}:{p}-{o}": v1.numeric_summary(values[q][o], values[q][p], V1_TOLERANCES[q])
        for q in QUANTITIES
        for p in ("P0", "P1")
        for o in ("O0", "O1")
        if p in values[q] and o in values[q]
    }


GATE_FILES = {"logits": "raw_logits", "confidence": "candidate_confidence_fp64"}


def score_case(
    case_id: str,
    captures: dict[str, dict[str, Any]],
    session: dict[str, Any],
    result: dict[str, Any],
    root: Path,
) -> tuple[dict[str, Any], Findings]:
    """One case's four executions: checks, comparability, then the S/H/G/T gates."""
    f = Findings()
    evidence = Evidence(root, result, f)
    values: dict[str, dict[str, Tensor]] = {q: {} for q in QUANTITIES}
    comparable: dict[str, dict[str, Any]] = {}
    discrete: dict[str, dict[str, Any]] = {}
    for suffix in LABELS:
        label = f"{case_id}-{suffix}"
        capture = captures.get(label)
        if capture is None:
            f.absent(f"{label}: capture absent")
            continue
        checked = check_capture(case_id, suffix, capture, session, result, evidence, values)
        if checked is not None:
            comparable[suffix], discrete[suffix] = checked
    # Only recorded values are compared, pairwise; an unrecorded value (or field of a
    # value) is missing through its own record's check, never a difference.
    for key in dict.fromkeys(key for record in comparable.values() for key in record):
        present = {s: r[key] for s, r in comparable.items() if key in r}
        absent = [s for s in comparable if s not in present]
        if absent:
            f.absent(f"{case_id}: {key} not observed for {absent}")
        suffixes = list(present)
        for position, suffix in enumerate(suffixes):
            for other in suffixes[:position]:
                differing = _conflicts(present[suffix], present[other])
                if not differing:
                    continue
                files = (
                    [sidecar(f"{case_id}-{s}", "attention_mask") for s in (suffix, other)]
                    if key == "attention_mask"
                    else []
                )
                f.failed(
                    f"{case_id}: {suffix} {key} differs from {other} (comparability): {differing}",
                    *files,
                )
                break
    gates = {q: gate(case_id, q, values[q]) for q in QUANTITIES}
    for quantity, record in gates.items():
        f.missing.extend(f"{case_id}: {m}" for m in record["missing"])
        for v in record["violations"]:
            # Every file the violation rests on, including O0 and O1 when it needs T.
            files = [sidecar(f"{case_id}-{s}", GATE_FILES[quantity]) for s in v["rests_on"]]
            basis = "holds whatever S is" if v["proved_by"] == "cap 2B" else "needs S from O0, O1"
            f.failed(
                f"{case_id}: {quantity} {v['pair']} max |diff| {v['max_abs']!r} > "
                f"{v['limit_kind']} {v['limit']!r} at {v['location']} ({basis})",
                *files,
            )
    report = {
        "gates": gates,
        "discrete": discrete_report(case_id, discrete),
        "v1_bf16_tolerance_diagnostics": v1_diagnostics(values),
    }
    return report, f


def check_identities(result: dict[str, Any], f: Findings) -> dict[str, Any]:
    """Frozen identities exactly; every other identity typed and non-empty."""
    identities = result.get("identities")
    if identities is None:
        f.absent("identities not recorded")
        return {}
    if not isinstance(identities, dict):
        f.failed(f"identities are not a record: {_brief(identities)}")
        return {}
    for key, expected in FROZEN_IDENTITIES.items():
        f.exact(f"identity {key}", identities.get(key), expected)
    for key, rule in IDENTITY_FORMATS.items():
        f.valid(f"identity {key}", identities.get(key), rule)
    if identities.get("prism_tree_clean") is False:
        f.failed("PRISM tree was not clean")
    named = identities.get("v2_scorer_sha256")
    if _is_sha256(named) and named != own_sha256():
        f.absent(
            f"evidence names scorer {named[:12]}...; this scorer is {own_sha256()[:12]}... "
            "(tool mismatch, not a run finding)"
        )
    return identities


def check_runtime(result: dict[str, Any], captures: list[Any], f: Findings) -> dict[str, Any]:
    """Runtime record: formats, BF16, determinism off, SDPA and the RNG receipts."""
    runtime = result.get("runtime")
    if runtime is None:
        f.absent("runtime not recorded")
        return {}
    if not isinstance(runtime, dict):
        f.failed(f"runtime is not a record: {_brief(runtime)}")
        return {}
    f.fields("runtime", runtime, RUNTIME_FORMATS)
    if runtime.get("dtype") is not None:
        f.exact("runtime dtype", runtime["dtype"], "bfloat16")
    settings = runtime.get("deterministic_settings")
    if f.fields("runtime deterministic_settings", settings, {"algorithms_enabled": _is_bool}):
        if settings["algorithms_enabled"]:
            f.failed("deterministic algorithms were enabled for the session")
    backend = runtime.get("attention_backend")
    spec = {"effective_hf_attn_implementation": _is_text, "kernel_selection": _is_text}
    if f.fields("runtime attention_backend", backend, spec):
        f.exact(
            "runtime attention implementation", backend["effective_hf_attn_implementation"], "sdpa"
        )
    # A copy of each capture's RNG receipt: it must not contradict the capture.
    hashes = runtime.get("seed_and_rng_state_hashes")
    resets = {
        c["label"]: c["rng"]
        for c in captures
        if isinstance(c, dict) and _is_text(c.get("label")) and isinstance(c.get("rng"), dict)
    }
    if hashes is None:
        f.absent("runtime seed_and_rng_state_hashes not recorded")
    elif not isinstance(hashes, list):
        f.failed(f"runtime seed_and_rng_state_hashes are malformed: {_brief(hashes)}")
    else:
        # Every copy is checked (revision 4): its label before any lookup, its own
        # format and seed as a capture's are, then against its capture. A null copy is
        # unrecorded (revision 5): missing, and the other copies are still checked.
        copied: set[str] = set()
        for index, item in enumerate(hashes):
            if item is None:
                f.absent(f"runtime RNG receipt {index} not recorded")
                continue
            if not isinstance(item, dict):
                f.failed(f"runtime RNG receipt {index} is malformed: {_brief(item)}")
                continue
            label = item.get("label")
            if label is None:
                f.absent(f"runtime RNG receipt {index} label not recorded")
                continue
            if not _is_text(label):
                f.failed(f"runtime RNG receipt {index} label is malformed: {_brief(label)}")
                continue
            copied.add(label)
            copy = {key: value for key, value in item.items() if key != "label"}
            check_rng(f"runtime RNG receipt for {label}", copy, runtime.get("device_type"), f)
            if label in resets and _conflicts(copy, resets[label]):
                f.failed(f"runtime RNG receipt for {label} differs from its capture")
        unmatched = sorted(set(resets) - copied)
        if unmatched:
            f.absent(f"runtime RNG receipts not recorded for {unmatched}")
    return runtime


def check_session(
    result: dict[str, Any], identities: dict[str, Any], f: Findings
) -> tuple[dict[str, Any], list[Any], dict[str, dict[str, Any]]]:
    """Frozen order and settings, and the captures by label (first of any duplicate)."""
    session = result.get("session")
    if session is None:
        f.absent("session not recorded")
        return {}, [], {}
    if not isinstance(session, dict):
        f.failed(f"session is not a record: {_brief(session)}")
        return {}, [], {}
    f.exact("session case_order", session.get("case_order"), list(CASES))
    f.exact(
        "session path_sequence",
        session.get("path_sequence"),
        [list(item) for item in PATH_SEQUENCE],
    )
    captures = session.get("captures")
    if captures is None:
        f.absent("session captures not recorded")
        captures = []
    elif not isinstance(captures, list):
        f.failed(f"session captures are malformed: {_brief(captures)}")
        captures = []
    by_label: dict[str, dict[str, Any]] = {}
    for index, capture in enumerate(captures):
        if capture is None:  # null is missing evidence, never FAIL (revision 4)
            f.absent(f"capture {index} not recorded")
            continue
        if not isinstance(capture, dict):
            f.failed(f"capture {index} is not a record: {_brief(capture)}")
            continue
        label = capture.get("label")
        if label is None:
            f.absent(f"capture {index} label not recorded")
            continue
        if not _is_text(label):  # checked before it is used as a key (revision 4)
            f.failed(f"capture {index} label is malformed: {_brief(label)}")
            continue
        if label in by_label:
            f.failed(f"{label}: duplicate capture (retry or reordering)")
            continue
        by_label[label] = capture
    order = [c.get("label") if isinstance(c, dict) else None for c in captures]
    if any(
        label is not None and (index >= len(SEQUENCE) or label != SEQUENCE[index])
        for index, label in enumerate(order)
    ):
        f.failed(f"capture order {order} differs from the frozen sequence")
    if len(captures) < len(SEQUENCE):
        f.absent(f"{len(captures)} of {len(SEQUENCE)} captures retained")
    indices = [c.get("sequence_index") if isinstance(c, dict) else None for c in captures]
    if None in indices:
        f.absent("capture sequence indices not recorded")
    elif indices != list(range(len(captures))):
        f.failed(f"capture sequence indices {indices} differ from their order")
    if "stopped_early" not in session:
        f.absent("session stopped_early not recorded")
    elif session["stopped_early"]:
        f.absent(f"session stopped early: {session['stopped_early']}")
    started = {case for case in CASES if any(label.startswith(case) for label in by_label)}
    cases = session.get("cases") if isinstance(session.get("cases"), dict) else {}
    for case_id in CASES:
        record = cases.get(case_id)
        if record is None and case_id not in started:
            continue
        what = f"session {case_id}"
        f.exact(f"{what} settings", _dig(record, "settings"), {**SAMPLER, **SETTINGS[case_id]})
        rendered = _dig(record, "rendered_prefix")
        spec = {
            "prompt_ids": _is_ints,
            "tokenizer_digest": _is_digest,
            "renderer_revision": _is_text,
        }
        if f.fields(f"{what} rendered_prefix", rendered, spec):
            f.exact(f"{what} renderer_revision", rendered["renderer_revision"], RENDERER_REVISION)
            if identities.get("tokenizer_digest") is not None:
                f.exact(
                    f"{what} rendered tokenizer_digest",
                    rendered["tokenizer_digest"],
                    identities["tokenizer_digest"],
                )
    for key, what in (
        ("identity_at_start", "bound runtime identity"),
        ("rng", "RNG state after the frozen reset"),
    ):
        recorded = [c[key] for c in by_label.values() if c.get(key) is not None]
        if any(_conflicts(a, b) for i, a in enumerate(recorded) for b in recorded[:i]):
            f.failed(f"{what} differs between captures")
    return session, captures, by_label


def check_stages(result: dict[str, Any], labels: list[Any], f: Findings) -> None:
    """Operational addendum schedule; a missed deadline is UNRESOLVED, never FAIL."""
    # A null schedule or stage times record is missing evidence (revision 4): no pass.
    schedule = result.get("schedule")
    if schedule is None:
        f.absent("schedule not recorded")
    elif not _same(schedule, SCHEDULE):
        f.absent(f"schedule {_brief(schedule)} differs from the operational addendum")
    marks = result.get("stage_times")
    if marks is None:
        f.absent("stage times not recorded")
        return
    if not isinstance(marks, list) or not all(
        isinstance(m, dict) and _is_text(m.get("stage")) and _is_number(m.get("elapsed_s"))
        for m in marks
    ):
        f.absent("stage times malformed")
        return
    times = [m["elapsed_s"] for m in marks]
    if any(later < earlier for earlier, later in zip(times, times[1:], strict=False)):
        f.absent("stage times are not nondecreasing")
    first: dict[str, dict[str, Any]] = {}
    for mark in marks:
        first.setdefault(mark["stage"], mark)
    absent = [stage for stage in REQUIRED_STAGES if stage not in first]
    if absent:
        f.absent(f"stages not recorded: {absent}")
    for stage, limit in (
        ("pre_session_full_verification_end", "setup_complete_by_s"),
        ("post_session_full_verification_start", "final_verification_start_by_s"),
        ("finalize_start", "finalize_by_s"),
    ):
        if stage in first and first[stage]["elapsed_s"] > SCHEDULE[limit]:
            at = first[stage]["elapsed_s"]
            f.absent(f"{stage} at {at:.3f}s is past {limit} {SCHEDULE[limit]}s")
    starts = [m for m in marks if m["stage"] == "path_start"]
    if [m.get("label") for m in starts] != labels:
        f.absent(f"path starts {[m.get('label') for m in starts]} differ from the captures")
    for mark in starts:
        admitted = mark.get("admitted_s")
        if not _is_number(admitted) or admitted >= SCHEDULE["stop_admitting_forwards_at_s"]:
            f.absent(f"{mark.get('label')}: path admission at {admitted!r}s not evidenced in time")


def check_admission(result: dict[str, Any], admission: bytes | None, f: Findings) -> None:
    """Launch identities bound to the independently identified admission record."""
    if admission is None:
        f.absent("launch identities are not bound to an independently identified admission record")
        return
    try:
        record = json.loads(admission)
    except ValueError as exc:
        f.absent(f"admission record unreadable: {type(exc).__name__}")
        return
    if not isinstance(record, dict):
        f.absent("admission record is not a JSON object")
        return
    context = result.get("run_context")
    spec = {"sha256": _is_sha256, "source": _is_text, "values": _is_record}
    if not f.fields("run_context", context, spec):
        return
    if context["sha256"] != sha256(admission):
        f.absent("result was not produced under the supplied admission record")
        return
    # Compared null-aware and field by field (revision 4): a null copy of a recorded
    # value is incomplete, never a match.
    differs, lacking = _copy_differences(context["values"], record)
    if differs:
        f.failed(f"run_context values differ from the admission record they hash to: {differs}")
    elif lacking:
        f.absent(f"run_context values incomplete: {lacking}")
    absent = [key for key in ADMISSION_FIELDS if record.get(key) in (None, "", [], {})]
    if absent:
        f.absent(f"admission record fields not recorded: {absent}")
    f.exact(
        "admission protocol_document_revision",
        record.get("protocol_document_revision"),
        PROTOCOL_DOCUMENT_REVISION,
    )
    f.exact(
        "admission protocol_body_sha256", record.get("protocol_body_sha256"), PROTOCOL_BODY_SHA256
    )
    named = record.get("v2_scorer_sha256")
    if named is not None and named != own_sha256():
        f.absent("admission names a different scorer (tool mismatch, not a run finding)")
    identities = result.get("identities") if isinstance(result.get("identities"), dict) else {}
    runtime = result.get("runtime") if isinstance(result.get("runtime"), dict) else {}
    for prefix, values, keys in (
        ("identity", identities, ADMITTED_IDENTITIES),
        ("runtime", runtime, ADMITTED_RUNTIME),
    ):
        for key in keys:
            if values.get(key) is not None and record.get(key) is not None:
                if not _same(values[key], record[key]):
                    f.failed(f"{prefix} {key} differs from the admission record")
    observation = result.get("allocation_observation")
    spec = {
        "job_id": _is_text,
        "source": _is_text,
        "modules_in_order": _is_texts,
        "module_source": _is_text,
        "authority": _is_text,
    }
    if f.fields("allocation_observation", observation, spec):
        for key, admitted in (
            ("job_id", "authorized_job_id"),
            ("modules_in_order", "modules_in_order"),
        ):
            if record.get(admitted) is not None and not _same(observation[key], record[admitted]):
                f.failed(f"observed allocation {key} differs from the admission record")


def evidence_kind(result: dict[str, Any], captures: dict[str, dict[str, Any]], f: Findings) -> str:
    """Admitted XPU runtime, explicit synthetic qualification, or neither."""
    ids = {
        _dig(capture, "identity_at_start", "runtime_identity", "runtime_id")
        for capture in captures.values()
    } - {None}
    device = _dig(result, "runtime", "device_type")
    level = result.get("evidence_level")
    if ids <= {MEASURED_RUNTIME_ID} and device in (None, "xpu"):
        if level != MEASURED_EVIDENCE_LEVEL:
            f.absent(f"evidence level is {level!r}, not measured")
        return "admitted runtime"
    if ids == {SYNTHETIC_RUNTIME_ID} and device == "cpu":
        if level != SYNTHETIC_EVIDENCE_LEVEL:
            f.absent(f"synthetic evidence level is {level!r}, not {SYNTHETIC_EVIDENCE_LEVEL!r}")
        return "synthetic qualification"
    f.absent(f"runtime {sorted(map(str, ids))} on {device!r} is neither admitted nor synthetic")
    return "unadmitted runtime"


def score(
    result: dict[str, Any],
    root: Path,
    *,
    integrity_problems: tuple[str, ...] | list[str] = (),
    admission: bytes | None = None,
) -> dict[str, Any]:
    """Score one session's retained evidence; a supported FAIL takes precedence.

    ``integrity_problems`` are the manifest/receipt checks of the caller. Each FAIL
    finding names the files it rests on; it fails the screen only if all of them
    verified. ``admission`` is the independently identified admission record's bytes.
    """
    # Score the retained JSON form (a recorded tuple is a JSON list), so the driver's
    # in-process score and an independent re-score of result.json see the same values.
    result = json.loads(json.dumps(result))
    f = Findings()
    f.integrity.extend(integrity_problems)
    absent = [key for key in RESULT_FIELDS if key not in result]
    if absent:
        f.absent(f"result fields not recorded: {absent}")
    if "protocol" in result:
        f.exact("protocol", result["protocol"], PROTOCOL)
    identities = check_identities(result, f)
    session, captures, by_label = check_session(result, identities, f)
    check_runtime(result, captures, f)
    check_stages(result, [c.get("label") for c in captures if isinstance(c, dict)], f)
    check_admission(result, admission, f)
    boundary = result.get("session_boundary_verification")
    for key in ("pre", "post"):
        state = _state(boundary.get(key, "unobserved")) if isinstance(boundary, dict) else "None"
        if state != "verified":
            f.note(state.startswith("failed"), f"session {key} full verification: {state}")
    if result.get("termination"):
        f.absent(f"termination signal received: {result['termination']}")
    if result.get("driver_failure"):
        f.failed(f"driver identity/structure failure: {result['driver_failure']}")
    reasons = result.get("failure_reasons")
    f.missing.extend(
        f"driver: {reason}"
        for reason in (reasons if isinstance(reasons, list) else [reasons])
        if reason and reason != DRIVER_PENDING_NOTE
    )
    cases: dict[str, tuple[dict[str, Any], Findings]] = {}
    for case_id in CASES:
        cases[case_id] = score_case(case_id, by_label, session, result, root)
        f.fail.extend(cases[case_id][1].fail)
        f.missing.extend(cases[case_id][1].missing)
        f.integrity.extend(cases[case_id][1].integrity)
    kind = evidence_kind(result, by_label, f)
    status, supported, unsupported = verdict(f)
    case_reports = {}
    for case_id, (report, findings) in cases.items():
        held, unheld = split(findings.fail, f.integrity)
        case_reports[case_id] = {
            "fail": held,
            "fail_findings_on_unverified_evidence": unheld,
            "fail_evidence": fail_evidence(findings.fail, f.integrity),
            "missing": findings.missing,
            **report,
        }
    admitted = kind == "admitted runtime"
    return {
        "schema_version": 2,
        "protocol": dict(PROTOCOL),
        "status": status if admitted else SYNTHETIC,
        "synthetic_outcome": None if admitted else status,
        "evidence_kind": kind,
        "fail": supported,
        "fail_findings_on_unverified_evidence": unsupported,
        "fail_evidence": fail_evidence(f.fail, f.integrity),
        "integrity": list(f.integrity),
        "missing": f.missing,
        "cases": case_reports,
        "scorer_sha256": own_sha256(),
        "acceptance": ACCEPTANCE_NOTE,
    }


def downgrade(report: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    """Completion problems found after scoring: recorded as missing; no pass survives."""
    if reasons:
        report["missing"] = [*report.get("missing", []), *reasons]
        for key in ("status", "synthetic_outcome"):
            if report.get(key) == PASS_PENDING:
                report[key] = UNRESOLVED
    return report


def unscored(reason: str) -> dict[str, Any]:
    """The record used when evidence cannot be scored at all."""
    return {
        "schema_version": 2,
        "protocol": dict(PROTOCOL),
        "status": UNRESOLVED,
        "synthetic_outcome": None,
        "evidence_kind": "unscored",
        "fail": [],
        "fail_findings_on_unverified_evidence": [],
        "fail_evidence": [],
        "integrity": [],
        "missing": [reason],
        "cases": {},
        "scorer_sha256": None,
        "acceptance": ACCEPTANCE_NOTE,
    }


def load_evidence(root: Path) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """result.json after verifying every manifest entry; returns problems and strays."""
    try:
        manifest = json.loads(safe_path(root, MANIFEST).read_bytes())
        entries = manifest["files"]
        if not isinstance(entries, list):
            raise TypeError("files is not a list")
    except Exception as exc:
        return None, [f"artifact manifest unreadable: {type(exc).__name__}: {exc}"], []
    problems: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    for entry in entries:
        name = entry.get("relative_path") if isinstance(entry, dict) else None
        if not _is_text(name) or name in records or name in (MANIFEST, RECEIPT, FINALIZING):
            problems.append(f"manifest entry invalid: {_brief(entry)}")
            continue
        records[name] = entry
        try:
            raw = safe_path(root, name).read_bytes()
        except Exception as exc:
            problems.append(f"manifest file unreadable: {name}: {type(exc).__name__}")
            continue
        if len(raw) != entry.get("size_bytes") or sha256(raw) != entry.get("sha256"):
            problems.append(f"manifest integrity mismatch: {name}")
    known = {*records, MANIFEST, RECEIPT, FINALIZING}  # check_receipt reports a marker
    strays = sorted(p.name for p in root.iterdir() if p.name not in known)
    if "result.json" not in records:
        return None, [*problems, "result.json is not in the artifact manifest"], strays
    try:
        result = json.loads(safe_path(root, "result.json").read_bytes())
    except Exception as exc:
        return None, [*problems, f"result.json unreadable: {type(exc).__name__}"], strays
    if not isinstance(result, dict):
        return None, [*problems, "result.json is not a JSON object"], strays
    listed = result.get("artifacts")
    if isinstance(listed, list):
        # Each name is checked before it is a key (revision 4). An invalid or repeated
        # entry is a defect of result.json's own list, so every finding is held back.
        by_name: dict[str, Any] = {}
        for item in listed:
            name = item.get("relative_path") if isinstance(item, dict) else None
            if not _is_text(name) or name in by_name:
                problems.append(
                    f"artifact list mismatch: result.json: invalid entry {_brief(item)}"
                )
                continue
            by_name[name] = item
        for name in sorted(set(by_name) | (set(records) - {"result.json"})):
            if not _same(by_name.get(name), records.get(name)):
                problems.append(f"artifact list mismatch: {name}")
    return result, problems, strays


def check_receipt(root: Path, result: Any) -> tuple[list[str], list[str]]:
    """The finalization receipt: (integrity problems, completion problems).

    A pass needs the receipt the driver confirmed. The in-progress marker must be
    gone, which happens only after the check that follows the receipt write. The
    receipt must hash result.json and the manifest, record no signal and no
    withdrawal, and claim completion within the deadline. Its times must be possible,
    in time, and those of result.json's finalization record and last stage mark. An
    impossible or contradictory record is a completion problem: UNRESOLVED, never FAIL.
    """
    completion: list[str] = []
    if os.path.lexists(root / FINALIZING):
        completion.append("finalization not confirmed: the in-progress marker remains")
    path = root / RECEIPT
    if not path.is_file():
        return [], [*completion, "finalization receipt absent: finalization did not complete"]
    try:
        receipt = json.loads(safe_path(root, RECEIPT).read_bytes())
        if not isinstance(receipt, dict):
            raise TypeError("receipt is not an object")
    except Exception as exc:
        return [], [*completion, f"finalization receipt unreadable: {type(exc).__name__}"]
    integrity: list[str] = []
    for name, key in (("result.json", "result_sha256"), (MANIFEST, "manifest_sha256")):
        recorded = receipt.get(key)
        if recorded is None:  # unrecorded: a completion problem, not a mismatch (revision 4)
            completion.append(f"finalization receipt does not record {key}")
            continue
        try:
            digest = sha256(safe_path(root, name).read_bytes())
        except Exception:
            digest = None
        if recorded != digest:
            integrity.append(f"finalization receipt mismatch: {name}")
    if not _same(receipt.get("schema_version"), 2) or set(receipt) != set(RECEIPT_FIELDS):
        differing = sorted(map(str, set(receipt) ^ set(RECEIPT_FIELDS)))
        completion.append(
            f"finalization receipt is not schema 2: version {receipt.get('schema_version')!r}, "
            f"absent or extra fields {differing}"
        )
    # A signal before or during finalization: either one prevents a pass.
    if "termination" not in receipt:
        completion.append("finalization receipt does not record termination")
    elif receipt["termination"] is not None:
        completion.append(f"finalization receipt records termination {receipt['termination']!r}")
    if receipt.get("withdrawn") is not None:
        completion.append(f"finalization receipt withdrawn: {_brief(receipt['withdrawn'])}")
    if receipt.get("complete_within_deadline") is not True:
        completion.append("finalization receipt does not show completion within the deadline")
    return integrity, [*completion, *receipt_chronology(receipt, result)]


def receipt_chronology(receipt: dict[str, Any], result: Any) -> list[str]:
    """The receipt's times: possible, in time, and those that result.json records."""
    limit = SCHEDULE["finalize_by_s"]
    problems: list[str] = []
    if not _same(receipt.get("finalize_by_s"), limit):
        problems.append(
            f"finalization receipt deadline {receipt.get('finalize_by_s')!r} is not "
            f"finalize_by_s {limit}s"
        )
    keys = ("finalize_start_s", "scored_s", "evidence_written_s")
    times = [receipt.get(key) for key in keys]
    invalid = [
        key
        for key, value in zip(keys, times, strict=True)
        if not (_is_number(value) and value >= 0)
    ]
    if invalid:
        problems.append(
            f"finalization receipt times are not seconds after the job start: {invalid}"
        )
        return problems
    start, scored, written = times
    if not start <= scored <= written:
        problems.append(
            f"finalization receipt chronology impossible: started {start!r}s, scored "
            f"{scored!r}s, evidence written {written!r}s"
        )
    if written > limit:
        problems.append(f"finalization evidence written at {written!r}s, not by {limit}s")
    record = result.get("finalization") if isinstance(result, dict) else None
    if not _same(record, {"start_s": start, "scored_s": scored, "finalize_by_s": limit}):
        problems.append(
            f"finalization receipt times differ from result.json's record {_brief(record)}"
        )
    marks = result.get("stage_times") if isinstance(result, dict) else None
    marks = marks if isinstance(marks, list) else []
    starts = [m for m in marks if isinstance(m, dict) and m.get("stage") == "finalize_start"]
    if not (
        len(starts) == 1 and marks[-1] is starts[0] and _same(starts[0].get("elapsed_s"), start)
    ):
        problems.append("finalization receipt start is not result.json's last stage mark")
    return problems


def read_bounded(path: Path, limit: int = 8 * 1024 * 1024) -> bytes:
    with safe_path(path.parent, path.name).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes")
    return raw


def main(argv: list[str] | None = None) -> int:
    """Exit 1 FAIL-screen, 3 candidate pending independent review, 2 otherwise; never 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--admission-record",
        type=Path,
        help="the admission record identified by the launch packet, outside the evidence",
    )
    parser.add_argument(
        "--external-file",
        action="append",
        default=[],
        help="an unlisted file in the evidence directory identified as an external log",
    )
    args = parser.parse_args(argv)
    # An internal error must not exit 1, which means FAIL-screen.
    try:
        report = evaluate(args)
    except Exception as exc:
        print(f"scorer error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if report is None:
        return 2
    # Delivering the report is part of the run: a failure there is an error, never FAIL.
    try:
        write_report(args.output, report)
        summary = {"status": report["status"], "synthetic_outcome": report["synthetic_outcome"]}
        print(json.dumps(summary))
    except Exception as exc:
        print(f"scorer error: report not delivered: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return {FAIL: 1, PASS_PENDING: 3}.get(report["status"], 2)


def sync_directory(path: Path) -> None:
    """fsync a directory, so the entries created in it are durable."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_report(path: Path, report: dict[str, Any]) -> None:
    """Write the report once and fsync it, then its directory. An existing file is
    never replaced, and a file left by a failed write or sync is removed (this call
    created it)."""
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    target = safe_path(path.parent, path.name)
    stream = target.open("xb")  # FileExistsError leaves an existing report untouched
    try:
        with stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(target.parent)  # inside the cleanup (revision 4)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def evaluate(args: argparse.Namespace) -> dict[str, Any] | None:
    """The CLI report, or None when the output or admission paths are refused."""
    root = safe_path(args.evidence_dir)
    outside = [args.output] + ([args.admission_record] if args.admission_record else [])
    for path in outside:
        if path.resolve().is_relative_to(root.resolve()):
            print(
                "scorer output and admission record must be outside the evidence directory",
                file=sys.stderr,
            )
            return None
    # An admission record that cannot be read is unavailable, like an absent one: the
    # launch identities stay unbound and the evidence is still scored (revision 4).
    admission: bytes | None = None
    unavailable: list[str] = []
    if args.admission_record:
        try:
            admission = read_bounded(args.admission_record)
        except (OSError, ValueError) as exc:
            unavailable.append(f"admission record unreadable: {type(exc).__name__}")
    result, problems, strays = load_evidence(root)
    if result is None:
        report = unscored("; ".join(problems))
    else:
        receipt_integrity, completion = check_receipt(root, result)
        external = set(args.external_file)
        unlisted = [f"unlisted file: {name}" for name in strays if name not in external]
        report = score(
            result,
            root,
            integrity_problems=[*problems, *receipt_integrity, *unlisted],
            admission=admission,
        )
        downgrade(report, completion)
        embedded = (
            result.get("screen_score") if isinstance(result.get("screen_score"), dict) else {}
        )
        report["embedded_screen_status"] = embedded.get("status")
        report["embedded_synthetic_outcome"] = embedded.get("synthetic_outcome")
        # Synthetic evidence always has the same status, so the outcome is compared too.
        report["embedded_status_matches"] = (
            embedded.get("status"),
            embedded.get("synthetic_outcome"),
        ) == (report["status"], report["synthetic_outcome"])
        report["external_files"] = sorted(external & set(strays))
    downgrade(report, unavailable)
    report["unlisted_files"] = strays
    return report


if __name__ == "__main__":
    raise SystemExit(main())
