#!/usr/bin/env python3
"""Offline scorer for the U2 BF16 first-step screen (candidate protocol v2.1).

A pure function of retained evidence: ``result.json`` plus its hashed sidecars.
It cannot award acceptance. Its best status is a PASS-screen candidate pending
independent review, and evidence that is not from the admitted XPU runtime is
labelled synthetic whatever its numbers say.

Per case, with BF16 logits and FP64 confidences compared in FP64:
S = max|O0-O1|, H = max|P0-P1|, G = max over P0-O0, P0-O1, P1-O0, P1-O1, and
T = min(2*max(S, floor), 2*B). Gates are G <= T and H <= T; calibration is valid
only if S <= 2B. An observed cross or PRISM-self exceedance is FAIL-screen even
when the calibration evidence is incomplete.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from src.backends.u2_checkpoint import SOURCE_REVISION, safe_path, sha256
from tools.parity import u2_text as v1
from torch import Tensor

PROTOCOL = {"id": "u2-bf16-first-step-screen", "version": "v2.1"}
CASES = ("short_final_block", "empty_user")
LABELS = ("O0", "P0", "P1", "O1")
FAIL = "FAIL-screen"
UNRESOLVED = "UNRESOLVED"
PASS_PENDING = "PASS-screen-pending-independent-review"
SYNTHETIC = "SYNTHETIC-QUALIFICATION-ONLY"
MEASURED_RUNTIME_ID = "strict-local-u2-v1"
V1_EVALUATOR_SHA256 = "74366e7678bbefa3d6b7ffd54b76478759e76f6bed07140cee9a8cd961ec691e"
VOCAB = 157184
MASK = 156895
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
# v1 BF16 tolerances: reported as diagnostics only, never gates.
V1_TOLERANCES = {
    "logits": {"atol": 0.02, "rtol": 0.02},
    "confidence": {"atol": 0.002, "rtol": 0.02},
}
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
# Written by the driver for every result and capture; an absent field is missing evidence.
RESULT_FIELDS = (
    "evidence_level",
    "failure_reasons",
    "driver_failure",
    "identities",
    "runtime",
    "session",
    "session_boundary_verification",
    "termination",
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
MASK_RECORD_FIELDS = ("shape", "dtype", "byte_order", "size_bytes", "sha256")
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
ACCEPTANCE_NOTE = "independent Evaluation review required; this scorer cannot award acceptance"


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
            record["violations"].append(
                {
                    "pair": name,
                    "max_abs": pair["max_abs"],
                    "limit": limit,
                    "limit_kind": record["limit_kind"],
                    "location": pair["location"],
                }
            )
    if s is not None and s > cap:
        record["missing"].append(f"{quantity} calibration invalid: S={s!r} > 2B={cap!r}")
    return record


def _note(problems: dict[str, list[str]], failing: bool, message: str) -> None:
    problems["fail" if failing else "missing"].append(message)


def _state(value: Any) -> str:
    return str(value.get("result", "unobserved")) if isinstance(value, dict) else str(value)


def _tensor(
    root: Path, record: dict[str, Any], problems: dict[str, list[str]], what: str
) -> Tensor | None:
    try:
        return v1.read_tensor(root, record)
    except Exception as exc:
        problems["missing"].append(f"{what} unreadable: {type(exc).__name__}: {exc}")
        return None


def _sidecar(
    root: Path,
    call: dict[str, Any],
    key: str,
    expected: tuple[str, list[int]],
    problems: dict[str, list[str]],
    what: str,
) -> Tensor | None:
    """Load one retained tensor after checking its recorded dtype and shape."""
    record = call.get(key)
    if not isinstance(record, dict):
        problems["missing"].append(f"{what} not retained")
        return None
    observed = (record.get("dtype"), record.get("shape"))
    if None in observed:
        problems["missing"].append(f"{what} dtype or shape not recorded")
        return None
    if observed != expected:
        problems["fail"].append(f"{what} is {observed[0]} {observed[1]}; expected {expected}")
        return None
    return _tensor(root, record, problems, what)


def check_capture(
    case_id: str,
    suffix: str,
    capture: dict[str, Any],
    root: Path,
    problems: dict[str, list[str]],
    values: dict[str, dict[str, Tensor]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Checks for one execution; returns its comparable inputs and discrete record."""
    label = f"{case_id}-{suffix}"
    fail, missing = problems["fail"], problems["missing"]
    path = "oracle" if suffix[0] == "O" else "prism"
    rows, quota = first_step_quota(case_id)
    absent = [key for key in CAPTURE_FIELDS if key not in capture]
    if absent:
        missing.append(f"{label}: capture fields not recorded: {absent}")
    identity = (capture.get("case_id"), capture.get("path"), capture.get("repetition"))
    if identity != (case_id, path, int(suffix[1])):
        missing.append(f"{label}: capture metadata {identity} differs from the frozen sequence")
    request = capture.get("request") or {}
    if any(request.get(key) != value for key, value in SETTINGS[case_id].items()):
        missing.append(f"{label}: request settings differ from the frozen v1 settings")
    rng = capture.get("rng") or {}
    if rng.get("seed") != SEED or not rng.get("state_sha256s"):
        missing.append(f"{label}: RNG reset to seed {SEED} not evidenced")
    if not capture.get("probe_complete") or capture.get("stop") != "probe_stop":
        missing.append(
            f"{label}: first-step probe incomplete "
            f"({capture.get('stop')}: {capture.get('exception')})"
        )
    if capture.get("instrumentation_error"):
        missing.append(f"{label}: instrumentation error: {capture['instrumentation_error']}")
    restored = capture.get("context_before") == capture.get("context_after")
    if capture.get("context_restored") is not True or not restored:
        missing.append(f"{label}: grad/inference/autocast/tracer context not restored")
    usage = capture.get("observed_usage") or {}
    if usage.get("second_invocation_attempts"):
        complete = bool(capture.get("first_step_complete"))
        _note(
            problems,
            not complete,
            f"{label}: second model invocation attempted {'after' if complete else 'before'} "
            "first-step completion (refused, not executed)",
        )
    missing.extend(f"{label}: refused: {reason}" for reason in capture.get("refusals") or [])
    unbound = capture.get("binding_checks_without_forward")
    if unbound:
        failed = any(_state(v).startswith("failed") for v in unbound.values())
        _note(problems, failed, f"{label}: binding checks without a forward: {unbound}")
    if path == "prism":
        receipt = capture.get("prism_control_receipt") or {}
        calls_seen = (receipt.get("usage") or {}).get("observed_model_calls")
        if calls_seen != 1 or receipt.get("error_code") != "runtime_interrupted":
            missing.append(f"{label}: PRISM control receipt does not show one interrupted call")
        if receipt.get("finish_reason") in ("eoa", "length"):
            missing.append(f"{label}: probe stop reported as a completion terminal")
    calls = capture.get("calls") or []
    if len(calls) != 1:
        _note(problems, len(calls) > 1, f"{label}: {len(calls)} forwards recorded; exactly 1")
    if not calls:
        return None
    call = calls[0]
    if not call.get("start_observed") or not call.get("return_observed") or call.get("exception"):
        missing.append(f"{label}: forward did not return: {call.get('exception')}")
    position = (call.get("call_index"), call.get("block_index"), call.get("step_index"))
    if None in position:
        missing.append(f"{label}: call/block/step indices not recorded")
    elif position != (0, 0, 0):
        fail.append(f"{label}: capture is not call 0 at block 0, step 0")
    checks = call.get("binding_checks") or {}
    for key in ("before", "after", "output_identity"):
        state = _state(checks.get(key, "unobserved"))
        if state != "verified":
            _note(problems, state.startswith("failed"), f"{label}: per-forward {key}: {state}")
    hooks = call.get("global_module_hooks")
    if not isinstance(hooks, dict) or not hooks:
        missing.append(f"{label}: global module hook registries not observed")
    elif any(hooks.values()):
        fail.append(f"{label}: global module hooks present at model entry: {hooks}")
    for key in ("model_entry", "attention_backend", "input_layouts", "output_layout", "timing"):
        if not call.get(key):
            missing.append(f"{label}: {key} not recorded")
    logits = _sidecar(
        root, call, "raw_logits", ("torch.bfloat16", [rows, VOCAB]), problems, f"{label}: logits"
    )
    ties: list[list[int]] | None = None
    if logits is not None:
        bad = int((~torch.isfinite(logits)).sum())
        if bad:
            fail.append(f"{label}: {bad} nonfinite raw logits")
        else:
            values["logits"][suffix] = logits
            wide = logits.to(torch.float64)
            ties = [torch.nonzero(row == row.max()).flatten().tolist() for row in wide]
    # Only a recorded step value can show a violation; an unrecorded one is missing.
    step = {key: call[key] for key in STEP_FIELDS if call.get(key) is not None}
    if "post_selection_ids" not in step:
        missing.append(f"{label}: first sampler step not observed")
    elif len(step) < len(STEP_FIELDS):
        absent = [key for key in STEP_FIELDS if key not in step]
        missing.append(f"{label}: first-step fields not recorded: {absent}")
    if "transfer_quota" in step and step["transfer_quota"] != quota:
        fail.append(f"{label}: first-step quota {step['transfer_quota']} != frozen {quota}")
    expected = ("torch.float64", [rows])
    candidate = _sidecar(
        root,
        call,
        "candidate_confidence_fp64",
        expected,
        problems,
        f"{label}: candidate confidence",
    )
    selection = _sidecar(
        root,
        call,
        "selection_confidence_fp64",
        expected,
        problems,
        f"{label}: selection confidence",
    )
    if candidate is not None:
        if not bool(torch.isfinite(candidate).all()):
            fail.append(f"{label}: nonfinite candidate confidence")
            candidate = None
        else:
            values["confidence"][suffix] = candidate
    if call.get("input_ids") is None or type(call.get("code_start")) is not int:
        missing.append(f"{label}: input IDs or code start not recorded")
        return None
    try:
        inputs = torch.tensor(call["input_ids"], dtype=torch.long)
    except (TypeError, ValueError, RuntimeError) as exc:
        missing.append(f"{label}: input IDs unreadable: {type(exc).__name__}")
        return None
    start = call["code_start"]
    if inputs.ndim != 3 or inputs.shape[0] != 1 or inputs.shape[2] != 8 or start < 0:
        fail.append(f"{label}: input IDs are not [1, L, 8] with a code start")
        return None
    current = inputs[0, start:, 0]
    if current.numel() != rows:
        fail.append(f"{label}: current block has {current.numel()} rows; expected {rows}")
        return None
    eligible = current == MASK
    selected = step.get("selected_absolute_indices")
    relative: list[int] | None = None
    if isinstance(selected, list) and all(type(i) is int for i in selected):
        relative = [i - start for i in selected]
    elif selected is not None:
        fail.append(f"{label}: reveal indices are not a list of integers: {selected!r}")
    valid = (
        relative is not None
        and len(relative) == len(set(relative)) == quota
        and all(0 <= r < rows and bool(eligible[r]) for r in relative)
    )
    if relative is not None and not valid:
        fail.append(f"{label}: invalid reveal indices {selected} for quota {quota}")
    if candidate is not None and selection is not None:
        if not torch.equal(selection[eligible], candidate[eligible]):
            fail.append(f"{label}: selection confidence differs from candidate on eligible rows")
        if not bool(torch.isneginf(selection[~eligible]).all()):
            fail.append(f"{label}: ineligible rows are not excluded from selection")
        if valid:
            chosen = torch.zeros(rows, dtype=torch.bool)
            chosen[relative] = True
            rest = selection[eligible & ~chosen]
            if rest.numel() and float(selection[chosen].min()) < float(rest.max()):
                fail.append(f"{label}: reveals are not a top-{quota} set of actual confidence")
    candidates = step.get("candidate_ids")
    candidates_ok = (
        isinstance(candidates, list)
        and len(candidates) == rows
        and all(type(c) is int for c in candidates)
    )
    if candidates is not None and not candidates_ok:
        fail.append(f"{label}: candidate IDs are not one integer per current-block row")
    elif (
        candidates_ok
        and ties is not None
        and any(c not in t for c, t in zip(candidates, ties, strict=True))
    ):
        fail.append(f"{label}: candidate IDs are not argmax ties of the retained logits")
    post = step.get("post_selection_ids")
    if post is not None and valid and candidates_ok:
        revealed = inputs.clone()
        for r in relative:
            revealed[0, start + r, :] = candidates[r]
        try:
            observed = torch.tensor(post, dtype=torch.long)
        except (TypeError, ValueError, RuntimeError):
            observed = None
        if observed is None or observed.shape != revealed.shape:
            fail.append(f"{label}: post-selection IDs are not a [1, L, 8] integer record")
        elif not torch.equal(observed, revealed):
            fail.append(f"{label}: post-selection IDs are not the 8-codebook reveal of candidates")
    reconstruction = call.get("diagnostic_candidate_confidence")
    recon_diff = None
    if candidate is not None and isinstance(reconstruction, list) and len(reconstruction) == rows:
        recon = torch.tensor(reconstruction, dtype=torch.float64)
        if bool(torch.isfinite(recon).all()):
            recon_diff = float((candidate - recon).abs().max())
    margins = call.get("near_tie_margins") or {}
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
        "synchronized_forward_ns": (call.get("timing") or {}).get("synchronized_forward_ns"),
    }
    # Recorded values only: a field this execution did not record is left out, so it is
    # reported missing by the comparison rather than compared as a different value.
    comparable = {key: call[key] for key in SEMANTIC_FIELDS if key in call}
    mask = call.get("attention_mask")
    if isinstance(mask, dict) and all(k in mask for k in MASK_RECORD_FIELDS):
        comparable["attention_mask"] = {k: mask[k] for k in MASK_RECORD_FIELDS}
    layouts = call.get("input_layouts")
    if isinstance(layouts, dict) and layouts:
        comparable["input_layouts"] = {
            name: {k: record.get(k) for k in ("shape", "dtype", "device", "python_type", "value")}
            for name, record in sorted(layouts.items())
        }
    output = call.get("output_layout")
    if isinstance(output, dict) and output:
        comparable["output"] = {k: output.get(k) for k in ("shape", "dtype", "device")}
    entry = call.get("model_entry")
    if isinstance(entry, dict) and "autocast" in entry:
        comparable["autocast"] = entry["autocast"]
    backend = call.get("attention_backend")
    if isinstance(backend, dict) and "effective_hf_attn_implementation" in backend:
        comparable["attention_implementation"] = backend["effective_hf_attn_implementation"]
    return comparable, discrete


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


def score_case(case_id: str, captures: dict[str, dict[str, Any]], root: Path) -> dict[str, Any]:
    problems: dict[str, list[str]] = {"fail": [], "missing": []}
    values: dict[str, dict[str, Tensor]] = {q: {} for q in QUANTITIES}
    comparable: dict[str, dict[str, Any]] = {}
    discrete: dict[str, dict[str, Any]] = {}
    for suffix in LABELS:
        label = f"{case_id}-{suffix}"
        capture = captures.get(label)
        if capture is None:
            problems["missing"].append(f"{label}: capture absent")
            continue
        checked = check_capture(case_id, suffix, capture, root, problems, values)
        if checked is not None:
            comparable[suffix], discrete[suffix] = checked
    # Only recorded values are compared; an unrecorded value is missing, not different.
    for key in dict.fromkeys(key for record in comparable.values() for key in record):
        present = {s: r[key] for s, r in comparable.items() if key in r}
        absent = [s for s in comparable if s not in present]
        if absent:
            problems["missing"].append(f"{case_id}: {key} not observed for {absent}")
        reference = next(iter(present), None)
        for suffix, value in present.items():
            if value != present[reference]:
                problems["fail"].append(
                    f"{case_id}: {suffix} {key} differs from {reference} (comparability)"
                )
    gates = {q: gate(case_id, q, values[q]) for q in QUANTITIES}
    for quantity, record in gates.items():
        problems["missing"].extend(f"{case_id}: {m}" for m in record["missing"])
        problems["fail"].extend(
            f"{case_id}: {quantity} {v['pair']} max |diff| {v['max_abs']!r} > "
            f"{v['limit_kind']} {v['limit']!r} at {v['location']}"
            for v in record["violations"]
        )
    return {
        "fail": problems["fail"],
        "missing": problems["missing"],
        "gates": gates,
        "discrete": discrete_report(case_id, discrete),
        "v1_bf16_tolerance_diagnostics": v1_diagnostics(values),
    }


def score(
    result: dict[str, Any], root: Path, *, integrity_problems: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Score one session's retained evidence; FAIL takes precedence over UNRESOLVED.

    A FAIL needs evidence that verifies: with integrity problems (retained bytes that
    differ from their manifest), failure findings are reported but the outcome is
    UNRESOLVED, because altered evidence is not an observation of the run.
    """
    fail: list[str] = []
    missing: list[str] = [f"evidence integrity: {problem}" for problem in integrity_problems]
    absent = [key for key in RESULT_FIELDS if key not in result]
    if absent:
        missing.append(f"result fields not recorded: {absent}")
    session = result.get("session") or {}
    captures = session.get("captures") or []
    by_label: dict[str, dict[str, Any]] = {}
    for capture in captures:
        label = capture.get("label")
        if label in by_label:
            fail.append(f"{label}: duplicate capture (retry or reordering)")
        by_label.setdefault(label, capture)
    expected = [f"{case}-{suffix}" for case in CASES for suffix in LABELS]
    order = [capture.get("label") for capture in captures]
    if order != expected[: len(order)]:
        missing.append(f"capture order {order} differs from the frozen sequence")
    if len(captures) != len(expected):
        missing.append(f"{len(captures)} of {len(expected)} captures retained")
    indices = [capture.get("sequence_index") for capture in captures]
    if indices != list(range(len(captures))):
        missing.append(f"capture sequence indices {indices} differ from their order")
    if session.get("stopped_early"):
        missing.append(f"session stopped early: {session['stopped_early']}")
    if result.get("termination"):
        missing.append(f"termination signal received: {result['termination']}")
    starts = [capture.get("identity_at_start") for capture in captures]
    if any(item is None for item in starts):
        missing.append("bound runtime identity not recorded for every capture")
    recorded = [item for item in starts if item is not None]
    if any(item != recorded[0] for item in recorded[1:]):
        fail.append("bound runtime identity differs between captures")
    boundary = result.get("session_boundary_verification") or {}
    for key in ("pre", "post"):
        state = _state(boundary.get(key, "unobserved"))
        if state != "verified":
            _note(
                {"fail": fail, "missing": missing},
                state.startswith("failed"),
                f"session {key} full verification: {state}",
            )
    identity = result.get("identities") or {}
    runtime = result.get("runtime") or {}
    missing.extend(
        f"identity field missing: {key}"
        for key in REQUIRED_IDENTITY_FIELDS + V2_IDENTITY_FIELDS
        if key not in identity
    )
    missing.extend(
        f"runtime field missing: {key}" for key in REQUIRED_RUNTIME_FIELDS if key not in runtime
    )
    if "prism_tree_clean" in identity and identity["prism_tree_clean"] is not True:
        missing.append("PRISM tree was not clean")
    frozen = {
        "v1_evaluator_sha256": V1_EVALUATOR_SHA256,
        "v2_scorer_sha256": own_sha256(),
        "acceptance_sha256": v1.ACCEPTANCE_SHA256,
        "oracle_revision": SOURCE_REVISION,
    }
    missing.extend(
        f"identity {key} differs from the value frozen in this scorer"
        for key, value in frozen.items()
        if key in identity and identity[key] != value
    )
    if result.get("driver_failure"):
        fail.append(f"driver identity/structure failure: {result['driver_failure']}")
    missing.extend(
        f"driver: {reason}"
        for reason in result.get("failure_reasons") or []
        if reason != "independent Evaluation acceptance pending"
    )
    cases = {case: score_case(case, by_label, root) for case in CASES}
    for report in cases.values():
        fail.extend(report["fail"])
        missing.extend(report["missing"])
    runtime_ids = {
        ((capture.get("identity_at_start") or {}).get("runtime_identity") or {}).get("runtime_id")
        for capture in captures
    }
    synthetic = any(r != MEASURED_RUNTIME_ID for r in runtime_ids) or (
        runtime.get("device_type", "xpu") != "xpu"
    )
    if not synthetic and result.get("evidence_level") != "measured":
        missing.append(f"evidence level is {result.get('evidence_level')!r}, not measured")
    unverified = bool(fail and integrity_problems)
    outcome = (
        UNRESOLVED if unverified else FAIL if fail else UNRESOLVED if missing else PASS_PENDING
    )
    return {
        "schema_version": 1,
        "protocol": dict(PROTOCOL),
        "status": SYNTHETIC if synthetic else outcome,
        "synthetic_outcome": outcome if synthetic else None,
        "evidence_kind": "synthetic or unadmitted runtime" if synthetic else "admitted runtime",
        "fail": fail,
        "fail_findings_on_unverified_evidence": unverified,
        "missing": missing,
        "cases": cases,
        "scorer_sha256": own_sha256(),
        "acceptance": ACCEPTANCE_NOTE,
    }


def unscored(reason: str) -> dict[str, Any]:
    """The record used when evidence cannot be scored at all."""
    return {
        "schema_version": 1,
        "protocol": dict(PROTOCOL),
        "status": UNRESOLVED,
        "synthetic_outcome": None,
        "evidence_kind": "unscored",
        "fail": [],
        "fail_findings_on_unverified_evidence": False,
        "missing": [reason],
        "cases": {},
        "scorer_sha256": None,
        "acceptance": ACCEPTANCE_NOTE,
    }


def load_evidence(root: Path) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """result.json after verifying every manifest entry; returns problems and strays."""
    try:
        manifest = json.loads(safe_path(root, "artifact-manifest.json").read_bytes())
        entries = list(manifest["files"])
    except Exception as exc:
        return None, [f"artifact manifest unreadable: {type(exc).__name__}: {exc}"], []
    problems: list[str] = []
    listed = {"artifact-manifest.json"}
    for entry in entries:
        name = entry.get("relative_path")
        listed.add(name)
        try:
            raw = safe_path(root, name).read_bytes()
        except Exception as exc:
            problems.append(f"manifest file unreadable: {name}: {type(exc).__name__}")
            continue
        if len(raw) != entry.get("size_bytes") or sha256(raw) != entry.get("sha256"):
            problems.append(f"manifest integrity mismatch: {name}")
    strays = sorted(path.name for path in root.iterdir() if path.name not in listed)
    if "result.json" not in listed:
        return None, [*problems, "result.json is not in the artifact manifest"], strays
    try:
        result = json.loads(safe_path(root, "result.json").read_bytes())
    except Exception as exc:
        return None, [*problems, f"result.json unreadable: {type(exc).__name__}"], strays
    return result, problems, strays


def main(argv: list[str] | None = None) -> int:
    """Exit 1 FAIL-screen, 3 candidate pending independent review, 2 otherwise; never 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    root = safe_path(args.evidence_dir)
    if args.output.absolute().is_relative_to(root.absolute()):
        print("scorer output must be outside the evidence directory", file=sys.stderr)
        return 2
    result, problems, strays = load_evidence(root)
    if result is None:
        report = unscored("; ".join(problems))
    else:
        report = score(result, root, integrity_problems=tuple(problems))
        embedded = result.get("screen_score") or {}
        report["embedded_screen_status"] = embedded.get("status")
        report["embedded_synthetic_outcome"] = embedded.get("synthetic_outcome")
        # Synthetic evidence always has the same status, so the outcome is compared too.
        report["embedded_status_matches"] = (
            embedded.get("status"),
            embedded.get("synthetic_outcome"),
        ) == (report["status"], report["synthetic_outcome"])
    report["unlisted_files"] = strays
    v1.write_json(args.output, report)
    print(
        json.dumps({"status": report["status"], "synthetic_outcome": report["synthetic_outcome"]})
    )
    return {FAIL: 1, PASS_PENDING: 3}.get(report["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
