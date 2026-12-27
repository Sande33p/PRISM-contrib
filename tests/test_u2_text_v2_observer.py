"""U2 v2 first-step screen: actual generators around a synthetic BF16 model, CPU only.

Set U2_PINNED_SOURCE_DIR to an already available read-only pinned oracle checkout
to run the generator tests. No weights, downloads or accelerators are used, and
every score produced here must be labelled SYNTHETIC-QUALIFICATION-ONLY.

Results use the explicit synthetic-qualification schema: frozen identities carry
their frozen values, launch identities come from a synthetic admission record, and
the runtime is the synthetic CPU one, so no synthetic score can pass for a real one.
"""

import hashlib
import importlib
import json
import math
import os
import shutil
import signal
import sys
import time
import types
from pathlib import Path

import pytest
import torch
from src.backends.text_contracts import RuntimeIdentity, TextRequest
from src.backends.u2_checkpoint import CHECKPOINT_REVISION, BoundCheckpoint, CheckpointError
from src.backends.u2_preflight import SOURCE_HASHES, SOURCE_REVISION, preflight_u2
from src.backends.u2_text_renderer import RenderedTextPrompt
from src.backends.u2_text_runtime import EOA, MASK, LocalModelSpec
from tools.parity import u2_text as v1
from tools.parity import u2_text_v2 as v2
from tools.parity import u2_text_v2_score as scorer

from test_u2_preflight import bundle as _bundle
from test_u2_text_renderer import SPECIALS

bundle = _bundle
FIXTURE = Path(__file__).parent / "fixtures/u2_aurora_text_parity_v1.json"
VOCAB = 157184
LABELS = [f"{case}-{suffix}" for case in scorer.CASES for suffix in scorer.LABELS]
INDEX = {label: index for index, label in enumerate(LABELS)}
COMPARED = (
    "sequence_length",
    "code_start",
    "input_ids",
    "type_ids",
    "turn_ids",
    "block_ids",
    "is_clean",
    "position_ids",
    "transfer_quota",
    "selected_absolute_indices",
    "candidate_ids",
    "candidate_confidence",
    "post_selection_ids",
)
COMMIT = "0" * 40  # what the driver tests' git stand-in reports for commit and tree
# A synthetic admission record with every admitted field; the launch packet names
# the real one, and the independent re-score is given its bytes.
ADMISSION = {
    "prism_commit": COMMIT,
    "prism_tree": COMMIT,
    "acceptance_document_revision": "00000000-0000-4000-8000-000000000001",
    "oracle_instrumentation_diff_and_review": "synthetic: no oracle instrumentation diff",
    "modules_in_order": ["frameworks/2025.3.1"],
    "authorized_job_id": "1.synthetic",
    "execution_allocation": {"nodes": 1},
    "imported_source_manifest": "source-manifest.json",
    "imported_source_manifest_sha256": "1" * 64,
    "protocol_document_revision": scorer.PROTOCOL_DOCUMENT_REVISION,
    "protocol_body_sha256": scorer.PROTOCOL_BODY_SHA256,
    "operational_addendum_revision": "00000000-0000-4000-8000-000000000002",
    "operational_addendum_sha256": "2" * 64,
    "v2_observer_sha256": v2.code_hashes()["v2_observer_sha256"],
    "v2_scorer_sha256": scorer.own_sha256(),
}
ADMISSION_RAW = json.dumps(ADMISSION, sort_keys=True).encode()


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(2, before))
    yield
    torch.set_num_threads(before)


@pytest.fixture
def generator(monkeypatch):
    location = os.environ.get("U2_PINNED_SOURCE_DIR")
    if not location:
        pytest.skip("actual pinned source must be supplied locally; no download permitted")
    source = Path(location)
    for name, digest in SOURCE_HASHES.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    previous = {k: v for k, v in sys.modules.items() if k.split(".")[0] in ("utils", "generators")}
    for name in previous:
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(source))
    try:
        module = importlib.import_module("generators.text_understanding_generator")
        assert Path(module.__file__).resolve().is_relative_to(source.resolve())
        yield module
    finally:
        for name in list(sys.modules):
            if name.split(".")[0] in ("utils", "generators"):
                del sys.modules[name]
        sys.modules.update(previous)


@pytest.fixture
def report(bundle):
    source, checkpoint, requirements = bundle
    config = json.loads((checkpoint / "config.json").read_bytes())
    config["vocab_size"] = VOCAB
    (checkpoint / "config.json").write_text(json.dumps(config))
    return preflight_u2(source, checkpoint, requirements)


class Plan:
    """Per-execution behaviour held by identity, so binding snapshots ignore it."""

    def __init__(self, perturb=None, on_call=None):
        self.perturb = perturb or {}
        self.on_call = on_call
        self.modes = []


class SyntheticConfig:
    _attn_implementation = "sdpa"

    def to_dict(self):
        return {"model_type": "synthetic_u2", "vocab_size": VOCAB}


class SyntheticU2(torch.nn.Module):
    """BF16 logits: row r wins at column 101 + r with logit 8 - r; column 100 is 0."""

    def __init__(self, plan):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.config = SyntheticConfig()
        self.plan = plan

    def forward(self, x, types, *, attention_mask, infer_mmu, is_clean, position_ids):
        index = len(self.plan.modes)
        self.plan.modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        if self.plan.on_call is not None:
            self.plan.on_call(index)
        n = int(((types == 3) & (is_clean == 0)).sum())
        logits = torch.full((n, VOCAB), -20.0)
        logits[:, 100] = 0.0
        for row in range(n):
            logits[row, 101 + row] = 8.0 - row
        for row, column, delta in self.plan.perturb.get(index, ()):
            logits[row, column] += delta
        return logits.to(torch.bfloat16)


class SyntheticTokenizer:
    vocab_size = 157177

    def __init__(self, digest):
        self.tokenizer = object()
        self.tokenizer_digest = digest

    def verify_binding(self):
        return None

    def render(self, *, system_prompt, user_text):
        ids = (41, 42, 43) if user_text else (41, 42)
        # The frozen renderer revision, as the bound renderer reports it.
        return RenderedTextPrompt(ids, self.tokenizer_digest, scorer.RENDERER_REVISION)


def make_bound(report, plan, runtime_id=scorer.SYNTHETIC_RUNTIME_ID):
    # prompt_vocab_size stays unset: the runtime requires it to equal the preflight
    # tokenizer vocabulary, and the synthetic tokenizer bundle has only 18 tokens.
    spec = LocalModelSpec(
        RuntimeIdentity(runtime_id, SOURCE_REVISION, report.tokenizer_digest, VOCAB, EOA, MASK),
        SPECIALS,
        torch.bfloat16,
        torch.device("cpu"),
        report.max_position_embeddings,
    )
    tokenizer = SyntheticTokenizer(report.tokenizer_digest)
    provenance = {"synthetic": "no checkpoint loaded", "strict_load": "synthetic"}
    return BoundCheckpoint(SyntheticU2(plan).eval(), spec, tokenizer, provenance)


def run(tmp_path, generator, report, plan=None, *, bound=None, clock=None, session=None):
    bound = bound or make_bound(report, plan or Plan())
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    session = v2.new_session() if session is None else session
    clock = clock or v2.StageClock(time.time())
    fixture = json.loads(FIXTURE.read_bytes())
    v2.run_session(bound, generator, report, fixture, root, clock, session)
    return bound, root, session


def synthetic_result(session, root):
    """A completed session under the explicit synthetic-qualification schema.

    Frozen identities carry their frozen values, launch identities and allocation the
    synthetic admission record's, and every other field a well-formed synthetic value.
    """
    rendered = session["cases"][scorer.CASES[0]]["rendered_prefix"]
    identities = dict(scorer.FROZEN_IDENTITIES)
    identities.update({key: ADMISSION[key] for key in scorer.ADMITTED_IDENTITIES})
    identities.update(
        prism_tree_clean=True,
        oracle_imported_code_manifest=[
            {"path": name, "sha256": digest, "bytes": 1} for name, digest in SOURCE_HASHES.items()
        ],
        checkpoint_shard_sha256s={"model-00001-of-00001.safetensors": "3" * 64},
        checkpoint_index_sha256="4" * 64,
        checkpoint_config_sha256="5" * 64,
        checkpoint_bundled_code_sha256s={"modeling_llada2_moe.py": "6" * 64},
        strict_load_key_shape_dtype_report={"synthetic": "no checkpoint loaded"},
        loaded_model_binding_provenance={"synthetic": "no checkpoint loaded"},
        tokenizer_digest=rendered["tokenizer_digest"],
        tokenizer_artifact_sha256s={"tokenizer.json": "7" * 64},
        tokenizer_binding_provenance={"synthetic": "synthetic tokenizer"},
        tokenizer_mutation_check="synthetic: binding verified at every forward",
    )
    captures = session["captures"]
    runtime = {
        "python_version": "synthetic",
        "platform": "synthetic",
        "package_versions": dict.fromkeys(
            ("torch", "transformers", "safetensors", "numpy"), "synthetic"
        ),
        "device_type": "cpu",
        "device_index": 0,
        "device_identity": "synthetic cpu",
        "dtype": "bfloat16",
        **{key: ADMISSION[key] for key in scorer.ADMITTED_RUNTIME},
        "attention_backend": {
            "effective_hf_attn_implementation": "sdpa",
            "kernel_selection": "synthetic",
        },
        "deterministic_settings": {"algorithms_enabled": False},
        "seed_and_rng_state_hashes": [{"label": c["label"], **c["rng"]} for c in captures],
    }
    stages = [{"stage": stage, "elapsed_s": 0.0} for stage in scorer.REQUIRED_STAGES[:5]]
    for capture in captures:
        stages.append(
            {"stage": "path_start", "elapsed_s": 0.0, "label": capture["label"], "admitted_s": 0.0}
        )
        stages.append({"stage": "path_end", "elapsed_s": 0.0, "label": capture["label"]})
    stages += [{"stage": stage, "elapsed_s": 0.0} for stage in scorer.REQUIRED_STAGES[5:]]
    return {
        "protocol": dict(scorer.PROTOCOL),
        "evidence_level": scorer.SYNTHETIC_EVIDENCE_LEVEL,
        "status": "incomplete",
        "failure_reasons": [],
        "driver_failure": None,
        "identities": identities,
        "runtime": runtime,
        "schedule": dict(scorer.SCHEDULE),
        "stage_times": stages,
        "session": session,
        "session_boundary_verification": {
            "pre": {"result": "verified"},
            "post": {"result": "verified"},
        },
        "termination": None,
        "artifacts": v2.artifact_records(root),
        "run_context": {
            "sha256": hashlib.sha256(ADMISSION_RAW).hexdigest(),
            "source": "synthetic admission record",
            "values": dict(ADMISSION),
        },
        "allocation_observation": {
            "job_id": ADMISSION["authorized_job_id"],
            "source": "synthetic",
            "modules_in_order": ADMISSION["modules_in_order"],
            "module_source": "synthetic",
            "authority": "synthetic observation; authorizes nothing",
        },
    }


def score(result, root, **kwargs):
    """The scorer, given the admission record's bytes unless told otherwise."""
    kwargs.setdefault("admission", ADMISSION_RAW)
    return scorer.score(result, root, **kwargs)


def outcome(scored):
    """Synthetic evidence is always labelled synthetic; its outcome is what is tested."""
    assert scored["status"] == scorer.SYNTHETIC, "synthetic evidence presented as real"
    return scored["synthetic_outcome"]


def altered(result, path, value):
    """A JSON copy of ``result`` with the field at ``path`` set to ``value``."""
    copy = json.loads(json.dumps(result))
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return copy


def finalized(result, root, clock=None, termination=None):
    """The driver's finalization, journaling into the result's stage times."""
    clock = clock or v2.StageClock(time.time())
    assert result["stage_times"].pop()["stage"] == "finalize_start"  # the driver marks it
    clock.marks = result["stage_times"]
    result["artifacts"] = []  # the driver lists the evidence files itself
    return v2.finalize(result, root, clock, termination, ADMISSION_RAW)


def rescore(tmp_path, root, name, *extra, admission=True):
    """The scorer CLI on retained evidence: (exit code, report or None)."""
    record = tmp_path / "admission-record.json"
    if not record.exists():
        record.write_bytes(ADMISSION_RAW)
    output = tmp_path / f"{name}.json"
    argv = ["--evidence-dir", str(root), "--output", str(output), *extra]
    if admission:
        argv += ["--admission-record", str(record)]
    code = scorer.main(argv)
    return code, (json.loads(output.read_bytes()) if output.exists() else None)


def offsets(case, **deltas):
    """Add each delta to row 0, column 100 of the named execution's logits."""
    return {INDEX[f"{case}-{suffix}"]: [(0, 100, delta)] for suffix, delta in deltas.items()}


def assert_pass_candidate(scored):
    """The synthetic pass candidate: nothing failed, missing or unverified."""
    detail = scored["fail"] + scored["missing"] + scored["integrity"]
    assert outcome(scored) == scorer.PASS_PENDING, detail


def assert_unresolved(scored, context=None):
    """Missing or unverified evidence: UNRESOLVED, without any failure finding."""
    unverified = scored["fail_findings_on_unverified_evidence"]
    assert scored["fail"] == unverified == [], (context, scored["fail"], unverified)
    assert outcome(scored) == scorer.UNRESOLVED, context


def assert_failed(scored, context=None):
    assert outcome(scored) == scorer.FAIL, (context, scored["missing"])


CALL = ("calls", 0)


def at(label, *path):
    """The result path of a field in the named execution's capture."""
    return ("session", "captures", INDEX[label], *path)


def test_each_actual_generator_stops_after_its_first_step(tmp_path, generator, report):
    plan = Plan()
    _, root, session = run(tmp_path, generator, report, plan)
    captures = session["captures"]
    assert [c["label"] for c in captures] == LABELS and session["stopped_early"] is None
    for capture in captures:
        detail = {key: capture.get(key) for key in ("stop", "exception", "refusals")}
        detail["receipt"] = (capture.get("prism_control_receipt") or {}).get("error_code")
        detail["binding"] = capture["binding_checks_without_forward"]
        assert capture["stop"] == "probe_stop", (capture["label"], detail)
    assert len(plan.modes) == 8  # one actual forward per execution, never a second
    # Oracle under no_grad and PRISM under inference_mode, seen at actual model entry.
    assert plan.modes == [(False, False), (False, True), (False, True), (False, False)] * 2
    assert sys.gettrace() is None
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    for capture in captures:
        rows, quota = scorer.first_step_quota(capture["case_id"])
        call = capture["calls"][0]
        # Every capture and call field the scorer requires is recorded.
        assert set(scorer.CAPTURE_FIELDS) <= set(capture), capture["label"]
        assert set(scorer.CALL_SPEC) <= set(call), capture["label"]
        assert capture["stop"] == "probe_stop" and capture["probe_complete"]
        assert capture["first_step_complete"] and capture["context_restored"]
        assert capture["instrumentation_error"] is None and capture["refusals"] == []
        assert capture["observed_usage"]["forward_starts"] == 1
        assert capture["observed_usage"]["forward_returns"] == 1
        assert capture["observed_usage"]["second_invocation_attempts"] == 0
        assert call["binding_checks"] == dict.fromkeys(
            ("before", "after", "output_identity"), "verified"
        )
        assert not any(call["global_module_hooks"].values())
        assert call["model_entry"]["tracer_active"]
        assert call["transfer_quota"] == quota
        assert len(call["selected_absolute_indices"]) == quota
        assert call["raw_logits"]["dtype"] == "torch.bfloat16"
        assert call["raw_logits"]["shape"] == [rows, VOCAB]
        for key in ("candidate_confidence_fp64", "selection_confidence_fp64"):
            assert (call[key]["dtype"], call[key]["shape"]) == ("torch.float64", [rows])
            assert v1.read_tensor(root, call[key]).dtype == torch.float64
        assert call["output_layout"]["dtype"] == "torch.bfloat16"
        assert call["timing"]["synchronized_forward_ns"] > 0
        assert (root / f"{capture['label']}-trace.json").is_file()
        if capture["path"] == "prism":
            receipt = capture["prism_control_receipt"]
            assert receipt["error_code"] == "runtime_interrupted"
            assert receipt["usage"]["observed_model_calls"] == 1
    scored = score(synthetic_result(session, root), root)
    assert scored["evidence_kind"] == "synthetic qualification"
    assert_pass_candidate(scored)
    for case in scored["cases"].values():
        for record in case["gates"].values():
            assert record["S"] == record["H"] == record["G"] == 0.0
            assert record["calibration_valid"] and record["violations"] == []


# Redundant copies: optional, but a recorded copy must agree (see the copy checks in
# test_recorded_values_outside_the_protocol_fail). status is the driver's summary.
NOT_GATING = {
    "status",
    *(
        f"calls.0.{key}"
        for key in (
            "candidate_confidence",
            "case_id",
            "label",
            "observed_candidate_ids",
            "path",
            "repetition",
        )
    ),
}
# Records entered key by key; any other record (hash maps, provenance records, the
# allocation, the PRISM receipt) is compared or format-checked whole, so it is deleted
# whole, as are lists.
IDENTITY_RECORDS = ("oracle_six_file_manifest", "special_token_ids")
RUNTIME_RECORDS = ("package_versions", "attention_backend", "deterministic_settings")
RESULT_RECORDS = ("protocol", "schedule", "allocation_observation", "session_boundary_verification")
CAPTURE_RECORDS = (
    "request",
    "identity_at_start",
    "rng",
    "context_before",
    "context_after",
    "observed_usage",
)


def key_paths(record, prefix):
    """The path of every key in ``record`` and in the records nested inside it."""
    paths = []
    for key, value in record.items():
        paths.append((*prefix, key))
        if isinstance(value, dict):
            paths += key_paths(value, (*prefix, key))
    return paths


def deletion_paths(result):
    paths = [(key,) for key in result]
    for name, records in (("identities", IDENTITY_RECORDS), ("runtime", RUNTIME_RECORDS)):
        paths += [(name, key) for key in result[name]]
        paths += [(name, key, inner) for key in records for inner in result[name][key]]
    for name in RESULT_RECORDS:
        paths += key_paths(result[name], (name,))
    paths += [("run_context", key) for key in result["run_context"]]
    paths += [("run_context", "values", key) for key in result["run_context"]["values"]]
    session = result["session"]
    paths += [("session", key) for key in session]
    paths += key_paths(session["cases"], ("session", "cases"))
    for label in ("short_final_block-O0", "empty_user-P1"):
        capture = session["captures"][INDEX[label]]
        paths += [at(label, key) for key in capture]
        for name in CAPTURE_RECORDS:
            paths += key_paths(capture[name], at(label, name))
        paths += key_paths(capture["calls"][0], at(label, *CALL))
    return paths


def display(path):
    return ".".join(map(str, path[3:] if path[:2] == ("session", "captures") else path))


def test_absent_evidence_is_never_scored_as_a_failure(tmp_path, generator, report):
    """Delete each recorded field in turn: never FAIL, and UNRESOLVED unless a copy."""
    _, root, session = run(tmp_path, generator, report)
    result = json.loads(json.dumps(synthetic_result(session, root)))
    assert_pass_candidate(score(result, root))
    paths = deletion_paths(result)
    failed, unnoticed = {}, set()
    for path in paths:
        damaged = json.loads(json.dumps(result))
        target = damaged
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
        scored = score(damaged, root)
        findings = scored["fail"] + scored["fail_findings_on_unverified_evidence"]
        if findings:
            failed[display(path)] = findings
        elif outcome(scored) == scorer.PASS_PENDING:
            unnoticed.add(display(path))
    assert len(paths) > 600, len(paths)
    assert failed == {}
    assert unnoticed == NOT_GATING


def test_a_field_absent_from_every_capture_is_unresolved(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    for key in ("position_ids", "type_ids", "attention_mask", "near_tie_margins", "allocator"):
        damaged = json.loads(json.dumps(result))
        for capture in damaged["session"]["captures"]:
            del capture["calls"][0][key]
        assert_unresolved(score(damaged, root), key)


def test_frozen_identities_absent_are_unresolved_and_other_values_fail(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    assert_pass_candidate(score(result, root))
    for key, frozen in scorer.FROZEN_IDENTITIES.items():
        assert_unresolved(score(altered(result, ("identities", key), None), root), key)
        other = {"changed": 1} if isinstance(frozen, dict) else "0" * 64
        assert_failed(score(altered(result, ("identities", key), other), root), key)
    for key in scorer.IDENTITY_FORMATS:
        assert_failed(score(altered(result, ("identities", key), []), root), key)
    assert_failed(score(altered(result, ("identities", "prism_commit"), "abc"), root))
    scored = score(altered(result, ("identities", "prism_tree_clean"), False), root)
    assert "PRISM tree was not clean" in scored["fail"]


def rebound(result, drop=(), **changes):
    """``result`` as produced under an admission record with ``changes``: (result, bytes)."""
    record = {k: v for k, v in {**ADMISSION, **changes}.items() if k not in drop}
    raw = json.dumps(record, sort_keys=True).encode()
    copy = json.loads(json.dumps(result))
    copy["run_context"] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": "synthetic admission record",
        "values": record,
    }
    return copy, raw


def test_launch_identities_bind_to_an_independent_admission_record(tmp_path, generator, report):
    assert set(ADMISSION) == set(scorer.ADMISSION_FIELDS) == set(v2.REQUIRED_CONTEXT)
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    # Not bound to an identified admission record: missing, never FAIL.
    for admission in (None, b"{}", b"[]", b"not json", ADMISSION_RAW + b" "):
        assert_unresolved(score(result, root, admission=admission), admission)
    # The run's identities, runtime or observed allocation against the record: FAIL.
    for changes in (
        {"prism_commit": "1" * 40},
        {"prism_tree": "1" * 40},
        {"authorized_job_id": "2.other"},
        {"execution_allocation": {"nodes": 2}},
        {"modules_in_order": ["other/1"]},
        {"protocol_body_sha256": "0" * 64},
        {"operational_addendum_sha256": "9" * 64},
        {"v2_observer_sha256": "8" * 64},
    ):
        damaged, raw = rebound(result, **changes)
        assert_failed(score(damaged, root, admission=raw), changes)
    # A record without a field binds nothing for it.
    damaged, raw = rebound(result, drop=("operational_addendum_sha256",))
    scored = score(damaged, root, admission=raw)
    assert_unresolved(scored)
    assert any("admission record fields not recorded" in item for item in scored["missing"])
    # Run-context values that differ from the bytes they hash: FAIL.
    damaged, raw = rebound(result)
    damaged["run_context"]["values"]["authorized_job_id"] = "2.other"
    assert_failed(score(damaged, root, admission=raw))
    # Another scorer named by run and record alike is a tool mismatch, not a finding;
    # a run under a scorer other than the admitted one is FAIL.
    named = altered(result, ("identities", "v2_scorer_sha256"), "8" * 64)
    damaged, raw = rebound(named, v2_scorer_sha256="8" * 64)
    assert_unresolved(score(damaged, root, admission=raw))
    damaged, raw = rebound(result, v2_scorer_sha256="8" * 64)
    assert_failed(score(damaged, root, admission=raw))


def test_recorded_values_outside_the_protocol_fail(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    rows, _ = scorer.first_step_quota("short_final_block")
    call = at("short_final_block-O1", *CALL)
    for path, value in (
        (("protocol", "version"), "v2.0"),
        (("runtime", "dtype"), "float16"),
        (("runtime", "deterministic_settings", "algorithms_enabled"), True),
        (("runtime", "attention_backend", "effective_hf_attn_implementation"), "eager"),
        ((*call, "model_entry", "deterministic_algorithms"), True),
        ((*call, "attention_backend", "effective_hf_attn_implementation"), "eager"),
        # Diagnostics are recomputed from the verified logits and candidate file.
        ((*call, "argmax_ties"), [[0]] * rows),
        ((*call, "diagnostic_candidate_ids"), [0] * rows),
        ((*call, "diagnostic_candidate_confidence"), [0.5] * rows),
        ((*call, "near_tie_margins", "argmax"), [0.0] * rows),
        (
            (*call, "near_tie_margins", "selection_boundary"),
            {"kth": 0.5, "next": 0.25, "gap": 0.25},
        ),
        ((*call, "selection_boundary_ties"), [0]),
        # Redundant copies are optional, but a recorded copy must agree.
        ((*call, "candidate_confidence"), [0.5] * rows),
        ((*call, "observed_candidate_ids"), [0] * rows),
        ((*call, "label"), "empty_user-O1"),
        ((*call, "case_id"), "empty_user"),
        ((*call, "path"), "prism"),
        ((*call, "repetition"), 0),
        # The runtime's RNG receipts are required, and each must agree with its capture.
        (("runtime", "seed_and_rng_state_hashes", 0, "state_sha256s", "cpu"), "0" * 64),
    ):
        assert_failed(score(altered(result, path, value), root), path[-1])
    # Only an observed binding change fails; an interrupted or skipped check is missing.
    for path, value, failing in (
        (("session_boundary_verification", "pre"), {"result": "failed: CheckpointError: x"}, True),
        (("session_boundary_verification", "post"), "failed: CheckpointError: x", True),
        (("session_boundary_verification", "post"), {"result": "error: OSError: x"}, False),
        (
            ("session_boundary_verification", "post"),
            "skipped: termination requested (SIGTERM)",
            False,
        ),
        (
            ("session_boundary_verification", "post"),
            {"result": "interrupted before completion", "start_s": 1.0},
            False,
        ),
        ((*call, "binding_checks", "before"), "failed: CheckpointError: x", True),
        ((*call, "binding_checks", "after"), "error: TerminationRequested: SIGTERM", False),
    ):
        scored = score(altered(result, path, value), root)
        (assert_failed if failing else assert_unresolved)(scored, (path[-1], value))
    # Synthetic evidence is never scored as a measured run.
    for level in (scorer.MEASURED_EVIDENCE_LEVEL, "proposed", None):
        assert_unresolved(score(altered(result, ("evidence_level",), level), root), level)
    scored = score(altered(result, ("runtime", "device_type"), "xpu"), root)
    assert scored["evidence_kind"] == "unadmitted runtime"
    assert_failed(scored)  # the captures were bound on the CPU


def test_null_records_are_unresolved_and_malformed_labels_fail(tmp_path, generator, report):
    """Revision 4 (Copilot review of revision 3): a null record is unrecorded, never a pass.

    A recorded record of the wrong form is FAIL, never an uncaught error. Each runtime
    RNG receipt and the PRISM receipt's runtime identity are checked field by field.
    """
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    assert_pass_candidate(score(result, root))
    rngs = ("runtime", "seed_and_rng_state_hashes")
    last = len(LABELS) - 1
    prism = at("short_final_block-P0")
    identity = (*prism, "prism_control_receipt", "identity")
    capture = result["session"]["captures"][INDEX["short_final_block-P0"]]
    bound = capture["identity_at_start"]["runtime_identity"]
    partial = {key: value for key, value in bound.items() if key != "vocab_size"}
    for path, value in (
        (at("short_final_block-O0", *CALL), None),
        (("session", "captures", last), None),
        (("schedule",), None),
        (("stage_times",), None),
        ((*rngs, 0, "label"), None),
        ((*rngs, 0), {"label": LABELS[0]}),
        ((*rngs, 0, "seed"), None),
        (identity, {}),
        (identity, partial),
    ):
        assert_unresolved(score(altered(result, path, value), root), (path, value))
    hashes = result["runtime"]["seed_and_rng_state_hashes"]
    contradicting = altered(hashes[0], ("state_sha256s", "cpu"), "0" * 64)
    for path, value in (
        (at("short_final_block-O0", *CALL), "x"),
        (("session", "captures", last, "label"), [LABELS[last]]),
        ((*rngs, 0, "label"), [LABELS[0]]),
        # Every copy is checked: a contradicting copy is not hidden by a later one, and
        # a copy for no capture still has the frozen seed and form.
        (rngs, [contradicting, *hashes]),
        (rngs, [*hashes, {**hashes[0], "label": "unlisted", "seed": 7}]),
        (identity, {**bound, "unlisted": 1}),
        (identity, "x"),
    ):
        assert_failed(score(altered(result, path, value), root), (path, value))


def test_a_null_runtime_rng_receipt_is_unresolved_and_the_others_still_checked(
    tmp_path, generator, report
):
    """Revision 5 (review r4, R4-2): a null RNG receipt copy is unrecorded, not malformed.

    The other copies are still checked: a contradicting or malformed copy beside the null
    one is FAIL, and so is a verified failure elsewhere.
    """
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    rngs = ("runtime", "seed_and_rng_state_hashes")
    hashes = result["runtime"]["seed_and_rng_state_hashes"]
    nulled = altered(result, (*rngs, 0), None)
    scored = score(nulled, root)
    assert_unresolved(scored)
    for message in (
        "runtime RNG receipt 0 not recorded",
        f"runtime RNG receipts not recorded for {[LABELS[0]]}",
    ):
        assert message in scored["missing"], scored["missing"]
    contradicting = altered(hashes[1], ("state_sha256s", "cpu"), "0" * 64)
    for value in (
        [None, contradicting, *hashes[2:]],
        [None, "x", *hashes[1:]],
        ["x", *hashes[1:]],
        [None, *hashes[1:], {**hashes[0], "label": "unlisted", "seed": 7}],
    ):
        assert_failed(score(altered(result, rngs, value), root), value[:2])
    assert_failed(score(altered(nulled, ("runtime", "dtype"), "float16"), root))


def test_an_unavailable_autocast_mode_is_unresolved_and_its_reason_never_compared(
    tmp_path, generator, report
):
    """Revision 5 (review r4, R4-1): v2.1 requires the autocast mode observed.

    The ``unavailable`` form keeps the query's failure as a diagnostic: the mode is
    missing evidence, in one capture or in all, and the reason is never compared as a
    mode. An observed mode that differs, or a verified failure elsewhere, is FAIL.
    """
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    assert_pass_candidate(score(result, root))
    entry = (*CALL, "model_entry", "autocast")
    mode = result["session"]["captures"][0]["calls"][0]["model_entry"]["autocast"]
    assert set(mode) == {"device_type", "enabled", "dtype"}  # the synthetic run observes it

    def unavailable(reason):
        return {"device_type": mode["device_type"], "unavailable": reason}

    one = altered(result, at(LABELS[0], *entry), unavailable("query failed"))
    scored = score(one, root)
    assert_unresolved(scored)
    unobserved = f"{LABELS[0]}: call.model_entry.autocast not observed: 'query failed'"
    assert unobserved in scored["missing"], scored["missing"]
    same = different = contexts = result
    for index, label in enumerate(LABELS):
        same = altered(same, at(label, *entry), unavailable("query failed"))
        different = altered(different, at(label, *entry), unavailable(f"reason {index}"))
        for side in ("context_before", "context_after"):
            contexts = altered(contexts, at(label, side, "autocast"), unavailable(side))
    for name, edited in (("same", same), ("different", different), ("contexts", contexts)):
        assert_unresolved(score(edited, root), name)
    for edited in (
        altered(result, at(LABELS[0], *entry, "enabled"), not mode["enabled"]),
        altered(result, at(LABELS[0], *entry, "dtype"), "torch.float16"),
        altered(one, at(LABELS[1], *entry, "dtype"), "torch.float16"),
        altered(one, ("runtime", "dtype"), "float16"),
        altered(different, ("runtime", "dtype"), "float16"),
    ):
        assert_failed(score(edited, root))


def test_the_measured_runtime_identity_on_cpu_is_not_admitted(tmp_path, generator, report):
    bound = make_bound(report, Plan(), runtime_id=scorer.MEASURED_RUNTIME_ID)
    _, root, session = run(tmp_path, generator, report, bound=bound)
    scored = score(synthetic_result(session, root), root)
    assert scored["evidence_kind"] == "unadmitted runtime"
    assert_unresolved(scored)
    assert any("neither admitted nor synthetic" in item for item in scored["missing"])


def test_first_forward_matches_the_v1_runner_first_call(tmp_path, generator, report):
    bound, _, session = run(tmp_path, generator, report)
    captures = {c["label"]: c for c in session["captures"]}
    v1_root = tmp_path / "v1"
    v1_root.mkdir()
    cases = {case["id"]: case for case in json.loads(FIXTURE.read_bytes())["cases"]}
    for case in (cases[case_id] for case_id in scorer.CASES):
        rendered = bound.tokenizer.render(
            system_prompt=case["system_prompt"], user_text=case["user_text"]
        )
        settings = case["settings"]
        keys = ("seed", "block_size", "steps_per_block", "max_new_tokens", "max_model_calls")
        request = TextRequest(
            request_id=f"{case['id']}-0",
            prompt_ids=rendered.prompt_ids,
            tokenizer_digest=report.tokenizer_digest,
            **{key: settings[key] for key in keys},
        )
        for path, suffix in (("oracle", "O0"), ("prism", "P0")):
            label = f"{case['id']}-{path}"
            full = v1.run_path(bound, generator, report, request, path, v1_root, label)
            expected, actual = full["calls"][0], captures[f"{case['id']}-{suffix}"]["calls"][0]
            for key in COMPARED:
                assert actual[key] == expected[key], (case["id"], path, key)
            for key in ("attention_mask", "raw_logits"):
                assert actual[key]["sha256"] == expected[key]["sha256"], (case["id"], key)


def test_same_repetition_pairs_pass_while_a_cross_repetition_pair_fails(
    tmp_path, generator, report
):
    case = "short_final_block"
    plan = Plan(offsets(case, O1=0.0625, P0=0.125, P1=0.1875))
    _, root, session = run(tmp_path, generator, report, plan)
    scored = score(synthetic_result(session, root), root)
    record = scored["cases"][case]["gates"]["logits"]
    assert (record["S"], record["T"], record["H"]) == (0.0625, 0.125, 0.0625)
    assert record["pairs"]["G:P0-O0"]["max_abs"] == record["T"]  # exactly T passes
    assert record["pairs"]["G:P1-O1"]["max_abs"] == record["T"]
    assert [v["pair"] for v in record["violations"]] == ["G:P1-O0"]
    assert record["pairs"]["G:P1-O0"]["location"] == [0, 100]
    assert_failed(scored)
    assert scored["cases"]["empty_user"]["fail"] == []


def test_prism_self_disagreement_fails(tmp_path, generator, report):
    plan = Plan(offsets("short_final_block", P1=0.5))
    _, root, session = run(tmp_path, generator, report, plan)
    scored = score(synthetic_result(session, root), root)
    record = scored["cases"]["short_final_block"]["gates"]["logits"]
    assert record["H"] == 0.5 and record["T"] == 0.04
    assert "H" in [v["pair"] for v in record["violations"]]
    assert_failed(scored)


def test_invalid_calibration_without_an_observed_failure_is_unresolved(tmp_path, generator, report):
    case = "empty_user"  # 2B for logits is 0.453125
    plan = Plan(offsets(case, O1=0.5, P0=0.25, P1=0.25))
    _, root, session = run(tmp_path, generator, report, plan)
    scored = score(synthetic_result(session, root), root)
    record = scored["cases"][case]["gates"]["logits"]
    assert record["S"] == 0.5 and record["calibration_valid"] is False
    assert record["limit_applied"] == 0.453125 and record["violations"] == []
    assert any("calibration invalid" in item for item in scored["missing"])
    assert_unresolved(scored)


def gate_findings(items):
    """(case, quantity, pair) of each gate finding among ``items``, sorted."""
    found = []
    for item in items:
        if " max |diff| " in item:
            case, quantity, pair = item.split()[:3]
            found.append((case.removesuffix(":"), quantity, pair))
    return sorted(found)


def flagged(*names):
    """Integrity problems for the named evidence files, as a manifest check reports them."""
    return [f"manifest integrity mismatch: {name}" for name in names]


GATED_PAIRS = ("H", "G:P0-O0", "G:P0-O1", "G:P1-O0", "G:P1-O1")
GATE_FILE_NAMES = {"logits": "logits", "confidence": "candidate-confidence"}


def findings_for(quantity, *pairs):
    """short_final_block's gate findings for ``pairs``, as ``gate_findings`` lists them."""
    return sorted(("short_final_block", quantity, pair) for pair in pairs)


def test_a_violation_needing_T_is_unverified_unless_O0_and_O1_verify(tmp_path, generator, report):
    """P0 and P1 logits 0.125 either side of O0 = O1: S = 0, so T = 0.04, far below 2B = 1.5.

    Every gated pair, H and the four cross-pairs, is then a violation that needs T.
    """
    plan = Plan(offsets("short_final_block", P0=0.125, P1=-0.125))
    _, root, session = run(tmp_path, generator, report, plan)
    result = synthetic_result(session, root)
    scored = score(result, root)
    record = scored["cases"]["short_final_block"]["gates"]["logits"]
    assert (record["S"], record["T"], record["cap_2B"], record["H"]) == (0.0, 0.04, 1.5, 0.25)
    assert {v["pair"]: (v["proved_by"], v["rests_on"]) for v in record["violations"]} == {
        "H": ("T from S", ["O0", "P0", "P1", "O1"]),
        "G:P0-O0": ("T from S", ["O0", "P0", "O1"]),
        "G:P0-O1": ("T from S", ["O0", "P0", "O1"]),
        "G:P1-O0": ("T from S", ["O0", "P1", "O1"]),
        "G:P1-O1": ("T from S", ["O0", "P1", "O1"]),
    }
    assert scored["cases"]["short_final_block"]["gates"]["confidence"]["violations"] == []
    assert_failed(scored)
    every = findings_for("logits", *GATED_PAIRS)
    assert gate_findings(scored["fail"]) == every
    # Either O0 or O1 unverified: S is unknown, so no violation below 2B is proved.
    for suffix in ("O0", "O1"):
        problems = flagged(f"short_final_block-{suffix}-0-logits.bin")
        scored = score(result, root, integrity_problems=problems)
        assert scored["fail"] == [], suffix
        unverified = scored["fail_findings_on_unverified_evidence"]
        assert gate_findings(unverified) == every, suffix
        assert outcome(scored) == scorer.UNRESOLVED
    # A file a violation does not rest on leaves it proved.
    problems = flagged("short_final_block-O1-0-candidate-confidence.bin")
    scored = score(result, root, integrity_problems=problems)
    assert_failed(scored)
    assert gate_findings(scored["fail"]) == every
    # One PRISM execution unverified: the other's pairs with O0 and O1 stand.
    for suffix, other in (("P0", "P1"), ("P1", "P0")):
        problems = flagged(f"short_final_block-{suffix}-0-logits.bin")
        scored = score(result, root, integrity_problems=problems)
        assert_failed(scored, suffix)
        standing = findings_for("logits", f"G:{other}-O0", f"G:{other}-O1")
        assert gate_findings(scored["fail"]) == standing, suffix
        held = findings_for("logits", "H", f"G:{suffix}-O0", f"G:{suffix}-O1")
        unverified = scored["fail_findings_on_unverified_evidence"]
        assert gate_findings(unverified) == held, suffix


def test_a_violation_above_2B_needs_only_its_own_pair(tmp_path, generator, report):
    # 1.75 below the others, above 2B = 1.5; lowering a non-winning logit keeps the
    # confidence ranks, so the selection and its boundary hold.
    plan = Plan(offsets("short_final_block", P0=-1.75))
    _, root, session = run(tmp_path, generator, report, plan)
    result = synthetic_result(session, root)
    record = score(result, root)["cases"]["short_final_block"]["gates"]["logits"]
    assert {v["pair"]: (v["proved_by"], v["rests_on"]) for v in record["violations"]} == {
        "H": ("cap 2B", ["P0", "P1"]),
        "G:P0-O0": ("cap 2B", ["O0", "P0"]),
        "G:P0-O1": ("cap 2B", ["P0", "O1"]),
    }
    # O1 unverified: S is unknown, but H and P0-O0 exceed 2B whatever S is.
    scored = score(result, root, integrity_problems=flagged("short_final_block-O1-0-logits.bin"))
    assert_failed(scored)
    assert gate_findings(scored["fail"]) == findings_for("logits", "H", "G:P0-O0")
    unverified = scored["fail_findings_on_unverified_evidence"]
    assert gate_findings(unverified) == findings_for("logits", "G:P0-O1")


def test_confidence_violations_rest_on_the_confidence_files_that_set_S(tmp_path, generator, report):
    # The lowest-ranked row of P0 and P1: logits 1.25 and 0.625 off (H 0.625), FP64
    # confidence about 0.0163 and 0.0057 off (H about 0.0105). Every gated pair of both
    # quantities lies between T (0.04 and 0.004) and 2B (1.5 and about 0.0715), and the
    # row stays lowest-ranked, so the selection holds.
    deltas = {"P0": 1.25, "P1": 0.625}
    plan = Plan({INDEX[f"short_final_block-{s}"]: [(3, 100, d)] for s, d in deltas.items()})
    _, root, session = run(tmp_path, generator, report, plan)
    result = synthetic_result(session, root)
    scored = score(result, root)
    gates = scored["cases"]["short_final_block"]["gates"]
    for quantity in scorer.QUANTITIES:
        violations = gates[quantity]["violations"]
        proved_by = {v["pair"]: v["proved_by"] for v in violations}
        assert proved_by == dict.fromkeys(GATED_PAIRS, "T from S"), quantity
        location = {"logits": [3, 100], "confidence": [3]}[quantity]
        assert all(v["location"] == location for v in violations), quantity
    assert_failed(scored)
    every = {quantity: findings_for(quantity, *GATED_PAIRS) for quantity in scorer.QUANTITIES}
    both = sorted(every["logits"] + every["confidence"])
    assert gate_findings(scored["fail"]) == both
    # O0's or O1's file for one quantity unverified: only that quantity loses its S,
    # and every violation of the other quantity stands.
    for suffix in ("O0", "O1"):
        for quantity, other in (("logits", "confidence"), ("confidence", "logits")):
            context = (suffix, quantity)
            name = GATE_FILE_NAMES[quantity]
            problems = flagged(f"short_final_block-{suffix}-0-{name}.bin")
            scored = score(result, root, integrity_problems=problems)
            assert_failed(scored, context)
            assert gate_findings(scored["fail"]) == every[other], context
            unverified = scored["fail_findings_on_unverified_evidence"]
            assert gate_findings(unverified) == every[quantity], context
    # Both of O1's files unverified: nothing is proved.
    problems = flagged(*(f"short_final_block-O1-0-{n}.bin" for n in GATE_FILE_NAMES.values()))
    scored = score(result, root, integrity_problems=problems)
    assert scored["fail"] == [] and outcome(scored) == scorer.UNRESOLVED
    assert gate_findings(scored["fail_findings_on_unverified_evidence"]) == both


BOUNDARY = ("near_tie_margins", "selection_boundary")


def test_null_selection_boundary_values_are_unresolved_and_malformed_ones_fail(
    tmp_path, generator, report
):
    """Every first step here has a selection boundary, so its values are required."""
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    for nulls in (None, {"kth": None, "next": None, "gap": None}):
        damaged = json.loads(json.dumps(result))
        for capture in damaged["session"]["captures"]:
            capture["calls"][0]["near_tie_margins"]["selection_boundary"] = nulls
        scored = score(damaged, root)
        assert_unresolved(scored, nulls)
        assert sum("selection boundary" in item for item in scored["missing"]) == len(LABELS)
    boundary = at("empty_user-P1", *CALL, *BOUNDARY)
    for key in ("kth", "next", "gap"):
        assert_unresolved(score(altered(result, (*boundary, key), None), root), key)
        for value in ("0.5", True, math.nan, math.inf, [0.5]):
            assert_failed(score(altered(result, (*boundary, key), value), root), (key, value))
    assert_failed(score(altered(result, boundary, [0.5, 0.25, 0.25]), root))


@pytest.mark.parametrize("suffix", ["O0", "P0"])
def test_nonfinite_logits_fail_on_either_path(tmp_path, generator, report, suffix):
    plan = Plan(offsets("short_final_block", **{suffix: math.nan}))
    _, root, session = run(tmp_path, generator, report, plan)
    capture = session["captures"][INDEX[f"short_final_block-{suffix}"]]
    assert not capture["probe_complete"] and len(plan.modes) == 8
    scored = score(synthetic_result(session, root), root)
    assert any("nonfinite" in item for item in scored["fail"]), scored["fail"]
    assert_failed(scored)


def test_hook_added_after_binding_is_refused_before_any_forward(tmp_path, generator, report):
    plan = Plan()
    bound = make_bound(report, plan)
    handle = bound.model.register_forward_hook(lambda *args: None)
    try:
        _, root, session = run(tmp_path, generator, report, bound=bound)
    finally:
        handle.remove()
    assert plan.modes == []
    for capture in session["captures"]:
        assert capture["binding_checks_without_forward"]["before"].startswith("failed")
    assert_failed(score(synthetic_result(session, root), root))


def test_global_module_hook_is_recorded_and_fails(tmp_path, generator, report):
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *args: None)
    try:
        _, root, session = run(tmp_path, generator, report)
    finally:
        handle.remove()
    for capture in session["captures"]:
        assert capture["calls"][0]["global_module_hooks"]["_global_forward_hooks"] == 1
    assert_failed(score(synthetic_result(session, root), root))


def test_every_recorded_hook_registry_exists_in_this_torch():
    assert v2._GLOBAL_HOOK_REGISTRIES == scorer.GLOBAL_HOOK_REGISTRIES
    assert set(v2.global_module_hooks()) == set(scorer.GLOBAL_HOOK_REGISTRIES)


def test_second_invocation_is_refused_unexecuted_without_the_stop(
    tmp_path, generator, report, monkeypatch
):
    monkeypatch.setattr(v2.FirstStepObservations, "trace", v1.Observations.trace)
    plan = Plan()
    _, root, session = run(tmp_path, generator, report, plan)
    assert len(plan.modes) == 8
    for capture in session["captures"]:
        assert capture["observed_usage"]["forward_starts"] == 1
        assert capture["observed_usage"]["second_invocation_attempts"] == 1
        assert capture["refusals"] == ["second model invocation"]
        assert capture["exception"].startswith("SecondInvocationRefused")
        assert capture["first_step_complete"] and not capture["probe_complete"]
    assert sys.gettrace() is None
    assert_unresolved(score(synthetic_result(session, root), root))


class Ticks:
    """Monotonic time that jumps to the stop-admission deadline after ``limit`` reads."""

    def __init__(self, limit):
        self.limit, self.reads = limit, 0

    def __call__(self):
        self.reads += 1
        return 0.0 if self.reads <= self.limit else 2700.0


def test_admission_deadline_refuses_the_forward_and_stops_the_session(tmp_path, generator, report):
    origin = time.time()
    # Reads: clock start, session admission, path_start mark, then forward admission.
    clock = v2.StageClock(origin, wall=lambda: origin, monotonic=Ticks(3))
    plan = Plan()
    _, root, session = run(tmp_path, generator, report, plan, clock=clock)
    assert plan.modes == [] and len(session["captures"]) == 1
    first = session["captures"][0]
    assert first["refusals"] == ["stop-admission deadline"]
    assert first["exception"].startswith("AdmissionClosed")
    assert session["stopped_early"].startswith("short_final_block-P0 not started")
    assert_unresolved(score(synthetic_result(session, root), root))


def test_sigterm_mid_forward_keeps_partial_evidence_then_finalizes(tmp_path, generator, report):
    def on_call(index):
        if index == 2:
            os.kill(os.getpid(), signal.SIGTERM)

    termination = v2.Termination()
    session = v2.new_session()
    termination.install()
    try:
        with pytest.raises(v2.TerminationRequested):
            run(tmp_path, generator, report, Plan(on_call=on_call), session=session)
    finally:
        termination.restore()
    assert sys.gettrace() is None and torch.is_grad_enabled()
    root = tmp_path / "evidence"
    assert [c["label"] for c in session["captures"]] == LABELS[:3]
    interrupted = session["captures"][2]
    assert interrupted["exception"] == "TerminationRequested: SIGTERM"
    assert (root / "short_final_block-P1-trace.json").is_file()
    result = synthetic_result(session, root)
    receipt = finalized(result, root, termination=termination)
    assert result["termination"] == "SIGTERM" and result["status"] == "synthetic-qualification-only"
    assert_unresolved(result["screen_score"])
    assert receipt["termination"] == "SIGTERM" and receipt["complete_within_deadline"] is False
    manifest = json.loads((root / scorer.MANIFEST).read_bytes())
    listed = {item["relative_path"] for item in manifest["files"]}
    assert "result.json" in listed and "short_final_block-P1-trace.json" in listed
    assert listed == {path.name for path in root.iterdir()} - {scorer.MANIFEST, scorer.RECEIPT}
    code, rescored = rescore(tmp_path, root, "rescore")
    assert code == 2 and rescored["embedded_status_matches"]
    assert_unresolved(rescored)
    assert "finalization receipt records termination 'SIGTERM'" in rescored["missing"]


def flip_first_byte(path):
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    return original


def test_independent_rescore_reproduces_the_embedded_outcome(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    receipt = finalized(result, root)
    assert receipt["complete_within_deadline"] is True and receipt["termination"] is None
    assert result["status"] == "synthetic-qualification-only"
    assert_pass_candidate(result["screen_score"])
    # Synthetic evidence never exits 3, the pass-candidate code.
    code, clean = rescore(tmp_path, root, "clean")
    assert code == 2 and clean["embedded_status_matches"]
    assert_pass_candidate(clean)
    assert clean["unlisted_files"] == clean["external_files"] == []
    # Without the launch packet's admission record nothing binds the launch identities.
    code, unbound = rescore(tmp_path, root, "unbound", admission=False)
    assert_unresolved(unbound)
    assert any("not bound" in item for item in unbound["missing"])
    # A file outside the manifest is unverified unless identified as an external log.
    (root / "pbs-job.log").write_text("synthetic scheduler log\n")
    code, unlisted = rescore(tmp_path, root, "unlisted")
    assert_unresolved(unlisted)
    assert unlisted["integrity"] == ["unlisted file: pbs-job.log"]
    code, external = rescore(tmp_path, root, "external", "--external-file", "pbs-job.log")
    assert_pass_candidate(external)
    assert external["external_files"] == external["unlisted_files"] == ["pbs-job.log"]
    (root / "pbs-job.log").unlink()
    # Neither the report nor the admission record may be inside the evidence.
    inside = root / "inside.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(inside)]) == 2
    assert not inside.exists()
    staged = root / "admission-record.json"
    staged.write_bytes(ADMISSION_RAW)
    output = tmp_path / "staged.json"
    argv = ["--evidence-dir", str(root), "--output", str(output), "--admission-record", str(staged)]
    assert scorer.main(argv) == 2 and not output.exists()
    staged.unlink()


def test_tampered_evidence_is_unresolved(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    finalized(synthetic_result(session, root), root)
    logits = root / "empty_user-P1-0-logits.bin"
    original = flip_first_byte(logits)
    code, rescored = rescore(tmp_path, root, "tampered")
    assert code == 2 and rescored["embedded_status_matches"] is False
    assert_unresolved(rescored)
    assert "manifest integrity mismatch: empty_user-P1-0-logits.bin" in rescored["integrity"]
    logits.write_bytes(original)
    # Altered bytes that would show a violation do not support a FAIL either.
    retained = json.loads((root / "result.json").read_bytes())
    retained["session"]["captures"][0]["calls"][0]["transfer_quota"] = 3
    (root / "result.json").write_text(json.dumps(retained))
    code, rescored = rescore(tmp_path, root, "altered")
    assert rescored["fail"] == [] and outcome(rescored) == scorer.UNRESOLVED
    quota = "short_final_block-O0: first-step quota 3 != frozen 2"
    assert quota in rescored["fail_findings_on_unverified_evidence"]
    assert "manifest integrity mismatch: result.json" in rescored["integrity"]
    assert "finalization receipt mismatch: result.json" in rescored["integrity"]
    (root / scorer.MANIFEST).unlink()
    code, unscored = rescore(tmp_path, root, "unscored")
    assert code == 2 and unscored["status"] == scorer.UNRESOLVED
    assert unscored["evidence_kind"] == "unscored"


QUOTA_FAIL = "short_final_block-O0: first-step quota 3 != frozen 2"


def with_quota(result, quota):
    return altered(result, at("short_final_block-O0", *CALL, "transfer_quota"), quota)


def test_a_verified_failure_stands_beside_unrelated_integrity_problems(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = with_quota(synthetic_result(session, root), 3)
    finalized(result, root)
    assert QUOTA_FAIL in result["screen_score"]["fail"]
    flip_first_byte(root / "empty_user-P1-0-logits.bin")
    (root / "pbs-job.log").write_text("synthetic scheduler log\n")
    code, rescored = rescore(tmp_path, root, "failed")
    assert code == 2 and rescored["embedded_status_matches"]
    assert_failed(rescored)
    assert QUOTA_FAIL in rescored["fail"]
    assert "manifest integrity mismatch: empty_user-P1-0-logits.bin" in rescored["integrity"]
    assert "unlisted file: pbs-job.log" in rescored["integrity"]


def test_deleted_mask_files_leave_the_screen_unresolved(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    masks = sorted(root.glob("*-mask.bin"))
    assert len(masks) == len(LABELS)
    # Deleted before finalization: the call records name files that were never hashed.
    early = tmp_path / "early"
    shutil.copytree(root, early)
    for path in early.glob("*-mask.bin"):
        path.unlink()
    result = synthetic_result(session, early)
    finalized(result, early)
    assert_unresolved(result["screen_score"])
    code, rescored = rescore(tmp_path, early, "early")
    assert_unresolved(rescored)
    # Deleted after finalization: the manifest names files that are gone.
    finalized(synthetic_result(session, root), root)
    for path in masks:
        path.unlink()
    code, rescored = rescore(tmp_path, root, "late")
    assert_unresolved(rescored)
    unreadable = [item for item in rescored["integrity"] if "manifest file unreadable" in item]
    assert len(unreadable) == len(LABELS)


def scoring_with(monkeypatch, effect):
    """Run ``effect`` as each scoring starts: the driver's, then the re-score's."""
    real = scorer.score

    def scoring(*args, **kwargs):
        effect()
        return real(*args, **kwargs)

    monkeypatch.setattr(scorer, "score", scoring)


@pytest.mark.parametrize("quota", [2, 3])
def test_finalization_past_its_deadline_leaves_no_pass(
    tmp_path, generator, report, monkeypatch, quota
):
    _, root, session = run(tmp_path, generator, report)
    result = with_quota(synthetic_result(session, root), quota)
    origin, now = 1_000_000.0, [0.0]
    clock = v2.StageClock(origin, wall=lambda: origin + 3299.0, monotonic=lambda: now[0])
    scoring_with(monkeypatch, lambda: now.__setitem__(0, 2.0))
    receipt = finalized(result, root, clock=clock)
    times = ("finalize_start_s", "scored_s", "evidence_written_s")
    assert [receipt[key] for key in times] == [3299.0, 3301.0, 3301.0]
    assert receipt["complete_within_deadline"] is False and receipt["withdrawn"] is None
    assert "finalization scored at 3301.000s, past finalize_by_s 3300s" in result["failure_reasons"]
    # A missed deadline prevents a pass; a verified FAIL stands.
    expected = scorer.UNRESOLVED if quota == 2 else scorer.FAIL
    assert outcome(result["screen_score"]) == expected
    code, rescored = rescore(tmp_path, root, "late")
    assert code == 2 and rescored["embedded_status_matches"]
    assert outcome(rescored) == expected
    assert "finalization evidence written at 3301.0s, not by 3300s" in rescored["missing"]


def test_a_signal_during_finalization_leaves_no_pass(tmp_path, generator, report, monkeypatch):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    termination = v2.Termination()
    scoring_with(monkeypatch, lambda: termination._handle(signal.SIGTERM, None))
    receipt = finalized(result, root, termination=termination)  # deferred, never raised
    assert receipt["termination"] == "SIGTERM" and receipt["complete_within_deadline"] is False
    assert result["termination"] == "SIGTERM"
    assert "termination during finalization: SIGTERM" in result["failure_reasons"]
    assert_unresolved(result["screen_score"])
    code, rescored = rescore(tmp_path, root, "signalled")
    assert code == 2 and rescored["embedded_status_matches"]
    assert_unresolved(rescored)


def during_receipt_write(monkeypatch, effect):
    """Run ``effect`` once the receipt is written and fsynced, before the check that follows."""
    real = v2.write_durable

    def writing(root, name, value):
        raw = real(root, name, value)
        if name == scorer.RECEIPT:
            effect()
        return raw

    monkeypatch.setattr(v2, "write_durable", writing)


def test_a_late_check_after_the_receipt_write_withdraws_the_receipt(
    tmp_path, generator, report, monkeypatch
):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    origin, now = 1_000_000.0, [0.0]
    clock = v2.StageClock(origin, wall=lambda: origin + 3299.0, monotonic=lambda: now[0])
    during_receipt_write(monkeypatch, lambda: now.__setitem__(0, 2.0))
    receipt = finalized(result, root, clock=clock)
    # The evidence was durable at 3299 s, but the check after the receipt write was late.
    assert_pass_candidate(result["screen_score"])
    assert (receipt["evidence_written_s"], receipt["complete_within_deadline"]) == (3299.0, False)
    late = "checked at 3301.000s after the receipt was written, past finalize_by_s 3300s"
    assert receipt["withdrawn"] == late and receipt["termination"] is None
    assert json.loads((root / scorer.RECEIPT).read_bytes()) == receipt
    assert not (root / scorer.FINALIZING).exists() and not (root / v2.WITHDRAWAL).exists()
    code, rescored = rescore(tmp_path, root, "late-check")
    assert code == 2 and rescored["embedded_status_matches"] is False
    assert_unresolved(rescored)
    assert f"finalization receipt withdrawn: {late!r}" in rescored["missing"]


def test_a_signal_after_the_receipt_write_withdraws_the_receipt(
    tmp_path, generator, report, monkeypatch
):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    termination = v2.Termination()
    during_receipt_write(monkeypatch, lambda: termination._handle(signal.SIGTERM, None))
    receipt = finalized(result, root, termination=termination)  # deferred, never raised
    assert result["termination"] is None  # result.json was durable before the signal
    assert_pass_candidate(result["screen_score"])
    assert receipt["termination"] == "SIGTERM" and receipt["complete_within_deadline"] is False
    signalled = "termination SIGTERM recorded by the check after the receipt was written"
    assert receipt["withdrawn"] == signalled
    assert json.loads((root / scorer.RECEIPT).read_bytes()) == receipt
    assert not (root / scorer.FINALIZING).exists() and not (root / v2.WITHDRAWAL).exists()
    code, rescored = rescore(tmp_path, root, "signal-after-write")
    assert code == 2 and rescored["embedded_status_matches"] is False
    assert_unresolved(rescored)
    assert "finalization receipt records termination 'SIGTERM'" in rescored["missing"]
    assert f"finalization receipt withdrawn: {signalled!r}" in rescored["missing"]


class Killed(BaseException):
    """A kill nothing in the driver handles, as SIGKILL would be."""


def test_a_kill_before_the_check_leaves_the_receipt_unconfirmed(
    tmp_path, generator, report, monkeypatch
):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)

    def kill():
        raise Killed

    during_receipt_write(monkeypatch, kill)
    with pytest.raises(Killed):
        finalized(result, root)
    # The receipt on disk claims completion, but the check never ran.
    written = json.loads((root / scorer.RECEIPT).read_bytes())
    assert written["complete_within_deadline"] is True and written["withdrawn"] is None
    assert (root / scorer.FINALIZING).is_file()
    code, rescored = rescore(tmp_path, root, "killed")
    assert code == 2 and rescored["embedded_status_matches"] is False
    assert_unresolved(rescored)
    assert "finalization not confirmed: the in-progress marker remains" in rescored["missing"]
    assert rescored["integrity"] == []  # the marker is a known file, not an unlisted one


def test_each_evidence_file_is_synced_before_the_receipt_names_it(
    tmp_path, generator, report, monkeypatch
):
    """Revision 4 (driver): a failed sync leaves the finalization marker and no receipt."""
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session, root)
    synced = []
    real = os.fsync

    def recording(descriptor):
        synced.append(os.fstat(descriptor).st_ino)
        real(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(v2.os, "fsync", recording)
        records = v2.artifact_records(root)
    evidence = {(root / item["relative_path"]).stat().st_ino for item in records}
    assert records and evidence <= set(synced)

    def failing(descriptor):
        if os.fstat(descriptor).st_ino in evidence:
            raise OSError("synthetic evidence sync failure")
        real(descriptor)

    monkeypatch.setattr(v2.os, "fsync", failing)
    with pytest.raises(OSError, match="synthetic evidence sync failure"):
        finalized(result, root)
    assert (root / scorer.FINALIZING).exists()
    assert not (root / scorer.RECEIPT).exists() and not (root / "result.json").exists()


def test_a_missing_or_altered_receipt_leaves_no_pass(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    finalized(synthetic_result(session, root), root)
    path = root / scorer.RECEIPT
    original = json.loads(path.read_bytes())
    for name, receipt in (
        ("late", {**original, "complete_within_deadline": False}),
        ("signal", {**original, "termination": "SIGTERM"}),
        ("result", {**original, "result_sha256": "0" * 64}),
        ("manifest", {**original, "manifest_sha256": "0" * 64}),
        ("unrecorded", {k: v for k, v in original.items() if k != "termination"}),
    ):
        path.write_text(json.dumps(receipt))
        code, rescored = rescore(tmp_path, root, name)
        assert code == 2
        assert_unresolved(rescored, name)
    path.unlink()
    code, rescored = rescore(tmp_path, root, "absent")
    assert_unresolved(rescored)
    assert "finalization receipt absent: finalization did not complete" in rescored["missing"]


def test_a_scorer_error_is_unresolved_not_a_failure(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("synthetic scorer defect")

    root = tmp_path / "evidence"
    root.mkdir()
    monkeypatch.setattr(scorer, "evaluate", broken)
    output = tmp_path / "report.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 2
    assert not output.exists()
    monkeypatch.setattr(scorer, "score", broken)
    result = {"failure_reasons": [], "artifacts": []}
    receipt = v2.finalize(result, root, v2.StageClock(time.time()), None)
    assert (
        result["status"] == "unresolved" and result["screen_score"]["evidence_kind"] == "unscored"
    )
    assert result["screen_score"]["missing"] == [
        "scorer error: RuntimeError: synthetic scorer defect"
    ]
    assert receipt["complete_within_deadline"] is True  # completion alone is not a pass


def test_binding_outcomes_distinguish_failures_from_errors():
    assert v2.check_outcome(CheckpointError("x")) == "failed: CheckpointError: x"
    assert v2.check_outcome(OSError("x")) == "error: OSError: x"
    signalled = v2.check_outcome(v2.TerminationRequested("SIGTERM"))
    assert signalled == "error: TerminationRequested: SIGTERM"


def test_session_end_verification_records_each_outcome():
    origin, now, calls = 1_000_000.0, [0.0], []

    def bound(error=None):
        def verify_binding(*, full):
            calls.append(full)
            now[0] += 1.0
            if error is not None:
                raise error

        return types.SimpleNamespace(verify_binding=verify_binding)

    def post(checked, offset=100.0, termination=None):
        clock = v2.StageClock(origin, wall=lambda: origin + offset, monotonic=lambda: now[0])
        result = {"session_boundary_verification": {"post": "unobserved"}}
        v2.verify_session_end(checked, clock, result, termination)
        recorded = result["session_boundary_verification"]["post"]
        return recorded, [mark["stage"] for mark in clock.marks]

    stages = ["post_session_full_verification_start", "post_session_full_verification_end"]
    assert post(bound()) == ({"result": "verified", "start_s": 100.0, "end_s": 101.0}, stages)
    assert post(bound(), offset=3060.0)[0]["result"] == "verified"  # exactly the deadline
    record, _ = post(bound(CheckpointError("changed")))
    assert record == {
        "result": "failed: CheckpointError: changed",
        "start_s": 100.0,
        "end_s": 101.0,
    }
    assert post(bound(OSError("disk")))[0]["result"] == "error: OSError: disk"
    assert calls == [True] * 4
    # Not started: past the start deadline or after a signal.
    record, marks = post(bound(), offset=3060.5)
    assert record == "skipped: 3060.500s is past the final-verification start deadline"
    assert marks == stages[:1]
    termination = v2.Termination()
    termination.requested = "SIGTERM"
    assert post(bound(), termination=termination) == (
        "skipped: termination requested (SIGTERM)",
        [],
    )
    assert calls == [True] * 4
    # A signal during the check is recorded as an error and then raised.
    clock = v2.StageClock(origin, wall=lambda: origin + 100.0, monotonic=lambda: now[0])
    result = {"session_boundary_verification": {"post": "unobserved"}}
    with pytest.raises(v2.TerminationRequested):
        v2.verify_session_end(bound(v2.TerminationRequested("SIGTERM")), clock, result, None)
    assert result["session_boundary_verification"]["post"] == {
        "result": "error: TerminationRequested: SIGTERM",
        "start_s": 100.0,
    }


def test_stage_clock_admits_until_exactly_the_stop_admission_deadline():
    origin, now = 1_000_000.0, [0.0]
    clock = v2.StageClock(origin, wall=lambda: origin + 100.0, monotonic=lambda: now[0])
    now[0] = 2599.999
    assert clock.admit_forward() == pytest.approx(2699.999)  # after the job-start origin
    now[0] = 2600.0
    with pytest.raises(v2.AdmissionClosed):
        clock.admit_forward()  # exactly 2700 s is closed
    assert [mark["stage"] for mark in clock.marks] == []
    assert v2.SCHEDULE["stop_admitting_forwards_at_s"] == 2700


@pytest.mark.parametrize("offset", [-1.0, 3600.0, math.inf, math.nan])
def test_stage_clock_rejects_an_implausible_job_start_origin(offset):
    origin = 1_000_000.0
    with pytest.raises(v1.EvidenceError):
        v2.StageClock(origin, wall=lambda: origin + offset, monotonic=lambda: 0.0)


def test_termination_is_deferred_once_finalizing():
    termination = v2.Termination()
    termination.finalizing = True
    termination._handle(signal.SIGTERM, None)  # recorded, not raised
    termination._handle(signal.SIGINT, None)
    assert termination.requested == "SIGTERM"
    running = v2.Termination()
    with pytest.raises(v2.TerminationRequested):
        running._handle(signal.SIGINT, None)
    running._handle(signal.SIGTERM, None)  # a second signal never raises
    assert running.requested == "SIGINT"


def test_layout_keeps_view_strides_and_fp64_sidecars_round_trip(tmp_path):
    view = torch.arange(24, dtype=torch.float64).reshape(4, 6).t()[1:]
    record = v2.layout(view)
    assert record["shape"] == [5, 4] and record["stride"] == [1, 6]
    assert record["storage_offset"] == 1 and record["is_contiguous"] is False
    assert record["is_view"] is True and record["dtype"] == "torch.float64"
    sidecar = v1.tensor_record(tmp_path, "x-0-candidate-confidence.bin", view)
    assert sidecar["dtype"] == "torch.float64" and sidecar["shape"] == [5, 4]
    assert torch.equal(v1.read_tensor(tmp_path, sidecar), view)
    with torch.inference_mode():
        assert v2.layout(torch.ones(2))["is_inference"] is True
    assert v2.layout(True) == {"python_type": "bool", "value": True}


def write_inputs(tmp_path, context):
    inputs = tmp_path / "inputs"
    for name in ("source", "checkpoint"):
        (inputs / name).mkdir(parents=True)
    for name in ("assets.json", "source-manifest.json"):
        (inputs / name).write_text("{}")
    (inputs / "acceptance.json").write_bytes(FIXTURE.read_bytes())
    (inputs / "context.json").write_text(json.dumps(context))
    return [
        *("--source-root", str(inputs / "source")),
        *("--checkpoint-root", str(inputs / "checkpoint")),
        *("--acceptance-file", str(inputs / "acceptance.json")),
        *("--asset-manifest", str(inputs / "assets.json")),
        *("--source-manifest", str(inputs / "source-manifest.json")),
        *("--run-context", str(inputs / "context.json")),
    ]


def reviewed_context(**overrides):
    """The synthetic admission record, staged as the launch packet's private context."""
    return {**ADMISSION, **overrides}


ALLOCATED = {"PBS_JOBID": "1.synthetic", "LOADEDMODULES": "frameworks/2025.3.1"}


def execute_refused(tmp_path, monkeypatch, context, environment, device, staged=None):
    """The driver on synthetic inputs: (exit code, argv, output directory).

    ``staged``, when given, is called with the inputs directory to alter the staging.
    """
    monkeypatch.setattr(v1, "_git", lambda *args: "" if args[0] == "status" else COMMIT)
    for name in ("PBS_JOBID", "LOADEDMODULES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    output = tmp_path / "output"
    argv = [
        *write_inputs(tmp_path, reviewed_context(**context)),
        *("--output-dir", str(output), "--device", device, "--dtype", "bfloat16"),
        *("--deadline-origin-epoch-s", repr(time.time())),
    ]
    if staged is not None:
        staged(tmp_path / "inputs")
    return v2.main(argv), argv, output


def assert_refusal_finalized(output, code, reason):
    result = json.loads((output / "result.json").read_bytes())
    assert result["failure_reasons"][0].startswith(reason), result["failure_reasons"]
    assert result["evidence_level"] == "proposed" and result["session"]["captures"] == []
    assert result["status"] == ("fail" if code == 1 else "unresolved")
    assert result["screen_score"]["status"] == (scorer.FAIL if code == 1 else scorer.UNRESOLVED)
    assert result["screen_score"]["evidence_kind"] == "admitted runtime"
    manifest = json.loads((output / scorer.MANIFEST).read_bytes())
    assert {item["relative_path"] for item in manifest["files"]} == {
        "session-journal.jsonl",
        "result.json",
    }
    stages = [json.loads(line)["stage"] for line in (output / "session-journal.jsonl").open()]
    assert stages == ["admitted", "finalize_start"]
    receipt = json.loads((output / scorer.RECEIPT).read_bytes())
    assert receipt["complete_within_deadline"] is True and receipt["termination"] is None
    return result


@pytest.mark.parametrize(
    ("context", "environment", "device", "code", "reason"),
    [
        # Executing code or commit other than the admitted one: refused, and FAIL.
        (
            {"v2_observer_sha256": "0" * 64},
            {},
            "xpu:0",
            1,
            "EvidenceError: executing v2_observer_sha256 differs",
        ),
        (
            {"prism_commit": "1" * 40},
            {},
            "xpu:0",
            1,
            "EvidenceError: executing prism_commit differs",
        ),
        ({}, {}, "xpu:0", 2, "EvidenceError: observed PBS allocation/module evidence"),
        (
            {},
            {**ALLOCATED, "PBS_JOBID": "2.other"},
            "xpu:0",
            1,
            "CheckpointError: observed allocation/modules differ",
        ),
        (
            {},
            ALLOCATED,
            "cpu",
            2,
            "UnsupportedRuntimeError: frozen Aurora screen requires explicit indexed xpu:N",
        ),
    ],
)
def test_execute_records_a_scored_result_for_each_admission_refusal(
    tmp_path, monkeypatch, context, environment, device, code, reason
):
    exit_code, argv, output = execute_refused(tmp_path, monkeypatch, context, environment, device)
    assert exit_code == code
    assert_refusal_finalized(output, code, reason)
    # No overwrite or retry into the same directory, and no partial-evidence reuse.
    with pytest.raises(v1.EvidenceError, match="no overwrite"):
        v2.execute(v2.parser().parse_args(argv))
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "short_final_block-O0-0-logits.bin").write_bytes(b"")
    argv[argv.index(str(output))] = str(partial)
    with pytest.raises(v1.EvidenceError, match="partial prior evidence"):
        v2.execute(v2.parser().parse_args(argv))
    assert sorted(path.name for path in partial.iterdir()) == ["short_final_block-O0-0-logits.bin"]
    # A receipt, marker or withdrawal left by an earlier finalization is a prior result too.
    previous = str(partial)
    for name in (scorer.RECEIPT, scorer.FINALIZING, v2.WITHDRAWAL):
        stale = tmp_path / f"stale-{name}"
        stale.mkdir()
        (stale / name).write_text("{}\n")
        argv[argv.index(previous)] = previous = str(stale)
        with pytest.raises(v1.EvidenceError, match="no overwrite"):
            v2.execute(v2.parser().parse_args(argv))
        assert sorted(path.name for path in stale.iterdir()) == [name]


def test_a_receipt_check_error_after_finalization_exits_2_never_1(tmp_path, monkeypatch, capsys):
    def broken(*args):
        raise OSError("synthetic receipt read failure")

    monkeypatch.setattr(scorer, "check_receipt", broken)
    context = {"v2_observer_sha256": "0" * 64}  # refused and scored FAIL
    code, _, output = execute_refused(tmp_path, monkeypatch, context, {}, "xpu:0")
    assert code == 2
    error = "U2 v2 screen report error: OSError: synthetic receipt read failure\n"
    assert capsys.readouterr().err.endswith(error)
    assert_refusal_finalized(output, 1, "EvidenceError: executing v2_observer_sha256 differs")


def test_execute_refuses_an_unrecordable_hook_registry_before_the_checkpoint_loads(
    tmp_path, monkeypatch
):
    present = {name: 0 for name in scorer.GLOBAL_HOOK_REGISTRIES[1:]}
    monkeypatch.setattr(v2, "verify_manifest", lambda *args, **kwargs: {})
    monkeypatch.setattr(v2, "require_import_runtime", lambda device: None)
    monkeypatch.setattr(v2, "global_module_hooks", lambda: present)
    code, _, output = execute_refused(tmp_path, monkeypatch, {}, ALLOCATED, "xpu:0")
    assert code == 2
    reason = "UnsupportedRuntimeError: torch lacks a module hook registry the screen records"
    result = assert_refusal_finalized(output, code, reason)
    assert "device_identity" not in result["runtime"]


def staged_checkpoint(tmp_path):
    """A complete synthetic checkpoint staging: (root, manifest, manifest SHA256)."""
    root = tmp_path / "nvidia"
    root.mkdir()
    files = []
    for index, name in enumerate(("config.json", "model.safetensors")):
        raw = bytes([index]) * 4
        (root / name).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        files.append({"path": f"nvidia/{name}", "bytes": len(raw), "sha256": digest})
    manifest = tmp_path / "assets.json"
    record = {
        "schema": 1,
        "repository": "internlm/InternLumina-U2",
        "revision": CHECKPOINT_REVISION,
        "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
    }
    manifest.write_text(json.dumps(record))
    return root, manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_unavailable_staging_is_missing_evidence_and_a_different_input_fails(tmp_path):
    """Revision 4 (driver): only an input observed to differ is a driver failure.

    Staging that cannot be judged (an absent root, manifest or listed file) is an
    EvidenceError, so UNRESOLVED, where the absence is what verify_manifest refused
    (revision 5). The checkpoint's file set is checked before any file is hashed, so a
    changed file beside an absent one is never inspected: unjudged, not a failure.
    """

    def verify(root, manifest, digest):
        options = {"expected_sha256": digest, "variant_prefix": "nvidia/"}
        return v2.verify_staged(root, manifest, kind="checkpoint", **options)

    root, manifest, digest = staged_checkpoint(tmp_path)
    assert set(verify(root, manifest, digest).files) == {"config.json", "model.safetensors"}
    unavailable = "checkpoint staging unavailable: "
    with pytest.raises(v1.EvidenceError, match=f"{unavailable}manifest is not a regular file"):
        verify(root, tmp_path / "absent.json", digest)
    with pytest.raises(v1.EvidenceError, match=f"{unavailable}artifact root is not a directory"):
        verify(tmp_path / "absent" / "nvidia", manifest, digest)
    with pytest.raises(CheckpointError, match="trusted manifest SHA256 mismatch"):
        verify(root, manifest, "0" * 64)
    (root / "extra.bin").write_bytes(b"x")
    with pytest.raises(CheckpointError, match="file set mismatch"):
        verify(root, manifest, digest)
    (root / "extra.bin").unlink()
    (root / "config.json").write_bytes(b"\xff" * 4)
    with pytest.raises(CheckpointError, match="original artifact identity mismatch"):
        verify(root, manifest, digest)
    (root / "model.safetensors").unlink()
    absent = f"{unavailable}1 listed files absent, first model.safetensors"
    with pytest.raises(v1.EvidenceError, match=absent):
        verify(root, manifest, digest)
    # A source manifest lists its files by name.
    source = tmp_path / "source"
    source.mkdir()
    (source / "present.py").write_text("")
    listing = tmp_path / "source-manifest.json"
    listing.write_text(json.dumps({"files": {"present.py": {}, "absent.py": {}}}))
    listed = hashlib.sha256(listing.read_bytes()).hexdigest()
    reason = "1 listed files absent, first absent.py"
    assert v2.unstaged(source, listing, "source", listed).reason == reason
    assert v2.unstaged(source, listing, "source", "0" * 64) is None


def source_listing(order):
    """A source manifest listing the pinned files in ``order``: its bytes."""
    files = {name: {"sha256": SOURCE_HASHES[name], "bytes": 1} for name in order}
    return json.dumps({"source_revision": SOURCE_REVISION, "files": files}).encode()


def stage_source(root, absent=()):
    """One byte for each pinned file, so none verifies; ``absent`` ones are not staged."""
    for name in SOURCE_HASHES:
        if name not in absent:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(b"x")


def test_a_refusal_absent_staging_does_not_explain_stays_a_failure(tmp_path):
    """Revision 5 (review r4, R4-3): absent staging never hides an observed refusal.

    verify_manifest stops at its first refusal. A different file it reached, an
    unlisted file or a directory in place of a listed file is FAIL (StagingRefused),
    with the absent staging carried beside it. Only a refusal of the absent staging
    itself is UNRESOLVED.
    """
    source = tmp_path / "source"
    stage_source(source, absent=("README.md",))
    missing = "source staging unavailable: 1 listed files absent, first README.md"
    others = [name for name in SOURCE_HASHES if name != "README.md"]
    assert others[0] == "infer_mmu_sft.py"
    for index, (order, refused) in enumerate(
        (
            # Verification reaches the changed file first: observed, so FAIL.
            ([*others, "README.md"], "original artifact identity mismatch: infer_mmu_sft.py"),
            # It reaches the absent file first: the changed file is never inspected.
            (["README.md", *others], None),
        )
    ):
        manifest = tmp_path / f"source-manifest-{index}.json"
        manifest.write_bytes(source_listing(order))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if refused is None:
            with pytest.raises(v1.EvidenceError, match=missing):
                v2.verify_staged(source, manifest, kind="source", expected_sha256=digest)
            continue
        with pytest.raises(v2.StagingRefused, match=refused) as info:
            v2.verify_staged(source, manifest, kind="source", expected_sha256=digest)
        assert isinstance(info.value, CheckpointError) and info.value.missing == missing
    options = {"variant_prefix": "nvidia/"}
    missing = "checkpoint staging unavailable: 1 listed files absent, first model.safetensors"
    for name, unlisted in (("extra", "extra.bin"), ("directory", "config.json")):
        (tmp_path / name).mkdir()
        root, manifest, digest = staged_checkpoint(tmp_path / name)
        (root / "model.safetensors").unlink()
        if name == "directory":  # a listed path present, but not as a file
            (root / unlisted).unlink()
            (root / unlisted).mkdir()
        else:
            (root / unlisted).write_bytes(b"x")
        with pytest.raises(v2.StagingRefused, match="file set mismatch") as info:
            v2.verify_staged(root, manifest, kind="checkpoint", expected_sha256=digest, **options)
        assert info.value.missing == missing, name


def test_execute_records_an_observed_refusal_beside_absent_staging_as_fail(tmp_path, monkeypatch):
    """Revision 5 (review r4, R4-3): FAIL, with the absent staging a separate reason."""
    raw = source_listing([*(name for name in SOURCE_HASHES if name != "README.md"), "README.md"])
    context = {
        "imported_source_manifest": str(tmp_path / "inputs" / "source-r5.json"),
        "imported_source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
    }

    def staged(inputs):
        (inputs / "source-r5.json").write_bytes(raw)
        stage_source(inputs / "source", absent=("README.md",))

    code, _, output = execute_refused(tmp_path, monkeypatch, context, ALLOCATED, "xpu:0", staged)
    assert code == 1
    refusal = "StagingRefused: original artifact identity mismatch: infer_mmu_sft.py"
    result = assert_refusal_finalized(output, code, refusal)
    missing = "source staging unavailable: 1 listed files absent, first README.md"
    assert result["failure_reasons"][:2] == [refusal, missing]
    assert result["driver_failure"] == refusal
    assert f"driver: {missing}" in result["screen_score"]["missing"]


def test_execute_records_unavailable_staging_as_unresolved(tmp_path, monkeypatch):
    """Revision 4 (driver): a staging error is UNRESOLVED; a different input is FAIL."""

    def malformed(inputs):
        (inputs / "context.json").write_text('{"prism_commit": ')

    case = tmp_path / "context"
    code, _, output = execute_refused(case, monkeypatch, {}, {}, "xpu:0", malformed)
    assert code == 2
    reason = "EvidenceError: private run context is not a well-formed JSON object"
    assert_refusal_finalized(output, code, reason)
    case = tmp_path / "absent"
    context = {"imported_source_manifest": str(case / "inputs" / "absent-manifest.json")}
    code, _, output = execute_refused(case, monkeypatch, context, ALLOCATED, "xpu:0")
    assert code == 2
    reason = "EvidenceError: source staging unavailable: manifest is not a regular file"
    assert_refusal_finalized(output, code, reason)
    case = tmp_path / "different"
    context = {"imported_source_manifest": str(case / "inputs" / "source-manifest.json")}
    code, _, output = execute_refused(case, monkeypatch, context, ALLOCATED, "xpu:0")
    assert code == 1
    assert_refusal_finalized(output, code, "CheckpointError: trusted manifest SHA256 mismatch")


def test_execute_refuses_output_inside_an_input(tmp_path):
    argv = [
        *write_inputs(tmp_path, reviewed_context()),
        *("--output-dir", str(tmp_path / "inputs" / "checkpoint" / "out")),
        *("--device", "xpu:0", "--dtype", "bfloat16"),
        *("--deadline-origin-epoch-s", repr(time.time())),
    ]
    with pytest.raises(CheckpointError, match="overlap"):
        v2.execute(v2.parser().parse_args(argv))
    assert not (tmp_path / "inputs" / "checkpoint" / "out").exists()
