"""U2 v2 first-step screen: actual generators around a synthetic BF16 model, CPU only.

Set U2_PINNED_SOURCE_DIR to an already available read-only pinned oracle checkout
to run the generator tests. No weights, downloads or accelerators are used, and
every score produced here must be labelled SYNTHETIC-QUALIFICATION-ONLY.
"""

import hashlib
import importlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import torch
from src.backends.text_contracts import RuntimeIdentity, TextRequest
from src.backends.u2_checkpoint import BoundCheckpoint, CheckpointError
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
        return RenderedTextPrompt(ids, self.tokenizer_digest, "synthetic-renderer")


def make_bound(report, plan, runtime_id="synthetic-v2-screen"):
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


def synthetic_result(session):
    """Every required field present, as a completed measured run would record them."""
    identities = {
        key: f"synthetic {key}"
        for key in scorer.REQUIRED_IDENTITY_FIELDS + scorer.V2_IDENTITY_FIELDS
    }
    identities.update(
        prism_tree_clean=True,
        v1_evaluator_sha256=scorer.V1_EVALUATOR_SHA256,
        v2_scorer_sha256=scorer.own_sha256(),
        acceptance_sha256=v1.ACCEPTANCE_SHA256,
        oracle_revision=SOURCE_REVISION,
    )
    runtime = {key: f"synthetic {key}" for key in scorer.REQUIRED_RUNTIME_FIELDS}
    runtime["device_type"] = "cpu"
    return {
        "evidence_level": "measured",
        "status": "incomplete",
        "failure_reasons": [],
        "driver_failure": None,
        "identities": identities,
        "runtime": runtime,
        "session": session,
        "session_boundary_verification": {
            "pre": {"result": "verified"},
            "post": {"result": "verified"},
        },
        "termination": None,
        "artifacts": [],
    }


def offsets(case, **deltas):
    """Add each delta to row 0, column 100 of the named execution's logits."""
    return {INDEX[f"{case}-{suffix}"]: [(0, 100, delta)] for suffix, delta in deltas.items()}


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
    scored = scorer.score(synthetic_result(session), root)
    assert scored["status"] == scorer.SYNTHETIC, "synthetic evidence presented as real"
    assert scored["synthetic_outcome"] == scorer.PASS_PENDING, scored["fail"] + scored["missing"]
    for case in scored["cases"].values():
        for record in case["gates"].values():
            assert record["S"] == record["H"] == record["G"] == 0.0
            assert record["calibration_valid"] and record["violations"] == []


SIDECARS = ("raw_logits", "candidate_confidence_fp64", "selection_confidence_fp64")
# Fields the scorer does not read: result bookkeeping, then call diagnostics, copies of
# the capture metadata, and an exception field whose absence matches a returned forward.
NOT_GATING = {
    "artifacts",
    "status",
    *(
        f"calls.0.{key}"
        for key in (
            "allocator",
            "argmax_ties",
            "candidate_confidence",
            "case_id",
            "confidence_layouts",
            "diagnostic_candidate_confidence",
            "diagnostic_candidate_ids",
            "exception",
            "first_step_observation",
            "label",
            "near_tie_margins",
            "observed_candidate_ids",
            "path",
            "processed_positions_on_return",
            "repetition",
            "selection_boundary_ties",
            "selection_observation",
        )
    ),
}


def test_absent_evidence_is_never_scored_as_a_failure(tmp_path, generator, report):
    """Delete each recorded field in turn: never FAIL, and UNRESOLVED unless not gating."""
    _, root, session = run(tmp_path, generator, report)
    result = json.loads(json.dumps(synthetic_result(session)))
    assert scorer.score(result, root)["synthetic_outcome"] == scorer.PASS_PENDING
    paths = [(key,) for key in result]
    paths += [(key, field) for key in ("identities", "runtime") for field in result[key]]
    for index in (INDEX["short_final_block-O0"], INDEX["empty_user-P1"]):
        capture = result["session"]["captures"][index]
        call = capture["calls"][0]
        prefix = ("session", "captures", index)
        paths += [(*prefix, key) for key in capture]
        paths += [(*prefix, "calls", 0, key) for key in call]
        paths += [(*prefix, "calls", 0, name, key) for name in SIDECARS for key in call[name]]
    failed, unnoticed = {}, set()
    for path in paths:
        damaged = json.loads(json.dumps(result))
        target = damaged
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
        scored = scorer.score(damaged, root)
        if scored["fail"]:
            failed[path] = scored["fail"]
        elif scored["synthetic_outcome"] == scorer.PASS_PENDING:
            unnoticed.add(".".join(map(str, path[3:] if len(path) > 3 else path)))
    assert failed == {}
    assert unnoticed == NOT_GATING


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
    scored = scorer.score(synthetic_result(session), root)
    record = scored["cases"][case]["gates"]["logits"]
    assert (record["S"], record["T"], record["H"]) == (0.0625, 0.125, 0.0625)
    assert record["pairs"]["G:P0-O0"]["max_abs"] == record["T"]  # exactly T passes
    assert record["pairs"]["G:P1-O1"]["max_abs"] == record["T"]
    assert [v["pair"] for v in record["violations"]] == ["G:P1-O0"]
    assert record["pairs"]["G:P1-O0"]["location"] == [0, 100]
    assert scored["status"] == scorer.SYNTHETIC and scored["synthetic_outcome"] == scorer.FAIL
    assert scored["cases"]["empty_user"]["fail"] == []


def test_prism_self_disagreement_fails(tmp_path, generator, report):
    plan = Plan(offsets("short_final_block", P1=0.5))
    _, root, session = run(tmp_path, generator, report, plan)
    scored = scorer.score(synthetic_result(session), root)
    record = scored["cases"]["short_final_block"]["gates"]["logits"]
    assert record["H"] == 0.5 and record["T"] == 0.04
    assert "H" in [v["pair"] for v in record["violations"]]
    assert scored["synthetic_outcome"] == scorer.FAIL


def test_invalid_calibration_without_an_observed_failure_is_unresolved(tmp_path, generator, report):
    case = "empty_user"  # 2B for logits is 0.453125
    plan = Plan(offsets(case, O1=0.5, P0=0.25, P1=0.25))
    _, root, session = run(tmp_path, generator, report, plan)
    scored = scorer.score(synthetic_result(session), root)
    record = scored["cases"][case]["gates"]["logits"]
    assert record["S"] == 0.5 and record["calibration_valid"] is False
    assert record["limit_applied"] == 0.453125 and record["violations"] == []
    assert any("calibration invalid" in item for item in scored["missing"])
    assert scored["fail"] == [] and scored["synthetic_outcome"] == scorer.UNRESOLVED


@pytest.mark.parametrize("suffix", ["O0", "P0"])
def test_nonfinite_logits_fail_on_either_path(tmp_path, generator, report, suffix):
    plan = Plan(offsets("short_final_block", **{suffix: math.nan}))
    _, root, session = run(tmp_path, generator, report, plan)
    capture = session["captures"][INDEX[f"short_final_block-{suffix}"]]
    assert not capture["probe_complete"] and len(plan.modes) == 8
    scored = scorer.score(synthetic_result(session), root)
    assert any("nonfinite" in item for item in scored["fail"]), scored["fail"]
    assert scored["synthetic_outcome"] == scorer.FAIL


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
    scored = scorer.score(synthetic_result(session), root)
    assert scored["synthetic_outcome"] == scorer.FAIL


def test_global_module_hook_is_recorded_and_fails(tmp_path, generator, report):
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *args: None)
    try:
        _, root, session = run(tmp_path, generator, report)
    finally:
        handle.remove()
    for capture in session["captures"]:
        assert capture["calls"][0]["global_module_hooks"]["_global_forward_hooks"] == 1
    scored = scorer.score(synthetic_result(session), root)
    assert scored["synthetic_outcome"] == scorer.FAIL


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
    scored = scorer.score(synthetic_result(session), root)
    assert scored["fail"] == [] and scored["synthetic_outcome"] == scorer.UNRESOLVED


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
    scored = scorer.score(synthetic_result(session), root)
    assert scored["synthetic_outcome"] == scorer.UNRESOLVED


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
    result = synthetic_result(session)
    v2.finalize(result, root, v2.StageClock(time.time()), termination)
    assert result["termination"] == "SIGTERM" and result["status"] == "synthetic-qualification-only"
    assert result["screen_score"]["synthetic_outcome"] == scorer.UNRESOLVED, result["screen_score"][
        "fail"
    ]
    manifest = json.loads((root / "artifact-manifest.json").read_bytes())
    listed = {item["relative_path"] for item in manifest["files"]}
    assert "result.json" in listed and "short_final_block-P1-trace.json" in listed
    assert listed == {path.name for path in root.iterdir()} - {"artifact-manifest.json"}
    output = tmp_path / "rescore.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 2
    rescored = json.loads(output.read_bytes())
    assert rescored["status"] == scorer.SYNTHETIC and rescored["embedded_status_matches"]


def test_scorer_cli_reports_tampered_evidence_unresolved(tmp_path, generator, report):
    _, root, session = run(tmp_path, generator, report)
    result = synthetic_result(session)
    v2.finalize(result, root, v2.StageClock(time.time()), None)
    assert result["screen_score"]["synthetic_outcome"] == scorer.PASS_PENDING
    # An independent rescore of the retained bytes reproduces the embedded outcome;
    # synthetic evidence never exits 3, the pass-candidate code.
    output = tmp_path / "rescore-clean.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 2
    clean = json.loads(output.read_bytes())
    assert clean["synthetic_outcome"] == scorer.PASS_PENDING and clean["embedded_status_matches"]
    assert clean["fail"] == clean["missing"] == clean["unlisted_files"] == []
    logits = root / "empty_user-P1-0-logits.bin"
    original = logits.read_bytes()
    raw = bytearray(original)
    raw[0] ^= 1
    logits.write_bytes(bytes(raw))
    output = tmp_path / "rescore.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 2
    rescored = json.loads(output.read_bytes())
    assert rescored["status"] == scorer.SYNTHETIC and rescored["embedded_status_matches"] is False
    assert rescored["synthetic_outcome"] == scorer.UNRESOLVED and rescored["fail"] == []
    mismatch = "evidence integrity: manifest integrity mismatch: {}"
    assert mismatch.format("empty_user-P1-0-logits.bin") in rescored["missing"]
    # Altered bytes that would show a violation do not support a FAIL either.
    logits.write_bytes(original)
    altered = json.loads((root / "result.json").read_bytes())
    altered["session"]["captures"][0]["calls"][0]["transfer_quota"] = 3
    (root / "result.json").write_text(json.dumps(altered))
    output = tmp_path / "rescore-altered.json"  # the scorer never overwrites a report
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 2
    rescored = json.loads(output.read_bytes())
    assert rescored["fail"] == ["short_final_block-O0: first-step quota 3 != frozen 2"]
    assert rescored["fail_findings_on_unverified_evidence"] is True
    assert rescored["synthetic_outcome"] == scorer.UNRESOLVED
    assert mismatch.format("result.json") in rescored["missing"]
    inside = root / "inside.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(inside)]) == 2
    assert not inside.exists()
    (root / "artifact-manifest.json").unlink()
    unscored = tmp_path / "unscored.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(unscored)]) == 2
    assert json.loads(unscored.read_bytes())["status"] == scorer.UNRESOLVED


def test_stage_clock_admits_until_exactly_the_stop_admission_deadline():
    origin, now = 1_000_000.0, [0.0]
    clock = v2.StageClock(origin, wall=lambda: origin + 100.0, monotonic=lambda: now[0])
    now[0] = 2599.999
    clock.admit_forward()  # 2699.999 s after the job-start origin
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
    context = {key: f"synthetic {key}" for key in v2.REQUIRED_CONTEXT}
    context.update(v2.code_hashes())
    context.update(
        modules_in_order=["frameworks/2025.3.1"],
        execution_allocation={"nodes": 1},
        authorized_job_id="1.synthetic",
    )
    context.pop("v1_evaluator_sha256")
    context.update(overrides)
    return context


@pytest.mark.parametrize(
    ("context", "environment", "device", "code", "reason"),
    [
        (
            {"v2_observer_sha256": "0" * 64},
            {},
            "xpu:0",
            2,
            "EvidenceError: executing v2_observer_sha256 differs",
        ),
        ({}, {}, "xpu:0", 2, "EvidenceError: observed PBS allocation/module evidence"),
        (
            {},
            {"PBS_JOBID": "2.other", "LOADEDMODULES": "frameworks/2025.3.1"},
            "xpu:0",
            1,
            "CheckpointError: observed allocation/modules differ",
        ),
        (
            {},
            {"PBS_JOBID": "1.synthetic", "LOADEDMODULES": "frameworks/2025.3.1"},
            "cpu",
            2,
            "UnsupportedRuntimeError: frozen Aurora screen requires explicit indexed xpu:N",
        ),
    ],
)
def test_execute_records_a_scored_result_for_each_admission_refusal(
    tmp_path, monkeypatch, context, environment, device, code, reason
):
    monkeypatch.setattr(v1, "_git", lambda *args: "" if args[0] == "status" else "0" * 40)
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
    assert v2.main(argv) == code
    result = json.loads((output / "result.json").read_bytes())
    assert result["failure_reasons"][0].startswith(reason)
    assert result["evidence_level"] == "proposed" and result["session"]["captures"] == []
    assert result["status"] == ("fail" if code == 1 else "unresolved")
    assert result["screen_score"]["status"] == (scorer.FAIL if code == 1 else scorer.UNRESOLVED)
    manifest = json.loads((output / "artifact-manifest.json").read_bytes())
    assert {item["relative_path"] for item in manifest["files"]} == {
        "session-journal.jsonl",
        "result.json",
    }
    stages = [json.loads(line)["stage"] for line in (output / "session-journal.jsonl").open()]
    assert stages == ["admitted", "finalize_start"]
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
