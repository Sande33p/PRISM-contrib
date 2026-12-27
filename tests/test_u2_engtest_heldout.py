"""Synthetic CPU tests for the engineering test's held-out scores and deterministic mode.

The held-out set is a second synthetic feature set of other objects. No CPU
operation raises torch's nondeterminism alert, so alerts are Python warnings
with torch's alert text. No real model, tokenizer or accelerator is involved.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
import warnings
from types import SimpleNamespace

import pytest
import torch
from src.training import u2_projector_engtest as engtest

from test_u2_engtest_cli import PINS, argv, at, status, toy_loader
from test_u2_engtest_cli import cli as _cli_fixture
from test_u2_engtest_train import (
    CAPTIONS,
    draw_globals,
    fake_codec,
    fresh_forward,
    run,
    seed_globals,
    write_features,
)
from test_u2_native_contract import CONTRACT, SYNTHETIC

cli = _cli_fixture

HELDOUT_CAPTIONS = (
    "Weak continuum with a sharp red edge.",
    "Two narrow emission lines in the blue.",
    "Smooth spectrum with mild absorption.",
)
CONFIG = engtest.TrainConfig(steps=4, grad_accum=2, lr=1e-3, block_size=4)
ALERT_TAIL = (
    ", but you set 'torch.use_deterministic_algorithms(True, warn_only=True)'. You can file "
    "an issue at https://github.com/pytorch/pytorch/issues to help us prioritize adding "
    "deterministic support for this operation."
)
SWITCHES = {
    "deterministic_algorithms",
    "deterministic_warn_only",
    "mkldnn_deterministic",
    "fill_uninitialized_memory",
}


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_heldout(root, captions=HELDOUT_CAPTIONS, *, offset=50):
    return write_features(root, captions, seed=1, split="development", offset=offset)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A 4-step run on the fit set that keeps its step-2 and step-4 checkpoints."""
    base = tmp_path_factory.mktemp("heldout")
    fit = engtest.load_feature_set(write_features(base / "fit", split="fit"))
    heldout = engtest.load_feature_set(write_heldout(base / "heldout"))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        control = engtest.RunControl(checkpoint_every=2)
        record = run(fresh_forward(), fit, base / "run", "solo", config=CONFIG, control=control)
    finally:
        torch.set_num_threads(previous)
    return SimpleNamespace(base=base, run_dir=base / "run", fit=fit, heldout=heldout, record=record)


def heldout_plan(forward, heldout):
    return engtest.build_data_plan(
        heldout,
        fake_codec(),
        CONTRACT,
        native_config=SYNTHETIC,
        capacity=forward.capacity,
        block_size=CONFIG.block_size,
        min_admitted=1,
    )


def eval_projector(trained, step, forward, *, run_dir=None, features=None, config=CONFIG):
    return engtest.load_eval_projector(
        trained.run_dir if run_dir is None else run_dir,
        step,
        forward=forward,
        features=trained.fit if features is None else features,
        config=config,
    )


def score(forward, heldout, plan, projector):
    return engtest.evaluate_projector(
        forward=forward,
        heldout=heldout,
        plan=plan,
        projector=projector,
        contract=CONTRACT,
        native_config=SYNTHETIC,
        config=CONFIG,
    )


def alert(operation):
    warnings.warn(f"{operation} {engtest.ALERT_MARK}{ALERT_TAIL}", UserWarning, stacklevel=2)


# ------------------------------------------------------------------------------------
# Caption codec


def test_caption_codec_checks_each_new_caption_once():
    texts, checks = [], []

    def hf_tokenizer(text, **kwargs):
        texts.append(text)
        return SimpleNamespace(input_ids=[int(word) for word in text.split()])

    bound = SimpleNamespace(
        render=lambda *, system_prompt, user_text: SimpleNamespace(
            prompt_ids=(7, 8, 9), tokenizer_digest="sha256:" + "7" * 64, renderer_revision="r1"
        ),
        tokenizer=hf_tokenizer,
        verify_binding=lambda: checks.append(True),
    )
    codec = engtest.u2_caption_codec(bound, prompt_vocab_size=60, special_ids=(50, 51))
    assert [codec.encode("4 5 6") for _ in range(3)] == [(4, 5, 6)] * 3
    assert texts == ["4 5 6"] and len(checks) == 1  # accepted once, then remembered

    for _ in range(2):  # refusals are not remembered: each one is checked again
        with pytest.raises(engtest.EngtestRefused):
            codec.encode("4 60")
    assert texts == ["4 5 6", "4 60", "4 60"] and len(checks) == 3
    with pytest.raises(engtest.EngtestRefused):
        codec.encode("4 <answer> 5")  # a marker is refused before the tokenizer
    assert len(texts) == 3

    def broken():
        raise engtest.EngtestRefused("binding changed")

    bound.verify_binding = broken
    with pytest.raises(engtest.EngtestRefused, match="binding changed"):
        codec.encode("7 8")
    assert codec.encode("4 5 6") == (4, 5, 6)  # an accepted caption stays accepted
    bound.verify_binding = lambda: checks.append(True)
    assert codec.encode("7 8") == (7, 8)  # a failed check was not remembered
    assert texts[-1] == "7 8" and len(checks) == 4


# ------------------------------------------------------------------------------------
# Held-out features and scores


def test_heldout_seeds_depend_on_the_candidate_alone():
    seeds = [engtest.heldout_seed(index) for index in range(150, 160)]
    assert seeds == [engtest.heldout_seed(index) for index in range(150, 160)]
    assert len(set(seeds)) == len(seeds) and all(0 <= seed < 2**31 for seed in seeds)
    # Pinned: a change of derivation would silently change every held-out mask.
    assert engtest.heldout_seed(0) == 1336562119
    assert engtest.heldout_seed(150) == 124785799


def test_heldout_features_must_be_disjoint_and_compatible(trained):
    fit, heldout = trained.fit, trained.heldout
    assert engtest.check_heldout_features(fit, heldout) == {
        "training_split": "fit",
        "heldout_split": "development",
        "samples": len(HELDOUT_CAPTIONS),
        "features_manifest_sha256": heldout.manifest_sha256,
    }
    unnamed_fit = dataclasses.replace(
        fit, manifest={k: v for k, v in fit.manifest.items() if k != "split"}
    )
    assert engtest.check_heldout_features(unnamed_fit, heldout)["training_split"] is None

    key = sorted(heldout.feature_identity)[0]
    first = dict(heldout.samples[0])
    grouped_fit = dataclasses.replace(
        fit, samples=tuple({**s, "group_id": f"g{i}"} for i, s in enumerate(fit.samples))
    )
    cases = {
        "are the training features": (fit, fit),
        "another encoder or codec": (
            fit,
            dataclasses.replace(heldout, feature_identity={**heldout.feature_identity, key: "x"}),
        ),
        "another dataset revision": (
            fit,
            dataclasses.replace(heldout, source_revision="synthetic-source-v2"),
        ),
        "another prefix length": (
            fit,
            dataclasses.replace(heldout, features=heldout.features[:, :2]),
        ),
        "a split other than the training split": (
            fit,
            dataclasses.replace(
                heldout, manifest={**heldout.manifest, "split": {"selected": "fit"}}
            ),
        ),
        "must name a split": (
            fit,
            dataclasses.replace(
                heldout, manifest={k: v for k, v in heldout.manifest.items() if k != "split"}
            ),
        ),
        "share a candidate_index": (
            fit,
            dataclasses.replace(
                heldout,
                samples=(
                    {**first, "candidate_index": fit.samples[1]["candidate_index"]},
                    *heldout.samples[1:],
                ),
            ),
        ),
        "share a source_digest": (
            fit,
            dataclasses.replace(
                heldout,
                samples=(
                    {**first, "source_digest": fit.samples[2]["source_digest"]},
                    *heldout.samples[1:],
                ),
            ),
        ),
        "share a group_id": (
            grouped_fit,
            dataclasses.replace(
                heldout, samples=({**first, "group_id": "g1"}, *heldout.samples[1:])
            ),
        ),
    }
    for message, (training, candidate) in cases.items():
        with pytest.raises(engtest.EngtestRefused, match=message):
            engtest.check_heldout_features(training, candidate)
    # Samples without a group are not a shared group.
    ungrouped = dataclasses.replace(
        heldout, samples=({**first, "group_id": None}, *heldout.samples[1:])
    )
    assert engtest.check_heldout_features(grouped_fit, ungrouped)["samples"] == 3


def test_eval_projectors_are_the_initial_projector_or_a_verified_checkpoint(trained):
    forward = fresh_forward()
    initial, source = eval_projector(trained, 0, forward, run_dir=None)
    assert source == {"step": 0, "source": "initial_projector", "seed": CONFIG.seed}
    expected = engtest.initial_projector(CONFIG.seed).state_dict()
    assert all(torch.equal(initial.state_dict()[name], expected[name]) for name in expected)
    unrun, _ = engtest.load_eval_projector(
        None, 0, forward=forward, features=trained.fit, config=CONFIG
    )
    assert all(torch.equal(unrun.state_dict()[name], expected[name]) for name in expected)

    states = {}
    for step in (2, 4):
        projector, source = eval_projector(trained, step, forward)
        _, info = engtest.read_state(trained.run_dir, step=step)
        assert source == {"step": step, "source": "checkpoint", "checkpoint": info}
        assert all(parameter.grad is None for parameter in projector.parameters())
        states[step] = projector.state_dict()
    assert any(not torch.equal(states[2][name], states[4][name]) for name in expected)
    assert any(not torch.equal(states[4][name], expected[name]) for name in expected)

    other = dataclasses.replace(CONFIG, lr=2e-3)
    refusals = {
        "must be an integer": dict(step=-1),
        "checkpoint sidecar": dict(step=3),  # never saved
        "needs a run directory": dict(step=2, missing_run=True),
        "train_config_digest": dict(step=2, config=other),
        "features_manifest_sha256": dict(step=2, features=trained.heldout),
    }
    for message, case in refusals.items():
        with pytest.raises(engtest.EngtestRefused, match=message):
            engtest.load_eval_projector(
                None if case.get("missing_run") else trained.run_dir,
                case["step"],
                forward=forward,
                features=case.get("features", trained.fit),
                config=case.get("config", CONFIG),
            )


def test_heldout_scores_use_fixed_masks_and_leave_no_trace(trained):
    forward = fresh_forward()
    plan = heldout_plan(forward, trained.heldout)
    assert plan.admitted == (0, 1, 2)
    initial, _ = eval_projector(trained, 0, forward)
    final, _ = eval_projector(trained, 4, forward)
    before = {name: value.detach().clone() for name, value in final.state_dict().items()}

    seed_globals(77)
    first = score(forward, trained.heldout, plan, final)
    after = draw_globals()
    seed_globals(77)
    assert after == draw_globals()  # every RNG state is restored
    assert all(parameter.grad is None for parameter in final.parameters())
    assert all(torch.equal(before[name], final.state_dict()[name]) for name in before)
    forward.verify_frozen(full=True)

    assert first["schema"] == engtest.HELDOUT_SCHEMA and first["plan_digest"] == plan.digest
    samples = first["samples"]
    assert first["count"] == 3 and [s["sample_index"] for s in samples] == [0, 1, 2]
    assert [s["compile_seed"] for s in samples] == [
        engtest.heldout_seed(sample["candidate_index"]) for sample in trained.heldout.samples
    ]
    scored = [s for s in samples if not s["supervised_skip"]]
    assert first["scored"] == len(scored) >= 1
    weight = sum(s["supervised_weight"] for s in scored)
    assert first["supervised_weight"] == weight
    assert first["weighted_loss_mean"] == pytest.approx(
        sum(s["loss"] * s["supervised_weight"] for s in scored) / weight
    )
    assert first["loss_mean"] == pytest.approx(sum(s["loss"] for s in scored) / len(scored))

    # A new process (a new forward) gives the same numbers; another projector is scored
    # on exactly the same masked tokens and gets another loss.
    assert score(fresh_forward(), trained.heldout, plan, final) == first
    untrained = score(forward, trained.heldout, plan, initial)
    assert untrained["batch_digests_sha256"] == first["batch_digests_sha256"]
    assert [s["batch_digest"] for s in untrained["samples"]] == [s["batch_digest"] for s in samples]
    assert untrained["weighted_loss_mean"] != first["weighted_loss_mean"]


def test_heldout_scoring_refuses_a_wrong_forward_or_plan(trained):
    forward = fresh_forward()
    plan = heldout_plan(forward, trained.heldout)
    projector, _ = eval_projector(trained, 0, forward)
    with pytest.raises(engtest.EngtestRefused, match="U2NativeForward"):
        score(SimpleNamespace(), trained.heldout, plan, projector)
    fit_plan = heldout_plan(forward, trained.fit)
    with pytest.raises(engtest.EngtestRefused, match="other features"):
        score(forward, trained.heldout, fit_plan, projector)


def test_a_non_finite_projector_stops_in_the_forward_and_restores_the_rng(trained):
    forward = fresh_forward()
    plan = heldout_plan(forward, trained.heldout)
    projector, _ = eval_projector(trained, 0, forward)
    with torch.no_grad():
        for parameter in projector.parameters():
            parameter.fill_(float("nan"))
    seed_globals(5)
    with pytest.raises(ValueError, match="native logits are not finite"):
        score(forward, trained.heldout, plan, projector)
    after = draw_globals()
    seed_globals(5)
    assert after == draw_globals()


def test_a_non_finite_heldout_loss_fails_and_restores_the_rng(trained, monkeypatch):
    forward = fresh_forward()
    plan = heldout_plan(forward, trained.heldout)
    projector, _ = eval_projector(trained, 0, forward)
    real = engtest.native_objective

    def nan_loss(output, *, policy):
        result = real(output, policy=policy)
        return dataclasses.replace(result, loss=result.loss * float("nan"))

    monkeypatch.setattr(engtest, "native_objective", nan_loss)
    seed_globals(5)
    with pytest.raises(engtest.EngtestFailed, match="non-finite held-out loss for sample"):
        score(forward, trained.heldout, plan, projector)
    after = draw_globals()
    seed_globals(5)
    assert after == draw_globals()


# ------------------------------------------------------------------------------------
# Deterministic mode


def test_deterministic_mode_counts_alerts_and_passes_other_warnings():
    before = engtest.determinism_state()
    assert set(before) == SWITCHES and all(type(value) is bool for value in before.values())
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        outer = warnings.showwarning
        with engtest.deterministic_mode(True) as alerts:
            inside = engtest.determinism_state()
            for _ in range(3):  # the same line: counted every time, not once
                alert("index_add_xpu")
            alert("put_")
            warnings.warn("an unrelated warning", RuntimeWarning, stacklevel=1)
        assert warnings.showwarning is outer
        alert("after_the_context")  # no longer counted; an ordinary warning again
    assert inside == {
        **before,
        "deterministic_algorithms": True,
        "deterministic_warn_only": True,
        "mkldnn_deterministic": True,
    }
    assert engtest.determinism_state() == before
    assert alerts.record() == {
        "operations": {"index_add_xpu": 3, "put_": 1},
        "dropped": 0,
        "total": 4,
    }
    assert [(item.category, str(item.message)[:17]) for item in log] == [
        (RuntimeWarning, "an unrelated warn"),
        (UserWarning, "after_the_context"),
    ]


def test_alerts_are_counted_whatever_the_warning_filters():
    before = engtest.determinism_state()
    for action in ("ignore", "error", "default"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with engtest.deterministic_mode(False) as alerts:
                inside = engtest.determinism_state()
                for _ in range(5):
                    alert("scatter_add_xpu")
        assert alerts.record() == {"operations": {"scatter_add_xpu": 5}, "dropped": 0, "total": 5}
        assert inside == before  # False changes no switch


def test_deterministic_mode_restores_every_switch():
    before = engtest.determinism_state()
    with pytest.raises(RuntimeError, match="boom"):
        with engtest.deterministic_mode(True):
            raise RuntimeError("boom")
    assert engtest.determinism_state() == before
    for value in (1, None, "yes"):
        with pytest.raises(engtest.EngtestRefused, match="must be a bool"):
            with engtest.deterministic_mode(value):
                pass
    assert engtest.determinism_state() == before

    torch.use_deterministic_algorithms(True)  # a caller's strict mode survives the context
    try:
        with engtest.deterministic_mode(True):
            assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(
            before["deterministic_algorithms"], warn_only=before["deterministic_warn_only"]
        )
    assert engtest.determinism_state() == before


def test_alert_counts_are_bounded():
    alerts = engtest.DeterminismAlerts()
    for index in range(alerts.LIMIT + 6):
        alerts.note(f"op_{index:03d} {engtest.ALERT_MARK}{ALERT_TAIL}")
    alerts.note(f"op_000 {engtest.ALERT_MARK}{ALERT_TAIL}")
    record = alerts.record()
    assert list(record["operations"]) == sorted(record["operations"])
    assert len(record["operations"]) == alerts.LIMIT and record["operations"]["op_000"] == 2
    assert record["dropped"] == 6 and record["total"] == alerts.LIMIT + 7

    named = engtest.DeterminismAlerts()
    named.note(f"{engtest.ALERT_MARK}{ALERT_TAIL}")
    named.note("y" * 500 + f" {engtest.ALERT_MARK}")
    assert named.record()["operations"] == {"unknown": 1, "y" * 160: 1}


# ------------------------------------------------------------------------------------
# The training CLI


def heldout_args(heldout, diagnostics, *targets):
    return [
        "--checkpoint-every",
        "2",
        "--diagnostics-dir",
        str(diagnostics),
        "--heldout-features-dir",
        str(heldout),
        "--heldout-features-manifest-sha256",
        engtest.sha256_file(heldout / "manifest.json"),
        *[item for target in targets for item in ("--heldout-eval", target)],
    ]


def read_record(path):
    return json.loads(path.read_text())


def test_cli_scores_heldout_targets_in_both_jobs(cli, tmp_path, capsys):
    """The PBS layout: job 1 scores four targets after part-a and the reference, job 2 two."""
    features = write_features(tmp_path / "features", split="fit")
    heldout = write_heldout(tmp_path / "heldout")
    job1, job2 = tmp_path / "u2-engtest-101", tmp_path / "u2-engtest-202"
    job1.mkdir()
    job2.mkdir()
    calls = []
    targets_1 = ("reference:4", "reference:0", "run:2", "reference:2")
    first = argv(
        tmp_path,
        features,
        "part-a",
        "--force-stop-after-step",
        "2",
        "--reference-dir",
        str(job1 / "reference"),
        *heldout_args(heldout, job1 / "diagnostics", *targets_1),
    )
    loader = toy_loader(cli, calls, job=101, uuid="aaaa-1")
    assert cli.train_projector.main(at(first, "--run-dir", job1 / "run"), loader=loader) == 0
    captured = capsys.readouterr()
    part_1 = json.loads(captured.out)
    assert part_1["status"] == "written" and calls == ["part-a"]
    brief = part_1["diagnostics"]
    assert brief["file"] == "diagnostics-part-a.json" and brief["alerts"] == 0
    assert brief["heldout_status"] == "scored"
    assert [(t["target"], t["status"]) for t in brief["heldout"]] == [
        (t, "scored") for t in targets_1
    ]
    assert all(type(t["weighted_loss_mean"]) is float for t in brief["heldout"])
    phases = [
        "imports",
        "admission",
        "features",
        "heldout.features",
        "load",
        "train.part-a",
        "train.reference",
        "heldout.plan",
        "heldout.reference-4",
        "heldout.reference-0",
        "heldout.run-2",
        "heldout.reference-2",
    ]
    printed = [line.split()[1] for line in captured.err.splitlines() if "engtest-phase" in line]
    assert printed == phases and set(part_1["phase_s"]) == {*phases, "load.toy"}

    record = read_record(job1 / "diagnostics" / "diagnostics-part-a.json")
    assert record["schema"] == cli.train_projector.DIAGNOSTICS_SCHEMA
    assert record["status"] == "written" and record["scientific_claim"] == "none"
    assert record["deterministic_requested"] is False and record["alerts"]["total"] == 0
    assert [run["label"] for run in record["runs"]] == ["part-a", "reference"]
    section = record["heldout"]
    assert section["status"] == "scored" and section["requested"] == list(targets_1)
    assert section["features"]["heldout_split"] == "development"
    assert section["plan"]["counts"] == {"samples": 3, "admitted": 3, "excluded": 0}
    results = {t["target"]: t["result"] for t in section["targets"]}
    sources = {t["target"]: t["source"] for t in section["targets"]}
    assert sources["reference:0"]["source"] == "initial_projector"
    assert (
        sources["run:2"]["checkpoint"]["step"] == 2
        and sources["reference:2"]["source"] == "checkpoint"
    )
    assert len({r["batch_digests_sha256"] for r in results.values()}) == 1  # one set of masks
    assert results["run:2"]["samples"] == results["reference:2"]["samples"]  # CPU: same weights
    assert (
        results["reference:0"]["weighted_loss_mean"] != results["reference:4"]["weighted_loss_mean"]
    )
    text = (job1 / "diagnostics" / "diagnostics-part-a.json").read_text()
    assert not any(caption in text for caption in (*CAPTIONS, *HELDOUT_CAPTIONS))
    assert "pbs-server" not in text

    shutil.copytree(job1 / "run", job2 / "run")  # what part 2 of the PBS script does
    second = argv(
        tmp_path,
        features,
        "part-b",
        "--resume",
        *heldout_args(heldout, job2 / "diagnostics", "run:4", "run:2"),
    )
    loader = toy_loader(cli, calls, job=202, uuid="bbbb-2")
    assert cli.train_projector.main(at(second, "--run-dir", job2 / "run"), loader=loader) == 0
    part_2 = status(capsys)
    assert part_2["diagnostics"]["heldout_status"] == "scored"
    results_2 = {
        t["target"]: t["result"]
        for t in read_record(job2 / "diagnostics" / "diagnostics-part-b.json")["heldout"]["targets"]
    }
    assert results_2["run:2"] == results["run:2"]  # one checkpoint, two processes
    assert results_2["run:4"]["samples"] == results["reference:4"]["samples"]

    # The held-out scores and the extra step-2 checkpoints leave the frozen check alone.
    output = job2 / "continuity.json"
    check = ["--run-dir", str(job2 / "run"), "--reference-dir", str(job1 / "reference"), *PINS]
    assert cli.verify_continuity.main([*check, "--output", str(output)]) == 0
    assert status(capsys)["status"] == "passed"
    report = read_record(output)
    assert report["passed"] and report["loss_bitwise"] and report["layout"] == "two-job"


def test_cli_heldout_problems_never_change_the_exit_code(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features", split="fit")
    heldout = write_heldout(tmp_path / "heldout")

    def train(label, *extra):
        args = at(argv(tmp_path, features, label, *extra), "--run-dir", tmp_path / f"run-{label}")
        assert cli.train_projector.main(args, loader=toy_loader(cli, [])) == 0
        line = status(capsys)
        assert line["status"] == "written"
        record = read_record(tmp_path / f"diag-{label}" / f"diagnostics-{label}.json")
        assert record["status"] == "written"
        return line, record["heldout"]

    overlapping = write_heldout(tmp_path / "overlapping", offset=0)  # the fit set's objects
    line, section = train("overlap", *heldout_args(overlapping, tmp_path / "diag-overlap", "run:4"))
    assert (
        line["diagnostics"]["heldout_status"] == "refused" and line["diagnostics"]["heldout"] == []
    )
    assert "candidate_index" in section["error"] and "heldout.plan" not in line["phase_s"]

    line, section = train(
        "partial", *heldout_args(heldout, tmp_path / "diag-partial", "run:3", "run:4")
    )
    assert line["diagnostics"]["heldout_status"] == "partial"
    assert [(t["target"], t["status"]) for t in line["diagnostics"]["heldout"]] == [
        ("run:3", "refused"),
        ("run:4", "scored"),
    ]
    assert "checkpoint sidecar" in section["targets"][0]["error"]

    late = ["--deadline-unix", str(time.time() + 3600), "--heldout-first-estimate-s", "7200"]
    line, section = train("late", *heldout_args(heldout, tmp_path / "diag-late", "run:4"), *late)
    assert line["diagnostics"]["heldout_status"] == "skipped_deadline" and section["targets"] == []

    marked = write_heldout(
        tmp_path / "marked", tuple(f"Line {m} here." for m in engtest.INPUT_MARKERS[:3])
    )
    line, section = train("unplanned", *heldout_args(marked, tmp_path / "diag-unplanned", "run:4"))
    assert section["status"] == "plan_refused" and "at least 1" in section["error"]


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        # A refusal ends at once, so its time must not replace the first estimate.
        (("run:3", "run:4"), [("run:3", "refused"), ("run:4", "skipped_deadline")]),
        # A scored target's time does replace it.
        (("run:4", "run:2"), [("run:4", "scored"), ("run:2", "scored")]),
    ],
    ids=("refused-first", "scored-first"),
)
def test_only_a_scored_target_replaces_the_first_heldout_estimate(
    cli, tmp_path, capsys, monkeypatch, targets, expected
):
    # Found in review (PR 12): the near-zero time of a refused target replaced the
    # first estimate, so the next target could start too close to the deadline.
    features = write_features(tmp_path / "features", split="fit")
    heldout = write_heldout(tmp_path / "heldout")
    now = [time.time()]  # the injected clock stands still unless the test moves it
    real_mark = cli.train_projector._Phases.mark
    first_done = "heldout." + targets[0].replace(":", "-")

    def mark(self, name):
        real_mark(self, name)
        if name == first_done:
            now[0] += 2500.0  # leaves 1100 s: the 1000 s estimate plus 300 s margin is late

    monkeypatch.setattr(cli.train_projector._Phases, "mark", mark)
    late = ["--deadline-unix", str(now[0] + 3600), "--heldout-first-estimate-s", "1000"]
    args = argv(tmp_path, features, "solo", *heldout_args(heldout, tmp_path / "d", *targets), *late)
    args = at(args, "--run-dir", tmp_path / "run")
    assert cli.train_projector.main(args, loader=toy_loader(cli, []), clock=lambda: now[0]) == 0
    line = status(capsys)
    assert [(t["target"], t["status"]) for t in line["diagnostics"]["heldout"]] == expected


def test_cli_refuses_inconsistent_heldout_requests(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features", split="fit")
    heldout = write_heldout(tmp_path / "heldout")
    diagnostics = tmp_path / "diagnostics"
    existing = tmp_path / "existing"
    existing.mkdir()
    pair = [
        "--heldout-features-dir",
        str(heldout),
        "--heldout-features-manifest-sha256",
        engtest.sha256_file(heldout / "manifest.json"),
    ]
    to = ["--diagnostics-dir", str(diagnostics)]
    cases = {
        "evals without features": (["--heldout-eval", "run:2", *to], "go together"),
        "features without evals": ([*pair, *to], "go together"),
        "a directory without its SHA": ([*pair[:2], "--heldout-eval", "run:2", *to], "go together"),
        "no diagnostics directory": ([*pair, "--heldout-eval", "run:2"], "needs --diagnostics-dir"),
        "a repeated target": (
            [*pair, "--heldout-eval", "run:2", "--heldout-eval", "run:2", *to],
            "repeats",
        ),
        "a step beyond --steps": ([*pair, "--heldout-eval", "run:5", *to], "beyond --steps"),
        "a reference without one": (
            [*pair, "--heldout-eval", "reference:0", *to],
            "--reference-dir",
        ),
        "a negative estimate": (
            [*pair, "--heldout-eval", "run:2", *to, "--heldout-first-estimate-s", "-1"],
            "finite number",
        ),
        "a NaN estimate": (
            [*pair, "--heldout-eval", "run:2", *to, "--heldout-first-estimate-s", "nan"],
            "finite number",
        ),
        "an existing diagnostics directory": (
            [*pair, "--heldout-eval", "run:2", "--diagnostics-dir", str(existing)],
            "new directory",
        ),
    }
    for name, (extra, message) in cases.items():
        calls = []
        args = argv(tmp_path, features, "part-a", *extra)
        assert cli.train_projector.main(args, loader=toy_loader(cli, calls)) == 2, name
        refused = status(capsys)
        assert refused["status"] == "refused" and refused["phase"] == "admission", name
        assert message in refused["error"], name
        assert calls == [] and not (tmp_path / "run").exists(), name
        assert not diagnostics.exists() and list(existing.iterdir()) == [], name
    for target in ("other:1", "run:x", "run:-1", "run:", "run:1234567"):
        with pytest.raises(SystemExit) as info:
            cli.train_projector.main(
                argv(tmp_path, features, "part-a", *pair, *to, "--heldout-eval", target)
            )
        assert info.value.code == 2
    capsys.readouterr()


def test_cli_deterministic_mode_is_recorded_and_restored(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features")
    before = engtest.determinism_state()
    lines, records = {}, {}
    for label, extra in (("plain", ()), ("strict", ("--deterministic",))):
        args = argv(tmp_path, features, label, *extra, "--diagnostics-dir", str(tmp_path / label))
        args = at(args, "--run-dir", tmp_path / f"run-{label}")
        assert cli.train_projector.main(args, loader=toy_loader(cli, [])) == 0
        assert engtest.determinism_state() == before  # restored when the process would end
        lines[label] = status(capsys)
        records[label] = read_record(tmp_path / label / f"diagnostics-{label}.json")
    assert records["plain"]["deterministic_requested"] is False
    assert records["plain"]["determinism"] == before
    assert records["strict"]["deterministic_requested"] is True
    assert records["strict"]["determinism"] == {
        **before,
        "deterministic_algorithms": True,
        "deterministic_warn_only": True,
        "mkldnn_deterministic": True,
    }
    for label in ("plain", "strict"):
        assert records[label]["alerts"] == {"operations": {}, "dropped": 0, "total": 0}
        assert records[label]["alerts_after_training"] == records[label]["alerts"]
        assert records[label]["heldout"] == {"status": "not_requested", "targets": []}
        assert lines[label]["diagnostics"] == {
            "file": f"diagnostics-{label}.json",
            "alerts": 0,
            "heldout_status": "not_requested",
            "heldout": [],
        }
    # CPU kernels are deterministic either way, so the trained numbers are the same.
    assert lines["strict"]["runs"][0]["loss_mean"] == lines["plain"]["runs"][0]["loss_mean"]


def test_runtime_record_carries_the_determinism_switches(cli):
    with engtest.deterministic_mode(True):
        inside = cli.train_projector.runtime_record(torch.device("cpu"), "cpu")
    outside = cli.train_projector.runtime_record(torch.device("cpu"), "cpu")
    assert SWITCHES <= set(inside) and SWITCHES <= set(outside)
    assert inside["deterministic_algorithms"] and inside["mkldnn_deterministic"]
    assert {key: outside[key] for key in SWITCHES} == engtest.determinism_state()
    assert list(outside)[-1] == "pbs_jobid"
    # Two jobs in different modes never have equal identities.
    assert {k: v for k, v in inside.items() if k != "pbs_jobid"} != {
        k: v for k, v in outside.items() if k != "pbs_jobid"
    }


def test_runtime_record_has_exactly_the_fields_the_checks_require(cli):
    # Found in review (PR 12): the checks took any non-empty runtime record; now they
    # require these fields, so the CLI must write all of them and nothing else.
    record = cli.train_projector.runtime_record(torch.device("cpu"), "cpu")
    assert tuple(record) == engtest.RUNTIME_FIELDS
    assert tuple(record["package_versions"]) == engtest.RUNTIME_PACKAGES
    assert engtest._runtime_problems(record) == []
