"""Tests for the config-driven arm training workflow (CPU toy arms, no weights)."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.data import split_manifest as sm
from src.training import ModelTrainer, arm_toy
from src.training import arm_workflow as aw
from src.training import reduction as red

yaml = pytest.importorskip("yaml")

WINDOWS = 4


def make_config(tmp_path: Path, arm: str = bplan.U2_ARM, **changes):
    values = dict(
        arm=arm,
        seed=42,
        windows=WINDOWS,
        accumulation=2,
        ranks=2,
        save_every=2,
        eval_every=2,
        warmup_steps=1,
        dry_run=True,
        output_dir=str(tmp_path / arm),
    )
    values.update(changes)
    return aw.WorkflowConfig(**values)


@pytest.fixture(scope="module")
def manifest():
    return arm_toy.synthetic_manifest()


@pytest.fixture(scope="module")
def plan(manifest):
    return aw.build_plan(make_config(Path("unused")), manifest)


def run_arm(tmp_path, arm, manifest, plan, **kwargs):
    return aw.train(make_config(tmp_path, arm), manifest=manifest, plan=plan, **kwargs)


# --------------------------------------------------------------------------------------------
# Config and budget
# --------------------------------------------------------------------------------------------


def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    with pytest.raises(aw.WorkflowError, match="unknown config keys"):
        aw.WorkflowConfig.from_mapping({"arm": bplan.U2_ARM, "dry_run": True, "lr": 1})
    for bad in (
        {"arm": "other"},
        {"windows": 0},
        {"learning_rate": float("nan")},
        {"scheduler_type": "linear"},
        {"sample_every": "never"},
        {"objective": "nemotron_joint_sft"},
        {"dry_run": False},
        {"max_nonfinite_windows": 0},
        {"max_nonfinite_windows": True},
    ):
        with pytest.raises(aw.WorkflowError):
            make_config(tmp_path, **bad)
    # A safety control, not a matched field: it does not change the digest a resume checks.
    assert make_config(tmp_path, max_nonfinite_windows=3).digest == make_config(tmp_path).digest


def test_config_from_catalog_budget_matches_the_benchmark(tmp_path):
    assert bplan.catalog_budget()["max_steps"] == 5000
    config = aw.WorkflowConfig(arm=bplan.U2_ARM, dry_run=True)
    assert (config.windows, config.accumulation, config.per_rank_batch, config.ranks) == (
        5000,
        4,
        1,
        6,
    )
    assert config.global_examples_per_update == 24
    assert config.lr_connector == 2 * config.learning_rate


def test_matched_fields_must_agree_across_arms(tmp_path):
    arms = aw.iter_arm_configs(make_config(tmp_path))
    aw.check_matched(arms)
    assert len({config.digest for config in arms}) == 3
    for change in ({"learning_rate": 1e-4}, {"seed": 43}, {"accumulation": 4}):
        with pytest.raises(aw.WorkflowError, match="matched fields"):
            aw.check_matched([arms[0], dataclasses.replace(arms[1], **change)])


def test_config_file_round_trip(tmp_path):
    base = make_config(tmp_path)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(base.to_dict()), encoding="utf-8")
    assert aw.load_config(path) == base
    assert aw.load_config(path, seed=7).seed == 7


# --------------------------------------------------------------------------------------------
# Manifest and plan
# --------------------------------------------------------------------------------------------


def test_streams_use_only_training_ids(manifest, plan):
    held_out = {
        record.example_id
        for task in sm.SOURCES
        for role in ("final_eval",)
        for record in _records(manifest, task, role)
    }
    assert held_out
    planned = {record.example_id for record in plan.records}
    assert planned and not planned & held_out


def _records(manifest, task, role):
    try:
        return manifest.records_for(task, role)
    except sm.SplitManifestError:
        return ()


def test_plan_digest_and_manifest_digest_are_checked(tmp_path, manifest, plan):
    config = make_config(tmp_path, plan_digest=plan.digest, manifest_digest=manifest.digest)
    assert aw.build_plan(config, manifest).digest == plan.digest
    with pytest.raises(aw.WorkflowError, match="manifest digest"):
        aw.build_plan(make_config(tmp_path, manifest_digest="0" * 64), manifest)
    with pytest.raises(aw.WorkflowError, match="plan digest"):
        aw.build_plan(make_config(tmp_path, plan_digest="0" * 64), manifest)


def test_plan_follows_the_seed_and_the_budget(tmp_path, manifest, plan):
    other = aw.build_plan(make_config(tmp_path, seed=43), manifest)
    assert other.digest != plan.digest
    assert aw.build_plan(make_config(tmp_path), manifest).digest == plan.digest
    trainer_config = make_config(tmp_path, accumulation=3)
    with pytest.raises(aw.WorkflowError, match="does not match the config"):
        aw.ArmTrainer(
            trainer_config,
            arm_toy.toy_adapter(trainer_config),
            arm_toy.toy_provider(trainer_config),
            plan,
            manifest_digest=manifest.digest,
        )


def test_short_stream_is_refused(tmp_path, manifest):
    with pytest.raises(aw.WorkflowError, match="training IDs"):
        aw.build_plan(make_config(tmp_path, ranks=64), manifest)


def test_full_regime_plan_builds(manifest):
    config = aw.WorkflowConfig(arm=bplan.U2_ARM, dry_run=True)
    full = aw.build_plan(config, manifest)
    assert full.regime.windows == 5000
    assert len(full.records) == 5000 * 4 * 6


def test_exclude_tasks_leaves_text_lm_out_of_the_text_route_plan_only(tmp_path, manifest):
    """``options.exclude_tasks`` reshapes a text-route plan; the arms' matched plans keep Tulu 3."""
    route = make_config(tmp_path, windows=40, options={"text_route_only": True})
    no_text = dataclasses.replace(route, options={**route.options, "exclude_tasks": ["text_lm"]})
    kept = aw.build_plan(route, manifest, mixture=aw._text_route_mixture(route))
    dropped = aw.build_plan(no_text, manifest, mixture=aw._text_route_mixture(no_text))
    assert set(kept.realized_counts()) == {"text_lm", "alm_core", "scits_qa", "kegg_qa"}
    assert set(dropped.realized_counts()) == {"alm_core", "scits_qa", "kegg_qa"}
    thirds = dict.fromkeys(("alm_core", "scits_qa", "kegg_qa"), 1 / 3)
    assert dict(dropped.regime.weights) == pytest.approx(thirds)
    # Recorded in the config digest; the matched fields do not change.
    assert no_text.digest != route.digest and no_text.matched() == route.matched()
    for options, match in (
        ({"exclude_tasks": ["text_lm"]}, "needs options.text_route_only"),
        ({"text_route_only": True, "exclude_tasks": ["alm_core"]}, "may list only"),
        ({"text_route_only": True, "exclude_tasks": "text_lm"}, "must be a list"),
    ):
        with pytest.raises(aw.WorkflowError, match=match):
            aw._text_route_mixture(dataclasses.replace(route, options=options))
    # The arms of a matched comparison carry no options: each plans the whole regime.
    for config in aw.iter_arm_configs(no_text):
        assert aw._text_route_mixture(config) is None
    assert "text_lm" in aw.build_plan(aw.iter_arm_configs(no_text)[0], manifest).realized_counts()
    # The command line plans a run config with the option the same way.
    path = tmp_path / "no_text.json"
    path.write_text(json.dumps(no_text.to_dict()), encoding="utf-8")
    assert aw.main(["plan", "--config", str(path), "--output-dir", str(tmp_path / "p")]) == 0
    written = rt.SchedulePlan.from_json((tmp_path / "p" / aw.PLAN_FILE).read_text())
    assert written.digest == dropped.digest


# --------------------------------------------------------------------------------------------
# Arms, data order and trace
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory, manifest, plan):
    root = tmp_path_factory.mktemp("arms")
    return {arm: run_arm(root, arm, manifest, plan) for arm in bplan.ARMS}


def test_all_arms_consume_the_same_planned_data(runs, plan):
    results = list(runs.values())
    aw.check_same_data(results)
    for result in results:
        assert result.next_window == WINDOWS
        rt.compare_trace(plan, result.trace).raise_for_mismatch()
        assert result.trace.arm == result.arm
    assert len({aw.trace_fingerprint(result.trace) for result in results}) == 1


def test_every_arm_trains_and_reports_components(runs):
    components = {arm: set(runs[arm].log[0]["global_counts"]) for arm in runs}
    assert components[bplan.REFERENCE_ARM] == {"text", "alm_edit", "scits_forecast", "dream_expr"}
    assert components[bplan.NEMOTRON_ARM] == {
        arm_toy.CAUSAL,
        arm_toy.DIFFUSION,
        "alm_edit",
        "scits_forecast",
        "dream_expr",
    }
    for result in runs.values():
        assert result.stepped_windows >= 1
        assert all(entry["grad_norm"] is None or entry["grad_norm"] > 0 for entry in result.log)
        assert all(
            entry["objective"] is None or entry["objective"] > 0
            for entry in result.log
            if entry["stepped"]
        )


def test_run_manifest_and_log_are_written(tmp_path, manifest, plan):
    run_arm(tmp_path, bplan.NEMOTRON_ARM, manifest, plan)
    out = tmp_path / bplan.NEMOTRON_ARM
    described = json.loads((out / aw.RUN_FILE).read_text())
    assert described["plan_digest"] == plan.digest
    assert described["manifest_digest"] == manifest.digest
    assert described["policy"] == red.POLICY
    assert described["components"][arm_toy.DIFFUSION] == pytest.approx(0.3)
    assert [g["name"] for g in described["trainable_groups"]][0] == "connector"
    assert described["global_examples_per_update"] == 4
    assert len((out / aw.LOG_FILE).read_text().splitlines()) == WINDOWS
    assert sorted(path.name for path in (out / "checkpoints").iterdir()) == [
        "step-000002",
        "step-000004",
    ]
    aw.verify_trace_dir(out / "checkpoints" / "step-000004", plan).raise_for_mismatch()


def test_sensitivity_objective_has_one_text_component(tmp_path, manifest, plan):
    config = make_config(tmp_path, bplan.NEMOTRON_ARM, objective=bplan.SENSITIVITY_POLICY)
    result = aw.train(config, manifest=manifest, plan=plan)
    assert arm_toy.ALIGNMENT in result.log[0]["global_counts"]
    assert config.run_id.endswith("seed42") and bplan.SENSITIVITY_POLICY in config.run_id


def test_decoder_loss_weights_scale_components(tmp_path, manifest, plan):
    config = make_config(tmp_path, decoder_loss_weights={"crystal": 0.5})
    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )
    assert trainer.weights["alm_edit"] == 0.5 and trainer.weights["text"] == 1.0


# --------------------------------------------------------------------------------------------
# S7 reduction equivalence
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", bplan.ARMS)
def test_simulated_ranks_match_one_concatenated_batch(tmp_path, monkeypatch, manifest, plan, arm):
    captured = {}
    real = red.step_if_active

    def spy(reduction, optimizer, scheduler=None):
        if "grads" not in captured:
            captured["grads"] = [
                None if p.grad is None else p.grad.clone()
                for group in optimizer.param_groups
                for p in group["params"]
            ]
            captured["scales"] = reduction
        return real(reduction, optimizer, scheduler)

    monkeypatch.setattr(red, "step_if_active", spy)
    monkeypatch.setattr(aw.nn.utils, "clip_grad_norm_", lambda grads, _max: torch.tensor(0.0))
    config = make_config(tmp_path, arm)
    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )
    trainer.run(until_window=1)
    reference = arm_toy.toy_adapter(config)
    provider = arm_toy.toy_provider(config)
    numerators: dict[str, torch.Tensor] = {}
    counts: dict[str, float] = {}
    for micro in range(config.accumulation):
        batch = plan.batch(0, micro)
        prepared = reference.prepare(batch.records, [provider.load(r) for r in batch.records])
        for term in reference.forward_terms(prepared):
            numerators[term.component] = numerators.get(term.component, 0) + term.numerator
            counts[term.component] = counts.get(term.component, 0.0) + float(term.count)
    weights = trainer.weights
    loss = sum(weights[name] * numerators[name] / counts[name] for name in numerators)
    loss.backward()
    expected = [
        None if p.grad is None else p.grad
        for params in reference.trainable_groups().values()
        for p in params
    ]
    grads = captured["grads"]
    assert len(grads) == len(expected)
    for got, want in zip(grads, expected, strict=True):
        if want is None or got is None:
            assert (want is None) or torch.count_nonzero(want) == 0
        else:
            torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-12)


def test_empty_window_skips_optimizer_and_scheduler(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )
    before = trainer.adapter.trainable_state()
    record = trainer._window(0, [[(rt.RankView(0, 0, 0, ()), None)]])
    assert record["stepped"] is False and record["active"] == []
    assert trainer.scheduler.last_epoch == 0
    for key, value in trainer.adapter.trainable_state().items():
        assert torch.equal(value, before[key])


def test_inactive_components_get_no_gradient(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )
    trainer.run(until_window=1)
    first = trainer.log[0]
    inactive = [name for name in first["global_counts"] if name not in first["active"]]
    assert inactive and first["cleared_grads"] > 0
    state = trainer.optimizer.state_dict()["state"]
    assert len(state) < len(trainer.params) or first["stepped"]


def test_scheduler_matches_transformers(tmp_path):
    transformers = pytest.importorskip("transformers")
    params = [torch.nn.Parameter(torch.zeros(1))]
    ours_opt = torch.optim.AdamW(params, lr=1.0)
    theirs_opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    ours = aw.cosine_schedule(ours_opt, 10, 100)
    theirs = transformers.get_cosine_schedule_with_warmup(theirs_opt, 10, 100)
    for _ in range(100):
        assert ours_opt.param_groups[0]["lr"] == pytest.approx(theirs_opt.param_groups[0]["lr"])
        ours_opt.step()
        theirs_opt.step()
        ours.step()
        theirs.step()
    assert ours_opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_optimizer_groups_follow_the_trainer(tmp_path, manifest, plan):
    config = make_config(tmp_path, learning_rate=3e-5, lr_connector=9e-5, weight_decay=0.02)
    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )
    groups = {group["name"]: group for group in trainer.optimizer.param_groups}
    assert groups["connector"]["initial_lr"] == 9e-5 or groups["connector"]["lr"] <= 9e-5
    assert all(group["weight_decay"] == 0.02 for group in groups.values())
    assert groups["decoder.crystal"]["initial_lr"] == 3e-5


def test_nothing_to_train_is_refused(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    adapter = arm_toy.toy_adapter(config)
    for params in adapter.trainable_groups().values():
        for parameter in params:
            parameter.requires_grad_(False)
    with pytest.raises(aw.NothingToTrainError):
        aw.ArmTrainer(
            config, adapter, arm_toy.toy_provider(config), plan, manifest_digest=manifest.digest
        )


# --------------------------------------------------------------------------------------------
# Checkpoints and resume
# --------------------------------------------------------------------------------------------


def _final_state(result_dir: Path):
    return torch.load(
        result_dir / "checkpoints" / f"step-{WINDOWS:06d}" / aw.STATE_FILE, weights_only=True
    )


def test_resume_equals_uninterrupted(tmp_path, manifest, plan):
    full = tmp_path / "full"
    aw.train(make_config(full, bplan.NEMOTRON_ARM), manifest=manifest, plan=plan)
    half = tmp_path / "half"
    config = make_config(half, bplan.NEMOTRON_ARM)
    aw.train(config, manifest=manifest, plan=plan, until_window=2)
    resumed = tmp_path / "resumed"
    config2 = dataclasses.replace(config, output_dir=str(resumed / bplan.NEMOTRON_ARM))
    result = aw.train(
        config2,
        manifest=manifest,
        plan=plan,
        resume=Path(config.output_dir) / "checkpoints" / "step-000002",
    )
    a = _final_state(full / bplan.NEMOTRON_ARM)
    b = _final_state(resumed / bplan.NEMOTRON_ARM)
    for key in a["trainable"]:
        assert torch.equal(a["trainable"][key], b["trainable"][key])
    assert a["scheduler"] == b["scheduler"]
    assert a["stepped_windows"] == b["stepped_windows"] == result.stepped_windows
    uninterrupted = rt.TraceCheckpoint.from_json(
        (full / bplan.NEMOTRON_ARM / "checkpoints" / "step-000004" / "trace_rank0.json").read_text()
    )
    assert result.trace.next_window == uninterrupted.next_window == WINDOWS
    rt.compare_trace(plan, result.trace).raise_for_mismatch()


def test_model_trainer_resumes_legacy_checkpoint_and_shares_metrics(tmp_path, manifest, plan):
    config = make_config(tmp_path / "native", bplan.NEMOTRON_ARM)
    native = aw.train(config, manifest=manifest, plan=plan)
    resumed = dataclasses.replace(config, output_dir=str(tmp_path / "accelerated"))
    accelerator = Mock(
        num_processes=1,
        gradient_accumulation_steps=1,
        mixed_precision="no",
        distributed_type="NO",
        backward=torch.Tensor.backward,
        clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
    )
    trainer = ModelTrainer(
        resumed,
        arm_toy.toy_adapter(resumed),
        arm_toy.toy_provider(resumed),
        plan,
        manifest_digest=manifest.digest,
        accelerator=accelerator,
    )
    trainer.resume(native.checkpoints[0])
    result = trainer.train()
    assert result.log == native.log[2:]
    assert aw.trace_fingerprint(result.trace) == aw.trace_fingerprint(native.trace)
    want = _final_state(Path(config.output_dir))["trainable"]
    for name, tensor in trainer.adapter.trainable_state().items():
        torch.testing.assert_close(tensor, want[name], rtol=0, atol=0)
    metrics = [
        json.loads(row) for row in (tmp_path / "accelerated/perf.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in metrics] == [3, 4]
    for entry, row, call in zip(result.log, metrics, accelerator.log.call_args_list, strict=True):
        assert call.kwargs["step"] == row["step"]
        assert call.args[0]["loss"] == row["loss"] == entry["objective"]
        assert row["global_batch_size"] == config.global_examples_per_update
        assert row["grad_norm"] == entry["grad_norm"]


def test_accelerate_cannot_rescale_an_already_normalized_window(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    with pytest.raises(aw.WorkflowError, match="gradient_accumulation_steps=1"):
        aw.train(
            config, manifest=manifest, plan=plan, accelerator=Mock(gradient_accumulation_steps=2)
        )


def test_interrupt_mid_window_replays_the_whole_window(tmp_path, manifest, plan):
    config = make_config(tmp_path / "a", bplan.U2_ARM)
    with pytest.raises(aw.Interrupted):
        aw.train(
            config,
            manifest=manifest,
            plan=plan,
            stop=lambda window, micro: (window, micro) == (3, 1),
        )
    latest = Path(config.output_dir) / "checkpoints" / "step-000002"
    assert (
        latest.exists() and not (Path(config.output_dir) / "checkpoints" / "step-000004").exists()
    )
    other = dataclasses.replace(config, output_dir=str(tmp_path / "b"))
    result = aw.train(other, manifest=manifest, plan=plan, resume=latest)
    rt.compare_trace(plan, result.trace).raise_for_mismatch()
    fresh = aw.train(
        dataclasses.replace(config, output_dir=str(tmp_path / "c")), manifest=manifest, plan=plan
    )
    assert aw.trace_fingerprint(fresh.trace) == aw.trace_fingerprint(result.trace)
    assert [e["objective"] for e in fresh.log[2:]] == pytest.approx(
        [e["objective"] for e in result.log]
    )


def test_checkpoint_stores_completed_windows(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    aw.train(config, manifest=manifest, plan=plan, until_window=2)
    meta = json.loads(
        (Path(config.output_dir) / "checkpoints" / "step-000002" / aw.META_FILE).read_text()
    )
    assert meta["next_window"] == 2
    trace = rt.merge_checkpoints(
        [
            rt.TraceCheckpoint.from_json(p.read_text())
            for p in (Path(config.output_dir) / "checkpoints" / "step-000002").glob(
                "trace_rank*.json"
            )
        ]
    )
    assert trace.next_window == 2 and rt.resume_point(plan, trace) == 2
    assert max(event.window for event in trace.events) == 1


def _trainer(config, manifest, plan):
    return aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        arm_toy.toy_provider(config),
        plan,
        manifest_digest=manifest.digest,
    )


def test_cross_arm_resume_is_refused_before_mutation(tmp_path, manifest, plan):
    first = make_config(tmp_path / "s", bplan.U2_ARM)
    aw.train(first, manifest=manifest, plan=plan, until_window=2)
    checkpoint = Path(first.output_dir) / "checkpoints" / "step-000002"
    target = _trainer(make_config(tmp_path / "t", bplan.REFERENCE_ARM), manifest, plan)
    before = target.adapter.trainable_state()
    with pytest.raises(aw.CheckpointMismatchError):
        target.resume(checkpoint)
    for key, value in target.adapter.trainable_state().items():
        assert torch.equal(value, before[key])
    assert target.next_window == 0 and target.scheduler.last_epoch == 0


@pytest.mark.parametrize("change", [{"seed": 43}, {"learning_rate": 1e-4}, {"accumulation": 4}])
def test_resume_refuses_changed_config(tmp_path, manifest, plan, change):
    first = make_config(tmp_path / "s")
    aw.train(first, manifest=manifest, plan=plan, until_window=2)
    other = dataclasses.replace(first, **change)
    other_plan = aw.build_plan(other, manifest)
    trainer = _trainer(other, manifest, other_plan)
    with pytest.raises(aw.CheckpointMismatchError):
        trainer.resume(Path(first.output_dir) / "checkpoints" / "step-000002")


def test_resume_refuses_edited_trace_and_wrong_step(tmp_path, manifest, plan):
    config = make_config(tmp_path / "s")
    aw.train(config, manifest=manifest, plan=plan, until_window=4)
    directory = Path(config.output_dir) / "checkpoints" / "step-000002"
    other = tmp_path / "edited"
    other.mkdir()
    for path in directory.iterdir():
        (other / path.name).write_bytes(path.read_bytes())
    edited = json.loads((other / "trace_rank0.json").read_text())
    edited["events"][0][7] = edited["events"][0][7][:-1] + "0"
    (other / "trace_rank0.json").write_text(json.dumps(edited))
    trainer = _trainer(dataclasses.replace(config, output_dir=str(tmp_path / "t")), manifest, plan)
    with pytest.raises((aw.CheckpointMismatchError, rt.ReplayTraceError, json.JSONDecodeError)):
        trainer.resume(other)
    # a trace from another step does not match the model state
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for path in directory.iterdir():
        (mixed / path.name).write_bytes(path.read_bytes())
    later = Path(config.output_dir) / "checkpoints" / "step-000004"
    (mixed / "trace_rank0.json").write_bytes((later / "trace_rank0.json").read_bytes())
    (mixed / "trace_rank1.json").write_bytes((later / "trace_rank1.json").read_bytes())
    with pytest.raises(aw.CheckpointMismatchError):
        trainer.resume(mixed)
    assert trainer.next_window == 0


# --------------------------------------------------------------------------------------------
# Data faults are caught
# --------------------------------------------------------------------------------------------


class WrongExampleProvider:
    """Serves another example whenever it is asked for one specific plan record."""

    def __init__(self, inner, wrong_order):
        self.inner, self.wrong_order = inner, wrong_order

    def load(self, record):
        if record.order == self.wrong_order:
            other = dataclasses.replace(record, example_id=record.example_id[:-1] + "0")
            if other.example_id == record.example_id:
                other = dataclasses.replace(record, example_id=record.example_id[:-1] + "1")
            return self.inner.load(other)
        return self.inner.load(record)


def test_wrong_example_is_recorded_and_reported(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    provider = WrongExampleProvider(arm_toy.toy_provider(config), wrong_order=5)
    trainer = aw.ArmTrainer(
        config, arm_toy.toy_adapter(config), provider, plan, manifest_digest=manifest.digest
    )
    result = trainer.run()
    comparison = rt.compare_trace(plan, result.trace)
    with pytest.raises(rt.ReplayMismatchError, match="replaced"):
        comparison.raise_for_mismatch()


def test_count_mismatch_between_passes_is_an_error(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    adapter = arm_toy.toy_adapter(config)
    real = adapter.forward_terms

    def skewed(prepared):
        return [red.ComponentTerm(t.component, t.numerator, t.count + 1.0) for t in real(prepared)]

    adapter.forward_terms = skewed  # type: ignore[method-assign]
    trainer = aw.ArmTrainer(
        config, adapter, arm_toy.toy_provider(config), plan, manifest_digest=manifest.digest
    )
    with pytest.raises(aw.WorkflowError, match="counted"):
        trainer.run()


def test_a_missing_example_is_recorded_as_a_skip(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    adapter = arm_toy.toy_adapter(config)
    real = adapter.prepare

    def dropping(records, examples):
        prepared = real(records, examples)
        if records[0].order == 0:
            return dataclasses.replace(prepared, carried_ids=prepared.carried_ids[:-1])
        return prepared

    adapter.prepare = dropping  # type: ignore[method-assign]
    trainer = aw.ArmTrainer(
        config, adapter, arm_toy.toy_provider(config), plan, manifest_digest=manifest.digest
    )
    result = trainer.run()
    assert any(event.status == rt.SKIPPED for event in result.trace.events)


# --------------------------------------------------------------------------------------------
# Real-run guards, CLI and imports
# --------------------------------------------------------------------------------------------


def test_real_run_needs_adapter_provider_and_manifest():
    with pytest.raises(aw.WorkflowError, match="adapter and provider"):
        aw.WorkflowConfig(arm=bplan.U2_ARM)
    with pytest.raises(aw.WorkflowError, match="manifest"):
        aw.WorkflowConfig(
            arm=bplan.U2_ARM,
            adapter="src.training.arm_toy:toy_adapter",
            provider="src.training.arm_toy:toy_provider",
        )
    config = aw.WorkflowConfig(
        arm=bplan.U2_ARM,
        adapter="src.training.arm_toy:toy_adapter",
        provider="src.training.arm_toy:toy_provider",
        manifest_path="m.json",
        manifest_digest="0" * 64,
    )
    assert aw.build_adapter(config).arm == bplan.U2_ARM
    with pytest.raises(aw.WorkflowError, match="module:callable"):
        aw._resolve("nothing")


def test_cli_dry_run_plan_run_and_verify(tmp_path, capsys):
    out = tmp_path / "cli"
    code = aw.main(
        [
            "run",
            "--dry-run",
            "--arm",
            bplan.REFERENCE_ARM,
            "--windows",
            "4",
            "--ranks",
            "2",
            "--accumulation",
            "2",
            "--output-dir",
            str(out),
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["next_window"] == 4
    assert (
        aw.main(
            [
                "verify-trace",
                "--plan",
                str(out / aw.PLAN_FILE),
                "--checkpoint",
                str(out / "checkpoints" / "step-000004"),
            ]
        )
        == 0
    )
    assert (
        aw.main(
            [
                "plan",
                "--dry-run",
                "--arm",
                bplan.U2_ARM,
                "--windows",
                "4",
                "--ranks",
                "2",
                "--accumulation",
                "2",
                "--output-dir",
                str(tmp_path / "p"),
            ]
        )
        == 0
    )
    assert aw.main(["run", "--arm", bplan.U2_ARM]) == 2


def test_training_package_imports_lazily():
    import subprocess

    code = (
        "import sys; import src.training.reduction; "
        "assert 'src.training.distributed' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("grad_clip", [1e-3, 1e6])
def test_gradients_are_clipped_before_the_step(tmp_path, monkeypatch, manifest, plan, grad_clip):
    norms = []
    real = red.step_if_active

    def spy(reduction, optimizer, scheduler=None):
        grads = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        norms.append(
            float(
                torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            )
        )
        return real(reduction, optimizer, scheduler)

    monkeypatch.setattr(red, "step_if_active", spy)
    config = make_config(tmp_path, grad_clip=grad_clip)
    result = aw.train(config, manifest=manifest, plan=plan)
    assert norms and all(norm <= grad_clip * (1 + 1e-6) for norm in norms)
    # Each window logs its pre-clip norm, what clipping did and the norm the optimizer received.
    stepped = [entry for entry in result.log if entry["stepped"]]
    assert len(stepped) == len(norms)
    for entry, received in zip(stepped, norms, strict=True):
        coef = min(1.0, grad_clip / (entry["grad_norm"] + 1e-6))
        assert entry["clip_coef"] == pytest.approx(coef, rel=1e-12)
        assert entry["clipped"] is (grad_clip < 1.0)
        assert entry["grad_norm_post_clip"] == pytest.approx(received, rel=1e-9)
        if not entry["clipped"]:
            assert entry["grad_norm_post_clip"] == entry["grad_norm"]
    for entry in result.log:
        if not entry["stepped"]:
            assert entry["grad_norm"] is entry["clip_coef"] is entry["clipped"] is None


# --------------------------------------------------------------------------------------------
# The logged rate and non-finite gradients
# --------------------------------------------------------------------------------------------


def test_the_logged_lr_is_the_rate_the_update_used(tmp_path, monkeypatch, manifest, plan):
    used = []
    real = red.step_if_active

    def spy(reduction, optimizer, scheduler=None):
        used.append([group["lr"] for group in optimizer.param_groups])
        return real(reduction, optimizer, scheduler)

    monkeypatch.setattr(red, "step_if_active", spy)
    result = aw.train(make_config(tmp_path, warmup_steps=2), manifest=manifest, plan=plan)
    assert all(entry["stepped"] for entry in result.log)
    assert [entry["lr"] for entry in result.log] == used
    # The warm-up starts at zero: the first update runs at rate 0, the second at half the rate.
    first, second = result.log[0]["lr"], result.log[1]["lr"]
    assert first == [0.0] * len(first)
    groups = {group["name"]: group["initial_lr"] for group in _trainer_groups(tmp_path, manifest)}
    assert second == [rate / 2 for rate in groups.values()]
    perf = [json.loads(line) for line in (Path(tmp_path / bplan.U2_ARM) / "perf.jsonl").open()]
    assert [row["lr"] for row in perf] == [entry["lr"][0] for entry in result.log]


def _trainer_groups(tmp_path, manifest):
    config = make_config(tmp_path / "groups", warmup_steps=2)
    trainer = _trainer(config, manifest, aw.build_plan(config, manifest))
    return trainer.optimizer.param_groups


class Poison:
    """Replace every trainable gradient by ``value`` (NaN or inf) during the chosen windows.

    The loss stays finite: only the backward pass is affected, as with an overflow there.
    ``stop`` is the trainer's per-microbatch hook; it records the window being run.
    """

    def __init__(self, params, windows, value=float("nan")):
        self.window = -1
        self.windows = set(windows)
        self.value = value
        for parameter in params:
            parameter.register_hook(self._hook)

    def _hook(self, grad):
        return torch.full_like(grad, self.value) if self.window in self.windows else grad

    def stop(self, window, microbatch):
        self.window = window
        return False


def _poisoned(config, manifest, plan, windows, value=float("nan")):
    trainer = _trainer(config, manifest, plan)
    return trainer, Poison(trainer.params, windows, value)


def test_a_non_finite_window_is_skipped_logged_and_counted(tmp_path, manifest, plan):
    config = make_config(tmp_path, max_nonfinite_windows=3)
    trainer, poison = _poisoned(config, manifest, plan, {1, 2})
    starts = {}

    def stop(window, microbatch):
        if microbatch == 0:
            starts[window] = trainer.adapter.trainable_state()
        return poison.stop(window, microbatch)

    result = trainer.train(stop=stop)
    log = result.log
    assert [entry["stepped"] for entry in log] == [True, False, False, True]
    assert [entry["nonfinite_grad"] for entry in log] == [None, "nan", "nan", None]
    assert [entry["nonfinite_streak"] for entry in log] == [0, 1, 2, 0]
    for entry in log[1:3]:
        assert entry["grad_norm"] is entry["clip_coef"] is entry["grad_norm_post_clip"] is None
        assert entry["clipped"] is None and math.isfinite(entry["objective"])
    # Neither skipped window changed a parameter, the optimizer or the schedule.
    for key, value in starts[1].items():
        assert torch.equal(starts[2][key], value) and torch.equal(starts[3][key], value), key
    assert result.stepped_windows == 2 and trainer.scheduler.last_epoch == 2
    steps = [float(state["step"]) for state in trainer.optimizer.state_dict()["state"].values()]
    assert steps and max(steps) == 2.0
    assert log[1]["lr"] == log[2]["lr"] == log[3]["lr"]  # the schedule waits for a real step
    out = Path(config.output_dir)
    rows = [json.loads(line) for line in (out / aw.LOG_FILE).read_text().splitlines()]
    assert [row["nonfinite_grad"] for row in rows] == [None, "nan", "nan", None]
    perf = [json.loads(line) for line in (out / "perf.jsonl").read_text().splitlines()]
    assert [row["nonfinite_streak"] for row in perf] == [0, 1, 2, 0]
    assert [row.get("nonfinite_grad") for row in perf] == [None, "nan", "nan", None]
    assert "grad_norm" not in perf[1] and "grad_norm" in perf[3]


def test_by_default_the_first_non_finite_window_stops_the_run(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    assert config.max_nonfinite_windows == 1
    trainer, poison = _poisoned(config, manifest, plan, {3}, float("inf"))
    starts = {}

    def stop(window, microbatch):
        if microbatch == 0:
            starts[window] = trainer.adapter.trainable_state()
        return poison.stop(window, microbatch)

    with pytest.raises(aw.NonFiniteGradientError, match=r"window 3: .* inf; 1 consecutive"):
        trainer.train(stop=stop)
    # Window 3 is in the log, its update was not applied and no checkpoint followed it.
    for key, value in trainer.adapter.trainable_state().items():
        assert torch.equal(value, starts[3][key]), key
    out = Path(config.output_dir)
    rows = [json.loads(line) for line in (out / aw.LOG_FILE).read_text().splitlines()]
    assert [row["nonfinite_grad"] for row in rows] == [None, None, None, "inf"]
    assert sorted(path.name for path in (out / "checkpoints").iterdir()) == ["step-000002"]


def test_a_resume_across_a_skipped_window_matches_the_uninterrupted_run(tmp_path, manifest, plan):
    whole_config = make_config(tmp_path / "whole", max_nonfinite_windows=2)
    whole, poison = _poisoned(whole_config, manifest, plan, {1})
    full = whole.train(stop=poison.stop)
    assert [entry["stepped"] for entry in full.log] == [True, False, True, True]
    half_config = make_config(tmp_path / "half", max_nonfinite_windows=2)
    half, poison = _poisoned(half_config, manifest, plan, {1})
    half.train(stop=poison.stop, until_window=2)
    resumed_config = make_config(tmp_path / "resumed", max_nonfinite_windows=2)
    resumed, poison = _poisoned(resumed_config, manifest, plan, {1})
    resumed.resume(Path(half_config.output_dir) / "checkpoints" / "step-000002")
    rest = resumed.train(stop=poison.stop)
    assert rest.log == full.log[2:]
    want = _final_state(Path(whole_config.output_dir))
    got = _final_state(Path(resumed_config.output_dir))
    for key in want["trainable"]:
        assert torch.equal(want["trainable"][key], got["trainable"][key]), key
    assert want["scheduler"] == got["scheduler"]
    assert want["stepped_windows"] == got["stepped_windows"] == 3
    assert want["nonfinite_streak"] == got["nonfinite_streak"] == 0


def test_the_streak_is_saved_with_the_checkpoint_and_restored(tmp_path, manifest, plan):
    first = make_config(tmp_path / "a", max_nonfinite_windows=2)
    trainer, poison = _poisoned(first, manifest, plan, {1, 2})
    with pytest.raises(aw.NonFiniteGradientError, match=r"window 2: .* 2 consecutive"):
        trainer.train(stop=poison.stop)
    checkpoint = Path(first.output_dir) / "checkpoints" / "step-000002"
    state = torch.load(checkpoint / aw.STATE_FILE, weights_only=True)
    assert state["nonfinite_streak"] == 1
    # The resumed run carries the streak on, so it stops at the same window.
    again, poison = _poisoned(
        make_config(tmp_path / "b", max_nonfinite_windows=2), manifest, plan, {2}
    )
    assert again.resume(checkpoint) == 2 and again.nonfinite_streak == 1
    with pytest.raises(aw.NonFiniteGradientError, match=r"window 2: .* 2 consecutive"):
        again.train(stop=poison.stop)
    # A checkpoint from before the guard has no streak and resumes with none; a bad one is refused.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    for path in checkpoint.iterdir():
        (legacy / path.name).write_bytes(path.read_bytes())
    del state["nonfinite_streak"]
    torch.save(state, legacy / aw.STATE_FILE)
    fresh = _trainer(make_config(tmp_path / "c", max_nonfinite_windows=2), manifest, plan)
    assert fresh.resume(legacy) == 2 and fresh.nonfinite_streak == 0
    torch.save({**state, "nonfinite_streak": -1}, legacy / aw.STATE_FILE)
    with pytest.raises(aw.CheckpointMismatchError, match="nonfinite_streak"):
        _trainer(make_config(tmp_path / "d"), manifest, plan).resume(legacy)


# --------------------------------------------------------------------------------------------
# The ranks agree on the provider's start before any row is read
# --------------------------------------------------------------------------------------------


class StartingProvider:
    """The synthetic provider with a ``begin`` that passes or raises; it counts the loads."""

    def __init__(self, inner, error=None):
        self.inner = inner
        self.error = error
        self.begun = []
        self.loads = 0

    def begin(self, start_window, plan):
        self.begun.append(start_window)
        if self.error is not None:
            raise self.error

    def load(self, record):
        self.loads += 1
        return self.inner.load(record)


def _rank_zero_of_two(config, manifest, plan, provider, other_failed):
    """Rank 0 of a two-rank run; the all-reduce adds the other rank's failure flag."""
    sent = []

    def all_reduce(buffer):
        sent.append(buffer.tolist())
        buffer.add_(float(other_failed))

    trainer = aw.ArmTrainer(
        config,
        arm_toy.toy_adapter(config),
        provider,
        plan,
        manifest_digest=manifest.digest,
        local_ranks=[0],
        all_reduce=all_reduce,
        grad_sync=lambda: None,
    )
    return trainer, sent


def test_a_begin_refused_on_another_rank_stops_this_rank_too(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    provider = StartingProvider(arm_toy.toy_provider(config))
    trainer, sent = _rank_zero_of_two(config, manifest, plan, provider, other_failed=1)
    with pytest.raises(aw.WorkflowError, match="data streams of 1 other rank"):
        trainer.train()
    assert provider.begun == [0] and provider.loads == 0 and sent == [[0.0]]


def test_a_rank_whose_begin_fails_tells_the_others_before_raising(tmp_path, manifest, plan):
    config = make_config(tmp_path)
    provider = StartingProvider(arm_toy.toy_provider(config), error=ValueError("bad trace"))
    trainer, sent = _rank_zero_of_two(config, manifest, plan, provider, other_failed=0)
    with pytest.raises(ValueError, match="bad trace"):
        trainer.train()
    assert sent == [[1.0]] and provider.loads == 0


def test_one_process_raises_a_failed_begin_and_runs_a_passing_one(tmp_path, manifest, plan):
    config = make_config(tmp_path / "failed")
    provider = StartingProvider(arm_toy.toy_provider(config), error=ValueError("bad trace"))
    with pytest.raises(ValueError, match="bad trace"):
        _trainer_with(config, manifest, plan, provider).train()
    assert provider.loads == 0
    config = make_config(tmp_path / "passed")
    provider = StartingProvider(arm_toy.toy_provider(config))
    result = _trainer_with(config, manifest, plan, provider).train(until_window=1)
    assert result.next_window == 1 and provider.begun == [0] and provider.loads > 0


def _trainer_with(config, manifest, plan, provider):
    return aw.ArmTrainer(
        config, arm_toy.toy_adapter(config), provider, plan, manifest_digest=manifest.digest
    )
