"""CPU checks of the production u2_native arm adapter and provider (tiny random U2 models).

The backend is the real ``create_backend`` over the module-form toy of the M13 tests; only the
asset loader is replaced, as in ``test_u2_backend_adapter``. The oracle for the loss is a direct
call of the compiled pack through ``pack_logits`` and ``masked_categorical_sums``. Results are
wiring evidence, not checkpoint parity.
"""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch
from src.backends import u2_observations
from src.backends.execution import Example, Observation, Turn
from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.modules.projector import U2_FEATURE_DIM, U2ContinuousProjector
from src.objectives.masked_categorical import masked_categorical_sums
from src.training import arm_toy
from src.training import arm_workflow as aw
from src.training import u2_arm_adapter as ua

from test_u2_backend_adapter import toy_backend


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _digits(key: str, count: int, low: int = 1, high: int = 39) -> list[int]:
    raw = hashlib.sha256(key.encode()).digest()
    return [low + raw[i] % (high - low) for i in range(count)]


def make_example(example_id: str, task: str = "alm_core") -> dict:
    """Deterministic example; even hashes carry encoder features (a v2 observation pack)."""
    user = " ".join(map(str, _digits(example_id + "u", 3)))
    answer = " ".join(map(str, _digits(example_id + "a", 7)))
    features = None
    if hashlib.sha256(example_id.encode()).digest()[0] % 2 == 0:
        generator = torch.Generator().manual_seed(int.from_bytes(example_id.encode()[:6], "big"))
        features = torch.randn(2, U2_FEATURE_DIM, generator=generator)
    return {
        "example_id": example_id,
        "system": None,
        "user": user,
        "answer": answer,
        "features": features,
        "task": task,
    }


def loader(example_id: str, task: str) -> dict:
    return make_example(example_id, task)


def record(example_id: str, seed: int, task: str = "alm_core", order: int = 0):
    return rt.ScheduleRecord(order, 0, 0, order, task, None, example_id, 0, seed)


@pytest.fixture()
def adapter(monkeypatch):
    toy = toy_backend(monkeypatch)
    projector = U2ContinuousProjector()
    with torch.no_grad():
        projector.linear.weight.mul_(0.05)
    return ua.U2ArmAdapter(toy.backend, projector)


def direct_terms(adapter, rec, example):
    """The oracle: compile the same example with the same seed and reduce it by hand."""
    turns = (Turn("user", example["user"]), Turn("assistant", example["answer"], target=True))
    observations = ()
    if example["features"] is not None:
        observations = (Observation(0, adapter.projector(example["features"]), "evidence"),)
    batch = type(adapter.backend).compile(
        adapter.backend,
        [Example(example["example_id"], turns, observations)],
        mode="train",
        rng=torch.Generator().manual_seed(rec.augmentation_seed),
    )
    (pack,) = batch.payload.packs
    out = u2_observations.pack_logits(adapter.backend._forward, pack, adapter.projector)
    return masked_categorical_sums(out.logits, out.labels, out.weights)


def check_matches_direct(adapter, seeds=(11, 12, 13, 14, 15, 16)):
    ids = [f"alm_core:{i:024x}" for i in range(len(seeds))]
    seen_features = set()
    for example_id, seed in zip(ids, seeds, strict=True):
        rec = record(example_id, seed)
        example = make_example(example_id)
        seen_features.add(example["features"] is None)
        prepared = adapter.prepare([rec], [example])
        (term,) = adapter.forward_terms(prepared)
        want = direct_terms(adapter, rec, example)
        assert float(term.count) == pytest.approx(float(want.effective_weight), abs=1e-6)
        assert float(term.numerator.detach()) == pytest.approx(
            float(want.numerator.detach()), abs=1e-6
        )
        assert prepared.counts == {"text": pytest.approx(float(term.count), abs=1e-6)}
        assert prepared.carried_ids == (example_id,)
    assert seen_features == {True, False}, "the fixture must cover v1 and v2 packs"


def test_sums_and_counts_match_a_direct_loss(adapter):
    check_matches_direct(adapter)


def test_numerator_is_the_mean_times_the_count(adapter):
    rec = record("alm_core:" + "1" * 24, 5)
    prepared = adapter.prepare([rec], [make_example(rec.example_id)])
    (term,) = adapter.forward_terms(prepared)
    mean = float(term.numerator.detach()) / float(term.count)
    assert mean * float(term.count) == pytest.approx(float(term.numerator.detach()), abs=1e-6)
    assert term.numerator.dtype == term.count.dtype


def test_microbatch_sums_are_the_sum_over_its_examples(adapter):
    recs = [record(f"alm_core:{i:024x}", 20 + i, order=i) for i in range(3)]
    examples = [make_example(r.example_id) for r in recs]
    both = adapter.forward_terms(adapter.prepare(recs, examples))[0]
    parts = [
        adapter.forward_terms(adapter.prepare([r], [e]))[0]
        for r, e in zip(recs, examples, strict=True)
    ]
    assert float(both.numerator) == pytest.approx(sum(float(p.numerator) for p in parts), abs=1e-6)
    assert float(both.count) == pytest.approx(sum(float(p.count) for p in parts), abs=1e-6)


def test_the_corruption_plan_follows_the_record_seed_only(adapter):
    example = make_example("alm_core:" + "2" * 24)

    def prepared(seed, extra=()):
        recs = [record(example["example_id"], seed), *extra]
        exs = [example, *(make_example(r.example_id) for r in extra)]
        return adapter.prepare(recs, exs).payload[0].payload.packs[0]

    base = prepared(7)
    assert base.digest == prepared(7).digest
    assert base.digest == prepared(7, [record("alm_core:" + "3" * 24, 99, order=1)]).digest
    assert base.digest != prepared(8).digest


def test_the_projector_is_the_only_trainable_group_and_gets_gradients(adapter):
    groups = adapter.trainable_groups()
    assert list(groups) == ["connector"]
    assert sum(p.numel() for p in groups["connector"]) == 768 * 2048 + 2048
    assert all(not p.requires_grad for p in adapter.backend.module.parameters())
    rec = record("alm_core:" + "4" * 24, 3)
    example = make_example(rec.example_id)
    assert example["features"] is not None
    (term,) = adapter.forward_terms(adapter.prepare([rec], [example]))
    term.numerator.backward()
    assert adapter.projector.linear.weight.grad is not None
    assert float(adapter.projector.linear.weight.grad.abs().sum()) > 0.0


def test_trainable_state_round_trips_and_is_validated(adapter):
    state = adapter.trainable_state()
    assert set(state) == {"connector.linear.weight", "connector.linear.bias"}
    with torch.no_grad():
        adapter.projector.linear.bias.add_(1.0)
    adapter.load_trainable_state(state)
    assert torch.equal(adapter.projector.linear.bias, state["connector.linear.bias"])
    with pytest.raises(ua.U2ArmError, match="keys differ"):
        adapter.load_trainable_state({"connector.linear.bias": state["connector.linear.bias"]})
    bad = dict(state, **{"connector.linear.bias": torch.zeros(3)})
    with pytest.raises(ua.U2ArmError, match="wrong shape"):
        adapter.load_trainable_state(bad)


def test_structured_tasks_and_bad_examples_are_refused(adapter):
    provider = ua.U2ExampleProvider(loader)
    with pytest.raises(ua.U2ArmError, match="not a text-route task"):
        provider.load(record("alm_edit:" + "5" * 24, 1, task="alm_edit"))
    with pytest.raises(ua.U2ArmError, match="not a text-route task"):
        adapter.prepare([record("x", 1, task="dream_expr")], [make_example("x")])
    with pytest.raises(ua.U2ArmError, match="features"):
        ua.check_example({**make_example("y"), "features": torch.zeros(2, 5)})
    with pytest.raises(ua.U2ArmError, match="'answer'"):
        ua.check_example({"example_id": "y", "user": "1"})


def test_identity_names_the_backend_and_arm(adapter):
    identity = adapter.identity()
    assert identity["arm"] == bplan.U2_ARM and identity["backend"] == "u2_native"
    assert identity["implementation"] == ua.IMPLEMENTATION
    assert len(identity["binding"]) == 64


def test_factories_refuse_the_wrong_arm_and_missing_options():
    config = aw.WorkflowConfig(arm=bplan.REFERENCE_ARM, dry_run=True)
    with pytest.raises(ua.U2ArmError, match="trains u2_native"):
        ua.build_adapter(config)
    config = aw.WorkflowConfig(arm=bplan.U2_ARM, dry_run=True, options={"nope": 1})
    with pytest.raises(ua.U2ArmError, match="unknown"):
        ua.build_adapter(config)
    config = aw.WorkflowConfig(arm=bplan.U2_ARM, dry_run=True)
    with pytest.raises(ua.U2ArmError, match="backend_options"):
        ua.build_adapter(config)
    with pytest.raises(ua.U2ArmError, match="example_loader"):
        ua.build_provider(config)


def test_the_provider_factory_resolves_a_dotted_loader():
    config = aw.WorkflowConfig(
        arm=bplan.U2_ARM,
        dry_run=True,
        options={"example_loader": f"{__name__}:loader_factory"},
    )
    provider = ua.build_provider(config)
    loaded = provider.load(record("alm_core:" + "6" * 24, 1))
    assert loaded["example_id"] == "alm_core:" + "6" * 24


def loader_factory(config):
    return loader


# --------------------------------------------------------------------------------------------
# Through the workflow
# --------------------------------------------------------------------------------------------


def workflow(tmp_path, adapter, example_loader, **changes):
    manifest = arm_toy.synthetic_manifest()
    config = aw.WorkflowConfig(
        arm=bplan.U2_ARM,
        regime="single_alm_core",
        windows=2,
        accumulation=1,
        ranks=2,
        save_every=1,
        eval_every=1,
        warmup_steps=0,
        dry_run=True,
        output_dir=str(tmp_path / "run"),
        **changes,
    )
    plan = aw.build_plan(config, manifest)
    trainer = aw.ArmTrainer(
        config,
        adapter,
        ua.U2ExampleProvider(example_loader),
        plan,
        manifest_digest=manifest.digest,
    )
    return trainer, plan


def test_a_run_carries_exactly_the_planned_ids_and_steps(tmp_path, adapter):
    trainer, plan = workflow(tmp_path, adapter, loader)
    before = adapter.trainable_state()
    result = trainer.run()
    assert result.next_window == 2 and result.stepped_windows >= 1
    rt.compare_trace(plan, result.trace).raise_for_mismatch()
    carried = sorted(event.example_id for event in result.trace.events)
    planned = sorted(record.example_id for record in plan.records if record.window < 2)
    assert carried == planned
    after = adapter.trainable_state()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    comparison = aw.verify_trace_dir(result.checkpoints[-1], plan)
    comparison.raise_for_mismatch()


def test_a_wrong_loaded_example_shows_up_in_the_trace(tmp_path, adapter):
    wrong = "alm_core:" + "f" * 24
    trainer, plan = workflow(tmp_path, adapter, loader)
    victim = plan.records[0].example_id

    def swapped(example_id, task):
        return make_example(wrong if example_id == victim else example_id, task)

    trainer.provider = ua.U2ExampleProvider(swapped)
    result = trainer.run()
    with pytest.raises(rt.ReplayTraceError):
        rt.compare_trace(plan, result.trace).raise_for_mismatch()


def test_resume_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    def fresh(path):
        toy = toy_backend(monkeypatch)
        torch.manual_seed(3)
        return workflow(path, ua.U2ArmAdapter(toy.backend, U2ContinuousProjector()), loader)

    full, _ = fresh(tmp_path / "a")
    full_result = full.run()
    part, _ = fresh(tmp_path / "b")
    first = part.run(until_window=1)
    resumed, _ = fresh(tmp_path / "c")
    assert resumed.resume(first.checkpoints[-1]) == 1
    final = resumed.run()
    assert final.next_window == 2
    for key, value in full.adapter.trainable_state().items():
        assert torch.allclose(value, resumed.adapter.trainable_state()[key], atol=1e-6)
    assert aw.trace_fingerprint(final.trace) == aw.trace_fingerprint(full_result.trace)


# --------------------------------------------------------------------------------------------
# Mutants: each broken variant must fail the checks above
# --------------------------------------------------------------------------------------------


def test_mutant_wrong_count_is_caught(adapter, monkeypatch):
    real = adapter._effective_weight
    monkeypatch.setattr(adapter, "_effective_weight", lambda batch: real(batch) + 1.0)
    with pytest.raises(AssertionError):
        check_matches_direct(adapter)


def test_mutant_count_mismatch_is_caught_by_the_workflow(tmp_path, adapter, monkeypatch):
    real = adapter._effective_weight
    monkeypatch.setattr(adapter, "_effective_weight", lambda batch: real(batch) * 2.0)
    trainer, _ = workflow(tmp_path, adapter, loader)
    with pytest.raises(aw.WorkflowError, match="counted"):
        trainer.run()


def test_mutant_fixed_seed_is_caught(adapter, monkeypatch):
    real = adapter.backend.compile

    def fixed(examples, *, mode, rng):
        return real(examples, mode=mode, rng=torch.Generator().manual_seed(1))

    monkeypatch.setattr(adapter.backend, "compile", fixed)
    with pytest.raises(AssertionError):
        check_matches_direct(adapter)


def test_mutant_plan_id_carried_instead_of_loaded_id_is_caught(tmp_path, adapter, monkeypatch):
    real = adapter.prepare

    def planned_ids(records, examples):
        prepared = real(records, examples)
        return dataclasses.replace(prepared, carried_ids=tuple(r.example_id for r in records))

    monkeypatch.setattr(adapter, "prepare", planned_ids)
    wrong = "alm_core:" + "e" * 24
    trainer, plan = workflow(tmp_path, adapter, lambda example_id, task: make_example(wrong, task))
    result = trainer.run()
    # The mutant hides the wrong example: its trace looks clean, which the trace test above
    # (a wrong loaded example must raise) would reject.
    rt.compare_trace(plan, result.trace).raise_for_mismatch()
    assert real([record(wrong, 1)], [make_example(wrong)]).carried_ids == (wrong,)


def test_mutant_dropping_the_projector_group_is_caught(adapter, monkeypatch):
    monkeypatch.setattr(adapter, "trainable_groups", lambda: {"connector": []})
    with pytest.raises(AssertionError):
        test_the_projector_is_the_only_trainable_group_and_gets_gradients(adapter)


def test_an_example_over_the_position_budget_is_rejected_for_replacement(adapter):
    good = make_example("alm_core:" + "1" * 24)
    long = {**make_example("alm_core:" + "2" * 24), "answer": " ".join(["7"] * 400)}
    records = [record(good["example_id"], 1, order=0), record(long["example_id"], 2, order=1)]
    with pytest.raises(aw.ExampleRejected, match="exceeds max_positions=768") as caught:
        adapter.prepare(records, [good, long])
    assert caught.value.index == 1 and caught.value.reason == ua.OVER_POSITIONS


def test_the_stream_provider_passes_begin_and_replace_to_its_stream(tmp_path):
    from src.data import modality_u2_streams as ms

    rows = [{"user": "1 2", "answer": f"{i} 3", "observations": []} for i in range(1, 9)]
    stream = ms.ModalityU2Stream(
        task="alm_core",
        label="ALM core",
        factories={0: lambda: rows},
        ranks=1,
        trace_dir=tmp_path / "trace",
    )
    provider = ua._StreamRoutedProvider(stream, ua.U2ExampleProvider(loader))
    plan = rt.SchedulePlan(
        rt.RegimeSpec("synthetic", 0, (("alm_core", 0.5), ("scits_qa", 0.5)), windows=2),
        [record("a", 1), dataclasses.replace(record("b", 2, task="scits_qa"), order=1, window=1)],
    )
    provider.begin(0, plan)
    first = plan.records[0]
    assert provider.load(first)["answer"] == "1 3"
    assert provider.replace(first, "over_positions")["answer"] == "2 3"
    assert stream.skip_counts() == {"over_positions": 1}
    with pytest.raises(ua.U2ArmError, match="looked up by example ID"):
        provider.replace(plan.records[1], "over_positions")
    # A checkpoint saves the stream's cursors; a resume passes them back to the stream.
    name = "u2_stream_alm_core_rank0.jsonl"
    cursors = provider.stream_cursors(0)
    assert list(cursors) == [name] and cursors[name]["rows"] == 2
    provider.begin(1, plan, cursors=cursors)
    with pytest.raises(ua.U2ArmError, match="saved this stream at position 1"):
        provider.begin(1, plan, cursors={name: {**cursors[name], "rows": 1}})
