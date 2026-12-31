"""The production Nemotron arm adapter and provider (``src.training.nemotron_arm``).

Model tests run the released Nemotron code on a tiny random model (width 64) with the offline
fixture tokenizer: they need ``PRISM_NEMOTRON_CODE_DIR`` and transformers 5.0 and skip with a
``BLOCKED:`` reason otherwise. They check, against independent oracles:

* the adapter's sums and counts equal the direct objective's (joint SFT: the M13 objective on
  the same keyed corruption; masked alignment: the backend's compact reference) to 1e-6, and
  the S7 reduction divides by the counts;
* the corruption follows the documented keyed rule for ``"<example id>|<augmentation seed>"``
  and does not change with the batch, its order or its position;
* the batch carries the IDs of the examples the provider returned, and the provider refuses
  held-out, unknown and structured records;
* deliberate defects (an unweighted diffusion term, positional keys, wrong IDs) are caught.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch
from src.backends import nemotron_adapter as backend_module
from src.backends.execution import Example, Turn
from src.backends.nemotron_joint_sft import BlockCorruption, JointSftSequence, joint_sft_terms
from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.layout import nemotron as layouts
from src.training import arm_toy
from src.training import arm_workflow as aw
from src.training import nemotron_arm as na
from src.training import reduction as red
from tests import nemotron_corruption_oracle as keyed
from tests.nemotron_text_fixture import embed_rows, expected_ids, pristine_model, tiny_backend

pytestmark = pytest.mark.unit

JOINT = "nemotron_joint_sft"
ALIGN = "nemotron_masked_alignment"
MASK = 100
EPS = 0.2
COEFFICIENT = 0.25
SEED = 7
TASK = "kegg_qa"


def _record(example_id, window=0, microbatch=0, lane=0, seed=11, task=TASK):
    return rt.ScheduleRecord(
        order=0,
        window=window,
        microbatch=microbatch,
        lane=lane,
        source=task,
        bucket=None,
        example_id=example_id,
        occurrence=0,
        augmentation_seed=seed,
    )


def _example(example_id, prompt="go on", answer="ok then"):
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return {"example_id": example_id, "task": TASK, "example": Example(example_id, turns)}


def _config(tmp_path, objective=None, **changes):
    values = dict(
        arm=bplan.NEMOTRON_ARM,
        seed=SEED,
        windows=2,
        accumulation=1,
        ranks=2,
        warmup_steps=0,
        save_every=1,
        eval_every=1,
        regime="single_kegg_qa",
        output_dir=str(tmp_path / "run"),
        objective=objective,
        adapter="src.training.nemotron_arm:create_arm_adapter",
        provider="src.training.nemotron_arm:create_example_provider",
        manifest_path="manifest.json",
        manifest_digest="sha256:" + "0" * 64,
    )
    values.update(changes)
    return aw.WorkflowConfig(**values)


def _adapter(tmp_path, policy=JOINT, trainable=("*",)):
    backend = tiny_backend(tmp_path / "tokenizer", policy=policy, eps=EPS, **_coefficient(policy))
    objective = None if policy == JOINT else policy
    return na.NemotronArmAdapter(backend, _config(tmp_path, objective), trainable=trainable)


def _coefficient(policy):
    return {"diffusion_coefficient": COEFFICIENT} if policy == JOINT else {}


def _pieces(prompt, answer):
    prefix = expected_ids(
        "<s>", "<|im_start|>", "user\n", prompt, "<|im_end|>", "\n", "<|im_start|>", "assistant\n"
    )
    return prefix, expected_ids(answer, "<|im_end|>")


def _prepare(adapter, specs):
    """``specs``: ``(example_id, prompt, answer, augmentation seed)`` in batch order."""
    records = [_record(i, seed=s, lane=n) for n, (i, _, _, s) in enumerate(specs)]
    examples = [_example(i, p, a) for i, p, a, _ in specs]
    return adapter.prepare(records, examples), records


SPECS = [("a", "go on", "ok then", 11), ("b", "hi", "yes it is so", 12)]


def _sums(terms):
    return {t.component: (float(t.numerator.detach()), float(t.count)) for t in terms}


# ----------------------------------------------------------------------------- sums and counts


def test_joint_sums_and_counts_match_the_direct_objective(tmp_path):
    adapter = _adapter(tmp_path)
    prepared, _ = _prepare(adapter, SPECS)
    found = adapter.forward_terms(prepared)

    oracle = pristine_model().requires_grad_(False)
    sequences, records = [], []
    for example_id, prompt, answer, seed in SPECS:
        prefix, tail = _pieces(prompt, answer)
        ids = prefix + tail
        flags = [False] * len(prefix) + [True] * len(tail)
        sequences.append(
            JointSftSequence(
                clean_embeds=embed_rows(oracle, prefix, tail),
                target_ids=torch.tensor(ids),
                answer=torch.tensor(flags),
                positions=torch.arange(len(ids)),
            )
        )
        draw = keyed.answer_draw(SEED, na.corruption_key(example_id, seed), 1, len(tail), EPS)
        mask = keyed.sequence_mask(flags, draw)
        records.append(BlockCorruption(draw.t, mask))
    causal, diffusion = joint_sft_terms(
        oracle,
        sequences,
        block_length=4,
        mask_token_id=MASK,
        diffusion_coefficient=COEFFICIENT,
        eps=EPS,
        corruption=records,
    )
    got = _sums(found)
    for want in (causal, diffusion):
        numerator, count = got[want.name]
        assert count == float(want.effective_weight)
        assert numerator == pytest.approx(float(want.loss_sum), rel=1e-6, abs=1e-6)
    # The counts the workflow's counts pass sees are the forward counts.
    assert dict(prepared.counts) == {name: count for name, (_, count) in got.items()}
    assert adapter.objective_weights() == {layouts.CAUSAL_TERM: 1.0, layouts.DIFFUSION_TERM: 0.25}


def test_alignment_has_one_component_equal_to_the_compact_reference(tmp_path):
    adapter = _adapter(tmp_path, ALIGN)
    assert adapter.components == (layouts.ALIGNMENT_TERM,)
    assert adapter.objective_weights() == {}
    prepared, _ = _prepare(adapter, SPECS)
    found = adapter.forward_terms(prepared)
    reference = adapter.backend._masked_alignment_term(prepared.payload.payload)
    ((name, (numerator, count)),) = _sums(found).items()
    assert name == layouts.ALIGNMENT_TERM
    assert count == float(reference.effective_weight)
    assert numerator == pytest.approx(float(reference.loss_sum.detach()), rel=1e-6, abs=1e-6)
    assert dict(prepared.counts) == {name: count}


def test_the_reduction_divides_by_the_global_count_and_never_by_the_batch(tmp_path):
    adapter = _adapter(tmp_path)
    prepared, _ = _prepare(adapter, SPECS)
    terms = adapter.forward_terms(prepared)
    weights = {**dict.fromkeys(adapter.components, 1.0), **adapter.objective_weights()}
    scales = red.window_scales([dict(prepared.counts)], weights=weights, world_size=1)
    loss = red.microbatch_loss(terms, scales)
    sums = _sums(terms)
    expected = sum(weights[name] * numerator / count for name, (numerator, count) in sums.items())
    assert float(loss) == pytest.approx(expected, rel=1e-6)
    loss.backward()
    assert any(
        p.grad is not None and bool(p.grad.abs().sum() > 0) for p in adapter.model.parameters()
    )


# ----------------------------------------------------------------------------- corruption


def _flags(prepared):
    payload = prepared.payload.payload
    return {
        prepared.carried_ids[sample]: record.masked
        for (sample, _turn), record in payload.corruption.items()
    }


def test_corruption_is_keyed_by_sample_and_turn_not_by_the_batch(tmp_path):
    adapter = _adapter(tmp_path)
    together, _ = _prepare(adapter, SPECS)
    reordered, _ = _prepare(adapter, SPECS[::-1])
    alone, _ = _prepare(adapter, SPECS[1:])
    assert _flags(together) == _flags(reordered)
    assert _flags(alone)["b"] == _flags(together)["b"]
    # The flags are the documented keyed rule for the example and its augmentation seed.
    for example_id, _, answer, seed in SPECS:
        length = len(expected_ids(answer, "<|im_end|>"))
        draw = keyed.answer_draw(SEED, na.corruption_key(example_id, seed), 1, length, EPS)
        assert list(_flags(together)[example_id]) == [bool(v) for v in draw.chosen]
    # Another occurrence of the same example (another augmentation seed) draws again.
    other, _ = _prepare(adapter, [("a", "go on", "ok then", 99)])
    draw = keyed.answer_draw(SEED, na.corruption_key("a", 99), 1, len(_flags(other)["a"]), EPS)
    assert list(_flags(other)["a"]) == [bool(v) for v in draw.chosen]
    # The same plan record gives the same batch twice (resume replays windows whole).
    again, _ = _prepare(adapter, SPECS)
    assert _flags(again) == _flags(together)
    assert dict(again.counts) == dict(together.counts)


def test_forward_terms_do_not_depend_on_the_batch_order(tmp_path):
    adapter = _adapter(tmp_path)
    forward, _ = _prepare(adapter, SPECS)
    backward, _ = _prepare(adapter, SPECS[::-1])
    one, other = _sums(adapter.forward_terms(forward)), _sums(adapter.forward_terms(backward))
    for name, (numerator, count) in one.items():
        assert other[name][1] == count
        assert other[name][0] == pytest.approx(numerator, rel=1e-5)


# ----------------------------------------------------------------------------- carried ids


def test_the_batch_carries_the_ids_of_the_examples_it_was_given(tmp_path):
    adapter = _adapter(tmp_path)
    records = [_record("a"), _record("b", lane=1)]
    prepared = adapter.prepare(records, [_example("a"), _example("c")])
    # The trace records what was carried: the planned "b" was replaced by "c".
    assert prepared.carried_ids == ("a", "c")
    recorder = rt.TraceRecorder("plan", bplan.NEMOTRON_ARM)
    for record, carried in zip(records, prepared.carried_ids, strict=True):
        recorder.record(0, 0, dataclasses.replace(record, example_id=carried))
    seen = [event.example_id for event in recorder.checkpoint(0).events]
    assert seen == ["a", "c"]


def test_structured_unsupervised_and_repeated_examples_are_refused(tmp_path):
    adapter = _adapter(tmp_path)
    structured = {**_example("a"), "task": "alm_edit"}
    with pytest.raises(na.NemotronArmError, match="structured decoder"):
        adapter.prepare([_record("a")], [structured])
    plain = Example("a", (Turn("user", "hi"), Turn("assistant", "ok")))
    with pytest.raises(na.NemotronArmError, match="no target answer"):
        adapter.prepare([_record("a")], [{"task": TASK, "example": plain}])
    with pytest.raises(ValueError, match="distinct"):
        adapter.prepare([_record("a"), _record("a", lane=1)], [_example("a"), _example("a")])


# ----------------------------------------------------------------------------- parameters


def test_trainable_set_is_explicit_and_checkpoint_state_round_trips(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT, eps=EPS)
    with pytest.raises(na.NemotronArmError, match="nothing is trainable by default"):
        na.NemotronArmAdapter(backend, _config(tmp_path), trainable=())
    with pytest.raises(na.NemotronArmError, match="match no parameter"):
        na.NemotronArmAdapter(backend, _config(tmp_path), trainable=["absent.*"])
    adapter = na.NemotronArmAdapter(backend, _config(tmp_path), trainable=["diffusion_head.*"])
    (group,) = adapter.trainable_groups().values()
    assert {id(p) for p in group} == {id(p) for p in backend.module.diffusion_head.parameters()}
    assert not backend.module.encoder.embed_tokens.weight.requires_grad
    state = adapter.trainable_state()
    with torch.no_grad():
        for p in group:
            p.add_(1.0)
    adapter.load_trainable_state(state)
    assert all(torch.equal(state[k], v) for k, v in adapter.trainable_state().items())
    with pytest.raises(na.NemotronArmError, match="keys differ"):
        adapter.load_trainable_state({})
    bad = {k: v.to(torch.float64) for k, v in state.items()}
    with pytest.raises(na.NemotronArmError, match="wrong shape or dtype"):
        adapter.load_trainable_state(bad)
    identity = adapter.identity()
    assert identity["objective"] == JOINT and identity["implementation"] == na.IMPLEMENTATION
    assert all(isinstance(v, str) for v in identity.values())


def test_a_policy_that_contradicts_the_objective_is_refused(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer", policy=ALIGN, eps=EPS)
    with pytest.raises(na.NemotronArmError, match="config trains"):
        na.NemotronArmAdapter(backend, _config(tmp_path), trainable=["*"])
    with pytest.raises(na.NemotronArmError, match="trains nemotron_diffusion_14b"):
        na.NemotronArmAdapter(backend, _config(tmp_path, None, arm=bplan.U2_ARM), trainable=["*"])


# ----------------------------------------------------------------------------- provider


class _Reader(na.RowReader):
    def __init__(self):
        self.calls = []

    def read(self, record):
        self.calls.append(record.example_id)
        return {
            "turns": [
                {"role": "user", "text": "hi"},
                {"role": "assistant", "text": "ok", "target": True},
            ]
        }


def _manifest():
    return arm_toy.synthetic_manifest(train_per_stream=4)


def test_the_provider_loads_training_rows_of_the_frozen_manifest_only():
    manifest = _manifest()
    reader = _Reader()
    provider = na.NemotronExampleProvider(manifest, reader)
    train = next(r for r in manifest.records if r.task == TASK and r.role == "train")
    loaded = provider.load(_record(train.example_id))
    assert loaded["example_id"] == train.example_id and loaded["task"] == TASK
    assert loaded["example"].example_id == train.example_id
    assert loaded["example"].target_index == 1
    held_out = next(r for r in manifest.records if r.task == TASK and r.role != "train")
    with pytest.raises(na.NemotronArmError, match="not training"):
        provider.load(_record(held_out.example_id))
    with pytest.raises(na.NemotronArmError, match="not in the frozen manifest"):
        provider.load(_record("missing"))
    structured = next(r for r in manifest.records if r.task == "alm_edit" and r.role == "train")
    with pytest.raises(na.NemotronArmError, match="this arm trains"):
        provider.load(_record(structured.example_id))
    assert reader.calls == [train.example_id]


def test_the_jsonl_reader_and_the_provider_factory(tmp_path, monkeypatch):
    manifest = _manifest()
    train = [r for r in manifest.records if r.task == TASK and r.role == "train"]
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps({"example_id": r.example_id, "turns": [{"role": "user", "text": "hi"}]})
            for r in train[:1]
        )
    )
    reader = na.JsonlRowReader(rows)
    assert reader.read(train[0])["turns"][0]["text"] == "hi"
    with pytest.raises(na.NemotronArmError, match="no row"):
        reader.read(train[1])
    monkeypatch.setattr(aw, "load_manifest", lambda _config: manifest)
    with pytest.raises(na.NemotronArmError, match="row_reader or options.rows_path"):
        na.create_example_provider(_config(tmp_path, options={}))
    config = _config(tmp_path, options={"rows_path": str(rows)})
    provider = na.create_example_provider(config)
    assert isinstance(provider, na.NemotronExampleProvider)


def test_the_adapter_factory_needs_local_folders_and_a_policy_that_matches(tmp_path, monkeypatch):
    monkeypatch.delenv("PRISM_NEMOTRON_CODE_DIR", raising=False)
    monkeypatch.delenv("PRISM_NEMOTRON_WEIGHTS_DIR", raising=False)
    config = _config(tmp_path, options={"trainable": ["*"]})
    with pytest.raises((ImportError, ValueError)):
        na.create_arm_adapter(config)
    clash = _config(tmp_path, options={"backend_options": {"policy": ALIGN}})
    with pytest.raises(na.NemotronArmError, match="contradicts"):
        na.create_arm_adapter(clash)
    with pytest.raises(na.NemotronArmError, match="unknown adapter options"):
        na.create_arm_adapter(_config(tmp_path, options={"nope": 1}))


def test_the_factory_builds_through_create_backend(tmp_path, monkeypatch):
    seen = {}
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT, eps=EPS)

    def build(options, *, preset, device=None, dtype=None):
        seen.update(options=options, preset=preset, device=device)
        return backend

    monkeypatch.setattr(backend_module, "create_backend", build)
    monkeypatch.setenv("PRISM_NEMOTRON_CODE_DIR", "code-folder")
    monkeypatch.setenv("PRISM_NEMOTRON_WEIGHTS_DIR", "weights-folder")
    config = _config(tmp_path, options={"trainable": ["diffusion_head.*"], "device": "cpu"})
    adapter = na.create_arm_adapter(config)
    assert seen["options"].code_dir == "code-folder"
    assert seen["options"].weights_dir == "weights-folder"
    assert seen["options"].policy == JOINT and seen["preset"] == bplan.NEMOTRON_ARM
    assert str(seen["device"]) == "cpu"
    assert isinstance(adapter, na.NemotronArmAdapter)


# ----------------------------------------------------------------------------- end to end


def test_a_window_trains_through_the_workflow_with_the_carried_ids(tmp_path):
    manifest = _manifest()
    adapter = _adapter(tmp_path, trainable=["diffusion_head.*"])
    config = adapter.config
    config = aw.copy_config(
        config, output_dir=str(tmp_path / "run"), manifest_digest=manifest.digest
    )
    plan = aw.build_plan(config, manifest)
    provider = na.NemotronExampleProvider(manifest, _Reader())
    trainer = aw.ArmTrainer(config, adapter, provider, plan, manifest_digest=manifest.digest)
    before = adapter.trainable_state()
    result = trainer.run()
    assert result.next_window == config.windows
    assert any(not torch.equal(before[k], v) for k, v in adapter.trainable_state().items())
    assert all(entry["examples"] > 0 for entry in result.log)
    aw.verify_trace_dir(result.checkpoints[-1], plan)


# ----------------------------------------------------------------------------- mutants


def test_mutant_unweighted_diffusion_is_caught(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    prepared, _ = _prepare(adapter, SPECS)
    honest = _sums(adapter.forward_terms(prepared))
    original = layouts.draw_corruption

    def flat(layout, **kwargs):
        draws = original(layout, **kwargs)
        return {
            key: layouts.AnswerCorruption(d.sample_id, d.turn_id, d.t, 1.0, d.masked)
            for key, d in draws.items()
        }

    monkeypatch.setattr(layouts, "draw_corruption", flat)
    prepared, _ = _prepare(adapter, SPECS)
    mutant = _sums(adapter.forward_terms(prepared))
    assert mutant[layouts.DIFFUSION_TERM][0] != pytest.approx(
        honest[layouts.DIFFUSION_TERM][0], rel=1e-3
    )


def test_mutant_positional_keys_are_caught(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    together, _ = _prepare(adapter, SPECS)
    monkeypatch.setattr(na, "corruption_key", lambda example_id, seed: f"position-{seed}")
    reordered, _ = _prepare(adapter, SPECS[::-1])
    assert _flags(together) != _flags(reordered)
    # The honest keys give equal flags (test_corruption_is_keyed_by_sample_and_turn).


def test_mutant_carrying_the_planned_id_hides_a_wrong_example(tmp_path):
    adapter = _adapter(tmp_path)
    records = [_record("a"), _record("b", lane=1)]
    prepared = adapter.prepare(records, [_example("a"), _example("c")])
    assert prepared.carried_ids != tuple(record.example_id for record in records)


def test_mutant_a_count_that_disagrees_with_the_forward_pass_is_refused(tmp_path):
    adapter = _adapter(tmp_path, trainable=["diffusion_head.*"])
    prepared, _ = _prepare(adapter, SPECS)
    terms = adapter.forward_terms(prepared)
    skewed = aw.Prepared(
        prepared.carried_ids,
        {name: count + 1 for name, count in prepared.counts.items()},
        prepared.payload,
    )
    with pytest.raises(aw.WorkflowError, match="counts pass"):
        aw.ArmTrainer._check_counts(_View(), skewed, terms)


def test_float32_summation_order_noise_in_a_count_is_accepted(tmp_path):
    adapter = _adapter(tmp_path, trainable=["diffusion_head.*"])
    prepared, _ = _prepare(adapter, SPECS)
    terms = adapter.forward_terms(prepared)
    noisy = aw.Prepared(
        prepared.carried_ids,
        {name: count * (1 + 1.5e-7) for name, count in prepared.counts.items()},
        prepared.payload,
    )
    aw.ArmTrainer._check_counts(_View(), noisy, terms)


class _View:
    window = 0
    microbatch = 0


def test_the_sensitivity_component_name_is_the_layout_constant():
    assert na._components(ALIGN) == (layouts.ALIGNMENT_TERM,)
    assert na._components(JOINT) == (layouts.CAUSAL_TERM, layouts.DIFFUSION_TERM)
