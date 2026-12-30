"""Tests for the target-free decoder condition builder (PR 15)."""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch
from src.connectors.query_table import AtomsQueryTable
from src.decoders.condition_builder import (
    CRYSTAL_GATHER_ROWS,
    QUERY_SPAN_KEY,
    ConditionLeakError,
    ConditionSpanError,
    ExampleLayout,
    ObservationRun,
    QueryRun,
    assemble_structured_context,
    assert_target_free,
    build_decoder_condition,
    build_decoder_metadata,
    conditions_equal,
    gather_crystal_rows,
    layout_alm_edit,
    plan_alm_edit,
    plan_passes,
    verify_condition,
)
from src.decoders.types import DecoderCondition
from src.frontend.observation import ObservationRecord

pytestmark = pytest.mark.unit

VOCAB = 64
D = 5


class Codec:
    """Toy codec: one ID per character; headers are fixed IDs."""

    def encode(self, text: str) -> list[int]:
        return [3 + (ord(c) % 40) for c in text]

    def turn_open(self, role: str) -> list[int]:
        return [{"system": 1, "user": 2, "assistant": 60}[role]]

    def turn_close(self, role: str) -> list[int]:
        return [61]


def _table() -> AtomsQueryTable:
    return AtomsQueryTable(
        backend="u2_native",
        vocab_size=VOCAB,
        width=D,
        generator=torch.Generator().manual_seed(1),
    )


def _embedding() -> torch.nn.Embedding:
    torch.manual_seed(2)
    return torch.nn.Embedding(VOCAB, D)


def _crystal(atoms: int, *, sample_id: int = 0, seed: int = 3, scale: float = 1.0):
    values = torch.randn(atoms, D, generator=torch.Generator().manual_seed(seed)) * scale
    return ObservationRecord(
        sample_id=sample_id,
        turn_id=1,
        slot=0,
        modality="crystal",
        instance_id="input_crystal",
        role="user",
        values=values.requires_grad_(True),
        valid=torch.ones(atoms, dtype=torch.bool),
        projected_rows=torch.arange(atoms),
        provenance={"encoder": "fixture"},
    )


def _record(atoms: int = 3, **extra):
    base = {
        "user_prompt": "Edit <atoms> to dope it.",
        "assistant_anchor": "Plan:",
        "input_atoms_struct": {"elements": ["Si"] * atoms},
        "atoms_struct": {"elements": ["Ge"] * 2, "coords": [[0, 0, 0], [0.5, 0.5, 0.5]]},
        "label": 0.25,
        "future": [1.0, 2.0],
    }
    base.update(extra)
    return base


def _backbone(embeds: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """A causal toy backbone: running sum over rows, so queries see the crystal."""
    return (embeds * valid.unsqueeze(-1)).cumsum(dim=1)


def _condition(records, crystals, *, table=None, embedding=None, targets=None):
    table = table or _table()
    embedding = embedding or _embedding()
    layouts = []
    for sample, (record, crystal) in enumerate(zip(records, crystals, strict=True)):
        if crystal is not None:
            crystal = dataclasses.replace(crystal, sample_id=sample)
        plan = plan_alm_edit(record, sample_id=sample, crystal=crystal)
        layouts.append(layout_alm_edit(plan, [crystal] if crystal is not None else [], Codec()))
    context = assemble_structured_context(layouts, embed_tokens=embedding, table=table)
    states = _backbone(context.embeds, context.valid)
    metadata = build_decoder_metadata("alm_edit", "generate")
    return (
        build_decoder_condition(states, context, table=table, metadata=metadata, targets=targets),
        context,
        states,
        table,
    )


# -- plan and layout --------------------------------------------------------


def test_plan_has_slot_anchor_and_no_target() -> None:
    plan = plan_alm_edit(_record(), sample_id=0, crystal=_crystal(3))
    assert [turn.role for turn in plan.turns] == ["system", "user", "assistant"]
    assert not plan.target_turns
    assert [type(item).__name__ for item in plan.turns[1].items] == [
        "TextSegment",
        "ObservationSlot",
        "TextSegment",
    ]
    assert plan.turns[2].items[0].text == "Plan:"


def test_crystal_free_and_empty_anchor() -> None:
    record = _record(user_prompt="Make a crystal.", assistant_anchor="")
    record.pop("input_atoms_struct")
    plan = plan_alm_edit(record, sample_id=0)
    assert not plan.slots and plan.turns[2].items == ()
    condition = _condition([record], [None])[0]
    assert "crystal" not in condition.modality_spans
    assert condition.token_ids[0, -8:].tolist() == list(_table().ids)


@pytest.mark.parametrize("bucket", ["atomtxt", "polymorph", "doping"])
def test_input_bucket_requires_crystal(bucket) -> None:
    record = _record(user_prompt="Edit it.")
    record.pop("input_atoms_struct")
    with pytest.raises(ValueError, match="requires an input crystal"):
        plan_alm_edit(record, sample_id=0, bucket=bucket)
    plan_alm_edit(record, sample_id=0, bucket="csp")


def test_missing_or_mismatched_crystal_refused() -> None:
    with pytest.raises(ValueError, match="crystal observation is required"):
        plan_alm_edit(_record(), sample_id=0, crystal=None)
    record = _record()
    record.pop("input_atoms_struct")
    record["user_prompt"] = "No slot."
    with pytest.raises(ValueError, match="refused without"):
        plan_alm_edit(record, sample_id=0, crystal=_crystal(3))
    with pytest.raises(ValueError, match="atom count"):
        plan_alm_edit(_record(4), sample_id=0, crystal=_crystal(3))
    with pytest.raises(ValueError, match="exactly once"):
        plan_alm_edit(_record(user_prompt="No slot here."), sample_id=0, crystal=_crystal(3))
    with pytest.raises(ValueError, match="reserved"):
        plan_alm_edit(_record(assistant_anchor="[atoms_0]"), sample_id=0, crystal=_crystal(3))


def test_context_layout_spans_and_ids() -> None:
    condition, context, states, table = _condition([_record(3)], [_crystal(3)])
    ids = condition.token_ids[0]
    spans = condition.modality_spans
    (crystal_span,) = spans["crystal"][0]
    assert crystal_span[1] - crystal_span[0] == 3
    assert ids[crystal_span[0] : crystal_span[1]].eq(-1).all()
    assert spans[QUERY_SPAN_KEY][0] == [(ids.numel() - 8, ids.numel())]
    assert ids[-8:].tolist() == list(table.ids)
    text_ids = ids[ids >= 0][:-8]
    assert bool((text_ids < VOCAB).all())
    assert torch.equal(context.embeds[0, -8:], table.weight)
    assert condition.hidden_states is states  # identity: the live tensor
    assert condition.provenance["observations"][0][0]["instance_id"] == "input_crystal"
    assert condition.provenance["target_free"] is True


def test_queries_independent_of_atom_count() -> None:
    for atoms in (1, 7):
        condition = _condition([_record(atoms)], [_crystal(atoms)])[0]
        assert condition.token_ids[0, -8:].tolist() == list(_table().ids)
        assert condition.modality_spans[QUERY_SPAN_KEY][0][0][1] - 8 > 0


# -- gate cases ---------------------------------------------------------------


def test_target_future_and_label_do_not_change_the_condition() -> None:
    crystal = _crystal(3)
    base = _condition([_record()], [crystal])[0]
    perturbed = _record(
        atoms_struct={"elements": ["Pb"] * 9, "coords": [[9, 9, 9]]},
        label=99.0,
        future=[-5.0] * 40,
    )
    other = _condition([perturbed], [crystal])[0]
    assert conditions_equal(base, other)
    assert not any(k in str(other.provenance) for k in ("Pb", "99.0"))


def test_valid_evidence_changes_the_condition() -> None:
    base = _condition([_record()], [_crystal(3)])[0]
    changed = _condition([_record()], [_crystal(3, scale=2.0)])[0]
    assert not torch.equal(base.hidden_states[0, -8:], changed.hidden_states[0, -8:])
    prompt = _condition([_record(user_prompt="Edit <atoms> to alloy it.")], [_crystal(3)])[0]
    assert not conditions_equal(base, prompt)


def test_injected_target_is_detected() -> None:
    target = {"frac": torch.rand(2, 3)}
    clean = _condition([_record()], [_crystal(3)], targets=target)[0]
    assert_target_free(clean, target)
    for field_value in (
        {"crystal": {"target": 1}},
        {"crystal": {"hint": {"atoms_struct": 1}}},
    ):
        bad = copy.copy(clean)
        bad.native_context = field_value
        with pytest.raises(ConditionLeakError, match="target-like"):
            assert_target_free(bad, target)
    shared = copy.copy(clean)
    shared.native_context = {"crystal": {"hint": target["frac"]}}
    with pytest.raises(ConditionLeakError, match="shares storage"):
        assert_target_free(shared, target)
    cloned = copy.copy(clean)
    cloned.native_context = {"crystal": {"hint": target["frac"].clone()}}
    with pytest.raises(ConditionLeakError, match="equals a target"):
        assert_target_free(cloned, target)
    with pytest.raises(ConditionLeakError):
        _condition([_record()], [_crystal(3)], targets={"hidden": clean.hidden_states})


def test_metadata_whitelist() -> None:
    meta = build_decoder_metadata(
        "alm_edit",
        "generate",
        output_specs={"crystal": {"num_samples": 2}},
        decoder_kwargs={"crystal": {"guidance_scale": 1.0, "atomic_numbers": [14, 14]}},
    )
    assert meta.output_specs == {"crystal": {"num_samples": 2}}
    for bad, error in (
        ({"decoder_kwargs": {"crystal": {"target": 1}}}, ConditionLeakError),
        ({"decoder_kwargs": {"crystal": {"future": [1.0]}}}, ConditionLeakError),
        ({"output_specs": {"crystal": {"label": 1}}}, ConditionLeakError),
        ({"decoder_kwargs": {"crystal": {"seed": 1}}}, ValueError),
        ({"native_context": {"crystal": {"history_mean": 1}}}, ValueError),
        ({"decoder_kwargs": {"text": {"num_samples": 1}}}, ValueError),
    ):
        with pytest.raises(error):
            build_decoder_metadata("alm_edit", "generate", **bad)
    with pytest.raises(ValueError, match="whitelisted"):
        build_decoder_metadata("alm_edit", "train", decoder_kwargs={"crystal": {"num_samples": 1}})
    ts = build_decoder_metadata(
        "scits_forecast", "train", decoder_kwargs={"time_series": {"history_mean": 0.1}}
    )
    assert ts.decoder_kwargs["time_series"] == {"history_mean": 0.1}
    with pytest.raises(ConditionLeakError):
        build_decoder_metadata(
            "scits_forecast", "train", decoder_kwargs={"time_series": {"target_mask": 1}}
        )
    with pytest.raises(ValueError, match="task"):
        build_decoder_metadata("unknown", "train")


def test_misaligned_span_is_detected() -> None:
    condition, _, _, table = _condition([_record()], [_crystal(3)])
    verify_condition(condition, table)
    (start, end) = condition.modality_spans["crystal"][0][0]
    for key, shifted in (
        ("crystal", (start + 1, end + 1)),
        ("crystal", (start - 1, end)),
        (QUERY_SPAN_KEY, (condition.token_ids.shape[1] - 9, condition.token_ids.shape[1] - 1)),
        ("text", (0, end)),
        ("crystal", (start, condition.token_ids.shape[1] + 3)),
    ):
        bad = copy.copy(condition)
        bad.modality_spans = {**condition.modality_spans, key: [[shifted]]}
        with pytest.raises(ConditionSpanError):
            verify_condition(bad, table)


def test_structured_only_never_calls_text_embedding_or_sampler() -> None:
    table = _table()
    crystal = _crystal(3)

    def boom(ids: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the text embedding must not be called")

    layout = ExampleLayout(0, (ObservationRun(crystal), QueryRun()))
    context = assemble_structured_context([layout], embed_tokens=boom, table=table)
    states = _backbone(context.embeds, context.valid)
    condition = build_decoder_condition(states, context, table=table)
    assert condition.token_ids[0].tolist() == [-1, -1, -1, *table.ids]
    rows = gather_crystal_rows(condition, table)
    assert tuple(rows.tokens.shape) == (1, CRYSTAL_GATHER_ROWS, D)
    # A request mixing text and structured tasks gets its own structured pass.
    passes = plan_passes([None, "alm_edit", None, "scits_forecast"])
    assert [(p.kind, p.indices) for p in passes] == [("text", (0, 2)), ("structured", (1, 3))]
    assert [p.kind for p in plan_passes(["alm_edit"])] == ["structured"]
    with pytest.raises(ValueError):
        plan_passes(["nope"])


# -- batching, padding and reordering -----------------------------------------


def test_batch_padding_and_permutation_invariance() -> None:
    table, embedding = _table(), _embedding()
    records = [_record(2), _record(5, user_prompt="Longer edit prompt <atoms> here."), _record(1)]
    crystals = [_crystal(2, seed=4), _crystal(5, seed=5), _crystal(1, seed=6)]
    singles = [
        _condition([r], [c], table=table, embedding=embedding)[0]
        for r, c in zip(records, crystals, strict=True)
    ]
    batch = _condition(records, crystals, table=table, embedding=embedding)[0]
    for index, single in enumerate(singles):
        count = int(single.attention_mask.sum())
        assert torch.equal(batch.hidden_states[index, :count], single.hidden_states[0, :count])
        assert torch.equal(batch.token_ids[index, :count], single.token_ids[0, :count])
        assert int(batch.attention_mask[index].sum()) == count
        for key in single.modality_spans:
            assert batch.modality_spans[key][index] == single.modality_spans[key][0]
    # Reorder the batch, then undo the permutation.
    order = [2, 0, 1]
    permuted = _condition(
        [records[i] for i in order],
        [_crystal(c.num_rows, seed=s) for c, s in ((crystals[i], 4 + i) for i in order)],
        table=table,
        embedding=embedding,
    )[0]
    inverse = [order.index(i) for i in range(3)]
    undone = permuted.hidden_states[inverse]
    width = min(undone.shape[1], batch.hidden_states.shape[1])
    assert torch.allclose(undone[:, :width], batch.hidden_states[:, :width], atol=1e-6)
    for i in range(3):
        for key in batch.modality_spans:
            assert permuted.modality_spans[key][inverse[i]] == batch.modality_spans[key][i]


# -- row maps: packing, splitting, repadding -----------------------------------


def test_spans_are_rebased_through_a_row_map() -> None:
    condition, context, states, table = _condition(
        [_record(3), _record(2)], [_crystal(3), _crystal(2, seed=9)]
    )
    batch, length = context.valid.shape
    # Repack: shift every example right by two rows and pad two more at the end.
    rows = torch.full((batch, length + 4), -1, dtype=torch.long)
    packed = torch.zeros(batch, length + 4, D)
    for b in range(batch):
        count = int(context.valid[b].sum())
        rows[b, 2 : 2 + count] = torch.arange(count)
        packed[b, 2 : 2 + count] = states[b, :count]
    rebuilt = build_decoder_condition(packed, context, table=table, state_rows=rows)
    for key, per_example in condition.modality_spans.items():
        for b, spans in enumerate(per_example):
            assert rebuilt.modality_spans[key][b] == [(s + 2, e + 2) for s, e in spans]
    assert int(rebuilt.attention_mask.sum()) == int(condition.attention_mask.sum())
    assert torch.equal(rebuilt.hidden_states[0, 2:5], condition.hidden_states[0, 0:3])
    assert not rebuilt.hidden_states[:, :2].any()
    verify_condition(rebuilt, table)
    gathered = gather_crystal_rows(rebuilt, table)
    end = int(rebuilt.attention_mask[0].sum()) + 2
    assert torch.equal(gathered.tokens[0, -8:], rebuilt.hidden_states[0, end - 8 : end])


def test_bad_row_maps_are_refused_before_gathering() -> None:
    _, context, states, table = _condition([_record(3)], [_crystal(3)])
    length = context.valid.shape[1]
    identity = torch.arange(length).unsqueeze(0)
    cases = {
        "out of range": identity.clone().index_fill_(1, torch.tensor([0]), length),
        "duplicate": identity.clone().index_fill_(1, torch.tensor([1]), 0),
        "missing valid row": identity.clone().index_fill_(1, torch.tensor([2]), -1),
    }
    for rows in cases.values():
        with pytest.raises(ConditionSpanError):
            build_decoder_condition(states, context, table=table, state_rows=rows)
    with pytest.raises(ConditionSpanError, match="state_rows"):
        build_decoder_condition(states, context, table=table, state_rows=identity.float())
    with pytest.raises(ConditionSpanError, match="map them"):
        build_decoder_condition(states[:, :-1], context, table=table)
    # A permuted (noncontiguous) mapping breaks span contiguity.
    shuffled = identity.clone()
    shuffled[0, 1], shuffled[0, 2] = 2, 1
    with pytest.raises(ConditionSpanError, match="contiguous"):
        build_decoder_condition(states, context, table=table, state_rows=shuffled)


# -- the 136-row gather ---------------------------------------------------------


def _synthetic(prefixes, holes=(), width=128 + 8 + 4):
    """Conditions whose hidden state is the row index, so identity is checkable."""
    table = _table()
    batch = len(prefixes)
    length = max(prefixes) + 8 + 3
    hidden = torch.arange(length, dtype=torch.float32).view(1, -1, 1).expand(batch, length, 2)
    hidden = hidden.clone().requires_grad_(True)
    ids = torch.full((batch, length), 1, dtype=torch.long)
    valid = torch.zeros(batch, length, dtype=torch.long)
    for b, p in enumerate(prefixes):
        ids[b, p : p + 8] = torch.tensor(table.ids)
        ids[b, p + 8 :] = -1
        valid[b, : p + 8] = 1
        for h in holes:
            if h < p:
                valid[b, h] = 0
                ids[b, h] = -1
    return DecoderCondition(hidden, valid, token_ids=ids), table, hidden


def _expected(prefix: int, holes=()) -> list[int]:
    before = [i for i in range(prefix) if i not in holes][-128:]
    if not before:
        before = [prefix]
    fill = [before[0]] * (128 - len(before))
    return fill + before + list(range(prefix, prefix + 8))


@pytest.mark.parametrize("prefix", [0, 1, 127, 128, 129])
def test_gather_matches_hand_built_rows(prefix) -> None:
    condition, table, _ = _synthetic([prefix])
    rows = gather_crystal_rows(condition, table)
    assert tuple(rows.tokens.shape) == (1, 136, 2)
    got = rows.tokens[0, :, 0].long().tolist()
    assert got == rows.source_positions[0].tolist() == _expected(prefix)
    hand = {
        0: [0] * 128 + list(range(0, 8)),
        1: [0] * 128 + list(range(1, 9)),
        127: [0] + list(range(127)) + list(range(127, 135)),
        128: list(range(128)) + list(range(128, 136)),
        129: list(range(1, 129)) + list(range(129, 137)),
    }
    assert got == hand[prefix]
    assert 128 not in got[:128] or prefix > 128  # no query row inside the window


def test_gather_with_holes_and_batched_padding() -> None:
    prefixes = [0, 1, 127, 128, 129, 200]
    holes = (0, 5, 130)
    condition, table, _ = _synthetic(prefixes, holes)
    rows = gather_crystal_rows(condition, table)
    assert tuple(rows.tokens.shape) == (6, 136, 2)
    for b, p in enumerate(prefixes):
        naive = []
        selected = [i for i in range(p) if i not in holes or i >= p]
        selected = selected[-128:] if selected else [p]
        naive = [selected[0]] * (128 - len(selected)) + selected + list(range(p, p + 8))
        assert rows.tokens[b, :, 0].long().tolist() == naive == _expected(p, holes)


def test_gather_is_live_and_gradients_flow() -> None:
    condition, table, hidden = _synthetic([3, 130])
    rows = gather_crystal_rows(condition, table)
    assert rows.tokens.requires_grad
    rows.tokens.sum().backward()
    assert hidden.grad is not None and bool(hidden.grad.any())
    hit = hidden.grad[0, :, 0] > 0
    assert hit[:3].all() and hit[3:11].all() and not hit[11:].any()


def test_gradients_reach_table_crystal_and_embedding() -> None:
    table, embedding = _table(), _embedding()
    crystal = _crystal(3)
    condition = _condition([_record()], [crystal], table=table, embedding=embedding)[0]
    gather_crystal_rows(condition, table).tokens.pow(2).sum().backward()
    assert table.weight.grad is not None and bool(table.weight.grad.abs().sum() > 0)
    assert crystal.values.grad is not None and bool(crystal.values.grad.abs().sum() > 0)
    assert embedding.weight.grad is not None and bool(embedding.weight.grad.abs().sum() > 0)


def test_crystal_evidence_changes_query_states_end_to_end() -> None:
    a = _condition([_record()], [_crystal(3, seed=11)])[0]
    b = _condition([_record()], [_crystal(3, seed=12)])[0]
    ra = gather_crystal_rows(a, _table()).tokens
    rb = gather_crystal_rows(b, _table()).tokens
    assert not torch.equal(ra[:, -8:], rb[:, -8:])
