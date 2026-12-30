# ruff: noqa: F811
"""Structured-task conditioning of a backend model through the condition builder (PR 15).

``UnifiedTransformer`` with an adapter-built backend builds its decoder inputs
from ``_structured_layouts``: layout, the assembled rows (queries appended for
the crystal task), the backend's ``encode_context`` and
``build_decoder_condition``. The backends here are the conformant plumbing
backend of ``tests/test_backend_dispatch.py`` with a causal mixing
``encode_context`` so a state depends on the rows before it.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn
from src.backends import capabilities as _capabilities  # noqa: F401
from src.connectors.query_table import QueryMarkerError
from src.decoders.condition_builder import (
    QUERY_SPAN_KEY,
    ConditionLeakError,
    ExampleLayout,
    ObservationRun,
    assemble_structured_context,
    build_decoder_condition,
    build_decoder_metadata,
    conditions_equal,
    layout_alm_edit,
    layout_plan,
    plan_alm_edit,
)
from src.decoders.crystal import CrystalDecoder
from src.frontend.observation import ObservationRecord
from src.layout.plan import ConversationPlan, ObservationSlot, TextSegment, TurnPlan
from src.model import UnifiedTransformer
from tests.test_backend_dispatch import (  # noqa: F401  (fixtures)
    FACTORY_BACKENDS,
    _config,
    _offline_environment,
    _PlumbingBackend,
    install,
)

pytestmark = pytest.mark.unit

WIDTH = 8
TASKS = (
    ("alm_edit", "crystal"),
    ("scits_forecast", "time_series"),
    ("dream_expr", "dna_expression"),
)
KEY = "_structured_layouts"


class Codec:
    """Toy codec: one ID per character below the plumbing vocabulary of 32."""

    def encode(self, text):
        return [4 + (ord(c) % 20) for c in text]

    def turn_open(self, role):
        return [{"system": 26, "user": 27, "assistant": 28}[role]]

    def turn_close(self, role):
        return [29]


class ToyMatterGen(nn.Module):
    """Crystal backend stand-in: records the conditioning it receives."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.seen = []

    def training_step(self, conditioning, targets, **kwargs):
        self.seen.append((conditioning, kwargs))
        loss = ((conditioning * self.scale).mean() - targets["frac"].mean()) ** 2
        return conditioning, loss

    def generate(self, conditioning, num_samples=1, **kwargs):
        self.seen.append((conditioning, kwargs))
        return conditioning.detach().clone()


def _causal_encode(self, context):
    """Causal mixing over the valid rows, compacted, with one extra padding row."""
    self.calls.append(("encode_context", context))
    mixed = torch.einsum(
        "blm,bkl->bkm", context.embeds, context.visibility.to(context.embeds.dtype)
    )
    states = torch.tanh(mixed @ self.module.mix) * self.module.scale
    from src.backends.execution import ContextStates

    batch, length, width = states.shape
    hidden, valid, index_map = [], [], []
    for row in range(batch):
        kept = context.valid[row].nonzero().flatten().tolist()
        pad = length + 1 - len(kept)
        hidden.append(torch.cat([states[row, kept], states.new_zeros(pad, width)]))
        valid.append(torch.tensor([True] * len(kept) + [False] * pad))
        index_map.append(torch.tensor(kept + [-1] * pad))
    return ContextStates(
        hidden=torch.stack(hidden), valid=torch.stack(valid), index_map=torch.stack(index_map)
    )


@pytest.fixture(autouse=True)
def _causal_backend(monkeypatch):
    monkeypatch.setattr(_PlumbingBackend, "encode_context", _causal_encode)


def _build(
    install,
    monkeypatch,
    name,
    *,
    vocab=None,
    decoders=("text", "crystal", "time_series", "dna_expression"),
):
    identity = None if vocab is None else {"vocab_size": vocab}
    harness = install(name)
    harness.adapter.identity = identity
    torch.manual_seed(7)
    toy = ToyMatterGen()
    # The factory has no field for an injected backend, so stand the toy in
    # for the class CrystalDecoder builds when none is passed.
    monkeypatch.setattr("src.decoders.crystal.MatterGenBackend", lambda **_kw: toy)
    model = UnifiedTransformer(
        _config(
            name,
            output_decoders=list(decoders),
            ts_forecast_horizon=3,
            ts_variates=2,
            decoder_configs={
                key: value
                for key, value in {
                    "crystal": {
                        "checkpoint_dir": "<csp>",
                        "ipa_init_mode": "C",
                        "ipa_c_scale": 0.001,
                        "bridge_out_proj_init_std": 0.0,
                    },
                    "time_series": {
                        "readout": {"type": "pool", "layers": "final", "pool": "last"},
                        "bridge": {"type": "identity"},
                        "generator": {
                            "type": "linear_quantile",
                            "horizon": 3,
                            "num_vars": 2,
                            "quantiles": [0.1, 0.5, 0.9],
                        },
                    },
                    "dna_expression": {
                        "output_dim": 1,
                        "pool": "dna_span",
                        "target_mean": 1.25,
                        "target_std": 0.75,
                    },
                }.items()
                if key in decoders
            },
        )
    )
    return harness, model.eval(), toy


def _record(modality, instance, sample, atoms, seed, role="user", turn=1):
    values = torch.randn(atoms, WIDTH, generator=torch.Generator().manual_seed(seed))
    return ObservationRecord(
        sample_id=sample,
        turn_id=turn,
        slot=0,
        modality=modality,
        instance_id=instance,
        role=role,
        values=values.requires_grad_(True),
        valid=torch.ones(atoms, dtype=torch.bool),
        projected_rows=torch.arange(atoms),
        provenance={"encoder": "fixture"},
    )


def _alm_record(label=0.25, future=(1.0, 2.0), atoms_struct=("Ge", "Ge")):
    return {
        "user_prompt": "Dope <atoms> now.",
        "assistant_anchor": "Plan:",
        "input_atoms_struct": {"elements": ["Si"] * 3},
        "atoms_struct": {"elements": list(atoms_struct)},
        "label": label,
        "future": list(future),
    }


def _layout(task, sample=0, seed=11, record=None):
    """One example's layout of ``task``; observation values come from ``seed``."""
    if task == "alm_edit":
        crystal = _record("crystal", "input_crystal", sample, 3, seed)
        plan = plan_alm_edit(record or _alm_record(), sample_id=sample, crystal=crystal)
        return layout_alm_edit(plan, [crystal], Codec())
    modality, instance = (
        ("time_series", "series") if task == "scits_forecast" else ("dna_reference", "reference")
    )
    rows = 4 if task == "scits_forecast" else 5
    observation = _record(modality, instance, sample, rows, seed)
    plan = ConversationPlan(
        sample,
        (
            TurnPlan("system", (TextSegment("Predict."),)),
            TurnPlan("user", (ObservationSlot(sample, 1, 0, instance), TextSegment("next?"))),
            TurnPlan("assistant", (), target=False),
        ),
    )
    return layout_plan(plan, [observation], Codec(), queries=False)


def _inputs(task, layouts):
    inputs = {KEY: layouts, "_task_id": task}
    if task == "scits_forecast":
        count = len(layouts)
        inputs["time_series_history_mean"] = torch.zeros(count, 2)
        inputs["time_series_history_scale"] = torch.ones(count, 2)
    return inputs


def _targets(task, count, fill=0.5):
    if task == "alm_edit":
        return {"crystal": {"frac": torch.full((count, 2, 3), fill)}}
    if task == "scits_forecast":
        return {"time_series": torch.full((count, 3, 2), fill)}
    return {"dna_expression": torch.full((count, 1), fill)}


def _decoder_conditions(model, toy, decoder):
    """Conditions the decoder saw, captured through a forward_condition spy."""
    seen = []
    module = model.decoders[decoder]
    original = module.forward_condition
    generated = module.generate_condition

    def spy(condition, **kwargs):
        seen.append(condition)
        return original(condition, **kwargs)

    def spy_generate(condition, **kwargs):
        seen.append(condition)
        return generated(condition, **kwargs)

    module.forward_condition = spy
    module.generate_condition = spy_generate
    return seen


def _run(model, task, layouts, *, fill=0.5, generate=False, **extra):
    decoder = dict(TASKS)[task]
    inputs = _inputs(task, layouts)
    if generate:
        return model.predict(inputs, requested_outputs=[decoder], task_id=task, **extra)
    return model(
        inputs,
        requested_outputs=[decoder],
        targets=_targets(task, len(layouts), fill),
        task_id=task,
        **extra,
    )


def _expected_condition(model, task, layouts, mode="train"):
    """The condition built by the pipeline pieces directly, without the model."""
    backend = model.execution_backend
    table = model.atoms_query_table or model._build_atoms_query_table(register=False)
    context = assemble_structured_context(layouts, embed_tokens=backend.embed_tokens, table=table)
    length = context.valid.shape[1]
    from src.backends.execution import CleanContext

    valid = context.valid
    states = backend.encode_context(
        CleanContext(
            context.embeds,
            valid,
            valid.long().cumsum(-1).sub(1).clamp_min(0),
            valid[:, :, None]
            & valid[:, None, :]
            & torch.ones(length, length, dtype=torch.bool).tril(),
        )
    )
    rows = states.index_map.masked_fill(~states.valid, -1)
    return build_decoder_condition(
        states.hidden,
        context,
        table=table,
        metadata=build_decoder_metadata(task, mode),
        state_rows=rows,
        require_queries=task == "alm_edit",
    )


# -- per backend and task wiring ---------------------------------------------


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(("task", "decoder"), TASKS)
def test_task_runs_through_the_builder_on_each_backend(install, monkeypatch, name, task, decoder):
    harness, model, toy = _build(install, monkeypatch, name)
    backend = model.execution_backend
    conditions = _decoder_conditions(model, toy, decoder)
    layouts = [_layout(task, 0, 11), _layout(task, 1, 12)]

    result = _run(model, task, layouts)

    assert torch.isfinite(result.loss)
    (condition,) = conditions
    expected = _expected_condition(model, task, layouts)
    for field in ("hidden_states", "attention_mask", "token_ids"):
        assert torch.equal(getattr(condition, field), getattr(expected, field)), field
    assert condition.modality_spans == expected.modality_spans
    assert condition.provenance["backend"] == backend.identity.backend
    assert condition.provenance["target_free"] is True
    # Only the backend's embedding and context pass run: no text head, sampler or loss.
    kinds = [call[0] for call in backend.calls]
    assert set(kinds[: len(kinds) - 2]) <= {"embed_tokens", "encode_context"}
    assert not {"compile", "training_terms", "generate"} & set(kinds)
    ids = condition.token_ids
    if task == "alm_edit":
        table = model.atoms_query_table
        for row in range(2):
            valid = int(condition.attention_mask[row].sum())
            assert ids[row, valid - 8 : valid].tolist() == list(table.ids)
        gathered, _ = toy.seen[-1]
        assert tuple(gathered.shape) == (2, 136, WIDTH)
    else:
        assert not (ids >= 32).any()
        assert QUERY_SPAN_KEY not in condition.modality_spans


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(("task", "decoder"), TASKS)
def test_generation_route_uses_the_same_condition(install, monkeypatch, name, task, decoder):
    _, model, toy = _build(install, monkeypatch, name)
    conditions = _decoder_conditions(model, toy, decoder)
    layouts = [_layout(task, 0, 11)]
    extra = {}
    if task == "alm_edit":
        extra["decoder_kwargs"] = {"crystal": {"num_samples": 2, "guidance_scale": 1.0}}
    result = _run(model, task, layouts, generate=True, **extra)
    assert decoder in result.predictions
    expected = _expected_condition(model, task, layouts, "generate")
    for field in ("hidden_states", "attention_mask", "token_ids", "modality_spans"):
        left, right = getattr(conditions[0], field), getattr(expected, field)
        assert (left == right) if field == "modality_spans" else torch.equal(left, right), field
    assert conditions[0].provenance["mode"] == "generate"


def test_batched_examples_match_single_examples(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    conditions = _decoder_conditions(model, toy, "crystal")
    both = [_layout("alm_edit", 0, 11), _layout("alm_edit", 1, 12, _alm_record(future=(5.0,)))]
    _run(model, "alm_edit", both)
    _run(model, "alm_edit", [both[1]])
    batched, single = conditions
    valid = int(single.attention_mask[0].sum())
    assert torch.equal(batched.hidden_states[1, :valid], single.hidden_states[0, :valid])
    assert torch.equal(batched.token_ids[1, :valid], single.token_ids[0, :valid])


# -- the six gate cases --------------------------------------------------------


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(("task", "decoder"), TASKS)
def test_changed_targets_labels_and_futures_leave_the_condition_identical(
    install, monkeypatch, name, task, decoder
):
    _, model, toy = _build(install, monkeypatch, name)
    conditions = _decoder_conditions(model, toy, decoder)
    first = _layout(task, 0, 11)
    other = _alm_record(label=-3.0, future=(9.0, 9.0, 9.0), atoms_struct=("O", "O", "O", "O"))
    second = _layout(task, 0, 11, other if task == "alm_edit" else None)
    low = _run(model, task, [first], fill=0.1)
    high = _run(model, task, [second], fill=7.0)
    assert conditions_equal(conditions[0], conditions[1])
    assert not torch.equal(low.loss, high.loss), "the loss must see the changed target"


@pytest.mark.parametrize(("task", "decoder"), TASKS)
def test_changed_evidence_changes_the_condition(install, monkeypatch, task, decoder):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    conditions = _decoder_conditions(model, toy, decoder)
    _run(model, task, [_layout(task, 0, 11)])
    _run(model, task, [_layout(task, 0, 99)])
    assert not torch.equal(conditions[0].hidden_states, conditions[1].hidden_states)


def test_query_states_depend_on_the_input_crystal(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "nemotron_diffusion")
    _run(model, "alm_edit", [_layout("alm_edit", 0, 11)])
    _run(model, "alm_edit", [_layout("alm_edit", 0, 12)])
    (first, _), (second, _) = toy.seen
    assert not torch.equal(first[:, -8:], second[:, -8:])


def test_injected_target_and_misaligned_span_are_detected(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    layouts = [_layout("scits_forecast", 0, 11)]
    inputs = _inputs("scits_forecast", layouts)
    # A target-like field in decoder-only metadata is refused by the whitelist.
    with pytest.raises(ConditionLeakError):
        model.predict(
            inputs,
            requested_outputs=["time_series"],
            task_id="scits_forecast",
            output_specs={"time_series": {"future_values": torch.zeros(3)}},
        )
    # A target equal to the final states is refused before the decoder runs.
    leaked = _expected_condition(model, "scits_forecast", layouts).hidden_states.detach().clone()
    with pytest.raises(ConditionLeakError):
        model(
            inputs,
            requested_outputs=["time_series"],
            targets={"time_series": leaked},
            task_id="scits_forecast",
        )
    # A backend that returns misaligned rows is refused before any gather.
    backend = model.execution_backend

    def shifted(context):
        states = _causal_encode(backend, context)
        return dataclasses.replace(states, index_map=states.index_map.roll(1, dims=1))

    backend.encode_context = shifted
    with pytest.raises(ValueError):
        _run(model, "scits_forecast", layouts)


def test_dropped_queries_are_refused(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    layout = _layout("alm_edit", 0, 11)
    stripped = ExampleLayout(layout.sample_id, layout.runs[:-1])
    with pytest.raises(QueryMarkerError):
        _run(model, "alm_edit", [stripped])


def test_extra_inputs_and_targets_in_inputs_are_refused(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    inputs = _inputs("alm_edit", [_layout("alm_edit")])
    inputs["crystal_target"] = torch.zeros(1)
    with pytest.raises(ValueError, match="reads only the layouts"):
        model.predict(inputs, requested_outputs=["crystal"], task_id="alm_edit")
    with pytest.raises(ValueError, match="is not whitelisted"):
        model.predict(
            _inputs("alm_edit", [_layout("alm_edit")]),
            requested_outputs=["crystal"],
            task_id="alm_edit",
            decoder_kwargs={"crystal": {"history_mean": 1}},
        )
    with pytest.raises(ValueError, match="decodes exactly"):
        model.predict(
            _inputs("alm_edit", [_layout("alm_edit")]),
            requested_outputs=["time_series"],
            task_id="alm_edit",
        )


def test_structured_only_request_never_calls_text_head_or_sampler(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    backend = model.execution_backend
    for attribute in ("compile", "training_terms", "generate"):
        monkeypatch.setattr(
            backend, attribute, lambda *a, _n=attribute, **k: pytest.fail(f"{_n} was called")
        )
    monkeypatch.setattr(
        model.decoders["text"], "forward", lambda *a, **k: pytest.fail("text head was called")
    )
    _run(model, "alm_edit", [_layout("alm_edit", 0, 11)])
    _run(model, "scits_forecast", [_layout("scits_forecast", 0, 11)])
    with pytest.raises(ValueError, match="not the structured output route"):
        model(
            _inputs("alm_edit", [_layout("alm_edit")]),
            requested_outputs=["text"],
            targets={"text": torch.zeros(1, 1, dtype=torch.long)},
        )


def test_metadata_ids_never_reach_the_embedding(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "nemotron_diffusion")
    _run(model, "alm_edit", [_layout("alm_edit", 0, 11)])
    for call in model.execution_backend.calls:
        if call[0] == "embed_tokens":
            assert int(call[1].max()) < 32 and int(call[1].min()) >= 0


# -- gradients, ownership and state ---------------------------------------------


def test_gradients_reach_the_query_table_and_the_observation(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    layout = _layout("alm_edit", 0, 11)
    observation = next(run for run in layout.runs if isinstance(run, ObservationRun)).record
    result = _run(model, "alm_edit", [layout])
    result.loss.backward()
    assert model.atoms_query_table.weight.grad is not None
    assert float(model.atoms_query_table.weight.grad.abs().sum()) > 0
    assert observation.values.grad is not None and float(observation.values.grad.abs().sum()) > 0


def test_each_backend_owns_its_own_query_table(install, monkeypatch):
    _, first, _ = _build(install, monkeypatch, "u2_native")
    _, second, _ = _build(install, monkeypatch, "nemotron_diffusion")
    assert first.atoms_query_table is not second.atoms_query_table
    assert first.atoms_query_table.backend == "u2_native"
    assert second.atoms_query_table.backend == "nemotron_diffusion"
    assert not torch.equal(first.atoms_query_table.weight, second.atoms_query_table.weight)
    _, other_vocab, _ = _build(install, monkeypatch, "u2_native", vocab=40)
    assert min(other_vocab.atoms_query_table.ids) >= 40
    assert min(first.atoms_query_table.ids) >= 32


def test_query_table_round_trips_through_the_model_state_dict(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    state = model.state_dict()
    keys = {key for key in state if key.startswith("atoms_query_table.")}
    assert keys == {
        "atoms_query_table.weight",
        "atoms_query_table.query_ids",
        "atoms_query_table.vocab_bound",
        "atoms_query_table.backend_index",
    }
    layouts = [_layout("alm_edit", 0, 11)]
    conditions = _decoder_conditions(model, toy, "crystal")
    _run(model, "alm_edit", layouts)

    _, fresh, fresh_toy = _build(install, monkeypatch, "u2_native")
    with torch.no_grad():
        fresh.atoms_query_table.weight.add_(1.0)
    fresh_conditions = _decoder_conditions(fresh, fresh_toy, "crystal")
    fresh.load_state_dict(state)
    assert torch.equal(fresh.atoms_query_table.weight, model.atoms_query_table.weight)
    _run(fresh, "alm_edit", layouts)
    assert torch.equal(conditions[0].hidden_states, fresh_conditions[0].hidden_states)

    _, wrong, _ = _build(install, monkeypatch, "nemotron_diffusion")
    with pytest.raises(RuntimeError, match="belongs to backend"):
        wrong.load_state_dict(state)


def test_model_without_a_crystal_decoder_has_no_table(install, monkeypatch):
    _, model, _ = _build(install, monkeypatch, "u2_native", decoders=("text", "time_series"))
    assert model.atoms_query_table is None
    assert not [key for key in model.state_dict() if "atoms_query" in key]
    _run(model, "scits_forecast", [_layout("scits_forecast", 0, 11)])
    assert model.atoms_query_table is None


def test_crystal_decoder_reads_the_models_query_ids(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "nemotron_diffusion")
    decoder = model.decoders["crystal"]
    assert isinstance(decoder, CrystalDecoder)
    assert list(decoder.readout.token_ids) == list(model.atoms_query_table.ids)


# -- legacy parity ----------------------------------------------------------------


def test_without_layouts_the_older_backend_route_is_unchanged(install, monkeypatch):
    """No layouts key: the merged-embeddings route runs (its own tests pin the values)."""
    _, model, toy = _build(install, monkeypatch, "u2_native", decoders=("text", "time_series"))
    inputs = {
        "text": torch.tensor([[5, 6, 7]]),
        "text_attention_mask": torch.ones(1, 3, dtype=torch.long),
        "time_series_history_mean": torch.zeros(1, 2),
        "time_series_history_scale": torch.ones(1, 2),
    }
    result = model.predict(inputs, requested_outputs=["time_series"])
    assert "time_series" in result.predictions
    kinds = [call[0] for call in model.execution_backend.calls]
    assert kinds == ["embed_tokens", "encode_context"]


def test_target_equal_to_the_input_rows_is_refused_before_the_backbone_runs(install, monkeypatch):
    _, model, toy = _build(install, monkeypatch, "u2_native")
    layouts = [_layout("scits_forecast", 0, 11)]
    table = model._build_atoms_query_table(register=False)
    backend = model.execution_backend
    rows = assemble_structured_context(layouts, embed_tokens=backend.embed_tokens, table=table)
    backend.calls.clear()
    with pytest.raises(ConditionLeakError, match="input rows"):
        model(
            _inputs("scits_forecast", layouts),
            requested_outputs=["time_series"],
            targets={"time_series": rows.embeds.detach().clone()},
            task_id="scits_forecast",
        )
    assert "encode_context" not in [call[0] for call in backend.calls]
