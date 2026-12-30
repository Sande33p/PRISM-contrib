"""M14 gate, items 1-7: the shared frontend, both adapter-built backends and the decoders.

Each test drives the real ``UnifiedTransformer`` constructors (shared frontend,
projectors, backend registration), the real ``observation_records`` and
``to_backend_observation`` path, the backend's own ``compile`` (the collator) and
``training_terms`` (the objective). Nothing is downloaded. Fixture coverage, named
plainly:

* the image, time-series and DNA encoders are the test-owned stand-ins of
  ``test_frontend_shared`` (the real ones load SigLIP2, Intern-S2 and the
  nucleotide model); the crystal path uses the real cached OrbV3 encoder;
* the U2 backend is the module-form toy of ``test_u2_native_contract`` (width 2048,
  real adapter, synthetic tokenizer); the Nemotron backend is the released
  architecture at width 64 (``nemotron_tiny``), run only when the pinned code
  folder is set (otherwise BLOCKED, or a failure under
  ``PRISM_REQUIRE_NEMOTRON_NATIVE=1``);
* expected values come from hand-built oracles (central differences, a hand-written
  AdamW step, independent re-encoding), never from the code under test.
"""

from __future__ import annotations

import copy
import sys
import types
from types import MappingProxyType

import pytest
import src.model as model_module
import torch
import torch.nn as nn
from src.backends import capabilities, factory
from src.backends.capabilities import describe_backend
from src.backends.contracts import BackendDescriptor
from src.backends.execution import Example, Turn
from src.config import ModelConfig
from src.frontend.observation import to_backend_observation
from src.frontend.shared import bindings_from_plan, projector_parameter_groups
from src.layout.plan import (
    bind_records,
)

from test_frontend_shared import _DNA, _SIZES, _Image, _Series, _Text
from test_u2_backend_adapter import toy_backend

pytestmark = pytest.mark.unit

BACKENDS = ("u2_native", "nemotron_diffusion")
# input kind -> (modality config name, raw-input builder key)
INPUTS = ("image", "time_series", "crystal", "dna")
RTOL = {"rtol": 1e-5, "atol": 1e-6}


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(model_module, "ImageEncoder", _Image)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _Series)
    monkeypatch.setattr(model_module, "DNAEncoder", _DNA)
    monkeypatch.setattr(model_module, "TextEncoder", _Text)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _real_backend(name, monkeypatch, tmp_path, dtype, **nemotron_options):
    """The real adapter backend over its toy weights: ``(backend, width, toy or None)``."""
    if name == "u2_native":
        toy = toy_backend(monkeypatch, dtype)
        return toy.backend, 2048, toy
    from src.backends import nemotron_adapter
    from src.backends.nemotron_options import NemotronOptions, SamplingOptions
    from tests.nemotron_text_fixture import fixture_codec
    from tests.nemotron_tiny import code_dir_or_skip, released_code_or_skip, tiny_model

    code = released_code_or_skip()
    options = NemotronOptions(
        code_dir=code_dir_or_skip(),
        precision="float32" if dtype == torch.float32 else "float64",
        sampling=SamplingOptions(block_length=4),
        max_sequence_rows=64,
        max_new_tokens=8,
        **nemotron_options,
    )
    backend = nemotron_adapter._create_backend_from_model(
        options,
        preset="nemotron_diffusion_14b",
        model=tiny_model(code, seed=0),
        codec=fixture_codec(tmp_path / "tokenizer"),
        device=None,
        dtype=None,
    )
    return backend, 64, None


@pytest.fixture
def make(monkeypatch, tmp_path):
    """``make(name, dtype=float32, **fields)``: the model over the real backend."""

    def _make(name, dtype=torch.float32, *, seed=5, **fields):
        backend, width, toy = _real_backend(name, monkeypatch, tmp_path, dtype)
        registry = dict(capabilities._BACKENDS)
        registry[name] = BackendDescriptor(name, capabilities=describe_backend(name).capabilities)
        monkeypatch.setattr(capabilities, "_BACKENDS", MappingProxyType(registry))
        options_name, adapter_name = factory.adapter_modules(name)
        options_module = types.ModuleType(options_name)
        options_module.parse_options = lambda mapping: dict(mapping)
        adapter_module = types.ModuleType(adapter_name)
        adapter_module.create_backend = lambda options, *, preset, device, dtype: backend
        monkeypatch.setitem(sys.modules, options_name, options_module)
        monkeypatch.setitem(sys.modules, adapter_name, adapter_module)
        values = dict(
            backend=name,
            backend_options={"root": "fixture-root"},
            backend_preset=backend.identity.preset,
            **_SIZES,
            modalities=["text", "image", "time_series", "crystal", "dna"],
        )
        values.update(fields)
        torch.manual_seed(seed)
        model = model_module.UnifiedTransformer(ModelConfig(**values))
        assert model.execution_backend is backend
        model.gate_toy = toy  # the U2 toy and its unbound oracle copy; None for Nemotron
        return model

    return _make


# Raw inputs of one sample (batch size one), the plan and the examples they become.

TEXT = {"u2_native": ("5 6", "7 8"), "nemotron_diffusion": ("see", "a red cup.")}
# kind -> (instance id, (slot key, batch row, ordinal)) of sample 0.
ORIGIN_OF = {
    "image": ("img-0", ("image", 0, 0)),
    "time_series": ("ts-0", ("time_series", 0, 0)),
    "crystal": ("xtal-0", ("crystal", 0, 0)),
    "dna": ("var-0", ("dna_variant", 0, 0)),
}


def raw_for(kinds, *, seed=101, dtype=torch.float32):
    """Raw frontend inputs for the named kinds only (one instance each)."""
    generator = torch.Generator().manual_seed(seed)
    raw = {}
    if "image" in kinds:
        raw["image"] = torch.randn(1, 3, 2, 2, generator=generator, dtype=dtype)
    if "time_series" in kinds:
        raw["time_series"] = torch.randn(1, 3, 2, generator=generator, dtype=dtype)
    if "crystal" in kinds:
        raw["crystal"] = [torch.randn(3, 256, generator=generator, dtype=dtype)]
    if "dna" in kinds:
        raw["dna"] = {"dna_variant": [torch.randint(0, 8, (1, 5), generator=generator)]}
    return raw


def plan_of(kinds):
    from test_frontend_shared import _plan

    origins = {0: [ORIGIN_OF[kind] for kind in kinds]}
    return _plan(origins), {(0, ORIGIN_OF[k][0]): ORIGIN_OF[k][1] for k in kinds}


def examples_of(name, model, raw, kinds, *, width):
    """Frontend records -> bound, converted observations -> one ``Example`` per call."""
    plan, mapping = plan_of(kinds)
    records = model.observation_records(raw, bindings_from_plan(plan, mapping))
    bound = bind_records(plan, records)
    observations = tuple(to_backend_observation(r, turn=0, input_width=width) for r in bound)
    prompt, answer = TEXT[name]
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return records, (Example("ex0", turns, observations),)


def train_loss(model, examples, seed=7):
    model.train()
    rng = torch.Generator().manual_seed(seed)
    _, loss = model({"_examples": list(examples), "_rng": rng})
    return loss


def expected_rows(model, raw, kind):
    """One instance encoded and projected by hand (the oracle), rows of sample 0."""
    with torch.no_grad():
        if kind == "image":
            return model.projectors["image"](model.encoders["image"](raw["image"]))[0]
        if kind == "time_series":
            return model.projectors["time_series"](
                model.encoders["time_series"](raw["time_series"])
            )[0]
        if kind == "crystal":
            return model.projectors["crystal"](raw["crystal"][0].unsqueeze(0))[0]
        ids = raw["dna"]["dna_variant"][0]
        return model.projectors["dna"](model.encoders["dna"](ids))[0]


def objective_of(backend, examples, seed=7):
    """The backend's own collator and objective on ready examples (no model around it)."""
    rng = torch.Generator().manual_seed(seed)
    batch = backend.compile(list(examples), mode="train", rng=rng)
    terms = tuple(backend.training_terms(batch, rng=rng))
    from src.backends.execution import combine_terms

    return combine_terms(terms)


def hand_examples(name, rows_by_kind, kinds):
    """Examples built from hand-computed rows, bypassing the frontend records."""
    from src.backends.execution import Observation

    prompt, answer = TEXT[name]
    observations = tuple(Observation(0, rows_by_kind[kind], ORIGIN_OF[kind][0]) for kind in kinds)
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return (Example("ex0", turns, observations),)


# Gate item 1: the real constructors, collator, encoder, projector, backend and objective.


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("name", BACKENDS)
def test_constructors_records_collator_and_objective_agree_with_a_by_hand_run(make, name, kind):
    from src.encoders.orb import CachedOrbV3Encoder
    from src.modules.projector import ModalityProjector

    model = make(name, freeze_encoders=False)
    backend = model.execution_backend
    width = backend.input_width
    key = "dna" if kind == "dna" else kind
    # Constructors: real projector class at the backend width, input width read from the encoder.
    projector = model.projectors[key]
    assert type(projector) is ModalityProjector
    assert (
        projector.fc1.in_features == {"image": 6, "time_series": 5, "crystal": 256, "dna": 4}[kind]
    )
    assert projector.fc2.out_features == width
    if kind == "crystal":
        assert type(model.encoders["crystal"]) is CachedOrbV3Encoder
    # Frontend: one record, every row valid, at the backend width, autograd intact.
    raw = raw_for((kind,))
    records, examples = examples_of(name, model, raw, (kind,), width=width)
    (record,) = records
    assert record.values.shape[1] == width and bool(record.valid.all())
    assert record.values.requires_grad
    by_hand = expected_rows(model, raw, kind)
    torch.testing.assert_close(record.values.detach(), by_hand, **RTOL)
    (observation,) = examples[0].observations
    assert torch.equal(observation.rows, record.values[record.valid])
    # Collator and objective: the model's loss is the backend's loss on the by-hand rows.
    loss = train_loss(model, examples)
    expected = objective_of(backend, hand_examples(name, {kind: by_hand}, (kind,)))
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss.detach(), expected.detach(), **RTOL)
    # The evidence matters: other rows give another loss.
    other = objective_of(backend, hand_examples(name, {kind: by_hand + 1.0}, (kind,)))
    assert not torch.allclose(loss.detach(), other.detach(), **RTOL)


# Gate item 2: gradients and one optimizer step, per pair.

LR, WEIGHT_DECAY, ADAM_EPS = 1e-3, 0.1, 1e-8


def first_adamw(value, gradient):
    """AdamW's first step written out: decoupled decay, then g / (|g| + eps)."""
    return value * (1 - LR * WEIGHT_DECAY) - LR * gradient / (gradient.abs() + ADAM_EPS)


def trainable_groups(model):
    """The trainer's grouping: one group per projector, plus the unfrozen encoders."""
    groups = projector_parameter_groups(model)
    encoders = [p for p in model.encoders.parameters() if p.requires_grad]
    return groups + ([{"name": "encoders", "params": encoders}] if encoders else [])


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("name", BACKENDS)
def test_one_step_trains_the_active_projector_and_encoder_and_nothing_else(make, name, kind):
    model = make(name, freeze_encoders=False)
    backend = model.execution_backend
    raw = raw_for((kind,))
    _, examples = examples_of(name, model, raw, (kind,), width=backend.input_width)
    groups = trainable_groups(model)
    listed = [id(p) for group in groups for p in group["params"]]
    assert len(listed) == len(set(listed))  # every shared parameter appears once
    backend_ids = {id(p) for p in backend.module.parameters()}
    assert not backend_ids & set(listed)
    assert all(not p.requires_grad for p in backend.module.parameters())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    loss = train_loss(model, examples)
    loss.backward()
    for n, p in model.named_parameters():
        prefix = n.split(".")[0]
        if prefix == "language_backend":
            assert p.grad is None, n
        elif n.startswith((f"projectors.{kind}.", f"encoders.{kind}.")):
            # A permitted unfrozen encoder receives gradients, like the projector.
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, n
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0, n
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    optimizer = torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY)
    optimizer.step()
    for n, p in model.named_parameters():
        if n in grads and float(grads[n].abs().sum()) > 0:
            torch.testing.assert_close(p.detach(), first_adamw(before[n], grads[n]), **RTOL)
            assert not torch.equal(p.detach(), before[n]), n
        else:
            assert torch.equal(p.detach(), before[n]), n  # inactive, frozen or backend weights


@pytest.mark.parametrize("name", BACKENDS)
def test_valid_evidence_moves_the_loss_and_padding_moves_nothing(make, name):
    model = make(name)
    backend = model.execution_backend
    width = backend.input_width

    def run(raw):
        _, examples = examples_of(name, model, raw, ("image",), width=width)
        with torch.no_grad():
            return train_loss(model, examples)

    # One bound image; the second image slot is padding (mask 0) and stays unbound.
    images = torch.randn(1, 2, 3, 2, 2, generator=torch.Generator().manual_seed(9))
    base = {"image": images, "image_mask": torch.tensor([[1, 0]])}
    reference = run(base)
    padded = images.clone()
    padded[0, 1] += 5.0
    assert torch.equal(run({"image": padded, "image_mask": base["image_mask"]}), reference)
    moved = images.clone()
    moved[0, 0] += 1.0  # valid evidence
    assert not torch.allclose(run({"image": moved, "image_mask": base["image_mask"]}), reference)


# Gate item 3: U2 v1 against v2, through the model's public training and generation entries.
# Fixture coverage: the module-form toy and synthetic AION features; the real checkpoint with
# real AION features is a separate required Aurora qualification.


def test_u2_v2_through_the_model_equals_v1_on_the_aion_control_rows(make, monkeypatch):
    from src.backends.u2_native import U2NativeForward, prepare_native_batch
    from src.backends.u2_observations import aion_control_observations
    from src.data.diffusion_batch import compile_text_batch
    from src.objectives.masked_categorical import masked_categorical_sums
    from src.training import u2_projector_engtest as engtest

    from test_u2_backend_adapter import (
        CASES,
        CONTRACT,
        GRAD_TOL,
        SYNTHETIC,
        compile_seeds,
        fake_bind,
        v1_answer,
        v1_codec,
    )
    from test_u2_native_contract import prefix, projector
    from test_u2_v1_equivalence import recorded_backbone

    model = make("u2_native", torch.float32)
    toy = model.gate_toy
    calls = recorded_backbone(monkeypatch)
    system, user, answer = CASES["tail-of-two"]
    pfx = prefix(0, 4, valid=[True, False, True, True], seed=6)
    head = projector()
    control = copy.deepcopy(head)
    # v2: the AION control rows (v1's biased FP32 map) enter as observations of one example.
    observations = aion_control_observations([pfx], control, SYNTHETIC)[0]
    turns = (Turn("system", system), Turn("user", user), Turn("assistant", answer, True))
    example = Example("ex0", turns, observations)
    loss = train_loss(model, [example], seed=13)
    assert len(calls) == 1
    # v1: the same text, seed, features and head through its own prefix path.
    (seed,) = compile_seeds(13, 1)
    codec = v1_codec(system, user)
    text = compile_text_batch(
        [engtest.denoise_sample(0, codec.prompt_ids, v1_answer(codec, answer))],
        contract=CONTRACT,
        seed=seed,
        block_size=3,
        max_positions=768,
    )
    forward = U2NativeForward(fake_bind(copy.deepcopy(toy.oracle)), SYNTHETIC)
    v1_pack = prepare_native_batch(text, {0: pfx}, SYNTHETIC)
    v1 = forward.forward(v1_pack, head)
    assert len(calls) == 2
    (v2_embeds, v2_positions, v2_mask), (v1_embeds, v1_positions, v1_mask) = calls
    assert torch.equal(v2_embeds, v1_embeds)  # projections, text embeddings and layout
    assert torch.equal(v2_positions, v1_positions)
    assert torch.equal(v2_mask, v1_mask)  # visibility
    batch = model.execution_backend.compile(
        [example], mode="train", rng=torch.Generator().manual_seed(13)
    )
    (pack,) = batch.payload.packs
    assert torch.equal(pack.target_rows, v1.rows)  # target rows
    sums = masked_categorical_sums(v1.logits, v1.labels, v1.weights)
    expected = sums.numerator / sums.effective_weight  # loss numerator and weight
    torch.testing.assert_close(loss.detach(), expected.detach(), **GRAD_TOL[torch.float32])
    loss.backward()
    expected.backward()
    for name, parameter in head.named_parameters():  # gradients into the same head
        twin = dict(control.named_parameters())[name]
        assert parameter.grad is not None and bool(parameter.grad.any()), name
        torch.testing.assert_close(twin.grad, parameter.grad, **GRAD_TOL[torch.float32])


def test_u2_v2_greedy_output_through_the_model_equals_v1(make):
    from src.backends.execution import Prompt
    from src.backends.u2_native import NativeRequestV1
    from src.backends.u2_observations import aion_control_observations

    from test_u2_backend_adapter import SYNTHETIC, v1_adapter, v1_request
    from test_u2_native_contract import prefix, projector

    model = make("u2_native", torch.float64)
    toy = model.gate_toy
    pfx = prefix(0, 4, valid=[True, False, True, True], seed=8)
    native = {"block_size": 3, "steps_per_block": 2}
    live = aion_control_observations([pfx], copy.deepcopy(projector()), SYNTHETIC)[0]
    with_rows = Prompt("with", (Turn("user", "5 6"),), live)
    without = Prompt("without", (Turn("user", "5 6"),), ())
    rng = torch.Generator().manual_seed(4)
    done = model.generate(
        {"_prompts": [with_rows, without], "_rng": rng}, max_new_tokens=5, native=native
    )
    request = v1_request(0, None, "5 6", 5, native)
    expected = v1_adapter(toy).generate(NativeRequestV1(request, pfx))
    assert done[0].token_ids == tuple(expected.output_ids)
    plain = v1_adapter(toy).generate(NativeRequestV1(request))
    assert done[1].token_ids == tuple(plain.output_ids)
    assert done[0].token_ids != done[1].token_ids  # positive control: the rows steer the output


# Gate item 4: input-gradient magnitude and direction against central differences.

EPS = 1e-2
CASES_4 = {
    # name -> (backend, dtype, Nemotron options, direction tolerance, magnitude tolerance).
    # FP32 central differences measured up to 1e-3 of |g| (cross entropy is FP32); U2's FP64 toy 4e-5.
    "u2": ("u2_native", torch.float64, {}, 2e-4, 1e-4),
    "nemotron-masked": ("nemotron_diffusion", torch.float32, {}, 5e-3, 5e-3),
    "nemotron-joint": (
        "nemotron_diffusion",
        torch.float32,
        {"policy": "nemotron_joint_sft"},
        5e-3,
        5e-3,
    ),
}
ANSWER_4 = {
    "u2_native": ("2 3", "4 5 6 7 8 9 10 11 12 13"),
    "nemotron_diffusion": ("see", "a red cup."),
}


def evidence_example(name, rows, example_id="ex0"):
    from src.backends.execution import Observation

    prompt, answer = ANSWER_4[name]
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return Example(example_id, turns, (Observation(0, rows, "image"),))


def unit_direction(like, seed):
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(like.shape, generator=generator, dtype=torch.float64).to(like.dtype)
    return direction / direction.norm()


def check_input_gradient(objective, base, *, direction_tol, magnitude_tol):
    """Assert ``objective``'s gradient at ``base`` matches central differences.

    ``objective(rows)`` is one fixed-noise loss. A routing switch between the step ends
    would make the two step sizes disagree, so that is refused too.
    """

    def slope(point, step):
        up, down = (objective(point + scale * step).detach() for scale in (EPS, -EPS))
        return float(up - down) / (2 * EPS)

    leaf = base.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(objective(leaf), leaf, allow_unused=True)
    assert gradient is not None, "no gradient reaches the observation rows"
    size = float(gradient.norm())
    assert size > 0, "the observation rows have a zero gradient"
    for seed in (1, 2, 3):
        step = unit_direction(base, seed)
        expected = slope(base, step)
        half = (
            float(objective(base + 0.5 * EPS * step).detach())
            - float(objective(base - 0.5 * EPS * step).detach())
        ) / EPS
        assert abs(expected - half) <= 10 * direction_tol * size, "a routing or kink crossing"
        assert abs(float(gradient.flatten() @ step.flatten()) - expected) <= direction_tol * size
    along = gradient / gradient.norm()
    assert abs(slope(base, along) - size) <= magnitude_tol * size


@pytest.mark.parametrize("case", tuple(CASES_4))
def test_input_gradients_of_each_adapter_match_central_differences(case, monkeypatch, tmp_path):
    name, dtype, options, direction_tol, magnitude_tol = CASES_4[case]
    backend, width, _ = _real_backend(name, monkeypatch, tmp_path, dtype, **options)
    base = 0.5 * torch.randn(
        3, width, generator=torch.Generator().manual_seed(11), dtype=torch.float64
    )
    base = base.to(dtype)

    def objective(rows):
        return objective_of(backend, [evidence_example(name, rows)], seed=7)

    check_input_gradient(objective, base, direction_tol=direction_tol, magnitude_tol=magnitude_tol)

    # The fixture detached after the projection must be caught.
    def detached(rows):
        return objective(rows.detach().requires_grad_(True))

    with pytest.raises(AssertionError, match="no gradient|zero gradient"):
        check_input_gradient(
            detached, base, direction_tol=direction_tol, magnitude_tol=magnitude_tol
        )


def test_partial_records_and_other_examples_add_no_gradient(make):
    """Inactive rows (a record's invalid rows) and another example's rows contribute nothing."""
    for name in BACKENDS:
        model = make(name, freeze_encoders=False)
        width = model.execution_backend.input_width
        # A series with two padded steps: one valid row, two invalid rows, in one record.
        raw = raw_for(("time_series",))
        raw["time_series"][0, 1:] = 0.0
        records, examples = examples_of(name, model, raw, ("time_series",), width=width)
        (record,) = records
        assert record.valid.tolist() == [True, False, False]
        record.values.retain_grad()
        train_loss(model, examples).backward()
        assert float(record.values.grad[0].abs().sum()) > 0
        assert float(record.values.grad[1:].abs().sum()) == 0


@pytest.mark.parametrize("name", BACKENDS)
def test_one_examples_rows_never_reach_another_examples_gradient(name, monkeypatch, tmp_path):
    dtype = torch.float64 if name == "u2_native" else torch.float32
    backend, width, _ = _real_backend(name, monkeypatch, tmp_path, dtype)
    generator = torch.Generator().manual_seed(5)
    first = torch.randn(3, width, generator=generator, dtype=torch.float64).to(dtype)
    second = torch.randn(2, width, generator=generator, dtype=torch.float64).to(dtype)

    def gradient_of_first(other):
        leaf = first.clone().requires_grad_(True)
        examples = [evidence_example(name, leaf, "a"), evidence_example(name, other, "b")]
        (g,) = torch.autograd.grad(objective_of(backend, examples, seed=7), leaf)
        return g

    base = gradient_of_first(second)
    assert float(base.abs().sum()) > 0
    # The corruption draws and the normalizer do not read the rows, so only leakage could
    # change the first example's gradient when the second example's rows change.
    assert torch.equal(gradient_of_first(second + 3.0), base)


# Gate item 5: all eight pairs through a single-observation prefix (items 1 and 2 above, per
# pair), plus the two combined prompts, per-modality groups and a one-projector-frozen update.

COMBINED = {"image+time_series": ("image", "time_series"), "image+crystal": ("image", "crystal")}


def capture_projector_inputs(model):
    """Record each projector's input (the raw frontend output) per call."""
    seen = {}
    handles = []
    for key, projector in model.projectors.items():
        seen[key] = []
        handles.append(
            projector.register_forward_pre_hook(
                lambda _m, args, key=key: seen[key].append(args[0].detach().clone())
            )
        )
    return seen, handles


@pytest.mark.parametrize("combo", tuple(COMBINED))
@pytest.mark.parametrize("name", BACKENDS)
def test_combined_prompts_match_a_by_hand_run_and_update_per_modality(make, name, combo):
    kinds = COMBINED[combo]
    model = make(name, freeze_encoders=False)
    backend = model.execution_backend
    width = backend.input_width
    raw = raw_for(kinds)
    seen, handles = capture_projector_inputs(model)
    records, examples = examples_of(name, model, raw, kinds, width=width)
    for handle in handles:
        handle.remove()
    # Slot order: the records follow the plan, one per instance.
    assert [r.instance_id for r in records] == [ORIGIN_OF[k][0] for k in kinds]
    by_hand = {k: expected_rows(model, raw, k) for k in kinds}
    for record, kind in zip(records, kinds, strict=True):
        torch.testing.assert_close(record.values.detach(), by_hand[kind], **RTOL)
    # The raw frontend output entering each projector is the encoder's output on the raw input.
    with torch.no_grad():
        torch.testing.assert_close(seen["image"][0], model.encoders["image"](raw["image"]), **RTOL)
        if "time_series" in kinds:
            torch.testing.assert_close(
                seen["time_series"][0], model.encoders["time_series"](raw["time_series"]), **RTOL
            )
        else:
            torch.testing.assert_close(seen["crystal"][0], raw["crystal"][0].unsqueeze(0), **RTOL)
    loss = train_loss(model, examples)
    expected = objective_of(backend, hand_examples(name, by_hand, kinds))
    torch.testing.assert_close(loss.detach(), expected.detach(), **RTOL)
    # One projector frozen, the other trains: the frozen one has no group; inactive ones stay put.
    frozen, active = kinds
    model.projectors[frozen].requires_grad_(False)
    groups = projector_parameter_groups(model)
    assert [g["name"] for g in groups] == [
        k for k in ("image", "time_series", "crystal", "dna") if k != frozen
    ]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    train_loss(model, examples).backward()
    torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY).step()
    for n, p in model.named_parameters():
        changed = not torch.equal(p.detach(), before[n])
        assert changed is n.startswith(f"projectors.{active}."), n


def test_both_backends_see_the_same_raw_frontend_output(make):
    """Same encoder weights, same raw input: the pre-projection tensors match across backends."""
    outputs = {}
    encoder_state = None
    for name in BACKENDS:
        model = make(name, freeze_encoders=False)
        if encoder_state is None:
            encoder_state = copy.deepcopy(model.encoders.state_dict())
        model.encoders.load_state_dict(encoder_state)
        seen, handles = capture_projector_inputs(model)
        raw = raw_for(INPUTS)
        examples_of(name, model, raw, INPUTS, width=model.execution_backend.input_width)
        for handle in handles:
            handle.remove()
        outputs[name] = {key: values[0] for key, values in seen.items() if values}
    u2, nemotron = (outputs[name] for name in BACKENDS)
    assert set(u2) == set(nemotron) == {"image", "time_series", "crystal", "dna"}
    for key in u2:
        assert torch.equal(u2[key], nemotron[key]), key


# Gate item 6: Matrix C. The six cases against PR #21's decoder block (``_PR21Decoders``, a
# verbatim copy of the pinned inline block) with a fixed DecoderCondition, identical weights
# and dimensions. Fixture coverage: the crystal route runs the real CrystalDecoder and
# MatterGenBackend around the matrix file's tiny fake CSP core (MatterGen is not installed
# here), so real CSP training and sampling are not qualified by this item.

from test_decoder_matrix import (  # noqa: E402
    BRIDGE,
    DECODER_CLASSES,
    LOCKED,
    REAL_WIDTHS,
    SMALL_WIDTHS,
    _build_head,
    _check_crystal,
    _check_dna,
    _check_forecast,
    _condition,
    _crystal_backend,
    _decoder_config,
    _FakeCSPCore,
    _real_identity,
    _route_loss,
    _small_identity,
)
from test_decoder_matrix import (  # noqa: E402
    CASES as MATRIX_CASES,
)

matrix_c = pytest.mark.parametrize(
    "case", MATRIX_CASES, ids=[f"{backend}-{task}" for backend, _, task, _ in MATRIX_CASES]
)


def pr21_head(case, identity, *, backend=None):
    """The pinned PR #21 decoder block's head for the case's decoder, at the identity's width."""
    from tests import test_model_decoder_factory as pr21

    decoder = case[3]
    options = _decoder_config(decoder, identity)
    if backend is not None:
        options = {**options, "backend": backend}
    config = ModelConfig(
        modalities=["text"],
        d_text=4,
        d_model=identity.hidden_size,
        num_heads=1,
        num_layers=1,
        num_experts=1,
        vocab_size=32,
        output_decoders=["text", decoder],
        decoder_configs={decoder: options},
    )
    torch.manual_seed(1234)
    return pr21._PR21Decoders(config, identity.hidden_size).decoders[decoder]


def prediction_of(decoder, head, condition):
    """The route's prediction entry, in original units."""
    if decoder == "crystal":
        return head.forward_condition(condition)[0]  # the conditioning rows handed to MatterGen
    return head.generate_condition(condition)


@matrix_c
def test_matrix_c_decoders_equal_pr21_with_identical_weights_on_a_fixed_condition(case):
    backend_name, _, _, decoder = case
    identity = _small_identity(backend_name)
    width = identity.hidden_size
    ours = _build_head(case, identity)
    injected = _crystal_backend(width, _FakeCSPCore(width)) if decoder == "crystal" else None
    reference = pr21_head(case, identity, backend=injected)
    assert type(ours) is type(reference) is DECODER_CLASSES[decoder]
    # Identical compatible weights: same keys, shapes and dtypes; the reference's values load.
    assert list(ours.state_dict()) == list(reference.state_dict())
    ours.load_state_dict(reference.state_dict())
    for key, tensor in reference.state_dict().items():
        assert torch.equal(ours.state_dict()[key], tensor), key
    assert {n: p.requires_grad for n, p in ours.named_parameters()} == {
        n: p.requires_grad for n, p in reference.named_parameters()
    }
    condition = _condition(decoder, identity, seed=width)
    # Prediction units and selected rows.
    if decoder == "crystal":
        mine = prediction_of(decoder, ours, condition)
        theirs = prediction_of(decoder, reference, condition)
        torch.testing.assert_close(mine, theirs, rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            prediction_of(decoder, ours, condition),
            prediction_of(decoder, reference, condition),
            rtol=0,
            atol=0,
        )
    # Forward values, loss and gradients under one fixed target.
    losses, grads = [], []
    for head in (ours, reference):
        head.zero_grad(set_to_none=True)
        loss = _route_loss(decoder, head, condition)
        loss.backward()
        losses.append(loss.detach())
        grads.append({n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None})
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    assert list(grads[0]) == list(grads[1]) and grads[0]
    for key in grads[0]:
        torch.testing.assert_close(grads[0][key], grads[1][key], rtol=0, atol=0)
    # Independent oracles on both heads (pinball, pooling and gather written out in the matrix file).
    for head in (ours, reference):
        head.zero_grad(set_to_none=True)
        check = {"time_series": _check_forecast, "dna_expression": _check_dna}.get(
            decoder, _check_crystal
        )
        check(head, condition)


@matrix_c
def test_matrix_c_decoders_equal_pr21_at_the_real_width_on_the_meta_device(case):
    from src.decoders.factory import build_decoders

    from test_decoder_matrix import _plan

    backend_name, _, _, decoder = case
    identity = _real_identity(backend_name)
    assert identity.hidden_size == REAL_WIDTHS[backend_name]
    with torch.device("meta"):
        ours = build_decoders(_plan(case, identity))[decoder]
        reference = pr21_head(case, identity)
    assert type(ours) is type(reference)
    shapes = lambda head: {  # noqa: E731
        key: (tuple(t.shape), t.dtype)
        for key, t in {**dict(head.named_parameters()), **dict(head.named_buffers())}.items()
    }
    assert shapes(ours) == shapes(reference) and shapes(ours)
    if hasattr(reference, "conditioning_contract"):
        assert ours.conditioning_contract() == reference.conditioning_contract()
    if decoder == "crystal":
        for field in (*BRIDGE, *LOCKED, "conditioning_dim", "source_len"):
            assert getattr(ours.backend, field) == getattr(reference.backend, field), field
        assert ours.readout.token_ids == reference.readout.token_ids
    assert SMALL_WIDTHS[backend_name] != identity.hidden_size


# Gate item 7: decoder-only gradients, independent of any text loss.

DEC_WIDTH = 16
DEC_CONTEXT = 6
DEC_ATOMS = (100, 101)
DEC_LEN = 12


class _BridgeCore(nn.Module):
    """A fake CSP core that keeps the real producer-consumer bridge where MatterGen keeps it.

    The bridge sits under ``model.property_embeddings_adapt`` (a trainable prefix) and the
    pretrained core under ``model.core`` (frozen by the backend's policy). ``sample`` records
    each request and returns one string per draw that carries its own conditioning checksum.
    """

    def __init__(self, backend_settings: dict) -> None:
        super().__init__()
        from src.connectors.alm_bridge import AtomsMapperProducerConsumer

        self.model = nn.Module()
        self.model.core = nn.Linear(DEC_WIDTH, 1)
        self.model.gemnet = nn.Module()
        self.model.gemnet.cond_adapt_layers = nn.ModuleList([nn.Linear(DEC_WIDTH, 1)])
        slot = nn.Module()
        slot.conditional_embedding_module = AtomsMapperProducerConsumer(
            hidden_dim=DEC_WIDTH,
            out_dim=DEC_WIDTH,
            num_queries=3,
            depth=1,
            n_heads=4,
            source_len=DEC_CONTEXT + len(DEC_ATOMS),
            n_context=DEC_CONTEXT,
            out_proj_init_std=backend_settings["bridge_out_proj_init_std"],
        )
        self.model.property_embeddings_adapt = nn.ModuleDict({"alm_embedding": slot})
        self.requests: list[torch.Tensor] = []

    @property
    def bridge(self):
        return self.model.property_embeddings_adapt["alm_embedding"].conditional_embedding_module

    def calc_loss(self, batch: dict, **kwargs):
        queries = self.bridge(batch["alm_embedding"])
        score = self.model.core(queries) + self.model.gemnet.cond_adapt_layers[0](queries)
        loss = (score.squeeze(-1).mean(dim=1) - batch["energy"]).square().mean()
        return loss, {"loss": loss.detach()}

    def sample(self, conditioning: torch.Tensor, *, num_samples: int, **kwargs) -> list[str]:
        self.requests.append(conditioning.clone())
        return [
            f"row{row}draw{draw}sum{float(conditioning[row].sum()):.6f}"
            for row in range(len(conditioning))
            for draw in range(num_samples)
        ]


class _DecoderChain(nn.Module):
    """A real projector, frozen language layer, real crystal decoder and an inactive head."""

    def __init__(self, seed: int = 3) -> None:
        super().__init__()
        from src.decoders.crystal import CrystalDecoder
        from src.decoders.mattergen_backend import MatterGenBackend
        from src.modules.projector import ModalityProjector

        torch.manual_seed(seed)
        self.projector = ModalityProjector(5, DEC_WIDTH)
        self.language = nn.Linear(DEC_WIDTH, DEC_WIDTH)
        self.language.requires_grad_(False)
        self.inactive_head = nn.Linear(DEC_WIDTH, 7)
        probe = MatterGenBackend(
            conditioning_dim=DEC_WIDTH, context_tokens=DEC_CONTEXT, num_atom_tokens=len(DEC_ATOMS)
        )
        core = _BridgeCore({"bridge_out_proj_init_std": probe.bridge_out_proj_init_std})
        self.decoder = CrystalDecoder(
            DEC_WIDTH,
            backend=MatterGenBackend(
                conditioning_dim=DEC_WIDTH,
                context_tokens=DEC_CONTEXT,
                num_atom_tokens=len(DEC_ATOMS),
                diffusion_module=core,
            ),
            readout={
                "positions": "token_ids",
                "token_ids": list(DEC_ATOMS),
                "context_tokens": DEC_CONTEXT,
            },
        )

    @property
    def core(self) -> _BridgeCore:
        return self.decoder.backend.diffusion_module

    def condition(self, features: torch.Tensor):
        from src.decoders.types import DecoderCondition

        ids = torch.zeros(len(features), DEC_LEN, dtype=torch.long)
        mask = torch.zeros(len(features), DEC_LEN, dtype=torch.long)
        ids[0, 2:8] = torch.arange(20, 26)
        ids[0, 8:10] = torch.tensor(DEC_ATOMS)
        mask[0, 2:10] = 1
        ids[1, 3:9] = torch.arange(30, 36)
        ids[1, 9:11] = torch.tensor(DEC_ATOMS)
        mask[1, 3:11] = 1
        hidden = self.language(self.projector(features))
        return DecoderCondition(hidden_states=hidden, attention_mask=mask, token_ids=ids)

    def loss(self, features: torch.Tensor) -> torch.Tensor:
        targets = {"energy": torch.tensor([1.0, -0.5])}
        return self.decoder.forward_condition(self.condition(features), targets=targets)[1]


def decoder_features(seed: int = 9) -> torch.Tensor:
    return torch.randn(2, DEC_LEN, 5, generator=torch.Generator().manual_seed(seed))


def grad_or_zero(parameter: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(parameter) if parameter.grad is None else parameter.grad


def test_zero_initialised_output_projection_updates_first_and_then_passes_gradient_upstream():
    chain = _DecoderChain()
    features = decoder_features()
    bridge = chain.core.bridge
    # The production setting, not an override: the output projection starts at exactly zero.
    assert chain.decoder.backend.bridge_out_proj_init_std == 0.0
    assert bridge.out_proj_init_std == 0.0
    assert not bridge.out_proj.weight.any() and not bridge.out_proj.bias.any()

    chain.loss(features).backward()
    # Step 0: only the output projection (and the bias, and the adapters past it) get a gradient.
    assert bridge.out_proj.weight.grad.abs().sum() > 0
    assert bridge.out_proj.bias.grad.abs().sum() > 0
    upstream = {
        "query_emb": bridge.query_emb,
        "in_proj": bridge.in_proj.weight,
        "final_ln": bridge.final_ln.weight,
        "blocks": next(bridge.blocks.parameters()),
        "projector": chain.projector.fc1.weight,
    }
    for label, parameter in upstream.items():
        assert not grad_or_zero(parameter).any(), label

    # First update, written out by hand for every trainable parameter.
    owned = [p for p in chain.parameters() if p.requires_grad]
    # A parameter with no gradient at all (the inactive head) is skipped by the optimizer.
    expected = {
        id(p): p.detach().clone() if p.grad is None else first_adamw(p.detach(), p.grad)
        for p in owned
    }
    optimizer = torch.optim.AdamW(owned, lr=LR, weight_decay=WEIGHT_DECAY, eps=ADAM_EPS)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for p in owned:
        torch.testing.assert_close(p.detach(), expected[id(p)], **RTOL)
    assert bridge.out_proj.weight.abs().max() > 0  # the projection has left zero

    # Warm-up done: the same decoder-only loss now reaches queries and the upstream projector.
    chain.loss(features).backward()
    for label, parameter in upstream.items():
        assert grad_or_zero(parameter).abs().sum() > 0, label
    # And the reached gradients are the right ones: central differences on both.
    for label, parameter in (
        ("query_emb", bridge.query_emb),
        ("projector", chain.projector.fc1.weight),
    ):
        analytic = parameter.grad.clone()
        flat = analytic.flatten()
        for index in flat.abs().topk(3).indices.tolist():
            with torch.no_grad():
                parameter.view(-1)[index] += EPS
                up = chain.loss(features).item()
                parameter.view(-1)[index] -= 2 * EPS
                down = chain.loss(features).item()
                parameter.view(-1)[index] += EPS
            numeric = (up - down) / (2 * EPS)
            assert abs(numeric - flat[index].item()) <= 5e-3 * max(1.0, abs(numeric)), (
                label,
                index,
            )


def test_decoder_only_step_touches_exactly_the_owned_parameters():
    chain = _DecoderChain()
    features = decoder_features()
    backend = chain.decoder.backend
    prefix = "decoder.backend._diffusion_module.model."
    trainable = {n for n, p in chain.named_parameters() if p.requires_grad}
    # What the decoder may move: the projector, the bridge and the core's conditioning adapters.
    movable = {
        n
        for n in trainable
        if n.startswith(
            (
                "projector.",
                prefix + "property_embeddings_adapt.",
                prefix + "gemnet.cond_adapt_layers.",
            )
        )
    }
    # The inactive head is trainable and in the optimizer, as a trainer would hold it.
    assert trainable - movable == {"inactive_head.weight", "inactive_head.bias"}
    frozen = {n for n, p in chain.named_parameters() if not p.requires_grad}
    assert {n for n in frozen if n.startswith("language.")} == {"language.weight", "language.bias"}
    assert prefix + "core.weight" in frozen and prefix + "core.bias" in frozen
    assert backend.train_diffusion is False
    optimizer = torch.optim.AdamW([p for p in chain.parameters() if p.requires_grad], lr=LR)
    before = {n: p.detach().clone() for n, p in chain.named_parameters()}

    chain.loss(features).backward()
    for n, p in chain.named_parameters():
        if n not in movable:
            assert p.grad is None, n  # frozen language and core, and the inactive head
    # The loss reaches the decoder's own weights (the bridge output is zero at step 0).
    assert chain.core.bridge.out_proj.weight.grad.abs().sum() > 0
    optimizer.step()
    for n, p in chain.named_parameters():
        if n not in movable:
            assert torch.equal(p.detach(), before[n]), n
    moved = {n for n, p in chain.named_parameters() if not torch.equal(p.detach(), before[n])}
    assert moved and moved <= movable


def test_same_composition_prompts_each_sample_from_their_own_context_with_no_cache_leak():
    chain = _DecoderChain()
    chain.decoder.eval()
    features = decoder_features(seed=11)
    condition = chain.condition(features)
    core = chain.core
    from src.decoders.types import DecoderCondition

    def row(index: int) -> DecoderCondition:
        return DecoderCondition(
            hidden_states=condition.hidden_states[index : index + 1],
            attention_mask=condition.attention_mask[index : index + 1],
            token_ids=condition.token_ids[index : index + 1],
        )

    # The by-hand conditioning each prompt must reach the core with.
    wanted = [chain.decoder.forward_condition(row(i))[0].detach() for i in range(2)]
    assert not torch.equal(wanted[0], wanted[1])  # same composition, different contexts

    with torch.no_grad():
        alone_a = chain.decoder.generate_condition(row(0), num_samples=2)
        alone_b = chain.decoder.generate_condition(row(1), num_samples=2)
        alone_a_again = chain.decoder.generate_condition(row(0), num_samples=2)
        both = chain.decoder.generate_condition(condition, num_samples=2)
    requests = core.requests
    assert len(requests) == 4
    torch.testing.assert_close(requests[0], wanted[0])
    torch.testing.assert_close(requests[1], wanted[1])
    torch.testing.assert_close(requests[2], wanted[0])  # B in between did not leak into A
    torch.testing.assert_close(requests[3], torch.cat(wanted))
    assert alone_a == alone_a_again and alone_a != alone_b
    # Each draw carries a checksum of the context it came from: the batched call equals the two single calls.
    assert [s.split("sum")[1] for s in both[:2]] == [s.split("sum")[1] for s in alone_a]
    assert [s.split("sum")[1] for s in both[2:]] == [s.split("sum")[1] for s in alone_b]
    assert [s.split("draw")[0] for s in both] == ["row0", "row0", "row1", "row1"]
