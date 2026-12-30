"""U2 v1 and v2 agree on a small controlled fixture (gate item 3).

Fixture coverage only. The model is the module-form CPU toy of
``test_u2_native_contract``, bound through the production ``U2NativeForward``,
and the AION input is synthetic ``[P, 768]`` features with v1 provenance. Both
paths get the same features, toy weights, positions, corruption seed,
precision and sampling settings. v1 runs its own prefix path
(``prepare_native_batch`` with ``U2NativeForward.forward``, and
``U2NativeAdapter.generate``). v2 maps the same prefixes through
``aion_control_observations`` (v1's biased FP32 AION mapping, kept only as a
compatibility control) and runs the observation path (``prepare_pack`` with
``observation_logits``, and ``run_prompt``). Expected values are v1's own
outputs and the module-form oracle.

Pending qualification: the same comparison against the released U2 checkpoint
with real AION features is a separate required qualification on Aurora. Those
assets are not available here, so this module has no test for it.
"""

import copy
import dataclasses

import pytest
import torch
from src.backends import u2_native
from src.backends.execution import Observation
from src.backends.u2_native import (
    NativeBatchV1,
    NativeLogitsV1,
    NativeRequestV1,
    U2NativeAdapter,
    native_objective,
    prepare_native_batch,
)
from src.backends.u2_observations import (
    ObservationLogits,
    aion_control_observations,
    check_example_observations,
    check_prompt_observations,
    observation_logits,
    pack_logits,
    prepare_pack,
    run_prompt,
)
from src.backends.u2_reference import U2ReferenceAdapter
from src.data.diffusion_batch_v2 import ObservationBatch, insert_observations
from src.objectives.masked_categorical import (
    GLOBAL_POLICY,
    REFERENCE_POLICY,
    masked_categorical_sums,
    reduce_masked_categorical,
)
from torch import nn

from test_u2_native_contract import (
    ADAPTER_CASES,
    DTYPES,
    EOA,
    FEATURES,
    PAD,
    SYNTHETIC,
    adapter_and_oracle,
    bind,
    build_toy,
    native,
    oracle_logits,
    prefix,
    projector,
    sample,
    text_pack,
    text_request,
)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def training_text():
    return text_pack(sample(0), sample(1, context=(3,), answer=(8, 9, 10, 11, EOA)), pad=2)


PREFIX_SETS = {
    "both samples": lambda: {
        0: prefix(0, 3, valid=[True, False, True], seed=4),
        1: prefix(1, 2, seed=5),
    },
    "first only": lambda: {0: prefix(0, 4, valid=[True, True, False, True], seed=6)},
    "second only": lambda: {1: prefix(1, 1, seed=7)},
}


def recorded_backbone(monkeypatch):
    """Record the embeddings, positions and mask of every functional backbone call."""
    calls = []
    real = u2_native._run_backbone

    def record(plan, embeds, positions, mask, observe=None):
        calls.append((embeds.detach().clone(), positions.clone(), mask.clone()))
        return real(plan, embeds, positions, mask, observe)

    monkeypatch.setattr(u2_native, "_run_backbone", record)
    return calls


def oracle_embeds_v2(oracle, batch):
    """Text rows from the oracle's word embeddings; observation rows as given."""
    with torch.no_grad():
        ids = torch.where(batch.observation_mask, PAD, batch.input_ids)
        embeds = oracle.model.word_embeddings(ids)
        rows = torch.cat([item.rows for item in batch.observations])
        embeds[batch.observation_rows] = rows.to(embeds.dtype)
    return embeds[None]


def sums_and_loss(output, policy):
    sums = masked_categorical_sums(output.logits, output.labels, output.weights)
    return sums, reduce_masked_categorical([[sums]], policy=policy).loss


# Training: the same pack through both paths.


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("case", tuple(PREFIX_SETS))
def test_v2_training_forward_equals_v1_on_aion_control_rows(case, dtype, monkeypatch):
    forward, oracle = native(dtype)
    text = training_text()
    prefixes = PREFIX_SETS[case]()
    head = projector()
    control = copy.deepcopy(head)
    calls = recorded_backbone(monkeypatch)
    v1_pack = prepare_native_batch(text, prefixes, SYNTHETIC)
    v1 = forward.forward(v1_pack, head)
    observations = aion_control_observations(
        [prefixes[key] for key in sorted(prefixes)], control, SYNTHETIC
    )
    assert set(observations) == set(prefixes)
    v2_pack = prepare_pack(text, observations, SYNTHETIC)
    assert type(v2_pack) is ObservationBatch
    v2 = observation_logits(forward, v2_pack)
    assert type(v2) is ObservationLogits and len(calls) == 2

    # Projections: v1's FP32 map of the admitted rows, cast once to the model dtype.
    valid = torch.cat([prefixes[key].features[prefixes[key].valid] for key in sorted(prefixes)])
    with torch.no_grad():
        projected = head(valid).to(dtype)
    (v1_embeds, v1_positions, v1_mask), (v2_embeds, v2_positions, v2_mask) = calls
    assert torch.equal(v1_embeds[0, v1_pack.prefix_rows], projected)
    assert torch.equal(v2_embeds[0, v2_pack.observation_rows], projected)
    assert torch.equal(v2_embeds, v1_embeds)
    # Positions and visibility.
    assert torch.equal(v2_pack.position_ids, v1_pack.position_ids)
    assert torch.equal(v2_positions, v1_positions)
    assert torch.equal(v2_pack.allowed, v1_pack.allowed)
    assert torch.equal(v2_mask, v1_mask)
    # Target rows, labels and weights; logits.
    assert torch.equal(v2.rows, v1.rows) and torch.equal(v2_pack.target_rows, v1.rows)
    assert torch.equal(v2.labels, v1.labels) and torch.equal(v2.weights, v1.weights)
    assert v2.logits.dtype == v1.logits.dtype == dtype
    assert torch.equal(v2.logits, v1.logits)
    expected = oracle_logits(oracle, v2_pack, dtype, oracle_embeds_v2(oracle, v2_pack))
    assert torch.equal(v2.logits.detach(), expected)  # the module-form oracle, as for v1
    # Loss numerator and effective weight, and the reduced objective.
    v1_sums, v1_loss = sums_and_loss(v1, REFERENCE_POLICY)
    v2_sums, v2_loss = sums_and_loss(v2, REFERENCE_POLICY)
    assert torch.equal(v2_sums.numerator, v1_sums.numerator)
    assert torch.equal(v2_sums.effective_weight, v1_sums.effective_weight)
    assert v2_sums.supervised_tokens == v1_sums.supervised_tokens > 0
    assert torch.equal(v1_loss, native_objective(v1, policy=REFERENCE_POLICY).loss)
    assert torch.equal(v2_loss, v1_loss)
    # Gradients: the same projector receives the same gradients.
    v1_loss.backward()
    v2_loss.backward()
    for name, parameter in head.named_parameters():
        twin = dict(control.named_parameters())[name]
        assert parameter.grad is not None and bool(parameter.grad.any()), name
        assert torch.equal(twin.grad, parameter.grad), name
    forward.verify_frozen(full=True)


def test_global_policy_and_router_selections_agree(monkeypatch):
    forward, _ = native(torch.float64, num_hidden_layers=3)
    text = training_text()
    prefixes = PREFIX_SETS["both samples"]()
    head = projector()
    control = copy.deepcopy(head)
    v1 = forward.forward(
        prepare_native_batch(text, prefixes, SYNTHETIC), head, observe_routing=True
    )
    observations = aion_control_observations([prefixes[0], prefixes[1]], control, SYNTHETIC)
    v2 = pack_logits(
        forward, prepare_pack(text, observations, SYNTHETIC), head, observe_routing=True
    )
    assert type(v2) is ObservationLogits and len(v1.router_selections) == 2
    for first, second in zip(v1.router_selections, v2.router_selections, strict=True):
        assert torch.equal(first, second)
    v1_loss = native_objective(v1, policy=GLOBAL_POLICY).loss
    _, v2_loss = sums_and_loss(v2, GLOBAL_POLICY)
    assert torch.equal(v2_loss, v1_loss)
    v1_loss.backward()
    v2_loss.backward()
    assert torch.equal(control.linear.weight.grad, head.linear.weight.grad)
    assert torch.equal(control.linear.bias.grad, head.linear.bias.grad)


@pytest.mark.parametrize("given", ({}, {0: ()}, {0: [], 1: ()}), ids=("none", "one", "both"))
def test_without_observation_rows_the_pack_and_forward_are_v1s(given):
    forward, _ = native(torch.float32)
    text = training_text()
    expected = prepare_native_batch(text, {}, SYNTHETIC)
    pack = prepare_pack(text, given, SYNTHETIC)
    assert type(pack) is NativeBatchV1 and pack.digest == expected.digest
    head = projector()
    output = pack_logits(forward, pack, head)
    reference = forward.forward(expected, projector())
    assert type(output) is NativeLogitsV1
    assert torch.equal(output.logits, reference.logits) and torch.equal(output.rows, reference.rows)
    with pytest.raises(ValueError, match="prefix for a sample that is not in the batch"):
        prepare_pack(text, {7: ()}, SYNTHETIC)
    with pytest.raises(ValueError, match="observations for sample 0 must be a tuple or list"):
        prepare_pack(text, {0: None}, SYNTHETIC)
    with pytest.raises(ValueError, match="must be a mapping"):
        prepare_pack(text, [(0, ())], SYNTHETIC)


def test_a_v2_pack_gets_v1s_full_text_revalidation():
    text = training_text()
    rows = Observation(0, torch.zeros((1, 2048)), "spectrum")
    labels = text.labels.clone()
    labels[int((text.labels != -100).nonzero()[0])] = 9  # a label that is not the clean token
    broken = dataclasses.replace(text, labels=labels)
    with pytest.raises(ValueError) as v1_error:
        prepare_native_batch(broken, {}, SYNTHETIC)
    with pytest.raises(ValueError) as v2_error:
        prepare_pack(broken, {0: (rows,)}, SYNTHETIC)
    assert str(v2_error.value) == str(v1_error.value)
    with pytest.raises(ValueError, match="config must be a NativeConfigV1"):
        prepare_pack(text, {0: (rows,)}, object())
    with torch.inference_mode(), pytest.raises(ValueError, match="outside inference mode"):
        prepare_pack(text, {0: (rows,)}, SYNTHETIC)
    long_rows = Observation(0, torch.zeros((768 - text.input_ids.shape[0] + 1, 2048)), "s")
    with pytest.raises(ValueError, match="exceeds max_positions=768"):
        prepare_pack(text, {0: (long_rows,)}, SYNTHETIC)


# The AION control is v1's mapping, with v1's refusals.


def nonfinite_prefix():
    item = prefix(0, 3, seed=4)
    item.features[1, 5] = torch.nan
    return item


def nonfinite_invalid_row():
    item = prefix(0, 3, valid=[True, False, True], seed=4)
    item.features[1, 5] = torch.nan  # an invalid row: v1 never reads it
    return item


AION_REFUSALS = {
    "an unadmitted modality": lambda: prefix(0, 2, modality="image"),
    "no valid rows": lambda: prefix(0, 2, valid=[False, False]),
    "a non-finite valid row": nonfinite_prefix,
    "too many physical rows": lambda: prefix(0, 274),
    "a wrong feature width": lambda: u2_native.ContinuousPrefixV1(
        0, torch.zeros((2, 767)), torch.ones(2, dtype=torch.bool), prefix(0, 1).provenance
    ),
}


@pytest.mark.parametrize("case", tuple(AION_REFUSALS))
def test_the_aion_control_refuses_what_v1_refuses(case):
    bad = AION_REFUSALS[case]()
    with pytest.raises(ValueError) as v1_error:
        prepare_native_batch(training_text(), {0: bad}, SYNTHETIC)
    with pytest.raises(ValueError) as v2_error:
        aion_control_observations([bad], projector(), SYNTHETIC)
    assert str(v2_error.value) == str(v1_error.value)


def test_the_aion_control_keeps_v1s_projector_admission_and_ignores_invalid_rows():
    forward, _ = native(torch.float64)
    text = training_text()
    good = prefix(0, 2, seed=4)
    pack = prepare_native_batch(text, {0: good}, SYNTHETIC)
    for head in (projector().requires_grad_(False), nn.Linear(768, 2048, device="meta")):
        with pytest.raises(ValueError) as v1_error:
            forward.forward(pack, head)
        with pytest.raises(ValueError) as v2_error:
            aion_control_observations([good], head, SYNTHETIC)
        assert str(v2_error.value) == str(v1_error.value)
    with pytest.raises(ValueError, match="AION control prefixes need distinct sample IDs"):
        aion_control_observations([good, prefix(0, 1, seed=5)], projector(), SYNTHETIC)
    with pytest.raises(ValueError, match="nonempty tuple or list"):
        aion_control_observations([], projector(), SYNTHETIC)
    with pytest.raises(ValueError, match="config must be a NativeConfigV1"):
        aion_control_observations([good], projector(), object())
    # Values in invalid rows are never read: both paths accept them and agree.
    padded = nonfinite_invalid_row()
    head = projector()
    v1 = forward.forward(prepare_native_batch(text, {0: padded}, SYNTHETIC), head)
    observations = aion_control_observations([padded], copy.deepcopy(head), SYNTHETIC)
    assert observations[0][0].rows.shape == (2, 2048)
    v2 = observation_logits(forward, prepare_pack(text, observations, SYNTHETIC))
    assert torch.equal(v2.logits, v1.logits)
    assert observations[0][0].rows.grad_fn is not None


# Generation: the same request through both paths.


def v2_result(adapter, request, observations):
    forward = adapter._forward

    def run(item, control):
        return run_prompt(forward, item, control, observations)

    runtime = u2_native._NativeRuntime(adapter.identity, run)
    return U2ReferenceAdapter(runtime, max_entries=1).generate(request)


@pytest.mark.parametrize("case", tuple(ADAPTER_CASES))
def test_v2_greedy_decoding_equals_v1(case):
    changes, shape = ADAPTER_CASES[case]
    adapter, _, head = adapter_and_oracle()
    pfx = None if shape is None else prefix(0, shape[0], valid=shape[1], seed=8)
    request = text_request(**changes)
    expected = adapter.generate(NativeRequestV1(request, pfx))
    observations = ()
    if pfx is not None:
        observations = aion_control_observations([pfx], copy.deepcopy(head), SYNTHETIC)[0]
    result = v2_result(adapter, request, observations)
    assert result == expected
    assert result.usage.observed_model_calls == expected.usage.observed_model_calls > 0
    if observations:  # positive control: these rows change this fixture's greedy output
        assert v2_result(adapter, request, ()).output_ids != result.output_ids
    adapter._forward.verify_frozen(full=True)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_v2_decoding_equals_v1_in_each_precision_with_inference_rows(dtype):
    head = projector()
    adapter = U2NativeAdapter(bind(build_toy(dtype)), head, SYNTHETIC, feature_identity=FEATURES)
    pfx = prefix(0, 4, valid=[True, False, True, True], seed=8)
    request = text_request(max_new_tokens=6, block_size=2, steps_per_block=2)
    expected = adapter.generate(NativeRequestV1(request, pfx))
    live = aion_control_observations([pfx], copy.deepcopy(head), SYNTHETIC)[0]
    assert live[0].rows.requires_grad
    assert v2_result(adapter, request, live) == expected
    with torch.inference_mode():  # a decoding caller's frozen copy of the same rows
        frozen = (Observation(0, live[0].rows.clone(), live[0].source),)
    assert frozen[0].rows.is_inference()
    assert v2_result(adapter, request, frozen) == expected
    with torch.inference_mode(), pytest.raises(ValueError, match="outside inference mode"):
        aion_control_observations([pfx], copy.deepcopy(head), SYNTHETIC)


# The seam functions' own refusals.


def test_seam_checks_name_the_item_and_return_row_counts():
    forward, _ = native(torch.float32)
    generator = torch.Generator().manual_seed(3)
    good = (
        Observation(0, torch.randn((3, 2048), generator=generator), "spectrum"),
        Observation(0, torch.randn((2, 2048), generator=generator, dtype=torch.float64), "image"),
    )
    assert check_example_observations(good, "example 4", forward) == 5
    assert check_prompt_observations(list(good), "prompt 2", forward) == 5
    assert check_example_observations((), "example 4", forward) == 0
    with torch.inference_mode():
        frozen = (Observation(0, torch.ones((2, 2048)), "spectrum"),)
    assert check_prompt_observations(frozen, "prompt 2", forward) == 2
    with pytest.raises(
        ValueError, match="^example 4: observation 'spectrum' rows are an inference"
    ):
        check_example_observations(frozen, "example 4", forward)
    narrow = (Observation(0, torch.ones((2, 768)), "spectrum"),)
    with pytest.raises(ValueError, match="^example 4: observation 'spectrum' has width 768; the"):
        check_example_observations(narrow, "example 4", forward)
    later = (Observation(1, torch.ones((2, 2048)), "spectrum"),)
    with pytest.raises(ValueError, match="^prompt 2: observation 'spectrum' is attached to turn 1"):
        check_prompt_observations(later, "prompt 2", forward)
    nonfinite = (Observation(0, torch.full((1, 2048), torch.inf), "spectrum"),)
    with pytest.raises(ValueError, match="^prompt 2: observation 'spectrum' rows are not finite"):
        check_prompt_observations(nonfinite, "prompt 2", forward)
    with pytest.raises(ValueError, match="^example 4: observations must be a tuple or list"):
        check_example_observations(good[0], "example 4", forward)
    with pytest.raises(ValueError, match="^prompt: observation 'spectrum' is attached to turn 1"):
        run_prompt(forward, text_request(), None, later)
    forward.verify_frozen(full=True)


def test_the_observation_forward_rechecks_mode_batch_rows_and_capacity():
    forward, _ = native(torch.float32)
    text = training_text()
    rows = torch.randn((2, 2048), generator=torch.Generator().manual_seed(5))
    batch = prepare_pack(text, {0: (Observation(0, rows, "spectrum"),)}, SYNTHETIC)
    with torch.no_grad(), pytest.raises(RuntimeError, match="requires grad mode"):
        observation_logits(forward, batch)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="requires grad mode"):
        observation_logits(forward, batch)
    with pytest.raises(ValueError, match="needs an ObservationBatch"):
        observation_logits(forward, prepare_native_batch(text, {}, SYNTHETIC))
    with pytest.raises(ValueError, match="needs a U2NativeForward"):
        observation_logits(object(), batch)
    narrow = Observation(0, torch.ones((2, 8)), "spectrum")
    small = insert_observations(text, {0: (narrow,)}, width=8)
    with pytest.raises(ValueError, match="width 8 differs from the U2 input width 2048"):
        observation_logits(forward, small)
    short, _ = native(torch.float32, max_positions=batch.length - 1)
    with pytest.raises(ValueError, match="exceeds the bound context capacity"):
        observation_logits(short, batch)
    rows.numpy()[1, 7] = float("nan")  # a write that bypasses the version counter
    batch.verify(full=True)  # row values are live, not hashed
    with pytest.raises(ValueError, match="observation 'spectrum' rows are not finite"):
        observation_logits(forward, batch)
    rows.numpy()[1, 7] = 0.0
    observation_logits(forward, batch)
    with torch.no_grad():
        rows.mul_(2.0)
    with pytest.raises(ValueError, match="observation batch storage changed"):
        observation_logits(forward, batch)
    forward.verify_frozen(full=True)
