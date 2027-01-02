"""Synthetic CPU checks of the ``u2_native`` adapter's observation path.

The backend is the one of ``test_u2_backend_adapter``: the real
``create_backend`` over the module-form toy of ``test_u2_native_contract``, with
only the asset loader replaced. Observations are turn-0 rows already projected
to the input width. The oracles are v1 called directly for text-only items,
S3's ``u2_observations`` functions called directly over a second bound copy of
the toy, the module-form toy driven through ``U2ReferenceAdapter`` and hand
computations. Results are wiring evidence, not checkpoint parity.
"""

import copy
import re

import pytest
import torch
from src.backends import u2_native, u2_observations
from src.backends.execution import (
    GenerationOptions,
    Observation,
    PositionBudgetError,
    combine_terms,
)
from src.backends.u2_native import NativeBatchV1, NativeRequestV1, U2NativeForward
from src.backends.u2_reference import U2ReferenceAdapter
from src.data.diffusion_batch import IGNORE_INDEX, compile_text_batch
from src.data.diffusion_batch_v2 import ObservationBatch
from src.objectives import masked_categorical
from src.training import u2_projector_engtest as engtest

from test_u2_backend_adapter import (
    CASES,
    GRAD_TOL,
    LOSS_TOL,
    assert_completion_matches,
    compile_seeds,
    example,
    fake_bind,
    generator,
    hand_sums,
    prompt,
    same_pack,
    toy_backend,
    v1_adapter,
    v1_answer,
    v1_codec,
    v1_forward,
    v1_pack,
    v1_request,
)
from test_u2_native_contract import CONTRACT, DTYPES, SYNTHETIC, OracleRuntime, Steps, projector

WIDTH = 2048  # the U2 input width the rows are projected to
RUN_PROMPT = u2_observations.run_prompt  # the real function, before any spy


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def rows(seed, count, dtype=torch.float64, *, grad=False):
    """``count`` projected rows; a leaf that requires grad when ``grad``."""
    values = 0.5 * torch.randn((count, WIDTH), generator=generator(seed), dtype=torch.float64)
    return values.to(dtype).requires_grad_(grad)


def spectrum(values, turn=0):
    return (Observation(turn, values, "spectrum"),)


class RunPromptSpy:
    """Wraps ``u2_observations.run_prompt``: records every request routed to it."""

    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(u2_observations, "run_prompt", self)

    def __call__(self, forward, request, control, observations=()):
        self.calls.append((request.request_id, observations))
        return RUN_PROMPT(forward, request, control, observations)


def run_prompt_result(forward, request, observations):
    """The request decoded by S3's ``run_prompt`` directly, through U2ReferenceAdapter."""

    def run(item, control):
        return RUN_PROMPT(forward, item, control, observations)

    runtime = u2_native._NativeRuntime(forward.identity, run)
    return U2ReferenceAdapter(runtime, max_entries=1).generate(request)


def summed(values):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


def supervised(pack):
    return pack.text_rows[pack.labels[pack.text_rows] != IGNORE_INDEX]


# Text-only items: exactly v1.


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_text_only_items_take_exactly_the_v1_path(dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    spy = RunPromptSpy(monkeypatch)
    names = ("one-block", "tail-of-two", "long-answer")
    examples = [example(f"e{index}", *CASES[name]) for index, name in enumerate(names)]
    batch = toy.backend.compile(examples, mode="train", rng=generator(21))
    seeds = compile_seeds(21, len(names))
    expected = []
    for index, name in enumerate(names):
        system, user, answer = CASES[name]
        codec = v1_codec(system, user)
        answer_ids = v1_answer(codec, answer)
        expected.append(v1_pack(codec.prompt_ids, answer_ids, sample_id=index, seed=seeds[index]))
    assert batch.payload.seeds == tuple(seeds)
    assert all(type(pack) is NativeBatchV1 for pack in batch.payload.packs)
    assert all(map(same_pack, batch.payload.packs, expected))
    assert batch.target_tokens == sum(int((p.labels != IGNORE_INDEX).sum()) for p in expected)
    # The loss: v1's forward and sums, added in the same order, compared exactly.
    (term,) = toy.backend.training_terms(batch, rng=generator(0))
    forward = v1_forward(toy)
    outs = [forward.forward(pack, projector()) for pack in expected]
    sums = [masked_categorical.masked_categorical_sums(o.logits, o.labels, o.weights) for o in outs]
    assert torch.equal(term.loss_sum.detach(), summed([s.numerator for s in sums]).detach())
    assert torch.equal(term.effective_weight, summed([s.effective_weight for s in sums]))
    rows_v1 = [o.rows[o.labels != IGNORE_INDEX] for o in outs]
    expected_rows = torch.cat(
        [torch.stack((torch.full_like(r, i), r), dim=1) for i, r in enumerate(rows_v1)]
    )
    assert torch.equal(term.rows, expected_rows)
    # Generation: every text-only prompt is v1's decode, and none reaches run_prompt.
    native = {"block_size": 3, "steps_per_block": 2}
    prompts = [prompt("a", None, "5 6"), prompt("b", "3", "5 6 7")]
    completions = toy.backend.generate(prompts, GenerationOptions(5, native), rng=generator(4))
    adapter = v1_adapter(toy)
    for index, (completion, (system, user)) in enumerate(
        zip(completions, ((None, "5 6"), ("3", "5 6 7")), strict=True)
    ):
        result = adapter.generate(NativeRequestV1(v1_request(index, system, user, 5, native)))
        assert_completion_matches(completion, result, prompts[index].request_id)
    assert spy.calls == []
    toy.backend._forward.verify_frozen(full=True)


# Training with observations.


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_mixed_batch_trains_the_observation_rows_with_the_v1_objective(dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    spectrum_leaf = rows(3, 3, dtype, grad=True)
    image_leaf = rows(4, 2, dtype, grad=True)
    observations = (
        Observation(0, spectrum_leaf, "spectrum"),
        Observation(0, image_leaf, "image"),
    )
    text_case, observed_case = CASES["tail-of-two"], CASES["long-answer"]
    examples = [example("text", *text_case), example("obs", *observed_case, observations)]
    batch = toy.backend.compile(examples, mode="train", rng=generator(13))
    seeds = compile_seeds(13, 2)
    assert batch.payload.seeds == tuple(seeds)
    first, second = batch.payload.packs
    assert type(first) is NativeBatchV1 and type(second) is ObservationBatch
    # The text-only example is the v1 pack; the other is S3's v2 pack for sample 1.
    cases = (text_case, observed_case)
    codecs = [v1_codec(system, user) for system, user, _ in cases]
    answers = [v1_answer(c, case[2]) for c, case in zip(codecs, cases, strict=True)]
    v1_first = v1_pack(codecs[0].prompt_ids, answers[0], sample_id=0, seed=seeds[0])
    v1_second = v1_pack(codecs[1].prompt_ids, answers[1], sample_id=1, seed=seeds[1])
    text = compile_text_batch(
        [engtest.denoise_sample(1, codecs[1].prompt_ids, answers[1])],
        contract=CONTRACT,
        seed=seeds[1],
        block_size=3,
        max_positions=768,
    )
    direct = u2_observations.prepare_pack(text, {1: observations}, SYNTHETIC)
    assert same_pack(first, v1_first) and same_pack(second, direct)
    # Five observation rows first, then v1's text rows; the rows carry no label or weight.
    assert second.observations == observations
    assert torch.equal(second.observation_rows, torch.arange(5))
    assert torch.equal(second.labels[second.observation_rows], torch.full((5,), IGNORE_INDEX))
    assert not bool(second.loss_weights[second.observation_rows].any())
    assert not bool(torch.isin(second.target_rows, second.observation_rows).any())
    for name in ("input_ids", "labels", "loss_weights", "type_ids", "is_clean"):
        v2_text = getattr(second, name)[second.text_rows]
        assert torch.equal(v2_text, getattr(v1_second, name)[v1_second.text_rows]), name
    assert torch.equal(supervised(second), supervised(v1_second) + 5)
    targets = sum(int((p.labels != IGNORE_INDEX).sum()) for p in (v1_first, v1_second))
    assert batch.target_tokens == targets
    # The term: S3's forwards over a second bound copy, v1's sums, added in the same order.
    (term,) = toy.backend.training_terms(batch, rng=generator(0))
    forward = v1_forward(toy)
    outs = [
        forward.forward(v1_first, projector()),
        u2_observations.observation_logits(forward, direct),
    ]
    sums = [masked_categorical.masked_categorical_sums(o.logits, o.labels, o.weights) for o in outs]
    numerator = summed([s.numerator for s in sums])
    assert torch.equal(term.loss_sum.detach(), numerator.detach())
    assert torch.equal(term.effective_weight, summed([s.effective_weight for s in sums]))
    expected_rows = torch.cat(
        [
            torch.stack((torch.full_like(rows_, index), rows_), dim=1)
            for index, rows_ in enumerate((supervised(v1_first), supervised(second)))
        ]
    )
    assert torch.equal(term.rows, expected_rows)
    # An independent weighted CE over the text targets: hand sums over the logits.
    hand = [hand_sums(out, dtype) for out in outs]
    loss = combine_terms([term])
    assert bool(torch.isfinite(loss))
    expected_loss = summed([n for n, _ in hand]) / summed([c for _, c in hand])
    torch.testing.assert_close(
        loss.detach().to(expected_loss.dtype), expected_loss, **LOSS_TOL[dtype]
    )
    # Gradients reach the observation values; the model stays frozen.
    direct_loss = numerator / summed([s.effective_weight for s in sums])
    expected_grads = torch.autograd.grad(direct_loss, (spectrum_leaf, image_leaf))
    loss.backward()
    for leaf, expected_grad in zip((spectrum_leaf, image_leaf), expected_grads, strict=True):
        assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all())
        assert bool(leaf.grad.abs().max() > 0)
        if dtype in GRAD_TOL:
            torch.testing.assert_close(leaf.grad, expected_grad, **GRAD_TOL[dtype])
    assert all(p.grad is None and not p.requires_grad for p in toy.backend.module.parameters())
    toy.backend._forward.verify_frozen(full=True)


def test_no_grad_evaluation_of_an_observation_pack_matches_the_graph_loss(monkeypatch):
    toy = toy_backend(monkeypatch)
    leaf = rows(5, 2, grad=True)
    examples = [example("obs", *CASES["one-block"], spectrum(leaf))]
    batch = toy.backend.compile(examples, mode="eval", rng=generator(3))
    (graph,) = toy.backend.training_terms(batch, rng=generator(0))
    with torch.no_grad():
        (detached,) = toy.backend.training_terms(batch, rng=generator(0))
    assert graph.loss_sum.requires_grad and not detached.loss_sum.requires_grad
    assert torch.equal(graph.loss_sum.detach(), detached.loss_sum)
    assert torch.equal(graph.effective_weight, detached.effective_weight)
    assert torch.equal(graph.rows, detached.rows)
    toy.backend._forward.verify_frozen(full=True)


# Generation with observations.


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_prompt_with_observations_decodes_through_run_prompt(dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    steps = Steps(monkeypatch, toy.backend)
    spy = RunPromptSpy(monkeypatch)
    observations = spectrum(rows(0, 3, dtype))
    native = {"block_size": 3, "steps_per_block": 2}
    options = GenerationOptions(5, native)
    prompts = [prompt("text", None, "5 6"), prompt("obs", None, "5 6", observations)]
    rng, global_state = generator(4), torch.random.get_rng_state()
    state = rng.get_state()
    completions = toy.backend.generate(prompts, options, rng=rng)
    assert torch.equal(rng.get_state(), state)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    # Only the prompt with observations is routed to run_prompt, with its own tuple.
    assert [request_id for request_id, _ in spy.calls] == ["prompt-1"]
    assert spy.calls[0][1] is observations
    # The text-only prompt in the same call is v1's decode.
    text_result = v1_adapter(toy).generate(NativeRequestV1(v1_request(0, None, "5 6", 5, native)))
    assert_completion_matches(completions[0], text_result, "text")
    # The other is S3's run_prompt called directly over a second bound copy.
    request = v1_request(1, None, "5 6", 5, native)
    forward = v1_forward(toy)
    result = run_prompt_result(forward, request, observations)
    assert_completion_matches(completions[1], result, "obs")
    if dtype == torch.float64:
        runtime = OracleRuntime(forward.identity, toy.oracle, observations[0].rows)
        assert U2ReferenceAdapter(runtime).generate(request) == result
        # The rows are real input: the same text decodes differently without them.
        assert completions[1].token_ids != completions[0].token_ids
    calls = [c.diagnostics["observed_model_calls"] for c in completions]
    assert steps.calls == sum(calls) > 0
    # Deterministic: the same call gives the same completions.
    assert toy.backend.generate(prompts, options, rng=generator(4)) == completions
    toy.backend._forward.verify_frozen(full=True)


def test_generation_accepts_inference_rows_and_several_observations(monkeypatch):
    toy = toy_backend(monkeypatch)
    spy = RunPromptSpy(monkeypatch)
    spectrum_rows, image_rows = rows(7, 2), rows(8, 3)
    with torch.inference_mode():
        frozen = (spectrum_rows.clone(), image_rows.clone())
    assert all(value.is_inference() for value in frozen)
    observations = (Observation(0, frozen[0], "spectrum"), Observation(0, frozen[1], "image"))
    native = {"block_size": 3, "steps_per_block": 2}
    prompts = [prompt("obs", "3", "5 6 7", observations)]
    (completion,) = toy.backend.generate(prompts, GenerationOptions(5, native), rng=generator(0))
    assert spy.calls == [("prompt-0", observations)] and spy.calls[0][1] is observations
    # The same values as ordinary tensors decode the same, and so does the module
    # oracle with both observations' rows in order as one prefix.
    plain = (Observation(0, spectrum_rows, "spectrum"), Observation(0, image_rows, "image"))
    request = v1_request(0, "3", "5 6 7", 5, native)
    forward = v1_forward(toy)
    result = run_prompt_result(forward, request, plain)
    assert_completion_matches(completion, result, "obs")
    prefix = torch.cat([spectrum_rows, image_rows])
    runtime = OracleRuntime(forward.identity, toy.oracle, prefix)
    assert U2ReferenceAdapter(runtime).generate(request) == result


# The context capacity counts the observation rows.


def test_the_context_capacity_counts_the_observation_rows(monkeypatch):
    small = toy_backend(monkeypatch, max_positions=16)
    steps = Steps(monkeypatch, small.backend)
    spy = RunPromptSpy(monkeypatch)
    # Compile: the text-only pack has 13 positions; 3 rows fill the 16, 4 rows do not.
    case = CASES["one-block"]
    text_only = small.backend.compile([example("e", *case)], mode="train", rng=generator(2))
    assert text_only.payload.packs[0].length == 13
    fits = small.backend.compile(
        [example("e", *case, spectrum(rows(0, 3, grad=True)))], mode="train", rng=generator(2)
    )
    assert fits.payload.packs[0].length == 16
    message = "example 'e': the compiled pack has 17 positions; the bound context capacity is 16"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        small.backend.compile(
            [example("e", *case, spectrum(rows(0, 4, grad=True)))], mode="train", rng=generator(2)
        )
    # Generate: 7 prompt IDs + BOA + 4 new tokens fit alone and with 4 rows, not with 5.
    options = GenerationOptions(4)
    small.backend.generate([prompt("p", None, "5 6 7 8")], options, rng=generator(0))
    calls = steps.calls
    assert calls > 0
    message = (
        "prompt 'p': requested sequence of 17 positions exceeds the admitted context capacity of 16"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        small.backend.generate(
            [prompt("ok", None, "5"), prompt("p", None, "5 6 7 8", spectrum(rows(1, 5)))],
            options,
            rng=generator(0),
        )
    assert steps.calls == calls and spy.calls == []
    observations = spectrum(rows(1, 4))
    (full,) = small.backend.generate(
        [prompt("p", None, "5 6 7 8", observations)], options, rng=generator(0)
    )
    forward = U2NativeForward(fake_bind(copy.deepcopy(small.oracle), max_positions=16), SYNTHETIC)
    request = v1_request(0, None, "5 6 7 8", 4, {})
    assert_completion_matches(full, run_prompt_result(forward, request, observations), "p")
    assert [request_id for request_id, _ in spy.calls] == ["prompt-0"]


# Refusals: S3's checks, with the item's label, before any draw or model call.


class Tagged(Observation):
    """An Observation subclass: S3 admits observations by exact type."""


def nonfinite(value):
    values = torch.zeros(2, WIDTH)
    values[1, 7] = value
    return values


REFUSALS = {
    "subclass": (
        lambda: (Tagged(0, torch.zeros(2, WIDTH), "spectrum"),),
        "observations must be Observation instances",
    ),
    "turn": (
        lambda: spectrum(torch.zeros(2, WIDTH), turn=1),
        "observation 'spectrum' is attached to turn 1; U2 v2 places observations only as a "
        "simple prefix before the first turn's text (turn 0)",
    ),
    "sparse": (
        lambda: spectrum(torch.zeros(2, WIDTH).to_sparse()),
        "observation 'spectrum' rows must be a dense 2-D tensor",
    ),
    "dtype": (
        lambda: spectrum(torch.zeros(2, WIDTH, dtype=torch.float8_e4m3fn)),
        "observation 'spectrum' rows have dtype torch.float8_e4m3fn; expected FP16, BF16, FP32 "
        "or FP64",
    ),
    "width": (
        lambda: spectrum(torch.zeros(2, WIDTH - 1)),
        "observation 'spectrum' has width 2047; the backend input width is 2048",
    ),
    "meta": (
        lambda: spectrum(torch.zeros(2, WIDTH, device="meta")),
        "observation 'spectrum' rows are not materialized (meta device)",
    ),
    "nan": (
        lambda: spectrum(nonfinite(float("nan"))),
        "observation 'spectrum' rows are not finite",
    ),
    "inf": (
        lambda: spectrum(nonfinite(float("-inf"))),
        "observation 'spectrum' rows are not finite",
    ),
    "second": (
        lambda: (
            Observation(0, torch.zeros(2, WIDTH), "spectrum"),
            Observation(0, torch.zeros(1, WIDTH + 1), "image"),
        ),
        "observation 'image' has width 2049; the backend input width is 2048",
    ),
}
INFERENCE = (
    "observation 'spectrum' rows are an inference tensor: they carry no autograd history, so a "
    "training batch would cut the gradient to whatever produced them; build them outside "
    "torch.inference_mode()"
)


def inference_rows():
    with torch.inference_mode():
        return spectrum(torch.zeros(2, WIDTH))


@pytest.mark.parametrize("case", (*REFUSALS, "inference"))
def test_compile_refuses_bad_observations_before_any_draw(case, monkeypatch):
    make, message = REFUSALS.get(case, (inference_rows, INFERENCE))
    toy = toy_backend(monkeypatch)
    rng = generator(1)
    state = rng.get_state()
    bad = example("e", "1", "2", "3", make())
    message = f"example 'e': {message}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.compile([example("ok", *CASES["one-block"]), bad], mode="train", rng=rng)
    assert torch.equal(rng.get_state(), state)
    toy.backend._forward.verify_frozen(full=True)


@pytest.mark.parametrize("case", tuple(REFUSALS))
def test_generate_refuses_bad_observations_before_any_model_call(case, monkeypatch):
    make, message = REFUSALS[case]
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    spy = RunPromptSpy(monkeypatch)
    rng = generator(0)
    state = rng.get_state()
    prompts = [prompt("p", None, "5"), prompt("q", "1", "5", make())]
    message = f"prompt 'q': {message}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.generate(prompts, GenerationOptions(4), rng=rng)
    assert steps.calls == 0 and spy.calls == []
    assert torch.equal(rng.get_state(), state)
    toy.backend._forward.verify_frozen(full=True)


def test_rows_on_another_device_than_the_model_are_refused(monkeypatch):
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    rng = generator(1)
    state = rng.get_state()
    # The toy is CPU-only: report the model on another device instead.
    monkeypatch.setattr(U2NativeForward, "device", property(lambda self: torch.device("cuda", 0)))
    suffix = "observation 'spectrum' rows are on cpu; the u2_native model is on cuda:0"
    bad = example("e", None, "2", "3", spectrum(torch.zeros(2, WIDTH)))
    message = f"example 'e': {suffix}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.compile([bad], mode="train", rng=rng)
    query = prompt("q", None, "5", spectrum(torch.zeros(2, WIDTH)))
    message = f"prompt 'q': {suffix}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.generate([query], GenerationOptions(4), rng=rng)
    assert torch.equal(rng.get_state(), state) and steps.calls == 0


def test_only_the_position_refusals_of_compile_are_position_budget_errors(monkeypatch):
    """Over max_positions or the context capacity: PositionBudgetError, which a trainer replaces.

    Every other refusal stays a plain ValueError, so a bad row still stops the run.
    """
    from test_u2_backend_adapter import COMPILE_REFUSALS

    toy = toy_backend(monkeypatch)
    for case, (item, message) in COMPILE_REFUSALS.items():
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as caught:
            toy.backend.compile([item], mode="train", rng=generator(1))
        assert isinstance(caught.value, PositionBudgetError) == (case == "too-long"), case
    # 13 text positions and 756 observation rows are one over max_positions (768).
    over = example("e", *CASES["one-block"], spectrum(rows(0, 756, grad=True)))
    message = "example 'e': observation batch length 769 exceeds max_positions=768"
    with pytest.raises(PositionBudgetError, match=f"^{re.escape(message)}$"):
        toy.backend.compile([over], mode="train", rng=generator(2))
    fits = example("e", *CASES["one-block"], spectrum(rows(0, 755, grad=True)))
    assert (
        toy.backend.compile([fits], mode="train", rng=generator(2)).payload.packs[0].length == 768
    )
    small = toy_backend(monkeypatch, max_positions=16)
    message = "example 'e': the compiled pack has 17 positions; the bound context capacity is 16"
    with pytest.raises(PositionBudgetError, match=f"^{re.escape(message)}$"):
        small.backend.compile(
            [example("e", *CASES["one-block"], spectrum(rows(0, 4, grad=True)))],
            mode="train",
            rng=generator(2),
        )
