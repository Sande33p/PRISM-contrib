"""Native Nemotron diffusion generation, checked against the released samplers.

The oracles are the pinned released ``generate`` and ``ar_generate`` running on
the same tiny random FP32 model. Per-step records come from the released
``_get_transfer_index`` (wrapped through the released module's own globals),
cache lengths from the released model's own forwards and block seeds from the
released output. No expected value is computed by
``src.backends.nemotron_generation``.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from src.backends import nemotron_generation as generation
from src.backends.nemotron_generation import (
    DiffusionSampling,
    GenerationTrace,
    causal_generate_diagnostic,
    diffusion_generate,
)
from src.backends.nemotron_modes import attention_mode, current_modes, model_lock
from tests.nemotron_tiny import released_code_or_skip, tiny_model

MASK = 100
EOS = 11
ABSENT = 127  # never generated where used; each use asserts it
TOL = {"rtol": 1e-5, "atol": 1e-6}
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def code():
    return released_code_or_skip()


def prompt_ids(seed, length):
    return torch.randint(12, 99, (length,), generator=torch.Generator().manual_seed(seed))


def embed(model, ids):
    with torch.no_grad():
        return model.encoder.embed_tokens(ids)


def sharpen(model, factor):
    """Scale the head so confidences cross the threshold and steps commit several tokens."""
    with torch.no_grad():
        model.diffusion_head.weight.mul_(factor)
    return model


def positions(mask):
    return tuple(torch.nonzero(mask).flatten().tolist())


def generate(model, prompts, max_new_tokens, **kwargs):
    sampling = kwargs.pop("sampling", None) or DiffusionSampling(
        **{key: kwargs.pop(key) for key in list(kwargs) if key in _SAMPLING_FIELDS}
    )
    kwargs.setdefault("eos_token_ids", (EOS,))
    kwargs.setdefault("record_steps", True)
    return diffusion_generate(
        model,
        [embed(model, ids) for ids in prompts],
        max_new_tokens=max_new_tokens,
        sampling=sampling,
        mask_token_id=MASK,
        **kwargs,
    )


_SAMPLING_FIELDS = ("block_length", "threshold", "temperature", "causal_context", "use_cache")


@dataclass
class Released:
    generated: list
    nfe: int
    steps: list


def run_released(
    code,
    model,
    ids,
    *,
    max_new_tokens,
    block_length=32,
    threshold=0.9,
    causal_context=True,
    eos=EOS,
    temperature=0.0,
    seed=None,
):
    """Run the released ``generate`` on one token prompt, recording every step.

    The budget is rounded up to whole blocks first, because the released
    sampler asserts it. Flags are restored afterwards whatever it leaves.
    """
    steps, prefixes = [], []
    original = code.modeling._get_transfer_index

    def recording(logits, temp, mask_index, x, num_transfer_tokens=None, threshold=None):
        x0, transfer = original(
            logits,
            temp,
            mask_index,
            x,
            num_transfer_tokens=num_transfer_tokens,
            threshold=threshold,
        )
        masked = mask_index[0]
        confidence = torch.softmax(logits[0], dim=-1).gather(-1, x0[0][:, None]).squeeze(-1)
        steps.append(
            SimpleNamespace(
                masked=positions(masked),
                candidates=tuple(x0[0][masked].tolist()),
                confidences=tuple(confidence[masked].tolist()),
                transferred=positions(transfer[0]),
            )
        )
        return x0, transfer

    def before(module, args, kwargs):
        if kwargs.get("use_cache") is False:
            prefixes.append(kwargs["past_key_values"].get_seq_length())

    budget = -(-max_new_tokens // block_length) * block_length
    handle = model.register_forward_pre_hook(before, with_kwargs=True)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(code.modeling, "_get_transfer_index", recording)
            with attention_mode(model, diffusion_lm=True), torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(seed)
                out, nfe = model.generate(
                    ids[None],
                    max_new_tokens=budget,
                    block_length=block_length,
                    threshold=threshold,
                    causal_context=causal_context,
                    eos_token_id=eos,
                    temperature=temperature,
                )
    finally:
        handle.remove()
    assert len(prefixes) == len(steps)
    for step, prefix in zip(steps, prefixes, strict=True):
        step.prefix_length = prefix
    return Released(out[0, ids.numel() :].tolist(), int(nfe), steps)


def expected(generated, limit, eos_ids=(EOS,)):
    """What a caller should get: tokens before the first EOS, cut to the limit."""
    end = next((i for i, token in enumerate(generated) if token in eos_ids), None)
    answer = generated[: len(generated) if end is None else end]
    if len(answer) >= limit:
        return tuple(answer[:limit]), "length"
    assert end is not None, "the released sampler stopped short without an EOS"
    return tuple(answer), "eoa"


def assert_steps_match(trace, released, *, prompt_rows, block_length, count=None):
    reference = released.steps if count is None else released.steps[:count]
    assert len(trace.steps) == len(reference)
    next_step = {}
    for mine, ref in zip(trace.steps, reference, strict=True):
        block = (ref.prefix_length - prompt_rows) // block_length
        assert (mine.block, mine.step) == (block, next_step.get(block, 0))
        next_step[block] = mine.step + 1
        assert mine.prefix_length == ref.prefix_length
        assert mine.masked == ref.masked
        assert mine.candidates == ref.candidates
        assert mine.transferred == ref.transferred
        torch.testing.assert_close(
            torch.tensor(mine.confidences, dtype=torch.float64),
            torch.tensor(ref.confidences, dtype=torch.float64),
            **TOL,
        )


def assert_matches_released(trace, released, *, limit, prompt_rows, block_length, causal=True):
    committed, stop = expected(released.generated, limit)
    assert trace.committed_ids == committed
    assert trace.stop_reason == stop
    assert trace.error is None
    assert trace.eos_token_id == (EOS if stop == "eoa" else None)
    assert trace.nfe == released.nfe
    assert trace.total_forwards == trace.nfe + 1
    assert trace.prompt_rows == prompt_rows
    assert trace.route == "diffusion" and trace.is_diffusion_run
    assert MASK not in trace.committed_ids
    assert_steps_match(trace, released, prompt_rows=prompt_rows, block_length=block_length)
    if causal:
        # Position zero of every started block holds its seed and is never refined.
        assert trace.block_seeds == tuple(released.generated[::block_length])
    else:
        assert trace.block_seeds == ()


@contextmanager
def encoder_log(model, *, delay=0.0):
    """Record every encoder forward of the code under test."""
    calls = []

    def before(module, args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        calls.append(
            SimpleNamespace(
                batch=None if embeds is None else int(embeds.shape[0]),
                rows=None if embeds is None else int(embeds.shape[1]),
                modes=current_modes(model),
                causal=bool(kwargs.get("use_causal_mask")),
                cache=kwargs.get("past_key_values"),
                thread=threading.current_thread().name,
            )
        )
        if delay:
            time.sleep(delay)

    handle = model.encoder.register_forward_pre_hook(before, with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()


def assert_caches_released(calls):
    caches = [call.cache for call in calls if call.cache is not None]
    assert caches, "the run never used a cache"
    for cache in caches:
        assert cache.layers == []


PARITY = {
    "block4-fallback": {"block_length": 4, "max_new_tokens": 8},
    "block4-confident": {"block_length": 4, "max_new_tokens": 12, "scale": 100.0, "seed": 1},
    "block2-schedule": {"block_length": 2, "max_new_tokens": 6, "threshold": None},
    "block4-noncausal": {"block_length": 4, "max_new_tokens": 8, "causal_context": False},
    "block4-schedule-noncausal": {
        "block_length": 4,
        "max_new_tokens": 8,
        "threshold": None,
        "causal_context": False,
    },
    "block1-seed-only": {"block_length": 1, "max_new_tokens": 5},
    "default32-short": {"max_new_tokens": 5},
    "default32-confident": {"max_new_tokens": 7, "scale": 100.0, "seed": 2},
    "eager-block4": {"block_length": 4, "max_new_tokens": 8, "attn": "eager"},
}


@pytest.mark.parametrize("case", list(PARITY))
def test_token_prompts_match_released_generate(code, case):
    settings = dict(PARITY[case])
    scale = settings.pop("scale", 1.0)
    seed = settings.pop("seed", 0)
    attn = settings.pop("attn", "sdpa")
    limit = settings.pop("max_new_tokens")
    model = sharpen(tiny_model(code, seed=seed, attn_implementation=attn), scale)
    sampling = DiffusionSampling(**settings)
    prompts = [prompt_ids(seed + 20, 3), prompt_ids(seed + 21, 8)]
    references = [
        run_released(
            code,
            model,
            ids,
            max_new_tokens=limit,
            block_length=sampling.block_length,
            threshold=sampling.threshold,
            causal_context=sampling.causal_context,
        )
        for ids in prompts
    ]
    with encoder_log(model) as calls:
        traces = generate(model, prompts, limit, sampling=sampling)
    for trace, released, ids in zip(traces, references, prompts, strict=True):
        assert_matches_released(
            trace,
            released,
            limit=limit,
            prompt_rows=ids.numel(),
            block_length=sampling.block_length,
            causal=sampling.causal_context,
        )
    # Compact runs: batch size one, no padding rows, every forward counted.
    assert all(call.batch == 1 for call in calls)
    assert len(calls) == sum(trace.total_forwards for trace in traces)
    assert [calls[0].rows, calls[traces[0].total_forwards].rows] == [3, 8]
    assert current_modes(model) == (True, True)
    assert_caches_released(calls)


def test_threshold_fallback_and_multi_token_steps(code):
    low = tiny_model(code, seed=0)
    released = run_released(code, low, prompt_ids(30, 5), max_new_tokens=8, block_length=4)
    assert max(c for step in released.steps for c in step.confidences) < 0.9
    (trace,) = generate(low, [prompt_ids(30, 5)], 8, block_length=4)
    assert_steps_match(trace, released, prompt_rows=5, block_length=4)
    for step in trace.steps:
        # Nothing clears the threshold, so only the most confident candidate commits.
        best = max(range(len(step.masked)), key=lambda i: step.confidences[i])
        assert step.transferred == (step.masked[best],)

    high = sharpen(tiny_model(code, seed=1), 100.0)
    released = run_released(code, high, prompt_ids(31, 5), max_new_tokens=12, block_length=4)
    (trace,) = generate(high, [prompt_ids(31, 5)], 12, block_length=4)
    assert_steps_match(trace, released, prompt_rows=5, block_length=4)
    assert any(len(step.transferred) > 1 for step in trace.steps)
    for step in trace.steps:
        confidence = dict(zip(step.masked, step.confidences, strict=True))
        top = max(step.masked, key=confidence.get)
        assert top in step.transferred
        for position in step.masked:
            if position != top:
                assert (position in step.transferred) == (confidence[position] >= 0.9)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize(
    "seed, scale, block_length, max_new_tokens",
    [(0, 1.0, 4, 12), (1, 100.0, 4, 12), (0, 1.0, 32, 40)],
)
def test_full_recomputation_matches_the_cache(
    code, attn, seed, scale, block_length, max_new_tokens
):
    model = sharpen(tiny_model(code, seed=seed, attn_implementation=attn), scale)
    prompts = [prompt_ids(seed + 40, 5)]
    heads = {True: [], False: []}  # (head input, head output) of every head call
    traces = {}
    for use_cache in (True, False):
        handle = model.diffusion_head.register_forward_hook(
            lambda module, args, output, store=heads[use_cache]: store.append(
                (args[0].clone(), output.clone())
            )
        )
        try:
            (traces[use_cache],) = generate(
                model, prompts, max_new_tokens, block_length=block_length, use_cache=use_cache
            )
        finally:
            handle.remove()
    cached, recomputed = traces[True], traces[False]
    assert recomputed.committed_ids == cached.committed_ids
    assert (recomputed.stop_reason, recomputed.nfe) == (cached.stop_reason, cached.nfe)
    assert recomputed.total_forwards == cached.total_forwards
    assert recomputed.block_seeds == cached.block_seeds
    assert len(recomputed.steps) == len(cached.steps)
    for a, b in zip(recomputed.steps, cached.steps, strict=True):
        assert (a.prefix_length, a.masked, a.candidates, a.transferred) == (
            b.prefix_length,
            b.masked,
            b.candidates,
            b.transferred,
        )
        torch.testing.assert_close(torch.tensor(a.confidences), torch.tensor(b.confidences), **TOL)
    assert len(heads[False]) == len(heads[True])
    for (hidden, logits), (cached_hidden, cached_logits) in zip(
        heads[False], heads[True], strict=True
    ):
        # Measured head-input gap: at most 9.5e-7 (sdpa and eager alike).
        torch.testing.assert_close(hidden, cached_hidden, **TOL)
        # Sharpening multiplies the head weight, so it multiplies that float32 gap
        # too: with the x100 head, logits differ by up to 1.9e-5 (1.9e-7 at unit
        # scale), and a logit of 0.17 differed by 3.1e-6, over the unscaled atol.
        # Logits are therefore compared at unit head scale.
        torch.testing.assert_close(logits / scale, cached_logits / scale, **TOL)


def first_new_token(generated, start):
    """First position at or after ``start`` whose token did not occur before it."""
    for index in range(start, len(generated)):
        if generated[index] not in generated[:index] and generated[index] != MASK:
            return index, generated[index]
    raise AssertionError("no fresh token to use as an EOS")


def test_early_eos_stops_and_is_excluded(code):
    model = tiny_model(code, seed=3)
    ids = prompt_ids(50, 6)
    free = run_released(code, model, ids, max_new_tokens=12, block_length=4, eos=ABSENT)
    assert ABSENT not in free.generated
    for start in (1, 5):  # inside the first block, then inside the second
        position, eos = first_new_token(free.generated, start)
        released = run_released(code, model, ids, max_new_tokens=12, block_length=4, eos=eos)
        assert released.generated == free.generated[: position + 1]
        for eos_ids in ((eos,), (ABSENT, eos)):
            (trace,) = generate(model, [ids], 12, block_length=4, eos_token_ids=eos_ids)
            assert trace.committed_ids == tuple(free.generated[:position])
            assert (trace.stop_reason, trace.eos_token_id) == ("eoa", eos)
            assert trace.nfe == released.nfe
            assert_steps_match(trace, released, prompt_rows=6, block_length=4)
        # An EOS at the caller's limit is never seen: the limit wins.
        (trace,) = generate(model, [ids], position, block_length=4, eos_token_ids=(eos,))
        assert trace.committed_ids == tuple(free.generated[:position])
        assert (trace.stop_reason, trace.eos_token_id) == ("length", None)


def test_no_eos_runs_to_the_exact_limit(code):
    model = tiny_model(code, seed=4)
    ids = prompt_ids(60, 4)
    released = run_released(code, model, ids, max_new_tokens=10, block_length=4, eos=ABSENT)
    assert ABSENT not in released.generated and len(released.generated) == 12
    for eos_ids in ((ABSENT,), ()):
        (trace,) = generate(model, [ids], 10, block_length=4, eos_token_ids=eos_ids)
        assert trace.committed_ids == tuple(released.generated[:10])
        assert trace.stop_reason == "length"
        assert trace.nfe == released.nfe
        assert_steps_match(trace, released, prompt_rows=4, block_length=4)


def test_unequal_prompt_lengths_in_one_call(code):
    model = tiny_model(code, seed=5)
    prompts = [prompt_ids(70 + i, length) for i, length in enumerate((1, 6, 11))]
    with encoder_log(model) as calls:
        traces = generate(model, prompts, 8, block_length=4)
    starts = [0]
    for trace in traces[:-1]:
        starts.append(starts[-1] + trace.total_forwards)
    assert [calls[start].rows for start in starts] == [1, 6, 11]
    for trace, ids in zip(traces, prompts, strict=True):
        released = run_released(code, model, ids, max_new_tokens=8, block_length=4)
        assert_matches_released(trace, released, limit=8, prompt_rows=ids.numel(), block_length=4)


def test_zero_one_and_partial_block_budgets(code):
    model = tiny_model(code, seed=6)
    ids = prompt_ids(80, 5)
    with encoder_log(model) as calls:
        (zero,) = generate(model, [ids], 0, block_length=4)
    assert calls == []
    assert (zero.committed_ids, zero.stop_reason, zero.nfe, zero.total_forwards) == (
        (),
        "length",
        0,
        0,
    )
    released = run_released(code, model, ids, max_new_tokens=8, block_length=4, eos=ABSENT)
    assert ABSENT not in released.generated
    for limit in (1, 3, 6):
        (trace,) = generate(model, [ids], limit, block_length=4, eos_token_ids=(ABSENT,))
        assert trace.committed_ids == tuple(released.generated[:limit])
        assert trace.stop_reason == "length"
        blocks = -(-limit // 4)
        assert len({step.block for step in trace.steps}) == blocks
        refinements = sum(1 for step in released.steps if step.prefix_length < 5 + 4 * blocks)
        assert trace.nfe == refinements + blocks  # plus one extension per decoded block


def test_cancellation_mid_block(code):
    model = tiny_model(code, seed=7)
    prompts = [prompt_ids(90, 5), prompt_ids(91, 3)]
    released = run_released(code, model, prompts[0], max_new_tokens=12, block_length=4)
    assert EOS not in released.generated[:4]
    cancel = threading.Event()

    def trip(module, args, kwargs):
        rows = kwargs["inputs_embeds"].shape[1]
        cache = kwargs.get("past_key_values")
        # First refinement forward of the second block: cancel arrives mid-block.
        if rows == 4 and not kwargs.get("use_causal_mask") and cache.get_seq_length() == 9:
            cancel.set()

    handle = model.encoder.register_forward_pre_hook(trip, with_kwargs=True)
    try:
        with encoder_log(model) as calls:
            first, second = generate(model, prompts, 12, block_length=4, cancel=cancel)
    finally:
        handle.remove()
    assert first.committed_ids == tuple(released.generated[:4])
    assert first.stop_reason == "cancelled" and first.error is None
    block0 = sum(1 for step in released.steps if step.prefix_length == 5)
    assert first.nfe == block0 + 1 + 1  # block 0 steps, its extension, one step of block 1
    assert MASK not in first.committed_ids
    assert (second.committed_ids, second.stop_reason, second.total_forwards) == ((), "cancelled", 0)
    assert current_modes(model) == (True, True)
    assert_caches_released(calls)

    # A callable works too, and a request cancelled up front runs nothing.
    with encoder_log(model) as calls:
        traces = generate(model, prompts, 12, block_length=4, cancel=lambda: True)
    assert calls == []
    assert [trace.stop_reason for trace in traces] == ["cancelled", "cancelled"]


WAIT = 10.0  # seconds; bounds every wait and join, so a regression fails instead of hanging


class QueuedCancel:
    """Cancel flag of a request that queues behind another holder of the model lock.

    The first check cannot see the flag set: the test sets it only after that
    check has signalled. Every answer is recorded.
    """

    def __init__(self):
        self.first_check = threading.Event()
        self.requested = threading.Event()
        self.answers = []

    def is_set(self):
        answer = self.requested.is_set()
        self.answers.append(answer)
        self.first_check.set()
        return answer


def cancel_while_queued(model, run):
    """Return ``run(cancel)``, cancelled while the request waited for ``model``'s lock.

    A holder thread takes ``attention_mode`` first. The generating thread passes
    its first cancellation check (not set yet) and queues for the lock. Only then
    does the test set the cancellation and release the holder, so the request
    can hold the lock only after it was cancelled, whichever thread runs first.
    Every wait and join is bounded, and an exception in either thread is raised.
    """
    cancel = QueuedCancel()
    held, release = threading.Event(), threading.Event()
    results, errors = [], []

    def hold():
        try:
            with attention_mode(model, diffusion_lm=False):
                held.set()
                if not release.wait(WAIT):
                    raise TimeoutError("the holder was never released")
        except BaseException as exc:  # raised in the test thread below
            errors.append(exc)

    def queued():
        try:
            results.append(run(cancel))
        except BaseException as exc:  # raised in the test thread below
            errors.append(exc)
            cancel.first_check.set()  # do not wait out the bound for a check that never comes

    holder = threading.Thread(target=hold, name="holder", daemon=True)
    worker = threading.Thread(target=queued, name="queued", daemon=True)
    started = [holder]
    holder.start()
    try:
        assert held.wait(WAIT), "the holder never took the model's attention mode"
        worker.start()
        started.append(worker)
        assert cancel.first_check.wait(WAIT), "the request never checked cancellation"
        cancel.requested.set()
    finally:
        release.set()
        for thread in started:
            thread.join(WAIT)
    assert [thread.name for thread in started if thread.is_alive()] == []
    if errors:
        raise errors[0]
    assert cancel.answers[0] is False  # it passed the check made before it queued
    (traces,) = results
    return traces


def run_route(model, route, prompts, *, max_new_tokens, block_length, mask, cancel=None):
    """Run one public route with no EOS, so an uncancelled request runs to its limit."""
    if route == "diffusion":
        return diffusion_generate(
            model,
            prompts,
            max_new_tokens=max_new_tokens,
            sampling=DiffusionSampling(block_length=block_length),
            mask_token_id=mask,
            eos_token_ids=(),
            cancel=cancel,
        )
    return causal_generate_diagnostic(
        model, prompts, max_new_tokens=max_new_tokens, eos_token_ids=(), cancel=cancel
    )


def cancelled_trace(route, prompt_rows):
    """The trace of a request cancelled before its first forward, written out by hand."""
    name = "diffusion" if route == "diffusion" else "causal_diagnostic"
    return GenerationTrace((), "cancelled", 0, 0, route=name, prompt_rows=prompt_rows)


class StandInEncoder:
    """Encoder stand-in: the hidden states are the input rows; every forward is recorded."""

    def __init__(self):
        weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        self.embed_tokens = torch.nn.Embedding.from_pretrained(weight)  # no random draw
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        flags = (True, False)  # a mixed starting state, which must come back unchanged
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(diffusion_lm=f)) for f in flags]
        self.forwards = []

    def __call__(self, **kwargs):
        self.forwards.append(threading.current_thread().name)
        if kwargs["use_cache"]:
            kwargs["past_key_values"].length += int(kwargs["inputs_embeds"].shape[1])
        return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"])


class StandInCache:
    """Cache stand-in. It starts non-empty, so a path that skips the release shows."""

    def __init__(self):
        self.layers = ["not released"]
        self.length = 0

    def get_seq_length(self):
        return self.length


class StandInModel:
    """The attribute layout the generation code reads, without the released code.

    Hashable and weak-referenceable, as the mode lock needs. Its head always
    ranks token 1 first (probability above 0.9, never the mask ID 4), so an
    uncancelled request commits tokens.
    """

    MASK = 4

    def __init__(self):
        self.training = False
        self.mask_token_id = self.MASK
        self.config = SimpleNamespace(dlm_paradigm="bidirectional", max_position_embeddings=32)
        self.encoder = StandInEncoder()

    def diffusion_head(self, hidden):
        logits = torch.zeros(*hidden.shape[:-1], 5)
        logits[..., 1] = 10.0
        return logits

    def flags(self):
        return tuple(layer.self_attn.diffusion_lm for layer in self.encoder.layers)


QUEUED = {
    # One seed-only block: without the recheck it committed a token despite the cancel.
    "diffusion-block1": ("diffusion", 1, 1),
    # A longer block: without the recheck the prefill ran before the first refinement check.
    "diffusion-block4": ("diffusion", 4, 4),
    "causal-one-token": ("causal", 1, 1),
    "causal-three-tokens": ("causal", 1, 3),
}


@pytest.mark.parametrize("case", list(QUEUED))
def test_cancellation_while_queued_for_the_model_lock(monkeypatch, case):
    """Runs without the released code: an isolated encoder and cache stand in."""
    route, block_length, limit = QUEUED[case]
    model = StandInModel()
    caches = []

    def new_cache():
        caches.append(StandInCache())
        return caches[-1]

    monkeypatch.setattr(generation, "_new_cache", new_cache)
    prompts = [torch.zeros(2, 2)]
    settings = {"max_new_tokens": limit, "block_length": block_length, "mask": model.MASK}
    # Control: uncancelled, the stand-in runs forwards and commits the head's token.
    (control,) = run_route(model, route, prompts, **settings)
    assert (control.committed_ids, control.stop_reason) == ((1,) * limit, "length")
    assert len(model.encoder.forwards) == control.total_forwards > 0
    model.encoder.forwards.clear()
    caches.clear()

    traces = cancel_while_queued(
        model, lambda cancel: run_route(model, route, prompts, cancel=cancel, **settings)
    )
    assert traces == [cancelled_trace(route, prompt_rows=2)]
    assert model.encoder.forwards == []  # no forward at all, the prefill included
    assert model.flags() == (True, False)
    assert len(caches) == 1 and caches[0].layers == []
    lock = model_lock(model)
    assert lock.acquire(timeout=WAIT)  # the cancelled request left the model lock free
    lock.release()


@pytest.mark.parametrize("route", ["diffusion", "causal"])
def test_cancellation_while_queued_on_the_released_model(code, route):
    model = tiny_model(code, seed=16)
    layers = [layer.self_attn for layer in model.encoder.layers]
    layers[1].diffusion_lm = False  # a mixed starting state, which must come back unchanged
    prompts = [embed(model, prompt_ids(180, 5))]
    settings = {"max_new_tokens": 1, "block_length": 1, "mask": MASK}
    (reference,) = run_route(model, route, prompts, **settings)
    assert (len(reference.committed_ids), reference.stop_reason) == (1, "length")
    with encoder_log(model) as calls:
        traces = cancel_while_queued(
            model, lambda cancel: run_route(model, route, prompts, cancel=cancel, **settings)
        )
    assert traces == [cancelled_trace(route, prompt_rows=5)]
    assert calls == []  # no forward at all, the prefill included
    assert tuple(attn.diffusion_lm for attn in layers) == (True, False)
    assert run_route(model, route, prompts, **settings) == [reference]  # nothing inherited


@pytest.mark.parametrize("phase", ["refinement", "extension"])
def test_model_exception_restores_flags_and_releases_cache(code, phase):
    model = tiny_model(code, seed=8)
    ids = prompt_ids(100, 5)
    (reference,) = generate(model, [ids], 8, block_length=4)
    layers = [layer.self_attn for layer in model.encoder.layers]
    layers[1].diffusion_lm = False  # a mixed starting state, as a leaked flag would leave
    seen = []

    def fail(module, args):
        seen.append(current_modes(model))
        wanted = (True, True) if phase == "refinement" else (False, False)
        if len(seen) > 2 and seen[-1] == wanted:
            raise RuntimeError(f"boom during {phase}")

    handle = model.encoder.layers[1].register_forward_pre_hook(fail)
    try:
        with encoder_log(model) as calls, pytest.raises(RuntimeError, match=f"boom during {phase}"):
            generate(model, [ids], 8, block_length=4)
    finally:
        handle.remove()
    assert current_modes(model) == (True, False)
    assert_caches_released(calls)
    acquired = []

    def probe():
        lock = model_lock(model)
        got = lock.acquire(timeout=5)
        if got:
            lock.release()
        acquired.append(got)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    assert acquired == [True]  # the failed call left the model lock free
    (again,) = generate(model, [ids], 8, block_length=4)
    assert again == reference  # nothing inherited from the failure or the mixed flags
    assert current_modes(model) == (True, False)


def test_leaked_released_flags_are_not_inherited(code):
    model = tiny_model(code, seed=9)
    ids = prompt_ids(110, 6)
    (reference,) = generate(model, [ids], 8, block_length=4)
    (causal_reference,) = causal_generate_diagnostic(
        model, [embed(model, ids)], max_new_tokens=6, eos_token_ids=(EOS,)
    )
    model.ar_generate(ids[None], max_new_tokens=3)  # the released loop leaves every layer causal
    assert current_modes(model) == (False, False)
    (after_leak,) = generate(model, [ids], 8, block_length=4)
    assert after_leak == reference
    assert current_modes(model) == (False, False)
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = True
    (causal_after,) = causal_generate_diagnostic(
        model, [embed(model, ids)], max_new_tokens=6, eos_token_ids=(EOS,)
    )
    assert causal_after == causal_reference
    assert current_modes(model) == (True, True)


def test_interleaved_threads_are_serialized(code):
    model = tiny_model(code, seed=10)
    prompts = [prompt_ids(120, 4), prompt_ids(121, 7)]
    embeds = [embed(model, ids) for ids in prompts]
    solo_diffusion = generate(model, prompts, 8, block_length=4)
    solo_causal = causal_generate_diagnostic(model, embeds, max_new_tokens=6, eos_token_ids=(EOS,))
    barrier = threading.Barrier(2)
    results, errors = {}, []

    def diffusion():
        try:
            barrier.wait()
            results["diffusion"] = generate(model, prompts, 8, block_length=4)
        except Exception as exc:  # surfaced below
            errors.append(exc)

    def causal():
        try:
            barrier.wait()
            results["causal"] = causal_generate_diagnostic(
                model, embeds, max_new_tokens=6, eos_token_ids=(EOS,)
            )
        except Exception as exc:  # surfaced below
            errors.append(exc)

    with encoder_log(model, delay=0.002) as calls:
        threads = [threading.Thread(target=diffusion), threading.Thread(target=causal)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert errors == []
    assert results == {"diffusion": solo_diffusion, "causal": solo_causal}
    assert len({call.thread for call in calls}) == 2
    for call in calls:
        # Causal forwards always run with every layer causal, the rest bidirectional.
        assert call.modes == ((False, False) if call.causal else (True, True))
    # Each example (one cache) runs as one uninterrupted stretch of forwards.
    runs = []
    for call in calls:
        if not runs or runs[-1] is not call.cache:
            runs.append(call.cache)
    assert len(runs) == len(prompts) * 2
    assert len({id(cache) for cache in runs}) == len(runs)
    assert current_modes(model) == (True, True)


def boost_mask(model, *, only_first=False):
    """Make the mask ID the confident candidate at a block's last position.

    Applies to refinement forwards only (every layer bidirectional), the same
    way for the released sampler and the code under test.
    """
    state = {"calls": 0}

    def hook(module, args, output):
        if current_modes(model) != (True, True):
            return None
        state["calls"] += 1
        if only_first and state["calls"] > 1:
            return None
        output = output.clone()
        output[:, -1, MASK] += 50.0
        return output

    return model.diffusion_head.register_forward_hook(hook), state


def test_unresolved_mask_ids_are_never_committed(code):
    model = tiny_model(code, seed=11)
    ids = prompt_ids(130, 5)
    handle, state = boost_mask(model)
    try:
        released = run_released(code, model, ids, max_new_tokens=8, block_length=4)
        state["calls"] = 0
        with encoder_log(model) as calls:
            (trace,) = generate(model, [ids], 8, block_length=4)
    finally:
        handle.remove()
    assert MASK in released.generated  # the released sampler would expose mask IDs
    assert trace.committed_ids == ()
    assert (trace.stop_reason, trace.error) == ("error", "unresolved_mask")
    assert all(step.transferred == (3,) and step.candidates[-1] == MASK for step in trace.steps)
    assert_steps_match(trace, released, prompt_rows=5, block_length=4, count=4)
    assert (trace.nfe, trace.total_forwards) == (4, 5)
    assert current_modes(model) == (True, True)
    assert_caches_released(calls)


def test_predicted_mask_ids_are_refined_away(code):
    model = tiny_model(code, seed=12)
    ids = prompt_ids(140, 5)
    handle, state = boost_mask(model, only_first=True)
    try:
        released = run_released(code, model, ids, max_new_tokens=8, block_length=4)
        state["calls"] = 0
        (trace,) = generate(model, [ids], 8, block_length=4)
    finally:
        handle.remove()
    first = trace.steps[0]
    assert first.candidates[-1] == MASK and first.transferred == (3,)
    assert 3 in trace.steps[1].masked
    assert MASK not in released.generated
    assert_matches_released(trace, released, limit=8, prompt_rows=5, block_length=4)


def test_sampled_decoding_matches_released_draws(code):
    model = sharpen(tiny_model(code, seed=13), 20.0)
    ids = prompt_ids(150, 5)
    released = run_released(
        code, model, ids, max_new_tokens=8, block_length=4, temperature=0.7, seed=1234
    )
    runs = [
        generate(
            model,
            [ids],
            8,
            block_length=4,
            temperature=0.7,
            generator=torch.Generator().manual_seed(1234),
        )[0]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert_matches_released(runs[0], released, limit=8, prompt_rows=5, block_length=4)
    greedy_rng = torch.Generator().manual_seed(5)
    state = greedy_rng.get_state()
    generate(model, [ids], 8, block_length=4, generator=greedy_rng)
    assert torch.equal(greedy_rng.get_state(), state)  # greedy decoding never draws


def test_causal_diagnostic_matches_released_ar_generate(code):
    model = tiny_model(code, seed=14)
    prompts = [prompt_ids(160 + i, length) for i, length in enumerate((1, 5, 9))]
    references = []
    for ids in prompts:
        with attention_mode(model, diffusion_lm=True):
            out, nfe = model.ar_generate(ids[None], max_new_tokens=7, eos_token_id=ABSENT)
            assert current_modes(model) == (False, False)  # the released loop leaks causal flags
        references.append((out[0, ids.numel() :].tolist(), int(nfe)))
    assert all(ABSENT not in generated for generated, _ in references)
    with encoder_log(model) as calls:
        traces = causal_generate_diagnostic(
            model, [embed(model, ids) for ids in prompts], max_new_tokens=7, eos_token_ids=()
        )
    for trace, (generated, nfe) in zip(traces, references, strict=True):
        assert trace.committed_ids == tuple(generated)
        assert (trace.stop_reason, trace.nfe) == ("length", nfe)
        assert trace.route == "causal_diagnostic" and not trace.is_diffusion_run
        assert (trace.steps, trace.block_seeds) == ((), ())
    assert len(calls) == sum(trace.total_forwards for trace in traces) == 7 * len(prompts)
    assert all(call.modes == (False, False) and call.causal for call in calls)
    assert current_modes(model) == (True, True)
    assert_caches_released(calls)
    assert "diagnostic" in causal_generate_diagnostic.__doc__.lower()

    # Early EOS, checked against the released loop with that EOS. (The 5-row
    # prompt repeats one token, so the 9-row prompt supplies a fresh EOS.)
    ids, generated = prompts[2], references[2][0]
    position, eos = first_new_token(generated, 2)
    with attention_mode(model, diffusion_lm=True):
        out, nfe = model.ar_generate(ids[None], max_new_tokens=7, eos_token_id=eos)
    assert out[0, ids.numel() :].tolist() == generated[: position + 1]
    (trace,) = causal_generate_diagnostic(
        model, [embed(model, ids)], max_new_tokens=7, eos_token_ids=(eos,)
    )
    assert trace.committed_ids == tuple(generated[:position])
    assert (trace.stop_reason, trace.eos_token_id, trace.nfe) == ("eoa", eos, int(nfe))

    with encoder_log(model) as calls:
        (zero,) = causal_generate_diagnostic(
            model, [embed(model, prompts[0])], max_new_tokens=0, eos_token_ids=(EOS,)
        )
    assert calls == [] and (zero.committed_ids, zero.nfe, zero.total_forwards) == ((), 0, 0)


def test_sampling_settings_are_validated():
    assert DiffusionSampling() == DiffusionSampling(32, 0.9, 0.0, True, True)
    with pytest.raises(AttributeError):
        DiffusionSampling().block_length = 4
    for bad in (
        {"block_length": 0},
        {"block_length": True},
        {"block_length": 2.0},
        {"threshold": 1.5},
        {"threshold": float("nan")},
        {"threshold": True},
        {"temperature": -0.1},
        {"temperature": float("inf")},
        {"use_cache": False, "causal_context": False},
    ):
        with pytest.raises(ValueError):
            DiffusionSampling(**bad)
    for bad in ({"causal_context": 1}, {"use_cache": "yes"}):
        with pytest.raises(TypeError):
            DiffusionSampling(**bad)
    assert DiffusionSampling(threshold=None).threshold is None
    assert isinstance(DiffusionSampling(threshold=1).threshold, float)


def test_trace_invariants():
    trace = GenerationTrace((5, 6), "eoa", 3, 4, eos_token_id=EOS)
    assert trace.is_diffusion_run
    for bad in (
        {"stop_reason": "budget"},
        {"stop_reason": "length"},  # an EOS ID without an EOS stop
        {"total_forwards": 2},
        {"route": "linear_spec"},
        {"error": "unresolved_mask"},
        {"committed_ids": (-1,)},
    ):
        fields = {
            "committed_ids": (5, 6),
            "stop_reason": "eoa",
            "nfe": 3,
            "total_forwards": 4,
            "eos_token_id": EOS,
        }
        fields.update(bad)
        with pytest.raises(ValueError):
            GenerationTrace(**fields)
    with pytest.raises(ValueError):
        GenerationTrace((), "error", 0, 0)
    with pytest.raises(ValueError):
        GenerationTrace((), "length", 0, 0, route="causal_diagnostic", block_seeds=(3,))


def test_model_preconditions_are_checked_before_any_work():
    def stub(**changes):
        model = SimpleNamespace(
            training=False,
            config=SimpleNamespace(dlm_paradigm="bidirectional"),
            encoder=SimpleNamespace(config=SimpleNamespace(_attn_implementation="flex_attention")),
        )
        for name, value in changes.items():
            setattr(model, name, value)
        return model

    def call(model, **sampling):
        diffusion_generate(
            model,
            [],
            max_new_tokens=4,
            sampling=DiffusionSampling(**sampling),
            mask_token_id=MASK,
            eos_token_ids=(EOS,),
        )

    with pytest.raises(ValueError, match="eval"):
        call(stub(training=True))
    with pytest.raises(ValueError, match="bidirectional"):
        call(stub(config=SimpleNamespace(dlm_paradigm="block_diff")))
    with pytest.raises(ValueError, match="use_cache=False supports"):
        call(stub(), use_cache=False)
    with pytest.raises(TypeError, match="DiffusionSampling"):
        diffusion_generate(
            stub(),
            [],
            max_new_tokens=1,
            sampling={"block_length": 4},
            mask_token_id=MASK,
            eos_token_ids=(EOS,),
        )


def test_request_inputs_are_validated(code):
    model = tiny_model(code, seed=15)
    rows = embed(model, prompt_ids(170, 3))

    def call(prompts=None, **changes):
        kwargs = {
            "max_new_tokens": 4,
            "sampling": DiffusionSampling(block_length=4),
            "mask_token_id": MASK,
            "eos_token_ids": (EOS,),
        }
        kwargs.update(changes)
        return diffusion_generate(model, [rows] if prompts is None else prompts, **kwargs)

    assert call(prompts=[]) == []
    cases = [
        (TypeError, {"prompts": rows}),
        (TypeError, {"prompts": [rows.tolist()]}),
        (ValueError, {"prompts": [rows[:0]]}),
        (ValueError, {"prompts": [rows[:, :10]]}),
        (ValueError, {"prompts": [rows[0]]}),
        (ValueError, {"prompts": [rows.double()]}),
        (ValueError, {"prompts": [torch.full_like(rows, float("nan"))]}),
        (ValueError, {"prompts": [rows.to("meta")]}),
        (ValueError, {"max_new_tokens": -1}),
        (ValueError, {"max_new_tokens": True}),
        (ValueError, {"max_new_tokens": 1022}),  # 3 rows + 1024 rounded positions > 1024
        (ValueError, {"mask_token_id": 99}),
        (TypeError, {"mask_token_id": 100.0}),
        (ValueError, {"eos_token_ids": (MASK,)}),
        (ValueError, {"eos_token_ids": (EOS, EOS)}),
        (ValueError, {"eos_token_ids": (128,)}),
        (TypeError, {"eos_token_ids": EOS}),
        (ValueError, {"sampling": DiffusionSampling(block_length=4, temperature=0.5)}),
        (TypeError, {"generator": 7}),
        (TypeError, {"record_steps": 1}),
        (TypeError, {"cancel": 3}),
    ]
    for error, changes in cases:
        with pytest.raises(error):
            call(**changes)
    model.train()
    with pytest.raises(ValueError, match="eval"):
        call()
    with pytest.raises(ValueError, match="eval"):
        causal_generate_diagnostic(model, [rows], max_new_tokens=2, eos_token_ids=())


def test_import_stays_free_of_transformers():
    probe = (
        "import sys; import src.backends.nemotron_generation; print('transformers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
