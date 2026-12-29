"""Native Nemotron diffusion generation, checked against the released samplers.

The oracles are the pinned released ``generate`` and ``ar_generate`` running on
the same tiny random FP32 model. Per-step records come from the released
``_get_transfer_index`` (wrapped through the released module's own globals),
cache lengths from the released model's own forwards and block seeds from the
released output. No expected value is computed by
``src.backends.nemotron_generation``. Tests that run without the released code
use stand-in models with hand-written expectations (the released seed draws,
the diagnostic's raw IDs, non-finite logits in each phase).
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
TOL64 = {"rtol": 1e-10, "atol": 1e-12}  # FP64 runs: tighter than the P0.1 bounds in TOL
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
    rng_state: torch.Tensor | None = None  # the global RNG state the call left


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
    rng_state=None,
):
    """Run the released ``generate`` on one token prompt, recording every step.

    The budget is rounded up to whole blocks first, because the released
    sampler asserts it. Flags are restored afterwards whatever it leaves.
    ``rng_state`` (left by an earlier call) or ``seed`` sets the RNG first, and
    the state the call leaves is returned, so successive calls can share one
    RNG. The caller's own RNG state is never changed.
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
                if rng_state is not None:
                    torch.set_rng_state(rng_state)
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
                final_state = torch.get_rng_state()
    finally:
        handle.remove()
    assert len(prefixes) == len(steps)
    for step, prefix in zip(steps, prefixes, strict=True):
        step.prefix_length = prefix
    return Released(out[0, ids.numel() :].tolist(), int(nfe), steps, final_state)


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


def strict_bound_report(pairs, *, rtol, atol):
    """Compare ``(name, candidate, reference)`` tensors with ``atol + rtol * |reference|``.

    Returns what a supplemental (non-gating) comparison reports: the verdict,
    the mismatch count, the count of non-finite residuals, the largest
    residual with the reference and candidate at that entry, and the entry
    furthest over (or nearest to) its bound. A non-finite residual is never
    within its bound, so once one occurs, both maxima name the first one (in
    pair order, then flat index) instead of any finite entry.
    """
    mismatches = elements = non_finite = 0
    worst = {}
    for name, got, want in pairs:
        got, want = got.detach().double(), want.detach().double()
        residual = (got - want).abs()
        bound = atol + rtol * want.abs()
        ratio = residual / bound
        # A NaN or infinite residual is never within its bound.
        bad = ~torch.isfinite(residual)
        mismatches += int((bad | (residual > bound)).sum())
        elements += residual.numel()
        first_bad = non_finite == 0 and bool(bad.any())
        non_finite += int(bad.sum())
        for key, values in (("max_residual", residual), ("max_residual_over_bound", ratio)):
            if first_bad:  # outranks every finite entry, before or after it
                index = int(bad.flatten().nonzero()[0])
            elif non_finite:  # an earlier non-finite entry stays named
                continue
            else:
                index = int(values.argmax())
            value = float(values.flatten()[index])
            if first_bad or key not in worst or value > worst[key][key]:
                where = torch.unravel_index(torch.tensor(index), values.shape)
                worst[key] = {
                    key: value,
                    "at": f"{name}[{', '.join(str(int(i)) for i in where)}]",
                    "residual": float(residual.flatten()[index]),
                    "reference": float(want.flatten()[index]),
                    "candidate": float(got.flatten()[index]),
                }
    return {
        "bound": f"rtol={rtol:g}, atol={atol:g}",
        "verdict": "PASS" if mismatches == 0 else "FAIL",
        "mismatches": mismatches,
        "non_finite": non_finite,
        "elements": elements,
        **worst,
    }


def test_the_strict_bound_report_fails_on_non_finite_values():
    inf, nan = float("inf"), float("nan")
    finite = torch.tensor([1.0, 2.0])
    assert strict_bound_report([("x", finite, finite.clone())], **TOL)["verdict"] == "PASS"
    for got, want, mismatches in (
        ([nan, 2.0], [1.0, 2.0], 1),
        ([inf, 2.0], [1.0, 2.0], 1),
        ([1.0, 2.0], [1.0, inf], 1),
        ([inf, -inf], [inf, -inf], 2),
        ([nan, nan], [nan, nan], 2),
    ):
        report = strict_bound_report([("x", torch.tensor(got), torch.tensor(want))], **TOL)
        assert (report["verdict"], report["mismatches"]) == ("FAIL", mismatches), (got, want)


@pytest.mark.parametrize(
    "pairs, at, entry, counts",
    [
        pytest.param(
            [("finite", [1.0], [1.0]), ("nan", [torch.nan], [1.0])],
            "nan[0]",
            (torch.nan, torch.nan, torch.nan, 1.0),
            (1, 1, 2),
            id="finite-then-nan",
        ),
        pytest.param(
            [("nan", [torch.nan], [1.0]), ("finite", [1.0, 9.0], [1.0, 2.0])],
            "nan[0]",
            (torch.nan, torch.nan, torch.nan, 1.0),
            (2, 1, 3),
            id="nan-then-finite",
        ),
        pytest.param(
            [("finite", [5.0], [1.0]), ("plus", [2.0, torch.inf], [2.0, 3.0])],
            "plus[1]",
            (torch.inf, torch.inf, torch.inf, 3.0),
            (2, 1, 3),
            id="plus-inf",
        ),
        pytest.param(
            [
                ("finite", [[1.0, 1.0]], [[1.0, 3.0]]),
                ("minus", [[0.0, 0.0], [-torch.inf, 0.0]], [[0.0, 0.0], [0.0, 0.0]]),
            ],
            "minus[1, 0]",
            (torch.inf, torch.inf, -torch.inf, 0.0),
            (2, 1, 6),
            id="minus-inf",
        ),
        pytest.param(
            [("finite", [3.0], [1.0]), ("reference", [1.0], [torch.inf])],
            "reference[0]",
            (torch.inf, torch.nan, 1.0, torch.inf),  # an infinite bound: inf / inf
            (2, 1, 2),
            id="infinite-reference",
        ),
        pytest.param(
            [
                ("finite", [4.0], [1.0]),
                ("first", [torch.nan], [0.0]),
                ("second", [torch.inf], [0.0]),
            ],
            "first[0]",
            (torch.nan, torch.nan, torch.nan, 0.0),
            (3, 2, 3),
            id="first-of-two",
        ),
    ],
)
def test_the_strict_bound_report_names_the_first_non_finite_entry(pairs, at, entry, counts):
    # Worked out by hand from the inputs: ``entry`` is (residual, residual over
    # bound, candidate, reference) at ``at``, and ``counts`` is (mismatches,
    # non-finite residuals, elements). Both maxima must name that entry, never a
    # finite one, whichever order the pairs come in.
    report = strict_bound_report(
        [(name, torch.tensor(got), torch.tensor(want)) for name, got, want in pairs], **TOL
    )
    assert report["verdict"] == "FAIL"
    assert (report["mismatches"], report["non_finite"], report["elements"]) == counts
    residual, ratio, candidate, reference = entry
    for key, maximum in (("max_residual", residual), ("max_residual_over_bound", ratio)):
        worst = report[key]
        assert worst["at"] == at, key
        torch.testing.assert_close(
            torch.tensor(
                [worst[key], worst["residual"], worst["candidate"], worst["reference"]],
                dtype=torch.float64,
            ),
            torch.tensor([maximum, residual, candidate, reference], dtype=torch.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            msg=lambda text, key=key: f"{key}: {text}",
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize(
    "seed, scale, block_length, max_new_tokens",
    [(0, 1.0, 4, 12), (1, 100.0, 4, 12), (0, 1.0, 32, 40)],
)
def test_full_recomputation_matches_the_cache(
    code, record_property, attn, seed, scale, block_length, max_new_tokens, dtype
):
    """Full recomputation against the cache, both runs in one precision.

    Gating: the discrete trace is exact, and every head input (hidden state),
    confidence and raw logit is within ``TOL`` (the P0.1 bounds) in FP32 and
    within ``TOL64`` in FP64. One FP32 case is the exception: sharpening
    multiplies the head weight, so the x100 head multiplies the float32
    rounding gap of its input too. Measured raw-logit gaps: up to 1.9e-5 with
    the x100 head (26 of 3456 logits over ``TOL``, sdpa and eager alike),
    1.9e-7 to 2.4e-7 at unit scale, and exactly 0.0 in FP64. For the x100 head the gating raw-logit
    check is therefore the FP64 run. The FP32 x100 run only records a
    supplemental, non-gating observable: the strict-bound report of its raw
    logits (property ``supplemental_fp32_raw_logits``, printed; see it with
    ``-rP`` or ``--junitxml``) and the logits divided by the head scale,
    checked at ``TOL``.
    """
    model = sharpen(tiny_model(code, seed=seed, attn_implementation=attn).to(dtype), scale)
    tol = TOL if dtype == torch.float32 else TOL64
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
        torch.testing.assert_close(
            torch.tensor(a.confidences, dtype=torch.float64),
            torch.tensor(b.confidences, dtype=torch.float64),
            **tol,
        )
    assert len(heads[False]) == len(heads[True])
    logits = []
    for index, ((hidden, got), (cached_hidden, want)) in enumerate(
        zip(heads[False], heads[True], strict=True)
    ):
        # Measured FP32 head-input gap: at most 9.5e-7 (sdpa and eager alike); 0.0 in FP64.
        torch.testing.assert_close(hidden, cached_hidden, **tol)
        logits.append((f"head call {index}", got, want))
    if dtype == torch.float64 or scale == 1.0:
        for name, got, want in logits:  # gating: raw logits at the strict bound
            torch.testing.assert_close(
                got, want, **tol, msg=lambda text, name=name: f"{name}: {text}"
            )
        return
    # SUPPLEMENTAL, NON-GATING (FP32, x100 head): the raw logits are reported, not
    # gated (the FP64 run of this case gates them); the scaled logits are checked.
    report = strict_bound_report(logits, **TOL)
    record_property("supplemental_fp32_raw_logits", report)
    print(f"SUPPLEMENTAL (non-gating) FP32 x{scale:g} raw logits, recompute vs cache: {report}")
    for _, got, want in logits:
        torch.testing.assert_close(got / scale, want / scale, **TOL)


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


def assert_lock_free(model):
    """Acquire the model lock from another thread, which a lock left held would block."""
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
    assert acquired == [True]


CAUSAL_FLAGS, BIDIRECTIONAL_FLAGS = (False, False), (True, True)


class PoisonedHeadModel(StandInModel):
    """Stand-in whose head returns NaN at one call (counted from 1); each call's flags are kept.

    Otherwise only token 1 has any probability (every other logit is -1e4), so
    greedy and sampled decoding alike commit token 1 everywhere.
    """

    def __init__(self, poison):
        super().__init__()
        self.poison = poison
        self.head_flags = []

    def diffusion_head(self, hidden):
        self.head_flags.append(self.flags())
        logits = torch.full((*hidden.shape[:-1], 5), -1e4)
        logits[..., 1] = 0.0
        if len(self.head_flags) == self.poison:
            logits = torch.full_like(logits, float("nan"))
        return logits


NONFINITE = {
    # Head calls with block length 2 and three blocks: 1 prefill, 2 refine block 0,
    # 3 extend block 0, 4 refine block 1, 5 extend block 1, 6 refine block 2 and,
    # only when sampled, 7 extend block 2 (its next seed is drawn and discarded).
    # case: (route, temperature, NaN head call, its flags, kept tokens, nfe, seeds, steps)
    "diffusion-prefill": ("diffusion", 0.0, 1, CAUSAL_FLAGS, 0, 0, 0, 0),
    "diffusion-refinement": ("diffusion", 0.0, 4, BIDIRECTIONAL_FLAGS, 2, 3, 2, 1),
    "diffusion-extension": ("diffusion", 0.0, 5, CAUSAL_FLAGS, 4, 4, 2, 2),
    "diffusion-sampled-last-extension": ("diffusion", 1.0, 7, CAUSAL_FLAGS, 6, 6, 3, 3),
    # The diagnostic with three tokens: 1 prefill, then one call per decode forward.
    "causal-prefill": ("causal", 0.0, 1, CAUSAL_FLAGS, 0, 0, 0, 0),
    "causal-decode": ("causal", 0.0, 2, CAUSAL_FLAGS, 1, 1, 0, 0),
}


@pytest.mark.parametrize("case", list(NONFINITE))
def test_nonfinite_logits_stop_with_the_committed_prefix(monkeypatch, case):
    """Runs without the released code: finite inputs, then NaN logits from one head call."""
    route, temperature, poison, flags, kept, nfe, seeds, steps = NONFINITE[case]
    caches = []

    def new_cache():
        caches.append(StandInCache())
        return caches[-1]

    monkeypatch.setattr(generation, "_new_cache", new_cache)
    model = PoisonedHeadModel(poison)
    prompts = [torch.zeros(2, 2)]
    if route == "diffusion":
        (trace,) = diffusion_generate(
            model,
            prompts,
            max_new_tokens=6,
            sampling=DiffusionSampling(block_length=2, temperature=temperature),
            mask_token_id=model.MASK,
            eos_token_ids=(),
            generator=torch.Generator().manual_seed(0),
            record_steps=True,
        )
    else:
        (trace,) = causal_generate_diagnostic(model, prompts, max_new_tokens=3, eos_token_ids=())
    assert len(model.head_flags) == poison and model.head_flags[-1] == flags
    assert (trace.stop_reason, trace.error) == ("error", "nonfinite_logits")
    assert trace.eos_token_id is None
    assert trace.committed_ids == (1,) * kept  # only what was decoded before the NaN
    assert (trace.nfe, trace.total_forwards) == (nfe, nfe + 1)
    assert (trace.block_seeds, len(trace.steps)) == ((1,) * seeds, steps)
    assert not trace.is_valid_answer
    assert model.flags() == (True, False)  # the mixed starting flags came back
    assert len(caches) == 1 and caches[0].layers == []  # the cache was released
    assert_lock_free(model)


def poison_head(model, *, flags, call):
    """Make the ``call``-th head output (counted from 1) under ``flags`` NaN."""
    seen = []

    def hook(module, args, output):
        if current_modes(model) != flags:
            return None
        seen.append(flags)
        return torch.full_like(output, float("nan")) if len(seen) == call else None

    return model.diffusion_head.register_forward_hook(hook)


@pytest.mark.parametrize("phase", ["prefill", "refinement", "extension", "sampled-last-extension"])
def test_nonfinite_logits_on_the_released_model_keep_the_committed_prefix(code, phase):
    model = tiny_model(code, seed=18)
    ids = prompt_ids(190, 5)
    sampled = {"temperature": 0.7} if phase == "sampled-last-extension" else {}
    # Greedy runs ignore the seed; with this one the sampled run draws neither
    # ABSENT (which would end it as an EOS) nor MASK, as asserted below.
    seed = 1235
    clean = run_released(
        code, model, ids, max_new_tokens=12, block_length=4, eos=ABSENT, seed=seed, **sampled
    )
    generated = clean.generated
    assert len(generated) == 12 and ABSENT not in generated and MASK not in generated
    refinements = [
        sum(step.prefix_length == 5 + 4 * block for step in clean.steps) for block in range(3)
    ]
    assert refinements[1] >= 2
    first, second = refinements[:2]
    # Released run without the NaN: identical up to the poisoned forward.
    # phase: (flags of the NaN head call, its index under them, kept tokens, nfe, seeds, steps)
    stops = {
        "prefill": (CAUSAL_FLAGS, 1, 0, 0, 0, 0),
        # Block 1's second refinement: block 0 is kept, block 1's first token is not.
        "refinement": (BIDIRECTIONAL_FLAGS, first + 2, 4, first + 3, 2, first + 1),
        "extension": (CAUSAL_FLAGS, 3, 8, first + second + 2, 2, first + second),  # block 1's
        # Block 2's extension: its next seed is drawn and discarded, so its logits are checked.
        "sampled-last-extension": (CAUSAL_FLAGS, 4, 12, clean.nfe, 3, len(clean.steps)),
    }
    flags, call, kept, nfe, seeds, steps = stops[phase]
    layers = [layer.self_attn for layer in model.encoder.layers]
    layers[1].diffusion_lm = False  # a mixed starting state, which must come back unchanged
    handle = poison_head(model, flags=flags, call=call)
    try:
        with encoder_log(model) as calls:
            (trace,) = generate(
                model,
                [ids],
                12,
                block_length=4,
                eos_token_ids=(ABSENT,),
                generator=torch.Generator().manual_seed(seed),
                **sampled,
            )
    finally:
        handle.remove()
    assert (trace.stop_reason, trace.error) == ("error", "nonfinite_logits")
    assert trace.eos_token_id is None
    assert trace.committed_ids == tuple(generated[:kept])
    assert (trace.nfe, trace.total_forwards) == (nfe, nfe + 1)
    assert trace.block_seeds == tuple(generated[::4][:seeds])
    assert_steps_match(trace, clean, prompt_rows=5, block_length=4, count=steps)
    assert len(calls) == trace.total_forwards
    assert current_modes(model) == (True, False)
    assert_caches_released(calls)
    assert_lock_free(model)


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
    generators = [torch.Generator().manual_seed(1234) for _ in range(2)]
    runs = [
        generate(model, [ids], 8, block_length=4, temperature=0.7, generator=generator)[0]
        for generator in generators
    ]
    assert runs[0] == runs[1]
    assert_matches_released(runs[0], released, limit=8, prompt_rows=5, block_length=4)
    # The last block's next seed is drawn too, so the generator ends where the
    # released call leaves the RNG.
    assert torch.equal(generators[0].get_state(), released.rng_state)
    greedy_rng = torch.Generator().manual_seed(5)
    state = greedy_rng.get_state()
    generate(model, [ids], 8, block_length=4, generator=greedy_rng)
    assert torch.equal(greedy_rng.get_state(), state)  # greedy decoding never draws


SUCCESSIVE = {
    "block4": {"block_length": 4, "max_new_tokens": 8},
    "block1-seed-only": {"block_length": 1, "max_new_tokens": 3},
    "default32-short": {"block_length": 32, "max_new_tokens": 5},
}


@pytest.mark.parametrize("case", list(SUCCESSIVE))
def test_examples_sharing_a_generator_match_successive_released_calls(code, case):
    limit, block_length = SUCCESSIVE[case]["max_new_tokens"], SUCCESSIVE[case]["block_length"]
    model = sharpen(tiny_model(code, seed=13), 20.0)
    prompts = [prompt_ids(150 + i, length) for i, length in enumerate((5, 3, 7))]
    references, state = [], None
    for ids in prompts:
        # One RNG: the first call is seeded, each later one starts where the last left it.
        references.append(
            run_released(
                code,
                model,
                ids,
                max_new_tokens=limit,
                block_length=block_length,
                temperature=0.7,
                seed=1234 if state is None else None,
                rng_state=state,
            )
        )
        state = references[-1].rng_state
    generator = torch.Generator().manual_seed(1234)
    traces = generate(
        model, prompts, limit, block_length=block_length, temperature=0.7, generator=generator
    )
    for trace, released, ids in zip(traces, references, prompts, strict=True):
        assert_matches_released(
            trace, released, limit=limit, prompt_rows=ids.numel(), block_length=block_length
        )
    assert torch.equal(generator.get_state(), state)


def test_an_example_stopped_by_eos_leaves_the_generator_as_released(code):
    model = sharpen(tiny_model(code, seed=13), 20.0)
    prompts = [prompt_ids(150, 5), prompt_ids(151, 3)]
    sampled = {"max_new_tokens": 12, "block_length": 4, "temperature": 0.7}
    free = run_released(code, model, prompts[0], eos=ABSENT, seed=1234, **sampled)
    assert ABSENT not in free.generated
    position, eos = first_new_token(free.generated, 1)
    assert position < 8  # the EOS block is not the last block
    first = run_released(code, model, prompts[0], eos=eos, seed=1234, **sampled)
    assert first.generated == free.generated[: position + 1]
    second = run_released(code, model, prompts[1], eos=eos, rng_state=first.rng_state, **sampled)
    generator = torch.Generator().manual_seed(1234)
    traces = generate(
        model,
        prompts,
        12,
        block_length=4,
        temperature=0.7,
        generator=generator,
        eos_token_ids=(eos,),
    )
    assert (traces[0].stop_reason, traces[0].eos_token_id) == ("eoa", eos)
    for trace, released, ids in zip(traces, (first, second), prompts, strict=True):
        assert (trace.committed_ids, trace.stop_reason) == expected(
            released.generated, 12, eos_ids=(eos,)
        )
        assert trace.nfe == released.nfe
        assert trace.block_seeds == tuple(released.generated[::4])
        assert_steps_match(trace, released, prompt_rows=ids.numel(), block_length=4)
    # The EOS block's next seed is drawn before the released EOS return, so the
    # second example starts where the released calls leave the RNG.
    assert torch.equal(generator.get_state(), second.rng_state)


# The review's counterexample logits; mask ID 4 is never drawn.
REVIEW_LOGITS = (0.0, 0.2, 0.4, 0.6, -100.0)


class ConstantHeadModel(StandInModel):
    """Stand-in whose head gives one fixed logit row at every position; calls are counted."""

    def __init__(self, logits):
        super().__init__()
        self.row = torch.tensor(logits, dtype=torch.float32)
        self.head_calls = 0

    def diffusion_head(self, hidden):
        self.head_calls += 1
        return self.row.expand(*hidden.shape[:-1], self.row.numel()).clone()


def released_seed_draws(generator, logits, *, examples, blocks, eos=None):
    """The released draws for one-token blocks at temperature 1, written out by hand.

    Every token is a seed: one draw after the prefill, then one after each
    block's extension (the last block's included), before the EOS check that
    may end the example.
    """
    probabilities = torch.softmax(torch.tensor([logits], dtype=torch.float32), dim=-1)

    def draw():
        return int(torch.multinomial(probabilities, num_samples=1, generator=generator))

    outputs = []
    for _ in range(examples):
        seed, tokens = draw(), []
        for _ in range(blocks):
            tokens.append(seed)
            seed = draw()
            if tokens[-1] == eos:
                break
        outputs.append(tokens)
    return outputs


SEED_DRAWS = {
    # The review's counterexample: budget 1, no EOS, two examples on one generator.
    "two-examples": {"examples": 2, "blocks": 1, "eos": None},
    # Token 3 is the likeliest draw (p = 0.33), so some examples stop on it early.
    "eos-stops": {"examples": 4, "blocks": 4, "eos": 3},
}


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("case", list(SEED_DRAWS))
def test_a_shared_generator_follows_the_released_seed_draws(monkeypatch, case, seed):
    """Runs without the released code: the expected draws are written out by hand."""
    monkeypatch.setattr(generation, "_new_cache", StandInCache)
    settings = SEED_DRAWS[case]
    eos_ids = () if settings["eos"] is None else (settings["eos"],)
    oracle = torch.Generator().manual_seed(seed)
    outputs = released_seed_draws(
        oracle,
        REVIEW_LOGITS,
        examples=settings["examples"],
        blocks=settings["blocks"],
        eos=settings["eos"],
    )
    model = ConstantHeadModel(REVIEW_LOGITS)
    generator = torch.Generator().manual_seed(seed)
    traces = diffusion_generate(
        model,
        [torch.zeros(2, 2)] * settings["examples"],
        max_new_tokens=settings["blocks"],
        sampling=DiffusionSampling(block_length=1, temperature=1.0),
        mask_token_id=model.MASK,
        eos_token_ids=eos_ids,
        generator=generator,
    )
    for trace, tokens in zip(traces, outputs, strict=True):
        assert (trace.committed_ids, trace.stop_reason) == expected(
            tokens, settings["blocks"], eos_ids
        )
        assert (trace.nfe, trace.block_seeds) == (len(tokens), tuple(tokens))
    # Each example's last seed is drawn and discarded, so the generator ends
    # where the released draws leave it.
    assert torch.equal(generator.get_state(), oracle.get_state())
    if eos_ids:
        assert any(trace.stop_reason == "eoa" for trace in traces[:-1])


def test_greedy_decoding_draws_nothing_and_skips_the_last_seed(monkeypatch):
    """Runs without the released code: only a sampled last block computes its next seed."""
    monkeypatch.setattr(generation, "_new_cache", StandInCache)
    for temperature, last_seed in ((0.0, 0), (1.0, 1)):
        model = ConstantHeadModel(REVIEW_LOGITS)
        generator = torch.Generator().manual_seed(0)
        state = generator.get_state()
        (trace,) = diffusion_generate(
            model,
            [torch.zeros(2, 2)],
            max_new_tokens=3,
            sampling=DiffusionSampling(block_length=1, temperature=temperature),
            mask_token_id=model.MASK,
            eos_token_ids=(),
            generator=generator,
        )
        # Every extension forward runs as released; the head runs for the prefill,
        # the two seeds that are used and, only when sampled, the last one.
        assert (trace.nfe, trace.total_forwards) == (3, 4)
        assert model.head_calls == 3 + last_seed
        if temperature == 0.0:
            assert trace.committed_ids == (3, 3, 3)  # the argmax of every row
            assert torch.equal(generator.get_state(), state)  # greedy decoding never draws


class ReleasedSelf:
    """What the released ``generate`` reads from ``self``, with one fixed logit row everywhere."""

    def __init__(self, logits):
        self.config = SimpleNamespace(eos_token_id=None)
        self.mask_token_id = StandInModel.MASK
        attention = SimpleNamespace(diffusion_lm=True)
        self.encoder = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
        self.row = torch.tensor(logits, dtype=torch.float32)

    def __call__(self, ids, past_key_values=None, **kwargs):
        logits = self.row.expand(*ids.shape, self.row.numel()).clone()
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


RELEASED_DRAWS = {
    # The review's counterexample: budget 1, no EOS, two examples on one RNG.
    "two-examples": {"examples": 2, "max_new_tokens": 1, "block_length": 1, "eos": None},
    "eos-stops-block1": {"examples": 4, "max_new_tokens": 4, "block_length": 1, "eos": 3},
    # Two-token blocks: each block's Gumbel draws come between its seed draws.
    "eos-stops-block2": {"examples": 3, "max_new_tokens": 6, "block_length": 2, "eos": 3},
}


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("case", list(RELEASED_DRAWS))
def test_a_shared_generator_matches_successive_released_calls_on_fixed_logits(
    code, monkeypatch, case, seed
):
    """The review's counterexample, against successive released ``generate`` calls."""
    settings = RELEASED_DRAWS[case]
    limit, length, eos = settings["max_new_tokens"], settings["block_length"], settings["eos"]
    released_self = ReleasedSelf(REVIEW_LOGITS)
    references = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(settings["examples"]):
            out, nfe = code.model_class.generate(
                released_self,
                torch.zeros(1, 2, dtype=torch.long),
                max_new_tokens=limit,
                block_length=length,
                threshold=0.9,
                temperature=1.0,
                eos_token_id=eos,
            )
            references.append((out[0, 2:].tolist(), int(nfe)))
        state = torch.get_rng_state()
    monkeypatch.setattr(generation, "_new_cache", StandInCache)
    model = ConstantHeadModel(REVIEW_LOGITS)
    generator = torch.Generator().manual_seed(seed)
    eos_ids = () if eos is None else (eos,)
    traces = diffusion_generate(
        model,
        [torch.zeros(2, 2)] * settings["examples"],
        max_new_tokens=limit,
        sampling=DiffusionSampling(block_length=length, temperature=1.0),
        mask_token_id=model.MASK,
        eos_token_ids=eos_ids,
        generator=generator,
    )
    for trace, (generated, nfe) in zip(traces, references, strict=True):
        assert (trace.committed_ids, trace.stop_reason) == expected(generated, limit, eos_ids)
        assert trace.nfe == nfe
    assert torch.equal(generator.get_state(), state)
    if eos_ids:
        assert any(trace.stop_reason == "eoa" for trace in traces[:-1])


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


def test_causal_diagnostic_marks_a_decoded_mask_id(monkeypatch):
    """Runs without the released code: the review's probe, a head ranking the mask ID first."""
    monkeypatch.setattr(generation, "_new_cache", StandInCache)
    prompts = [torch.zeros(2, 2)]

    def run(model, limit, eos_ids=()):
        (trace,) = causal_generate_diagnostic(
            model, prompts, max_new_tokens=limit, eos_token_ids=eos_ids
        )
        return trace

    masked = ConstantHeadModel([-10.0, -10.0, -10.0, -10.0, 10.0])  # mask ID 4 first
    probe = run(masked, 1)
    # Raw IDs, as the released ar_generate returns them: kept, listed, never a valid answer.
    assert (probe.committed_ids, probe.stop_reason, probe.error) == ((4,), "length", None)
    assert probe.mask_positions == (0,)
    assert not probe.is_valid_answer and not probe.is_diffusion_run
    longer = run(masked, 3, (2,))
    assert (longer.committed_ids, longer.mask_positions) == ((4, 4, 4), (0, 1, 2))
    assert not longer.is_valid_answer
    # Control: a head ranking token 1 first gives a valid diagnostic answer.
    clean = run(ConstantHeadModel([-10.0, 10.0, -10.0, -10.0, -10.0]), 1)
    assert (clean.committed_ids, clean.mask_positions, clean.is_valid_answer) == ((1,), (), True)


def test_causal_diagnostic_keeps_raw_mask_ids_as_released(code):
    model = tiny_model(code, seed=14)
    ids = prompt_ids(165, 4)
    state = {"calls": 0}

    def boost(module, args, output):
        state["calls"] += 1
        if state["calls"] != 2:
            return None
        output = output.clone()
        output[..., MASK] += 50.0  # the second decoded token is the mask ID
        return output

    handle = model.diffusion_head.register_forward_hook(boost)
    try:
        with attention_mode(model, diffusion_lm=True):
            out, nfe = model.ar_generate(ids[None], max_new_tokens=3, eos_token_id=ABSENT)
        state["calls"] = 0
        (trace,) = causal_generate_diagnostic(
            model, [embed(model, ids)], max_new_tokens=3, eos_token_ids=()
        )
    finally:
        handle.remove()
    generated = out[0, ids.numel() :].tolist()
    # The released loop returns the mask ID and feeds it back like any token.
    assert generated[1] == MASK and MASK not in (generated[0], generated[2])
    assert (trace.committed_ids, trace.stop_reason, trace.nfe) == (tuple(generated), "length", nfe)
    assert trace.mask_positions == (1,)
    assert not trace.is_valid_answer and not trace.is_diffusion_run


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

    # Only the causal diagnostic keeps mask IDs, and it lists every one of them.
    diagnostic = {
        "committed_ids": (4, 1, 4),
        "stop_reason": "length",
        "nfe": 3,
        "total_forwards": 3,
        "route": "causal_diagnostic",
    }
    flagged = GenerationTrace(**diagnostic, mask_positions=(0, 2))
    assert not flagged.is_valid_answer and not flagged.is_diffusion_run
    assert GenerationTrace(**diagnostic).is_valid_answer
    assert trace.is_valid_answer
    assert not GenerationTrace((1,), "error", 1, 2, error="nonfinite_logits").is_valid_answer
    assert not GenerationTrace((), "cancelled", 0, 0).is_valid_answer
    for bad in (
        {"route": "diffusion"},  # a diffusion answer never holds a mask ID
        {"mask_positions": (2, 0)},
        {"mask_positions": (0, 0, 2)},
        {"mask_positions": (0,)},  # misses position 2
        {"mask_positions": (0, 1)},  # positions 0 and 1 hold different IDs
        {"mask_positions": (0, 3)},  # past the answer
        {"mask_positions": (-1, 0)},
        {"mask_positions": (0.0, 2)},
        {"mask_positions": (False, 2)},
    ):
        fields = dict(diagnostic, mask_positions=(0, 2))
        fields.update(bad)
        with pytest.raises(ValueError):
            GenerationTrace(**fields)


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
