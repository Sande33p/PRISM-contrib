"""The native block sampler against the frozen U2 text runtime, call for call.

Both runtimes drive separate instances of the text-runtime tests' synthetic
``TinyModel`` through ``U2ReferenceAdapter``. Without prefix rows,
``generate_blocks`` must make exactly the forwards ``U2TextRuntime`` makes and
return equal receipts. With prefix rows only the documented layout may differ:
observation rows come first, their positions are counted, every text row reads
them and they read no text. Synthetic CPU logits only; nothing here is
checkpoint or model parity.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace

import pytest
import torch
from src.backends.u2_reference import ExecutionControl, U2ReferenceAdapter
from src.backends.u2_text_runtime import U2TextRuntime
from src.sampling.block_diffusion import (
    SamplerTokens,
    generate_blocks,
    prefix_attention,
    transfer_quota,
)

from test_u2_preflight import bundle as _bundle_fixture
from test_u2_text_runtime import BOA, EOA, M, TinyModel, request, row_logits
from test_u2_text_runtime import report as _report_fixture

bundle = _bundle_fixture
report = _report_fixture


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SamplerRuntime:
    """The native sampler as a reference runtime over a synthetic text-runtime model."""

    def __init__(self, model, prefix_rows=0):
        self.model = model.eval()
        self.identity = model.spec.identity
        self.prefix_rows = prefix_rows
        self.inputs = []
        vocab = self.identity.vocab_size
        self.tokens = SamplerTokens(
            boa=BOA,
            eoa=EOA,
            mask=M,
            vocab_size=vocab,
            prompt_vocab_size=model.spec.prompt_vocab_size or vocab,
        )

    def step(self, inputs):
        self.inputs.append(
            {
                f.name: (
                    getattr(inputs, f.name).clone()
                    if isinstance(getattr(inputs, f.name), torch.Tensor)
                    else getattr(inputs, f.name)
                )
                for f in fields(inputs)
            }
        )
        p = inputs.prefix_rows
        if p == 0:
            return self.model(
                inputs.text_ids,
                inputs.type_ids,
                attention_mask=inputs.attention_mask,
                infer_mmu=True,
                is_clean=inputs.is_clean,
                position_ids=inputs.position_ids,
            )
        # The text-runtime model sees only the text rows, at their unshifted positions.
        return self.model(
            inputs.text_ids,
            inputs.type_ids[:, p:],
            attention_mask=inputs.attention_mask[:, :, p:, p:],
            infer_mmu=True,
            is_clean=inputs.is_clean[:, p:],
            position_ids=inputs.position_ids[:, p:] - p,
        )

    def generate(self, req, control):
        spec = self.model.spec
        return generate_blocks(
            req,
            control,
            self.step,
            tokens=self.tokens,
            prefix_rows=self.prefix_rows,
            capacity=spec.max_position_embeddings,
            dtype=spec.dtype,
            device=spec.device,
        )


def reference_adapter(report, operation=None, model=None):
    model = model if model is not None else TinyModel(report, operation)
    return model, U2ReferenceAdapter(U2TextRuntime(model, preflight=report))


def sampler_adapter(report, operation=None, prefix_rows=0, model=None):
    model = model if model is not None else TinyModel(report, operation)
    runtime = SamplerRuntime(model, prefix_rows)
    return model, U2ReferenceAdapter(runtime), runtime


def assert_same_calls(expected, actual):
    assert len(actual) == len(expected)
    for want, got in zip(expected, actual, strict=True):
        assert want.keys() == got.keys()
        for key, value in want.items():
            if isinstance(value, torch.Tensor):
                assert got[key].dtype == value.dtype, key
                assert torch.equal(got[key], value), key
            else:
                assert got[key] == value, key


def fixed(tokens, wins=None):
    def operation(model, n):
        return row_logits(n, model.spec.identity.vocab_size, tokens, wins)

    return operation


def eoa_after_first_block(model, n):
    ids = [EOA, 7] if len(model.calls) > 2 else None
    return row_logits(n, model.spec.identity.vocab_size, ids)


def ties(model, n):
    return row_logits(n, model.spec.identity.vocab_size, [1] * n, [0] * n)


def float64_rank(model, n):
    # Both winning probabilities round to 1 in float32 but differ in float64.
    strong = 1 - int(torch.topk(torch.ones(2), k=1).indices[0])
    logits = row_logits(n, model.spec.identity.vocab_size, [1, 2], [20, 20])
    logits[strong, strong + 1] = 21
    return logits


def shifted_confidence(model, n):
    logits = row_logits(n, model.spec.identity.vocab_size, [1, 2, 3, 1, 2], [2, 4, 1, 5, 3])
    logits[2] += 100
    if len(model.calls) == 2:
        logits[1, 3] = 20
        logits[3, 2] = 20
        logits[4, 1] = 20
    return logits


def raise_on_third(model, n):
    if len(model.calls) == 3:
        raise RuntimeError("private failure")
    return row_logits(n, model.spec.identity.vocab_size)


def invalid_on(call, bad):
    def operation(model, n):
        logits = row_logits(n, model.spec.identity.vocab_size)
        if len(model.calls) != call:
            return logits
        if bad == "nan":
            logits[0, 0] = torch.nan
            return logits
        if bad == "shape":
            return logits[None]
        return logits.double()

    return operation


SCENARIOS = {
    "default": (None, {}),
    "max-seed": (None, {"seed": 2**64 - 1}),
    "zero-quota": (None, {"max_new_tokens": 3, "block_size": 2, "steps_per_block": 4}),
    "one-step": (None, {"max_new_tokens": 4, "block_size": 4, "steps_per_block": 1}),
    "short-tail": (None, {"max_new_tokens": 7, "block_size": 3, "steps_per_block": 2}),
    "row-per-step": (None, {"max_new_tokens": 6, "block_size": 6, "steps_per_block": 6}),
    "budget-1": (None, {"max_model_calls": 1}),
    "budget-3": (None, {"max_model_calls": 3}),
    "eoa-first": (fixed([EOA, 7, 8], [8, 6, 6]), {"max_new_tokens": 3, "max_model_calls": 2}),
    "eoa-middle": (fixed([7, EOA, 8], [6, 8, 6]), {"max_new_tokens": 3}),
    "eoa-repeated": (fixed([7, EOA, EOA], [6, 8, 8]), {"max_new_tokens": 3}),
    "eoa-only-later": (eoa_after_first_block, {}),
    "eoa-over-budget": (fixed([EOA, 7, 8], [9, 5, 1]), {"max_model_calls": 1}),
    "ties": (ties, {"block_size": 5}),
    "float64-rank": (float64_rank, {"max_new_tokens": 2, "block_size": 2}),
    "shifted-confidence": (shifted_confidence, {"block_size": 5}),
    "generated-specials": (fixed([157153, BOA, 157172]), {"max_new_tokens": 3}),
    "unresolved-mask": (fixed([M, M, M], [9, 9, 9]), {"max_new_tokens": 3}),
    "raise-third": (raise_on_third, {}),
    "nan-logits": (invalid_on(2, "nan"), {}),
    "shape-on-zero-quota": (
        invalid_on(6, "shape"),
        {"max_new_tokens": 3, "block_size": 2, "steps_per_block": 4},
    ),
    "dtype": (invalid_on(1, "dtype"), {}),
    "prompt-has-boa": (None, {"prompt_ids": (41, BOA)}),
    "prompt-has-mask": (None, {"prompt_ids": (M,)}),
    "prompt-has-eoa": (None, {"prompt_ids": (EOA, 3)}),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_text_only_sampler_matches_text_runtime_call_for_call(report, name):
    operation, changes = SCENARIOS[name]
    reference, ref = reference_adapter(report, operation)
    native, ours, runtime = sampler_adapter(report, operation)
    req = request(report.tokenizer_digest, **changes)
    expected = ref.generate(req)
    actual = ours.generate(req)
    assert actual == expected
    assert_same_calls(reference.calls, native.calls)
    assert len(runtime.inputs) == len(native.calls)
    assert all(inputs["prefix_rows"] == 0 for inputs in runtime.inputs)
    assert ours.generate(req) is actual


def test_scenarios_cover_every_terminal_and_error(report):
    reasons = set()
    for operation, changes in SCENARIOS.values():
        _, adapter = reference_adapter(report, operation)
        result = adapter.generate(request(report.tokenizer_digest, **changes))
        reasons.add((result.finish_reason, result.error_code))
    assert {"length", "budget", "eoa"} <= {reason for reason, _ in reasons}
    assert ("error", "model_call_failed") in reasons
    assert ("error", "runtime_error") in reasons


@pytest.mark.parametrize(("token", "admitted"), [(157176, True), (157177, False)])
def test_strict_prompt_domain_matches_text_runtime(report, token, admitted):
    report = replace(report, vocab_size=157184, tokenizer_vocab_size=157177)
    results = []
    for build in (reference_adapter, sampler_adapter):
        model = TinyModel(report)
        model.spec = replace(model.spec, prompt_vocab_size=157177)
        built = build(report, model=model)
        req = request(report.tokenizer_digest, prompt_ids=(token,))
        results.append((built[1].generate(req), model.calls))
    (expected, reference_calls), (actual, native_calls) = results
    assert actual == expected
    assert_same_calls(reference_calls, native_calls)
    assert (expected.finish_reason == "length") is admitted


@pytest.mark.parametrize(("max_new", "admitted"), [(5, True), (6, False)])
def test_capacity_boundary_matches_text_runtime(report, max_new, admitted):
    report = replace(report, max_position_embeddings=8)
    reference, ref = reference_adapter(report)
    native, ours, _ = sampler_adapter(report)
    req = request(report.tokenizer_digest, max_new_tokens=max_new)
    expected = ref.generate(req)
    assert ours.generate(req) == expected
    assert_same_calls(reference.calls, native.calls)
    assert (expected.finish_reason == "length") is admitted
    assert bool(native.calls) is admitted


def blocking(call_number, entered, release):
    def operation(model, n):
        if len(model.calls) == call_number:
            entered.set()
            assert release.wait(10)
        return row_logits(n, model.spec.identity.vocab_size)

    return operation


@pytest.mark.parametrize("call_number", [1, 3])
def test_cancellation_during_a_call_matches_text_runtime(report, call_number):
    results = []
    for build in (reference_adapter, sampler_adapter):
        entered, release = threading.Event(), threading.Event()
        built = build(report, blocking(call_number, entered, release))
        model, adapter = built[0], built[1]
        req = request(report.tokenizer_digest)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(adapter.generate, req)
            try:
                assert entered.wait(10)
                assert adapter.cancel(req.request_id)
            finally:
                release.set()
            results.append((future.result(timeout=10), model.calls))
    (expected, reference_calls), (actual, native_calls) = results
    assert expected.finish_reason == "cancelled"
    assert actual == expected
    assert_same_calls(reference_calls, native_calls)


@pytest.mark.parametrize(
    ("rows", "steps", "quotas"),
    [
        (5, 2, [3, 2]),
        (3, 2, [2, 1]),
        (2, 4, [1, 1, 0, 0]),
        (1, 3, [1, 0, 0]),
        (32, 32, [1] * 32),
        (7, 3, [3, 2, 2]),
    ],
)
def test_transfer_quota_is_the_source_schedule(rows, steps, quotas):
    # get_num_transfer_tokens: base rows // steps, the first rows % steps get one more.
    assert [transfer_quota(rows, steps, step) for step in range(steps)] == quotas
    assert sum(quotas) == rows


@pytest.mark.parametrize("prefix_rows", [1, 4])
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"max_new_tokens": 3, "block_size": 2, "steps_per_block": 4},
        {"max_model_calls": 3},
    ],
)
def test_prefix_rows_change_only_the_documented_layout(report, prefix_rows, changes):
    reference, ref = reference_adapter(report)
    native, ours, runtime = sampler_adapter(report, prefix_rows=prefix_rows)
    req = request(report.tokenizer_digest, **changes)
    expected = ref.generate(req)
    actual = ours.generate(req)
    # Same text state, text mask and text positions at every call.
    assert_same_calls(reference.calls, native.calls)
    calls = len(native.calls)
    assert actual.output_ids == expected.output_ids
    assert actual.committed_block_ends == expected.committed_block_ends
    assert (actual.finish_reason, actual.eoa_observed) == (
        expected.finish_reason,
        expected.eoa_observed,
    )
    assert actual.usage.observed_model_calls == expected.usage.observed_model_calls == calls
    assert (
        actual.usage.observed_processed_positions
        == expected.usage.observed_processed_positions + prefix_rows * calls
    )
    p = prefix_rows
    for inputs, call in zip(runtime.inputs, native.calls, strict=True):
        length = call["input_ids"].shape[1]
        assert inputs["prefix_rows"] == p
        assert inputs["text_ids"].shape == (1, length, 8)
        assert inputs["type_ids"][0, :p].tolist() == [1] * p
        assert inputs["is_clean"][0, :p].tolist() == [1] * p
        assert inputs["position_ids"].tolist() == [list(range(p + length))]
        for key in ("type_ids", "is_clean", "position_ids"):
            assert inputs[key].dtype == torch.long
        mask = inputs["attention_mask"]
        assert mask.shape == (1, 1, p + length, p + length)
        assert mask.dtype == call["attention_mask"].dtype
        assert torch.equal(mask[0, 0, :, :p], torch.zeros(p + length, p))
        assert bool((mask[0, 0, :p, p:] == torch.finfo(mask.dtype).min).all())
        assert inputs["block_rows"] == int(((call["types"] == 3) & (call["is_clean"] == 0)).sum())


def test_prefix_attention_is_identity_without_prefix():
    text = torch.zeros((1, 1, 3, 3))
    text[0, 0, 0, 2] = torch.finfo(text.dtype).min
    assert prefix_attention(text, 0) is text
    extended = prefix_attention(text, 2)
    minimum = torch.finfo(text.dtype).min
    expected = torch.tensor(
        [
            [0, 0, minimum, minimum, minimum],
            [0, 0, minimum, minimum, minimum],
            [0, 0, 0, 0, minimum],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    assert torch.equal(extended[0, 0], expected)


def direct(report, req, *, prefix_rows=0, capacity=None, tokens=None):
    model = TinyModel(report).eval()
    runtime = SamplerRuntime(model, prefix_rows)
    control = ExecutionControl(req, model.spec.identity, threading.Event())
    # A control that stops before the first forward proves admission only.
    control.check_can_continue = lambda: (_ for _ in ()).throw(RuntimeError("admitted"))
    vocab = model.spec.identity.vocab_size
    return model, lambda: generate_blocks(
        req,
        control,
        runtime.step,
        tokens=tokens or SamplerTokens(BOA, EOA, M, vocab, vocab),
        prefix_rows=prefix_rows,
        capacity=report.max_position_embeddings if capacity is None else capacity,
        dtype=model.spec.dtype,
        device=model.spec.device,
    )


@pytest.mark.parametrize(("prefix_rows", "admitted"), [(2, True), (3, False)])
def test_capacity_reserves_prefix_rows_before_any_call(report, prefix_rows, admitted):
    req = request(report.tokenizer_digest, max_new_tokens=5)  # 2 + 1 + 5 text positions
    model, run = direct(report, req, prefix_rows=prefix_rows, capacity=10)
    if admitted:
        with pytest.raises(RuntimeError, match="admitted"):
            run()
    else:
        with pytest.raises(ValueError, match="admitted context capacity"):
            run()
    assert model.calls == []


@pytest.mark.parametrize("prefix_rows", [-1, True, 1.0, "1"])
def test_prefix_rows_must_be_a_nonnegative_integer(report, prefix_rows):
    model, run = direct(report, request(report.tokenizer_digest), prefix_rows=prefix_rows)
    with pytest.raises(ValueError, match="prefix_rows"):
        run()
    assert model.calls == []


@pytest.mark.parametrize(
    ("prompt", "prompt_vocab", "message"),
    [
        ((98, 99), 99, "bound tokenizer"),
        ((5, EOA), None, "no answer or mask"),
        ((BOA,), None, "no answer or mask"),
        ((M,), None, "no answer or mask"),
    ],
)
def test_prompt_domain_is_checked_before_any_call(report, prompt, prompt_vocab, message):
    vocab = report.vocab_size
    tokens = SamplerTokens(BOA, EOA, M, vocab, prompt_vocab or vocab)
    req = request(report.tokenizer_digest, prompt_ids=prompt)
    model, run = direct(report, req, tokens=tokens)
    with pytest.raises(ValueError, match=message):
        run()
    assert model.calls == []


@pytest.mark.parametrize(
    "values",
    [
        (1, 1, 2, 10, 10),
        (1, 2, 2, 10, 10),
        (1, 2, 10, 10, 10),
        (1, 2, 3, 10, 0),
        (1, 2, 3, 10, 11),
        (-1, 2, 3, 10, 10),
        (True, 2, 3, 10, 10),
        (1, 2, 3, 10.0, 10),
    ],
)
def test_sampler_tokens_reject_inconsistent_identity(values):
    with pytest.raises(ValueError):
        SamplerTokens(*values)
