"""Clean-context states of the ``nemotron_diffusion`` backend.

``encode_context`` must return the final normalized states of the released
model's clean causal branch, one causal segment at a time. Every expected value
comes from a separately built tiny model with the same weights, run natively:
each layer's ``self_attn.diffusion_lm`` set to False, ``use_causal_mask=True``
and no cache, on one compact segment alone, read at the final norm. The tests
need the released code under transformers 5; elsewhere they skip with a
``BLOCKED:`` reason.
"""

from __future__ import annotations

import re
import threading
from typing import Any
from unittest import mock

import pytest
import torch
from src.backends import nemotron_modes
from src.backends.execution import CleanContext, ContextStates, Example, Turn
from src.backends.nemotron_modes import attention_layers, current_modes, model_lock
from tests.nemotron_text_fixture import (
    embed_rows,
    expected_ids,
    pristine_model,
    set_attention_flags,
    tiny_backend,
)

pytestmark = pytest.mark.unit

WIDTH = 64
# Bound on every wait and join in the threading checks; the tiny forward takes
# milliseconds, so only a deadlock or a lost signal can reach it.
WAIT_SECONDS = 30.0
REQUEST_A = "request-a"
REQUEST_B = "request-b"
LOCK_PROBE = "lock-probe"
POSITIONS = "positions must count 0, 1, 2, ... over each causal segment"
VISIBILITY = (
    "visibility over valid rows must be causal within contiguous segments, "
    "with no attention across segments"
)


@pytest.fixture
def backend(tmp_path):
    return tiny_backend(tmp_path / "tokenizer")


@pytest.fixture
def oracle():
    model = pristine_model()
    model.requires_grad_(False)
    set_attention_flags(model, False)
    return model


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _rows(count: int, seed: int) -> torch.Tensor:
    return torch.randn(count, WIDTH, generator=_generator(seed))


def _tokens(backend: Any, ids: list[int]) -> torch.Tensor:
    return backend.embed_tokens(torch.tensor(ids, dtype=torch.long))


def _causal(size: int) -> torch.Tensor:
    return torch.ones(size, size, dtype=torch.bool).tril()


def _blocks(*sizes: int) -> torch.Tensor:
    """Block-diagonal causal visibility over consecutive segments."""
    total = sum(sizes)
    visibility = torch.zeros(total, total, dtype=torch.bool)
    start = 0
    for size in sizes:
        visibility[start : start + size, start : start + size] = _causal(size)
        start += size
    return visibility


def _edit(visibility: torch.Tensor, *, on=(), off=()) -> torch.Tensor:
    changed = visibility.clone()
    for row, column in on:
        changed[row, column] = True
    for row, column in off:
        changed[row, column] = False
    return changed


def _pack(
    samples: list[tuple[int, list[torch.Tensor | int]]],
    length: int,
    *,
    requires_grad: bool = False,
) -> CleanContext:
    """Lay out each sample's pieces after ``offset`` invalid rows.

    A tensor piece is one causal segment: it sees itself causally and nothing
    else, and its positions restart at 0. An integer piece is that many invalid
    rows. Invalid rows hold large seeded noise and position -1, so any use of
    them would show in the states.
    """
    tensors = [
        piece for _, pieces in samples for piece in pieces if isinstance(piece, torch.Tensor)
    ]
    dtype = tensors[0].dtype if tensors else torch.float32
    batch = len(samples)
    embeds = (100.0 * torch.randn(batch, length, WIDTH, generator=_generator(999))).to(dtype)
    valid = torch.zeros(batch, length, dtype=torch.bool)
    positions = torch.full((batch, length), -1, dtype=torch.long)
    visibility = torch.zeros(batch, length, length, dtype=torch.bool)
    for b, (offset, pieces) in enumerate(samples):
        start = offset
        for piece in pieces:
            if isinstance(piece, int):
                start += piece
                continue
            stop = start + int(piece.shape[0])
            embeds[b, start:stop] = piece.detach()
            valid[b, start:stop] = True
            positions[b, start:stop] = torch.arange(stop - start)
            visibility[b, start:stop, start:stop] = _causal(stop - start)
            start = stop
    embeds.requires_grad_(requires_grad)
    return CleanContext(embeds=embeds, valid=valid, positions=positions, visibility=visibility)


def _native_states(model: Any, rows: torch.Tensor) -> torch.Tensor:
    """Final normed states of one compact segment from the released causal branch."""
    set_attention_flags(model, False)
    output = model.encoder(inputs_embeds=rows[None], use_causal_mask=True, use_cache=False)
    return output.last_hidden_state[0]


def _native_token_states(model: Any, ids: list[int]) -> torch.Tensor:
    """Final normed states of a token segment from the released top-level forward."""
    set_attention_flags(model, False)
    output = model(
        input_ids=torch.tensor([ids], dtype=torch.long),
        output_last_hidden_states_only=True,
        use_causal_mask=True,
        use_cache=False,
    )
    return output.last_hidden_state[0]


def _bf16_oracle() -> Any:
    """A natively constructed bfloat16 tiny model holding the pristine weights.

    A bfloat16 load constructs the released model under the bfloat16 default
    dtype and then fills the parameters: the rotary ``inv_freq`` buffer is
    computed in FP32 at construction and is not part of the state dict.
    """
    source = pristine_model()
    previous = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = type(source)(source.config)
        finally:
            torch.set_default_dtype(previous)
    model.load_state_dict(source.state_dict())
    model.requires_grad_(False)
    set_attention_flags(model, False)
    return model.eval()


def _lock_free_elsewhere(model: Any) -> bool:
    """Whether another thread can take the model lock right now (never blocks)."""
    outcome: list[object] = []

    def attempt() -> None:
        try:
            lock = model_lock(model)
            taken = lock.acquire(blocking=False)
            if taken:
                lock.release()
            outcome.append(taken)
        except BaseException as error:  # re-raised below on the calling thread
            outcome.append(error)

    helper = threading.Thread(target=attempt, name=LOCK_PROBE, daemon=True)
    helper.start()
    helper.join(WAIT_SECONDS)
    assert not helper.is_alive(), "the lock probe did not finish"
    assert len(outcome) == 1
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return bool(outcome[0])


class _ProbedLock:
    """A re-entrant lock that records each thread that found it held by another."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.blocked: list[str] = []
        self.request_b_blocked = threading.Event()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.acquire(blocking=False):
            return True
        name = threading.current_thread().name
        self.blocked.append(name)
        if name == REQUEST_B:
            self.request_b_blocked.set()
        if not blocking:
            return False
        return self._lock.acquire(True, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()


# ----------------------------------------------------------------- native match


def test_token_context_matches_the_native_clean_prefill(backend, oracle):
    ids = expected_ids("<s>", "<|im_start|>", "user\n", "hello there", "<|im_end|>", "\n")
    context = _pack([(0, [_tokens(backend, ids)])], len(ids))

    states = backend.encode_context(context)

    assert isinstance(states, ContextStates)
    assert states.hidden.shape == (1, len(ids), WIDTH)
    assert states.hidden.dtype == torch.float32
    _close(states.hidden[0], _native_token_states(oracle, ids))
    assert torch.equal(states.valid, context.valid)
    assert torch.equal(states.index_map, torch.arange(len(ids))[None])


def test_continuous_and_mixed_rows_match_the_native_encoder(backend, oracle):
    before = expected_ids("<s>", "<|im_start|>", "user\n")
    after = expected_ids("what is this?", "<|im_end|>", "\n")
    observation = _rows(3, seed=11)
    mixed = torch.cat([_tokens(backend, before), observation, _tokens(backend, after)])
    plain = _rows(6, seed=12)
    count = int(mixed.shape[0])
    context = _pack([(0, [mixed]), (2, [plain])], count)

    hidden = backend.encode_context(context).hidden

    _close(hidden[0], _native_states(oracle, embed_rows(oracle, before, observation, after)))
    _close(hidden[1, 2:8], _native_states(oracle, plain))


def test_padding_and_row_shifts_leave_the_valid_states_unchanged(backend, oracle):
    first, second = _rows(5, seed=21), _rows(3, seed=22)
    expected_first = _native_states(oracle, first)
    expected_second = _native_states(oracle, second)
    length = 9
    shifted = []
    for left in (0, 1, 4):
        # Sample 0 is left padded by ``left`` (and right padded); sample 1 is right padded.
        context = _pack([(left, [first]), (0, [second])], length)

        states = backend.encode_context(context)

        hidden, valid = states.hidden, context.valid
        assert torch.equal(states.valid, valid)
        assert torch.equal(states.index_map, torch.where(valid, torch.arange(length), -1))
        assert torch.count_nonzero(hidden[~valid]) == 0
        _close(hidden[0, left : left + 5], expected_first)
        _close(hidden[1, :3], expected_second)
        shifted.append(hidden[0, left : left + 5])
    for states in shifted[1:]:
        assert torch.equal(states, shifted[0])


def test_samples_without_valid_rows_get_zero_states_and_no_forward(backend, oracle):
    rows = _rows(3, seed=31)
    calls = []
    handle = backend.module.encoder.register_forward_pre_hook(lambda *args: calls.append(1))
    try:
        empty = backend.encode_context(_pack([(0, [])], 4))
        assert calls == []
        mixed = backend.encode_context(_pack([(0, []), (2, [rows])], 5))
        assert calls == [1]
    finally:
        handle.remove()

    assert torch.count_nonzero(empty.hidden) == 0
    assert torch.equal(empty.index_map, torch.full((1, 4), -1))
    assert not bool(empty.valid.any())
    assert torch.count_nonzero(mixed.hidden[0]) == 0
    assert torch.equal(mixed.index_map, torch.tensor([[-1] * 5, [-1, -1, 2, 3, 4]]))
    _close(mixed.hidden[1, 2:], _native_states(oracle, rows))


def test_block_diagonal_segments_each_match_a_native_run_alone(backend, oracle):
    first = expected_ids("<s>", "<|im_start|>", "user\n", "hi", "<|im_end|>", "\n")
    second = expected_ids("<|im_start|>", "assistant\n", "yo", "<|im_end|>")
    observation = _rows(3, seed=41)
    n1, n2 = len(first), len(second)
    length = n1 + n2 + 1
    context = _pack(
        [
            # Two adjacent turn segments, positions restarting at 0 in the second.
            (0, [_tokens(backend, first), _tokens(backend, second)]),
            # A turn segment, an invalid row, then a continuous segment.
            (0, [_tokens(backend, first), 1, observation]),
        ],
        length,
    )

    hidden = backend.encode_context(context).hidden

    _close(hidden[0, :n1], _native_token_states(oracle, first))
    _close(hidden[0, n1 : n1 + n2], _native_token_states(oracle, second))
    _close(hidden[1, :n1], _native_token_states(oracle, first))
    _close(hidden[1, n1 + 1 : n1 + 4], _native_states(oracle, observation))
    # One joint causal run would let the second turn read the first.
    joint = _native_token_states(oracle, first + second)[n1:]
    assert (hidden[0, n1 : n1 + n2] - joint).abs().amax() > 1e-3


def test_long_segments_restart_their_positions_at_zero(backend, oracle):
    # With YaRN's huge rope_theta a uniform position offset barely moves short
    # sequences. The released attention also scales queries by
    # 1 + beta * log(1 + floor(position / 64)) in the tiny config, so these
    # lengths make any offset change rows near position 64: a second segment
    # left at positions 60..67, or a 70-row segment shifted by one.
    first, second, long = _rows(60, seed=45), _rows(8, seed=46), _rows(70, seed=47)
    context = _pack([(0, [first, second]), (0, [long])], 70)

    hidden = backend.encode_context(context).hidden

    _close(hidden[0, :60], _native_states(oracle, first))
    _close(hidden[0, 60:68], _native_states(oracle, second))
    _close(hidden[1], _native_states(oracle, long))


# ------------------------------------------------------------------ rejections


REJECTED = [
    pytest.param([1, 2, 3, 4], _blocks(4), POSITIONS, id="offset-positions"),
    pytest.param([0, 1, 3, 4], _blocks(4), POSITIONS, id="position-gap"),
    pytest.param([0, 1, 0, 1], _blocks(4), POSITIONS, id="restart-inside-one-segment"),
    pytest.param([0, 1, 2, 3], torch.ones(4, 4, dtype=torch.bool), VISIBILITY, id="bidirectional"),
    pytest.param([0, 1, 0, 1], _edit(_blocks(2, 2), on=[(3, 0)]), VISIBILITY, id="cross-segment"),
    pytest.param([0, 1, 2, 3], _edit(_blocks(4), off=[(3, 0)]), VISIBILITY, id="causal-window"),
    pytest.param([0, 1, 0, 1], _edit(_blocks(2, 2), off=[(2, 2)]), VISIBILITY, id="blind-row"),
]


@pytest.mark.parametrize(("positions", "visibility", "message"), REJECTED)
def test_contexts_that_are_not_clean_causal_segments_are_rejected(
    backend, positions, visibility, message
):
    model = backend.module
    before = current_modes(model)
    context = CleanContext(
        embeds=_rows(4, seed=51)[None],
        valid=torch.ones(1, 4, dtype=torch.bool),
        positions=torch.tensor([positions]),
        visibility=visibility[None],
    )

    with pytest.raises(ValueError, match=re.escape(f"sample 0: {message}")):
        backend.encode_context(context)

    assert current_modes(model) == before
    assert _lock_free_elsewhere(model)


def test_the_rejection_names_the_failing_sample(backend):
    good = _pack([(0, [_rows(4, seed=52)]), (0, [_rows(4, seed=53)])], 4)
    bad = CleanContext(
        embeds=good.embeds,
        valid=good.valid,
        positions=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
        visibility=good.visibility,
    )

    with pytest.raises(ValueError, match=re.escape(f"sample 1: {POSITIONS}")):
        backend.encode_context(bad)


def test_wrong_width_and_other_inputs_are_rejected(backend):
    narrow = CleanContext(
        embeds=torch.zeros(1, 3, 32),
        valid=torch.ones(1, 3, dtype=torch.bool),
        positions=torch.arange(3)[None],
        visibility=_causal(3)[None],
    )
    example = Example("e0", (Turn("user", "hi", False), Turn("assistant", "yo", True)))
    batch = backend.compile([example], mode="train", rng=_generator(54))

    with pytest.raises(ValueError, match="context width 32 differs from the input width 64"):
        backend.encode_context(narrow)
    for other in (torch.zeros(1, 3, WIDTH), {"embeds": torch.zeros(1, 3, WIDTH)}, batch):
        with pytest.raises(TypeError, match="encode_context needs a CleanContext"):
            backend.encode_context(other)


# ------------------------------------------------------------- instrumentation


def test_each_segment_runs_the_encoder_alone_on_clean_causal_inputs(backend, monkeypatch):
    model = backend.module
    seg_a, seg_b, seg_c = _rows(3, seed=61), _rows(4, seed=62), _rows(2, seed=63)
    context = _pack([(1, [seg_a, seg_b]), (0, [seg_c])], 9)
    calls: list[tuple[tuple, dict, tuple[bool, ...]]] = []
    normed: list[torch.Tensor] = []
    unexpected: list[str] = []
    corruption = mock.Mock(side_effect=AssertionError("forward_process drew a corruption"))
    monkeypatch.setattr(model, "forward_process", corruption)

    def on_encoder(module, args, kwargs):
        calls.append((args, dict(kwargs), current_modes(model)))

    handles = [
        model.encoder.register_forward_pre_hook(on_encoder, with_kwargs=True),
        model.encoder.norm.register_forward_hook(lambda m, a, out: normed.append(out.detach())),
        model.diffusion_head.register_forward_hook(lambda *args: unexpected.append("head")),
        model.register_forward_pre_hook(lambda *args: unexpected.append("model forward")),
    ]
    try:
        states = backend.encode_context(context)
    finally:
        for handle in handles:
            handle.remove()

    assert unexpected == []
    corruption.assert_not_called()
    keys = {"inputs_embeds", "position_ids", "cache_position", "use_cache", "use_causal_mask"}
    assert len(calls) == 3
    for (args, kwargs, modes), rows in zip(calls, (seg_a, seg_b, seg_c), strict=True):
        count = int(rows.shape[0])
        assert args == ()
        assert set(kwargs) == keys
        assert torch.equal(kwargs["inputs_embeds"], rows[None])
        assert torch.equal(kwargs["position_ids"], torch.arange(count)[None])
        assert torch.equal(kwargs["cache_position"], torch.arange(count))
        assert kwargs["use_cache"] is False
        assert kwargs["use_causal_mask"] is True
        assert len(modes) == len(attention_layers(model)) and not any(modes)
    # The returned states are the final norm's outputs, row for row.
    assert torch.equal(torch.cat([out[0] for out in normed]), states.hidden[context.valid])


def test_each_row_reads_only_itself_and_the_rows_before_it(backend):
    rows = _rows(6, seed=71)
    with torch.no_grad():
        base = backend.encode_context(_pack([(0, [rows])], 6)).hidden[0]
        for k in range(6):
            changed = rows.clone()
            changed[k] += torch.randn(WIDTH, generator=_generator(72 + k))

            states = backend.encode_context(_pack([(0, [changed])], 6)).hidden[0]

            assert torch.equal(states[:k], base[:k]), f"row {k} reached an earlier row"
            moved = (states[k:] - base[k:]).abs().amax(dim=1)
            assert bool((moved > 1e-3).all()), f"rows from {k} on ignore row {k}: {moved}"


def test_samples_and_segments_are_isolated(backend):
    s1, s2, s3 = _rows(3, seed=81), _rows(3, seed=82), _rows(4, seed=83)

    def hidden_for(a, b, c, *, requires_grad=False):
        context = _pack([(0, [a, b]), (1, [c])], 6, requires_grad=requires_grad)
        return context, backend.encode_context(context).hidden

    with torch.no_grad():
        _, base = hidden_for(s1, s2, s3)
        _, moved = hidden_for(s1 + 1.0, s2, s3)
        assert torch.equal(moved[0, 3:], base[0, 3:])
        assert torch.equal(moved[1], base[1])
        assert (moved[0, :3] - base[0, :3]).abs().amax() > 1e-3
        _, moved = hidden_for(s1, s2, 2.0 * s3)
        assert torch.equal(moved[0], base[0])

    context, hidden = hidden_for(s1, s2, s3, requires_grad=True)
    weights = torch.randn(hidden.shape, generator=_generator(84))
    (to_second,) = torch.autograd.grad(
        (hidden[0, 3:] * weights[0, 3:]).sum(), context.embeds, retain_graph=True
    )
    (to_other,) = torch.autograd.grad((hidden[1] * weights[1]).sum(), context.embeds)

    assert torch.count_nonzero(to_second[0, :3]) == 0
    assert torch.count_nonzero(to_second[1]) == 0
    assert bool((to_second[0, 3:].abs().sum(dim=1) > 0).all())
    assert torch.count_nonzero(to_other[0]) == 0
    assert torch.count_nonzero(to_other[1, ~context.valid[1]]) == 0
    assert bool((to_other[1, 1:5].abs().sum(dim=1) > 0).all())


def test_input_gradients_match_the_native_encoder(backend, oracle):
    ids = expected_ids("<s>", "<|im_start|>", "user\n", "hi")
    tokens = _tokens(backend, ids)
    observation, other = _rows(4, seed=91), _rows(5, seed=92)
    n = len(ids)
    length = 1 + n + 4
    context = _pack([(1, [tokens, observation]), (0, [other])], length, requires_grad=True)
    weights = torch.randn(2, length, WIDTH, generator=_generator(93))

    hidden = backend.encode_context(context).hidden
    (hidden * weights).sum().backward()

    grad = context.embeds.grad
    assert hidden.requires_grad
    for b, start, rows in ((0, 1, tokens), (0, 1 + n, observation), (1, 0, other)):
        stop = start + int(rows.shape[0])
        leaf = rows.detach().clone().requires_grad_(True)
        (_native_states(oracle, leaf) * weights[b, start:stop]).sum().backward()
        _close(grad[b, start:stop], leaf.grad)
    assert torch.count_nonzero(grad[~context.valid]) == 0
    assert all(p.grad is None and not p.requires_grad for p in backend.module.parameters())


# ------------------------------------------------------------------------ dtype


def test_states_take_the_backbone_dtype(tmp_path, backend, oracle):
    rows = _rows(5, seed=101)

    from_bf16_rows = backend.encode_context(_pack([(0, [rows.to(torch.bfloat16)])], 5)).hidden

    assert from_bf16_rows.dtype == torch.float32
    _close(from_bf16_rows[0], _native_states(oracle, rows.to(torch.bfloat16).float()))

    bf16_backend = tiny_backend(tmp_path / "bf16", precision="bfloat16")
    reference = _bf16_oracle()
    assert reference.encoder.rotary_emb.inv_freq.dtype == torch.float32
    # 70 rows: at short positions a bfloat16-rounded rotary table still gives
    # the same bfloat16 cos/sin, so only a longer segment can tell them apart.
    rows = _rows(70, seed=102)

    hidden = bf16_backend.encode_context(_pack([(0, [rows])], 70)).hidden

    assert hidden.dtype == torch.bfloat16
    assert bool(torch.isfinite(hidden).all())
    # Same bfloat16 weights, FP32 rotary table and kernels as the native
    # bfloat16 model, so the states are bit-identical.
    assert torch.equal(hidden[0], _native_states(reference, rows.to(torch.bfloat16)))


# -------------------------------------------------------------- state restoring


def test_flags_and_lock_are_restored_after_success_and_after_a_failure(backend, oracle):
    model = backend.module
    layers = attention_layers(model)
    pattern = tuple(index % 2 == 0 for index in range(len(layers)))
    for layer, flag in zip(layers, pattern, strict=True):
        layer.diffusion_lm = flag
    rows = _rows(5, seed=111)
    context = _pack([(1, [rows])], 7)
    seen: list[bool] = []

    def record(module, args):
        seen.append(bool(module.diffusion_lm))

    def fail(module, args, output):
        raise RuntimeError("injected layer failure")

    handles = [layer.register_forward_pre_hook(record) for layer in layers]
    try:
        backend.encode_context(context)
        assert seen == [False] * len(layers)
        assert current_modes(model) == pattern
        assert _lock_free_elsewhere(model)

        failing = model.encoder.layers[-1].register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match="injected layer failure"):
                backend.encode_context(context)
        finally:
            failing.remove()
        assert current_modes(model) == pattern
        assert _lock_free_elsewhere(model)

        states = backend.encode_context(context)
    finally:
        for handle in handles:
            handle.remove()
    _close(states.hidden[0, 1:6], _native_states(oracle, rows))


def test_gradient_checkpointing_is_refused_while_grad_is_enabled(backend, oracle):
    model = backend.module
    rows = _rows(4, seed=121)
    context = _pack([(0, [rows])], 4)
    before = current_modes(model)
    model.gradient_checkpointing_enable()
    try:
        assert model.encoder.gradient_checkpointing
        with pytest.raises(
            RuntimeError,
            match="gradient checkpointing would recompute layers outside the request's attention",
        ):
            backend.encode_context(context)
        assert current_modes(model) == before
        assert _lock_free_elsewhere(model)
        with torch.no_grad():
            states = backend.encode_context(context)
    finally:
        model.gradient_checkpointing_disable()
    _close(states.hidden[0], _native_states(oracle, rows))


# ------------------------------------------------------------------ concurrency


def test_concurrent_requests_hold_the_lock_and_keep_their_own_modes(tmp_path, oracle, monkeypatch):
    # eps=0.9 selects each answer row with probability >= 0.9, so request B
    # runs a masked-alignment forward (asserted below).
    backend = tiny_backend(tmp_path / "tokenizer", eps=0.9)
    model = backend.module
    example = Example("e0", (Turn("user", "hi", False), Turn("assistant", "yo", True)))
    batch = backend.compile([example], mode="train", rng=_generator(131))
    assert bool(batch.payload.draws[0].masked.any())
    rows = _rows(5, seed=132)
    context = _pack([(0, [rows])], 5)
    before = current_modes(model)
    probe = _ProbedLock()
    monkeypatch.setitem(nemotron_modes._LOCKS, model, probe)
    assert model_lock(model) is probe

    records: list[tuple[str, bool]] = []
    errors: list[BaseException] = []
    results: dict[str, Any] = {}
    b_calling = threading.Event()
    held_while_b_waits: list[bool] = []

    def request_b() -> None:
        try:
            b_calling.set()
            results["b"] = backend.training_terms(batch, rng=_generator(133))
        except BaseException as error:  # re-raised on the test thread
            errors.append(error)

    thread_b = threading.Thread(target=request_b, name=REQUEST_B, daemon=True)

    def record(module, args):
        records.append((threading.current_thread().name, bool(module.diffusion_lm)))

    def contend(module, args):
        if threading.current_thread().name != REQUEST_A or thread_b.ident is not None:
            return
        thread_b.start()
        assert b_calling.wait(WAIT_SECONDS), "request B never started"
        assert probe.request_b_blocked.wait(WAIT_SECONDS), "request B never met the held lock"
        held_while_b_waits.append(not _lock_free_elsewhere(model))

    def request_a() -> None:
        try:
            results["a"] = backend.encode_context(context)
        except BaseException as error:  # re-raised on the test thread
            errors.append(error)

    layers = attention_layers(model)
    handles = [layer.register_forward_pre_hook(record) for layer in layers]
    handles.append(layers[0].register_forward_pre_hook(contend))
    thread_a = threading.Thread(target=request_a, name=REQUEST_A, daemon=True)
    try:
        thread_a.start()
        thread_a.join(WAIT_SECONDS)
        if thread_b.ident is not None:
            thread_b.join(WAIT_SECONDS)
    finally:
        for handle in handles:
            handle.remove()

    assert not thread_a.is_alive(), "request A did not finish"
    assert thread_b.ident is not None and not thread_b.is_alive(), "request B did not finish"
    if errors:
        raise errors[0]
    assert held_while_b_waits == [True]
    assert probe.blocked.count(REQUEST_B) == 1 and REQUEST_A not in probe.blocked
    a_flags = [flag for name, flag in records if name == REQUEST_A]
    b_flags = [flag for name, flag in records if name == REQUEST_B]
    assert a_flags == [False] * len(layers)
    assert b_flags == [True] * len(layers)
    assert [name for name, _ in records] == [REQUEST_A] * len(layers) + [REQUEST_B] * len(layers)
    assert current_modes(model) == before
    _close(results["a"].hidden[0], _native_states(oracle, rows))
    (term,) = results["b"]
    assert bool(torch.isfinite(term.loss_sum)) and float(term.effective_weight) >= 1
