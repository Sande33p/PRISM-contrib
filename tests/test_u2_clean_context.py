"""Clean-context states of the ``u2_native`` backend against an independent module forward.

The oracle is the unbound module-form toy of ``test_u2_native_contract``, run once
per sample over only that sample's valid rows (compacted), with the caller's
positions and visibility; its ``model.norm`` output is the expected state. The
source eval MoE runs under ``no_grad``, so gradient oracles evaluate every routed
expert densely (``test_u2_native_gradients.dense_moe``). Instrumentation shows
that no vocabulary projection, token embedding, sampling, corruption or text
loss runs, and that the states are the final ``_rms_norm(plan.norm, hidden)`` of
one ``_run_backbone`` call, consumed once.
"""

import functools

import pytest
import torch
from src.backends import u2_adapter, u2_native
from src.backends.execution import CleanContext, ContextStates
from src.backends.u2_native import U2NativeForward
from torch.nn import functional
from torch.overrides import TorchFunctionMode

from test_u2_backend_adapter import CASES, example, generator, toy_backend
from test_u2_native_contract import DTYPES, LLaDA2MoeSparseMoeBlock, additive_mask
from test_u2_native_gradients import dense_moe

T, F = True, False
# Two samples of five rows: validity, positions (any value on invalid rows) and the
# expected index map (each valid row's own index, -1 on invalid rows), written out.
LAYOUTS = {
    "left-padded": (
        [[F, F, T, T, T], [T, T, T, T, T]],
        [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]],
        [[-1, -1, 2, 3, 4], [0, 1, 2, 3, 4]],
    ),
    "right-padded-with-gap": (
        [[T, T, T, F, F], [T, T, T, T, F]],
        [[0, 1, 5, 0, 0], [3, 4, 5, 6, 9]],
        [[0, 1, 2, -1, -1], [0, 1, 2, 3, -1]],
    ),
    "interior-invalid": (
        [[T, F, T, T, T], [T, T, F, F, T]],
        [[0, 7, 1, 2, 3], [0, 1, 0, 0, 2]],
        [[0, -1, 2, 3, 4], [0, 1, -1, -1, 4]],
    ),
}
IDS = torch.tensor([[3, 9, 17, 5, 11], [21, 4, 8, 30, 2]])
# FP64 is not bitwise on x86: u2_native computes the MoE gate in FP32 even in an FP64
# model, as the reference LLaDA2MoeGate does, and x86 vector kernels (AVX2, AVX-512)
# round that FP32 gate differently for the padded 10-row batch and the compacted
# oracle, by up to 2.84e-7 (measured on Aurora's torch 2.10 and CI's runners; arm64
# and non-vectorised kernels stay bitwise). FP64 therefore allows 1e-6, about four
# times that, still far below a position gap (~9e-2) or a leaked invalid row (NaN).
# BF16 matched bitwise on every layout and fixture here. In FP32 the padded
# batch and the compacted oracle reach BLAS with different row counts, so blocking
# and summation order differ. Measured over every case below: at most 2.3e-6 on
# states whose largest entry is 5.2, and 2.1e-6 on gradients whose largest entry
# is 4.4, about five FP32 ulps at that size. That fails the starting atol=1e-6
# near zero (where rtol adds nothing), so FP32 uses atol=1e-5: four times the
# measured deviation, while a position gap moves later states by about 9e-2
# (test_states_follow_the_given_positions) and a leaked invalid row carries NaN.
# BF16 allows one BF16 rounding step (2**-7 relative) for kernels that round
# those sums apart.
STATE_TOL = {
    torch.float64: {"rtol": 1e-6, "atol": 1e-6},
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
    torch.bfloat16: {"rtol": 2**-7, "atol": 2**-7},
}
GRAD_TOL = {
    torch.float64: {"rtol": 1e-6, "atol": 1e-6},
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
}


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def visibility(valid, kind):
    """Row i sees valid row j: every pair, or only j <= i (causal by row order)."""
    pairs = valid[:, :, None] & valid[:, None, :]
    if kind == "causal":
        length = valid.shape[1]
        pairs = pairs & torch.ones(length, length, dtype=torch.bool).tril()
    return pairs


def layout(name):
    valid, positions, index_map = LAYOUTS[name]
    return torch.tensor(valid), torch.tensor(positions), torch.tensor(index_map)


def continuous(dtype, seed=5, shape=(2, 5, 2048)):
    return torch.randn(shape, generator=generator(seed), dtype=torch.float64).to(dtype)


def with_nan_rows(embeds, valid):
    """Plant NaN on the invalid rows: they must never reach a valid row or the output."""
    embeds = embeds.detach().clone()
    embeds[~valid] = float("nan")
    return embeds


def oracle_states(oracle, context, dtype, ids=None):
    """Module forward per sample over its valid rows only, scattered back; zeros elsewhere.

    With ``ids`` the module embeds the tokens itself (``inputs_embeds=None``).
    """
    batch, length, width = context.embeds.shape
    states = torch.zeros((batch, length, width), dtype=dtype)
    for b in range(batch):
        rows = context.valid[b].nonzero().flatten()
        allowed = context.visibility[b][rows][:, rows]
        hidden = oracle.model(
            None if ids is None else ids[b, rows][None],
            attention_mask=additive_mask(allowed, dtype),
            position_ids=context.positions[b, rows][None],
            inputs_embeds=None if ids is not None else context.embeds[b, rows].to(dtype)[None],
        )
        states = states.index_put((torch.full_like(rows, b), rows), hidden[0])
    return states


def dense_experts(monkeypatch, oracle):
    """Route the oracle's sparse blocks through the dense, differentiable expert sum."""

    def forward(block, hidden):
        return dense_moe(block, hidden), None

    blocks = [layer.mlp for layer in oracle.model.layers]
    sparse = [block for block in blocks if isinstance(block, LLaDA2MoeSparseMoeBlock)]
    assert sparse
    for block in sparse:
        monkeypatch.setattr(block, "forward", functools.partial(forward, block))


def check_states(states, valid, index_map, dtype):
    assert isinstance(states, ContextStates)
    assert states.hidden.dtype == dtype and states.hidden.device == torch.device("cpu")
    assert torch.equal(states.valid, valid) and torch.equal(states.index_map, index_map)
    assert bool(torch.isfinite(states.hidden).all())
    assert not bool(states.hidden[~valid].any())  # exact zeros on invalid rows


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("fixture", ("token", "continuous"))
@pytest.mark.parametrize("kind", ("causal", "bidirectional"))
@pytest.mark.parametrize("name", tuple(LAYOUTS))
def test_states_equal_the_compacted_module_forward(name, kind, fixture, dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    valid, positions, index_map = layout(name)
    token = fixture == "token"
    embeds = toy.backend.embed_tokens(IDS) if token else continuous(dtype)
    context = CleanContext(with_nan_rows(embeds, valid), valid, positions, visibility(valid, kind))
    with torch.no_grad():
        states = toy.backend.encode_context(context)
        expected = oracle_states(toy.oracle, context, dtype, IDS if token else None)
    check_states(states, valid, index_map, dtype)
    torch.testing.assert_close(states.hidden, expected, **STATE_TOL[dtype])
    toy.backend._forward.verify_frozen(full=True)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("kind", ("causal", "bidirectional"))
def test_a_single_full_context_is_bitwise_the_module_forward(kind, dtype, monkeypatch):
    # The same shapes on both sides: v1's functional backbone matches the module exactly.
    toy = toy_backend(monkeypatch, dtype)
    valid = torch.ones((1, 6), dtype=torch.bool)
    positions = torch.arange(6)[None]
    ids = torch.tensor([[7, 3, 12, 40, 5, 9]])
    for embeds, token_ids in (
        (toy.backend.embed_tokens(ids), ids),
        (continuous(dtype, 8, (1, 6, 2048)), None),
    ):
        context = CleanContext(embeds, valid, positions, visibility(valid, kind))
        with torch.no_grad():
            states = toy.backend.encode_context(context)
            expected = oracle_states(toy.oracle, context, dtype, token_ids)
        check_states(states, valid, torch.arange(6)[None], dtype)
        assert torch.equal(states.hidden, expected)


@pytest.mark.parametrize("dtype", (torch.float64, torch.float32), ids=str)
@pytest.mark.parametrize("fixture", ("token", "continuous"))
@pytest.mark.parametrize("kind", ("causal", "bidirectional"))
@pytest.mark.parametrize("name", tuple(LAYOUTS))
def test_input_gradients_equal_the_dense_module_oracle(name, kind, fixture, dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    valid, positions, _ = layout(name)
    seen = visibility(valid, kind)
    base = toy.backend.embed_tokens(IDS) if fixture == "token" else continuous(dtype)
    base = with_nan_rows(base, valid)
    cotangent = continuous(dtype, seed=9)
    leaf = base.clone().requires_grad_(True)
    states = toy.backend.encode_context(CleanContext(leaf, valid, positions, seen))
    assert states.hidden.requires_grad
    (states.hidden * cotangent).sum().backward()
    with torch.no_grad():
        source = oracle_states(toy.oracle, CleanContext(base, valid, positions, seen), dtype)
    dense_experts(monkeypatch, toy.oracle)
    other = base.clone().requires_grad_(True)
    dense = oracle_states(toy.oracle, CleanContext(other, valid, positions, seen), dtype)
    # The dense oracle is the source eval forward in value, so its gradient is the oracle.
    torch.testing.assert_close(dense.detach(), source, **STATE_TOL[dtype])
    (expected,) = torch.autograd.grad((dense * cotangent).sum(), other)
    assert bool(expected[valid].abs().max() > 0)
    assert not bool(leaf.grad[~valid].any()) and not bool(expected[~valid].any())
    torch.testing.assert_close(leaf.grad, expected, **GRAD_TOL[dtype])
    assert all(p.grad is None and not p.requires_grad for p in toy.backend.module.parameters())
    toy.backend._forward.verify_frozen(full=True)


def test_states_follow_the_given_positions(monkeypatch):
    toy = toy_backend(monkeypatch)
    valid = torch.ones((1, 5), dtype=torch.bool)
    seen = visibility(valid, "causal")
    embeds = continuous(torch.float64, 3, (1, 5, 2048))
    runs = {}
    for label, positions in (
        ("contiguous", [0, 1, 2, 3, 4]),
        ("gap", [0, 1, 2, 9, 10]),
        ("shifted", [5, 6, 7, 8, 9]),
        ("far", [600, 601, 602, 603, 604]),
    ):
        context = CleanContext(embeds, valid, torch.tensor([positions]), seen)
        with torch.no_grad():
            runs[label] = toy.backend.encode_context(context).hidden
            expected = oracle_states(toy.oracle, context, torch.float64)
        torch.testing.assert_close(runs[label], expected, **STATE_TOL[torch.float64])
    # Causal rows before the gap see the same rows at the same positions: unchanged.
    assert torch.equal(runs["gap"][0, :3], runs["contiguous"][0, :3])
    # The given positions are used, not renumbered: the gap moves the later rows
    # (measured 8.7e-2 and 9.9e-2 on states of magnitude 3.8).
    assert float((runs["gap"][0, 3:] - runs["contiguous"][0, 3:]).abs().amax(-1).min()) > 1e-2
    # Rotary scores depend only on relative positions, so a uniform shift keeps the
    # states. v1 builds its rotary tables in FP32 and casts them, so this holds to
    # FP32 precision only: measured 5.5e-7 (+5) and 5.1e-7 (+600); row 0 sees only
    # itself and matches exactly.
    for label in ("shifted", "far"):
        torch.testing.assert_close(runs[label], runs["contiguous"], rtol=0, atol=5e-6)
        assert torch.equal(runs[label][0, 0], runs["contiguous"][0, 0])


def test_states_take_the_model_dtype_and_gradients_keep_the_input_dtype(monkeypatch):
    valid, positions, index_map = layout("interior-invalid")
    seen = visibility(valid, "bidirectional")
    toy = toy_backend(monkeypatch, torch.float64)
    base = with_nan_rows(continuous(torch.float32), valid)
    leaf = base.clone().requires_grad_(True)
    states = toy.backend.encode_context(CleanContext(leaf, valid, positions, seen))
    check_states(states, valid, index_map, torch.float64)
    expected = oracle_states(toy.oracle, CleanContext(base, valid, positions, seen), torch.float64)
    torch.testing.assert_close(
        states.hidden.detach(), expected.detach(), **STATE_TOL[torch.float64]
    )
    cotangent = continuous(torch.float64, seed=9)
    (states.hidden * cotangent).sum().backward()
    dense_experts(monkeypatch, toy.oracle)
    other = base.clone().requires_grad_(True)
    dense = oracle_states(toy.oracle, CleanContext(other, valid, positions, seen), torch.float64)
    (grad,) = torch.autograd.grad((dense * cotangent).sum(), other)
    assert leaf.grad.dtype == torch.float32
    torch.testing.assert_close(leaf.grad, grad, rtol=1e-5, atol=1e-6)
    # A BF16 model returns BF16 states for FP64 inputs.
    low = toy_backend(monkeypatch, torch.bfloat16)
    base = with_nan_rows(continuous(torch.float64), valid)
    with torch.no_grad():
        states = low.backend.encode_context(CleanContext(base, valid, positions, seen))
        expected = oracle_states(
            low.oracle, CleanContext(base, valid, positions, seen), torch.bfloat16
        )
    check_states(states, valid, index_map, torch.bfloat16)
    torch.testing.assert_close(states.hidden, expected, **STATE_TOL[torch.bfloat16])


def test_encode_context_restores_every_mode_and_keeps_the_model_frozen(monkeypatch):
    toy = toy_backend(monkeypatch)
    valid, positions, _ = layout("left-padded")
    seen = visibility(valid, "causal")
    base = with_nan_rows(continuous(torch.float64), valid)
    context = CleanContext(base, valid, positions, seen)
    modules = list(toy.bound.model.modules())
    flags = [module.training for module in modules]
    assert not any(flags)  # the v1 model stays in eval mode
    toy.backend.module.train(True)
    rng, default = torch.random.get_rng_state(), torch.get_default_dtype()
    with torch.no_grad():
        quiet = toy.backend.encode_context(context)
        assert not torch.is_grad_enabled()
    with torch.inference_mode():
        inference = toy.backend.encode_context(context)
        assert torch.is_inference_mode_enabled()
    plain = toy.backend.encode_context(context)
    assert not plain.hidden.requires_grad  # frozen weights and a constant input
    leaf = base.clone().requires_grad_(True)
    graph = toy.backend.encode_context(CleanContext(leaf, valid, positions, seen))
    for states in (inference, plain, graph):
        assert torch.equal(states.hidden.detach(), quiet.hidden)
    graph.hidden.sum().backward()
    assert leaf.grad is not None and bool(leaf.grad.abs().max() > 0)
    # Every flag and global the call could touch is as it was.
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    assert toy.backend.module.training is True
    assert [module.training for module in modules] == flags
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.get_default_dtype() == default
    assert all(p.grad is None and not p.requires_grad for p in toy.backend.module.parameters())
    toy.backend._forward.verify_frozen(full=True)
    # No state carries over between calls: another context, then the first again.
    with torch.no_grad():
        toy.backend.encode_context(clean_context(name="interior-invalid", kind="causal"))
        assert torch.equal(toy.backend.encode_context(context).hidden, quiet.hidden)


# Instrumentation.


def leaves(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from leaves(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    else:
        yield value


class Consumers(TorchFunctionMode):
    """Record each tensor-producing torch call that takes a watched tensor as an argument.

    Metadata reads by the binding checks (``data_ptr``, ``shape``, ``requires_grad``
    and the like) return no tensor, so they are not consumers.
    """

    def __init__(self, watched=None):
        super().__init__()
        self.watched = dict(watched or {})
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if any(isinstance(item, torch.Tensor) for item in leaves(out)):
            for name, tensor in list(self.watched.items()):
                if any(item is tensor for item in leaves((args, kwargs))):
                    self.calls.append((name, func))
        return out


def clean_context(dtype=torch.float64, name="interior-invalid", kind="bidirectional"):
    valid, positions, _ = layout(name)
    embeds = with_nan_rows(continuous(dtype), valid)
    return CleanContext(embeds, valid, positions, visibility(valid, kind))


def test_no_vocabulary_projection_or_token_embedding_runs(monkeypatch):
    toy = toy_backend(monkeypatch)
    plan = toy.backend._forward._plan
    watched = {"lm_head": plan.lm_head.weight, "word_embeddings": plan.embeddings.weight}
    context = clean_context()
    with Consumers(watched) as mode:
        toy.backend.encode_context(context)
    assert mode.calls == []
    # Positive control: the same recorder sees both in a v1 training forward.
    batch = toy.backend.compile([example("e", *CASES["one-block"])], mode="eval", rng=generator(0))
    with Consumers(watched) as mode:
        toy.backend.training_terms(batch, rng=generator(0))
    assert mode.calls == [("word_embeddings", functional.embedding), ("lm_head", functional.linear)]


def test_the_states_are_the_final_norm_of_one_backbone_run_used_once(monkeypatch):
    toy = toy_backend(monkeypatch)
    plan = toy.backend._forward._plan
    calls, norms = [], []
    run_backbone, rms_norm = u2_native._run_backbone, u2_native._rms_norm
    mode = Consumers()

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return run_backbone(*args, **kwargs)

    def recorded(module, hidden):
        out = rms_norm(module, hidden)
        norms.append((module, out))
        if module is plan.norm:
            mode.watched["final"] = out
        return out

    monkeypatch.setattr(u2_native, "_run_backbone", counted)
    monkeypatch.setattr(u2_native, "_rms_norm", recorded)
    context = clean_context()
    with mode:
        states = toy.backend.encode_context(context)
    # One backbone run over zeroed invalid rows; an invalid row sees only itself.
    ((args, kwargs),) = calls
    valid = context.valid
    allowed = torch.where(valid[:, :, None], context.visibility, torch.eye(5, dtype=torch.bool))
    low = torch.tensor(torch.finfo(torch.float64).min, dtype=torch.float64)
    mask = torch.where(allowed, torch.zeros((), dtype=torch.float64), low)[:, None]
    assert len(args) == 4 and kwargs == {} and args[0] is plan
    assert torch.equal(args[1], torch.where(valid[..., None], context.embeds, 0.0))
    assert torch.equal(args[2], torch.where(valid, context.positions, 0))
    assert args[3].dtype == torch.float64 and torch.equal(args[3], mask)
    # Two layer norms and two attention q/k norms per layer, then the final norm.
    assert len(norms) == 4 * len(plan.layers) + 1
    assert [module is plan.norm for module, _ in norms] == [False] * (len(norms) - 1) + [True]
    final = norms[-1][1]
    assert torch.equal(states.hidden[valid], final[valid])
    assert not bool(states.hidden[~valid].any())
    # The final norm output is consumed exactly once: masking its invalid rows.
    assert mode.calls == [("final", torch.where)]


def raiser(name):
    def refuse(*args, **kwargs):
        raise AssertionError(f"{name} ran during encode_context")

    return refuse


def test_no_sampling_corruption_or_text_loss_runs(monkeypatch):
    toy = toy_backend(monkeypatch)
    context = clean_context()
    with torch.no_grad():
        expected = toy.backend.encode_context(context).hidden
    for owner, name in (
        (u2_adapter, "compile_text_batch"),
        (u2_adapter, "masked_categorical_sums"),
        (u2_adapter, "generate_blocks"),
        (u2_adapter, "U2ReferenceAdapter"),
        (u2_native, "prepare_native_batch"),
        (u2_native, "native_objective"),
        (U2NativeForward, "forward"),
        (U2NativeForward, "_step"),
    ):
        monkeypatch.setattr(owner, name, raiser(name))
    rng = torch.random.get_rng_state()
    with torch.no_grad():
        assert torch.equal(toy.backend.encode_context(context).hidden, expected)
    assert torch.equal(torch.random.get_rng_state(), rng)  # no corruption draw


def test_clean_contexts_the_backbone_cannot_serve_are_refused(monkeypatch):
    toy = toy_backend(monkeypatch, max_positions=16)
    runs = []
    run_backbone = u2_native._run_backbone

    def counted(*args, **kwargs):
        runs.append(1)
        return run_backbone(*args, **kwargs)

    monkeypatch.setattr(u2_native, "_run_backbone", counted)
    valid = torch.ones((1, 3), dtype=torch.bool)
    seen = visibility(valid, "causal")
    good = continuous(torch.float64, 2, (1, 3, 2048))
    with pytest.raises(TypeError, match="^encode_context needs a CleanContext$"):
        toy.backend.encode_context((good, valid, torch.arange(3)[None], seen))
    narrow = CleanContext(good[..., :16], valid, torch.arange(3)[None], seen)
    with pytest.raises(ValueError, match="^context width 16 differs from the input width 2048$"):
        toy.backend.encode_context(narrow)
    long = torch.ones((1, 17), dtype=torch.bool)
    wide = CleanContext(
        continuous(torch.float64, 2, (1, 17, 2048)),
        long,
        torch.arange(17)[None],
        visibility(long, "causal"),
    )
    with pytest.raises(ValueError, match="^context length 17 exceeds the context capacity 16$"):
        toy.backend.encode_context(wide)
    far = CleanContext(good, valid, torch.tensor([[0, 1, 16]]), seen)
    with pytest.raises(ValueError, match=r"^context positions must lie in \[0, 16\)$"):
        toy.backend.encode_context(far)
    blind = seen.clone()
    blind[0, 1] = False
    with pytest.raises(ValueError, match="^every valid context row must see at least one row$"):
        toy.backend.encode_context(CleanContext(good, valid, torch.arange(3)[None], blind))
    assert runs == []
    # Positions on invalid rows are never read; a nonfinite valid row fails after the run.
    part = torch.tensor([[True, True, False]])
    ignored = CleanContext(good, part, torch.tensor([[0, 1, 99]]), visibility(part, "causal"))
    with torch.no_grad():
        states = toy.backend.encode_context(ignored)
    assert torch.equal(states.index_map, torch.tensor([[0, 1, -1]]))
    poisoned = good.clone()
    poisoned[0, 1, 0] = float("inf")
    with pytest.raises(ValueError, match="^context states are not finite$"):
        toy.backend.encode_context(CleanContext(poisoned, valid, torch.arange(3)[None], seen))
    assert len(runs) == 2
    toy.backend._forward.verify_frozen(full=True)
