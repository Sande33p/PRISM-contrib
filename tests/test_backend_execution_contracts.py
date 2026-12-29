"""Execution contracts and the adapter factory, without any real model.

The fakes below exercise factory plumbing and conformance checks only. They
never stand in for model support, which each adapter's own tests establish.
"""

import sys
import types
from types import MappingProxyType

import pytest
import torch
from src.backends import capabilities, factory
from src.backends.contracts import BackendDescriptor
from src.backends.execution import (
    BackendBatch,
    BackendCapabilities,
    BackendIdentity,
    CleanContext,
    Completion,
    ContextStates,
    Example,
    GenerationOptions,
    LanguageBackend,
    LossTerm,
    Observation,
    Prompt,
    Turn,
    combine_terms,
)

_U2 = capabilities._U2_NATIVE_CAPABILITIES
P01 = {"rtol": 1e-5, "atol": 1e-6}  # the frozen CPU FP32 tolerances
# A small expected value (a gradient of 3e-4) hides a 5e-7 error inside P01's
# atol, so those checks also bound the relative error alone (stricter than P01).
RELATIVE = {"rtol": 1e-5, "atol": 0.0}


def _identity(**overrides):
    fields = dict(
        backend="u2_native",
        preset="u2_native",
        model_id="fixture/u2",
        revision="0" * 40,
        tokenizer_digest="sha256:" + "1" * 64,
        implementation_digest="sha256:" + "2" * 64,
        vocab_size=32,
        hidden_size=8,
        mask_token_id=3,
        eos_token_ids=(2,),
    )
    fields.update(overrides)
    return BackendIdentity(**fields)


def test_identity_validation():
    assert _identity().eos_token_ids == (2,)
    for overrides in (
        {"backend": ""},
        {"vocab_size": 0},
        {"mask_token_id": 32},
        {"eos_token_ids": ()},
        {"eos_token_ids": [2]},
        {"eos_token_ids": (3,)},
        {"eos_token_ids": (2, 2)},
        {"hidden_size": True},
        {"contract_version": 2},
    ):
        with pytest.raises(ValueError):
            _identity(**overrides)


def test_capabilities_are_explicit_subsets_of_the_vocabulary():
    caps = BackendCapabilities(_U2)
    assert caps.supports("clean_context_states")
    assert not caps.supports("autoregressive_generate")
    with pytest.raises(ValueError, match="does not support"):
        caps.require("autoregressive_generate", backend="u2_native")
    with pytest.raises(ValueError, match="Unknown capability"):
        caps.require("diffusion", backend="u2_native")
    with pytest.raises(ValueError, match="Unknown capabilities"):
        BackendCapabilities(frozenset({"diffusion"}))
    with pytest.raises(ValueError):
        BackendCapabilities("clean_context_states")


def test_turns_examples_and_prompts():
    answer = Turn("assistant", "42", target=True)
    example = Example("ex-1", (Turn("user", "question"), answer))
    assert example.target_index == 1
    with pytest.raises(ValueError, match="only assistant"):
        Turn("user", "x", target=True)
    with pytest.raises(ValueError, match="role"):
        Turn("tool", "x")
    with pytest.raises(ValueError, match="last turn"):
        Example("ex", (answer, Turn("user", "later")))
    with pytest.raises(ValueError, match="at most one"):
        Example("ex", (answer, Turn("assistant", "b", target=True)))
    rows = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="inside the target"):
        Example("ex", (Turn("user", "q"), answer), (Observation(1, rows, "image0"),))
    with pytest.raises(ValueError, match="out of range"):
        Example("ex", (Turn("user", "q"),), (Observation(1, rows, "image0"),))
    with pytest.raises(ValueError):
        Observation(0, torch.zeros(2, 8, dtype=torch.long), "image0")
    with pytest.raises(ValueError, match="target"):
        Prompt("req", (Turn("user", "q"), answer))
    Prompt("req", (Turn("user", "q"),), (Observation(0, rows, "image0"),))


def test_batch_validation():
    BackendBatch("u2_native", "train", ("a", "b"), payload=object(), target_tokens=3)
    for args in (
        ("u2_native", "generate", ("a",), None, 0),
        ("u2_native", "train", (), None, 0),
        ("u2_native", "train", ("a", "a"), None, 0),
        ("u2_native", "eval", ("a",), None, -1),
    ):
        with pytest.raises(ValueError):
            BackendBatch(*args)


def _term(name="t", rows=2, total=3.0, weight=2.0, coefficient=1.0):
    loss = torch.tensor(total, requires_grad=True)
    return LossTerm(
        name,
        loss_sum=loss,
        effective_weight=torch.tensor(weight),
        coefficient=coefficient,
        rows=torch.zeros(rows, 2, dtype=torch.long),
    ), loss


def test_loss_term_reduction_and_zero_rows():
    term, loss = _term(total=3.0, weight=2.0, coefficient=0.3)
    torch.testing.assert_close(term.value(), torch.tensor(0.45), **P01)
    term.value().backward()
    torch.testing.assert_close(loss.grad, torch.tensor(0.15), **P01)
    empty, empty_loss = _term(rows=0, total=0.0, weight=0.0)
    value = empty.value()
    assert value.item() == 0.0 and value.requires_grad
    value.backward()
    assert empty_loss.grad.item() == 0.0
    with pytest.raises(ValueError, match="no supervised rows"):
        _term(rows=0, weight=1.0)
    with pytest.raises(ValueError, match="detached"):
        LossTerm(
            "t",
            torch.tensor(1.0),
            torch.tensor(1.0, requires_grad=True),
            1.0,
            torch.zeros(1, 2, dtype=torch.long),
        )
    with pytest.raises(ValueError, match="coefficient"):
        _term(coefficient=True)
    with pytest.raises(ValueError, match="rows"):
        LossTerm(
            "t", torch.tensor(1.0), torch.tensor(1.0), 1.0, torch.zeros(1, 3, dtype=torch.long)
        )


def _mixed_term(name, *, total, weight, loss_dtype, weight_dtype, coefficient=0.3):
    loss = torch.tensor(total, dtype=loss_dtype, requires_grad=True)
    term = LossTerm(
        name,
        loss_sum=loss,
        effective_weight=torch.tensor(weight, dtype=weight_dtype),
        coefficient=coefficient,
        rows=torch.zeros(3, 2, dtype=torch.long),
    )
    return term, loss


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_loss_term_normalizes_in_at_least_fp32(weight_dtype):
    # 1000 is exact in BF16 and FP16, so any error comes from the arithmetic.
    term, loss = _mixed_term(
        "t", total=1000.0, weight=1000.0, loss_dtype=torch.float32, weight_dtype=weight_dtype
    )
    value = term.value()
    assert value.dtype == torch.float32
    # Hand oracle: 0.3 * 1000 / 1000 and d/dloss = 0.3 / 1000.
    torch.testing.assert_close(value, torch.tensor(0.3), **P01)
    value.backward()
    torch.testing.assert_close(loss.grad, torch.tensor(0.3 / 1000.0), **P01)
    torch.testing.assert_close(loss.grad, torch.tensor(0.3 / 1000.0), **RELATIVE)


def test_loss_term_keeps_fp64_and_a_consistent_zero():
    term, loss = _mixed_term(
        "t", total=1000.0, weight=1000.0, loss_dtype=torch.float64, weight_dtype=torch.bfloat16
    )
    value = term.value()
    assert value.dtype == torch.float64
    # An FP32 step anywhere would be off by about 1e-8 relative.
    exact = {"rtol": 1e-12, "atol": 0.0}
    torch.testing.assert_close(value, torch.tensor(0.3, dtype=torch.float64), **exact)
    value.backward()
    torch.testing.assert_close(loss.grad, torch.tensor(0.3 / 1000.0, dtype=torch.float64), **exact)
    for loss_dtype, weight_dtype, want in (
        (torch.float32, torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float16, torch.float32),
        (torch.float64, torch.float16, torch.float64),
    ):
        empty_loss = torch.tensor(0.0, dtype=loss_dtype, requires_grad=True)
        empty = LossTerm(
            "empty",
            loss_sum=empty_loss,
            effective_weight=torch.tensor(0.0, dtype=weight_dtype),
            coefficient=0.3,
            rows=torch.zeros(0, 2, dtype=torch.long),
        )
        zero = empty.value()
        assert (zero.dtype, zero.item(), zero.requires_grad) == (want, 0.0, True)
        zero.backward()
        assert empty_loss.grad.item() == 0.0


def test_combine_terms_over_mixed_dtypes():
    ce, ce_loss = _mixed_term(
        "causal_ce",
        total=1000.0,
        weight=1000.0,
        loss_dtype=torch.float32,
        weight_dtype=torch.bfloat16,
        coefficient=1.0,
    )
    block, block_loss = _mixed_term(
        "block_diffusion",
        total=1000.0,
        weight=1000.0,
        loss_dtype=torch.float32,
        weight_dtype=torch.float16,
    )
    total = combine_terms([ce, block])
    assert total.dtype == torch.float32
    torch.testing.assert_close(total, torch.tensor(1.0 + 0.3), **P01)
    total.backward()
    for leaf, want in ((ce_loss, 1.0 / 1000.0), (block_loss, 0.3 / 1000.0)):
        torch.testing.assert_close(leaf.grad, torch.tensor(want), **P01)
        torch.testing.assert_close(leaf.grad, torch.tensor(want), **RELATIVE)
    # An FP64 term widens the whole sum; the FP32 term's gradient stays FP32.
    wide, wide_loss = _mixed_term(
        "wide", total=500.0, weight=250.0, loss_dtype=torch.float64, weight_dtype=torch.float32
    )
    ce_loss.grad = None
    mixed = combine_terms([ce, wide])
    assert mixed.dtype == torch.float64
    torch.testing.assert_close(mixed, torch.tensor(1.0 + 0.6, dtype=torch.float64), **P01)
    mixed.backward()
    torch.testing.assert_close(ce_loss.grad, torch.tensor(1.0 / 1000.0), **RELATIVE)
    wide_grad = torch.tensor(0.3 / 250.0, dtype=torch.float64)
    torch.testing.assert_close(wide_loss.grad, wide_grad, **RELATIVE)


def test_combine_terms_requires_distinct_names():
    ce, ce_loss = _term("causal_ce", total=2.0, weight=1.0)
    block, block_loss = _term("block_diffusion", total=4.0, weight=2.0, coefficient=0.3)
    total = combine_terms([ce, block])
    # Hand oracle: 1.0 * 2 / 1 + 0.3 * 4 / 2, with gradients 1 / 1 and 0.3 / 2.
    torch.testing.assert_close(total, torch.tensor(2.6), **P01)
    total.backward()
    torch.testing.assert_close(ce_loss.grad, torch.tensor(1.0), **P01)
    torch.testing.assert_close(block_loss.grad, torch.tensor(0.15), **P01)
    with pytest.raises(ValueError, match="distinct"):
        combine_terms([ce, ce])
    with pytest.raises(ValueError):
        combine_terms([])


def test_generation_options_and_completion():
    options = GenerationOptions(8, {"block_length": 32})
    assert options.native["block_length"] == 32
    with pytest.raises(TypeError):
        options.native["block_length"] = 1
    with pytest.raises(ValueError):
        GenerationOptions(-1)
    done = Completion("req", (5, 6), "ab", "eoa", {"nfe": 4})
    assert done.length == 2 and done.diagnostics["nfe"] == 4
    with pytest.raises(ValueError, match="stop_reason"):
        Completion("req", (5,), "a", "stop")
    with pytest.raises(ValueError):
        Completion("req", [5], "a", "eoa")


def test_clean_context_and_states_shapes():
    valid = torch.tensor([[True, True, False]])
    visibility = torch.zeros(1, 3, 3, dtype=torch.bool)
    visibility[0, :2, :2] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    positions = torch.tensor([[0, 1, 0]])
    context = CleanContext(torch.zeros(1, 3, 8), valid, positions, visibility)
    assert context.embeds.shape == (1, 3, 8)
    # Row 2 is invalid: it may be neither a visible key, nor a query that sees anything.
    for query, key in ((0, 2), (2, 0), (2, 2)):
        leaky = visibility.clone()
        leaky[0, query, key] = True
        with pytest.raises(ValueError, match="invalid rows"):
            CleanContext(torch.zeros(1, 3, 8), valid, positions, leaky)
    with pytest.raises(ValueError, match="positions"):
        CleanContext(torch.zeros(1, 3, 8), valid, torch.tensor([[0, -1, 0]]), visibility)
    ContextStates(torch.zeros(1, 3, 8), valid, torch.tensor([[0, 1, -1]]))
    with pytest.raises(ValueError, match="index_map"):
        ContextStates(torch.zeros(1, 3, 8), valid, torch.tensor([[0, 1, 2]]))


class _FakeBackend:
    """Conformance-only stand-in; it has no model behavior."""

    def __init__(self, preset, **overrides):
        self.identity = overrides.get("identity", _identity(preset=preset))
        self.capabilities = overrides.get("capabilities", BackendCapabilities(_U2))
        self.input_width = overrides.get("input_width", 8)
        self.module = torch.nn.Module()

    def embed_tokens(self, token_ids):
        raise AssertionError("not exercised")

    def compile(self, examples, *, mode, rng):
        raise AssertionError("not exercised")

    def training_terms(self, batch, *, rng):
        raise AssertionError("not exercised")

    def generate(self, prompts, options, *, rng):
        raise AssertionError("not exercised")

    def encode_context(self, context):
        raise AssertionError("not exercised")


@pytest.fixture
def u2_available(monkeypatch):
    """Mark u2_native existing and inject fake option and adapter modules."""
    registry = dict(capabilities._BACKENDS)
    registry["u2_native"] = BackendDescriptor("u2_native", capabilities=_U2)
    monkeypatch.setattr(capabilities, "_BACKENDS", MappingProxyType(registry))
    calls = {"parse": [], "parsed": [], "create": []}
    options_module = types.ModuleType("src.backends.u2_options")

    def parse_options(mapping):
        unknown = set(mapping) - {"root"}
        if unknown:
            raise ValueError(f"unknown u2_native option(s): {sorted(unknown)}")
        calls["parse"].append(dict(mapping))
        parsed = types.SimpleNamespace(source=dict(mapping))  # a fresh object per call
        calls["parsed"].append(parsed)
        return parsed

    options_module.parse_options = parse_options
    adapter_module = types.ModuleType("src.backends.u2_adapter")
    adapter_module.overrides = {}

    def create_backend(options, *, preset, device, dtype):
        calls["create"].append((options, preset, device, dtype))
        return _FakeBackend(preset, **adapter_module.overrides)

    adapter_module.create_backend = create_backend
    monkeypatch.setitem(sys.modules, "src.backends.u2_options", options_module)
    monkeypatch.setitem(sys.modules, "src.backends.u2_adapter", adapter_module)
    return calls, adapter_module


def test_factory_rejects_non_factory_and_planned_backends():
    for name in ("local_ar", "hf_ar", "u2_reference", "missing", None):
        with pytest.raises(ValueError, match="no execution factory"):
            factory.parse_backend_options(name, {})
        with pytest.raises(ValueError, match="no execution factory"):
            factory.create_language_backend(name, {}, preset="p")
    for name in ("u2_native", "nemotron_diffusion"):
        if capabilities.describe_backend(name).status == "planned":
            with pytest.raises(NotImplementedError, match="no fallback"):
                factory.parse_backend_options(name, {})


def test_factory_builds_only_the_selected_adapter(u2_available, monkeypatch):
    calls, _ = u2_available
    # Restored afterwards: other tests hold these module objects and patch them.
    monkeypatch.delitem(sys.modules, "src.backends.nemotron_adapter", raising=False)
    monkeypatch.delitem(sys.modules, "src.backends.nemotron_options", raising=False)
    # Values that differ from every default, so a dropped or swapped argument shows.
    device, dtype = torch.device("meta"), torch.float64
    built = factory.create_language_backend(
        "u2_native", {"root": "/assets"}, preset="u2_native", device=device, dtype=dtype
    )
    assert isinstance(built, LanguageBackend)
    assert calls["parse"] == [{"root": "/assets"}]
    (parsed,) = calls["parsed"]
    assert calls["create"] == [(parsed, "u2_native", device, dtype)]
    assert calls["create"][0][0] is parsed  # the parser's own object, not a copy
    assert "src.backends.nemotron_adapter" not in sys.modules
    assert "src.backends.nemotron_options" not in sys.modules
    with pytest.raises(ValueError, match="unknown u2_native option"):
        factory.create_language_backend("u2_native", {"threshold": 0.9}, preset="u2_native")
    with pytest.raises(ValueError, match="mapping"):
        factory.parse_backend_options("u2_native", ["root"])


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"identity": _identity(backend="nemotron_diffusion")}, "identity"),
        ({"identity": _identity(preset="other")}, "preset"),
        (
            {"capabilities": BackendCapabilities(frozenset({"clean_context_states"}))},
            "capabilities",
        ),
        ({"input_width": 16}, "input width"),
    ],
)
def test_factory_conformance_checks(u2_available, overrides, message):
    _, adapter_module = u2_available
    adapter_module.overrides = overrides
    with pytest.raises(TypeError, match=message):
        factory.create_language_backend("u2_native", {}, preset="u2_native")


def test_model_config_backend_options(u2_available):
    from src.config import ModelConfig

    calls, _ = u2_available
    for backend, backbone in ((None, None), ("local_ar", None), ("hf_ar", "fixture/model")):
        with pytest.raises(ValueError, match="backend_options"):
            ModelConfig(backend=backend, llm_backbone_id=backbone, backend_options={"root": "x"})
    assert ModelConfig().backend_options is None
    config = ModelConfig(backend="u2_native", backend_options={"root": "/assets"})
    assert config.backend_options == {"root": "/assets"}
    assert calls["parse"][-1] == {"root": "/assets"}
    with pytest.raises(ValueError, match="unknown u2_native option"):
        ModelConfig(backend="u2_native", backend_options={"bad": 1})
    with pytest.raises(ValueError, match="conflicts with a nonempty llm_backbone_id"):
        ModelConfig(backend="u2_native", llm_backbone_id="fixture/model")


def test_model_config_implemented_factory_backend_parses_strictly():
    from src.config import ModelConfig

    assert capabilities.describe_backend("nemotron_diffusion").status == "existing"
    config = ModelConfig(backend="nemotron_diffusion", backend_options={})
    assert config.backend_options == {}
    with pytest.raises(ValueError, match="unknown nemotron_diffusion option 'bogus'"):
        ModelConfig(backend="nemotron_diffusion", backend_options={"bogus": 1})
    with pytest.raises(ValueError, match="conflicts with a nonempty llm_backbone_id"):
        ModelConfig(backend="nemotron_diffusion", llm_backbone_id="fixture/model")
