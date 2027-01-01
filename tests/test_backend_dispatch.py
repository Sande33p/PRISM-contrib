"""Adapter-built backend selection and dispatch through ``UnifiedTransformer``.

Plumbing test only. ``_PlumbingBackend`` is a conformant ``LanguageBackend``
with no model behavior: its loss terms, completions and context states are
closed-form functions of fixed weights and the caller's generator, so every
expected value below is computed by hand. These tests prove selection,
registration and dispatch; they say nothing about U2 or Nemotron support,
which each adapter's own tests establish. The fake options and adapter
modules are injected the way ``tests/test_backend_execution_contracts.py``
does it.
"""

import copy
import inspect
import random
import sys
import types
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import src.model as model_module
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import typing_extensions
from omegaconf import OmegaConf
from src.backends import capabilities, execution, factory
from src.backends.capabilities import describe_backend
from src.backends.contracts import BackendDescriptor
from src.backends.execution import (
    BackendBatch,
    BackendCapabilities,
    BackendIdentity,
    Completion,
    ContextStates,
    Example,
    GenerationOptions,
    LanguageBackend,
    LossTerm,
    Prompt,
    Turn,
    is_language_backend,
)
from src.config import ModelConfig
from src.decoders.base import OutputDecoder
from src.model import UnifiedTransformer

pytestmark = pytest.mark.unit
FACTORY_BACKENDS = ("u2_native", "nemotron_diffusion")
_LOSS = frozenset({"masked_diffusion_loss", "joint_causal_diffusion_loss"})
_TOL = {"rtol": 1e-5, "atol": 1e-6}


class _ParsedOptions:
    """Distinct parsed-options object, so the factory hand-off is checked by identity."""

    def __init__(self, mapping):
        self.mapping = dict(mapping)


class _PlumbingModule(nn.Module):
    """Plumbing test only: fixed weights drawn from a private generator."""

    def __init__(self, device=None, dtype=None):
        super().__init__()
        generator = torch.Generator().manual_seed(1234)
        embed = torch.randn(32, 8, generator=generator)
        mix = torch.randn(8, 8, generator=generator) / 8**0.5
        self.embed = nn.Parameter(embed.to(device=device, dtype=dtype))
        self.mix = nn.Parameter(mix.to(device=device, dtype=dtype))
        self.register_buffer("scale", torch.tensor(2.0).to(device=device, dtype=dtype))


class _PlumbingBackend:
    """Plumbing test only: a conformant ``LanguageBackend`` with no model behavior.

    ``compile`` draws one noise value per example and ``training_terms`` one
    more scalar, both from the caller's generator. The two terms are
    ``causal = sum(len * mix[0, 0])`` and ``diffusion = sum(noise * len) *
    mix[1, 1] * extra``, each normalized by the supervised length (coefficients
    1 and 0.3). ``generate`` draws ``randint(4, 32)`` tokens and
    ``encode_context`` returns ``tanh(embeds @ mix) * scale`` for the valid rows
    in reverse order, with one extra padding row, so the caller must realign
    them through ``index_map``. Every call is recorded.
    """

    def __init__(self, name, preset, names, *, device=None, dtype=None, identity=None):
        fields = dict(
            backend=name,
            preset=preset,
            model_id="fixture/plumbing",
            revision="0" * 40,
            tokenizer_digest="sha256:" + "1" * 64,
            implementation_digest="sha256:" + "2" * 64,
            vocab_size=32,
            hidden_size=8,
            mask_token_id=3,
            eos_token_ids=(2,),
        )
        fields.update(identity or {})
        self.identity = BackendIdentity(**fields)
        self.input_width = 8
        self.capabilities = BackendCapabilities(frozenset(names))
        self.module = _PlumbingModule(device, dtype)
        self.calls = []

    def embed_tokens(self, token_ids):
        self.calls.append(("embed_tokens", token_ids))
        return self.module.embed[token_ids]

    def compile(self, examples, *, mode, rng):
        lengths = torch.tensor(
            [
                0.0 if example.target_index is None else float(len(example.turns[-1].text))
                for example in examples
            ]
        )
        noise = torch.rand(len(examples), generator=rng)
        batch = BackendBatch(
            backend=self.identity.backend,
            mode=mode,
            example_ids=tuple(example.example_id for example in examples),
            payload={"lengths": lengths, "noise": noise},
            target_tokens=int(lengths.sum()),
        )
        self.calls.append(("compile", examples, mode, rng, batch))
        return batch

    def training_terms(self, batch, *, rng):
        lengths, noise = batch.payload["lengths"], batch.payload["noise"]
        extra = torch.rand((), generator=rng)
        rows = torch.tensor(
            [(row, t) for row, n in enumerate(lengths.tolist()) for t in range(int(n))],
            dtype=torch.long,
        ).reshape(-1, 2)
        weight = lengths.sum()
        mix = self.module.mix
        terms = (
            LossTerm("causal", (lengths * mix[0, 0]).sum(), weight, 1.0, rows),
            LossTerm("diffusion", (noise * lengths).sum() * mix[1, 1] * extra, weight, 0.3, rows),
        )
        self.calls.append(("training_terms", batch, rng))
        return terms

    def generate(self, prompts, options, *, rng):
        tokens = torch.randint(4, 32, (len(prompts), options.max_new_tokens), generator=rng)
        self.calls.append(("generate", prompts, options, rng, torch.is_grad_enabled()))
        return tuple(
            Completion(
                request_id=prompt.request_id,
                token_ids=tuple(row),
                text="",
                stop_reason="length",
                diagnostics={"steps": options.native.get("steps")},
            )
            for prompt, row in zip(prompts, tokens.tolist(), strict=True)
        )

    def encode_context(self, context):
        self.calls.append(("encode_context", context))
        states = torch.tanh(context.embeds @ self.module.mix) * self.module.scale
        batch, length, width = states.shape
        hidden, valid, index_map = [], [], []
        for row in range(batch):
            kept = context.valid[row].nonzero().flatten().flip(0).tolist()
            pad = length + 1 - len(kept)
            hidden.append(torch.cat([states[row, kept], states.new_zeros(pad, width)]))
            valid.append(torch.tensor([True] * len(kept) + [False] * pad))
            index_map.append(torch.tensor(kept + [-1] * pad))
        return ContextStates(
            hidden=torch.stack(hidden), valid=torch.stack(valid), index_map=torch.stack(index_map)
        )


class _ModuleBackend(nn.Module):
    """Plumbing test only: an adapter whose backend object is itself an ``nn.Module``."""

    def __init__(self, inner, *, leak):
        super().__init__()
        self.identity = inner.identity
        self.input_width = inner.input_width
        self.capabilities = inner.capabilities
        self.module = inner.module
        object.__setattr__(self, "inner", inner)
        if leak:
            self.stray = nn.Parameter(torch.zeros(1))

    def embed_tokens(self, token_ids):
        return self.inner.embed_tokens(token_ids)

    def compile(self, examples, *, mode, rng):
        return self.inner.compile(examples, mode=mode, rng=rng)

    def training_terms(self, batch, *, rng):
        return self.inner.training_terms(batch, rng=rng)

    def generate(self, prompts, options, *, rng):
        return self.inner.generate(prompts, options, rng=rng)

    def encode_context(self, context):
        return self.inner.encode_context(context)


class _GetattrBackend:
    """Plumbing test only: serves every backend member through ``__getattr__``, storing none."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, member):
        if member.startswith("_"):
            raise AttributeError(member)
        return getattr(self._inner, member)


class _ForbidImports:
    """Meta-path finder that fails any import of the named modules."""

    def __init__(self, names):
        self.names = frozenset(names)
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.names:
            self.attempts.append(fullname)
            raise AssertionError(f"{fullname} must not be imported")
        return None


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")


@pytest.fixture
def install(monkeypatch):
    """Mark one factory backend existing, with fake option and adapter modules."""

    def _install(name, names=None, *, forbid_others=True):
        names = describe_backend(name).capabilities if names is None else frozenset(names)
        registry = dict(capabilities._BACKENDS)
        registry[name] = BackendDescriptor(name, capabilities=names)
        monkeypatch.setattr(capabilities, "_BACKENDS", MappingProxyType(registry))
        options_name, adapter_name = factory.adapter_modules(name)
        calls = {"parse": [], "create": []}
        options_module = types.ModuleType(options_name)

        def parse_options(mapping):
            assert isinstance(mapping, MappingProxyType)
            unknown = set(mapping) - {"root"}
            if unknown:
                raise ValueError(f"unknown {name} option(s): {sorted(unknown)}")
            parsed = _ParsedOptions(mapping)
            calls["parse"].append(parsed)
            return parsed

        options_module.parse_options = parse_options
        adapter_module = types.ModuleType(adapter_name)
        adapter_module.error = None
        adapter_module.identity = None
        adapter_module.wrap = None
        adapter_module.built = []

        def create_backend(options, *, preset, device, dtype):
            calls["create"].append(
                {"options": options, "preset": preset, "device": device, "dtype": dtype}
            )
            if adapter_module.error is not None:
                raise adapter_module.error
            backend = _PlumbingBackend(
                name, preset, names, device=device, dtype=dtype, identity=adapter_module.identity
            )
            if adapter_module.wrap is not None:
                backend = adapter_module.wrap(backend)
            adapter_module.built.append(backend)
            return backend

        adapter_module.create_backend = create_backend
        monkeypatch.setitem(sys.modules, options_name, options_module)
        monkeypatch.setitem(sys.modules, adapter_name, adapter_module)
        others = [
            module
            for other in FACTORY_BACKENDS
            if other != name
            for module in factory.adapter_modules(other)
        ]
        for module in others:
            monkeypatch.delitem(sys.modules, module, raising=False)
        finder = _ForbidImports(others)
        if forbid_others:
            monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        return SimpleNamespace(
            name=name,
            names=names,
            calls=calls,
            adapter=adapter_module,
            modules=(options_name, adapter_name),
            others=tuple(others),
            finder=finder,
        )

    return _install


@pytest.fixture
def ar_guards(monkeypatch):
    """Fail if any AR-only construction, tokenizer, HF load or causal loss runs."""
    guards = {}

    def guard(owner, attribute, label):
        mock = Mock(side_effect=AssertionError(f"{label} must not run for this backend"))
        monkeypatch.setattr(owner, attribute, mock)
        guards[label] = mock

    guard(model_module, "TextEncoder", "external text encoder")
    guard(model_module, "TransformerBlock", "local transformer block")
    guard(model_module, "CausalLMHead", "causal LM head")
    guard(model_module, "RotaryEmbedding", "rotary embedding")
    guard(model_module, "load_cached_tokenizer", "tokenizer load")
    guard(transformers.AutoModelForCausalLM, "from_pretrained", "HF causal LM load")
    guard(transformers.AutoModel, "from_pretrained", "HF model load")
    guard(transformers.AutoTokenizer, "from_pretrained", "HF tokenizer load")
    guard(F, "cross_entropy", "causal loss")
    yield guards
    for label, mock in guards.items():
        assert mock.call_count == 0, label


@pytest.fixture
def restore_global_rng():
    """Restore every global RNG a trainer entry point may reseed."""
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def _config(name, **fields):
    values = {
        "backend": name,
        "backend_options": {"root": "fixture-root"},
        "backend_preset": f"{name}_fixture",
        "vocab_size": 32,
        "d_model": 16,
        "d_text": 16,
        "num_layers": 1,
        "num_heads": 2,
        "num_experts": 2,
        "num_experts_per_token": 1,
        "dropout": 0.0,
        "max_seq_len": 16,
        "modalities": ["text"],
    }
    values.update(fields)
    return ModelConfig(**values)


def _examples():
    return (
        Example("ex-a", (Turn("user", "first?"), Turn("assistant", "abc", target=True))),
        Example(
            "ex-b",
            (
                Turn("system", "be brief"),
                Turn("user", "second?"),
                Turn("assistant", "fghij", target=True),
            ),
        ),
    )


def _prompts():
    return (
        Prompt("req-1", (Turn("user", "one?"),)),
        Prompt("req-2", (Turn("system", "be brief"), Turn("user", "two?"))),
    )


def _training_tree(**model_fields):
    fields = {
        "backbone_id": None,
        "freeze_backbone": True,
        "freeze_encoders": True,
        "modalities": ["text"],
    }
    fields.update(model_fields)
    return OmegaConf.create({"model": fields, "training": {}})


# --- Selection and registration ----------------------------------------------


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_factory_backend_is_selected_before_any_ar_step_and_registered_once(
    install, ar_guards, name
):
    harness = install(name)
    torch_state = torch.get_rng_state()
    python_state = random.getstate()
    model = UnifiedTransformer(_config(name))

    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert [parsed.mapping for parsed in harness.calls["parse"]] == [{"root": "fixture-root"}] * 2
    assert harness.calls["create"] == [
        {
            "options": harness.calls["parse"][-1],
            "preset": f"{name}_fixture",
            "device": None,
            "dtype": None,
        }
    ]
    assert harness.calls["create"][0]["options"] is harness.calls["parse"][-1]
    (backend,) = harness.adapter.built
    assert model.execution_backend is backend
    assert model._modules["language_backend"] is backend.module
    assert "_execution_backend" not in model._modules
    holders = [
        path
        for path, module in model.named_modules(remove_duplicate=False)
        if module is backend.module
    ]
    assert holders == ["language_backend"]
    assert list(model.state_dict()) == [
        "language_backend.embed",
        "language_backend.mix",
        "language_backend.scale",
    ]
    assert [path for path, _ in model.named_parameters(remove_duplicate=False)] == [
        "language_backend.embed",
        "language_backend.mix",
    ]
    assert model.backbone is None
    assert model.backbone_dim == 8
    for attribute in ("blocks", "ln_f", "rope", "head", "backbone_tokenizer"):
        assert not hasattr(model, attribute), attribute
    assert len(model.encoders) == 0 and len(model.projectors) == 0
    assert [p for p in model.parameters() if p.requires_grad] == []

    twin = UnifiedTransformer(_config(name))
    assert twin.execution_backend is harness.adapter.built[1]
    result = twin.load_state_dict(model.state_dict(), strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_backend_device_and_dtype_reach_the_factory_whole(install, ar_guards, name):
    harness = install(name)
    model = UnifiedTransformer(_config(name), backend_device="meta", backend_dtype=torch.float64)
    assert harness.calls["create"] == [
        {
            "options": harness.calls["parse"][-1],
            "preset": f"{name}_fixture",
            "device": torch.device("meta"),
            "dtype": torch.float64,
        }
    ]
    for tensor in model.state_dict().values():
        assert tensor.device == torch.device("meta")
        assert tensor.dtype == torch.float64

    with pytest.raises(ValueError, match="backend_device 'not-a-device' is not a torch device"):
        UnifiedTransformer(_config(name), backend_device="not-a-device")
    with pytest.raises(TypeError, match="backend_dtype must be a torch.dtype; got str"):
        UnifiedTransformer(_config(name), backend_dtype="float64")
    assert len(harness.calls["create"]) == 1


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_unfrozen_backend_keeps_the_adapter_trainable_set(install, ar_guards, name):
    install(name)
    model = UnifiedTransformer(_config(name, freeze_backbone=False))
    trainable = [path for path, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["language_backend.embed", "language_backend.mix"]


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "fields, error, message",
    [
        ({"backend_preset": None}, ValueError, "requires a preset id: set model.preset"),
        ({"backend_preset": "  "}, ValueError, "requires a preset id: set model.preset"),
        ({"is_vla": True}, ValueError, "has no VLA route"),
        ({"hf_model_id": "fixture/init"}, ValueError, "not accepted: hf_model_id$"),
        ({"llm_tokenizer_id": "fixture/tok"}, ValueError, "not accepted: llm_tokenizer_id$"),
        ({"trainable_token_ids": [5]}, ValueError, "not accepted: trainable_token_ids$"),
        ({"text_dropout": 0.1}, ValueError, "not accepted: text_dropout$"),
        (
            {"text_dropout": 0.1, "hf_model_id": "fixture/init"},
            ValueError,
            "not accepted: hf_model_id, text_dropout$",
        ),
        ({"llm_backbone_id": "fixture/backbone"}, ValueError, "conflicts with a nonempty"),
        ({"backend_options": {"root": "r", "bogus": 1}}, ValueError, r"option\(s\): \['bogus'\]"),
    ],
)
def test_invalid_factory_settings_fail_precisely_without_building(
    install, ar_guards, name, fields, error, message
):
    harness = install(name)
    config = _config(name)
    for field, value in fields.items():
        setattr(config, field, value)
    with pytest.raises(error, match=message):
        UnifiedTransformer(config)
    assert harness.calls["create"] == []
    assert harness.adapter.built == []


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_model_config_validates_the_preset_id(install, name):
    install(name)
    with pytest.raises(ValueError, match="backend_preset must be a nonempty string"):
        _config(name, backend_preset=" ")
    with pytest.raises(ValueError, match="backend_preset must be a nonempty string"):
        _config(name, backend_preset=7)
    assert _config(name, backend_preset=None).backend_preset is None


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_a_missing_preset_id_passes_the_config_and_is_refused_at_model_construction(
    install, ar_guards, name
):
    # The configuration/construction split: ModelConfig accepts a missing preset
    # id for a factory backend; UnifiedTransformer refuses it before the adapter.
    harness = install(name)
    config = _config(name, backend_preset=None)
    assert config.backend == name and config.backend_preset is None
    with pytest.raises(ValueError, match=rf"^Backend '{name}' requires a preset id: set model\."):
        UnifiedTransformer(config)
    assert harness.calls["create"] == []
    assert harness.adapter.built == []


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "case, error, message",
    [
        ("adapter_error", OSError, "fixture weights missing"),
        ("module_not_nn", TypeError, "must expose an nn.Module as backend.module"),
        ("preset_mismatch", TypeError, "returned identity for preset 'other'"),
        ("leaky_module_backend", TypeError, "holds parameters or buffers outside"),
        ("attribute_missing", TypeError, "did not return a LanguageBackend"),
        ("method_blocked", TypeError, "did not return a LanguageBackend"),
    ],
)
def test_adapter_failures_propagate_without_fallback(
    install, ar_guards, name, case, error, message
):
    harness = install(name)
    if case == "adapter_error":
        harness.adapter.error = OSError("fixture weights missing")
    elif case == "module_not_nn":
        harness.adapter.wrap = lambda backend: setattr(backend, "module", object()) or backend
    elif case == "preset_mismatch":
        harness.adapter.identity = {"preset": "other"}
    elif case == "attribute_missing":
        harness.adapter.wrap = lambda backend: delattr(backend, "input_width") or backend
    elif case == "method_blocked":
        harness.adapter.wrap = lambda backend: setattr(backend, "encode_context", None) or backend
    else:
        harness.adapter.wrap = lambda backend: _ModuleBackend(backend, leak=True)
    with pytest.raises(error, match=message):
        UnifiedTransformer(_config(name))
    assert len(harness.calls["create"]) == 1


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_module_backend_without_stray_tensors_is_registered_once(install, ar_guards, name):
    harness = install(name)
    harness.adapter.wrap = lambda backend: _ModuleBackend(backend, leak=False)
    model = UnifiedTransformer(_config(name))
    assert isinstance(model.execution_backend, _ModuleBackend)
    assert [path for path, _ in model.named_parameters(remove_duplicate=False)] == [
        "language_backend.embed",
        "language_backend.mix",
    ]
    assert list(model.state_dict()) == [
        "language_backend.embed",
        "language_backend.mix",
        "language_backend.scale",
    ]


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize("kind", ("module_backend", "getattr_only"))
def test_members_served_by_getattr_conform_on_every_python(install, name, kind):
    # From Python 3.12, isinstance(x, LanguageBackend) reads members with
    # inspect.getattr_static, which cannot see the ones below. Both backends passed
    # that check on 3.10 and failed it on 3.12 (an nn.Module keeps its submodules
    # in _modules); the factory's getattr lookup accepts them on every Python.
    harness = install(name)
    if kind == "module_backend":
        harness.adapter.wrap = lambda backend: _ModuleBackend(backend, leak=False)
        unseen = ("module",)
    else:
        harness.adapter.wrap = _GetattrBackend
        unseen = tuple(sorted(typing_extensions.get_protocol_members(LanguageBackend)))
    built = factory.create_language_backend(
        name, {"root": "fixture-root"}, preset=f"{name}_fixture"
    )
    assert built is harness.adapter.built[0] and is_language_backend(built)
    for member in unseen:
        with pytest.raises(AttributeError):
            inspect.getattr_static(built, member)


def test_the_conformance_check_covers_every_protocol_member():
    members = typing_extensions.get_protocol_members(LanguageBackend)
    attributes, methods = set(execution._BACKEND_ATTRIBUTES), set(execution._BACKEND_METHODS)
    assert attributes | methods == members and not attributes & methods
    assert {member for member in members if callable(getattr(LanguageBackend, member, None))} == (
        methods
    )
    plumbing = _PlumbingBackend("u2_native", "p", describe_backend("u2_native").capabilities)
    full = {member: getattr(plumbing, member) for member in members}
    assert is_language_backend(plumbing) and is_language_backend(SimpleNamespace(**full))
    for member in sorted(members):
        rest = {key: value for key, value in full.items() if key != member}
        assert not is_language_backend(SimpleNamespace(**rest)), member
        if member in methods:
            for blocked in (None, "not callable"):
                assert not is_language_backend(SimpleNamespace(**rest, **{member: blocked}))


# --- Training forward ----------------------------------------------------------


def _loss_oracle(backend, seed):
    """Hand computation of the two normalized terms for ``_examples()``."""
    replay = torch.Generator().manual_seed(seed)
    noise = torch.rand(2, generator=replay)
    extra = torch.rand((), generator=replay)
    lengths = torch.tensor([3.0, 5.0])
    mix = backend.module.mix.detach()
    causal = mix[0, 0]
    diffusion = (noise * lengths).sum() * mix[1, 1] * extra / 8.0
    return SimpleNamespace(
        causal=causal,
        diffusion=diffusion,
        total=causal + 0.3 * diffusion,
        noise=noise,
        extra=extra,
        state=replay.get_state(),
    )


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_frozen_text_only_run_produces_the_combined_loss_without_parameters(
    install, ar_guards, name
):
    install(name)
    model = UnifiedTransformer(_config(name))
    backend = model.execution_backend
    examples = list(_examples())
    generator = torch.Generator().manual_seed(2024)
    torch_state = torch.get_rng_state()
    python_state = random.getstate()

    logits, loss = model({"_examples": examples, "_rng": generator})

    expected = _loss_oracle(backend, 2024)
    assert logits is None
    assert loss.ndim == 0 and loss.dtype == torch.float32
    assert not loss.requires_grad
    assert [p for p in model.parameters() if p.requires_grad] == []
    torch.testing.assert_close(loss, expected.total, **_TOL)
    assert set(model.last_loss_components) == {"causal", "diffusion"}
    causal_value, causal_weight = model.last_loss_components["causal"]
    diffusion_value, diffusion_weight = model.last_loss_components["diffusion"]
    torch.testing.assert_close(causal_value, expected.causal, **_TOL)
    torch.testing.assert_close(diffusion_value, expected.diffusion, **_TOL)
    assert causal_weight.item() == diffusion_weight.item() == 8.0
    assert torch.equal(generator.get_state(), expected.state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state

    (compiled, recorded_terms) = backend.calls
    assert compiled[:4] == ("compile", tuple(examples), "train", generator)
    assert all(a is b for a, b in zip(compiled[1], examples, strict=True))
    assert compiled[3] is generator
    assert recorded_terms == ("training_terms", compiled[4], generator)
    assert recorded_terms[1] is compiled[4] and recorded_terms[2] is generator

    model.eval()
    backend.calls.clear()
    _, eval_loss = model({"_examples": examples, "_rng": torch.Generator().manual_seed(2024)})
    assert backend.calls[0][2] == "eval"
    assert backend.calls[0][4].mode == "eval"
    torch.testing.assert_close(eval_loss, expected.total, **_TOL)


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_unfrozen_backend_backpropagates_the_combined_objective(install, ar_guards, name):
    install(name)
    model = UnifiedTransformer(_config(name, freeze_backbone=False))
    backend = model.execution_backend
    _, loss = model({"_examples": _examples(), "_rng": torch.Generator().manual_seed(7)})
    expected = _loss_oracle(backend, 7)
    torch.testing.assert_close(loss.detach(), expected.total, **_TOL)
    loss.backward()

    mix_grad = torch.zeros(8, 8)
    mix_grad[0, 0] = 1.0
    mix_grad[1, 1] = 0.3 * (expected.noise * torch.tensor([3.0, 5.0])).sum() * expected.extra / 8
    torch.testing.assert_close(backend.module.mix.grad, mix_grad, **_TOL)
    assert backend.module.embed.grad is None


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_unsupervised_examples_give_an_exact_zero(install, ar_guards, name):
    install(name)
    model = UnifiedTransformer(_config(name))
    examples = [Example("ex-u", (Turn("user", "no answer yet"),))]
    _, loss = model({"_examples": examples, "_rng": torch.Generator().manual_seed(3)})
    assert loss.item() == 0.0
    for value, weight in model.last_loss_components.values():
        assert value.item() == 0.0 and weight.item() == 0.0


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_low_precision_terms_are_reported_in_at_least_fp32(install, ar_guards, name):
    install(name)
    model = UnifiedTransformer(_config(name))
    rows = torch.zeros(3, 2, dtype=torch.long)
    bf16 = torch.bfloat16

    def low_precision_terms(batch, *, rng):
        return (
            LossTerm(
                "causal", torch.tensor(10.0, dtype=bf16), torch.tensor(3.0, dtype=bf16), 1.0, rows
            ),
            LossTerm("diffusion", torch.tensor(1.0, dtype=bf16), torch.tensor(3.0), 0.3, rows),
        )

    model.execution_backend.training_terms = low_precision_terms
    model({"_examples": _examples(), "_rng": torch.Generator().manual_seed(0)})

    # Hand values 10/3 and 1/3; a BF16 quotient would be 3.328125 and fail.
    causal_value, causal_weight = model.last_loss_components["causal"]
    diffusion_value, diffusion_weight = model.last_loss_components["diffusion"]
    assert causal_value.dtype == diffusion_value.dtype == torch.float32
    torch.testing.assert_close(causal_value, torch.tensor(10.0 / 3.0), **_TOL)
    torch.testing.assert_close(diffusion_value, torch.tensor(1.0 / 3.0), **_TOL)
    assert causal_weight.dtype == bf16 and causal_weight.item() == 3.0
    assert diffusion_weight.dtype == torch.float32 and diffusion_weight.item() == 3.0


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "request_case, error, message",
    [
        ("labels", ValueError, "builds its own targets"),
        ("extra_key", ValueError, r"unexpected inputs: \['text'\]"),
        ("missing_rng", TypeError, "must be a torch.Generator"),
        ("int_rng", TypeError, "must be a torch.Generator"),
        ("empty", TypeError, "nonempty sequence of Example"),
        ("string", TypeError, "nonempty sequence of Example"),
        ("prompts", TypeError, "nonempty sequence of Example"),
        ("duplicate_ids", ValueError, "must have distinct ids"),
        ("not_mapping", TypeError, "expects a mapping"),
    ],
)
def test_training_requests_are_validated_before_compile(
    install, ar_guards, name, request_case, error, message
):
    install(name)
    model = UnifiedTransformer(_config(name))
    generator = torch.Generator().manual_seed(0)
    examples = list(_examples())
    labels = None
    inputs = {"_examples": examples, "_rng": generator}
    if request_case == "labels":
        labels = torch.ones(2, 3, dtype=torch.long)
    elif request_case == "extra_key":
        inputs["text"] = torch.ones(2, 3, dtype=torch.long)
    elif request_case == "missing_rng":
        del inputs["_rng"]
    elif request_case == "int_rng":
        inputs["_rng"] = 7
    elif request_case == "empty":
        inputs["_examples"] = []
    elif request_case == "string":
        inputs["_examples"] = "ex-a"
    elif request_case == "prompts":
        inputs["_examples"] = list(_prompts())
    elif request_case == "duplicate_ids":
        inputs["_examples"] = [examples[0], examples[0]]
    else:
        inputs = [examples]
    with pytest.raises(error, match=message):
        model(inputs, labels=labels)
    assert model.execution_backend.calls == []


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "case, error, message",
    [
        ("not_a_batch", TypeError, "compile\\(\\) must return a BackendBatch"),
        ("wrong_mode", ValueError, "compiled a 'eval' batch"),
        ("wrong_ids", ValueError, r"with example ids \('ex-b', 'ex-a'\)"),
        ("wrong_backend", ValueError, "batch for 'other'"),
        ("not_a_term", TypeError, "must return LossTerm objects"),
        ("duplicate_terms", ValueError, "loss term names must be distinct"),
        ("compile_raises", RuntimeError, "fixture compile failure"),
    ],
)
def test_backend_training_outputs_are_checked(install, ar_guards, name, case, error, message):
    install(name)
    model = UnifiedTransformer(_config(name))
    backend = model.execution_backend
    original_compile, original_terms = backend.compile, backend.training_terms

    def batch_with(**fields):
        def compile_(examples, *, mode, rng):
            batch = original_compile(examples, mode=mode, rng=rng)
            values = {
                "backend": batch.backend,
                "mode": batch.mode,
                "example_ids": batch.example_ids,
                "payload": batch.payload,
                "target_tokens": batch.target_tokens,
            }
            values.update(fields)
            return BackendBatch(**values)

        return compile_

    if case == "not_a_batch":
        backend.compile = lambda examples, *, mode, rng: {"payload": None}
    elif case == "wrong_mode":
        backend.compile = batch_with(mode="eval")
    elif case == "wrong_ids":
        backend.compile = batch_with(example_ids=("ex-b", "ex-a"))
    elif case == "wrong_backend":
        backend.compile = batch_with(backend="other")
    elif case == "not_a_term":
        backend.training_terms = lambda batch, *, rng: (torch.tensor(1.0),)
    elif case == "duplicate_terms":

        def duplicate(batch, *, rng):
            first, _ = original_terms(batch, rng=rng)
            return (first, first)

        backend.training_terms = duplicate
    else:

        def failing(examples, *, mode, rng):
            raise RuntimeError("fixture compile failure")

        backend.compile = failing
    with pytest.raises(error, match=message):
        model({"_examples": _examples(), "_rng": torch.Generator().manual_seed(0)})
    assert model.last_loss_components == {}


@pytest.mark.parametrize(
    "name, names",
    [
        ("u2_native", {"block_diffusion_generate", "clean_context_states"}),
        ("nemotron_diffusion", describe_backend("nemotron_diffusion").capabilities - _LOSS),
    ],
)
def test_training_requires_a_loss_capability(install, ar_guards, name, names):
    install(name, names)
    model = UnifiedTransformer(_config(name))
    with pytest.raises(ValueError, match="supports no training loss capability"):
        model({"_examples": _examples(), "_rng": torch.Generator().manual_seed(0)})
    assert model.execution_backend.calls == []


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_native_trainer_forward_reaches_the_backend_unchanged(install, ar_guards, name):
    from src.training.trainer_native import forward_training_batch

    install(name)
    model = UnifiedTransformer(_config(name))
    batch = {"_examples": _examples(), "_rng": torch.Generator().manual_seed(2024)}
    logits, loss, components = forward_training_batch(model, batch)
    assert logits is None and components == {}
    torch.testing.assert_close(loss, _loss_oracle(model.execution_backend, 2024).total, **_TOL)
    assert set(model.last_loss_components) == {"causal", "diffusion"}


# --- Generation ------------------------------------------------------------------


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_generate_dispatches_to_the_backend(install, ar_guards, name):
    install(name)
    model = UnifiedTransformer(_config(name))
    backend = model.execution_backend
    prompts = list(_prompts())
    generator = torch.Generator().manual_seed(99)

    completions = model.generate(
        {"_prompts": prompts, "_rng": generator}, max_new_tokens=5, native={"steps": 3}
    )

    replay = torch.Generator().manual_seed(99)
    tokens = torch.randint(4, 32, (2, 5), generator=replay).tolist()
    assert completions == (
        Completion("req-1", tuple(tokens[0]), "", "length", {"steps": 3}),
        Completion("req-2", tuple(tokens[1]), "", "length", {"steps": 3}),
    )
    ((label, seen, options, rng, grad_enabled),) = backend.calls
    assert label == "generate"
    assert all(a is b for a, b in zip(seen, prompts, strict=True)) and len(seen) == 2
    assert options == GenerationOptions(max_new_tokens=5, native={"steps": 3})
    assert rng is generator and grad_enabled is False
    assert torch.equal(generator.get_state(), replay.get_state())

    backend.calls.clear()
    model.generate({"_prompts": prompts[:1], "_rng": torch.Generator().manual_seed(1)})
    assert backend.calls[0][2] == GenerationOptions(max_new_tokens=20, native={})


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "case, error, message",
    [
        ("ar_kwargs", TypeError, r"no AR generation arguments \['do_sample', 'pad_token_id'\]"),
        ("examples", TypeError, "nonempty sequence of Prompt"),
        ("duplicate_ids", ValueError, "must have distinct ids"),
        ("ar_inputs", ValueError, r"unexpected inputs: \['text'\]"),
        ("not_a_completion", TypeError, "generate\\(\\) must return Completion objects"),
        ("out_of_order", ValueError, "expected one per prompt in order"),
    ],
)
def test_generation_requests_and_results_are_checked(
    install, ar_guards, name, case, error, message
):
    install(name)
    model = UnifiedTransformer(_config(name))
    backend = model.execution_backend
    prompts = list(_prompts())
    inputs = {"_prompts": prompts, "_rng": torch.Generator().manual_seed(0)}
    kwargs = {}
    if case == "ar_kwargs":
        kwargs = {"do_sample": False, "pad_token_id": 0}
    elif case == "examples":
        inputs["_prompts"] = list(_examples())
    elif case == "duplicate_ids":
        inputs["_prompts"] = [prompts[0], prompts[0]]
    elif case == "ar_inputs":
        inputs = {"text": torch.ones(1, 3, dtype=torch.long)}
    elif case == "not_a_completion":
        backend.generate = lambda prompts, options, *, rng: ("text",) * len(prompts)
    else:
        original = backend.generate
        backend.generate = lambda prompts, options, *, rng: tuple(
            reversed(original(prompts, options, rng=rng))
        )
    with pytest.raises(error, match=message):
        model.generate(inputs, max_new_tokens=2, **kwargs)
    if case not in ("not_a_completion", "out_of_order"):
        assert backend.calls == []


@pytest.mark.parametrize(
    "name, names",
    [
        ("u2_native", {"masked_diffusion_loss", "clean_context_states"}),
        (
            "nemotron_diffusion",
            describe_backend("nemotron_diffusion").capabilities - {"block_diffusion_generate"},
        ),
    ],
)
def test_generation_requires_its_capability(install, ar_guards, name, names):
    install(name, names)
    model = UnifiedTransformer(_config(name))
    with pytest.raises(
        ValueError, match=f"'{name}' does not support capability 'block_diffusion_generate'"
    ):
        model.generate({"_prompts": _prompts(), "_rng": torch.Generator().manual_seed(0)})
    assert model.execution_backend.calls == []


# --- Structured route (clean context states) -------------------------------------


class _FixtureImageEncoder(nn.Module):
    """Plumbing test only: two 4-wide rows per image, read straight from the pixels."""

    def __init__(self, d_img, model_name):
        super().__init__()
        assert d_img == 4

    def forward(self, pixels):
        return pixels.flatten(1)[:, :8].reshape(pixels.shape[0], 2, 4)


class _CaptureDecoder(OutputDecoder):
    """Plumbing test only: masked-mean readout with fixed weights; records conditions."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(77)
        self.weight = nn.Parameter(torch.randn(1, 8, generator=generator))
        self.bias = nn.Parameter(torch.randn(1, generator=generator))
        self.conditions = []

    def forward_condition(self, condition, targets=None, **kwargs):
        self.conditions.append(condition)
        return super().forward_condition(condition, targets=targets, **kwargs)

    def generate_condition(self, condition, **kwargs):
        self.conditions.append(condition)
        return super().generate_condition(condition, **kwargs)

    def forward(self, hidden_states, targets=None, attention_mask=None):
        weights = attention_mask.to(hidden_states.dtype)
        pooled = (hidden_states * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)
        prediction = pooled @ self.weight.T + self.bias
        loss = None if targets is None else F.mse_loss(prediction, targets)
        return prediction, loss


_TEXT = torch.tensor([[5, 6, 7], [8, 9, 0]])
_TEXT_MASK = torch.tensor([[1, 1, 1], [1, 1, 0]])
_PIXELS = torch.arange(24.0).reshape(2, 3, 2, 2) / 10


def _structured_model(install, monkeypatch, name, names=None):
    monkeypatch.setattr(model_module, "ImageEncoder", _FixtureImageEncoder)
    harness = install(name, names)
    torch.manual_seed(4321)
    model = UnifiedTransformer(_config(name, modalities=["text", "image"], d_img=4))
    model.decoders["capture"] = _CaptureDecoder()
    return harness, model.eval()


def _structured_inputs():
    return {"text": _TEXT, "text_attention_mask": _TEXT_MASK, "image": _PIXELS}


def _context_oracle(model, projector):
    """Hand-built merged context: two image rows, then each valid text token."""
    features = _PIXELS.flatten(1)[:, :8].reshape(2, 2, 4)
    image_rows = projector(features)
    text_rows = model.language_backend.embed.detach()[_TEXT]
    embeds = torch.stack(
        [
            torch.cat([image_rows[0], text_rows[0]]),
            torch.cat([image_rows[1], text_rows[1, :2], torch.zeros(1, 8)]),
        ]
    )
    valid = torch.tensor([[True] * 5, [True] * 4 + [False]])
    visibility = torch.zeros(2, 5, 5, dtype=torch.bool)
    visibility[0] = torch.ones(5, 5, dtype=torch.bool).tril()
    visibility[1, :4, :4] = torch.ones(4, 4, dtype=torch.bool).tril()
    mix = model.language_backend.mix.detach()
    states = torch.tanh(embeds @ mix) * 2.0 * valid[..., None]
    return SimpleNamespace(
        embeds=embeds,
        valid=valid,
        positions=torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 3]]),
        visibility=visibility,
        states=states,
    )


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_structured_route_conditions_decoders_on_clean_context_states(
    install, ar_guards, monkeypatch, name
):
    _, model = _structured_model(install, monkeypatch, name)
    backend = model.execution_backend
    decoder = model.decoders["capture"]
    projector_oracle = copy.deepcopy(model.projectors["image"])
    decoder_oracle = copy.deepcopy(decoder)
    target = torch.tensor([[0.5], [-1.0]])

    result = model(_structured_inputs(), requested_outputs=["capture"], targets={"capture": target})

    expected = _context_oracle(model, projector_oracle)
    labels = [call[0] for call in backend.calls]
    assert labels == ["embed_tokens", "encode_context"]
    assert torch.equal(backend.calls[0][1], _TEXT)
    context = backend.calls[1][1]
    torch.testing.assert_close(context.embeds, expected.embeds, **_TOL)
    assert torch.equal(context.valid, expected.valid)
    assert torch.equal(context.positions, expected.positions)
    assert torch.equal(context.visibility, expected.visibility)

    (condition,) = decoder.conditions
    torch.testing.assert_close(condition.hidden_states, expected.states, **_TOL)
    assert torch.equal(condition.attention_mask, expected.valid)
    assert torch.equal(condition.token_ids, torch.tensor([[-1, -1, 5, 6, 7], [-1, -1, 8, 9, -1]]))
    assert condition.modality_spans == {
        "image": [[(0, 2)], [(0, 2)]],
        "text": [[(2, 3), (3, 4), (4, 5)], [(2, 3), (3, 4)]],
    }
    assert condition.provenance == {
        "backend": name,
        "preset": f"{name}_fixture",
        "model_id": "fixture/plumbing",
        "fusion": "prefix",
    }
    assert result.provenance == condition.provenance

    _, expected_loss = decoder_oracle(
        expected.states, targets=target, attention_mask=expected.valid
    )
    torch.testing.assert_close(result.loss.detach(), expected_loss.detach(), **_TOL)
    result.loss.backward()
    expected_loss.backward()
    oracle_parameters = dict(projector_oracle.named_parameters())
    for path, parameter in model.projectors["image"].named_parameters():
        torch.testing.assert_close(parameter.grad, oracle_parameters[path].grad, **_TOL)
    assert model.projectors["image"].fc1.weight.grad.abs().sum() > 0
    for path in ("weight", "bias"):
        torch.testing.assert_close(
            getattr(decoder, path).grad, getattr(decoder_oracle, path).grad, **_TOL
        )
    assert backend.module.mix.grad is None and backend.module.embed.grad is None
    assert not backend.module.mix.requires_grad


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_training_and_prediction_see_identical_allowed_context(
    install, ar_guards, monkeypatch, name
):
    _, model = _structured_model(install, monkeypatch, name)
    backend = model.execution_backend
    decoder = model.decoders["capture"]
    first = model.forward_outputs(
        _structured_inputs(), targets={"capture": torch.zeros(2, 1)}, requested_outputs=["capture"]
    )
    second = model.forward_outputs(
        _structured_inputs(), targets={"capture": torch.ones(2, 1)}, requested_outputs=["capture"]
    )
    predicted = model.predict(_structured_inputs(), requested_outputs=["capture"])

    contexts = [call[1] for call in backend.calls if call[0] == "encode_context"]
    assert len(contexts) == 3
    for context in contexts[1:]:
        for field in ("embeds", "valid", "positions", "visibility"):
            assert torch.equal(getattr(context, field), getattr(contexts[0], field)), field
    for condition in decoder.conditions[1:]:
        assert torch.equal(condition.hidden_states, decoder.conditions[0].hidden_states)
    assert torch.equal(first.predictions["capture"], second.predictions["capture"])
    assert torch.equal(predicted.predictions["capture"], first.predictions["capture"].detach())
    assert [call[0] for call in backend.calls] == ["embed_tokens", "encode_context"] * 3


def _states(hidden, valid, index_map):
    return ContextStates(
        hidden=hidden, valid=torch.tensor(valid), index_map=torch.tensor(index_map)
    )


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
@pytest.mark.parametrize(
    "case, error, message",
    [
        ("text_output", ValueError, "decodes text through forward\\(\\) and generate\\(\\)"),
        ("no_mask", ValueError, "needs an explicit text_attention_mask"),
        ("no_text", ValueError, "requires text instructions"),
        (
            "reserved_key",
            ValueError,
            r"takes no backend training or generation inputs; got \['_rng'\]",
        ),
        ("not_states", TypeError, "encode_context\\(\\) must return ContextStates"),
        ("wrong_width", ValueError, r"expected \[2, L, 8\]"),
        ("duplicate_row", ValueError, "exactly one state per valid merged row"),
        ("padding_row", ValueError, "exactly one state per valid merged row"),
        ("outside_row", ValueError, "index_map outside the merged context"),
    ],
)
def test_structured_route_rejects_bad_requests_and_states(
    install, ar_guards, monkeypatch, name, case, error, message
):
    _, model = _structured_model(install, monkeypatch, name)
    backend = model.execution_backend
    inputs = _structured_inputs()
    requested = ["capture"]
    rows = [[0, 1, 2, 3, 4], [0, 1, 2, 3, -1]]
    flags = [[True] * 5, [True] * 4 + [False]]
    if case == "text_output":
        requested = ["text"]
    elif case == "no_mask":
        del inputs["text_attention_mask"]
    elif case == "no_text":
        del inputs["text"]
    elif case == "reserved_key":
        inputs["_rng"] = torch.Generator()
    elif case == "not_states":
        backend.encode_context = lambda context: context.embeds
    elif case == "wrong_width":
        backend.encode_context = lambda context: _states(torch.zeros(2, 5, 7), flags, rows)
    else:
        bad = {
            "duplicate_row": [[0, 1, 2, 3, 3], [0, 1, 2, 3, -1]],
            "padding_row": [[0, 1, 2, 3, 4], [0, 1, 2, 4, -1]],
            "outside_row": [[0, 1, 2, 3, 5], [0, 1, 2, 3, -1]],
        }[case]
        backend.encode_context = lambda context: _states(torch.zeros(2, 5, 8), flags, bad)
    with pytest.raises(error, match=message):
        model.forward_outputs(inputs, requested_outputs=requested)
    if case in ("text_output", "no_mask", "no_text", "reserved_key"):
        assert backend.calls == []


@pytest.mark.parametrize(
    "name, names",
    [
        ("u2_native", {"masked_diffusion_loss", "block_diffusion_generate"}),
        (
            "nemotron_diffusion",
            describe_backend("nemotron_diffusion").capabilities - {"clean_context_states"},
        ),
    ],
)
def test_structured_route_requires_clean_context_states(
    install, ar_guards, monkeypatch, name, names
):
    _, model = _structured_model(install, monkeypatch, name, names)
    with pytest.raises(
        ValueError, match=f"'{name}' does not support capability 'clean_context_states'"
    ):
        model.forward_outputs(_structured_inputs(), requested_outputs=["capture"])
    with pytest.raises(ValueError, match="does not support capability 'clean_context_states'"):
        model.predict(_structured_inputs(), requested_outputs=["capture"])
    assert model.execution_backend.calls == []
    assert model.decoders["capture"].conditions == []


# --- Import isolation and the training entry point ---------------------------------


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_selecting_one_backend_never_imports_the_other(install, ar_guards, name):
    harness = install(name)
    model = UnifiedTransformer(_config(name))
    model({"_examples": _examples(), "_rng": torch.Generator().manual_seed(0)})
    model.generate({"_prompts": _prompts(), "_rng": torch.Generator().manual_seed(0)})
    assert sys.meta_path[0] is harness.finder
    assert harness.finder.attempts == []
    assert not any(module in sys.modules for module in harness.others)
    assert all(sys.modules[module] is not None for module in harness.modules)
    assert len(harness.calls["create"]) == 1


def test_forbidden_import_finder_rejects_its_modules(install):
    harness = install("u2_native")
    assert harness.others == ("src.backends.nemotron_options", "src.backends.nemotron_adapter")
    with pytest.raises(AssertionError, match="src.backends.nemotron_adapter must not be imported"):
        __import__("src.backends.nemotron_adapter")
    assert harness.finder.attempts == ["src.backends.nemotron_adapter"]


REFUSED_FOR_TRAINING = (
    "nemotron_diffusion",
)  # u2_native has a workflow: see test_train_u2_backend


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_training_config_maps_the_preset_and_trainer_refuses_the_backend(install, name):
    from src.train import _require_ar_training_backend, build_model_config

    harness = install(name)
    config = build_model_config(
        _training_tree(
            backend=name, backend_options={"root": "fixture-root"}, preset=f"{name}_fixture"
        )
    )
    assert config.backend == name
    assert config.backend_preset == f"{name}_fixture"
    assert config.backend_options == {"root": "fixture-root"}
    if name not in REFUSED_FOR_TRAINING:
        assert _require_ar_training_backend(config) is None
    else:
        with pytest.raises(
            NotImplementedError,
            match=f"no training workflow for adapter-built backend '{name}'.*no fallback",
        ):
            _require_ar_training_backend(config)
    assert harness.calls["create"] == []


@pytest.mark.parametrize("fields", [{}, {"backend": "local_ar"}, {"backbone_id": "fixture/m"}])
def test_trainer_accepts_the_ar_backends(fields):
    from src.train import _require_ar_training_backend, build_model_config

    config = build_model_config(_training_tree(**fields))
    assert config.backend_preset is None
    assert _require_ar_training_backend(config) is None


@pytest.mark.parametrize("name", REFUSED_FOR_TRAINING)
def test_training_entry_point_refuses_before_model_tokenizer_or_data_setup(
    install, monkeypatch, restore_global_rng, name
):
    import src.train as train_module

    harness = install(name)
    for variable in ("USE_NATIVE_FSDP", "USE_NATIVE_DDP", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(variable, raising=False)
    guards = {}
    for attribute in ("UnifiedTransformer", "build_training_config", "load_cached_tokenizer"):
        guards[attribute] = Mock(side_effect=AssertionError(f"{attribute} must not run"))
        monkeypatch.setattr(train_module, attribute, guards[attribute])
    cfg = OmegaConf.create(
        {
            "exp": {"id": "fixture"},
            "system": {"seed": 7},
            "training": {"device": "cpu"},
            "model": {
                "backend": name,
                "backend_options": {"root": "fixture-root"},
                "preset": f"{name}_fixture",
                "backbone_id": None,
                "freeze_backbone": True,
                "freeze_encoders": True,
                "modalities": ["text"],
            },
        }
    )
    with pytest.raises(NotImplementedError, match=f"adapter-built backend '{name}'"):
        train_module.main(cfg)
    for attribute, mock in guards.items():
        assert mock.call_count == 0, attribute
    assert [parsed.mapping for parsed in harness.calls["parse"]] == [{"root": "fixture-root"}]
    assert harness.calls["create"] == []


def test_training_entry_point_hands_u2_native_to_its_workflow_before_any_ar_setup(
    install, monkeypatch, restore_global_rng
):
    import src.train as train_module

    harness = install("u2_native")
    for variable in ("USE_NATIVE_FSDP", "USE_NATIVE_DDP", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(variable, raising=False)
    for attribute in ("UnifiedTransformer", "build_training_config", "load_cached_tokenizer"):
        monkeypatch.setattr(
            train_module, attribute, Mock(side_effect=AssertionError(f"{attribute} must not run"))
        )
    handed = Mock(return_value="done")
    monkeypatch.setattr(train_module, "_train_adapter_backend", handed)
    cfg = OmegaConf.create(
        {
            "exp": {"id": "fixture"},
            "system": {"seed": 7},
            "training": {"device": "cpu"},
            "model": {
                "backend": "u2_native",
                "backend_options": {"root": "fixture-root"},
                "preset": "u2_native_fixture",
                "backbone_id": None,
                "freeze_backbone": True,
                "freeze_encoders": True,
                "modalities": ["text"],
            },
        }
    )
    assert train_module.main(cfg) == "done"
    (call,) = handed.call_args_list
    assert call.args[1].backend == "u2_native" and call.args[2:5] == (0, 1, call.args[4])
    assert call.args[6] == 7
    assert harness.calls["create"] == []
