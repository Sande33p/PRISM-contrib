"""Opt-in backbone LoRA on ``u2_native``: a separate experiment in which Tulu rows train U2.

With ``options.backbone_lora`` the run attaches low-rank adapters to the frozen U2 backbone
(``src.backends.u2_lora``) and trains them next to the projectors, so a language-only (Tulu 3,
``text_lm``) row has trainable tensors on its path. These tests pin that the adapters start as a
zero change, that text-only and observation rows give them gradients, that a forward the adapters
miss is refused before its loss is used and that applying them twice is refused, that every
window logs their changed calls and ``lora_b`` norm, that the gradient sync, the clip, the
non-finite guard, the checkpoint and the verified resume cover them (a stopped run resumed from
its checkpoint, with each rank's random state and stream cursors and the log roll-back, is the
uninterrupted run bit for bit, in one process and over two gloo ranks; a checkpoint without the
per-rank state still resumes), that settings built directly get the run config's checks, that the
low-rank path stays float32 inside an autocast region, that the run config and the design of the
LoRA smoke compose and check the Tulu 3 root at startup, and that a run without the option is the
frozen run it was. The toy U2 of the backend tests stands in for the real weights; the
two-process runs use gloo on the CPU. Nothing is downloaded. Results are wiring evidence, not
checkpoint parity.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import multiprocessing as mp
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import src.model as model_module
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from src.backends import u2_lora, u2_native, u2_observations
from src.backends.execution import CleanContext, GenerationOptions
from src.data import replay_trace as rt
from src.data import tulu3_u2_stream as ts
from src.training import arm_workflow as aw
from src.training import backend_train as bt

from test_launch_u2 import DESIGNS, _asset_env, _run, _run_config, _u2_args
from test_train_u2_backend import (
    LOADER,
    Poison,
    _DropoutImage,
    _free_port,
    backbone_state,
    install,
    model_config,
    run,
    section,
)
from test_u2_backend_adapter import example, generator, prompt, toy_backend
from test_u2_text_lm_role import _image_row, _record, _tulu_root, _use_streams, _window_gradient

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "u2_lora_combined_smoke.yaml"
SMOKE = REPO_ROOT / "configs" / "u2_combined_smoke.yaml"
DESIGN = "PRISM-U2-LORA-COMBINED-SMOKE"
# Small enough for the toy (its shared expert is 8 wide), large enough to be a real low rank.
LORA = {"rank": 4, "alpha": 8}
TOY_LABELS = (
    "model.layers.0.attention.query_key_value",
    "model.layers.0.attention.dense",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.1.attention.query_key_value",
    "model.layers.1.attention.dense",
    "model.layers.1.mlp.shared_experts.gate_proj",
    "model.layers.1.mlp.shared_experts.up_proj",
    "model.layers.1.mlp.shared_experts.down_proj",
)
# The identity of a run without adapters (the keys ModelArmAdapter has always recorded).
FROZEN_IDENTITY_KEYS = {
    "arm",
    "backend",
    "objective",
    "implementation",
    "backend_implementation",
    "model_id",
    "revision",
    "tokenizer_digest",
    "trainable",
    "components",
}


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture()
def toy(monkeypatch):
    return install(monkeypatch)


def _settings(**changes):
    return u2_lora.parse_settings({**LORA, **changes})


def _lora_section(**changes):
    options = {"example_loader": LOADER, "backbone_lora": dict(LORA)}
    options.update(changes.pop("options", {}))
    return section(options=options, **changes)


def _modes():
    return torch.overrides._get_current_function_mode_stack()


def _perturb(lora, seed=11, scale=0.05):
    """Give every ``lora_b`` a nonzero value, as a few optimizer steps would."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in lora.named_parameters():
            if name.endswith("lora_b"):
                parameter.copy_(scale * torch.randn(parameter.shape, generator=gen))


def _context(backend):
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    embeds = backend.embed_tokens(ids)
    valid = torch.ones(ids.shape, dtype=torch.bool)
    seen = torch.ones((1, 5, 5), dtype=torch.bool)
    return CleanContext(embeds, valid, torch.arange(5)[None], seen)


def _tulu_stream(tmp_path):
    """A Tulu 3 stream over a small parquet the toy tokenizer reads."""
    return ts.stream_from_options(
        {"root": str(_tulu_root(tmp_path / "tulu3"))},
        SimpleNamespace(ranks=1, output_dir=str(tmp_path / "out")),
    )


def _loss(backend, batch):
    (term,) = backend.training_terms(batch, rng=generator(0))
    return term.loss_sum


def _state(root, step):
    path = root / "checkpoints" / f"step-{step:06d}" / "state.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def _log(root):
    return [json.loads(line) for line in (root / aw.LOG_FILE).read_text().splitlines()]


def _perf(root):
    """The trainer's window events in ``perf.jsonl``."""
    entries = [json.loads(line) for line in (root / "perf.jsonl").read_text().splitlines()]
    return [entry for entry in entries if entry.get("event") == "train_window"]


def _blind(self, func, types, args=(), kwargs=None):
    """A function mode that sees every call and changes none (a build that misses F.linear)."""
    return func(*args, **(kwargs or {}))


def _same(want, got):
    assert type(want) is type(got)
    if isinstance(want, torch.Tensor):
        assert torch.equal(want, got)
    elif isinstance(want, dict):
        assert set(want) == set(got)
        for key in want:
            _same(want[key], got[key])
    elif isinstance(want, list | tuple):
        assert len(want) == len(got)
        for a, b in zip(want, got, strict=True):
            _same(a, b)
    else:
        assert want == got


# ---- settings ----------------------------------------------------------------------------


def test_the_settings_default_to_the_olmo_lora_convention():
    assert u2_lora.parse_settings(None) is None
    settings = u2_lora.parse_settings({})
    assert (settings.rank, settings.alpha, settings.dropout) == (32, 64.0, 0.0)
    assert settings.targets == u2_lora.LORA_TARGETS and settings.learning_rate is None
    assert settings.scale == 2.0
    chosen = u2_lora.parse_settings({"target_modules": ["dense", "query_key_value"]})
    assert chosen.targets == ("query_key_value", "dense")  # plan order
    assert u2_lora.parse_settings({"learning_rate": 0}).learning_rate == 0.0


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ([], "must be a mapping"),
        ({"bias": True}, r"unknown options.backbone_lora keys \['bias'\]"),
        ({"rank": 0}, "rank must be a positive integer"),
        ({"rank": True}, "rank must be a positive integer"),
        ({"rank": 2.0}, "rank must be a positive integer"),
        ({"alpha": 0}, "alpha must be positive"),
        ({"alpha": float("nan")}, "alpha must be a finite number"),
        ({"alpha": "8"}, "alpha must be a finite number"),
        ({"dropout": 0.05}, "dropout must be 0.0"),
        ({"target_modules": "dense"}, "nonempty list of leaf labels"),
        ({"target_modules": []}, "nonempty list of leaf labels"),
        ({"target_modules": ["dense", "dense"]}, "lists a label twice"),
        ({"target_modules": ["lm_head"]}, "routed experts, the router and lm_head"),
        ({"target_modules": ["experts"]}, "are not adaptable"),
        ({"learning_rate": -1e-5}, "learning_rate must be nonnegative"),
        ({"learning_rate": False}, "learning_rate must be a finite number"),
    ],
)
def test_bad_settings_are_refused(value, match):
    with pytest.raises(ValueError, match=match):
        u2_lora.parse_settings(value)


def test_the_run_refuses_bad_settings_before_the_manifest_loads(tmp_path):
    # A dry-run section with no manifest: the refusal comes from the option, not the data.
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    for bad, match in (({"dropout": 0.1}, "dropout must be 0.0"), ({"r": 4}, "unknown")):
        cfg = _lora_section(options={"backbone_lora": {**LORA, **bad}})
        with pytest.raises(bt.BackendTrainError, match=match):
            bt.workflow_config(cfg[bt.SECTION], **base)
    config, _ = bt.workflow_config(_lora_section()[bt.SECTION], **base)
    assert config.options["backbone_lora"] == LORA
    assert bt.lora_settings(config) == _settings()
    # The settings are part of the config digest (and so of every checkpoint's meta).
    other, _ = bt.workflow_config(
        _lora_section(options={"backbone_lora": {**LORA, "alpha": 16}})[bt.SECTION], **base
    )
    frozen, _ = bt.workflow_config(section()[bt.SECTION], **base)
    assert len({config.digest, other.digest, frozen.digest}) == 3


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        (u2_lora.U2LoRASettings(4, 8.0, 0.05), "dropout must be 0.0"),
        (u2_lora.U2LoRASettings(0, 8.0), "rank must be a positive integer"),
        (u2_lora.U2LoRASettings(True, 8.0), "rank must be a positive integer"),
        (u2_lora.U2LoRASettings(4, -1.0), "alpha must be positive"),
        (u2_lora.U2LoRASettings(4, float("nan")), "alpha must be a finite number"),
        (u2_lora.U2LoRASettings(4, 8.0, targets=("lm_head",)), "not adaptable"),
        (u2_lora.U2LoRASettings(4, 8.0, targets="dense"), "nonempty list of leaf labels"),
        (u2_lora.U2LoRASettings(4, 8.0, learning_rate=-1.0), "learning_rate must be nonnegative"),
    ],
    ids=("dropout", "rank0", "rank_bool", "alpha", "alpha_nan", "lm_head", "text", "rate"),
)
def test_direct_settings_are_checked_before_any_adapter_is_allocated(settings, match, monkeypatch):
    """A U2LoRASettings built directly gets the checks of options.backbone_lora, first."""
    backend = toy_backend(monkeypatch).backend
    made = []
    original = u2_lora._LowRank.__init__

    def spy(self, lora_a, lora_b):
        made.append(tuple(lora_a.shape))
        original(self, lora_a, lora_b)

    monkeypatch.setattr(u2_lora._LowRank, "__init__", spy)
    with pytest.raises(ValueError, match=match):
        backend.attach_backbone_lora(settings, seed=0)
    with pytest.raises(ValueError, match=match):
        u2_lora.U2BackboneLoRA(backend._forward, settings, seed=0)
    assert made == [] and backend.backbone_lora is None
    with pytest.raises(TypeError, match="settings must be U2LoRASettings"):
        backend.attach_backbone_lora(dict(LORA), seed=0)
    assert made == []


def test_direct_settings_are_normalized_as_the_run_configs(monkeypatch):
    """The same settings give the same adapters and identity however they are given."""
    direct = u2_lora.U2LoRASettings(4, 8, 0, ("up_proj", "query_key_value"), 1)
    parsed = _settings(target_modules=["up_proj", "query_key_value"], learning_rate=1)
    assert parsed == u2_lora.U2LoRASettings(4, 8.0, 0.0, ("query_key_value", "up_proj"), 1.0)
    assert u2_lora.check_settings(direct) == parsed
    assert u2_lora.check_settings(u2_lora.U2LoRASettings(4, 8.0, targets=None)) == _settings()
    lora = toy_backend(monkeypatch).backend.attach_backbone_lora(direct, seed=0)
    settings = lora.settings
    assert settings == parsed and settings.targets == ("query_key_value", "up_proj")
    values = (settings.alpha, settings.dropout, settings.learning_rate)
    assert all(type(value) is float for value in values)
    assert lora.settings.record() == parsed.record()
    again = toy_backend(monkeypatch).backend.attach_backbone_lora(parsed, seed=0)
    assert lora.identity() == again.identity()
    for (name, a), (_, b) in zip(lora.named_parameters(), again.named_parameters(), strict=True):
        assert torch.equal(a, b), name


# ---- the backend: adapters outside the bound model ------------------------------------------


def test_attach_adapts_the_attention_and_the_dense_and_shared_mlps(monkeypatch):
    toy = toy_backend(monkeypatch)
    backend = toy.backend
    assert backend.backbone_lora is None
    lora = backend.attach_backbone_lora(_settings(), seed=3)
    assert backend.backbone_lora is lora and lora.labels == TOY_LABELS
    # No routed expert, router or lm_head; each adapter is [rank, in] and [out, rank].
    modules = dict(toy.bound.model.named_modules())
    for label in lora.labels:
        pair = lora.adapters[label.replace(".", "-")]
        out_features, in_features = modules[label].weight.shape
        assert tuple(pair.lora_a.shape) == (4, in_features)
        assert tuple(pair.lora_b.shape) == (out_features, 4)
        assert not bool(pair.lora_b.any()) and bool(pair.lora_a.any())
    params = list(lora.parameters())
    assert params and all(p.requires_grad and p.dtype == torch.float64 for p in params)
    assert lora.scale == 2.0
    # The same seed gives the same start; another seed another one.
    again = toy_backend(monkeypatch).backend.attach_backbone_lora(_settings(), seed=3)
    other = toy_backend(monkeypatch).backend.attach_backbone_lora(_settings(), seed=4)
    for (name, a), (_, b), (_, c) in zip(
        lora.named_parameters(), again.named_parameters(), other.named_parameters(), strict=True
    ):
        assert torch.equal(a, b)
        if name.endswith("lora_a"):
            assert not torch.equal(a, c)
    # The bound model is untouched and still refuses to be unfrozen.
    assert not any(p.requires_grad for p in backend.module.parameters())
    with pytest.raises(ValueError, match="u2_native weights are frozen"):
        backend.module.requires_grad_(True)
    backend._forward.verify_frozen(full=True)
    with pytest.raises(RuntimeError, match="not callable"):
        lora(torch.zeros(1))


def test_targets_rank_and_one_adapter_at_a_time(monkeypatch):
    backend = toy_backend(monkeypatch).backend
    attention = backend.attach_backbone_lora(
        _settings(target_modules=["query_key_value", "dense"]), seed=0
    )
    assert attention.labels == TOY_LABELS[:2] + TOY_LABELS[5:7]
    with pytest.raises(ValueError, match="already attached"):
        backend.attach_backbone_lora(_settings(), seed=0)
    stranger = toy_backend(monkeypatch).backend.attach_backbone_lora(_settings(), seed=0)
    with pytest.raises(ValueError, match="not the ones attached"):
        backend.detach_backbone_lora(stranger)
    backend.detach_backbone_lora(attention)
    assert backend.backbone_lora is None
    # The toy's shared expert is 8 wide: rank 9 is refused for the MLP targets only.
    with pytest.raises(ValueError, match="rank 9 exceeds the smaller side"):
        backend.attach_backbone_lora(_settings(rank=9), seed=0)
    assert backend.backbone_lora is None
    wide = backend.attach_backbone_lora(_settings(rank=9, target_modules=["dense"]), seed=0)
    assert wide.labels == (TOY_LABELS[1], TOY_LABELS[6])


@pytest.mark.parametrize("dtype", (torch.float64, torch.float32, torch.bfloat16), ids=str)
def test_a_fresh_adapter_changes_no_output(dtype, monkeypatch):
    backend = toy_backend(monkeypatch, dtype).backend
    text = backend.compile([example("t", None, "5 6", "7 8 9")], mode="train", rng=generator(5))
    options = GenerationOptions(4, {"block_size": 2, "steps_per_block": 2})
    prompts = [prompt("p", None, "5 6")]
    before = (
        _loss(backend, text).detach(),
        backend.encode_context(_context(backend)).hidden.detach(),
        backend.generate(prompts, options, rng=generator(0)),
    )
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    want = torch.float64 if dtype == torch.float64 else torch.float32
    assert all(p.dtype == want for p in lora.parameters())
    after = (
        _loss(backend, text).detach(),
        backend.encode_context(_context(backend)).hidden.detach(),
        backend.generate(prompts, options, rng=generator(0)),
    )
    assert torch.equal(after[0], before[0]) and torch.equal(after[1], before[1])
    assert after[2] == before[2]
    assert _modes() == []


def test_a_text_only_pack_gives_the_adapters_gradients(monkeypatch):
    """What a Tulu row does with adapters attached: no observation, yet U2 trains."""
    backend = toy_backend(monkeypatch).backend
    batch = backend.compile([example("t", None, "5 6", "7 8 9 10")], mode="train", rng=generator(2))
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    _loss(backend, batch).backward()
    grads = {name: p.grad for name, p in lora.named_parameters()}
    assert all(grad is not None for grad in grads.values())
    # lora_b starts at zero, so only it moves first; every adapted linear gets a gradient.
    for name, grad in grads.items():
        assert bool(grad.any()) == name.endswith("lora_b"), name
    # Once lora_b is nonzero, lora_a gets a gradient too.
    _perturb(lora)
    lora.zero_grad(set_to_none=True)
    _loss(backend, batch).backward()
    assert all(bool(p.grad.any()) for p in lora.parameters())
    # The bound model has no gradient and no flag changed.
    assert all(p.grad is None for p in backend.module.parameters())
    backend._forward.verify_frozen(full=True)


def test_the_adapters_act_only_inside_the_backends_own_calls(monkeypatch):
    backend = toy_backend(monkeypatch).backend
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    _perturb(lora)
    label = TOY_LABELS[0]
    linear = dict(backend.module.model.named_modules())[label]
    pair = lora.adapters[label.replace(".", "-")]
    x = torch.randn((3, linear.in_features), dtype=torch.float64, generator=generator(4))
    plain = F.linear(x, linear.weight)
    with torch.no_grad():
        with lora.applied():
            adapted = F.linear(x, linear.weight)
            other = F.linear(x, linear.weight.clone())  # not the adapted weight itself
    hand = plain + lora.scale * (x @ pair.lora_a.T @ pair.lora_b.T)
    torch.testing.assert_close(adapted, hand, rtol=1e-12, atol=1e-12)
    assert torch.equal(other, plain) and not torch.equal(adapted, plain)
    assert torch.equal(F.linear(x, linear.weight), plain) and _modes() == []
    # A failure inside a backend call leaves no mode behind.
    batch = backend.compile([example("t", None, "5", "7 8")], mode="train", rng=generator(1))

    def boom(*args, **kwargs):
        assert len(_modes()) == 1
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(u2_observations, "pack_logits", boom)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        backend.training_terms(batch, rng=generator(0))
    assert _modes() == []


def test_trained_adapters_change_the_outputs_and_detaching_restores_them(monkeypatch):
    """Every forward of the backend takes the adapters: training, context states, generation."""
    backend = toy_backend(monkeypatch).backend
    batch = backend.compile([example("t", None, "5 6", "7 8 9")], mode="train", rng=generator(5))
    options = GenerationOptions(4, {"block_size": 2, "steps_per_block": 2})
    prompts = [prompt("p", None, "5 6"), prompt("q", "3", "7 8 9")]

    def outputs():
        completions = backend.generate(prompts, options, rng=generator(0))
        return (
            _loss(backend, batch).detach(),
            backend.encode_context(_context(backend)).hidden.detach(),
            [completion.token_ids for completion in completions],
            sum(completion.diagnostics["model_calls"] for completion in completions),
        )

    frozen = outputs()
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    _perturb(lora, scale=0.2)
    adapted = outputs()
    assert not torch.equal(adapted[0], frozen[0])
    assert not torch.equal(adapted[1], frozen[1])
    # Each prompt decodes other tokens: generation runs with the adapters too.
    assert all(a != f for a, f in zip(adapted[2], frozen[2], strict=True))
    # One backbone pass for the loss and one for the context states, one per model call of the
    # decoder; each pass changed every adapted linear once.
    assert adapted[3] > 0 and lora.take_calls() == len(TOY_LABELS) * (2 + adapted[3])
    backend.detach_backbone_lora(lora)
    restored = outputs()
    assert torch.equal(restored[0], frozen[0]) and torch.equal(restored[1], frozen[1])
    assert restored[2] == frozen[2] and lora.take_calls() == 0


def test_a_forward_the_adapters_miss_is_refused_before_its_loss(monkeypatch):
    """A torch build whose mode misses ``F.linear``, or a rebound base weight, is not silent."""
    backend = toy_backend(monkeypatch).backend
    one = backend.compile([example("t", None, "5 6", "7 8 9")], mode="train", rng=generator(5))
    two = backend.compile(
        [example("t", None, "5 6", "7 8 9"), example("u", None, "7", "8 9")],
        mode="train",
        rng=generator(6),
    )
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    # Applied: one backbone pass per pack, every adapted linear changed once in each.
    _loss(backend, one)
    backend.training_terms(two, rng=generator(0))
    assert lora.take_calls() == 3 * len(TOY_LABELS)
    # A base weight that reaches F.linear as another tensor (a rebinding) keeps its linear out.
    dense = dict(backend.module.model.named_modules())[TOY_LABELS[6]]
    original = u2_native._linear

    def rebound(module, hidden):
        weight = module.weight.detach() if module is dense else module.weight
        return F.linear(hidden, weight, module.bias)

    monkeypatch.setattr(u2_native, "_linear", rebound)
    with pytest.raises(u2_lora.U2LoRANotAppliedError, match="1 of 10 adapted linears") as caught:
        _loss(backend, one)
    assert "Untouched targets: dense (1 of them)" in str(caught.value)
    assert f"{TOY_LABELS[6]} 0/1" in str(caught.value)
    # A later pass that misses it counts too: fewer changed calls than passes.
    passes = []

    def second_misses(module, hidden):
        if module is dense:
            passes.append(module)
        weight = module.weight.detach() if module is dense and len(passes) > 1 else module.weight
        return F.linear(hidden, weight, module.bias)

    monkeypatch.setattr(u2_native, "_linear", second_misses)
    with pytest.raises(u2_lora.U2LoRANotAppliedError, match=f"{TOY_LABELS[6]} 1/2"):
        backend.training_terms(two, rng=generator(0))
    # A mode that changes nothing leaves every target out; no gradient reached the adapters.
    monkeypatch.setattr(u2_native, "_linear", original)
    monkeypatch.setattr(u2_lora._LoRAMode, "__torch_function__", _blind)
    lora.take_calls()
    with pytest.raises(u2_lora.U2LoRANotAppliedError, match="10 of 10 adapted linears") as caught:
        _loss(backend, one)
    message = str(caught.value)
    assert "(0 changed calls in all)" in message and "and 4 more" in message
    for target in u2_lora.LORA_TARGETS:
        assert f"{target} (2 of them)" in message
    assert all(p.grad is None for p in lora.parameters()) and _modes() == []
    assert lora.take_calls() == 0
    # The check itself: each adapted linear needs one changed call per pass.
    calls = dict.fromkeys(lora.labels, 2)
    lora.check_applied(calls, 2)
    lora.check_applied({}, 0)
    with pytest.raises(u2_lora.U2LoRANotAppliedError, match=f"{TOY_LABELS[9]} 2/3"):
        lora.check_applied({**dict.fromkeys(lora.labels, 3), TOY_LABELS[9]: 2}, 3)
    with pytest.raises(ValueError, match="passes must be a nonnegative integer"):
        lora.check_applied(calls, -1)


def test_applying_the_adapters_twice_is_refused(monkeypatch):
    """A block inside the block would add the correction twice; it fails instead."""
    backend = toy_backend(monkeypatch).backend
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    _perturb(lora)
    label = TOY_LABELS[0]
    linear = dict(backend.module.model.named_modules())[label]
    pair = lora.adapters[label.replace(".", "-")]
    x = torch.randn((3, linear.in_features), dtype=torch.float64, generator=generator(4))
    with torch.no_grad():
        once = F.linear(x, linear.weight) + lora.scale * (x @ pair.lora_a.T @ pair.lora_b.T)
    batch = backend.compile([example("t", None, "5", "7 8")], mode="train", rng=generator(1))
    seen = {}

    def other_thread():
        with torch.no_grad(), lora.applied() as calls:
            seen["value"] = F.linear(x, linear.weight)
            seen["calls"] = dict(calls)

    with torch.no_grad(), lora.applied() as calls:
        with pytest.raises(RuntimeError, match="already applied in this thread"):
            with lora.applied():
                pass
        # A backend forward inside the block would enter it again: refused the same way.
        with pytest.raises(RuntimeError, match="already applied in this thread"):
            backend.training_terms(batch, rng=generator(0))
        assert len(_modes()) == 1
        torch.testing.assert_close(F.linear(x, linear.weight), once, rtol=1e-12, atol=1e-12)
        # Function modes are per thread: another thread's block is its own and adds it once.
        worker = threading.Thread(target=other_thread)
        worker.start()
        worker.join()
    torch.testing.assert_close(seen["value"], once, rtol=1e-12, atol=1e-12)
    assert seen["calls"][label] == 1 and calls[label] == 1 and _modes() == []
    # The refusals left nothing behind: the next block and the backend's forwards work.
    with torch.no_grad(), lora.applied():
        torch.testing.assert_close(F.linear(x, linear.weight), once, rtol=1e-12, atol=1e-12)
    _loss(backend, batch)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=str)
def test_the_low_rank_path_runs_in_float32_inside_an_autocast_region(dtype, monkeypatch):
    """An enclosing torch.autocast does not cast the adapters' projections to bfloat16."""
    backend = toy_backend(monkeypatch, dtype).backend
    lora = backend.attach_backbone_lora(_settings(), seed=1)
    _perturb(lora, scale=0.3)
    label = TOY_LABELS[0]
    linear = dict(backend.module.model.named_modules())[label]
    pair = lora.adapters[label.replace(".", "-")]
    assert pair.lora_a.dtype == pair.lora_b.dtype == torch.float32
    x = torch.randn((5, linear.in_features), generator=generator(4)).to(dtype)
    with torch.no_grad():
        plain = lora.delta(pair, x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside = lora.delta(pair, x)
            base = F.linear(x, linear.weight)
            with lora.applied() as calls:
                adapted = F.linear(x, linear.weight)
    assert plain.dtype == inside.dtype == torch.float32 and torch.equal(inside, plain)
    # The mode adds the float32 correction to autocast's bfloat16 base output, and counts it.
    assert base.dtype == adapted.dtype == torch.bfloat16
    assert torch.equal(adapted, base + plain.to(torch.bfloat16)) and calls[label] == 1
    # The same holds in a whole training forward: every correction it adds is the one computed
    # with autocast off, and the count check passes.
    batch = backend.compile([example("t", None, "5 6", "7 8 9")], mode="train", rng=generator(5))
    seen = []
    delta = u2_lora.U2BackboneLoRA.delta

    def recorded(self, pair, hidden):
        out = delta(self, pair, hidden)
        with torch.autocast("cpu", enabled=False):
            again = delta(self, pair, hidden)
        seen.append((out.dtype, torch.equal(out, again)))
        return out

    monkeypatch.setattr(u2_lora.U2BackboneLoRA, "delta", recorded)
    lora.take_calls()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        (term,) = backend.training_terms(batch, rng=generator(0))
    assert seen == [(torch.float32, True)] * len(TOY_LABELS)
    assert lora.take_calls() == len(TOY_LABELS)
    term.loss_sum.backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in lora.parameters())
    assert _modes() == []


# ---- the trainer: the backbone_lora group ----------------------------------------------------


def test_a_tulu_row_trains_the_adapters_and_not_the_projectors(tmp_path, toy):
    model = bt.build_model(model_config(), "cpu")
    lora = toy.backend.attach_backbone_lora(_settings(), seed=1)
    adapter = bt.ModelArmAdapter(
        model, arm="u2_native", count_fn=bt.u2_counts, backbone_lora=lora, lora_learning_rate=5e-5
    )
    groups = adapter.trainable_groups()
    assert list(groups) == [bt.CONNECTOR, bt.LORA]
    assert groups[bt.LORA] == list(lora.parameters())
    assert adapter.group_learning_rates() == {bt.LORA: 5e-5}
    params = [p for group in groups.values() for p in group]
    is_lora = [any(p is q for q in groups[bt.LORA]) for p in params]
    is_b = [
        any(p is q for name, q in lora.named_parameters() if name.endswith("lora_b"))
        for p in params
    ]
    stream = _tulu_stream(tmp_path)
    record = _record("text_lm:0", "text_lm")
    tulu = bt.check_row(stream.load(record))
    assert tulu["features"] is None and tulu["observations"] == []
    (term,), (reached,), grads = _window_gradient(adapter, params, [([record], [tulu])])
    # The Tulu loss reaches the adapters and only them; every lora_b gets a gradient.
    assert float(term.count) > 0 and reached == is_lora
    for grad, b, in_lora in zip(grads, is_b, is_lora, strict=True):
        assert bool(grad.any()) == b and (in_lora or not bool(grad.any()))
    # A row with an observation reaches the projector and the adapters.
    image = _record("alm_core:0", "alm_core")
    _, (reached,), grads = _window_gradient(
        adapter, params, [([image], [_image_row("alm_core:0")])]
    )
    assert all(reached[i] for i in range(len(params)) if is_lora[i])
    assert any(reached[i] and bool(grads[i].any()) for i in range(len(params)) if not is_lora[i])


def test_a_run_with_adapters_trains_them_checkpoints_and_resumes_exactly(tmp_path, toy):
    rate = {"backbone_lora": {**LORA, "learning_rate": 2e-3}}
    whole = run(_lora_section(options=rate), tmp_path / "whole")
    assert whole.stepped_windows == 3 and toy.backend.backbone_lora is None  # detached after
    described = json.loads((tmp_path / "whole" / aw.RUN_FILE).read_text())
    groups = {group["name"]: group for group in described["trainable_groups"]}
    assert set(groups) == {"connector", "backbone_lora"}
    assert groups["backbone_lora"]["lr"] == 2e-3 and groups["connector"]["lr"] == 1e-4
    assert groups["backbone_lora"]["parameters"] == sum(
        4 * sum(shape) for shape in _toy_shapes(toy)
    )
    assert described["config"]["options"]["backbone_lora"] == rate["backbone_lora"]
    identity = described["identity"]
    assert set(identity) == FROZEN_IDENTITY_KEYS | {"backbone_lora"}
    assert identity["backbone_lora"].startswith("sha256:")
    state = _state(tmp_path / "whole", 3)
    lora_keys = sorted(key for key in state["trainable"] if key.startswith("backbone_lora."))
    assert len(lora_keys) == 2 * len(TOY_LABELS)
    assert all(bool(state["trainable"][key].any()) for key in lora_keys)  # lora_b moved too
    assert state["identity"] == identity
    # Interrupted at window 2 and resumed: the same tensors, optimizer and schedule.
    run(_lora_section(options=rate, until_window=2), tmp_path / "split")
    resumed = run(
        _lora_section(options=rate, resume=str(tmp_path / "split" / "checkpoints" / "step-000002")),
        tmp_path / "resumed",
    )
    assert resumed.next_window == 3 and len(resumed.checkpoints) == 1
    _same(state, _state(tmp_path / "resumed", 3))
    # The frozen backbone never changed.
    assert toy.backend.backbone_lora is None
    toy.backend._forward.verify_frozen(full=True)


def _toy_shapes(toy):
    modules = dict(toy.bound.model.named_modules())
    return [tuple(modules[label].weight.shape) for label in TOY_LABELS]


def test_a_resume_across_adapter_settings_is_refused(tmp_path, toy):
    run(section(until_window=1), tmp_path / "frozen")
    run(_lora_section(until_window=1), tmp_path / "lora")
    frozen = str(tmp_path / "frozen" / "checkpoints" / "step-000001")
    adapted = str(tmp_path / "lora" / "checkpoints" / "step-000001")
    cases = (
        (_lora_section(resume=frozen), "identity"),
        (section(resume=adapted), "identity"),
        (
            _lora_section(options={"backbone_lora": {**LORA, "alpha": 16}}, resume=adapted),
            "identity",
        ),
        (
            _lora_section(
                options={"backbone_lora": {**LORA, "learning_rate": 1e-3}}, resume=adapted
            ),
            "config_digest",
        ),
    )
    for index, (cfg, match) in enumerate(cases):
        with pytest.raises(aw.CheckpointMismatchError, match=match):
            run(cfg, tmp_path / f"refused{index}")
        assert toy.backend.backbone_lora is None  # detached on the way out


def test_the_adapter_rate_is_its_own(tmp_path, toy):
    """With learning rate 0 the adapters stay at their start while the projectors train."""
    seen = []
    original = toy.backend.attach_backbone_lora

    def spy(settings, *, seed):
        lora = original(settings, seed=seed)
        seen.append({k: v.detach().clone() for k, v in lora.named_parameters()})
        return lora

    toy.backend.attach_backbone_lora = spy
    run(_lora_section(options={"backbone_lora": {**LORA, "learning_rate": 0.0}}), tmp_path / "a")
    state = _state(tmp_path / "a", 3)["trainable"]
    for key, start in seen[0].items():
        assert torch.equal(state[f"backbone_lora.{key}"], start), key
    described = json.loads((tmp_path / "a" / aw.RUN_FILE).read_text())
    rates = {group["name"]: group["lr"] for group in described["trainable_groups"]}
    assert rates == {"connector": 1e-4, "backbone_lora": 0.0}
    # Without a rate of their own, the adapters take the run's learning_rate.
    run(_lora_section(), tmp_path / "b")
    described = json.loads((tmp_path / "b" / aw.RUN_FILE).read_text())
    rates = {group["name"]: group["lr"] for group in described["trainable_groups"]}
    assert rates["backbone_lora"] == described["config"]["learning_rate"]


def test_the_trained_adapters_depend_on_what_the_tulu_rows_say(tmp_path, toy, monkeypatch):
    """The frozen counterpart (test_u2_text_lm_role) trains identical tensors; this one does not."""
    cfg = _lora_section(
        regime="joint_6task_tulu3",
        windows=3,
        accumulation=4,
        options={"text_route_only": True},
    )
    for label, offset in (("a", 0), ("b", 20)):
        root = _tulu_root(tmp_path / f"tulu3-{label}", offset=offset)
        _use_streams(monkeypatch, root, tmp_path / f"trace-{label}")
        assert run(cfg, tmp_path / f"run-{label}").stepped_windows == 3
    plan = rt.SchedulePlan.from_json((tmp_path / "run-a" / aw.PLAN_FILE).read_text())
    assert "text_lm" in plan.realized_counts()
    first, second = (_state(tmp_path / f"run-{label}", 3)["trainable"] for label in ("a", "b"))
    assert set(first) == set(second)
    lora = [key for key in first if key.startswith("backbone_lora.")]
    assert lora and any(not torch.equal(first[key], second[key]) for key in lora)


def test_a_non_finite_adapter_gradient_skips_the_window(tmp_path, toy):
    captured = {}
    original = toy.backend.attach_backbone_lora

    def spy(settings, *, seed):
        lora = original(settings, seed=seed)
        captured["poison"] = Poison(list(lora.parameters()), {1})
        captured["lora"] = lora
        return lora

    toy.backend.attach_backbone_lora = spy
    starts = {}

    def stop(window, microbatch):
        if microbatch == 0:
            starts[window] = [p.detach().clone() for p in captured["lora"].parameters()]
        return captured["poison"].stop(window, microbatch)

    result = run(_lora_section(max_nonfinite_windows=2), tmp_path / "run", stop=stop)
    assert [entry["nonfinite_grad"] for entry in result.log] == [None, "nan", None]
    assert [entry["stepped"] for entry in result.log] == [True, False, True]
    # Window 1 was not applied: the adapters entered window 2 as they entered window 1.
    assert all(torch.equal(a, b) for a, b in zip(starts[1], starts[2], strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(starts[0], starts[1], strict=True))


def test_every_window_logs_the_adapters_calls_and_their_lora_b_norm(tmp_path, toy):
    """What the smoke reads to see the adapters act and move, and the warm-up's zero rate."""
    rate = {"backbone_lora": {**LORA, "learning_rate": 2e-3}}
    result = run(_lora_section(options=rate, warmup_steps=2), tmp_path / "run")
    assert result.stepped_windows == 3
    # run_manifest.json holds each group's rate after the schedule's first factor, which is 0
    # at the start of a warm-up; the configured rate is in its config.
    described = json.loads((tmp_path / "run" / aw.RUN_FILE).read_text())
    groups = [group["name"] for group in described["trainable_groups"]]
    assert {group["name"]: group["lr"] for group in described["trainable_groups"]} == {
        "connector": 0.0,
        "backbone_lora": 0.0,
    }
    assert described["config"]["options"]["backbone_lora"]["learning_rate"] == 2e-3
    log = _log(tmp_path / "run")
    rates = [entry["lr"][groups.index("backbone_lora")] for entry in log]
    assert rates == [0.0, pytest.approx(1e-3), pytest.approx(2e-3)]
    stats = [entry["adapter"] for entry in log]
    assert [entry["adapter"] for entry in result.log] == stats
    # Two records a window (one per reference rank), one backbone pass each, every adapted
    # linear changed once per pass.
    assert [item["lora_adapted_calls"] for item in stats] == [2 * len(TOY_LABELS)] * 3
    # lora_b starts at zero and stays there through the window whose rate is 0.
    norms = [item["lora_b_norm"] for item in stats]
    assert norms[0] == 0.0 and norms[1] > 0.0 and norms[2] > 0.0
    state = _state(tmp_path / "run", 3)["trainable"]
    b = [value for key, value in state.items() if key.endswith("lora_b")]
    want = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t) for t in b]))
    assert len(b) == len(TOY_LABELS) and norms[2] == pytest.approx(float(want), rel=1e-12)
    # perf.jsonl repeats them per window as adapter/<key>.
    perf = _perf(tmp_path / "run")
    assert [
        (entry["adapter/lora_adapted_calls"], entry["adapter/lora_b_norm"]) for entry in perf
    ] == [(item["lora_adapted_calls"], item["lora_b_norm"]) for item in stats]


def test_a_run_whose_adapters_are_not_applied_stops_before_any_step(tmp_path, toy, monkeypatch):
    """Zero gradients and a lora_b stuck at zero would look like a passing smoke; it stops."""
    seen = {}
    original = toy.backend.attach_backbone_lora

    def spy(settings, *, seed):
        lora = original(settings, seed=seed)
        seen["lora"] = lora
        seen["start"] = {key: value.detach().clone() for key, value in lora.named_parameters()}
        return lora

    toy.backend.attach_backbone_lora = spy
    monkeypatch.setattr(u2_lora._LoRAMode, "__torch_function__", _blind)
    with pytest.raises(u2_lora.U2LoRANotAppliedError, match="backbone adapters were not applied"):
        run(_lora_section(), tmp_path / "run")
    # Refused in the first forward: nothing was stepped, logged or saved, the adapters are where
    # they started, with no gradient, and the backend is detached.
    assert not (tmp_path / "run" / aw.LOG_FILE).exists()
    assert not (tmp_path / "run" / "checkpoints").exists()
    for key, value in seen["lora"].named_parameters():
        assert torch.equal(value, seen["start"][key]) and value.grad is None, key
    assert toy.backend.backbone_lora is None and _modes() == []


@pytest.mark.parametrize(
    ("method", "values", "match"),
    [
        ("window_counts", {"calls": -1}, "nonnegative integer"),
        ("window_counts", {"calls": True}, "nonnegative integer"),
        ("window_counts", {"calls": 2.0}, "nonnegative integer"),
        ("window_metrics", {"norm": float("nan")}, "finite number"),
        ("window_metrics", {"norm": [1.0]}, "finite number"),
        ("window_metrics", {"lora_adapted_calls": 1.0}, "both as window counts and metrics"),
    ],
)
def test_an_adapters_bad_window_values_are_refused(
    tmp_path, toy, monkeypatch, method, values, match
):
    monkeypatch.setattr(bt.ModelArmAdapter, method, lambda self: dict(values))
    with pytest.raises(aw.WorkflowError, match=match):
        run(_lora_section(), tmp_path / "run")


def test_the_frozen_default_is_unchanged(tmp_path, toy):
    before = backbone_state(toy)
    result = run(section(), tmp_path / "run")
    assert result.stepped_windows == 3 and toy.backend.backbone_lora is None
    described = json.loads((tmp_path / "run" / aw.RUN_FILE).read_text())
    assert [group["name"] for group in described["trainable_groups"]] == ["connector"]
    assert set(described["identity"]) == FROZEN_IDENTITY_KEYS
    assert "backbone_lora" not in described["config"]["options"]
    state = _state(tmp_path / "run", 3)
    assert state["trainable"] and all(key.startswith("connector.") for key in state["trainable"])
    for name, value in toy.backend.module.state_dict().items():
        assert torch.equal(value, before[name]), name
    # The window logs carry nothing of the adapters.
    assert not any("adapter" in entry for entry in [*result.log, *_log(tmp_path / "run")])
    assert not any(key.startswith("adapter/") for entry in _perf(tmp_path / "run") for key in entry)
    # The adapter API is idle: no rate of its own, no window values, no mode entered.
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    assert adapter.group_learning_rates() == {} and adapter.backbone_lora is None
    assert adapter.window_counts() == {} and adapter.window_metrics() == {}
    assert set(adapter.identity()) == FROZEN_IDENTITY_KEYS and _modes() == []
    with pytest.raises(bt.BackendTrainError, match="no backbone adapter is given"):
        bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts, lora_learning_rate=1e-4)


def test_a_group_rate_for_the_connector_or_an_unknown_group_is_refused(tmp_path, toy):
    model = bt.build_model(model_config(), "cpu")
    config, _ = bt.workflow_config(
        section()[bt.SECTION], arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path)
    )
    plan = aw.build_plan(config, aw.load_manifest(config))
    for rates, match in (({"connector": 1.0}, "lr_connector"), ({"other": 1.0}, "unknown")):
        adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
        adapter.group_learning_rates = lambda rates=rates: rates
        with pytest.raises(aw.WorkflowError, match=match):
            aw.ArmTrainer(config, adapter, bt.build_provider(config), plan, manifest_digest="x")


# ---- a resume with adapters: per-rank state, random state, stream cursors, log roll-back ------

# Four windows with a checkpoint every second one; the plan draws text_lm (Tulu 3) in windows 1 to
# 3. A run stopped at window 3 has logged window 2 after its last checkpoint (window 2), which a
# resume from that checkpoint runs again.
RESUMED_RUN = {
    "regime": "joint_6task_tulu3",
    "windows": 4,
    "accumulation": 6,
    "save_every": 2,
    "options": {"text_route_only": True, "backbone_lora": {**LORA, "learning_rate": 2e-3}},
}
TULU_FILE = ts.FINGERPRINT_FILE


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _timeless(entries):
    return [{key: value for key, value in entry.items() if key != "wall_time"} for entry in entries]


def _check_resumed(whole, split, windows):
    """What a resumed adapter run must share with the uninterrupted one, bit for bit."""
    _same(_state(whole, windows), _state(split, windows))
    for rank in (0, 1):
        name = f"checkpoints/step-{windows:06d}/state_rank{rank}.pt"
        want, got = (torch.load(root / name, weights_only=True) for root in (whole, split))
        assert torch.equal(want["rng"]["cpu"], got["rng"]["cpu"])
        assert want["stream_cursors"] == got["stream_cursors"]
        assert got["stream_cursors"][TULU_FILE.format(rank=rank)]["rows"] > 0
    # One entry per window, each with the adapters' values, as the uninterrupted run logged it.
    log = _log(split)
    assert log == _log(whole) and [entry["window"] for entry in log] == list(range(windows))
    for entry in log:
        assert set(entry["adapter"]) == {bt.LORA_CALLS, bt.LORA_B_NORM}
        assert entry["adapter"][bt.LORA_CALLS] > 0 and entry["adapter"][bt.LORA_B_NORM] > 0
    perf = _perf(split)
    assert _timeless(perf) == _timeless(_perf(whole))
    assert [row["step"] for row in perf] == list(range(1, windows + 1))
    return log


def _same_traces(whole, split):
    """Every stream trace file of the resumed run is the uninterrupted run's: the same rows."""
    files = sorted(path.name for path in whole.iterdir())
    assert TULU_FILE.format(rank=1) in files
    assert sorted(path.name for path in split.iterdir()) == files
    for file in files:
        assert (split / file).read_text() == (whole / file).read_text(), file


def test_a_stopped_adapter_run_resumes_as_the_uninterrupted_run(tmp_path, toy, monkeypatch):
    """PR #19's resume with adapters attached reproduces the uninterrupted run bit for bit.

    A frozen image encoder that runs dropout draws from each rank's random state, and text_lm
    comes from a Tulu 3 stream with cursors. The split run logs window 2 after its last
    checkpoint and stops at window 3; resumed from that checkpoint in the same output directory,
    it restores the adapters, the optimizer and the schedule from state.pt and the random state
    and the stream cursors from state_rank<r>.pt, and moves window 2's entries (adapter values
    included) to the rollback files, so each log keeps one entry per window.
    """
    monkeypatch.setattr(model_module, "ImageEncoder", _DropoutImage)
    tulu = _tulu_root(tmp_path / "tulu3")
    _use_streams(monkeypatch, tulu, tmp_path / "trace-whole")
    assert run(_lora_section(**RESUMED_RUN), tmp_path / "whole").stepped_windows == 4
    plan = rt.SchedulePlan.from_json((tmp_path / "whole" / aw.PLAN_FILE).read_text())
    tulu_windows = {record.window for record in plan.records if record.source == "text_lm"}
    assert min(tulu_windows) < 2 <= max(tulu_windows)  # Tulu rows on both sides of the resume
    split = tmp_path / "split"
    _use_streams(monkeypatch, tulu, tmp_path / "trace")
    with pytest.raises(aw.Interrupted, match="window 3 microbatch 0"):
        run(_lora_section(**RESUMED_RUN), split, stop=lambda window, microbatch: window == 3)
    assert [entry["window"] for entry in _log(split)] == [0, 1, 2]
    stopped = _log(split)[2]
    assert toy.backend.backbone_lora is None  # detached on the way out
    checkpoint = split / "checkpoints" / "step-000002"
    for rank in (0, 1):
        saved = torch.load(checkpoint / f"state_rank{rank}.pt", weights_only=True)
        assert saved["stream_cursors"][TULU_FILE.format(rank=rank)]["rows"] > 0
    resumed = run(_lora_section(**RESUMED_RUN, resume=str(checkpoint)), split)
    assert resumed.next_window == 4 and resumed.stepped_windows == 4
    log = _check_resumed(tmp_path / "whole", split, 4)
    # The stopped run's window 2 is kept apart, as it was logged: the same as the rerun's.
    header, *moved = _lines(split / "train_log.rolled_back.jsonl")
    assert (header["log"], header["start_window"], header["entries"]) == (aw.LOG_FILE, 2, 1)
    assert moved == [stopped] == [log[2]]
    header, *moved = _lines(split / "perf.rolled_back.jsonl")
    assert (header["start_window"], header["entries"]) == (2, 1) and moved[0]["step"] == 3
    assert moved[0][f"adapter/{bt.LORA_CALLS}"] == log[2]["adapter"][bt.LORA_CALLS]
    assert moved[0][f"adapter/{bt.LORA_B_NORM}"] == log[2]["adapter"][bt.LORA_B_NORM]
    # The streams served the same rows: every rank's trace file is the uninterrupted run's.
    _same_traces(tmp_path / "trace-whole", tmp_path / "trace")
    # The dropout draws matter here: without the saved random state the resume differs.
    for path in checkpoint.glob("state_rank*.pt"):
        path.unlink()
    _use_streams(monkeypatch, tulu, tmp_path / "trace")
    run(_lora_section(**RESUMED_RUN, resume=str(checkpoint)), tmp_path / "legacy")
    with pytest.raises(AssertionError):
        _same(_state(tmp_path / "whole", 4), _state(tmp_path / "legacy", 4))


def test_an_adapter_checkpoint_without_per_rank_state_still_resumes(tmp_path, toy, caplog):
    """A LoRA checkpoint written before PR #19's per-rank state resumes, with a warning."""
    rate = {"backbone_lora": {**LORA, "learning_rate": 2e-3}}
    run(_lora_section(options=rate), tmp_path / "whole")
    split = tmp_path / "split"
    run(_lora_section(options=rate, until_window=2), split)
    checkpoint = split / "checkpoints" / "step-000002"
    for path in checkpoint.glob("state_rank*.pt"):
        path.unlink()
    assert not list(checkpoint.glob("state_rank*.pt"))
    with caplog.at_level("WARNING", logger="src.training.trainer_zone_a_new"):
        done = run(_lora_section(options=rate, resume=str(checkpoint)), split)
    assert done.next_window == 3 and done.stepped_windows == 3
    assert "has no state_rank<r>.pt files, as checkpoints saved before they were added" in (
        caplog.text
    )
    # Nothing in this toy draws from the random state, so the run is still the uninterrupted one.
    _same(_state(tmp_path / "whole", 3), _state(split, 3))
    log = _log(split)
    assert log == _log(tmp_path / "whole") and [entry["window"] for entry in log] == [0, 1, 2]
    assert all(entry["adapter"][bt.LORA_CALLS] == 2 * len(TOY_LABELS) for entry in log)
    assert (split / "checkpoints" / "step-000003" / "state_rank1.pt").exists()


# ---- two processes over gloo -------------------------------------------------------------


def _lora_worker(rank, world, port, out, extra, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    patch = pytest.MonkeyPatch()
    try:
        toy = install(patch)
        captured = []
        original = toy.backend.attach_backbone_lora

        def spy(settings, *, seed):
            lora = original(settings, seed=seed)
            captured.append(lora)
            return lora

        toy.backend.attach_backbone_lora = spy
        torch.manual_seed(100)  # one start for the frozen stand-in encoders on every rank
        model = bt.build_model(model_config(), "cpu")
        result = bt.train_adapter_backend(
            _lora_section(**extra),
            model_config(),
            rank=rank,
            world_size=world,
            device="cpu",
            output_dir=out,
            seed=1,
            model=model,
        )
        tensors = [p.detach() for p in captured[0].parameters()]
        digest = hashlib.sha256(b"".join(t.numpy().tobytes() for t in tensors)).hexdigest()
        moved = all(bool(t.any()) for t in tensors)
        queue.put((rank, result.next_window, result.log, digest, moved, None))
    except BaseException as error:  # noqa: BLE001
        queue.put((rank, None, None, None, None, repr(error)))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_gloo_ranks_sync_the_adapters(tmp_path, toy):
    """Real GradientSync over the adapters: equal tensors, the simulated run's grad norms."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    extra = {"accumulation": 2}
    procs = [
        ctx.Process(target=_lora_worker, args=(r, 2, port, str(tmp_path / "gloo"), extra, queue))
        for r in range(2)
    ]
    for proc in procs:
        proc.start()
    results = sorted(queue.get(timeout=240) for _ in procs)
    for proc in procs:
        proc.join(timeout=60)
    assert all(item[-1] is None for item in results), results
    (_, w0, log0, d0, m0, _), (_, w1, log1, d1, m1, _) = results
    assert (w0, w1) == (3, 3) and d0 == d1 and m0 and m1
    torch.manual_seed(100)
    simulated = bt.train_adapter_backend(
        _lora_section(**extra),
        model_config(),
        rank=0,
        world_size=1,
        device="cpu",
        output_dir=str(tmp_path / "simulated"),
        seed=1,
    )
    want = [entry["grad_norm"] for entry in simulated.log]
    assert len(want) == 3 and all(norm > 0 for norm in want)
    for log in (log0, log1):
        assert [entry["grad_norm"] for entry in log] == pytest.approx(want, rel=1e-5)
    # The changed calls are summed over the two processes: each rank logs what the simulated
    # run counts for both, every window (two microbatches of one pass per rank, 10 linears).
    calls = [entry["adapter"]["lora_adapted_calls"] for entry in simulated.log]
    assert calls == [2 * 2 * len(TOY_LABELS)] * 3
    norms = [entry["adapter"]["lora_b_norm"] for entry in simulated.log]
    for log in (log0, log1):
        assert [entry["adapter"]["lora_adapted_calls"] for entry in log] == calls
        assert [entry["adapter"]["lora_b_norm"] for entry in log] == pytest.approx(norms, rel=1e-5)
    state = _state(tmp_path / "gloo", 3)
    assert any(key.startswith("backbone_lora.") for key in state["trainable"])


def _resume_worker(rank, world, port, out, extra, queue, tulu, trace, stop_window):
    """One gloo rank of ``RESUMED_RUN``: the dropout encoder, Tulu 3 and modality streams."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=60)
    )
    patch = pytest.MonkeyPatch()
    try:
        install(patch)
        patch.setattr(model_module, "ImageEncoder", _DropoutImage)
        _use_streams(patch, Path(tulu), Path(trace))
        torch.manual_seed(100)  # one start for the frozen stand-in encoders on every rank
        model = bt.build_model(model_config(), "cpu")
        result = bt.train_adapter_backend(
            _lora_section(**extra),
            model_config(),
            rank=rank,
            world_size=world,
            device="cpu",
            output_dir=out,
            seed=1,
            model=model,
            stop=None if stop_window is None else (lambda window, _: window == stop_window),
        )
        queue.put((rank, result.next_window, None))
    except BaseException as error:  # noqa: BLE001
        queue.put((rank, None, f"{type(error).__name__}: {error}"))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch_resume(out, tulu, trace, stop_window=None, **extra):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    args = (str(out), {**RESUMED_RUN, **extra}, queue, str(tulu), str(trace), stop_window)
    procs = [ctx.Process(target=_resume_worker, args=(r, 2, port, *args)) for r in range(2)]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=240) for _ in procs]
    for proc in procs:
        proc.join(timeout=60)
    return {rank: (window, error) for rank, window, error in results}


def test_two_gloo_ranks_resume_a_stopped_adapter_run_as_the_uninterrupted_run(tmp_path):
    """The single-process resume above, with one process per rank: each restores its own."""
    tulu = _tulu_root(tmp_path / "tulu3")
    whole, split = tmp_path / "whole", tmp_path / "split"
    assert _launch_resume(whole, tulu, tmp_path / "trace-whole") == {0: (4, None), 1: (4, None)}
    stopped = _launch_resume(split, tulu, tmp_path / "trace", stop_window=3)
    for rank in (0, 1):
        window, error = stopped[rank]
        assert window is None and error.startswith("Interrupted: stopped at window 3"), stopped
    assert [entry["window"] for entry in _log(split)] == [0, 1, 2]
    checkpoint = split / "checkpoints" / "step-000002"
    again = _launch_resume(split, tulu, tmp_path / "trace", resume=str(checkpoint))
    assert again == {0: (4, None), 1: (4, None)}
    log = _check_resumed(whole, split, 4)
    header, *moved = _lines(split / "train_log.rolled_back.jsonl")
    assert (header["start_window"], header["entries"]) == (2, 1) and moved == [log[2]]
    # Each process saved its own rank's cursors and checked every rank's files against them.
    states = [torch.load(checkpoint / f"state_rank{rank}.pt", weights_only=True) for rank in (0, 1)]
    assert set(states[0]["stream_cursors"]).isdisjoint(states[1]["stream_cursors"])
    for rank, state in enumerate(states):
        assert state["stream_cursors"][TULU_FILE.format(rank=rank)]["rows"] > 0
    _same_traces(tmp_path / "trace-whole", tmp_path / "trace")
    # Without the saved random states the dropout draws of the replayed windows differ.
    for path in checkpoint.glob("state_rank*.pt"):
        path.unlink()
    legacy = _launch_resume(tmp_path / "legacy", tulu, tmp_path / "trace", resume=str(checkpoint))
    assert legacy == {0: (4, None), 1: (4, None)}
    with pytest.raises(AssertionError):
        _same(_state(whole, 4), _state(tmp_path / "legacy", 4))


# ---- the LoRA smoke: run config and design ---------------------------------------------------


def _load(path, **changes):
    config, _ = bt.workflow_config(
        {"config": str(path), **changes}, arm="u2_native", seed=42, world_size=6, output_dir="out"
    )
    return config


def test_the_lora_run_config_brings_tulu_back_and_adds_the_adapters(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISM_TULU3_ROOT", str(_tulu_root(tmp_path / "tulu3")))
    config = _load(CONFIG)
    assert bt.plan_tasks(config) == ("text_lm", "alm_core", "scits_qa", "kegg_qa")
    assert "exclude_tasks" not in config.options
    assert config.options["text_stream"] == {
        "tasks": ["text_lm"],
        "eval_fraction": 0.01,
        "max_chars": 1500,
    }
    settings = bt.lora_settings(config)
    assert settings == u2_lora.U2LoRASettings(32, 64.0, 0.0, u2_lora.LORA_TARGETS, 5e-5)
    assert aw.WorkflowConfig.from_mapping(config.to_dict()) == config
    text = CONFIG.read_text()
    assert all(not line.split(":")[-1].strip().startswith("/") for line in text.splitlines())


def test_the_tulu_root_is_checked_when_the_run_starts(tmp_path, monkeypatch):
    """The LoRA run draws text_lm from its Tulu 3 stream: no root, or no shard, is refused."""
    monkeypatch.delenv("PRISM_TULU3_ROOT", raising=False)
    with pytest.raises(bt.BackendTrainError, match="neither text_stream.root nor PRISM_TULU3_ROOT"):
        _load(CONFIG)
    empty = tmp_path / "empty"
    (empty / "data").mkdir(parents=True)
    (empty / "data" / "README.md").write_text("no shard here\n")
    cases = (
        (tmp_path / "missing", "is not a directory"),
        (empty, r"holds no data/\*\.parquet or \*\.parquet files"),
    )
    for root, match in cases:
        monkeypatch.setenv("PRISM_TULU3_ROOT", str(root))
        with pytest.raises(bt.BackendTrainError, match=match) as caught:
            _load(CONFIG)
        assert "(from PRISM_TULU3_ROOT)" in str(caught.value)
        assert "Refused at startup, before the manifest and the model load" in str(caught.value)
    # Shards under data/ (the release layout) or at the top of the root both serve.
    tulu = _tulu_root(tmp_path / "tulu3")
    flat = _tulu_root(tmp_path / "flat")
    for shard in (flat / "data").glob("*.parquet"):
        shard.rename(flat / shard.name)
    for root in (tulu, flat):
        monkeypatch.setenv("PRISM_TULU3_ROOT", str(root))
        assert bt.plan_tasks(_load(CONFIG))[0] == "text_lm"
    # text_stream.root, when set, is the root, as for the stream itself.
    options = yaml.safe_load(CONFIG.read_text())["options"]
    options["text_stream"] = {**options["text_stream"], "root": str(empty)}
    with pytest.raises(bt.BackendTrainError, match=r"\(from text_stream.root\)"):
        _load(CONFIG, options=options)
    options["text_stream"]["root"] = str(flat)
    monkeypatch.delenv("PRISM_TULU3_ROOT")
    assert _load(CONFIG, options=options).options["text_stream"]["root"] == str(flat)
    # A run that excludes text_lm, or serves it from an example loader, reads no Tulu 3 root.
    assert bt.plan_tasks(_load(SMOKE)) == ("alm_core", "scits_qa", "kegg_qa")
    loader = _lora_section(regime="joint_6task_tulu3", options={"text_route_only": True})
    config, _ = bt.workflow_config(
        loader[bt.SECTION], arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path)
    )
    assert "text_lm" in bt.plan_tasks(config) and "text_stream" not in config.options


def test_a_missing_tulu_root_stops_the_run_before_the_manifest_and_the_model(
    tmp_path, toy, monkeypatch
):
    """Not after the manifest and the model load (about 19 minutes for the real U2)."""
    monkeypatch.delenv("PRISM_TULU3_ROOT", raising=False)

    def never(*args, **kwargs):
        raise AssertionError("the run reached the manifest or the model")

    monkeypatch.setattr(aw, "load_manifest", never)
    monkeypatch.setattr(bt, "build_model", never)
    with pytest.raises(bt.BackendTrainError, match="Refused at startup"):
        bt.train_adapter_backend(
            {bt.SECTION: {"config": str(CONFIG)}},
            model_config(),
            rank=0,
            world_size=1,
            device="cpu",
            output_dir=str(tmp_path / "out"),
            seed=42,
        )
    assert toy.backend.backbone_lora is None


def test_the_lora_run_config_is_the_combined_smoke_but_for_tulu_and_the_adapters():
    lora, smoke = (yaml.safe_load(path.read_text()) for path in (CONFIG, SMOKE))
    assert lora["options"]["native_streams"] == smoke["options"]["native_streams"], (
        "the LoRA smoke reads the combined smoke's streams; change both together"
    )
    lora_options = lora.pop("options")
    smoke_options = smoke.pop("options")
    assert lora == smoke  # budget, regime, seed, manifest placeholder, ranks
    assert set(lora_options) == set(smoke_options) - {"exclude_tasks"} | {
        "text_stream",
        "backbone_lora",
    }
    assert smoke_options["exclude_tasks"] == ["text_lm"]


def test_the_lora_design_is_separate_and_not_a_production_variant():
    doc = yaml.safe_load(DESIGNS.read_text())
    (entry,) = [item for item in doc["experiments"] if item["id"] == DESIGN]
    assert "variants" not in entry
    # One node of six XPU tiles for an hour (the design's job request).
    assert {"ngpus": 6, "topology": "6xpu_aurora", "walltime": "01:00:00"} in entry.values()
    overrides = entry["common_overrides"]
    assert overrides["+u2_train.config"] == "configs/u2_lora_combined_smoke.yaml"
    assert overrides["data.mixture_preset"] == "u2_text_route_tulu3"
    production = next(item for item in doc["experiments"] if item["id"] == "PRISM-U2-PRODUCTION")
    ids = {production["id"], *(variant["id"] for variant in production["variants"])}
    assert DESIGN not in ids
    # No production design or run config sets the adapters.
    for name in ("u2_combined_smoke", "u2_production_train", "u2_production_train_intern_s2"):
        assert "backbone_lora" not in _load(REPO_ROOT / "configs" / f"{name}.yaml").options
    for item in (production, *production["variants"]):
        flat = json.dumps(item)
        assert "backbone_lora" not in flat and "u2_lora" not in flat


def test_only_the_src_train_path_takes_the_option():
    """tools/train_arm.py's U2 adapter still refuses options it does not know."""
    from src.training import u2_arm_adapter as ua

    config = aw.WorkflowConfig(arm="u2_native", dry_run=True, options={"backbone_lora": LORA})
    with pytest.raises(ua.U2ArmError, match=r"unknown u2_native arm options: \['backbone_lora'\]"):
        ua.build_adapter(config)


def test_the_launcher_renders_the_lora_smoke_and_its_config_composes(tmp_path, monkeypatch):
    env = _asset_env(tmp_path)
    env["PRISM_KEGG_ROOT"] = "/data/kegg"
    env["PRISM_KEGG_DNA_TOKENIZER"] = "/data/nt_tokenizer"
    env["PRISM_SCITS_ROOT"] = "/data/scits"
    env["PRISM_ALM_ORB_CACHE"] = "/data/orb"
    env["PRISM_TULU3_ROOT"] = "/data/tulu3"
    args = _u2_args(
        "--design",
        DESIGN,
        "--nodes",
        "1",
        "--queue",
        "debug",
        "--walltime",
        "01:00:00",
        "--output-dir",
        str(tmp_path / "run-out"),
    )
    res = _run("launch_aurora_unified.py", tmp_path, args, env)
    assert res.returncode == 0, res.stderr + res.stdout
    text = res.stdout
    for line in ("#PBS -l select=1", "#PBS -l walltime=01:00:00", "#PBS -q debug"):
        assert line in text
    assert "-n 6 -ppn 6" in text
    assert 'export PRISM_TULU3_ROOT="/data/tulu3"' in text
    train = text.splitlines()[-1]
    assert "+u2_train.config=configs/u2_lora_combined_smoke.yaml" in train
    assert train.count("+u2_train.config=") == 1
    assert "data.mixture_preset=u2_text_route_tulu3" in train
    assert "data.tulu3_root=/data/tulu3" in train
    # The run reads the Tulu 3 root from the job's PRISM_TULU3_ROOT and checks it at startup.
    monkeypatch.delenv("PRISM_TULU3_ROOT", raising=False)
    with pytest.raises(bt.BackendTrainError, match="neither text_stream.root nor PRISM_TULU3_ROOT"):
        _run_config(train, tmp_path / "run-out", monkeypatch)
    monkeypatch.setenv("PRISM_TULU3_ROOT", str(_tulu_root(tmp_path / "tulu3")))
    # The train command's Hydra config builds the LoRA run config on six ranks: the budget agrees,
    # the preset is the plan's mixture, the streams match the four planned tasks.
    cfg, config, controls = _run_config(train, tmp_path / "run-out", monkeypatch)
    assert (config.windows, config.save_every, config.eval_every) == (10, 5, 10)
    assert (config.accumulation, config.warmup_steps, config.per_rank_batch) == (2, 2, 1)
    assert (config.learning_rate, config.lr_connector, config.grad_clip) == (5e-5, 1e-4, 1.0)
    assert config.seed == 42 and "resume" not in controls
    assert bt.plan_tasks(config) == ("text_lm", "alm_core", "scits_qa", "kegg_qa")
    assert bt.lora_settings(config).rank == 32
    assert (
        cfg.training.max_dna_length == config.options["native_streams"]["kegg_qa"]["max_dna_length"]
    )
    assert config.manifest_digest == "REPLACE_WITH_MANIFEST_SHA256"
    with pytest.raises(OSError):
        aw.load_manifest(config)  # the placeholder refuses to start
    # The manifest pin goes on the command line.
    pin = "a" * 64
    _, pinned, _ = _run_config(
        train,
        tmp_path / "run-out",
        monkeypatch,
        "+u2_train.manifest_path=/m/split_manifest.json",
        f"+u2_train.manifest_digest={pin}",
    )
    assert (pinned.manifest_path, pinned.manifest_digest) == ("/m/split_manifest.json", pin)
    assert pinned.digest != config.digest


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__]))
