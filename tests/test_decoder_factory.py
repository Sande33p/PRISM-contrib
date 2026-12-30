"""Decoder factory: named validation, parity with model.py's decoder block, presets, imports.

The parity oracle is PR #21's own decoder block in ``UnifiedTransformer.__init__``.
The tests record each decoder constructor call and the global RNG state it saw,
then rebuild the same plan through the factory from that RNG state and require
identical module types, parameter names, shapes, dtypes and values. CPU value
parity runs at two small widths; the real widths (2,048 for OLMo and U2, 5,120
for Nemotron) are compared structurally on the meta device.

Fixture coverage only: no checkpoint, tokenizer or MatterGen asset is loaded.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import src.model as model_module
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from src.backends.execution import BackendIdentity
from src.config import ModelConfig
from src.decoders import DECODERS
from src.decoders.crystal import CrystalDecoder
from src.decoders.factory import (
    CORE_DECODERS,
    CRYSTAL_CONTEXT_TOKENS,
    CRYSTAL_LOCKED_SETTINGS,
    CRYSTAL_QUERY_COUNT,
    EXTERNAL_DECODERS,
    LEGACY_DECODERS,
    DecoderConfigError,
    build_decoders,
    plan_decoders,
    plan_from_model_tree,
)
from src.decoders.mattergen_backend import DEFAULT_CHECKPOINT_SHA256, MatterGenBackend
from src.decoders.regression import RegressionDecoder
from src.decoders.time_series import TimeSeriesDecoder
from src.decoders.types import DecoderCondition
from torch import nn

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "src" / "conf"
REAL_WIDTHS = (2048, 5120)
SMALL_WIDTHS = (24, 40)
OLMO_QUERY_IDS = list(range(50298, 50306))

_DECODER_CLASSES = {
    "LMHeadDecoder": "src.decoders.lm_head",
    "TimeSeriesDecoder": "src.decoders.time_series",
    "RegressionDecoder": "src.decoders.regression",
    "CrystalDecoder": "src.decoders.crystal",
    "ImageDecoder": "src.decoders.image",
    "GeometryDecoder": "src.decoders.geometry",
    "GraphDecoder": "src.decoders.graph",
}
_BACKEND_FIELDS = (
    "checkpoint_dir",
    "checkpoint_sha256",
    "conditioning_dim",
    "hidden_dim",
    "num_queries",
    "bridge_depth",
    "bridge_heads",
    "context_tokens",
    "num_atom_tokens",
    "source_len",
    "ipa_init_mode",
    "ipa_c_scale",
    "bridge_out_proj_init_std",
)


def _identity(backend: str, hidden: int, vocab: int, mask: int, eos: int) -> BackendIdentity:
    return BackendIdentity(
        backend=backend,
        preset=f"<{backend}-preset>",
        model_id=f"<{backend}-model>",
        revision="<revision>",
        tokenizer_digest="sha256:" + "0" * 64,
        implementation_digest="sha256:" + "1" * 64,
        vocab_size=vocab,
        hidden_size=hidden,
        mask_token_id=mask,
        eos_token_ids=(eos,),
    )


U2 = _identity("u2_native", 2048, 157184, 156895, 157166)
NEMOTRON = _identity("nemotron_diffusion", 5120, 131072, 100, 11)


def _small_identity(width: int) -> BackendIdentity:
    return _identity("u2_native", width, 64, 60, 61)


def _query_ids(identity: BackendIdentity) -> list[int]:
    return list(range(identity.vocab_size, identity.vocab_size + CRYSTAL_QUERY_COUNT))


def _forecast(width: int | None) -> dict:
    bridge = {"type": "identity"} if width is None else {"type": "identity", "output_dim": width}
    return {
        "readout": {"type": "pool", "layers": "final", "pool": "last"},
        "bridge": bridge,
        "generator": {
            "type": "linear_quantile",
            "horizon": 720,
            "num_vars": 10,
            "quantiles": [0.1, 0.5, 0.9],
        },
    }


def _dna() -> dict:
    return {"output_dim": 1, "pool": "dna_span", "target_mean": 11.146762, "target_std": 2.370940}


def _crystal(ids: list[int], checkpoint_dir: str = "<csp-checkpoint-dir>") -> dict:
    return {
        "atom_token_ids": list(ids),
        "context_tokens": 128,
        "checkpoint_dir": checkpoint_dir,
        "ipa_init_mode": "C",
        "ipa_c_scale": 0.001,
        "bridge_out_proj_init_std": 0.0,
    }


def _omnimodal(width: int, ids: list[int] | None = None) -> dict:
    """The OLMo omnimodal decoder block with its fixed bridge width set to ``width``."""
    return {
        "output_decoders": ["text", "time_series", "dna_expression", "crystal"],
        "decoder_configs": {
            "time_series": _forecast(width),
            "dna_expression": _dna(),
            "crystal": _crystal(OLMO_QUERY_IDS if ids is None else ids),
        },
        "ts_variates": 10,
    }


def _backend_block(identity: BackendIdentity) -> dict:
    return {
        "output_decoders": ["text", "time_series", "dna_expression", "crystal"],
        "decoder_configs": {
            "time_series": _forecast(identity.hidden_size),
            "dna_expression": _dna(),
            "crystal": _crystal(_query_ids(identity)),
        },
    }


# Legacy cases at small widths. Each mirrors a branch of model.py's decoder block.
LEGACY_CASES = {
    "omnimodal": lambda width: _omnimodal(width),
    "flat_ts_injection": lambda width: {
        "output_decoders": ["time_series"],
        "decoder_configs": {"time_series": {"pool": "mean", "quantiles": [0.25, 0.75]}},
        "ts_forecast_horizon": 7,
        "ts_variates": 3,
    },
    "nested_ts_injection": lambda width: {
        "output_decoders": ["text", "time_series"],
        "decoder_configs": {
            "time_series": {"generator": {"type": "linear_quantile", "quantiles": [0.2, 0.5, 0.8]}}
        },
        "ts_forecast_horizon": 5,
        "ts_variates": 2,
    },
    "model_defaults": lambda width: {
        "output_decoders": ["text", "time_series", "dna_expression"],
    },
    "dna_last_before_text": lambda width: {
        "output_decoders": ["dna_expression", "text"],
        "decoder_configs": {
            "dna_expression": {"pool": "last", "target_mean": -1.5, "target_std": 0.5}
        },
    },
    "crystal_readout": lambda width: {
        "output_decoders": ["text", "crystal"],
        "decoder_configs": {
            "crystal": {
                "readout": {
                    "type": "select",
                    "positions": "token_ids",
                    "token_ids": [3, 4, 5],
                    "context_tokens": 2,
                }
            }
        },
    },
    "legacy_heads": lambda width: {
        "output_decoders": ["text", "image", "geometry", "graph", "action"],
        "decoder_configs": {
            "geometry": {"num_points": 4, "num_channels": 3},
            "graph": {"out_dim": 5, "task": "classification"},
        },
    },
}


class _TextEncoderStub(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.hidden_dim = 4


class _AtomsTokenizer:
    """Tokenizer stand-in that carries the eight ``[atoms_i]`` tokens."""

    def __init__(self, first: int = 20, count: int = CRYSTAL_QUERY_COUNT):
        self._vocab = {"a": 1, "b": 2}
        self._vocab.update({f"[atoms_{i}]": first + i for i in range(count)})

    def get_vocab(self):
        return dict(self._vocab)


def _record_constructors(patch, namespace, log):
    for name in _DECODER_CLASSES:
        original = getattr(namespace, name)

        def build(*args, _original=original, _name=name, **kwargs):
            data = {key: value for key, value in kwargs.items() if key != "backend"}
            log.append(
                {
                    "cls": _name,
                    "args": args,
                    "kwargs": copy.deepcopy(data),
                    "backend": "backend" in kwargs,
                    "rng": torch.get_rng_state(),
                }
            )
            return _original(*args, **kwargs)

        patch.setattr(namespace, name, build)


def _model_decoders(monkeypatch, case: dict, width: int, *, tokenizer=None):
    """Build UnifiedTransformer and return (its decoders, the constructor log)."""
    log: list[dict] = []
    fields = {key: value for key, value in case.items() if key != "output_decoders"}
    config = ModelConfig(
        modalities=["text"],
        d_text=4,
        d_model=width,
        num_heads=1,
        num_layers=1,
        num_experts=1,
        vocab_size=32,
        output_decoders=list(case["output_decoders"]),
        **copy.deepcopy(fields),
    )
    with monkeypatch.context() as patch:
        patch.setattr(model_module, "TextEncoder", _TextEncoderStub)
        if tokenizer is not None:
            patch.setattr(model_module.UnifiedTransformer, "tokenizer", tokenizer, raising=False)
        _record_constructors(patch, model_module, log)
        torch.manual_seed(1234)
        model = model_module.UnifiedTransformer(config)
    return model.decoders, log


def _plan_case(case: dict, width: int, **kwargs):
    return plan_decoders(
        case["output_decoders"],
        case.get("decoder_configs"),
        width=width,
        ts_forecast_horizon=case.get("ts_forecast_horizon", ModelConfig.ts_forecast_horizon),
        ts_variates=case.get("ts_variates", ModelConfig.ts_variates),
        loss_weights=case.get("decoder_loss_weights"),
        **kwargs,
    )


def _factory_decoders(monkeypatch, plan, rng_state):
    log: list[dict] = []
    with monkeypatch.context() as patch:
        for name, module_name in _DECODER_CLASSES.items():
            _record_constructors_one(patch, importlib.import_module(module_name), name, log)
        torch.set_rng_state(rng_state)
        decoders = build_decoders(plan)
    return decoders, log


def _record_constructors_one(patch, namespace, name, log):
    original = getattr(namespace, name)

    def build(*args, **kwargs):
        data = {key: value for key, value in kwargs.items() if key != "backend"}
        log.append(
            {
                "cls": name,
                "args": args,
                "kwargs": copy.deepcopy(data),
                "backend": "backend" in kwargs,
                "rng": torch.get_rng_state(),
            }
        )
        return original(*args, **kwargs)

    patch.setattr(namespace, name, build)


def _assert_same_decoders(expected: nn.ModuleDict, actual: nn.ModuleDict, *, values: bool):
    assert list(actual) == list(expected)
    for name in expected:
        left, right = expected[name], actual[name]
        assert type(right) is type(left), name
        left_state, right_state = left.state_dict(), right.state_dict()
        assert list(right_state) == list(left_state), name
        for key, tensor in left_state.items():
            other = right_state[key]
            assert other.shape == tensor.shape and other.dtype == tensor.dtype, (name, key)
            if values:
                assert torch.equal(other, tensor), (name, key)
        left_buffers, right_buffers = dict(left.named_buffers()), dict(right.named_buffers())
        assert list(right_buffers) == list(left_buffers), name
        if values:
            for key, tensor in left_buffers.items():
                assert torch.equal(right_buffers[key], tensor), (name, key)
        if hasattr(left, "conditioning_contract"):
            assert right.conditioning_contract() == left.conditioning_contract(), name
        if isinstance(left, CrystalDecoder):
            for field in _BACKEND_FIELDS:
                assert getattr(right.backend, field) == getattr(left.backend, field), field
            assert right.readout.token_ids == left.readout.token_ids
            assert right.readout.context_tokens == left.readout.context_tokens


def _strip_rng(log):
    return [(item["cls"], item["args"], item["kwargs"], item["backend"]) for item in log]


# ---------------------------------------------------------------- registry


def test_registry_is_partitioned_into_core_external_and_legacy_outputs():
    groups = (CORE_DECODERS, EXTERNAL_DECODERS, LEGACY_DECODERS)
    names = [name for group in groups for name in group]
    assert len(names) == len(set(names))
    assert set(names) == set(DECODERS)
    assert CRYSTAL_QUERY_COUNT == 8 and CRYSTAL_CONTEXT_TOKENS == 128
    assert dict(CRYSTAL_LOCKED_SETTINGS) == {
        "ipa_init_mode": "C",
        "ipa_c_scale": 0.001,
        "bridge_out_proj_init_std": 0.0,
    }


# ---------------------------------------------------------------- parity with model.py


@pytest.mark.parametrize("width", SMALL_WIDTHS)
@pytest.mark.parametrize("case_name", sorted(LEGACY_CASES))
def test_factory_rebuilds_model_py_decoders_exactly(monkeypatch, case_name, width):
    case = LEGACY_CASES[case_name](width)
    expected, model_log = _model_decoders(monkeypatch, case, width)
    plan = _plan_case(case, width)
    actual, factory_log = _factory_decoders(monkeypatch, plan, model_log[0]["rng"])
    assert _strip_rng(factory_log) == _strip_rng(model_log)
    for ours, theirs in zip(factory_log, model_log, strict=True):
        assert torch.equal(ours["rng"], theirs["rng"])  # same RNG use, call by call
    _assert_same_decoders(expected, actual, values=True)
    assert plan.names == tuple(expected)
    assert plan.skipped == tuple(n for n in case["output_decoders"] if n in EXTERNAL_DECODERS)
    if "time_series" in plan.names:
        rows, columns = plan.spec("time_series").resolved["head_shape"]
        head = actual["time_series"].head
        assert (head.out_features, head.in_features) == (rows, columns)
    if "crystal" in plan.names:
        resolved = plan.spec("crystal").resolved
        assert resolved["source_len"] == actual["crystal"].backend.source_len
        assert resolved["token_ids"] == actual["crystal"].readout.token_ids


def test_legacy_time_series_injection_is_recorded():
    flat = _plan_case(LEGACY_CASES["flat_ts_injection"](24), 24).spec("time_series")
    assert flat.injected == ("horizon", "num_vars")
    assert (flat.options["horizon"], flat.options["num_vars"]) == (7, 3)
    nested = _plan_case(LEGACY_CASES["nested_ts_injection"](24), 24).spec("time_series")
    assert nested.injected == ("generator.horizon", "generator.num_vars")
    assert nested.resolved["head_shape"] == (5 * 2 * 3, 24)
    explicit = _plan_case(_omnimodal(24), 24).spec("time_series")
    assert explicit.injected == ()


def test_text_is_appended_last_when_not_configured():
    plan = _plan_case(LEGACY_CASES["flat_ts_injection"](24), 24)
    assert plan.names == ("time_series", "text")
    assert plan.spec("text").implicit and not plan.spec("time_series").implicit
    assert not _plan_case(_omnimodal(24), 24).spec("text").implicit


def test_tokenizer_atoms_fallback_matches_model_py(monkeypatch):
    case = {
        "output_decoders": ["text", "crystal"],
        "decoder_configs": {"crystal": {"context_tokens": 3}},
    }
    tokenizer = _AtomsTokenizer(first=20)
    expected, model_log = _model_decoders(monkeypatch, case, 24, tokenizer=tokenizer)
    plan = _plan_case(case, 24, tokenizer=tokenizer)
    actual, factory_log = _factory_decoders(monkeypatch, plan, model_log[0]["rng"])
    assert _strip_rng(factory_log) == _strip_rng(model_log)
    _assert_same_decoders(expected, actual, values=True)
    assert actual["crystal"].readout.token_ids == tuple(range(20, 28))


@pytest.mark.parametrize("width", REAL_WIDTHS)
def test_real_width_construction_matches_model_py_on_the_meta_device(monkeypatch, width):
    case = _omnimodal(width)
    with torch.device("meta"):
        expected, model_log = _model_decoders(monkeypatch, case, width)
    plan = _plan_case(case, width)
    with torch.device("meta"):
        actual, factory_log = _factory_decoders(monkeypatch, plan, model_log[0]["rng"])
    assert _strip_rng(factory_log) == _strip_rng(model_log)
    _assert_same_decoders(expected, actual, values=False)
    head = actual["time_series"].head
    assert (head.out_features, head.in_features) == (720 * 10 * 3, width)
    assert actual["dna_expression"].head[0].in_features == width
    assert actual["crystal"].backend.conditioning_dim == width
    assert actual["crystal"].backend.source_len == 136


# ---------------------------------------------------------------- width


def test_width_has_no_default():
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(["text"])
    assert error.value.key == "width"


@pytest.mark.parametrize("width", [0, -3, 2048.0, True, "2048"])
def test_bad_explicit_width_is_rejected(width):
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(["text"], width=width)
    assert error.value.key == "width"


def test_identity_supplies_d_and_must_agree_with_an_explicit_width():
    assert plan_decoders(["text"], identity=U2).width == 2048
    assert plan_decoders(["text"], identity=NEMOTRON, width=5120).width == 5120
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(["text"], identity=NEMOTRON, width=2048)
    assert error.value.key == "width"
    broken = SimpleNamespace(backend="u2_native", hidden_size=0, vocab_size=64)
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(["text"], identity=broken)
    assert error.value.key == "identity.hidden_size"


@pytest.mark.parametrize("width", SMALL_WIDTHS)
def test_second_small_backend_width_builds_and_runs_every_core_head(width):
    identity = _small_identity(width)
    plan = plan_decoders(**_backend_block(identity), identity=identity)
    built = build_decoders(plan)
    forecast, dna, crystal = built["time_series"], built["dna_expression"], built["crystal"]
    assert (forecast.head.in_features, forecast.head.out_features) == (width, 21600)
    assert dna.head[0].in_features == dna.head[0].out_features == width
    assert crystal.backend.conditioning_dim == width
    generator = torch.Generator().manual_seed(width)
    hidden = torch.randn(2, 6, width, generator=generator)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    condition = DecoderCondition(
        hidden_states=hidden,
        attention_mask=mask,
        modality_spans={"dna": [[(1, 3)], [(0, 2), (4, 6)]]},
    )
    assert forecast.generate_condition(condition).shape == (2, 720, 10)
    prediction = dna.generate_condition(condition)
    assert prediction.shape == (2, 1) and torch.isfinite(prediction).all()


# ---------------------------------------------------------------- legacy rejections

LEGACY_REJECTIONS = [
    ("output_decoders", "text", None, "output_decoders"),
    ("output_type", ["text", 3], None, "output_decoders[1]"),
    ("unregistered", ["text", "forecast"], None, "output_decoders[1]"),
    ("listed_twice", ["text", "time_series", "time_series"], None, "output_decoders[2]"),
    ("unused_config", ["text"], {"time_series": _forecast(24)}, "decoder_configs.time_series"),
    ("text_config", ["text"], {"text": {}}, "decoder_configs.text"),
    ("action_config", ["text", "action"], {"action": {"x": 1}}, "decoder_configs.action"),
    ("config_type", ["text", "time_series"], {"time_series": [1]}, "decoder_configs.time_series"),
    (
        "ts_unknown",
        ["time_series"],
        {"time_series": {"horizonn": 5}},
        "decoder_configs.time_series.horizonn",
    ),
    (
        "ts_flat_and_nested",
        ["time_series"],
        {"time_series": {"horizon": 720, "generator": {"horizon": 720}}},
        "decoder_configs.time_series.horizon",
    ),
    (
        "ts_pool_and_readout",
        ["time_series"],
        {"time_series": {"pool": "last", "readout": {"pool": "last"}}},
        "decoder_configs.time_series.pool",
    ),
    (
        "ts_generator_type",
        ["time_series"],
        {"time_series": {"generator": {"type": "diffusion", "horizon": 4}}},
        "decoder_configs.time_series.generator.type",
    ),
    (
        "ts_generator_unknown",
        ["time_series"],
        {"time_series": {"generator": {"horizon": 4, "steps": 3}}},
        "decoder_configs.time_series.generator.steps",
    ),
    (
        "ts_readout_unknown",
        ["time_series"],
        {"time_series": {"readout": {"queries": 4}}},
        "decoder_configs.time_series.readout.queries",
    ),
    (
        "ts_readout_pool",
        ["time_series"],
        {"time_series": {"readout": {"pool": "max"}}},
        "decoder_configs.time_series.readout.pool",
    ),
    (
        "ts_readout_type",
        ["time_series"],
        {"time_series": {"readout": {"type": "select"}}},
        "decoder_configs.time_series.readout.type",
    ),
    (
        "ts_bridge_type",
        ["time_series"],
        {"time_series": {"bridge": {"type": "mlp"}}},
        "decoder_configs.time_series.bridge.type",
    ),
    (
        "ts_bridge_width",
        ["time_series"],
        {"time_series": {"bridge": {"type": "identity", "output_dim": 2048}}},
        "decoder_configs.time_series.bridge.output_dim",
    ),
    (
        "ts_bridge_unknown",
        ["time_series"],
        {"time_series": {"bridge": {"hidden_dim": 8}}},
        "decoder_configs.time_series.bridge.hidden_dim",
    ),
    (
        "ts_zero_horizon",
        ["time_series"],
        {"time_series": {"generator": {"horizon": 0}}},
        "decoder_configs.time_series.generator.horizon",
    ),
    (
        "ts_bool_horizon",
        ["time_series"],
        {"time_series": {"generator": {"horizon": True}}},
        "decoder_configs.time_series.generator.horizon",
    ),
    (
        "ts_quantile_range",
        ["time_series"],
        {"time_series": {"generator": {"horizon": 4, "quantiles": [0.5, 1.0]}}},
        "decoder_configs.time_series.generator.quantiles",
    ),
    (
        "ts_flat_string_horizon",
        ["time_series"],
        {"time_series": {"horizon": "720"}},
        "decoder_configs.time_series.horizon",
    ),
    (
        "dna_unknown",
        ["dna_expression"],
        {"dna_expression": {"pooling": "dna_span"}},
        "decoder_configs.dna_expression.pooling",
    ),
    (
        "dna_output_dim",
        ["dna_expression"],
        {"dna_expression": {"output_dim": 2}},
        "decoder_configs.dna_expression.output_dim",
    ),
    (
        "dna_float_output_dim",
        ["dna_expression"],
        {"dna_expression": {"output_dim": 1.0}},
        "decoder_configs.dna_expression.output_dim",
    ),
    (
        "dna_pool",
        ["dna_expression"],
        {"dna_expression": {"pool": "attention"}},
        "decoder_configs.dna_expression.pool",
    ),
    (
        "dna_zero_std",
        ["dna_expression"],
        {"dna_expression": {"target_std": 0.0}},
        "decoder_configs.dna_expression.target_std",
    ),
    (
        "dna_nan_mean",
        ["dna_expression"],
        {"dna_expression": {"target_mean": float("nan")}},
        "decoder_configs.dna_expression.target_mean",
    ),
    (
        "crystal_unknown",
        ["crystal"],
        {"crystal": {"atom_token_ids": [1, 2], "num_queries": 8}},
        "decoder_configs.crystal.num_queries",
    ),
    (
        "crystal_ids_and_readout",
        ["crystal"],
        {"crystal": {"atom_token_ids": [1], "readout": {"token_ids": [1]}}},
        "decoder_configs.crystal.atom_token_ids",
    ),
    (
        "crystal_context_and_readout",
        ["crystal"],
        {
            "crystal": {
                "context_tokens": 128,
                "readout": {"type": "select", "positions": "token_ids", "token_ids": [1]},
            }
        },
        "decoder_configs.crystal.context_tokens",
    ),
    (
        "crystal_readout_positions",
        ["crystal"],
        {"crystal": {"readout": {"positions": "all_valid", "token_ids": [1]}}},
        "decoder_configs.crystal.readout.positions",
    ),
    (
        "crystal_readout_type",
        ["crystal"],
        {"crystal": {"readout": {"type": "pool", "positions": "token_ids", "token_ids": [1]}}},
        "decoder_configs.crystal.readout.type",
    ),
    (
        "crystal_duplicate_ids",
        ["crystal"],
        {"crystal": {"atom_token_ids": [1, 1]}},
        "decoder_configs.crystal.atom_token_ids",
    ),
    (
        "crystal_negative_ids",
        ["crystal"],
        {"crystal": {"atom_token_ids": [-1, 2]}},
        "decoder_configs.crystal.atom_token_ids",
    ),
    (
        "crystal_empty_ids",
        ["crystal"],
        {"crystal": {"atom_token_ids": []}},
        "decoder_configs.crystal.atom_token_ids",
    ),
    ("crystal_no_ids", ["crystal"], {"crystal": {}}, "decoder_configs.crystal.atom_token_ids"),
    (
        "crystal_negative_context",
        ["crystal"],
        {"crystal": {"atom_token_ids": [1], "context_tokens": -1}},
        "decoder_configs.crystal.context_tokens",
    ),
    (
        "geometry_points",
        ["geometry"],
        {"geometry": {"num_channels": 3}},
        "decoder_configs.geometry.num_points",
    ),
    (
        "graph_out_dim",
        ["graph"],
        {"graph": {"task": "regression"}},
        "decoder_configs.graph.out_dim",
    ),
]


@pytest.mark.parametrize(
    ("outputs", "configs", "key"),
    [case[1:] for case in LEGACY_REJECTIONS],
    ids=[case[0] for case in LEGACY_REJECTIONS],
)
def test_legacy_rejections_name_the_key(outputs, configs, key):
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(outputs, configs, width=24, ts_forecast_horizon=96, ts_variates=1)
    assert error.value.key == key
    assert str(error.value).startswith(f"{key}: ")


@pytest.mark.parametrize(
    ("weights", "key"),
    [
        ({"crystal": 1.0}, "decoder_loss_weights.crystal"),
        ({"time_series": -1.0}, "decoder_loss_weights.time_series"),
        ({"time_series": float("inf")}, "decoder_loss_weights.time_series"),
        ({"time_series": "1"}, "decoder_loss_weights.time_series"),
    ],
)
def test_loss_weights_must_name_listed_outputs(weights, key):
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(
            ["text", "time_series"], {"time_series": _forecast(24)}, width=24, loss_weights=weights
        )
    assert error.value.key == key


def test_tokenizer_atoms_must_agree_with_configured_ids():
    tokenizer = _AtomsTokenizer(first=20)
    plan = plan_decoders(
        ["crystal"],
        {"crystal": {"atom_token_ids": list(range(20, 28))}},
        width=24,
        tokenizer=tokenizer,
    )
    assert plan.spec("crystal").resolved["token_ids"] == tuple(range(20, 28))
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(
            ["crystal"],
            {"crystal": {"atom_token_ids": list(range(30, 38))}},
            width=24,
            tokenizer=tokenizer,
        )
    assert error.value.key == "decoder_configs.crystal.atom_token_ids"
    # A tokenizer missing one of the eight queries supplies none, as in model.py.
    with pytest.raises(DecoderConfigError) as error:
        plan_decoders(["crystal"], {"crystal": {}}, width=24, tokenizer=_AtomsTokenizer(count=7))
    assert error.value.key == "decoder_configs.crystal.atom_token_ids"


# ---------------------------------------------------------------- backend presets (strict)


@pytest.mark.parametrize("identity", [U2, NEMOTRON], ids=["u2", "nemotron"])
def test_backend_block_plans_with_the_backend_width(identity):
    plan = plan_decoders(**_backend_block(identity), identity=identity)
    width = identity.hidden_size
    assert plan.width == width and plan.backend == identity.backend
    forecast = plan.spec("time_series")
    assert forecast.injected == ()
    assert forecast.resolved["head_shape"] == (21600, width)
    assert forecast.resolved["bridge"] == {
        "type": "identity",
        "input_dim": width,
        "output_dim": width,
    }
    crystal = plan.spec("crystal").resolved
    assert crystal["conditioning_dim"] == width
    assert crystal["source_len"] == 136
    assert min(crystal["token_ids"]) >= identity.vocab_size
    assert crystal["checkpoint_sha256"] == DEFAULT_CHECKPOINT_SHA256
    assert (crystal["hidden_dim"], crystal["num_queries"]) == (512, 16)
    with torch.device("meta"):
        built = build_decoders(plan)
    assert built["time_series"].head.weight.shape == (21600, width)
    assert built["crystal"].readout.token_ids == crystal["token_ids"]


def _strict(
    identity, configs: dict, outputs=("text", "time_series", "dna_expression", "crystal"), **kwargs
):
    return plan_decoders(list(outputs), configs, identity=identity, **kwargs)


def _with(config: dict, path: str, value) -> dict:
    """Return a deep copy of ``config`` with ``path`` (dotted) set or, for None, removed."""
    result = copy.deepcopy(config)
    node = result
    *parents, leaf = path.split(".")
    for name in parents:
        node = node[name]
    if value is None:
        node.pop(leaf)
    else:
        node[leaf] = value
    return result


STRICT_REJECTIONS = [
    ("image_output", "outputs", ["text", "image"], "output_decoders[1]"),
    ("action_output", "outputs", ["text", "action"], "output_decoders[1]"),
    (
        "flat_horizon",
        "time_series",
        {"horizon": 720, "num_vars": 10},
        "decoder_configs.time_series.horizon",
    ),
    ("no_generator", "time_series", {}, "decoder_configs.time_series.generator"),
    (
        "no_horizon",
        "time_series.generator.horizon",
        None,
        "decoder_configs.time_series.generator.horizon",
    ),
    (
        "no_num_vars",
        "time_series.generator.num_vars",
        None,
        "decoder_configs.time_series.generator.num_vars",
    ),
    ("mean_pool", "time_series.readout.pool", "mean", "decoder_configs.time_series.readout.pool"),
    ("flat_pool", "time_series.pool", "last", "decoder_configs.time_series.pool"),
    ("dna_last", "dna_expression.pool", "last", "decoder_configs.dna_expression.pool"),
    (
        "dna_no_mean",
        "dna_expression.target_mean",
        None,
        "decoder_configs.dna_expression.target_mean",
    ),
    ("dna_no_std", "dna_expression.target_std", None, "decoder_configs.dna_expression.target_std"),
    (
        "olmo_ids",
        "crystal.atom_token_ids",
        OLMO_QUERY_IDS,
        "decoder_configs.crystal.atom_token_ids",
    ),
    ("seven_ids", "crystal.atom_token_ids", "seven", "decoder_configs.crystal.atom_token_ids"),
    ("no_ids", "crystal.atom_token_ids", None, "decoder_configs.crystal.atom_token_ids"),
    ("context_64", "crystal.context_tokens", 64, "decoder_configs.crystal.context_tokens"),
    (
        "other_digest",
        "crystal.checkpoint_sha256",
        "0" * 64,
        "decoder_configs.crystal.checkpoint_sha256",
    ),
    ("ipa_mode", "crystal.ipa_init_mode", "A", "decoder_configs.crystal.ipa_init_mode"),
    ("ipa_scale", "crystal.ipa_c_scale", 0.01, "decoder_configs.crystal.ipa_c_scale"),
    (
        "bridge_std",
        "crystal.bridge_out_proj_init_std",
        0.02,
        "decoder_configs.crystal.bridge_out_proj_init_std",
    ),
]


@pytest.mark.parametrize("identity", [U2, NEMOTRON], ids=["u2", "nemotron"])
@pytest.mark.parametrize(
    ("path", "value", "key"),
    [case[1:] for case in STRICT_REJECTIONS],
    ids=[case[0] for case in STRICT_REJECTIONS],
)
def test_backend_preset_rules_name_the_key(identity, path, value, key):
    block = _backend_block(identity)
    outputs, configs = block["output_decoders"], block["decoder_configs"]
    if path == "outputs":
        outputs, configs = value, {}
    elif path == "time_series":
        configs = {**configs, "time_series": value}
    elif value == "seven":
        configs = _with(configs, path, _query_ids(identity)[:7])
    else:
        configs = _with(configs, path, value)
    with pytest.raises(DecoderConfigError) as error:
        # The legacy defaults are passed to show they are not injected here.
        _strict(identity, configs, outputs, ts_forecast_horizon=96, ts_variates=1)
    assert error.value.key == key


def test_crystal_readout_form_on_backend_presets_needs_the_128_row_context():
    identity = _small_identity(24)
    readout = {"type": "select", "positions": "token_ids", "token_ids": _query_ids(identity)}
    with pytest.raises(DecoderConfigError) as error:
        _strict(identity, {"crystal": {"readout": readout}}, ["text", "crystal"])
    assert error.value.key == "decoder_configs.crystal.readout.context_tokens"
    plan = _strict(
        identity, {"crystal": {"readout": {**readout, "context_tokens": 128}}}, ["text", "crystal"]
    )
    assert plan.spec("crystal").resolved["source_len"] == 136


def test_identity_without_vocab_size_cannot_check_query_ids():
    broken = SimpleNamespace(backend="u2_native", hidden_size=24, vocab_size=None)
    with pytest.raises(DecoderConfigError) as error:
        _strict(broken, {"crystal": _crystal(list(range(64, 72)))}, ["text", "crystal"])
    assert error.value.key == "identity.vocab_size"


def test_condition_builder_query_ids_fill_and_must_match_the_crystal_config():
    identity = _small_identity(24)
    ids = _query_ids(identity)
    unset = _with(_crystal(ids), "atom_token_ids", None)
    plan = _strict(identity, {"crystal": unset}, ["text", "crystal"], atom_query_ids=ids)
    assert plan.spec("crystal").options["atom_token_ids"] == ids
    assert build_decoders(plan)["crystal"].readout.token_ids == tuple(ids)
    with pytest.raises(DecoderConfigError) as error:
        _strict(identity, {"crystal": _crystal(ids)}, ["text", "crystal"], atom_query_ids=ids[::-1])
    assert error.value.key == "decoder_configs.crystal.atom_token_ids"
    with pytest.raises(DecoderConfigError) as error:
        _strict(identity, {"crystal": unset}, ["text", "crystal"], atom_query_ids=[64] * 8)
    assert error.value.key == "atom_query_ids"


# ---------------------------------------------------------------- injected backends


def _backend(width: int, **overrides) -> MatterGenBackend:
    options = {"conditioning_dim": width, "context_tokens": 128, "num_atom_tokens": 8}
    options.update(overrides)
    return MatterGenBackend(**options)


def test_injected_crystal_backend_is_used_when_it_matches_the_plan():
    identity = _small_identity(24)
    plan = _strict(identity, {"crystal": _crystal(_query_ids(identity))}, ["text", "crystal"])
    backend = _backend(24)
    built = build_decoders(plan, backends={"crystal": backend})
    assert built["crystal"].backend is backend


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        ({"conditioning_dim": 40}, "backends.crystal.conditioning_dim"),
        ({"context_tokens": 64}, "backends.crystal.context_tokens"),
        ({"num_atom_tokens": 4}, "backends.crystal.num_atom_tokens"),
        ({"num_queries": 8}, "backends.crystal.num_queries"),
        ({"ipa_c_scale": 0.01}, "backends.crystal.ipa_c_scale"),
        ({"bridge_out_proj_init_std": 0.02}, "backends.crystal.bridge_out_proj_init_std"),
        ({"checkpoint_sha256": "0" * 64}, "backends.crystal.checkpoint_sha256"),
    ],
)
def test_injected_crystal_backend_must_agree_with_the_plan(overrides, key):
    identity = _small_identity(24)
    plan = _strict(identity, {"crystal": _crystal(_query_ids(identity))}, ["text", "crystal"])
    with pytest.raises(DecoderConfigError) as error:
        build_decoders(plan, backends={"crystal": _backend(24, **overrides)})
    assert error.value.key == key


def test_only_a_planned_crystal_decoder_accepts_an_injected_backend():
    identity = _small_identity(24)
    plan = _strict(identity, {"crystal": _crystal(_query_ids(identity))}, ["text", "crystal"])
    with pytest.raises(DecoderConfigError) as error:
        build_decoders(plan, backends={"crystal": nn.Linear(2, 2)})
    assert error.value.key == "backends.crystal"
    with pytest.raises(DecoderConfigError) as error:
        build_decoders(plan, backends={"time_series": _backend(24)})
    assert error.value.key == "backends.time_series"
    with pytest.raises(DecoderConfigError) as error:
        build_decoders(plan_decoders(["text"], width=24), backends={"crystal": _backend(24)})
    assert error.value.key == "backends.crystal"


def test_spec_lookup_and_plan_records_are_plain_data():
    plan = _plan_case(_omnimodal(24), 24)
    with pytest.raises(KeyError):
        plan.spec("image")
    assert dataclasses.is_dataclass(plan)
    json.dumps([spec.resolved for spec in plan.specs], default=list)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.width = 48  # type: ignore[misc]


# ---------------------------------------------------------------- Hydra presets


def _compose(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name="config", overrides=list(overrides))


@pytest.fixture
def site_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRISM_CSP_DIR", str(tmp_path / "csp"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    return tmp_path


def test_olmo_omnimodal_preset_keeps_its_original_decoder_defaults(site_env):
    tree = OmegaConf.to_container(_compose("model=prism_olmo_1b_omnimodal").model, resolve=True)
    assert tree["output_decoders"] == ["text", "time_series", "dna_expression", "crystal"]
    assert tree["decoder_configs"] == {
        "time_series": _forecast(2048),
        "dna_expression": _dna(),
        "crystal": _crystal(OLMO_QUERY_IDS, str(site_env / "csp")),
    }
    assert tree["ts_variates"] == 10


def test_olmo_omnimodal_preset_plans_at_2048_and_names_the_bridge_at_5120(site_env):
    model = _compose("model=prism_olmo_1b_omnimodal").model
    plan = plan_from_model_tree(model, width=2048)
    assert plan.names == ("text", "time_series", "dna_expression", "crystal")
    forecast = plan.spec("time_series")
    # ModelConfig's own horizon is shorter; the nested 720 must win untouched.
    assert ModelConfig.ts_forecast_horizon < 720
    assert forecast.resolved["horizon"] == 720 and forecast.injected == ()
    assert plan.spec("crystal").options["checkpoint_dir"] == str(site_env / "csp")
    with pytest.raises(DecoderConfigError) as error:
        plan_from_model_tree(model, width=5120)
    assert error.value.key == "decoder_configs.time_series.bridge.output_dim"
    # On a backend identity the OLMo query IDs collide with the vocabulary.
    with pytest.raises(DecoderConfigError) as error:
        plan_from_model_tree(model, identity=U2)
    assert error.value.key == "decoder_configs.crystal.atom_token_ids"


def test_olmo_decoder_block_on_nemotron_names_each_leftover(site_env):
    olmo = _compose("model=prism_olmo_1b_omnimodal").model
    cfg = _compose("model=nemotron_diffusion_14b")
    with open_dict(cfg.model):
        cfg.model.output_decoders = olmo.output_decoders
        cfg.model.decoder_configs = olmo.decoder_configs
    with pytest.raises(DecoderConfigError) as error:
        plan_from_model_tree(cfg.model, identity=NEMOTRON)
    assert error.value.key == "decoder_configs.time_series.bridge.output_dim"
    with open_dict(cfg.model):
        cfg.model.decoder_configs.time_series.bridge.output_dim = 5120
    with pytest.raises(DecoderConfigError) as error:
        plan_from_model_tree(cfg.model, identity=NEMOTRON)
    assert error.value.key == "decoder_configs.crystal.atom_token_ids"
    with open_dict(cfg.model):
        cfg.model.decoder_configs.crystal.atom_token_ids = _query_ids(NEMOTRON)
    plan = plan_from_model_tree(cfg.model, identity=NEMOTRON)
    assert plan.spec("time_series").resolved["head_shape"] == (21600, 5120)
    assert plan.spec("crystal").resolved["conditioning_dim"] == 5120


@pytest.mark.parametrize(
    ("preset", "identity"),
    [("u2_native", U2), ("nemotron_diffusion_14b", NEMOTRON)],
)
def test_backend_presets_compose_with_the_forecast_decoder(site_env, preset, identity):
    # The text-only preset takes ModelConfig's default output list, ["text"].
    plain = plan_from_model_tree(_compose(f"model={preset}").model, identity=identity)
    assert plain.names == ("text",) and not plain.spec("text").implicit
    model = _compose(f"model={preset}", "+decoder=time_series_direct").model
    plan = plan_from_model_tree(model, identity=identity)
    assert plan.names == ("text", "time_series")
    assert plan.spec("time_series").resolved["head_shape"] == (96 * 1 * 3, identity.hidden_size)


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        (
            [
                "+decoder=time_series_direct",
                "+model.decoder_configs.time_series.bridge.output_dim=2048",
            ],
            "decoder_configs.time_series.bridge.output_dim",
        ),
        (
            ["+decoder=time_series_direct", "+model.decoder_configs.time_series.horizon=720"],
            "decoder_configs.time_series.horizon",
        ),
        (
            ["+decoder=time_series_direct", "+model.decoder_configs.time_series.pool=last"],
            "decoder_configs.time_series.pool",
        ),
        (
            ["+decoder=time_series_direct", "+model.decoder_configs.crystal.context_tokens=128"],
            "decoder_configs.crystal",
        ),
        (
            ["+decoder=time_series_direct", "+model.decoder_loss_weights.crystal=1.0"],
            "decoder_loss_weights.crystal",
        ),
        (["+model.output_decoders=[text,forecast]"], "output_decoders[1]"),
        (["+model.output_decoders=[text,image]"], "output_decoders[1]"),
        (
            [
                "+model.output_decoders=[text,crystal]",
                "+model.decoder_configs.crystal.atom_token_ids=[131072,131073,131074,131075,131076,131077,131078,131079]",
                "+model.decoder_configs.crystal.checkpoint_sha256=" + "0" * 64,
            ],
            "decoder_configs.crystal.checkpoint_sha256",
        ),
    ],
    ids=[
        "leftover_2048",
        "flat_and_nested",
        "pool_and_readout",
        "unused_config",
        "unused_weight",
        "unregistered",
        "unsupported",
        "other_checkpoint",
    ],
)
def test_composed_nemotron_trees_name_the_rejected_key(site_env, overrides, key):
    model = _compose("model=nemotron_diffusion_14b", *overrides).model
    with pytest.raises(DecoderConfigError) as error:
        plan_from_model_tree(model, identity=NEMOTRON)
    assert error.value.key == key


def test_leftover_2048_bridge_width_passes_on_u2(site_env):
    model = _compose(
        "model=u2_native",
        "+decoder=time_series_direct",
        "+model.decoder_configs.time_series.bridge.output_dim=2048",
    ).model
    plan = plan_from_model_tree(model, identity=U2)
    assert plan.spec("time_series").resolved["bridge"]["output_dim"] == 2048


# ---------------------------------------------------------------- imports

_IMPORT_PROBE = """
import json, sys
from src.backends.execution import BackendIdentity
from src.decoders.factory import build_decoders, plan_decoders
identity = BackendIdentity(backend="u2_native", preset="<p>", model_id="<m>", revision="<r>",
    tokenizer_digest="sha256:" + "0" * 64, implementation_digest="sha256:" + "1" * 64,
    vocab_size=64, hidden_size=8, mask_token_id=60, eos_token_ids=(61,))
forecast = {"readout": {"type": "pool", "layers": "final", "pool": "last"},
    "bridge": {"type": "identity", "output_dim": 8},
    "generator": {"type": "linear_quantile", "horizon": 4, "num_vars": 2, "quantiles": [0.1, 0.5, 0.9]}}
dna = {"pool": "dna_span", "target_mean": 0.5, "target_std": 2.0}
crystal = {"atom_token_ids": list(range(64, 72)), "context_tokens": 128}
names = ["text", "time_series", "dna_expression", "crystal"]
build_decoders(plan_decoders(names, {"time_series": forecast, "dna_expression": dna, "crystal": crystal}, identity=identity))
roots = {name.split(".")[0] for name in sys.modules}
print(json.dumps({
    "heavy": sorted(roots & {"mattergen", "hydra", "omegaconf", "ase", "pymatgen", "transformers",
        "diffusers", "torch_geometric", "lightning", "pytorch_lightning", "accelerate", "safetensors"}),
    "adapters": sorted(n for n in sys.modules if n.startswith(("src.backends.u2_", "src.backends.nemotron")) or n == "src.model"),
}))
"""


def test_planning_and_building_import_no_optional_dependency():
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"heavy": [], "adapters": []}


def test_regression_and_time_series_classes_are_the_registered_ones():
    assert DECODERS["dna_expression"] is RegressionDecoder
    assert DECODERS["time_series"] is TimeSeriesDecoder
    assert DECODERS["crystal"] is CrystalDecoder
