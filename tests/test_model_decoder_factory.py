"""``UnifiedTransformer`` builds its output decoders through the decoder factory.

The legacy path (no execution backend) must rebuild PR #21's inline decoder
block exactly: the same modules in the same order, the same constructor
arguments, the same state-dict values under a fixed seed (so RNG use is
unchanged) and the same refusals. ``_PR21Decoders`` below is that block,
copied verbatim from ``src/model.py`` at 1be42ff; a twin model that builds its
decoders with it is the oracle. The backend path plans with the backend
identity (the strict preset rules) at the backend width: on plumbing backends
for ``u2_native`` and ``nemotron_diffusion`` at stand-in widths, and on the
tiny released Nemotron model when ``PRISM_NEMOTRON_CODE_DIR`` is set (a
``BLOCKED:`` skip otherwise). Every refusal is checked to happen before any
decoder module is constructed, and subprocess probes check that text-only
models import no optional scientific package.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import json
import subprocess
import sys
import textwrap
import types
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import src.model as model_module
import torch
import torch.nn as nn
from src.backends import capabilities, factory
from src.backends.capabilities import describe_backend
from src.backends.contracts import BackendDescriptor
from src.backends.execution import BackendCapabilities, BackendIdentity
from src.config import ModelConfig
from src.decoders import (
    DECODERS,
    CrystalDecoder,
    GeometryDecoder,
    GraphDecoder,
    ImageDecoder,
    LMHeadDecoder,
    RegressionDecoder,
    TimeSeriesDecoder,
)
from src.decoders.factory import DecoderConfigError, DecoderPlan
from tests.nemotron_text_fixture import fixture_codec
from tests.nemotron_tiny import code_dir_or_skip, released_code_or_skip, tiny_model

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
CONF = REPO / "src" / "conf"
SEED = 1234
SMALL_WIDTHS = (24, 40)
REAL_WIDTHS = (2048, 5120)
STAND_IN_WIDTHS = {"u2_native": 32, "nemotron_diffusion": 64}
NEMOTRON_HIDDEN = 64
NEMOTRON_OVERRIDES = (
    "model.backend_options.precision=float32",
    "model.backend_options.sampling.block_length=4",
    "model.backend_options.max_new_tokens=8",
    "model.backend_options.max_sequence_rows=64",
)
_DECODER_CLASSES = (
    LMHeadDecoder,
    RegressionDecoder,
    TimeSeriesDecoder,
    CrystalDecoder,
    ImageDecoder,
    GeometryDecoder,
    GraphDecoder,
)


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")


# ---------------------------------------------------------------- PR #21's block


class _PR21Decoders(nn.Module):
    """PR #21's inline decoder block, copied verbatim from ``src/model.py`` at 1be42ff.

    ``self`` stands in for the model: the block reads the tokenizer attributes
    and fills ``self.decoders`` and ``self.text_decoder``. Only the tokenizer
    set-up above the marker is new.
    """

    def __init__(self, config, target_dim, *, backbone_tokenizer=None, tokenizer=None):
        super().__init__()
        if backbone_tokenizer is not None:
            self.backbone_tokenizer = backbone_tokenizer
        if tokenizer is not None:
            self.tokenizer = tokenizer
        # ---- verbatim from here to the end of __init__ ----
        # fmt: off
        # === Output decoders (Phase 1) ===
        # self.decoders is the config-driven home for output decoders owned by
        # this module (currently just text; Phase 2+ adds time_series, etc.).
        # The VLA action decoder is the one legacy exception — it stays as
        # self.action_head (built in the VLA block below) because the VLA
        # trainer and existing checkpoints hard-code the `action_head.*`
        # parameter name.
        self.decoders = nn.ModuleDict()
        decoder_cfgs = config.decoder_configs or {}
        for _dec_name in config.output_decoders:
            if _dec_name == "text":
                # Parameter-less on the HF-backbone path (the LM head lives in
                # the backbone); carries the shifted-CE loss.
                self.decoders["text"] = LMHeadDecoder()
            elif _dec_name in ("action", "regression"):
                # Owned by the VLA block as self.action_head — skip here to
                # avoid double-registering parameters.
                continue
            elif _dec_name == "dna_expression":
                dna_expr_cfg = dict(decoder_cfgs.get("dna_expression", {}))
                extra = set(dna_expr_cfg) - {"output_dim", "pool", "target_mean", "target_std"}
                if extra:
                    raise ValueError(
                        f"Unknown dna_expression decoder configuration fields: {sorted(extra)}"
                    )
                output_dim = dna_expr_cfg.pop("output_dim", 1)
                if type(output_dim) is not int or output_dim != 1:
                    raise ValueError(
                        f"dna_expression decoder requires output_dim=1, got {output_dim!r}"
                    )
                dna_expr_cfg.setdefault("pool", "dna_span")
                self.decoders["dna_expression"] = RegressionDecoder(
                    input_dim=target_dim, output_dim=1, **dna_expr_cfg
                )
            elif _dec_name == "crystal":
                crystal_cfg = dict(decoder_cfgs.get("crystal", {}))
                if "atom_token_ids" not in crystal_cfg and "readout" not in crystal_cfg:
                    tok = getattr(self, "backbone_tokenizer", None) or getattr(self, "tokenizer", None)
                    if tok is not None and hasattr(tok, "get_vocab"):
                        vocab = tok.get_vocab()
                        atom_names = [f"[atoms_{i}]" for i in range(8)]
                        if all(name in vocab for name in atom_names):
                            crystal_cfg["atom_token_ids"] = [int(vocab[name]) for name in atom_names]
                self.decoders["crystal"] = CrystalDecoder(
                    d_model=target_dim, **crystal_cfg
                )
            elif _dec_name == "time_series":
                # Direct multi-horizon quantile forecaster. Reads pooled
                # backbone hidden states; defaults pull from the time-series
                # model config so a bare ["text","time_series"] works.
                ts_cfg = dict(decoder_cfgs.get("time_series", {}))
                if ts_cfg.get("generator") is not None:
                    # Keep native nesting: injecting flat defaults would mix
                    # the legacy and explicit constructor contracts.
                    if isinstance(ts_cfg["generator"], Mapping):
                        generator_cfg = dict(ts_cfg["generator"])
                        generator_cfg.setdefault("horizon", config.ts_forecast_horizon)
                        generator_cfg.setdefault("num_vars", config.ts_variates)
                        ts_cfg["generator"] = generator_cfg
                else:
                    ts_cfg.setdefault("horizon", config.ts_forecast_horizon)
                    ts_cfg.setdefault("num_vars", config.ts_variates)
                self.decoders["time_series"] = TimeSeriesDecoder(
                    d_model=target_dim, **ts_cfg
                )
            elif _dec_name == "image":
                self.decoders["image"] = ImageDecoder(
                    d_model=target_dim, **dict(decoder_cfgs.get("image", {}))
                )
            elif _dec_name == "geometry":
                # Field-regression head (inverse of GeometryEncoder/Walrus).
                # num_points/num_channels are field-specific — must be given in
                # decoder_configs["geometry"].
                geo_cfg = dict(decoder_cfgs.get("geometry", {}))
                if "num_points" not in geo_cfg or "num_channels" not in geo_cfg:
                    raise ValueError(
                        "geometry decoder requires decoder_configs['geometry'] "
                        "with 'num_points' and 'num_channels'."
                    )
                self.decoders["geometry"] = GeometryDecoder(
                    d_model=target_dim, **geo_cfg
                )
            elif _dec_name == "graph":
                # Per-node head (inverse of GraphEncoder/GraphMAE2) — node
                # feature/property prediction only, never structure generation.
                # out_dim is task-specific — must be given in
                # decoder_configs["graph"].
                graph_cfg = dict(decoder_cfgs.get("graph", {}))
                if "out_dim" not in graph_cfg:
                    raise ValueError(
                        "graph decoder requires decoder_configs['graph'] with "
                        "'out_dim' (and optionally task='regression'|'classification')."
                    )
                self.decoders["graph"] = GraphDecoder(d_model=target_dim, **graph_cfg)
            else:
                raise ValueError(
                    f"Unknown output decoder '{_dec_name}'. Known: "
                    f"{sorted(DECODERS)} (additional decoders land in Phase 2+)."
                )

        # self.text_decoder is the forward path's handle on the text decoder.
        # Always present so the non-VLA path works even if a config omits
        # "text" from output_decoders.
        if "text" not in self.decoders:
            self.decoders["text"] = LMHeadDecoder()
        self.text_decoder = self.decoders["text"]
        # fmt: on


# ---------------------------------------------------------------- stand-ins and recorders


class _TextEncoderStub(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.hidden_dim = 4


class _AtomsTokenizer:
    """Tokenizer stand-in that carries the eight ``[atoms_i]`` tokens."""

    def __init__(self, first: int = 20):
        self._vocab = {"a": 1, "b": 2}
        self._vocab.update({f"[atoms_{i}]": first + i for i in range(8)})

    def get_vocab(self):
        return dict(self._vocab)


class _PlumbingBackend:
    """Plumbing only: a conformant ``LanguageBackend`` nothing here calls."""

    def __init__(self, name, preset, width, *, hidden, vocab):
        self.identity = BackendIdentity(
            backend=name,
            preset=preset,
            model_id="fixture/decoders",
            revision="0" * 40,
            tokenizer_digest="sha256:" + "1" * 64,
            implementation_digest="sha256:" + "2" * 64,
            vocab_size=vocab,
            hidden_size=hidden,
            mask_token_id=3,
            eos_token_ids=(2,),
        )
        self.input_width = width
        self.capabilities = BackendCapabilities(describe_backend(name).capabilities)
        self.module = nn.Linear(1, 1)

    def embed_tokens(self, token_ids):
        raise AssertionError("not called")

    def compile(self, examples, *, mode, rng):
        raise AssertionError("not called")

    def training_terms(self, batch, *, rng):
        raise AssertionError("not called")

    def generate(self, prompts, options, *, rng):
        raise AssertionError("not called")

    def encode_context(self, context):
        raise AssertionError("not called")


def _record_decoders(patch, log):
    """Log every decoder constructor call: class, arguments and the RNG state on entry."""
    for cls in _DECODER_CLASSES:
        original = cls.__init__

        @functools.wraps(original)
        def init(self, *args, _cls=cls, _original=original, **kwargs):
            if type(self) is _cls:
                data = {key: value for key, value in kwargs.items() if key != "backend"}
                log.append(
                    {
                        "cls": _cls.__name__,
                        "args": args,
                        "kwargs": copy.deepcopy(data),
                        "backend": "backend" in kwargs,
                        "rng": torch.get_rng_state(),
                    }
                )
            _original(self, *args, **kwargs)

        patch.setattr(cls, "__init__", init)


def _spy(patch, *, build=None):
    """Record the model's plan_decoders / build_decoders calls; ``build`` replaces the build."""
    spy = SimpleNamespace(plans=[], builds=[])
    real_plan, real_build = model_module.plan_decoders, model_module.build_decoders
    signature = inspect.signature(real_plan)

    def plan(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        call = {"arguments": dict(bound.arguments)}
        spy.plans.append(call)
        before = torch.get_rng_state()
        call["plan"] = real_plan(*args, **kwargs)
        call["rng_used"] = not torch.equal(before, torch.get_rng_state())
        return call["plan"]

    def build_decoders(plan, **kwargs):
        spy.builds.append(plan)
        return (build or real_build)(plan, **kwargs)

    patch.setattr(model_module, "plan_decoders", plan)
    patch.setattr(model_module, "build_decoders", build_decoders)
    return spy


@dataclasses.dataclass
class _Built:
    model: object
    log: list
    rng: torch.Tensor
    spy: SimpleNamespace


def _build(monkeypatch, config, *, tokenizer=None, attr="tokenizer", oracle_width=None):
    """Construct ``UnifiedTransformer(config)`` under ``SEED`` with the text encoder stubbed.

    With ``oracle_width`` set, PR #21's block at that width replaces
    ``build_decoders`` (the twin). Raises whatever construction raises; the
    log and spy passed in ``monkeypatch``-scoped holders survive via ``_attempt``.
    """
    built = _attempt(monkeypatch, config, tokenizer=tokenizer, attr=attr, oracle_width=oracle_width)
    if isinstance(built.model, BaseException):
        raise built.model
    return built


def _attempt(monkeypatch, config, *, tokenizer=None, attr="tokenizer", oracle_width=None):
    """Like ``_build``, but returns the exception as ``model`` instead of raising it."""
    log: list[dict] = []
    with monkeypatch.context() as patch:
        patch.setattr(model_module, "TextEncoder", _TextEncoderStub)
        if tokenizer is not None:
            patch.setattr(model_module.UnifiedTransformer, attr, tokenizer, raising=False)
        pr21 = None
        if oracle_width is not None:
            given = {attr: tokenizer} if tokenizer is not None else {}

            def pr21(plan, **kwargs):
                return _PR21Decoders(config, oracle_width, **given).decoders

        spy = _spy(patch, build=pr21)
        _record_decoders(patch, log)
        torch.manual_seed(SEED)
        try:
            model = model_module.UnifiedTransformer(config)
        except Exception as error:  # noqa: BLE001 - handed to the caller
            model = error
        rng = torch.get_rng_state()
    return _Built(model, log, rng, spy)


def _strip(log):
    return [(item["cls"], item["args"], item["kwargs"], item["backend"]) for item in log]


_PLAIN = (int, float, str, bool, type(None), tuple, list, dict)


def _public(module):
    """Class and public plain attributes of every submodule (readout IDs, source_len, ...)."""
    found = {}
    for path, sub in module.named_modules():
        values = {
            key: repr(value)
            for key, value in sorted(vars(sub).items())
            if not key.startswith("_") and isinstance(value, _PLAIN)
        }
        found[path] = (type(sub), values)
    return found


def _assert_same_model(ours: _Built, oracle: _Built, *, values: bool = True):
    a, b = ours.model, oracle.model
    assert list(a.decoders) == list(b.decoders)
    for name, expected in b.decoders.items():
        actual = a.decoders[name]
        assert type(actual) is type(expected), name
        assert repr(actual) == repr(expected), name
        assert _public(actual) == _public(expected), name
        if hasattr(expected, "conditioning_contract"):
            assert repr(actual.conditioning_contract()) == repr(expected.conditioning_contract())
    assert a.text_decoder is a.decoders["text"]
    expected_state, actual_state = b.state_dict(), a.state_dict()
    assert list(actual_state) == list(expected_state)
    for key, tensor in expected_state.items():
        other = actual_state[key]
        assert (other.shape, other.dtype, other.device) == (
            tensor.shape,
            tensor.dtype,
            tensor.device,
        )
        if values:
            assert torch.equal(other, tensor), key
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    assert [n for n, _ in a.named_buffers()] == [n for n, _ in b.named_buffers()]
    assert _strip(ours.log) == _strip(oracle.log)
    for mine, theirs in zip(ours.log, oracle.log, strict=True):
        assert torch.equal(mine["rng"], theirs["rng"]), mine["cls"]  # same RNG use, call by call
    assert torch.equal(ours.rng, oracle.rng)


def _assert_one_plan(built: _Built):
    assert len(built.spy.plans) == 1 and len(built.spy.builds) == 1
    call = built.spy.plans[0]
    assert not call["rng_used"]  # planning draws no random numbers
    plan = built.model.decoder_plan
    assert isinstance(plan, DecoderPlan)
    assert built.spy.builds[0] is call["plan"] is plan
    assert not isinstance(plan, (nn.Module, torch.Tensor))
    assert not any(key.startswith("decoder_plan") for key in built.model.state_dict())
    assert plan.names == tuple(built.model.decoders)
    return call["arguments"]


def _assert_refused_before_any_decoder(built: _Built, key: str) -> DecoderConfigError:
    error = built.model
    assert isinstance(error, DecoderConfigError), repr(error)
    assert error.key == key, str(error)
    assert str(error) == f"{key}: {error.reason}"
    assert len(built.spy.plans) == 1 and built.spy.builds == []
    assert built.log == []  # no decoder module was constructed
    return error


# ---------------------------------------------------------------- legacy configurations


def _legacy_config(width, outputs, configs=None, **fields):
    return ModelConfig(
        modalities=["text"],
        d_text=4,
        d_model=width,
        num_heads=1,
        num_layers=1,
        num_experts=1,
        vocab_size=32,
        output_decoders=list(outputs),
        decoder_configs=copy.deepcopy(configs) if configs is not None else {},
        **copy.deepcopy(fields),
    )


def _forecast(width=None):
    bridge = {"type": "identity"} if width is None else {"type": "identity", "output_dim": width}
    return {
        "readout": {"type": "pool", "layers": "final", "pool": "last"},
        "bridge": bridge,
        "generator": {
            "type": "linear_quantile",
            "horizon": 6,
            "num_vars": 2,
            "quantiles": [0.1, 0.5, 0.9],
        },
    }


DNA = {"output_dim": 1, "pool": "dna_span", "target_mean": 1.25, "target_std": 0.75}


def _crystal(ids, context=128):
    return {
        "atom_token_ids": list(ids),
        "context_tokens": context,
        "checkpoint_dir": "<csp>",
        "ipa_init_mode": "C",
        "ipa_c_scale": 0.001,
        "bridge_out_proj_init_std": 0.0,
    }


GEOMETRY = {"num_points": 4, "num_channels": 3}
GRAPH = {"out_dim": 5, "task": "classification"}

LEGACY_CASES = {
    "text_only": (["text"], None, {}),
    "implicit_text": ([], None, {}),
    "ts_flat_injected": (
        ["text", "time_series"],
        {"time_series": {"pool": "mean", "quantiles": [0.25, 0.75]}},
        {"ts_forecast_horizon": 7, "ts_variates": 3},
    ),
    "ts_flat_explicit_text_last": (
        ["time_series"],
        {"time_series": {"horizon": 5, "num_vars": 2}},
        {},
    ),
    "ts_flat_model_defaults": (["text", "time_series"], None, {}),
    "ts_nested_injected": (
        ["text", "time_series"],
        {"time_series": {"generator": {"type": "linear_quantile", "quantiles": [0.2, 0.5, 0.8]}}},
        {"ts_forecast_horizon": 5, "ts_variates": 2},
    ),
    "ts_nested_full": (["text", "time_series"], {"time_series": _forecast()}, {}),
    "ts_generator_none": (
        ["text", "time_series"],
        {"time_series": {"generator": None, "horizon": 3}},
        {},
    ),
    "dna_default": (["text", "dna_expression"], None, {}),
    "dna_before_text": (
        ["dna_expression", "text"],
        {"dna_expression": {"pool": "last", "target_mean": -1.5, "target_std": 0.5}},
        {},
    ),
    "dna_full": (["text", "dna_expression"], {"dna_expression": dict(DNA)}, {}),
    "crystal_ids": (
        ["text", "crystal"],
        {"crystal": {"atom_token_ids": list(range(3, 11)), "context_tokens": 4}},
        {},
    ),
    "crystal_readout": (
        ["text", "crystal"],
        {
            "crystal": {
                "readout": {
                    "type": "select",
                    "positions": "token_ids",
                    "token_ids": [3, 4, 5],
                    "context_tokens": 2,
                }
            }
        },
        {},
    ),
    "image": (["text", "image"], None, {}),
    "geometry": (["text", "geometry"], {"geometry": dict(GEOMETRY)}, {}),
    "graph": (["text", "graph"], {"graph": dict(GRAPH)}, {}),
    "legacy_heads_and_action": (
        ["text", "image", "geometry", "graph", "action"],
        {"geometry": dict(GEOMETRY), "graph": dict(GRAPH)},
        {},
    ),
    "regression_skipped": (["text", "regression", "time_series"], None, {"ts_forecast_horizon": 4}),
    "omnimodal_core": (
        ["text", "time_series", "dna_expression", "crystal"],
        {
            "time_series": _forecast(),
            "dna_expression": dict(DNA),
            "crystal": _crystal(range(50, 58)),
        },
        {"ts_variates": 10},
    ),
    "loss_weights": (
        ["text", "time_series"],
        {"time_series": _forecast()},
        {"decoder_loss_weights": {"time_series": 0.5, "text": 1.0}},
    ),
    # PR #21 ignores configurations of outputs it does not build: the OLMo
    # reference probe narrows output_decoders and keeps the crystal config.
    "configs_for_unlisted_outputs": (
        ["text", "time_series", "dna_expression"],
        {
            "time_series": _forecast(),
            "dna_expression": dict(DNA),
            "crystal": _crystal(range(50, 58)),
            "geometry": {"not": "read"},
            "forecast": [1],
        },
        {},
    ),
    "text_only_with_a_dna_config": (["text"], {"dna_expression": dict(DNA)}, {}),
}


def _parity(monkeypatch, config, width, **tokenizer):
    ours = _build(monkeypatch, copy.deepcopy(config), **tokenizer)
    oracle = _build(monkeypatch, copy.deepcopy(config), oracle_width=width, **tokenizer)
    return ours, oracle


def _assert_legacy_call(arguments, config, *, tokenizer=None):
    assert arguments["output_decoders"] == config.output_decoders
    assert arguments["decoder_configs"] == config.decoder_configs
    assert arguments["width"] == config.d_model
    assert arguments["identity"] is None
    assert arguments["ts_forecast_horizon"] == config.ts_forecast_horizon
    assert arguments["ts_variates"] == config.ts_variates
    assert arguments["loss_weights"] == config.decoder_loss_weights
    assert arguments["tokenizer"] is tokenizer
    assert arguments["atom_query_ids"] is None


@pytest.mark.parametrize("width", SMALL_WIDTHS)
@pytest.mark.parametrize("case_name", sorted(LEGACY_CASES))
def test_legacy_model_rebuilds_pr21_decoders_exactly(monkeypatch, case_name, width):
    outputs, configs, fields = LEGACY_CASES[case_name]
    config = _legacy_config(width, outputs, configs, **fields)
    ours, oracle = _parity(monkeypatch, config, width)
    _assert_same_model(ours, oracle)
    _assert_legacy_call(_assert_one_plan(ours), config)
    skipped = tuple(name for name in config.output_decoders if name in ("action", "regression"))
    assert ours.model.decoder_plan.skipped == skipped
    assert ours.model.decoder_plan.backend is None and ours.model.decoder_plan.width == width


@pytest.mark.parametrize("width", SMALL_WIDTHS)
@pytest.mark.parametrize("attr", ["tokenizer", "backbone_tokenizer"])
def test_legacy_crystal_reads_the_tokenizer_atoms_like_pr21(monkeypatch, attr, width):
    config = _legacy_config(width, ["text", "crystal"], {"crystal": {"context_tokens": 3}})
    tokenizer = _AtomsTokenizer(first=20)
    ours, oracle = _parity(monkeypatch, config, width, tokenizer=tokenizer, attr=attr)
    _assert_same_model(ours, oracle)
    _assert_legacy_call(_assert_one_plan(ours), config, tokenizer=tokenizer)
    assert ours.model.decoders["crystal"].readout.token_ids == tuple(range(20, 28))


@pytest.mark.parametrize("width", REAL_WIDTHS)
def test_legacy_real_width_construction_matches_pr21_on_the_meta_device(monkeypatch, width):
    outputs, configs, fields = LEGACY_CASES["omnimodal_core"]
    config = _legacy_config(width, outputs, configs, **fields)
    with torch.device("meta"):
        ours, oracle = _parity(monkeypatch, config, width)
    _assert_same_model(ours, oracle, values=False)
    head = ours.model.decoders["time_series"].head
    assert (head.out_features, head.in_features) == (6 * 2 * 3, width)
    assert ours.model.decoders["dna_expression"].head[0].in_features == width
    assert ours.model.decoders["crystal"].backend.conditioning_dim == width


# ---------------------------------------------------------------- legacy refusals

_DNA_KEY = "decoder_configs.dna_expression"
_GEOMETRY_MESSAGE = (
    "geometry decoder requires decoder_configs['geometry'] with 'num_points' and 'num_channels'."
)
_GRAPH_MESSAGE = (
    "graph decoder requires decoder_configs['graph'] with 'out_dim' (and optionally "
    "task='regression'|'classification')."
)
PR21_REFUSALS = {
    "unknown_output": (
        ["text", "forecast"],
        None,
        "output_decoders[1]",
        f"Unknown output decoder 'forecast'. Known: {sorted(DECODERS)} "
        "(additional decoders land in Phase 2+).",
    ),
    "dna_extra_fields": (
        ["text", "dna_expression"],
        {"dna_expression": {"pooling": "mean", "pool": "last", "alpha": 1}},
        f"{_DNA_KEY}.pooling",
        "Unknown dna_expression decoder configuration fields: ['alpha', 'pooling']",
    ),
    "dna_output_dim_2": (
        ["text", "dna_expression"],
        {"dna_expression": {"output_dim": 2}},
        f"{_DNA_KEY}.output_dim",
        "dna_expression decoder requires output_dim=1, got 2",
    ),
    "dna_output_dim_float": (
        ["text", "dna_expression"],
        {"dna_expression": {"output_dim": 1.0}},
        f"{_DNA_KEY}.output_dim",
        "dna_expression decoder requires output_dim=1, got 1.0",
    ),
    "dna_output_dim_bool": (
        ["text", "dna_expression"],
        {"dna_expression": {"output_dim": True}},
        f"{_DNA_KEY}.output_dim",
        "dna_expression decoder requires output_dim=1, got True",
    ),
    "geometry_without_config": (
        ["text", "geometry"],
        None,
        "decoder_configs.geometry.num_points",
        _GEOMETRY_MESSAGE,
    ),
    "geometry_without_channels": (
        ["text", "geometry"],
        {"geometry": {"num_points": 4}},
        "decoder_configs.geometry.num_channels",
        _GEOMETRY_MESSAGE,
    ),
    "geometry_without_points": (
        ["text", "geometry"],
        {"geometry": {"num_channels": 3}},
        "decoder_configs.geometry.num_points",
        _GEOMETRY_MESSAGE,
    ),
    "graph_without_config": (
        ["text", "graph"],
        None,
        "decoder_configs.graph.out_dim",
        _GRAPH_MESSAGE,
    ),
    "graph_without_out_dim": (
        ["text", "graph"],
        {"graph": {"task": "regression"}},
        "decoder_configs.graph.out_dim",
        _GRAPH_MESSAGE,
    ),
}


@pytest.mark.parametrize("case_name", sorted(PR21_REFUSALS))
def test_legacy_keeps_pr21_refusals_and_wording_after_the_key(monkeypatch, case_name):
    outputs, configs, key, message = PR21_REFUSALS[case_name]
    config = _legacy_config(24, outputs, configs)
    with pytest.raises(ValueError) as pr21:
        _PR21Decoders(copy.deepcopy(config), 24)
    assert str(pr21.value) == message
    error = _assert_refused_before_any_decoder(_attempt(monkeypatch, config), key)
    assert isinstance(error, ValueError) and error.reason == message


_CRYSTAL_CONSTRUCTOR = (
    "CrystalDecoder requires atom_token_ids (e.g. [atoms_0..7] IDs) or a readout config"
)
# PR #21 refused these inside a decoder constructor; the factory refuses them by
# key before any module is built. ``reason`` is checked where the wording is kept.
CONSTRUCTOR_REFUSALS = {
    "ts_flat_horizon_null": (
        {"time_series": {"horizon": None}},
        None,
        "decoder_configs.time_series.horizon",
        None,
    ),
    "ts_unknown_field": (
        {"time_series": {"horizonn": 3}},
        None,
        "decoder_configs.time_series.horizonn",
        None,
    ),
    "ts_nested_quantiles_null": (
        {"time_series": {"generator": {"quantiles": None}}},
        None,
        "decoder_configs.time_series.generator.quantiles",
        None,
    ),
    "dna_target_std_null": (
        {"dna_expression": {"target_std": None}},
        None,
        f"{_DNA_KEY}.target_std",
        None,
    ),
    "crystal_context_null": (
        {"crystal": {"atom_token_ids": list(range(3, 11)), "context_tokens": None}},
        None,
        "decoder_configs.crystal.context_tokens",
        None,
    ),
    "crystal_without_ids_or_tokenizer": (
        {"crystal": {"context_tokens": 3}},
        None,
        "decoder_configs.crystal.atom_token_ids",
        None,
    ),
    "ts_bridge_width_disagrees": (
        {"time_series": _forecast(width=99)},
        None,
        "decoder_configs.time_series.bridge.output_dim",
        None,
    ),
    "crystal_null_ids_with_tokenizer": (
        {"crystal": {"atom_token_ids": None}},
        _AtomsTokenizer,
        "decoder_configs.crystal.atom_token_ids",
        _CRYSTAL_CONSTRUCTOR,
    ),
    "crystal_null_readout_with_tokenizer": (
        {"crystal": {"readout": None}},
        _AtomsTokenizer,
        "decoder_configs.crystal.atom_token_ids",
        _CRYSTAL_CONSTRUCTOR,
    ),
}


@pytest.mark.parametrize("case_name", sorted(CONSTRUCTOR_REFUSALS))
def test_legacy_constructor_refusals_are_named_before_any_decoder_is_built(monkeypatch, case_name):
    configs, tokenizer_class, key, reason = CONSTRUCTOR_REFUSALS[case_name]
    config = _legacy_config(24, ["text", *configs], configs)
    tokenizer = tokenizer_class() if tokenizer_class else None
    with pytest.raises((ValueError, TypeError)) as pr21:
        _PR21Decoders(copy.deepcopy(config), 24, tokenizer=tokenizer)
    error = _assert_refused_before_any_decoder(
        _attempt(monkeypatch, config, tokenizer=tokenizer), key
    )
    if reason is not None:
        assert str(pr21.value) == reason and error.reason == reason


@pytest.mark.parametrize(
    "generator", [{"horizon": 4}, {"horizon": 4, "quantiles": [0.5]}], ids=["horizon", "quantiles"]
)
def test_legacy_nested_generator_without_num_vars_and_no_ts_variates_is_refused(
    monkeypatch, generator
):
    # PR #21 set generator.num_vars = ts_variates even when that was None, so
    # its TimeSeriesDecoder refused; the flat form with ts_variates=None builds.
    configs = {"time_series": {"generator": dict(generator)}}
    config = _legacy_config(24, ["text", "time_series"], configs, ts_variates=None)
    with pytest.raises((ValueError, TypeError)):
        _PR21Decoders(copy.deepcopy(config), 24)
    error = _assert_refused_before_any_decoder(
        _attempt(monkeypatch, config), "decoder_configs.time_series.generator.num_vars"
    )
    assert "ts_variates is None" in error.reason
    # An explicit num_vars, or a model-level ts_variates, still builds like PR #21.
    for changed in (
        _legacy_config(24, ["text", "time_series"], configs, ts_variates=3),
        _legacy_config(
            24,
            ["text", "time_series"],
            {"time_series": {"generator": {**generator, "num_vars": 2}}},
            ts_variates=None,
        ),
    ):
        ours, oracle = _parity(monkeypatch, changed, 24)
        _assert_same_model(ours, oracle)
    # Flat form: PR #21 passed num_vars=None and the constructor used 1; the
    # factory omits the None. Same modules and values, so compare those only.
    flat = _legacy_config(
        24, ["text", "time_series"], {"time_series": {"horizon": 4}}, ts_variates=None
    )
    ours, oracle = _parity(monkeypatch, flat, 24)
    assert repr(ours.model.decoders) == repr(oracle.model.decoders)
    mine, theirs = ours.model.state_dict(), oracle.model.state_dict()
    assert list(mine) == list(theirs)
    assert all(torch.equal(mine[key], theirs[key]) for key in theirs)
    assert torch.equal(ours.rng, oracle.rng)


# Configurations PR #21 built that the factory now refuses on purpose.
NEW_LEGACY_REFUSALS = {
    "text_listed_twice": (["text", "text"], None, None, "output_decoders[1]"),
    "time_series_listed_twice": (
        ["text", "time_series", "time_series"],
        None,
        None,
        "output_decoders[2]",
    ),
    "text_override": (["text"], {"text": {}}, None, "decoder_configs.text"),
    "crystal_ids_disagree_with_tokenizer": (
        ["text", "crystal"],
        {"crystal": {"atom_token_ids": list(range(3, 11))}},
        _AtomsTokenizer,
        "decoder_configs.crystal.atom_token_ids",
    ),
}


@pytest.mark.parametrize("case_name", sorted(NEW_LEGACY_REFUSALS))
def test_new_legacy_refusals_name_the_key_before_any_decoder_is_built(monkeypatch, case_name):
    outputs, configs, tokenizer_class, key = NEW_LEGACY_REFUSALS[case_name]
    config = _legacy_config(24, outputs, configs)
    tokenizer = tokenizer_class() if tokenizer_class else None
    _PR21Decoders(copy.deepcopy(config), 24, tokenizer=tokenizer)  # PR #21 built it
    _assert_refused_before_any_decoder(_attempt(monkeypatch, config, tokenizer=tokenizer), key)


# ---------------------------------------------------------------- backend path (plumbing)


@pytest.fixture
def plumbing(monkeypatch):
    """Return ``install(name, width, *, hidden=None)``: a plumbing backend the factory creates."""
    created: list[_PlumbingBackend] = []

    def install(name, width, *, hidden=None, vocab=32):
        registry = dict(capabilities._BACKENDS)
        registry[name] = BackendDescriptor(name, capabilities=describe_backend(name).capabilities)
        monkeypatch.setattr(capabilities, "_BACKENDS", MappingProxyType(registry))
        options_name, adapter_name = factory.adapter_modules(name)
        options_module = types.ModuleType(options_name)
        options_module.parse_options = lambda mapping: dict(mapping)
        adapter_module = types.ModuleType(adapter_name)

        def create_backend(options, *, preset, device, dtype):
            backend = _PlumbingBackend(
                name, preset, width, hidden=width if hidden is None else hidden, vocab=vocab
            )
            created.append(backend)
            return backend

        adapter_module.create_backend = create_backend
        monkeypatch.setitem(sys.modules, options_name, options_module)
        monkeypatch.setitem(sys.modules, adapter_name, adapter_module)
        return created

    return install


def _backend_config(name, outputs, configs=None, **fields):
    return ModelConfig(
        backend=name,
        backend_options={"root": "fixture-root"},
        backend_preset=f"{name}_fixture",
        modalities=["text"],
        d_text=4,
        d_model=16,
        num_heads=1,
        num_layers=1,
        num_experts=1,
        vocab_size=32,
        output_decoders=list(outputs),
        decoder_configs=copy.deepcopy(configs) if configs is not None else {},
        **fields,
    )


def _assert_backend_call(arguments, backend, width):
    assert arguments["identity"] is backend.identity
    assert arguments["width"] == width == backend.identity.hidden_size
    assert arguments["tokenizer"] is None
    assert arguments["atom_query_ids"] is None


BACKEND_CASES = {
    "text_only": (["text"], lambda width: None),
    "text_and_nested_time_series": (
        ["text", "time_series"],
        lambda width: {"time_series": _forecast()},
    ),
    "nested_time_series_bridge_at_width": (
        ["text", "time_series"],
        lambda width: {"time_series": _forecast(width)},
    ),
    "dna_expression": (["text", "dna_expression"], lambda width: {"dna_expression": dict(DNA)}),
    "core_outputs": (
        ["text", "time_series", "dna_expression", "crystal"],
        lambda width: {
            "time_series": _forecast(width),
            "dna_expression": dict(DNA),
            "crystal": _crystal(range(32, 40)),
        },
    ),
}


@pytest.mark.parametrize("case_name", sorted(BACKEND_CASES))
@pytest.mark.parametrize("name", sorted(STAND_IN_WIDTHS))
def test_backend_model_plans_with_the_identity_at_the_backend_width(
    monkeypatch, plumbing, name, case_name
):
    width = STAND_IN_WIDTHS[name]
    created = plumbing(name, width)
    outputs, configs = BACKEND_CASES[case_name]
    config = _backend_config(name, outputs, configs(width))
    ours = _build(monkeypatch, copy.deepcopy(config))
    _assert_backend_call(_assert_one_plan(ours), created[-1], width)
    assert ours.model._execution_backend is created[-1]
    plan = ours.model.decoder_plan
    assert (plan.backend, plan.width) == (name, width)
    decoders = ours.model.decoders
    if "time_series" in decoders:
        head = decoders["time_series"].head
        assert (head.out_features, head.in_features) == (6 * 2 * 3, width)
    if "dna_expression" in decoders:
        assert decoders["dna_expression"].head[0].in_features == width
    if "crystal" in decoders:
        assert decoders["crystal"].backend.conditioning_dim == width
        assert decoders["crystal"].readout.token_ids == tuple(range(32, 40))
    # PR #21's block builds the same modules for these accepted configurations.
    oracle = _build(monkeypatch, copy.deepcopy(config), oracle_width=width)
    _assert_same_model(ours, oracle)


def _other_width(name):
    return next(width for other, width in STAND_IN_WIDTHS.items() if other != name)


BACKEND_REFUSALS = {
    "image_is_legacy_only": (["text", "image"], lambda name: None, "output_decoders[1]"),
    "action_is_not_a_backend_output": (["text", "action"], lambda name: None, "output_decoders[1]"),
    "flat_time_series": (
        ["text", "time_series"],
        lambda name: {"time_series": {"horizon": 6, "num_vars": 2}},
        "decoder_configs.time_series.horizon",
    ),
    "flat_time_series_pool": (
        ["text", "time_series"],
        lambda name: {"time_series": {"pool": "last", "generator": _forecast()["generator"]}},
        "decoder_configs.time_series.pool",
    ),
    "time_series_without_configuration": (
        ["text", "time_series"],
        lambda name: None,
        "decoder_configs.time_series.generator",
    ),
    "nested_time_series_without_horizon": (
        ["text", "time_series"],
        lambda name: {"time_series": {"generator": {"num_vars": 2}}},
        "decoder_configs.time_series.generator.horizon",
    ),
    "leftover_width_of_the_other_backend": (
        ["text", "time_series"],
        lambda name: {"time_series": _forecast(_other_width(name))},
        "decoder_configs.time_series.bridge.output_dim",
    ),
    "crystal_without_query_ids": (
        ["text", "crystal"],
        lambda name: {"crystal": {"context_tokens": 128}},
        "decoder_configs.crystal.atom_token_ids",
    ),
    "crystal_ids_inside_the_vocabulary": (
        ["text", "crystal"],
        lambda name: {"crystal": _crystal(range(8))},
        "decoder_configs.crystal.atom_token_ids",
    ),
    "dna_output_dim_2": (
        ["text", "dna_expression"],
        lambda name: {"dna_expression": {**DNA, "output_dim": 2}},
        f"{_DNA_KEY}.output_dim",
    ),
    # Unlike the legacy path, a backend preset may not carry unused configs.
    "config_for_an_unlisted_output": (
        ["text", "time_series"],
        lambda name: {"time_series": _forecast(), "crystal": _crystal(range(32, 40))},
        "decoder_configs.crystal",
    ),
}


@pytest.mark.parametrize("case_name", sorted(BACKEND_REFUSALS))
@pytest.mark.parametrize("name", sorted(STAND_IN_WIDTHS))
def test_backend_refusals_name_the_key_before_any_decoder_is_built(
    monkeypatch, plumbing, name, case_name
):
    width = STAND_IN_WIDTHS[name]
    created = plumbing(name, width)
    outputs, configs, key = BACKEND_REFUSALS[case_name]
    built = _attempt(monkeypatch, _backend_config(name, outputs, configs(name)))
    error = _assert_refused_before_any_decoder(built, key)
    _assert_backend_call(built.spy.plans[0]["arguments"], created[-1], width)
    if case_name == "image_is_legacy_only":
        assert f"not supported on the {name} backend" in error.reason
    if case_name == "leftover_width_of_the_other_backend":
        assert error.reason.startswith(
            f"is {_other_width(name)} but the decoder width D is {width}"
        )
    if case_name == "crystal_without_query_ids":
        assert "pass atom_query_ids or set atom_token_ids" in error.reason


@pytest.mark.parametrize("name", sorted(STAND_IN_WIDTHS))
def test_backend_width_that_disagrees_with_the_identity_is_refused(monkeypatch, plumbing, name):
    # The backend factory refuses an input width that is not the identity's
    # hidden size before the model reaches its decoders; the decoder factory's
    # own "width" refusal is the second line of defence.
    width = STAND_IN_WIDTHS[name]
    plumbing(name, width, hidden=width + 8)
    built = _attempt(monkeypatch, _backend_config(name, ["text"]))
    assert isinstance(built.model, TypeError), repr(built.model)
    assert "inconsistent input width" in str(built.model)
    assert built.spy.plans == [] and built.spy.builds == [] and built.log == []
    identity = _PlumbingBackend(name, "p", width, hidden=width + 8, vocab=32).identity
    with pytest.raises(DecoderConfigError) as error:
        model_module.plan_decoders(["text"], width=width, identity=identity)
    assert error.value.key == "width"
    assert error.value.reason == f"{width} disagrees with the backend hidden_size {width + 8}"


@pytest.mark.parametrize("name", sorted(STAND_IN_WIDTHS))
def test_text_only_backend_state_dict_keys_are_unchanged(monkeypatch, plumbing, name):
    width = STAND_IN_WIDTHS[name]
    plumbing(name, width)
    config = _backend_config(name, ["text"])
    ours = _build(monkeypatch, copy.deepcopy(config))
    oracle = _build(monkeypatch, copy.deepcopy(config), oracle_width=width)
    keys = list(ours.model.state_dict())
    assert keys == list(oracle.model.state_dict())
    assert "language_backend.weight" in keys
    assert not any(key.startswith(("decoders.", "decoder_plan")) for key in keys)
    _assert_same_model(ours, oracle)


# ---------------------------------------------------------------- lazy imports

_PROBE = textwrap.dedent("""\
    import importlib.abc
    import json
    import sys
    import types
    from types import MappingProxyType

    sys.path.insert(0, sys.argv[1])
    BLOCK = sys.argv[2] == "block"
    OPTIONAL = ("mattergen", "torch_geometric", "ase", "pymatgen", "torch_scatter",
                "torch_sparse", "e3nn")
    attempts = []
    report = {}


    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in OPTIONAL:
                attempts.append(name)
                raise ModuleNotFoundError(f"blocked: {name}", name=name)
            return None


    if BLOCK:
        sys.meta_path.insert(0, Blocker())


    def loaded():
        return sorted({name.split(".")[0] for name in sys.modules} & set(OPTIONAL))


    def phase(label, action):
        start, before = len(attempts), loaded()
        result = action()
        report[label] = {"attempts": attempts[start:], "new": sorted(set(loaded()) - set(before)),
                         "result": result}


    def load():
        global torch, nn, model_module, ModelConfig, DecoderConfigError
        import torch
        import torch.nn as nn
        import src.model as model_module
        from src.config import ModelConfig
        from src.decoders.factory import DecoderConfigError
        return None


    phase("import", load)
    from src.backends import capabilities, factory
    from src.backends.capabilities import describe_backend
    from src.backends.contracts import BackendDescriptor
    from src.backends.execution import BackendCapabilities, BackendIdentity


    class Stub(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.hidden_dim = 4


    model_module.TextEncoder = Stub
    SIZES = dict(modalities=["text"], d_text=4, d_model=16, num_heads=1, num_layers=1,
                 num_experts=1, vocab_size=32)


    class Backend:
        def __init__(self, preset):
            self.identity = BackendIdentity(
                backend="u2_native", preset=preset, model_id="fixture/decoders",
                revision="0" * 40, tokenizer_digest="sha256:" + "1" * 64,
                implementation_digest="sha256:" + "2" * 64, vocab_size=32, hidden_size=32,
                mask_token_id=3, eos_token_ids=(2,))
            self.input_width = 32
            self.capabilities = BackendCapabilities(describe_backend("u2_native").capabilities)
            self.module = nn.Linear(1, 1)

        def embed_tokens(self, token_ids):
            raise AssertionError("not called")

        def compile(self, examples, *, mode, rng):
            raise AssertionError("not called")

        def training_terms(self, batch, *, rng):
            raise AssertionError("not called")

        def generate(self, prompts, options, *, rng):
            raise AssertionError("not called")

        def encode_context(self, context):
            raise AssertionError("not called")


    registry = dict(capabilities._BACKENDS)
    registry["u2_native"] = BackendDescriptor(
        "u2_native", capabilities=describe_backend("u2_native").capabilities)
    capabilities._BACKENDS = MappingProxyType(registry)
    options_name, adapter_name = factory.adapter_modules("u2_native")
    options_module = types.ModuleType(options_name)
    options_module.parse_options = lambda mapping: dict(mapping)
    adapter_module = types.ModuleType(adapter_name)
    adapter_module.create_backend = lambda options, *, preset, device, dtype: Backend(preset)
    sys.modules[options_name] = options_module
    sys.modules[adapter_name] = adapter_module
    BACKEND = dict(backend="u2_native", backend_options={"root": "fixture-root"},
                   backend_preset="u2_native_fixture")


    def legacy():
        model = model_module.UnifiedTransformer(ModelConfig(output_decoders=["text"], **SIZES))
        return sorted(model.decoders)


    def backend():
        config = ModelConfig(output_decoders=["text"], **BACKEND, **SIZES)
        model = model_module.UnifiedTransformer(config)
        return [sorted(model.decoders), model.decoder_plan.backend]


    def crystal():
        config = ModelConfig(output_decoders=["text", "crystal"],
                             decoder_configs={"crystal": {"context_tokens": 128}},
                             **BACKEND, **SIZES)
        try:
            model_module.UnifiedTransformer(config)
        except DecoderConfigError as error:
            return error.key
        return None


    phase("legacy", legacy)
    phase("backend", backend)
    phase("crystal_refusal", crystal)
    report["loaded"] = loaded()
    print(json.dumps(report))
    """)


@pytest.mark.parametrize("mode", ["observe", "block"])
def test_text_only_models_import_no_optional_scientific_package(mode):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _PROBE, str(REPO), mode],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["legacy"]["result"] == ["text"]
    assert report["backend"]["result"] == [["text"], "u2_native"]
    assert report["crystal_refusal"]["result"] == "decoder_configs.crystal.atom_token_ids"
    for label in ("legacy", "backend", "crystal_refusal"):
        # Construction (and the crystal refusal) tries and loads no optional package.
        assert report[label]["attempts"] == [] and report[label]["new"] == [], (label, report)
    # Only the graph encoder's optional GATConv import runs at ``import src.model``
    # (``src/encoders/graph.py``; it predates the factory). The decoders import none.
    assert set(report["import"]["attempts"]) <= {"torch_geometric"}, report
    assert set(report["import"]["new"]) <= {"torch_geometric"}, report
    assert not {"mattergen", "ase", "pymatgen"} & set(report["loaded"]), report
    if mode == "block":
        assert report["loaded"] == []


# ---------------------------------------------------------------- tiny released Nemotron


class _NemotronAssets:
    """Stand-in for the adapter's asset loading: a seeded tiny model and the fixture codec."""

    def __init__(self, code, folder):
        self.code = code
        self.folder = folder
        self.backends = []

    def create_backend(self, options, *, preset, device=None, dtype=None):
        from src.backends import nemotron_adapter

        backend = nemotron_adapter._create_backend_from_model(
            options,
            preset=preset,
            model=tiny_model(self.code, seed=0),
            codec=fixture_codec(self.folder / f"tokenizer-{len(self.backends)}"),
            device=device,
            dtype=dtype,
        )
        self.backends.append(backend)
        return backend


@pytest.fixture
def nemotron(monkeypatch, tmp_path):
    from src.backends import nemotron_adapter

    code = released_code_or_skip()
    code_dir_or_skip()
    monkeypatch.delenv("PRISM_NEMOTRON_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("MAX_SEQ_LENGTH", raising=False)
    assets = _NemotronAssets(code, tmp_path)
    monkeypatch.setattr(nemotron_adapter, "create_backend", assets.create_backend)
    return assets


def _nemotron_config(**changes):
    """The ``nemotron_diffusion_14b`` preset as ``src/train.py`` builds it, then ``changes``."""
    from hydra import compose, initialize_config_dir
    from src.train import build_model_config

    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        cfg = compose(
            config_name="config", overrides=["model=nemotron_diffusion_14b", *NEMOTRON_OVERRIDES]
        )
    config = build_model_config(cfg)
    return dataclasses.replace(config, **changes) if changes else config


def test_tiny_nemotron_text_only_model_keeps_its_state_dict_keys(monkeypatch, nemotron):
    built = _build(monkeypatch, _nemotron_config())
    backend = nemotron.backends[-1]
    _assert_backend_call(_assert_one_plan(built), backend, NEMOTRON_HIDDEN)
    keys = [f"language_backend.{key}" for key in backend.module.state_dict()]
    assert list(built.model.state_dict()) == keys
    assert built.model.decoder_plan.names == ("text",)
    assert built.model.decoder_plan.backend == "nemotron_diffusion"
    assert [item["cls"] for item in built.log] == ["LMHeadDecoder"]


def test_tiny_nemotron_builds_text_and_nested_time_series_at_its_width(monkeypatch, nemotron):
    config = _nemotron_config(
        output_decoders=["text", "time_series"], decoder_configs={"time_series": _forecast()}
    )
    built = _build(monkeypatch, config)
    backend = nemotron.backends[-1]
    _assert_backend_call(_assert_one_plan(built), backend, NEMOTRON_HIDDEN)
    assert list(built.model.decoders) == ["text", "time_series"]
    head = built.model.decoders["time_series"].head
    assert (head.out_features, head.in_features) == (6 * 2 * 3, NEMOTRON_HIDDEN)
    decoder_keys = [
        f"decoders.time_series.{key}" for key in built.model.decoders["time_series"].state_dict()
    ]
    backend_keys = [f"language_backend.{key}" for key in backend.module.state_dict()]
    assert sorted(built.model.state_dict()) == sorted(backend_keys + decoder_keys)


NEMOTRON_REFUSALS = {
    "image": (["text", "image"], None, "output_decoders[1]"),
    "flat_time_series": (
        ["text", "time_series"],
        {"time_series": {"horizon": 6, "num_vars": 2}},
        "decoder_configs.time_series.horizon",
    ),
    "leftover_u2_width": (
        ["text", "time_series"],
        {"time_series": _forecast(STAND_IN_WIDTHS["u2_native"])},
        "decoder_configs.time_series.bridge.output_dim",
    ),
    "crystal_without_query_ids": (
        ["text", "crystal"],
        {"crystal": {"context_tokens": 128}},
        "decoder_configs.crystal.atom_token_ids",
    ),
}


@pytest.mark.parametrize("case_name", sorted(NEMOTRON_REFUSALS))
def test_tiny_nemotron_refusals_name_the_key_before_any_decoder_is_built(
    monkeypatch, nemotron, case_name
):
    outputs, configs, key = NEMOTRON_REFUSALS[case_name]
    config = _nemotron_config(output_decoders=outputs, decoder_configs=configs or {})
    built = _attempt(monkeypatch, config)
    _assert_refused_before_any_decoder(built, key)
    _assert_backend_call(built.spy.plans[0]["arguments"], nemotron.backends[-1], NEMOTRON_HIDDEN)
