"""Width-aware construction of PRISM output decoders.

``UnifiedTransformer`` registers its output decoders in ``self.decoders``. This
module splits that registration into two steps so one set of rules serves the
existing OLMo route and the diffusion backends:

* :func:`plan_decoders` (or :func:`plan_from_model_tree` for a resolved Hydra
  ``model`` node) validates the configured outputs against the destination
  width ``D`` and returns a :class:`DecoderPlan`, a plain-data record of what
  will be built. Planning constructs no modules and imports no optional
  dependency.
* :func:`build_decoders` turns a plan into the ``nn.ModuleDict`` in plan order,
  appending the parameter-free text decoder last when it was not configured,
  as ``UnifiedTransformer`` does.

``D`` comes from the selected backend identity's ``hidden_size`` or from an
explicit ``width``; the factory has no default width.

There are two validation levels. Without a backend identity (the legacy path)
the plan builds exactly what ``UnifiedTransformer``'s decoder block builds,
including its injection of the model-level time-series defaults, and only adds
checks for mistakes that block would accept silently or report without naming
the key: unregistered or repeated outputs, unused overrides, options given in
both flat and nested form, and widths that disagree with ``D``. With a backend
identity (the diffusion backends) the plan also enforces the matched-experiment
contract: only the text, ``time_series``, ``dna_expression`` and ``crystal``
outputs; nested time-series options with no injected legacy defaults and a
pooled last-row readout; ``dna_span`` pooling with configured training-split
statistics; eight distinct crystal query IDs outside the backend vocabulary; the
128-row crystal context; the pinned MatterGen checkpoint digest; and the pinned
bridge settings.

Every rejection raises :class:`DecoderConfigError`, whose message starts with the
dotted configuration key it rejects.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

    from ..backends.execution import BackendIdentity

#: Outputs the factory constructs on every path.
CORE_DECODERS: tuple[str, ...] = ("text", "time_series", "dna_expression", "crystal")
#: Outputs registered by the VLA block as ``action_head``; the decoder block skips them.
EXTERNAL_DECODERS: tuple[str, ...] = ("action", "regression")
#: Outputs passed through unchanged, on the legacy path only.
LEGACY_DECODERS: tuple[str, ...] = ("image", "geometry", "graph")

#: Ordered ``[atoms_0]`` .. ``[atoms_7]`` readout queries of the crystal route.
CRYSTAL_QUERY_COUNT = 8
#: Valid states gathered before the first crystal query on backend presets.
CRYSTAL_CONTEXT_TOKENS = 128
#: Crystal decoder settings fixed for the matched experiment on backend presets.
CRYSTAL_LOCKED_SETTINGS: Mapping[str, Any] = {
    "ipa_init_mode": "C",
    "ipa_c_scale": 0.001,
    "bridge_out_proj_init_std": 0.0,
}

_TS_FLAT_GENERATOR = ("horizon", "num_vars", "quantiles")
_TS_FIELDS = frozenset({*_TS_FLAT_GENERATOR, "pool", "readout", "bridge", "generator"})
_TS_READOUT_FIELDS = frozenset({"type", "layers", "pool"})
_TS_BRIDGE_FIELDS = frozenset({"type", "output_dim"})
_TS_GENERATOR_FIELDS = frozenset({"type", *_TS_FLAT_GENERATOR})
_DNA_FIELDS = frozenset({"output_dim", "pool", "target_mean", "target_std"})
_DNA_POOLS = (None, "last", "mean", "dna_span")
_CRYSTAL_FIELDS = frozenset(
    {
        "atom_token_ids",
        "context_tokens",
        "checkpoint_dir",
        "checkpoint_sha256",
        "ipa_init_mode",
        "ipa_c_scale",
        "bridge_out_proj_init_std",
        "readout",
    }
)
_CRYSTAL_READOUT_FIELDS = frozenset({"type", "layers", "positions", "token_ids", "context_tokens"})
# MatterGenBackend constructor arguments that CrystalDecoder leaves at their defaults.
_BRIDGE_DEFAULTS = ("hidden_dim", "num_queries", "bridge_depth", "bridge_heads")


class DecoderConfigError(ValueError):
    """A decoder configuration the factory rejects.

    Attributes:
        key: dotted configuration key that caused the rejection, for example
            ``decoder_configs.time_series.bridge.output_dim``.
        reason: explanation without the key.
    """

    def __init__(self, key: str, reason: str) -> None:
        super().__init__(f"{key}: {reason}")
        self.key = key
        self.reason = reason


@dataclass(frozen=True)
class DecoderSpec:
    """One decoder a plan constructs.

    Attributes:
        name: output name and ``self.decoders`` key.
        options: constructor keyword arguments other than the width, as the
            legacy decoder block passes them.
        resolved: facts the plan resolved for budgets, manifests and tests,
            such as the forecast head shape or the crystal source length.
        injected: option keys filled from model-level defaults instead of the
            decoder configuration (legacy time-series path only).
        implicit: True for the text decoder appended because it was not
            configured.
    """

    name: str
    options: dict[str, Any] = field(default_factory=dict)
    resolved: dict[str, Any] = field(default_factory=dict)
    injected: tuple[str, ...] = ()
    implicit: bool = False


@dataclass(frozen=True)
class DecoderPlan:
    """A validated decoder construction plan.

    Attributes:
        width: destination width ``D`` every decoder reads.
        backend: backend name from the identity, or None on the legacy path.
        specs: decoders in construction order: the configured order, then the
            implicit text decoder when text was not configured.
        skipped: configured outputs another block owns (``action`` and
            ``regression``), in configured order.
    """

    width: int
    backend: str | None
    specs: tuple[DecoderSpec, ...]
    skipped: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """Decoder names in construction order."""
        return tuple(spec.name for spec in self.specs)

    def spec(self, name: str) -> DecoderSpec:
        """Return the spec of decoder ``name``.

        Args:
            name: a decoder name in this plan.

        Returns:
            The matching ``DecoderSpec``.

        Raises:
            KeyError: if the plan does not build ``name``.
        """
        for spec in self.specs:
            if spec.name == name:
                return spec
        raise KeyError(name)


def _plain(value: Any) -> Any:
    """Return ``value`` as plain dicts and lists, resolving OmegaConf nodes."""
    if type(value).__module__.startswith("omegaconf"):
        from omegaconf import OmegaConf

        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _is_int(value: Any, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _mapping(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DecoderConfigError(key, f"must be a mapping, got {type(value).__name__}")
    return dict(value)


def _check_fields(config: Mapping[str, Any], allowed: frozenset[str], key: str) -> None:
    for name in config:
        if name not in allowed:
            raise DecoderConfigError(
                f"{key}.{name}", f"is not an option of this decoder; allowed: {sorted(allowed)}"
            )


def _resolve_width(width: Any, identity: Any) -> int:
    hidden = None
    if identity is not None:
        hidden = getattr(identity, "hidden_size", None)
        if not _is_int(hidden, 1):
            raise DecoderConfigError(
                "identity.hidden_size", f"must be a positive integer, got {hidden!r}"
            )
    if width is not None and not _is_int(width, 1):
        raise DecoderConfigError("width", f"must be a positive integer, got {width!r}")
    if hidden is not None and width is not None and width != hidden:
        raise DecoderConfigError(
            "width", f"{width} disagrees with the backend hidden_size {hidden}"
        )
    resolved = hidden if hidden is not None else width
    if resolved is None:
        raise DecoderConfigError(
            "width", "pass the backend identity or an explicit width; there is no default width"
        )
    return int(resolved)


def _token_ids(value: Any, key: str) -> list[int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not value
        or any(not _is_int(item, 0) for item in value)
        or len(set(value)) != len(value)
    ):
        raise DecoderConfigError(key, "must be a nonempty list of distinct nonnegative integers")
    return list(value)


def _plan_time_series(
    config: dict[str, Any],
    width: int,
    *,
    strict: bool,
    horizon_default: Any,
    variates_default: Any,
) -> DecoderSpec:
    from .time_series import DEFAULT_QUANTILES

    key = "decoder_configs.time_series"
    _check_fields(config, _TS_FIELDS, key)
    options = dict(config)
    generator = options.get("generator")
    flat = [name for name in _TS_FLAT_GENERATOR if options.get(name) is not None]
    if generator is not None:
        generator = _mapping(generator, f"{key}.generator")
        _check_fields(generator, _TS_GENERATOR_FIELDS, f"{key}.generator")
        if flat:
            raise DecoderConfigError(
                f"{key}.{flat[0]}",
                f"duplicates the nested generator option; set generator.{flat[0]} only",
            )
        if generator.get("type", "linear_quantile") != "linear_quantile":
            raise DecoderConfigError(
                f"{key}.generator.type", "only 'linear_quantile' is implemented"
            )
    elif strict:
        if flat:
            raise DecoderConfigError(
                f"{key}.{flat[0]}",
                f"is the legacy flat form; backend presets set generator.{flat[0]}",
            )
        raise DecoderConfigError(
            f"{key}.generator", "backend presets must use the nested generator configuration"
        )
    if options.get("pool") is not None:
        if options.get("readout") is not None:
            raise DecoderConfigError(
                f"{key}.pool", "duplicates readout.pool; set readout.pool only"
            )
        if strict:
            raise DecoderConfigError(
                f"{key}.pool", "is the legacy flat form; backend presets set readout.pool"
            )

    injected: list[str] = []
    if generator is not None:
        if not strict:
            for name, default in (("horizon", horizon_default), ("num_vars", variates_default)):
                if name not in generator and default is not None:
                    generator[name] = default
                    injected.append(f"generator.{name}")
            if "num_vars" not in generator and variates_default is None:
                # PR #21 set generator.num_vars to ts_variates even when it was
                # None, so its constructor refused; keep that refusal.
                raise DecoderConfigError(
                    f"{key}.generator.num_vars",
                    "is not set and ts_variates is None; PR #21 refuses a nested "
                    "generator without num_vars",
                )
        else:
            for name in ("horizon", "num_vars"):
                if name not in generator:
                    raise DecoderConfigError(
                        f"{key}.generator.{name}",
                        "must be set explicitly; backend presets get no model-level "
                        "time-series defaults",
                    )
        options["generator"] = generator
        values = {name: value for name, value in generator.items() if name != "type"}
        prefix = f"{key}.generator"
    else:
        for name, default in (("horizon", horizon_default), ("num_vars", variates_default)):
            if name not in options and default is not None:
                options[name] = default
                injected.append(name)
        values = {
            name: options[name] for name in _TS_FLAT_GENERATOR if options.get(name) is not None
        }
        prefix = key

    horizon = values.get("horizon")
    num_vars = values.get("num_vars", 1)
    quantiles = values.get("quantiles", DEFAULT_QUANTILES)
    if not _is_int(horizon, 1):
        raise DecoderConfigError(
            f"{prefix}.horizon", f"must be a positive integer, got {horizon!r}"
        )
    if not _is_int(num_vars, 1):
        raise DecoderConfigError(
            f"{prefix}.num_vars", f"must be a positive integer, got {num_vars!r}"
        )
    if (
        not isinstance(quantiles, Sequence)
        or isinstance(quantiles, (str, bytes))
        or not quantiles
        or any(not _is_number(q) or not 0.0 < q < 1.0 for q in quantiles)
    ):
        raise DecoderConfigError(
            f"{prefix}.quantiles", f"must be a nonempty list of levels in (0, 1), got {quantiles!r}"
        )

    readout = options.get("readout")
    if readout is not None:
        readout = _mapping(readout, f"{key}.readout")
        _check_fields(readout, _TS_READOUT_FIELDS, f"{key}.readout")
    pool = options.get("pool") or "last"
    merged = {"type": "pool", "layers": "final", "pool": pool, **(readout or {})}
    if merged["type"] != "pool":
        raise DecoderConfigError(f"{key}.readout.type", "the time-series decoder needs 'pool'")
    if merged["layers"] != "final":
        raise DecoderConfigError(f"{key}.readout.layers", "only 'final' is implemented")
    if merged["pool"] not in ("last", "mean"):
        raise DecoderConfigError(
            f"{key}.readout.pool", f"must be 'last' or 'mean', got {merged['pool']!r}"
        )
    if strict and merged["pool"] != "last":
        raise DecoderConfigError(
            f"{key}.readout.pool", "backend presets read the last valid row ('last')"
        )

    bridge = options.get("bridge")
    if bridge is not None:
        bridge = _mapping(bridge, f"{key}.bridge")
        _check_fields(bridge, _TS_BRIDGE_FIELDS, f"{key}.bridge")
        if bridge.get("type", "identity") != "identity":
            raise DecoderConfigError(f"{key}.bridge.type", "only 'identity' is implemented")
        if "output_dim" in bridge:
            output_dim = bridge["output_dim"]
            if not _is_int(output_dim, 1):
                raise DecoderConfigError(
                    f"{key}.bridge.output_dim", f"must be a positive integer, got {output_dim!r}"
                )
            if output_dim != width:
                raise DecoderConfigError(
                    f"{key}.bridge.output_dim",
                    f"is {output_dim} but the decoder width D is {width}; a fixed bridge width "
                    "must resolve to the backend hidden size",
                )

    levels = tuple(float(q) for q in quantiles)
    resolved = {
        "horizon": horizon,
        "num_vars": num_vars,
        "quantiles": levels,
        "pool": merged["pool"],
        "bridge": {"type": "identity", "input_dim": width, "output_dim": width},
        "head_shape": (horizon * num_vars * len(levels), width),
    }
    return DecoderSpec("time_series", options, resolved, tuple(injected))


def _plan_dna_expression(config: dict[str, Any], width: int, *, strict: bool) -> DecoderSpec:
    key = "decoder_configs.dna_expression"
    extra = [name for name in config if name not in _DNA_FIELDS]
    if extra and not strict:  # PR #21's wording for the legacy decoder block
        raise DecoderConfigError(
            f"{key}.{extra[0]}",
            f"Unknown dna_expression decoder configuration fields: {sorted(extra)}",
        )
    _check_fields(config, _DNA_FIELDS, key)
    options = dict(config)
    output_dim = options.pop("output_dim", 1)
    if type(output_dim) is not int or output_dim != 1:
        raise DecoderConfigError(
            f"{key}.output_dim",
            f"must be integer 1, got {output_dim!r}"
            if strict
            else f"dna_expression decoder requires output_dim=1, got {output_dim!r}",
        )
    options.setdefault("pool", "dna_span")
    if options["pool"] not in _DNA_POOLS:
        raise DecoderConfigError(
            f"{key}.pool", f"must be one of {_DNA_POOLS}, got {options['pool']!r}"
        )
    if strict and options["pool"] != "dna_span":
        raise DecoderConfigError(
            f"{key}.pool", "backend presets pool the DNA spans ('dna_span'); no fallback"
        )
    for name in ("target_mean", "target_std"):
        if name not in options:
            if strict:
                raise DecoderConfigError(
                    f"{key}.{name}", "backend presets must configure the training-split statistic"
                )
            continue
        value = options[name]
        if not _is_number(value) or (name == "target_std" and value <= 0):
            raise DecoderConfigError(
                f"{key}.{name}",
                f"must be a finite{' positive' if name == 'target_std' else ''} number, "
                f"got {value!r}",
            )
    resolved = {
        "output_dim": 1,
        "pool": options["pool"],
        "target_mean": float(options.get("target_mean", 0.0)),
        "target_std": float(options.get("target_std", 1.0)),
    }
    return DecoderSpec("dna_expression", options, resolved)


def _tokenizer_atom_ids(tokenizer: Any) -> list[int] | None:
    """Return the ``[atoms_i]`` IDs when ``tokenizer`` has all of them (legacy rule)."""
    if tokenizer is None or not hasattr(tokenizer, "get_vocab"):
        return None
    vocab = tokenizer.get_vocab()
    names = [f"[atoms_{i}]" for i in range(CRYSTAL_QUERY_COUNT)]
    if not all(name in vocab for name in names):
        return None
    return [int(vocab[name]) for name in names]


def _plan_crystal(
    config: dict[str, Any],
    width: int,
    *,
    identity: Any,
    tokenizer: Any,
    atom_query_ids: Sequence[int] | None,
) -> DecoderSpec:
    from .crystal import CrystalDecoder
    from .mattergen_backend import DEFAULT_CHECKPOINT_SHA256, MatterGenBackend

    key = "decoder_configs.crystal"
    strict = identity is not None
    decoder_defaults = inspect.signature(CrystalDecoder.__init__).parameters
    _check_fields(config, _CRYSTAL_FIELDS, key)
    options = dict(config)
    readout = options.get("readout")
    if readout is not None:
        for name in ("atom_token_ids", "context_tokens"):
            if name in options:
                inner = "token_ids" if name == "atom_token_ids" else name
                raise DecoderConfigError(
                    f"{key}.{name}", f"duplicates readout.{inner}; set it inside readout only"
                )
        readout = _mapping(readout, f"{key}.readout")
        _check_fields(readout, _CRYSTAL_READOUT_FIELDS, f"{key}.readout")
        if readout.get("type", "select") != "select":
            raise DecoderConfigError(f"{key}.readout.type", "the crystal readout selects tokens")
        if readout.get("layers", "final") != "final":
            raise DecoderConfigError(f"{key}.readout.layers", "only 'final' is implemented")
        if readout.get("positions", "all_valid") != "token_ids":
            raise DecoderConfigError(
                f"{key}.readout.positions", "the crystal readout selects 'token_ids'"
            )
        ids_key = f"{key}.readout.token_ids"
        ids = _token_ids(readout.get("token_ids"), ids_key)
        context_key = f"{key}.readout.context_tokens"
        context = readout.get("context_tokens", 0)
    else:
        ids_key = f"{key}.atom_token_ids"
        context_key = f"{key}.context_tokens"
        context = options.get("context_tokens", decoder_defaults["context_tokens"].default)
        configured = options.get("atom_token_ids")
        if configured is not None:
            ids = _token_ids(configured, ids_key)
        elif strict:
            if atom_query_ids is None:
                raise DecoderConfigError(
                    ids_key,
                    "backend presets need collision-free query IDs outside the backend "
                    "vocabulary; pass atom_query_ids or set atom_token_ids",
                )
            ids = _token_ids(list(atom_query_ids), "atom_query_ids")
            options["atom_token_ids"] = list(ids)
        else:
            if "atom_token_ids" in options or "readout" in options:
                # PR #21 reads the tokenizer only when neither key is set; a null
                # value keeps its constructor's refusal.
                raise DecoderConfigError(
                    ids_key,
                    "CrystalDecoder requires atom_token_ids (e.g. [atoms_0..7] IDs) or a "
                    "readout config",
                )
            fallback = _tokenizer_atom_ids(tokenizer)
            if fallback is None:
                raise DecoderConfigError(
                    ids_key,
                    "is required: no readout, no atom_token_ids and no [atoms_i] tokens in "
                    "the tokenizer",
                )
            ids = fallback
            options["atom_token_ids"] = list(ids)
    if not _is_int(context, 0):
        raise DecoderConfigError(context_key, f"must be a nonnegative integer, got {context!r}")
    if atom_query_ids is not None and list(atom_query_ids) != ids:
        raise DecoderConfigError(
            ids_key,
            f"{ids} disagrees with the condition builder's query IDs {list(atom_query_ids)}",
        )

    if strict:
        vocab_size = getattr(identity, "vocab_size", None)
        # The isinstance test only narrows the type for mypy; _is_int decides.
        if not isinstance(vocab_size, int) or not _is_int(vocab_size, 1):
            raise DecoderConfigError(
                "identity.vocab_size", f"must be a positive integer, got {vocab_size!r}"
            )
        if len(ids) != CRYSTAL_QUERY_COUNT:
            raise DecoderConfigError(
                ids_key, f"needs {CRYSTAL_QUERY_COUNT} ordered query IDs, got {len(ids)}"
            )
        inside = [token for token in ids if token < vocab_size]
        if inside:
            raise DecoderConfigError(
                ids_key,
                f"{inside} collide with the backend vocabulary (size {vocab_size}); query IDs "
                "are metadata IDs outside it",
            )
        if context != CRYSTAL_CONTEXT_TOKENS:
            raise DecoderConfigError(
                context_key, f"backend presets gather {CRYSTAL_CONTEXT_TOKENS} rows, got {context}"
            )
        digest = options.get("checkpoint_sha256")
        if digest is not None and digest != DEFAULT_CHECKPOINT_SHA256:
            raise DecoderConfigError(
                f"{key}.checkpoint_sha256", "does not match the pinned MatterGen CSP checkpoint"
            )
        for name, pinned in CRYSTAL_LOCKED_SETTINGS.items():
            if name in options and options[name] != pinned:
                raise DecoderConfigError(
                    f"{key}.{name}", f"is fixed at {pinned!r} for the matched experiment"
                )
    else:
        fallback = _tokenizer_atom_ids(tokenizer)
        if fallback is not None and readout is None and ids != fallback:
            raise DecoderConfigError(
                ids_key, f"{ids} do not match the tokenizer's [atoms_i] IDs {fallback}"
            )

    backend_defaults = inspect.signature(MatterGenBackend.__init__).parameters
    digest = options.get("checkpoint_sha256")
    resolved: dict[str, Any] = {
        "token_ids": tuple(ids),
        "context_tokens": context,
        "source_len": context + len(ids),
        "conditioning_dim": width,
        "checkpoint_sha256": DEFAULT_CHECKPOINT_SHA256 if digest is None else digest,
        **{name: backend_defaults[name].default for name in _BRIDGE_DEFAULTS},
    }
    for name in CRYSTAL_LOCKED_SETTINGS:
        resolved[name] = options.get(name, decoder_defaults[name].default)
    return DecoderSpec("crystal", options, resolved)


def plan_decoders(
    output_decoders: Sequence[str],
    decoder_configs: Mapping[str, Any] | None = None,
    *,
    width: int | None = None,
    identity: BackendIdentity | None = None,
    ts_forecast_horizon: int | None = None,
    ts_variates: int | None = None,
    loss_weights: Mapping[str, Any] | None = None,
    tokenizer: Any = None,
    atom_query_ids: Sequence[int] | None = None,
) -> DecoderPlan:
    """Validate a decoder configuration and plan its construction at width ``D``.

    Args:
        output_decoders: configured output names (``ModelConfig.output_decoders``).
        decoder_configs: per-decoder options (``ModelConfig.decoder_configs``).
            OmegaConf nodes are resolved first.
        width: explicit destination width. Must agree with ``identity`` when
            both are given.
        identity: the selected backend's identity. Its ``hidden_size`` gives
            ``D`` and its presence selects the strict backend-preset rules.
        ts_forecast_horizon: model-level time-series horizon the legacy path
            injects when the time-series options omit it.
        ts_variates: model-level variate count the legacy path injects.
        loss_weights: per-decoder loss weights; every key must be configured.
        tokenizer: legacy-path tokenizer whose ``[atoms_i]`` tokens supply the
            crystal query IDs when none are configured.
        atom_query_ids: crystal query IDs chosen by the condition builder;
            used on the backend path when the configuration has none, and
            otherwise required to match the configured IDs.

    Returns:
        The validated ``DecoderPlan``.

    Raises:
        DecoderConfigError: naming the first rejected key.
    """
    from . import DECODERS

    width_d = _resolve_width(width, identity)
    strict = identity is not None
    backend = str(getattr(identity, "backend", "backend")) if strict else None
    names = _plain(output_decoders)
    configs = _plain(decoder_configs) if decoder_configs is not None else {}
    weights = _plain(loss_weights) if loss_weights is not None else {}
    if not isinstance(names, list):
        raise DecoderConfigError("output_decoders", "must be a list of decoder names")
    configs = _mapping(configs, "decoder_configs")
    weights = _mapping(weights, "decoder_loss_weights")

    supported = CORE_DECODERS if strict else CORE_DECODERS + EXTERNAL_DECODERS + LEGACY_DECODERS
    seen: set[str] = set()
    for index, name in enumerate(names):
        item = f"output_decoders[{index}]"
        if not isinstance(name, str):
            raise DecoderConfigError(item, f"must be a decoder name, got {name!r}")
        if name not in DECODERS:
            if not strict:  # PR #21's wording for the legacy decoder block
                raise DecoderConfigError(
                    item,
                    f"Unknown output decoder '{name}'. Known: {sorted(DECODERS)} "
                    "(additional decoders land in Phase 2+).",
                )
            raise DecoderConfigError(
                item, f"{name!r} is not a registered output; registered: {sorted(DECODERS)}"
            )
        if name not in supported:
            raise DecoderConfigError(
                item,
                f"{name!r} is not supported on the {backend} backend; supported: "
                f"{list(CORE_DECODERS)}",
            )
        if name in seen:
            raise DecoderConfigError(item, f"{name!r} is listed twice; each decoder is built once")
        seen.add(name)

    for name in configs:
        if name not in seen:
            if not strict:
                # PR #21 ignores configurations of outputs it does not build
                # (presets narrow output_decoders and keep the full configs).
                continue
            raise DecoderConfigError(
                f"decoder_configs.{name}", "configures an output that is not in output_decoders"
            )
        if name == "text" or name in EXTERNAL_DECODERS:
            raise DecoderConfigError(
                f"decoder_configs.{name}", "this output reads no decoder configuration"
            )
    for name, weight in weights.items():
        if name not in seen:
            raise DecoderConfigError(
                f"decoder_loss_weights.{name}", "weights an output that is not in output_decoders"
            )
        if not _is_number(weight) or weight < 0:
            raise DecoderConfigError(
                f"decoder_loss_weights.{name}", f"must be finite and nonnegative, got {weight!r}"
            )

    specs: list[DecoderSpec] = []
    skipped: list[str] = []
    for name in names:
        config = _mapping(configs.get(name, {}), f"decoder_configs.{name}")
        if name == "text":
            specs.append(DecoderSpec("text"))
        elif name in EXTERNAL_DECODERS:
            skipped.append(name)
        elif name == "time_series":
            specs.append(
                _plan_time_series(
                    config,
                    width_d,
                    strict=strict,
                    horizon_default=ts_forecast_horizon,
                    variates_default=ts_variates,
                )
            )
        elif name == "dna_expression":
            specs.append(_plan_dna_expression(config, width_d, strict=strict))
        elif name == "crystal":
            specs.append(
                _plan_crystal(
                    config,
                    width_d,
                    identity=identity,
                    tokenizer=tokenizer,
                    atom_query_ids=atom_query_ids,
                )
            )
        elif name == "geometry":  # legacy path only; PR #21's wording
            for required in ("num_points", "num_channels"):
                if required not in config:
                    raise DecoderConfigError(
                        f"decoder_configs.geometry.{required}",
                        "geometry decoder requires decoder_configs['geometry'] "
                        "with 'num_points' and 'num_channels'.",
                    )
            specs.append(DecoderSpec(name, config))
        elif name == "graph":  # legacy path only; PR #21's wording
            if "out_dim" not in config:
                raise DecoderConfigError(
                    "decoder_configs.graph.out_dim",
                    "graph decoder requires decoder_configs['graph'] with "
                    "'out_dim' (and optionally task='regression'|'classification').",
                )
            specs.append(DecoderSpec(name, config))
        else:  # image: passed through unchanged
            specs.append(DecoderSpec(name, config))
    if "text" not in seen:
        specs.append(DecoderSpec("text", implicit=True))
    return DecoderPlan(width_d, backend, tuple(specs), tuple(skipped))


def _model_config_defaults() -> dict[str, Any]:
    """Return ``ModelConfig``'s defaults for the decoder-related fields."""
    from ..config import ModelConfig

    defaults: dict[str, Any] = {}
    for item in dataclasses.fields(ModelConfig):
        if item.name in ("output_decoders", "ts_forecast_horizon", "ts_variates"):
            if item.default_factory is not dataclasses.MISSING:
                defaults[item.name] = item.default_factory()
            else:
                defaults[item.name] = item.default
    return defaults


def plan_from_model_tree(
    tree: Any,
    *,
    width: int | None = None,
    identity: BackendIdentity | None = None,
    tokenizer: Any = None,
    atom_query_ids: Sequence[int] | None = None,
) -> DecoderPlan:
    """Plan the decoders of a resolved Hydra ``model`` node.

    Missing keys take ``ModelConfig``'s defaults, as ``build_model_config`` does.

    Args:
        tree: the ``cfg.model`` node or an equivalent mapping.
        width: explicit destination width.
        identity: the selected backend's identity.
        tokenizer: legacy-path tokenizer for the crystal ``[atoms_i]`` fallback.
        atom_query_ids: crystal query IDs chosen by the condition builder.

    Returns:
        The validated ``DecoderPlan``.

    Raises:
        DecoderConfigError: naming the first rejected key.
    """
    node = _mapping(_plain(tree), "model")
    defaults = _model_config_defaults()
    return plan_decoders(
        node.get("output_decoders", defaults["output_decoders"]),
        node.get("decoder_configs") or {},
        width=width,
        identity=identity,
        ts_forecast_horizon=node.get("ts_forecast_horizon", defaults["ts_forecast_horizon"]),
        ts_variates=node.get("ts_variates", defaults["ts_variates"]),
        loss_weights=node.get("decoder_loss_weights") or {},
        tokenizer=tokenizer,
        atom_query_ids=atom_query_ids,
    )


def _check_injected_backend(spec: DecoderSpec, backend: Any) -> None:
    from .mattergen_backend import MatterGenBackend

    if not isinstance(backend, MatterGenBackend):
        raise DecoderConfigError(
            "backends.crystal",
            "must be a MatterGenBackend; inject a module through "
            "MatterGenBackend(diffusion_module=...)",
        )
    resolved = spec.resolved
    expected = {
        "conditioning_dim": resolved["conditioning_dim"],
        "context_tokens": resolved["context_tokens"],
        "num_atom_tokens": len(resolved["token_ids"]),
        "source_len": resolved["source_len"],
        "checkpoint_sha256": resolved["checkpoint_sha256"],
        **{name: resolved[name] for name in (*_BRIDGE_DEFAULTS, *CRYSTAL_LOCKED_SETTINGS)},
    }
    for name, value in expected.items():
        actual = getattr(backend, name)
        if actual != value:
            raise DecoderConfigError(
                f"backends.crystal.{name}", f"is {actual!r} but the plan resolves {value!r}"
            )


def _construct(spec: DecoderSpec, width: int, backend: Any) -> nn.Module:
    options = copy.deepcopy(spec.options)
    if spec.name == "text":
        from .lm_head import LMHeadDecoder

        return LMHeadDecoder()
    if spec.name == "time_series":
        from .time_series import TimeSeriesDecoder

        return TimeSeriesDecoder(d_model=width, **options)
    if spec.name == "dna_expression":
        from .regression import RegressionDecoder

        return RegressionDecoder(input_dim=width, output_dim=1, **options)
    if spec.name == "crystal":
        from .crystal import CrystalDecoder

        if backend is not None:
            _check_injected_backend(spec, backend)
            return CrystalDecoder(d_model=width, backend=backend, **options)
        return CrystalDecoder(d_model=width, **options)
    if spec.name == "image":
        from .image import ImageDecoder

        return ImageDecoder(d_model=width, **options)
    if spec.name == "geometry":
        from .geometry import GeometryDecoder

        return GeometryDecoder(d_model=width, **options)
    if spec.name == "graph":
        from .graph import GraphDecoder

        return GraphDecoder(d_model=width, **options)
    raise DecoderConfigError(f"output_decoders.{spec.name}", "has no construction rule")


def build_decoders(
    plan: DecoderPlan, *, backends: Mapping[str, nn.Module] | None = None
) -> nn.ModuleDict:
    """Construct the decoders of ``plan`` in plan order.

    Args:
        plan: a plan from :func:`plan_decoders` or :func:`plan_from_model_tree`.
        backends: optional prebuilt backends by decoder name. Only ``crystal``
            accepts one: a ``MatterGenBackend`` whose settings must match the
            plan, for example one wrapping a test diffusion module.

    Returns:
        An ``nn.ModuleDict`` keyed by decoder name, always containing ``text``.

    Raises:
        DecoderConfigError: if an injected backend is unexpected or disagrees
            with the plan.
    """
    import torch

    injected = dict(backends or {})
    for name in injected:
        if name != "crystal":
            raise DecoderConfigError(
                f"backends.{name}", "only the crystal decoder accepts an injected backend"
            )
        if name not in plan.names:
            raise DecoderConfigError(f"backends.{name}", "the plan does not build this decoder")
    decoders = torch.nn.ModuleDict()
    for spec in plan.specs:
        decoders[spec.name] = _construct(spec, plan.width, injected.get(spec.name))
    return decoders


__all__ = [
    "CORE_DECODERS",
    "CRYSTAL_CONTEXT_TOKENS",
    "CRYSTAL_LOCKED_SETTINGS",
    "CRYSTAL_QUERY_COUNT",
    "EXTERNAL_DECODERS",
    "LEGACY_DECODERS",
    "DecoderConfigError",
    "DecoderPlan",
    "DecoderSpec",
    "build_decoders",
    "plan_decoders",
    "plan_from_model_tree",
]
