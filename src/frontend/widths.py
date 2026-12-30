"""Width rules and projector-weight checks for the shared observation frontend.

Source widths come from the encoder that was actually built (``hidden_dim`` or
``output_dim``) plus the application settings PR #21 already reads (``d_img``,
``d_ts``, ``d_dna``); :func:`modality_source_width` is the one rule both model
construction and the checks below use. The output width is the selected
backend's input width, read from the model (:func:`backend_input_width`).

The spec's selected input paths have fixed source widths
(:data:`SELECTED_SOURCE_WIDTHS`) and each new backend a fixed input width
(:data:`EXPECTED_BACKEND_WIDTHS`). :func:`check_selected_widths` compares a
built model with both tables. It is an explicit check, not part of model
construction, so tiny fixture models keep building.

Projector weights never change shape on load: no truncation, reshape or
padding. :func:`projector_state_pre_hook` (every backend) refuses a tensor whose
shape differs from the projector's; :func:`exact_projector_state_pre_hook`
(adapter-built backends) also refuses a projector state with missing or extra
keys. A projector trained for another backbone loads only through
:func:`load_projector_state` with ``warm_start=True``, and the result is marked
as requiring realignment.

Importing this module imports neither torch nor a backend adapter.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

#: Spec input path -> encoder and projector key (as in
#: :data:`src.decoders.task_routes.INPUT_MODALITIES`).
SELECTED_INPUT_MODALITIES: Mapping[str, str] = MappingProxyType(
    {
        "siglip2": "image",
        "intern_s2_397b": "time_series",
        "cached_orbv3": "crystal",
        "nt_2_5b": "dna",
    }
)

#: Spec input path -> the source width its projector must take.
SELECTED_SOURCE_WIDTHS: Mapping[str, int] = MappingProxyType(
    {
        "siglip2": 768,
        "intern_s2_397b": 4096,
        "cached_orbv3": 256,
        "nt_2_5b": 2560,
    }
)

#: Backend registry name -> the input width its projectors must produce.
EXPECTED_BACKEND_WIDTHS: Mapping[str, int] = MappingProxyType(
    {
        "u2_native": 2048,
        "nemotron_diffusion": 5120,
    }
)

#: Hugging Face backbone id -> hidden width of the AR reference (OLMo-1B).
REFERENCE_BACKBONE_WIDTHS: Mapping[str, int] = MappingProxyType(
    {
        "allenai/OLMo-1B-0724-hf": 2048,
    }
)

#: Keyword arguments of :class:`src.modules.projector.ModalityProjector` that a
#: per-modality ``projector_overrides`` mapping may set. The input and output
#: widths are not overridable: they follow the encoder and the backend.
PROJECTOR_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "norm_mode",
        "target_norm",
        "modality_embed_pos",
        "modality_embed_scale",
        "text_norm_mean",
        "text_norm_std",
        "text_elem_mean",
        "text_elem_std",
        "norm_clip_min",
        "norm_clip_max",
        "hidden_mult",
        "num_layers",
    }
)

_FRONTEND_KEYS = ("image", "time_series", "crystal", "dna")


class FrontendWidthError(ValueError):
    """Raised when an encoder, projector or backend width breaks a width rule."""


class ProjectorWeightError(RuntimeError):
    """Raised when projector weights do not fit the projector they would load into.

    A ``RuntimeError`` like torch's own ``load_state_dict`` size-mismatch error.
    """


class ProjectorSourceError(ValueError):
    """Raised when projector weights come from another backbone without opt-in."""


def check_projector_override_keys(overrides: Mapping[str, Any]) -> None:
    """Refuse keys a per-modality projector override cannot set.

    Values that are not dicts are left to model construction, which raises
    PR #21's ``TypeError`` for them when it builds that projector.

    Raises:
        ValueError: if a mapping holds a key outside
            :data:`PROJECTOR_OVERRIDE_KEYS`.
    """
    for name, override in overrides.items():
        if not isinstance(override, dict):
            continue
        unknown = set(override) - PROJECTOR_OVERRIDE_KEYS
        if unknown:
            raise ValueError(
                f"Unknown projector override keys for {name!r}: "
                f"{sorted(map(str, unknown))}; allowed: {sorted(PROJECTOR_OVERRIDE_KEYS)}"
            )


def _positive_int(value: object, what: str) -> int:
    if type(value) is not int or value < 1:
        raise FrontendWidthError(f"{what} must be an integer >= 1; got {value!r}")
    return value


def modality_source_width(modality: str, encoder: object, config: object) -> Any:
    """Return the width the encoder hands the modality's projector.

    The rules are PR #21's: the image projector takes ``config.d_img`` (the
    image encoder adapts to it), time series and DNA take the encoder's
    ``hidden_dim`` or else ``d_ts`` / ``d_dna``, and crystal takes the cached
    encoder's ``output_dim``. Model construction passes the value to the
    projector unchanged, as PR #21 did; :func:`resolve_frontend_widths`
    validates it.

    Raises:
        FrontendWidthError: for a modality without a rule.
    """
    key = str(modality)
    if key == "image":
        return getattr(config, "d_img", None)
    if key == "time_series":
        return getattr(encoder, "hidden_dim", getattr(config, "d_ts", None))
    if key == "crystal":
        return getattr(encoder, "output_dim", None)
    if key == "dna":
        return getattr(encoder, "hidden_dim", getattr(config, "d_dna", None))
    raise FrontendWidthError(f"no source-width rule for modality {key!r}")


def selected_input_path(modality: str, config: object) -> str | None:
    """Return the spec input path the configuration selects, if any."""
    key = str(modality)
    if key == "image":
        encoder_id = str(getattr(config, "image_encoder_id", "") or "").lower()
        return "siglip2" if "siglip2-base" in encoder_id else None
    if key == "time_series":
        return (
            "intern_s2_397b" if getattr(config, "ts_projector", None) == "intern_s2_397b" else None
        )
    if key == "crystal":
        return "cached_orbv3"
    if key == "dna":
        name = str(getattr(config, "dna_model_name", "") or "").lower()
        if "nucleotide-transformer-2.5b" in name and not getattr(config, "dna_is_evo2", False):
            return "nt_2_5b"
        return None
    return None


def _public_id(value: object) -> str:
    text = str(value)
    if os.path.isabs(text) or text.startswith("~"):
        # A local file: keep its name only, never the directories above it.
        return "local:" + os.path.basename(text.rstrip("/\\"))
    return text


def encoder_identity(modality: str, config: object) -> str:
    """Return a provenance id for the modality's configured encoder.

    Hub ids are kept; a local path is reduced to ``local:<file name>``.
    """
    key = str(modality)
    if key == "image":
        return _public_id(getattr(config, "image_encoder_id", "unknown"))
    if key == "time_series":
        kind = getattr(config, "ts_projector", "unknown")
        return f"{kind}:{_public_id(getattr(config, 'ts_encoder_id', 'unknown'))}"
    if key == "crystal":
        return "cached_orbv3"
    if key == "dna":
        name = _public_id(getattr(config, "dna_model_name", "unknown"))
        return f"evo2:{name}" if getattr(config, "dna_is_evo2", False) else name
    raise FrontendWidthError(f"no encoder identity rule for modality {key!r}")


def backend_input_width(model: Any) -> int:
    """Return the width the model's language backend consumes.

    An adapter-built backend reports ``input_width``; otherwise PR #21's
    ``backbone_dim`` (the HF backbone hidden size or ``d_model``).
    """
    backend = getattr(model, "_execution_backend", None)
    if backend is not None:
        return _positive_int(backend.input_width, "backend input_width")
    return _positive_int(model.backbone_dim, "backbone_dim")


def projector_widths(projector: Any) -> tuple[int, int]:
    """Return ``(input width, output width)`` read from a projector's weights."""
    first = getattr(projector, "fc1", None)
    if first is None:
        layers = getattr(projector, "layers", None)
        first = layers[0] if layers is not None and len(layers) else None
    if first is None or not hasattr(first, "in_features"):
        raise FrontendWidthError(f"cannot read the input width of {type(projector).__name__}")
    return (
        _positive_int(int(first.in_features), "projector input width"),
        _positive_int(int(projector.d_model), "projector output width"),
    )


@dataclass(frozen=True)
class FrontendWidth:
    """The resolved widths of one modality's encoder and projector.

    Attributes:
        modality: Encoder and projector key.
        input_path: The spec input path the configuration selects, or None.
        source_width: Width the encoder hands the projector.
        native_width: The encoder model's own width when it reports one that
            may differ (``model_hidden_dim``), else None.
        projector_input_width: Input width of the projector's first layer.
        output_width: Projector output width, equal to the backend input width.
    """

    modality: str
    input_path: str | None
    source_width: int
    native_width: int | None
    projector_input_width: int
    output_width: int


def resolve_frontend_widths(model: Any) -> tuple[FrontendWidth, ...]:
    """Resolve and cross-check the widths of the model's observation frontend.

    Raises:
        FrontendWidthError: if a projector's input width differs from its
            encoder's source width or its output width from the backend input
            width.
    """
    target = backend_input_width(model)
    entries = []
    for key in _FRONTEND_KEYS:
        if key not in model.projectors or key not in model.encoders:
            continue
        encoder = model.encoders[key]
        source = _positive_int(
            modality_source_width(key, encoder, model.config), f"{key} source width"
        )
        native = getattr(encoder, "model_hidden_dim", None)
        native = int(native) if isinstance(native, int) else None
        proj_in, proj_out = projector_widths(model.projectors[key])
        if proj_in != source:
            raise FrontendWidthError(
                f"{key} projector takes width {proj_in}; its encoder hands it {source}"
            )
        if proj_out != target:
            raise FrontendWidthError(
                f"{key} projector produces width {proj_out}; the backend takes {target}"
            )
        entries.append(
            FrontendWidth(
                modality=key,
                input_path=selected_input_path(key, model.config),
                source_width=source,
                native_width=native,
                projector_input_width=proj_in,
                output_width=proj_out,
            )
        )
    return tuple(entries)


def check_selected_widths(entries: Iterable[FrontendWidth], *, backend: str | None = None) -> None:
    """Compare resolved widths with the spec tables.

    Args:
        entries: Output of :func:`resolve_frontend_widths`.
        backend: Backend registry name; when it is in
            :data:`EXPECTED_BACKEND_WIDTHS` every output width must match.

    Raises:
        FrontendWidthError: if a selected input path has another source or
            native width, or an output width differs from the backend's.
    """
    expected_out = EXPECTED_BACKEND_WIDTHS.get(backend) if backend is not None else None
    for entry in entries:
        if entry.input_path is not None:
            want = SELECTED_SOURCE_WIDTHS[entry.input_path]
            if entry.source_width != want:
                raise FrontendWidthError(
                    f"{entry.input_path} must hand its projector width {want}; "
                    f"got {entry.source_width}"
                )
            if entry.native_width is not None and entry.native_width != want:
                raise FrontendWidthError(
                    f"{entry.input_path} encoder is {entry.native_width} wide; expected {want}"
                )
        if expected_out is not None and entry.output_width != expected_out:
            raise FrontendWidthError(
                f"{backend} takes width {expected_out}; the {entry.modality} projector "
                f"produces {entry.output_width}"
            )


def _projector_state_problems(
    projectors: Any, state_dict: Mapping[str, Any], prefix: str, *, exact: bool
) -> list[str]:
    problems: list[str] = []
    for name, projector in projectors.items():
        head = f"{prefix}{name}."
        own = {key: value for key, value in projector.state_dict().items()}
        incoming = {
            key[len(head) :]: value for key, value in state_dict.items() if key.startswith(head)
        }
        if not incoming:
            continue
        for key in sorted(set(own) & set(incoming)):
            have = tuple(own[key].shape)
            got = tuple(getattr(incoming[key], "shape", ()))
            if have != got:
                problems.append(f"{head}{key}: checkpoint shape {got}, projector shape {have}")
        if exact:
            missing = sorted(set(own) - set(incoming))
            extra = sorted(set(incoming) - set(own))
            if missing:
                problems.append(f"{head}*: checkpoint lacks {missing}")
            if extra:
                problems.append(f"{head}*: checkpoint has unknown keys {extra}")
    return problems


def check_projector_state(
    projectors: Any, state_dict: Mapping[str, Any], prefix: str = "", *, exact: bool = False
) -> None:
    """Refuse projector weights that do not fit the projectors.

    Only projectors with at least one key under ``<prefix><name>.`` are
    checked; a projector absent from ``state_dict`` is left alone.

    Args:
        projectors: Mapping of projector name to module (``model.projectors``).
        state_dict: Incoming state, keyed like ``projectors.state_dict()``
            behind ``prefix``.
        prefix: Key prefix of the projectors in ``state_dict``.
        exact: Also refuse a projector state with missing or unknown keys.

    Raises:
        ProjectorWeightError: on a shape mismatch, or with ``exact`` on a key
            mismatch. Nothing is truncated, reshaped or padded.
    """
    problems = _projector_state_problems(projectors, state_dict, prefix, exact=exact)
    if problems:
        raise ProjectorWeightError(
            "projector weights do not fit; refusing to truncate, reshape or pad: "
            + "; ".join(problems)
        )


def projector_state_pre_hook(
    module: Any,
    state_dict: Mapping[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Load-state pre-hook for ``model.projectors``: refuse shape mismatches."""
    check_projector_state(module, state_dict, prefix)


def exact_projector_state_pre_hook(
    module: Any,
    state_dict: Mapping[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Load-state pre-hook for adapter backends: refuse shape and key mismatches."""
    check_projector_state(module, state_dict, prefix, exact=True)


def backbone_identity(model: Any) -> str:
    """Return the identity of the backbone the model's projectors feed.

    ``<backend>:<model_id>@<revision>`` for an adapter-built backend,
    ``hf_ar:<id>`` for a Hugging Face backbone and ``local_ar`` otherwise.
    """
    backend = getattr(model, "_execution_backend", None)
    if backend is not None:
        identity = backend.identity
        return f"{identity.backend}:{identity.model_id}@{identity.revision}"
    config = model.config
    if getattr(model, "backbone", None) is not None and getattr(config, "llm_backbone_id", None):
        return f"hf_ar:{_public_id(config.llm_backbone_id)}"
    return "local_ar"


@dataclass(frozen=True)
class ProjectorLoad:
    """What :func:`load_projector_state` loaded.

    Attributes:
        names: Projectors that received weights.
        source_backbone: Backbone the weights were trained for.
        target_backbone: Backbone the model feeds.
        requires_realignment: True for a warm start from another backbone; the
            projectors must be realigned before their outputs are trusted.
    """

    names: tuple[str, ...]
    source_backbone: str
    target_backbone: str
    requires_realignment: bool


def load_projector_state(
    model: Any,
    state: Mapping[str, Any],
    *,
    source_backbone: str,
    warm_start: bool = False,
) -> ProjectorLoad:
    """Load projector weights, refusing another backbone's unless asked.

    Args:
        model: A :class:`src.model.UnifiedTransformer`.
        state: A model state dict (only its ``projectors.<name>.<param>``
            entries are used) or projector weights keyed ``<name>.<param>``.
            Projector entries for a projector this model lacks are refused.
        source_backbone: :func:`backbone_identity` of the model the weights
            were trained with.
        warm_start: Allow weights trained for another backbone of the same
            width. The result is then marked ``requires_realignment``.

    Returns:
        A :class:`ProjectorLoad` naming the loaded projectors.

    Raises:
        ProjectorSourceError: if the weights come from another backbone and
            ``warm_start`` is False, or name no projector of the model.
        ProjectorWeightError: if any loaded projector's keys or shapes differ;
            a width change is always refused, warm start or not.
    """
    if not isinstance(source_backbone, str) or not source_backbone.strip():
        raise ProjectorSourceError("source_backbone must be a nonempty string")
    if type(warm_start) is not bool:
        raise ProjectorSourceError("warm_start must be a bool")
    if any(key.startswith("projectors.") for key in state):
        # A model state dict: take the projector entries, leave the rest alone.
        local = {
            key[len("projectors.") :]: value
            for key, value in state.items()
            if key.startswith("projectors.")
        }
    else:
        local = dict(state)
    names = tuple(
        name for name in model.projectors if any(key.startswith(f"{name}.") for key in local)
    )
    if not names:
        raise ProjectorSourceError("the state holds no weights for this model's projectors")
    stray = sorted(key for key in local if key.split(".", 1)[0] not in names)
    if stray:
        raise ProjectorWeightError(f"the state holds keys for no projector of this model: {stray}")
    target = backbone_identity(model)
    other = source_backbone != target
    if other and not warm_start:
        raise ProjectorSourceError(
            f"projectors {list(names)} were trained for {source_backbone!r}, not {target!r}; "
            "pass warm_start=True to start from them and realign"
        )
    check_projector_state(model.projectors, local, exact=True)
    model.projectors.load_state_dict(local, strict=False)
    return ProjectorLoad(
        names=names,
        source_backbone=source_backbone,
        target_backbone=target,
        requires_realignment=other,
    )
