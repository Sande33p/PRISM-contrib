"""Per-input validators for the shared frontend.

Pure functions over tensors and metadata, one family per selected input path:

* images (SigLIP2): :func:`validate_images`, :func:`check_image_features`,
  :func:`siglip2_patch_positions` and :func:`row_major_patches`;
* time series (Intern-S2-397B): :func:`validate_time_series` and
  :func:`check_time_series_tokens`;
* cached OrbV3 crystals: :class:`CrystalEvidence`, :func:`validate_cached_crystals`
  and :func:`check_crystal_padding`;
* DNA spans (Nucleotide Transformer 2.5B): :func:`validate_dna_spans`;
* encoder widths of all four: :func:`resolve_input_width`.

Each validator returns the normalized per-instance validity (True marks a
usable instance, as ``valid`` does in
:class:`src.frontend.observation.ObservationRecord`) and lengths, or raises a
named :class:`InputValidationError` subclass. Nothing here runs an encoder,
loads weights or reads files.

The validators are strict where the PR #21 code is lenient. Each case below is
a deliberate refusal: PR #21 truncates crystals above ``max_atoms`` (encoder
and merged-length count), left-truncates long Intern-S2-397B histories and
does not check the variate count, zero-fills non-finite time-series values,
clamps out-of-range DNA token IDs, treats every slot of a 5-D image batch as
valid when ``image_mask`` is missing, and inserts a random ``nn.Linear`` when
a configured image or DNA width differs from the encoder's native width.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import torch
from torch import Tensor

from .observation import DNA_SEQUENCE_ROLES, encoder_key

#: Native source widths of the selected input paths (spec input table), keyed by
#: the input names of :data:`src.decoders.task_routes.INPUT_MODALITIES`.
SOURCE_WIDTHS: Final[Mapping[str, int]] = MappingProxyType(
    {"siglip2": 768, "intern_s2_397b": 4096, "cached_orbv3": 256, "nt_2_5b": 2560}
)

ORBV3_FEATURE_WIDTH: Final = 256
ORBV3_PRESET_MAX_ATOMS: Final = 1792
ORBV3_PRESET_MAX_MERGED_LENGTH: Final = 4096
ORBV3_CACHE_FORMAT: Final = "alm-orbv3-node-features-v1"
ORBV3_MODEL: Final = "orb_v3_direct_20_omat"
#: Evidence kinds: features read and verified by PR #21's cache reader
#: (``src/data/alm_cached_shard.py``), or computed by running OrbV3 online.
CACHED_VERIFIED: Final = "cached_verified"
ONLINE_ORBV3: Final = "online_orbv3"

NT_2_5B_MODEL: Final = "InstaDeepAI/nucleotide-transformer-2.5b-multi-species"
NT_2_5B_WIDTH: Final = 2560

_SHA256 = re.compile(r"[0-9a-f]{64}")


class InputValidationError(ValueError):
    """Base class of every refusal raised by this module."""


class MalformedInputError(InputValidationError):
    """An input has the wrong type, rank, width, dtype or configuration."""


class WidthChangeError(MalformedInputError):
    """A width differs from the encoder's native width; rebuild the mapping."""


class MaskError(InputValidationError):
    """A mask is not binary, has the wrong shape, or has a hole in right padding."""


class LengthOverflowError(InputValidationError):
    """An instance is longer than its configured cap."""


class NonFiniteInputError(InputValidationError):
    """A usable instance holds NaN or infinite values."""


class MixedPlacementError(InputValidationError):
    """Tensors of one batch disagree on dtype or device."""


class CacheAlignmentError(InputValidationError):
    """Rows do not belong to the sample (or role) they are attached to."""


class MissingEvidenceError(InputValidationError):
    """A present instance has no data or no acceptable provenance evidence."""


class SpanRoleError(InputValidationError):
    """DNA span roles are unknown, repeated, out of order, or unpaired."""


# ----------------------------------------------------------------- helpers


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise MalformedInputError(f"{name} must be an integer >= 1; got {value!r}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise MalformedInputError(f"{name} must be a trimmed nonempty string; got {value!r}")
    return value


def _instances(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (Tensor, str, bytes)) or not isinstance(value, Sequence) or not value:
        raise MalformedInputError(f"{name} must be a nonempty sequence with one entry per instance")
    return value


def _binary_mask(mask: object, shape: tuple[int, ...], name: str, device: torch.device) -> Tensor:
    """Return ``mask`` as bool; it may be bool or a real tensor holding only 0 and 1."""
    if not isinstance(mask, Tensor):
        raise MaskError(f"{name} must be a torch.Tensor; got {type(mask).__name__}")
    if tuple(mask.shape) != shape:
        raise MaskError(f"{name} must have shape {list(shape)}; got {list(mask.shape)}")
    if mask.device != device:
        raise MixedPlacementError(f"{name} is on {mask.device}; its inputs are on {device}")
    if mask.dtype == torch.bool:
        return mask
    if mask.dtype.is_complex or not bool(((mask == 0) | (mask == 1)).all()):
        raise MaskError(f"{name} must be binary (bool or 0/1 values)")
    return mask == 1


def _right_aligned_lengths(real: Tensor, name: str) -> Tensor:
    """Count the real entries of each row of a bool ``[B, N]`` mask; refuse holes.

    ``real`` is True on real positions. Right padding means every row is a run
    of real positions followed only by padding; a padding position followed by
    a real one is a hole.
    """
    holes = ~real[:, :-1] & real[:, 1:]
    if bool(holes.any()):
        row = int(holes.nonzero()[0, 0])
        raise MaskError(f"{name}: row {row} has a hole; padding must be right-aligned")
    return real.sum(dim=1, dtype=torch.int64)


def _placement(tensor: Tensor) -> tuple[torch.dtype, torch.device]:
    return tensor.dtype, tensor.device


def _is_integer(dtype: torch.dtype) -> bool:
    return not dtype.is_floating_point and not dtype.is_complex and dtype != torch.bool


# ------------------------------------------------------------------ widths


def resolve_input_width(
    input_name: str, *, native_width: int, configured_width: int | None = None
) -> int:
    """Return the projector input width of a selected input path.

    Args:
        input_name: A :data:`SOURCE_WIDTHS` name (``siglip2``, ``intern_s2_397b``,
            ``cached_orbv3`` or ``nt_2_5b``).
        native_width: The width the real encoder emits, measured from its output
            or its loaded config.
        configured_width: The configured width (``d_img``, ``d_ts``, ``d_dna``),
            or None when the configuration does not set one.

    Returns:
        ``native_width``.

    Raises:
        WidthChangeError: A fixed-width path (time series, crystal, DNA) reports
            a native width other than its :data:`SOURCE_WIDTHS` entry, or the
            configured width differs from the native one. PR #21 inserts a random
            ``nn.Linear(native, configured)`` for images and DNA (and the
            time-series path ignores ``d_ts``); here the mapping must instead be
            rebuilt for the native width. An alternative SigLIP2 with another
            native width is accepted: its width is a width change of the input
            mapping, never a silent default.
        MalformedInputError: Unknown input name or non-positive widths.
    """
    if input_name not in SOURCE_WIDTHS:
        raise MalformedInputError(
            f"input_name must be one of {sorted(SOURCE_WIDTHS)}; got {input_name!r}"
        )
    _positive_int(native_width, "native_width")
    if input_name != "siglip2" and native_width != SOURCE_WIDTHS[input_name]:
        raise WidthChangeError(
            f"{input_name} must emit its native width {SOURCE_WIDTHS[input_name]}; "
            f"got {native_width}"
        )
    if configured_width is not None:
        _positive_int(configured_width, "configured_width")
        if configured_width != native_width:
            raise WidthChangeError(
                f"{input_name} emits width {native_width} but {configured_width} is configured; "
                f"rebuild the input mapping for {native_width} (no random adapter)"
            )
    return native_width


# ------------------------------------------------------------------ images


@dataclass(frozen=True)
class ImageInputSpec:
    """Pixel geometry and native feature width of a SigLIP2 image encoder.

    Attributes:
        name: Encoder name (a model ID or a ``<placeholder>``).
        image_size: Square input resolution in pixels.
        patch_size: Square patch size in pixels; divides ``image_size``.
        width: Native feature width of one patch token.
        channels: Pixel channels.
    """

    name: str
    image_size: int
    patch_size: int
    width: int
    channels: int = 3

    def __post_init__(self) -> None:
        _label(self.name, "name")
        for attr in ("image_size", "patch_size", "width", "channels"):
            _positive_int(getattr(self, attr), attr)
        if self.image_size % self.patch_size:
            raise MalformedInputError(
                f"patch_size {self.patch_size} must divide image_size {self.image_size}"
            )

    @property
    def grid(self) -> tuple[int, int]:
        """Return the ``(rows, columns)`` patch grid."""
        side = self.image_size // self.patch_size
        return side, side

    @property
    def tokens(self) -> int:
        """Return the feature tokens per image (SigLIP2 emits no CLS token)."""
        rows, cols = self.grid
        return rows * cols


#: The selected image encoder: SigLIP2 base, 224 px, 16 px patches, 768 wide.
SIGLIP2_BASE: Final = ImageInputSpec("google/siglip2-base-patch16-224", 224, 16, 768)


@dataclass(frozen=True, eq=False)
class ImageCheck:
    """A normalized image batch with one row of slots per sample.

    Attributes:
        valid: Bool ``[B, N]``; True marks a usable image slot. A 4-D batch has
            ``N == 1`` and every slot valid.
        lengths: Int64 ``[B, N]`` feature tokens per slot (``spec.tokens`` or 0).
        spec: The encoder geometry the batch was checked against.
        layout: ``"single"`` for a 4-D batch, ``"slots"`` for a padded 5-D one.
    """

    valid: Tensor
    lengths: Tensor
    spec: ImageInputSpec
    layout: str

    @property
    def num_valid(self) -> int:
        """Return the number of usable images (the encoder batch size)."""
        return int(self.valid.sum())


def validate_images(
    pixel_values: Tensor, image_mask: Tensor | None = None, *, spec: ImageInputSpec = SIGLIP2_BASE
) -> ImageCheck:
    """Check a 4-D image batch or a padded 5-D batch of image slots.

    Args:
        pixel_values: Floating ``[B, C, H, W]`` (one image per sample) or
            ``[B, N, C, H, W]`` (N slots per sample; repeated images are
            separate slots).
        image_mask: Required for 5-D input and refused for 4-D input; binary
            ``[B, N]`` (bool or 0/1), True or 1 marking a real image. Slots are
            independent, so any pattern is allowed (PR #21 encodes the valid
            slots in row-major ``(sample, slot)`` order and scatters them back).
        spec: Encoder geometry; the base resolution is ``spec.image_size``.

    Returns:
        The :class:`ImageCheck`.

    Raises:
        MalformedInputError: Wrong type, rank, dtype, channels or resolution.
        MaskError: Missing, unexpected or non-binary ``image_mask``.
        MixedPlacementError: ``image_mask`` on another device.
        NonFiniteInputError: A valid slot holds NaN or infinity.
    """
    if not isinstance(pixel_values, Tensor) or not pixel_values.is_floating_point():
        raise MalformedInputError("pixel_values must be a floating torch.Tensor")
    device = pixel_values.device
    if pixel_values.ndim == 4:
        if image_mask is not None:
            raise MaskError(
                "image_mask applies to padded 5-D inputs; a 4-D batch has one image each"
            )
        pixels = pixel_values.unsqueeze(1)
        valid = torch.ones(pixels.shape[:2], dtype=torch.bool, device=device)
        layout = "single"
    elif pixel_values.ndim == 5:
        if image_mask is None:
            raise MaskError(
                "a padded 5-D image batch needs an explicit [B, N] image_mask "
                "(PR #21 would treat every slot as a real image)"
            )
        pixels = pixel_values
        valid = _binary_mask(image_mask, tuple(pixels.shape[:2]), "image_mask", device)
        layout = "slots"
    else:
        raise MalformedInputError(
            f"pixel_values must be [B, C, H, W] or [B, N, C, H, W]; got {list(pixel_values.shape)}"
        )
    batch, slots, channels, height, width = pixels.shape
    if batch == 0 or slots == 0:
        raise MalformedInputError(f"pixel_values has an empty batch: {list(pixel_values.shape)}")
    if channels != spec.channels:
        raise MalformedInputError(f"{spec.name} takes {spec.channels} channels; got {channels}")
    if (height, width) != (spec.image_size, spec.image_size):
        raise MalformedInputError(
            f"{spec.name} takes {spec.image_size}x{spec.image_size} pixels; got {height}x{width}"
        )
    usable = pixels[valid]
    finite = torch.isfinite(usable).flatten(1).all(dim=1)
    if not bool(finite.all()):
        sample, slot = (int(i) for i in valid.nonzero()[int((~finite).nonzero()[0, 0])])
        raise NonFiniteInputError(f"image slot (sample {sample}, slot {slot}) is not finite")
    lengths = valid.to(torch.int64) * spec.tokens
    return ImageCheck(valid=valid, lengths=lengths, spec=spec, layout=layout)


def check_image_features(features: Tensor, check: ImageCheck) -> Tensor:
    """Check real encoder outputs for the valid slots of ``check``.

    Args:
        features: Floating ``[n_valid, spec.tokens, spec.width]``, the encoder
            output for the valid slots in row-major ``(sample, slot)`` order.
        check: The :class:`ImageCheck` of the encoded batch.

    Returns:
        ``check.lengths``.

    Raises:
        WidthChangeError: The features are not ``spec.width`` wide.
        MalformedInputError: Wrong type, dtype, rank or token count.
        NonFiniteInputError: A feature is NaN or infinite.
    """
    spec = check.spec
    if not isinstance(features, Tensor) or not features.is_floating_point() or features.ndim != 3:
        raise MalformedInputError("image features must be a floating [n, tokens, width] tensor")
    if features.shape[2] != spec.width:
        raise WidthChangeError(
            f"{spec.name} features are {features.shape[2]} wide, the spec says {spec.width}; "
            "rebuild the input mapping for the real width"
        )
    expected = (check.num_valid, spec.tokens)
    if tuple(features.shape[:2]) != expected:
        raise MalformedInputError(
            f"image features must be [{expected[0]}, {expected[1]}, {spec.width}] "
            f"(valid slots, row-major patches); got {list(features.shape)}"
        )
    if not bool(torch.isfinite(features).all()):
        raise NonFiniteInputError("image features hold NaN or infinite values")
    return check.lengths


def siglip2_patch_positions(spec: ImageInputSpec = SIGLIP2_BASE) -> Tensor:
    """Return int64 ``[spec.tokens, 2]`` (row, column) of each feature token.

    SigLIP2 emits one token per patch in row-major order: token ``k`` covers
    patch row ``k // columns`` and column ``k % columns``.
    """
    rows, cols = spec.grid
    return torch.stack(
        [torch.arange(rows).repeat_interleave(cols), torch.arange(cols).repeat(rows)], dim=1
    )


def row_major_patches(pixel_values: Tensor, patch_size: int) -> Tensor:
    """Cut ``[..., C, H, W]`` pixels into row-major ``[..., tokens, C * P * P]`` patches.

    This is SigLIP2's token order: patch rows top to bottom, each row left to
    right; each patch is flattened channel-first, matching a stride-``P``
    ``Conv2d`` patch embedding's weight layout.
    """
    _positive_int(patch_size, "patch_size")
    if not isinstance(pixel_values, Tensor) or pixel_values.ndim < 3:
        raise MalformedInputError("pixel_values must be a [..., C, H, W] tensor")
    *lead, channels, height, width = pixel_values.shape
    if height % patch_size or width % patch_size:
        raise MalformedInputError(f"patch_size {patch_size} must divide {height}x{width}")
    rows, cols = height // patch_size, width // patch_size
    n = len(lead)
    patches = pixel_values.reshape(*lead, channels, rows, patch_size, cols, patch_size)
    order = (*range(n), n + 1, n + 3, n, n + 2, n + 4)
    return patches.permute(order).reshape(*lead, rows * cols, channels * patch_size**2)


# ------------------------------------------------------------- time series


@dataclass(frozen=True)
class TimeSeriesLimits:
    """Caps of a time-series input path.

    Attributes:
        name: Preset name used in messages.
        max_variates: Most variates (channels) one series may have.
        max_length: Most history steps one series may have.
    """

    name: str
    max_variates: int
    max_length: int

    def __post_init__(self) -> None:
        _label(self.name, "name")
        _positive_int(self.max_variates, "max_variates")
        _positive_int(self.max_length, "max_length")


#: The selected preset: ``ts_variates: 10`` and ``max_ts_length: 512``.
INTERN_S2_397B_PRESET: Final = TimeSeriesLimits("intern_s2_397b", 10, 512)


@dataclass(frozen=True, eq=False)
class TimeSeriesCheck:
    """A normalized list of series slots.

    Attributes:
        valid: Bool ``[S]``; True marks a present series.
        lengths: Int64 ``[S]`` history steps (0 when absent).
        variates: Int64 ``[S]`` variates (0 when absent).
        nonfinite: Int64 ``[S]`` non-finite cells; nonzero only when allowed.
        limits: The caps the series were checked against.
    """

    valid: Tensor
    lengths: Tensor
    variates: Tensor
    nonfinite: Tensor
    limits: TimeSeriesLimits

    @property
    def num_present(self) -> int:
        """Return the number of present series (encoder rows)."""
        return int(self.valid.sum())


def validate_time_series(
    series: Sequence[Tensor | None],
    *,
    limits: TimeSeriesLimits = INTERN_S2_397B_PRESET,
    allow_nonfinite: bool = False,
) -> TimeSeriesCheck:
    """Check ragged series, one entry per series slot.

    Args:
        series: One floating ``[T_i, V_i]`` tensor per present series, or None
            for an absent slot. A repeated series is a separate slot, so it is
            encoded as its own row and no patch spans two series.
        limits: Caps; the default is the selected Intern-S2-397B preset.
        allow_nonfinite: Accept NaN or infinite cells and count them. PR #21
            zero-fills them with a warning; refusing is the default here.

    Returns:
        The :class:`TimeSeriesCheck`.

    Raises:
        MalformedInputError: Not a sequence, a non-tensor, not 2-D or not floating.
        MissingEvidenceError: A present series with no steps or no variates.
        LengthOverflowError: More variates or steps than ``limits`` allow (PR
            #21 does not check variates and left-truncates long histories).
        MixedPlacementError: Present series disagree on dtype or device.
        NonFiniteInputError: Non-finite cells while ``allow_nonfinite`` is False.
    """
    items = _instances(series, "series")
    if type(allow_nonfinite) is not bool:
        raise MalformedInputError("allow_nonfinite must be a bool")
    placement: tuple[torch.dtype, torch.device] | None = None
    lengths: list[int] = []
    variates: list[int] = []
    nonfinite: list[int] = []
    valid: list[bool] = []
    for index, value in enumerate(items):
        if value is None:
            valid.append(False)
            lengths.append(0)
            variates.append(0)
            nonfinite.append(0)
            continue
        if not isinstance(value, Tensor) or value.ndim != 2 or not value.is_floating_point():
            raise MalformedInputError(f"series {index} must be a floating [T, V] tensor")
        if placement is None:
            placement = _placement(value)
        elif _placement(value) != placement:
            raise MixedPlacementError(
                f"series {index} is {_placement(value)}; earlier series are {placement}"
            )
        steps, channels = value.shape
        if steps == 0 or channels == 0:
            raise MissingEvidenceError(
                f"series {index} is present but empty {list(value.shape)}; pass None when absent"
            )
        if channels > limits.max_variates:
            raise LengthOverflowError(
                f"series {index} has {channels} variates; {limits.name} allows {limits.max_variates}"
            )
        if steps > limits.max_length:
            raise LengthOverflowError(
                f"series {index} has {steps} steps; {limits.name} allows {limits.max_length}"
            )
        bad = int((~torch.isfinite(value)).sum())
        if bad and not allow_nonfinite:
            raise NonFiniteInputError(
                f"series {index} has {bad} non-finite values (PR #21 zero-fills them; "
                "pass allow_nonfinite=True to choose that explicitly)"
            )
        valid.append(True)
        lengths.append(steps)
        variates.append(channels)
        nonfinite.append(bad)
    device = placement[1] if placement is not None else torch.device("cpu")
    return TimeSeriesCheck(
        valid=torch.tensor(valid, dtype=torch.bool, device=device),
        lengths=torch.tensor(lengths, dtype=torch.int64, device=device),
        variates=torch.tensor(variates, dtype=torch.int64, device=device),
        nonfinite=torch.tensor(nonfinite, dtype=torch.int64, device=device),
        limits=limits,
    )


def check_time_series_tokens(pad_mask: Tensor, check: TimeSeriesCheck, *, budget: int) -> Tensor:
    """Check the encoder's token padding mask and return valid patch-token lengths.

    Args:
        pad_mask: Bool ``[P, K]`` from the encoder (``_last_pad_mask``), True
            on padding, one row per present series in slot order.
        check: The :class:`TimeSeriesCheck` of the encoded series.
        budget: The per-series token budget (PR #21:
            ``min(tokens_per_instance(), max_ts_length)``).

    Returns:
        Int64 ``[S]`` valid tokens per series slot (0 when absent).

    Raises:
        MaskError: Not a bool ``[P, K]`` mask, a row count other than the number
            of present series (a row shared by two series), or a hole.
        LengthOverflowError: More token positions than ``budget``.
        MissingEvidenceError: A present series emitted no valid token.
    """
    _positive_int(budget, "budget")
    if not isinstance(pad_mask, Tensor) or pad_mask.dtype != torch.bool or pad_mask.ndim != 2:
        raise MaskError("pad_mask must be a bool [series, tokens] tensor")
    if pad_mask.shape[0] != check.num_present:
        raise MaskError(
            f"pad_mask has {pad_mask.shape[0]} rows for {check.num_present} present series; "
            "each series needs its own row"
        )
    if pad_mask.shape[1] > budget:
        raise LengthOverflowError(f"{pad_mask.shape[1]} token positions exceed the budget {budget}")
    counts = _right_aligned_lengths(~pad_mask, "time-series pad_mask")
    if bool((counts == 0).any()):
        row = int((counts == 0).nonzero()[0, 0])
        raise MissingEvidenceError(f"present series row {row} emitted no valid token")
    out = torch.zeros(check.valid.shape, dtype=torch.int64, device=check.valid.device)
    out[check.valid] = counts.to(out.device)
    return out


# ---------------------------------------------------------------- crystals


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise MissingEvidenceError(f"{name} must be a lowercase hexadecimal SHA-256")
    return value


def _manifest_text(manifest: Mapping[str, object], key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str):
        raise MissingEvidenceError(f"the cache manifest has no {key!r} string")
    return value


@dataclass(frozen=True)
class CrystalEvidence:
    """Provenance of one crystal's per-atom OrbV3 features.

    ``cached_verified`` evidence describes rows that PR #21's cache reader
    verified against a completed manifest: cache format, OrbV3 model and
    checkpoint, source and feature shard digests, and the sample key.
    ``online_orbv3`` evidence describes rows computed by running OrbV3 in this
    process: model and checkpoint only, never cache digests.

    Attributes:
        kind: :data:`CACHED_VERIFIED` or :data:`ONLINE_ORBV3`.
        sample_key: Key of the source sample the rows belong to.
        atoms: Atom count of the source structure.
        checkpoint_sha256: OrbV3 checkpoint digest.
        model: OrbV3 model name; must be :data:`ORBV3_MODEL`.
        cache_format: :data:`ORBV3_CACHE_FORMAT` (cached) or None (online).
        source_sha256: Source shard digest (cached) or None (online).
        features_sha256: Feature shard digest (cached) or None (online).
    """

    kind: str
    sample_key: str
    atoms: int
    checkpoint_sha256: str
    model: str = ORBV3_MODEL
    cache_format: str | None = None
    source_sha256: str | None = None
    features_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in (CACHED_VERIFIED, ONLINE_ORBV3):
            raise MalformedInputError(
                f"kind must be {CACHED_VERIFIED!r} or {ONLINE_ORBV3!r}; got {self.kind!r}"
            )
        _label(self.sample_key, "sample_key")
        _positive_int(self.atoms, "atoms")
        _digest(self.checkpoint_sha256, "checkpoint_sha256")
        if self.model != ORBV3_MODEL:
            raise MissingEvidenceError(
                f"features come from {self.model!r}, not OrbV3 {ORBV3_MODEL!r}; "
                "no other crystal encoder may stand in"
            )
        cache = (self.cache_format, self.source_sha256, self.features_sha256)
        if self.kind == ONLINE_ORBV3:
            if any(item is not None for item in cache):
                raise MalformedInputError("online OrbV3 evidence cannot carry cache fields")
            return
        if self.cache_format != ORBV3_CACHE_FORMAT:
            raise MissingEvidenceError(
                f"cached evidence needs cache_format {ORBV3_CACHE_FORMAT!r}; "
                f"got {self.cache_format!r}"
            )
        _digest(self.source_sha256, "source_sha256")
        _digest(self.features_sha256, "features_sha256")

    @classmethod
    def from_cache_manifest(
        cls, manifest: Mapping[str, object], *, sample_key: str, atoms: int
    ) -> CrystalEvidence:
        """Build cached evidence from a PR #21 cache manifest (``manifest.json``).

        The manifest must describe a completed OrbV3 node-feature cache of
        float32 rows 256 wide, as the PR #21 reader requires; this records its
        identity and does not reread or rehash any shard.
        """
        if not isinstance(manifest, Mapping):
            raise MissingEvidenceError("the cache manifest must be a mapping")
        if (
            manifest.get("format") != ORBV3_CACHE_FORMAT
            or manifest.get("complete") is not True
            or manifest.get("feature_width") != ORBV3_FEATURE_WIDTH
            or manifest.get("feature_dtype") != "float32"
        ):
            raise MissingEvidenceError("the manifest is not a completed float32 OrbV3 cache")
        return cls(
            kind=CACHED_VERIFIED,
            sample_key=sample_key,
            atoms=atoms,
            checkpoint_sha256=_manifest_text(manifest, "checkpoint_sha256"),
            model=_manifest_text(manifest, "model"),
            cache_format=ORBV3_CACHE_FORMAT,
            source_sha256=_manifest_text(manifest, "source_sha256"),
            features_sha256=_manifest_text(manifest, "features_sha256"),
        )

    def provenance(self) -> Mapping[str, str]:
        """Return read-only string metadata naming the evidence kind."""
        items = {
            "orbv3_features": self.kind,
            "orbv3_model": self.model,
            "orbv3_checkpoint_sha256": self.checkpoint_sha256,
            "sample_key": self.sample_key,
            "atoms": str(self.atoms),
        }
        if self.kind == CACHED_VERIFIED:
            items["orbv3_cache_format"] = str(self.cache_format)
            items["orbv3_source_sha256"] = str(self.source_sha256)
            items["orbv3_features_sha256"] = str(self.features_sha256)
        return MappingProxyType(items)


@dataclass(frozen=True, eq=False)
class CrystalCheck:
    """A normalized batch of crystal rows, one per sample.

    Attributes:
        valid: Bool ``[B]``; True marks a present crystal.
        lengths: Int64 ``[B]`` atoms (0 when absent), as ``cached_orb_lengths``.
        pad_mask: Bool ``[B, max(lengths)]``, True on padding: the right-padding
            mask ``CachedOrbV3Encoder`` stores as ``_last_pad_mask``.
        provenance: Per-row evidence metadata, None for absent rows.
        max_atoms: Atom cap applied.
        max_merged_length: Merged-length cap applied, or None.
    """

    valid: Tensor
    lengths: Tensor
    pad_mask: Tensor
    provenance: tuple[Mapping[str, str] | None, ...]
    max_atoms: int
    max_merged_length: int | None


def validate_cached_crystals(
    features: Sequence[Tensor | None],
    evidence: Sequence[CrystalEvidence | None],
    *,
    sample_keys: Sequence[str],
    max_atoms: int = ORBV3_PRESET_MAX_ATOMS,
    max_merged_length: int | None = None,
    text_lengths: Sequence[int] | None = None,
    allow_online: bool = False,
) -> CrystalCheck:
    """Check one cached OrbV3 crystal row per sample.

    Args:
        features: Per row, a floating ``[N_atoms, 256]`` tensor for a present
            crystal, or None or an empty ``[0, 256]`` tensor (PR #21's
            placeholder) for an absent one.
        evidence: Per row, the :class:`CrystalEvidence` of a present crystal,
            None for an absent one.
        sample_keys: Per row, the key of the sample the row is attached to.
        max_atoms: Atom cap (preset 1,792). PR #21 truncates above it; refused.
        max_merged_length: Merged cap (preset 4,096,
            ``ORBV3_PRESET_MAX_MERGED_LENGTH``) where configured, else None.
        text_lengths: Per row, the sample's merged length without the crystal
            rows; required exactly when ``max_merged_length`` is set.
        allow_online: Accept :data:`ONLINE_ORBV3` evidence. False by default:
            the selected path reads verified cached features.

    Returns:
        The :class:`CrystalCheck`.

    Raises:
        CacheAlignmentError: Row counts differ, a row's evidence names another
            sample or atom count, or an absent row carries evidence.
        MissingEvidenceError: A present row without (acceptable) evidence.
        MalformedInputError: Malformed widths, ranks, dtypes or arguments.
        MixedPlacementError: Present rows disagree on dtype or device.
        LengthOverflowError: More atoms than ``max_atoms`` or a merged length
            above ``max_merged_length``.
        NonFiniteInputError: A present row holds NaN or infinity.
    """
    rows = _instances(features, "features")
    for name, entries in (("evidence", evidence), ("sample_keys", sample_keys)):
        if isinstance(entries, (Tensor, str, bytes)) or not isinstance(entries, Sequence):
            raise MalformedInputError(f"{name} must be a sequence with one entry per row")
    if not len(evidence) == len(sample_keys) == len(rows):
        raise CacheAlignmentError("features, evidence and sample_keys need one entry per row")
    _positive_int(max_atoms, "max_atoms")
    if type(allow_online) is not bool:
        raise MalformedInputError("allow_online must be a bool")
    merged_base: list[int] | None = None
    if max_merged_length is not None:
        _positive_int(max_merged_length, "max_merged_length")
        if not isinstance(text_lengths, Sequence) or len(text_lengths) != len(rows):
            raise MalformedInputError("max_merged_length needs one text length per row")
        merged_base = []
        for length in text_lengths:
            if type(length) is not int or length < 0:
                raise MalformedInputError(f"text lengths must be integers >= 0; got {length!r}")
            merged_base.append(length)
    elif text_lengths is not None:
        raise MalformedInputError("text_lengths is only used with max_merged_length")

    placement: tuple[torch.dtype, torch.device] | None = None
    lengths: list[int] = []
    provenance: list[Mapping[str, str] | None] = []
    for index, (value, proof, key) in enumerate(zip(rows, evidence, sample_keys, strict=True)):
        _label(key, f"sample_keys[{index}]")
        if value is not None and (
            not isinstance(value, Tensor)
            or value.ndim != 2
            or value.shape[1] != ORBV3_FEATURE_WIDTH
            or not value.is_floating_point()
        ):
            raise MalformedInputError(
                f"crystal row {index} must be a floating [N_atoms, {ORBV3_FEATURE_WIDTH}] tensor"
            )
        if value is None or value.shape[0] == 0:
            if proof is not None:
                raise CacheAlignmentError(f"row {index} has no atoms but carries evidence")
            lengths.append(0)
            provenance.append(None)
            continue
        if proof is None:
            raise MissingEvidenceError(f"crystal row {index} (sample {key}) has no evidence")
        if not isinstance(proof, CrystalEvidence):
            raise MalformedInputError(f"evidence[{index}] must be a CrystalEvidence")
        if proof.kind == ONLINE_ORBV3 and not allow_online:
            raise MissingEvidenceError(
                f"crystal row {index} has online OrbV3 features; verified cached features are "
                "required (allow_online=True accepts an online run)"
            )
        atoms = int(value.shape[0])
        if proof.sample_key != key:
            raise CacheAlignmentError(
                f"row {index} holds features of sample {proof.sample_key}, not of sample {key}"
            )
        if proof.atoms != atoms:
            raise CacheAlignmentError(
                f"row {index} has {atoms} feature rows for a {proof.atoms}-atom structure"
            )
        if atoms > max_atoms:
            raise LengthOverflowError(f"crystal row {index} has {atoms} atoms; cap {max_atoms}")
        if merged_base is not None and max_merged_length is not None:
            merged = merged_base[index] + atoms
            if merged > max_merged_length:
                raise LengthOverflowError(
                    f"row {index} merges to {merged} rows; cap {max_merged_length}"
                )
        if placement is None:
            placement = _placement(value)
        elif _placement(value) != placement:
            raise MixedPlacementError(
                f"crystal row {index} is {_placement(value)}; earlier rows are {placement}"
            )
        if not bool(torch.isfinite(value).all()):
            raise NonFiniteInputError(f"crystal row {index} (sample {key}) is not finite")
        lengths.append(atoms)
        provenance.append(proof.provenance())

    device = placement[1] if placement is not None else torch.device("cpu")
    counts = torch.tensor(lengths, dtype=torch.int64, device=device)
    width = max(lengths)
    pad_mask = torch.arange(width, device=device)[None, :] >= counts[:, None]
    return CrystalCheck(
        valid=counts > 0,
        lengths=counts,
        pad_mask=pad_mask,
        provenance=tuple(provenance),
        max_atoms=max_atoms,
        max_merged_length=max_merged_length,
    )


def check_crystal_padding(
    features: Tensor, pad_mask: Tensor, *, max_atoms: int = ORBV3_PRESET_MAX_ATOMS
) -> Tensor:
    """Check a padded crystal batch and return per-row atom counts.

    The strict counterpart of PR #21's ``cached_orb_lengths``: the same mask
    rules, plus the atom cap and finite real rows.

    Args:
        features: Floating ``[B, N, 256]``.
        pad_mask: Bool ``[B, N]`` on the same device, True on padding; padding
            must be right-aligned.
        max_atoms: Atom cap per row.

    Returns:
        Int64 ``[B]`` atoms per row.

    Raises:
        MalformedInputError: ``features`` is not floating ``[B, N, 256]``.
        MaskError: ``pad_mask`` is not a matching bool mask or has a hole.
        MixedPlacementError: ``pad_mask`` on another device.
        LengthOverflowError: A row above ``max_atoms``.
        NonFiniteInputError: A real row holds NaN or infinity.
    """
    _positive_int(max_atoms, "max_atoms")
    if (
        not isinstance(features, Tensor)
        or features.ndim != 3
        or features.shape[2] != ORBV3_FEATURE_WIDTH
        or not features.is_floating_point()
    ):
        raise MalformedInputError(
            f"crystal features must be a floating [B, N, {ORBV3_FEATURE_WIDTH}] tensor"
        )
    if not isinstance(pad_mask, Tensor) or pad_mask.dtype != torch.bool:
        raise MaskError("crystal pad_mask must be a bool tensor")
    if tuple(pad_mask.shape) != tuple(features.shape[:2]):
        raise MaskError(
            f"crystal pad_mask must have shape {list(features.shape[:2])}; "
            f"got {list(pad_mask.shape)}"
        )
    if pad_mask.device != features.device:
        raise MixedPlacementError("crystal pad_mask and features must share a device")
    lengths = _right_aligned_lengths(~pad_mask, "crystal pad_mask")
    if bool((lengths > max_atoms).any()):
        row = int((lengths > max_atoms).nonzero()[0, 0])
        raise LengthOverflowError(
            f"crystal row {row} has {int(lengths[row])} atoms; cap {max_atoms}"
        )
    if not bool(torch.isfinite(features[~pad_mask]).all()):
        raise NonFiniteInputError("a real crystal row is not finite")
    return lengths


# --------------------------------------------------------------------- DNA


@dataclass(frozen=True, eq=False)
class DnaSpanInput:
    """One DNA role's token batch.

    Attributes:
        role: A :data:`src.frontend.observation.DNA_SEQUENCE_ROLES` name.
        input_ids: Integer ``[B, T]`` token IDs.
        attention_mask: Binary ``[B, T]`` (bool or 0/1), right-padded; None
            means every token is real.
        present: Bool ``[B]``; False marks an absent span of that sample. None
            means every sample has the span.
        metadata: Caller metadata of this role, kept with the role.
    """

    role: str
    input_ids: Tensor
    attention_mask: Tensor | None = None
    present: Tensor | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class DnaSpanCheck:
    """The normalized validity, lengths and metadata of one DNA role.

    Attributes:
        role: The role name.
        valid: Bool ``[B]``; True marks a present span.
        lengths: Int64 ``[B]`` real tokens (0 when absent).
        tokens: Padded span length ``T``.
        metadata: Read-only role metadata: the caller's entries plus ``role``,
            ``encoder`` and ``projector`` (both the shared ``dna``), ``dna_model``,
            ``dna_is_evo2`` and ``width``.
    """

    role: str
    valid: Tensor
    lengths: Tensor
    tokens: int
    metadata: Mapping[str, str]


@dataclass(frozen=True, eq=False)
class DnaCheck:
    """The checked DNA spans in role order (reference before variant)."""

    spans: tuple[DnaSpanCheck, ...]

    @property
    def roles(self) -> tuple[str, ...]:
        """Return the roles present in the batch, in order."""
        return tuple(span.role for span in self.spans)

    def span(self, role: str) -> DnaSpanCheck | None:
        """Return the check of ``role``, or None when the batch has no such span."""
        if role not in DNA_SEQUENCE_ROLES:
            raise SpanRoleError(f"role must be one of {list(DNA_SEQUENCE_ROLES)}; got {role!r}")
        return next((span for span in self.spans if span.role == role), None)


_DNA_META_KEYS = frozenset({"role", "encoder", "projector", "dna_model", "dna_is_evo2", "width"})


def validate_dna_spans(
    spans: Sequence[DnaSpanInput],
    *,
    vocab_size: int,
    dna_is_evo2: bool = False,
    width: int = NT_2_5B_WIDTH,
) -> DnaCheck:
    """Check single ``dna_reference`` or paired reference and variant spans.

    Args:
        spans: One :class:`DnaSpanInput` per role, in prompt order: the
            reference first, then the optional variant.
        vocab_size: The DNA tokenizer's vocabulary size. Every ID of a present
            span must lie in ``[0, vocab_size)``, padding included, because the
            encoder embeds every position. PR #21 clamps out-of-range IDs (for
            example a leaked text pad ID); they are refused here.
        dna_is_evo2: Must be False: the selected path is NT-2.5B, not Evo2.
        width: The DNA encoder's output width; must be the native 2,560.

    Returns:
        The :class:`DnaCheck`; validity is per role and per sample.

    Raises:
        MalformedInputError: ``dna_is_evo2`` set, a bad vocabulary size, input
            type, dtype or rank, out-of-range IDs, mismatched batch sizes, or
            caller metadata that overrides a computed key.
        WidthChangeError: A width other than 2,560.
        SpanRoleError: Unknown, repeated or out-of-order roles, a variant span
            without a reference span, or a sample whose variant lacks its
            reference.
        MaskError: Malformed ``attention_mask`` or ``present``, or a hole.
        MixedPlacementError: Spans on different devices.
        MissingEvidenceError: A present span with no real token.
    """
    if dna_is_evo2 is not False:
        raise MalformedInputError("the selected DNA path is NT-2.5B: dna_is_evo2 must be False")
    _positive_int(vocab_size, "vocab_size")
    resolve_input_width("nt_2_5b", native_width=width)
    items: list[DnaSpanInput] = []
    for item in _instances(spans, "spans"):
        if not isinstance(item, DnaSpanInput):
            raise MalformedInputError("spans must hold DnaSpanInput entries")
        if item.role not in DNA_SEQUENCE_ROLES:
            raise SpanRoleError(
                f"role must be one of {list(DNA_SEQUENCE_ROLES)}; got {item.role!r}"
            )
        items.append(item)
    roles = [item.role for item in items]
    if len(set(roles)) != len(roles):
        raise SpanRoleError(f"each DNA role may appear once; got {roles}")
    if roles != sorted(roles, key=DNA_SEQUENCE_ROLES.index):
        raise SpanRoleError(f"DNA spans must follow {list(DNA_SEQUENCE_ROLES)}; got {roles}")
    if roles[0] != DNA_SEQUENCE_ROLES[0]:
        raise SpanRoleError("a dna_variant span needs its dna_reference span")

    checks: list[DnaSpanCheck] = []
    batch: int | None = None
    device: torch.device | None = None
    for item in items:
        ids = item.input_ids
        if not isinstance(ids, Tensor) or not _is_integer(ids.dtype) or ids.ndim != 2:
            raise MalformedInputError(f"{item.role} input_ids must be an integer [B, T] tensor")
        if 0 in ids.shape:
            raise MalformedInputError(f"{item.role} input_ids is empty: {list(ids.shape)}")
        if batch is None:
            batch, device = ids.shape[0], ids.device
        elif ids.shape[0] != batch:
            raise MalformedInputError(
                f"{item.role} has {ids.shape[0]} samples; the batch has {batch}"
            )
        elif ids.device != device:
            raise MixedPlacementError(f"{item.role} is on {ids.device}; the batch is on {device}")
        if item.attention_mask is None:
            real = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
        else:
            real = _binary_mask(
                item.attention_mask, tuple(ids.shape), f"{item.role} attention_mask", ids.device
            )
        if item.present is None:
            present = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
        else:
            present = item.present
            if (
                not isinstance(present, Tensor)
                or present.dtype != torch.bool
                or tuple(present.shape) != (ids.shape[0],)
            ):
                raise MaskError(f"{item.role} present must be a bool [{ids.shape[0]}] tensor")
            if present.device != ids.device:
                raise MixedPlacementError(f"{item.role} present is on {present.device}")
        counts = _right_aligned_lengths(real, f"{item.role} attention_mask")
        empty = present & (counts == 0)
        if bool(empty.any()):
            sample = int(empty.nonzero()[0, 0])
            raise MissingEvidenceError(
                f"{item.role} of sample {sample} is present but has no token"
            )
        used = ids[present]
        if bool(((used < 0) | (used >= vocab_size)).any()):
            raise MalformedInputError(
                f"{item.role} input_ids fall outside [0, {vocab_size}) "
                "(PR #21 clamps them; refused here)"
            )
        if not isinstance(item.metadata, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in item.metadata.items()
        ):
            raise MalformedInputError(f"{item.role} metadata must map str to str")
        clash = _DNA_META_KEYS.intersection(item.metadata)
        if clash:
            raise MalformedInputError(f"{item.role} metadata cannot set {sorted(clash)}")
        metadata = dict(item.metadata)
        metadata.update(
            role=item.role,
            encoder=encoder_key(item.role),
            projector=encoder_key(item.role),
            dna_model=NT_2_5B_MODEL,
            dna_is_evo2="false",
            width=str(width),
        )
        checks.append(
            DnaSpanCheck(
                role=item.role,
                valid=present.clone(),
                lengths=torch.where(present, counts, torch.zeros_like(counts)),
                tokens=int(ids.shape[1]),
                metadata=MappingProxyType(metadata),
            )
        )
    if len(checks) == 2:
        orphan = checks[1].valid & ~checks[0].valid
        if bool(orphan.any()):
            sample = int(orphan.nonzero()[0, 0])
            raise SpanRoleError(f"sample {sample} has a dna_variant without its dna_reference")
    return DnaCheck(spans=tuple(checks))


__all__ = [
    "CACHED_VERIFIED",
    "INTERN_S2_397B_PRESET",
    "NT_2_5B_MODEL",
    "NT_2_5B_WIDTH",
    "ONLINE_ORBV3",
    "ORBV3_CACHE_FORMAT",
    "ORBV3_FEATURE_WIDTH",
    "ORBV3_MODEL",
    "ORBV3_PRESET_MAX_ATOMS",
    "ORBV3_PRESET_MAX_MERGED_LENGTH",
    "SIGLIP2_BASE",
    "SOURCE_WIDTHS",
    "CacheAlignmentError",
    "CrystalCheck",
    "CrystalEvidence",
    "DnaCheck",
    "DnaSpanCheck",
    "DnaSpanInput",
    "ImageCheck",
    "ImageInputSpec",
    "InputValidationError",
    "LengthOverflowError",
    "MalformedInputError",
    "MaskError",
    "MissingEvidenceError",
    "MixedPlacementError",
    "NonFiniteInputError",
    "SpanRoleError",
    "TimeSeriesCheck",
    "TimeSeriesLimits",
    "WidthChangeError",
    "check_crystal_padding",
    "check_image_features",
    "check_time_series_tokens",
    "resolve_input_width",
    "row_major_patches",
    "siglip2_patch_positions",
    "validate_cached_crystals",
    "validate_dna_spans",
    "validate_images",
    "validate_time_series",
]
