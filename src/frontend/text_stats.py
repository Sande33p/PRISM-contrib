"""Text input-embedding statistics for the ``match_text_*`` projector modes.

``ModalityProjector`` (``src/modules/projector.py``) has two distribution-matching
normalization modes. ``match_text_stats`` standardizes a batch's per-row L2 norms
(mean and unbiased std) and rescales them to ``text_norm_mean`` and
``text_norm_std``; ``match_text_elemstats`` standardizes each row over its
features (mean and unbiased std) and rescales it to ``text_elem_mean`` and
``text_elem_std``. Both then clamp row norms to ``[norm_clip_min,
norm_clip_max]``. PR #21 fixes these at its OLMo-1B values
(:data:`LEGACY_AR_TEXT_STATS`), which stay the AR and constructor defaults.

This module resolves the same statistics from a backend's own ordinary text
input embeddings, as the backend injects them:

* Rows come from the backend's ``embed_tokens`` (its input table) in its dtype,
  multiplied by the injection scale: the factor the backend applies between
  ``embed_tokens`` and the point where observation rows are inserted. Neither
  registered backend applies one (:data:`INJECTION_SCALES` records 1.0, meaning
  no scale). U2 v1 places ``F.embedding`` rows and projected rows side by side
  in ``inputs_embeds`` and runs the layers on them unscaled; the Nemotron adapter
  feeds ``encoder.embed_tokens`` rows and continuous rows to the released
  Ministral encoder, which uses ``inputs_embeds`` as its first hidden state.
* Reserved IDs (special, role and marker tokens; the mask and EOS IDs are added
  by :func:`resolve_backend_text_stats`) and padding IDs (pad tokens and table
  rows beyond the tokenizer) are excluded. Every remaining row is *ordinary*.
* ``norm_mean`` and ``norm_std`` are the mean and unbiased std of the ordinary
  rows' L2 norms, so ``match_text_stats`` maps a batch of all ordinary rows onto
  itself before clipping. ``elem_mean`` and ``elem_std`` are the means over
  ordinary rows of each row's feature mean and unbiased feature std: the single
  target pair closest in squared error to leaving every ordinary row unchanged
  under ``match_text_elemstats``.
* Statistics are accumulated in float64 on the CPU in a fixed chunk order, so a
  recomputation is bit-identical and never depends on earlier calls.

Results are cached by :class:`TextStatsKey` (backend, checkpoint, template,
scale, dtype). Backbone-specific calibration is the separately labeled
ablation: resolved statistics carry :data:`CALIBRATION_LABEL`, the legacy values
:data:`LEGACY_LABEL`.

:func:`summarize_norms` records a norm distribution (count, mean, std,
quantiles) and refuses non-finite and degenerate rows;
:func:`record_norm_distributions` pairs projected rows with a backend's native
distribution. This module imports torch only.
"""

from __future__ import annotations

import hashlib
import math
import operator
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import torch
from torch import Tensor

#: Label of statistics resolved from a backbone's own text table (an ablation arm).
CALIBRATION_LABEL: Final = "backbone_text_calibration"

#: Label of the fixed PR #21 values.
LEGACY_LABEL: Final = "legacy_ar_defaults"

#: Factor between each registered backend's ``embed_tokens`` and its injection
#: point. 1.0 means the backend applies no scale (see the module docstring).
INJECTION_SCALES: Final = MappingProxyType({"u2_native": 1.0, "nemotron_diffusion": 1.0})

#: Probabilities of the quantiles a :class:`NormSummary` records (linear
#: interpolation between order statistics, as ``torch.quantile``).
QUANTILE_PROBS: Final = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)

#: Table rows embedded per call while resolving statistics.
DEFAULT_CHUNK_ROWS: Final = 4096

#: Relative tolerance under which all rows count as one collapsed row.
COLLAPSE_RTOL: Final = 1e-6


class TextStatsError(ValueError):
    """Base class of the text-statistics errors."""


class NonFiniteFeatureError(TextStatsError):
    """Raised when a row entering a statistic holds a NaN or an infinity."""


class DegenerateFeatureError(TextStatsError):
    """Raised for an all-zero row, a constant row, or rows collapsed to one row."""


class TextStatsKeyConflictError(TextStatsError):
    """Raised when a cache key is reused with another vocabulary or exclusion set."""


class TextStatsClipError(TextStatsError):
    """Raised when norm clip bounds cannot hold the resolved norm mean."""


def injection_scale(backend: str) -> float:
    """Return a registered backend's injection scale (1.0: no scale applied).

    Raises:
        TextStatsError: for a backend without a recorded scale; there is no
            default.
    """
    try:
        return INJECTION_SCALES[backend]
    except KeyError:
        raise TextStatsError(
            f"no recorded injection scale for backend {backend!r}; "
            f"known backends are {sorted(INJECTION_SCALES)}"
        ) from None


def _name(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise TextStatsError(f"{field_name} must be a trimmed nonempty string")
    return value


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TextStatsError(f"{field_name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise TextStatsError(f"{field_name} must be finite; got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class TextStatsKey:
    """Identity of one resolved statistics entry.

    Attributes:
        backend: Registered backend name (``u2_native``, ``nemotron_diffusion``).
        checkpoint: Checkpoint identity, ``<model_id>@<revision>`` for a backend.
        template: Identity of the tokenizer and chat template that define the
            reserved IDs (a backend's ``tokenizer_digest`` by default).
        scale: Injection scale multiplied onto the table rows (> 0).
        dtype: Torch dtype name of the rows at injection (``bfloat16``, ...);
            aliases such as ``float`` are stored under the canonical name.
    """

    backend: str
    checkpoint: str
    template: str
    scale: float
    dtype: str

    def __post_init__(self) -> None:
        for field_name in ("backend", "checkpoint", "template"):
            _name(getattr(self, field_name), field_name)
        scale = _finite_float(self.scale, "scale")
        if scale <= 0.0:
            raise TextStatsError(f"scale must be > 0; got {self.scale!r}")
        object.__setattr__(self, "scale", scale)
        dtype = getattr(torch, _name(self.dtype, "dtype"), None)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TextStatsError(f"dtype must name a floating torch dtype; got {self.dtype!r}")
        # Aliases ("float", "half") become canonical names, so one dtype is one key.
        object.__setattr__(self, "dtype", _dtype_name(dtype))

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return the key's dtype as a ``torch.dtype``."""
        return getattr(torch, self.dtype)


@dataclass(frozen=True, slots=True)
class LegacyTextStats:
    """Fixed ``match_text_*`` values (PR #21's OLMo-1B constants)."""

    norm_mean: float
    norm_std: float
    elem_mean: float
    elem_std: float
    norm_clip_min: float
    norm_clip_max: float
    label: str = LEGACY_LABEL

    def projector_kwargs(self) -> dict[str, float]:
        """Return the six ``ModalityProjector`` keyword arguments."""
        return {
            "text_norm_mean": self.norm_mean,
            "text_norm_std": self.norm_std,
            "text_elem_mean": self.elem_mean,
            "text_elem_std": self.elem_std,
            "norm_clip_min": self.norm_clip_min,
            "norm_clip_max": self.norm_clip_max,
        }


#: The legacy AR values (``ModelConfig`` and ``ModalityProjector`` defaults).
LEGACY_AR_TEXT_STATS: Final = LegacyTextStats(
    norm_mean=0.25,
    norm_std=0.05,
    elem_mean=0.0,
    elem_std=0.006,
    norm_clip_min=0.1,
    norm_clip_max=0.5,
)


@dataclass(frozen=True, slots=True)
class NormSummary:
    """Distribution of per-row L2 norms.

    Attributes:
        count: Number of rows summarized (>= 1).
        mean: Mean norm.
        std: Unbiased std of the norms (0.0 for a single row).
        quantiles: ``(probability, value)`` pairs at :data:`QUANTILE_PROBS`.
    """

    count: int
    mean: float
    std: float
    quantiles: tuple[tuple[float, float], ...]

    @property
    def min(self) -> float:
        """Return the smallest norm."""
        return self.quantiles[0][1]

    @property
    def max(self) -> float:
        """Return the largest norm."""
        return self.quantiles[-1][1]

    def quantile(self, probability: float) -> float:
        """Return a recorded quantile; only :data:`QUANTILE_PROBS` are stored."""
        for prob, value in self.quantiles:
            if prob == probability:
                return value
        raise TextStatsError(f"quantile {probability!r} is not recorded; use {QUANTILE_PROBS}")

    def as_dict(self) -> dict[str, float | int]:
        """Return a flat mapping for logs and reports."""
        out: dict[str, float | int] = {"count": self.count, "mean": self.mean, "std": self.std}
        for prob, value in self.quantiles:
            out[f"q{prob:g}"] = value
        return out


def _summary(norms: Tensor) -> NormSummary:
    """Summarize a 1-D float64 CPU tensor of norms."""
    count = int(norms.numel())
    std = float(norms.std()) if count > 1 else 0.0
    probs = torch.tensor(QUANTILE_PROBS, dtype=torch.float64)
    values = torch.quantile(norms, probs)
    quantiles = tuple(
        (prob, float(value)) for prob, value in zip(QUANTILE_PROBS, values.tolist(), strict=True)
    )
    return NormSummary(count=count, mean=float(norms.mean()), std=std, quantiles=quantiles)


def _check_rows(rows: Tensor, labels: Tensor, what: str) -> None:
    """Refuse non-finite, all-zero and constant float64 rows (labels name them)."""
    bad = ~torch.isfinite(rows).all(dim=1)
    if bool(bad.any()):
        first = int(labels[torch.nonzero(bad)[0, 0]])
        raise NonFiniteFeatureError(f"{what} row {first} is not finite")
    zero = (rows == 0).all(dim=1)
    if bool(zero.any()):
        first = int(labels[torch.nonzero(zero)[0, 0]])
        raise DegenerateFeatureError(
            f"{what} row {first} is all zero (exclude padding or unused rows)"
        )
    constant = rows.amax(dim=1) == rows.amin(dim=1)
    if bool(constant.any()):
        first = int(labels[torch.nonzero(constant)[0, 0]])
        raise DegenerateFeatureError(f"{what} row {first} is constant")


def _same_as(rows: Tensor, first: Tensor) -> bool:
    return bool(((rows - first).abs() <= COLLAPSE_RTOL * first.abs()).all())


def _float64_rows(rows: Tensor, valid: Tensor | None, what: str) -> tuple[Tensor, Tensor]:
    """Return the valid rows of ``[..., D]`` as float64 CPU ``[n, D]`` plus their indices."""
    if not isinstance(rows, Tensor) or not rows.is_floating_point():
        raise TextStatsError(f"{what} must be a floating torch.Tensor")
    if rows.ndim < 2 or rows.shape[-1] < 2:
        raise TextStatsError(f"{what} must have shape [..., D] with D >= 2")
    if rows.is_meta:
        raise TextStatsError(f"{what} cannot be a meta tensor")
    flat = rows.detach().reshape(-1, rows.shape[-1])
    if valid is None:
        index = torch.arange(flat.shape[0])
    else:
        if not isinstance(valid, Tensor) or valid.dtype != torch.bool:
            raise TextStatsError("valid must be a bool tensor (True marks a usable row)")
        if tuple(valid.shape) != tuple(rows.shape[:-1]):
            raise TextStatsError(
                f"valid must have shape {tuple(rows.shape[:-1])}; got {tuple(valid.shape)}"
            )
        index = torch.nonzero(valid.detach().reshape(-1).cpu(), as_tuple=False).squeeze(1)
    if index.numel() == 0:
        raise TextStatsError(f"{what} has no valid rows")
    kept = flat.to(device="cpu", dtype=torch.float64).index_select(0, index)
    return kept, index


def summarize_norms(
    rows: Tensor, valid: Tensor | None = None, *, what: str = "rows"
) -> NormSummary:
    """Summarize the per-row L2 norms of ``[..., D]`` features.

    Args:
        rows: Floating features, last dimension ``D >= 2``. Read only.
        valid: Optional bool mask over the leading dimensions; True marks a
            usable row. Invalid rows are ignored entirely.
        what: Name used in error messages.

    Returns:
        The :class:`NormSummary` of the valid rows (computed in float64).

    Raises:
        NonFiniteFeatureError: if a valid row holds a NaN or an infinity.
        DegenerateFeatureError: if a valid row is all zero or constant, or two
            or more valid rows are identical within :data:`COLLAPSE_RTOL`.
        TextStatsError: for malformed inputs or no valid rows.
    """
    kept, index = _float64_rows(rows, valid, what)
    _check_rows(kept, index, what)
    if kept.shape[0] > 1 and _same_as(kept, kept[0]):
        raise DegenerateFeatureError(f"{what}: all {kept.shape[0]} valid rows are identical")
    return _summary(kept.norm(dim=1))


def _token_ids(values: Iterable[int], vocab_size: int, what: str) -> frozenset[int]:
    ids: set[int] = set()
    for value in values:
        if isinstance(value, bool):
            raise TextStatsError(f"{what} must hold integer token IDs; got {value!r}")
        try:
            token = operator.index(value)
        except TypeError:
            raise TextStatsError(f"{what} must hold integer token IDs; got {value!r}") from None
        if not 0 <= token < vocab_size:
            raise TextStatsError(f"{what} ID {token} is outside [0, {vocab_size})")
        ids.add(token)
    return frozenset(ids)


@dataclass(frozen=True, slots=True)
class _Exclusion:
    vocab_size: int
    reserved: frozenset[int]
    padding: frozenset[int]

    @classmethod
    def build(
        cls, vocab_size: object, reserved_ids: Iterable[int], padding_ids: Iterable[int]
    ) -> _Exclusion:
        if type(vocab_size) is not int or vocab_size < 1:
            raise TextStatsError(f"vocab_size must be an integer >= 1; got {vocab_size!r}")
        if isinstance(reserved_ids, str | bytes) or isinstance(padding_ids, str | bytes):
            raise TextStatsError("reserved_ids and padding_ids must be iterables of token IDs")
        return cls(
            vocab_size,
            _token_ids(reserved_ids, vocab_size, "reserved_ids"),
            _token_ids(padding_ids, vocab_size, "padding_ids"),
        )

    @property
    def excluded(self) -> frozenset[int]:
        return self.reserved | self.padding

    @property
    def digest(self) -> str:
        reserved = ",".join(str(i) for i in sorted(self.reserved))
        padding = ",".join(str(i) for i in sorted(self.padding))
        body = f"vocab={self.vocab_size}|reserved={reserved}|padding={padding}"
        return hashlib.sha256(body.encode()).hexdigest()

    def ordinary_ids(self) -> Tensor:
        keep = torch.ones(self.vocab_size, dtype=torch.bool)
        if self.excluded:
            keep[torch.tensor(sorted(self.excluded), dtype=torch.long)] = False
        return torch.nonzero(keep, as_tuple=False).squeeze(1)


@dataclass(frozen=True, slots=True)
class TextEmbeddingStats:
    """``match_text_*`` statistics resolved from one backend's text table.

    Attributes:
        key: The cache key the values belong to.
        norm_mean: Mean L2 norm of the ordinary rows.
        norm_std: Unbiased std of those norms.
        elem_mean: Mean over ordinary rows of each row's feature mean.
        elem_std: Mean over ordinary rows of each row's unbiased feature std.
        norms: Full norm distribution of the ordinary rows.
        vocab_size: Rows in the table.
        width: Row width (the backend input width).
        ordinary_count: Rows used.
        reserved_count: Distinct reserved IDs excluded.
        padding_count: Distinct padding IDs excluded (may overlap reserved).
        exclusion_digest: SHA-256 of the vocabulary size and the reserved and
            padding ID sets.
        label: :data:`CALIBRATION_LABEL`.
    """

    key: TextStatsKey
    norm_mean: float
    norm_std: float
    elem_mean: float
    elem_std: float
    norms: NormSummary
    vocab_size: int
    width: int
    ordinary_count: int
    reserved_count: int
    padding_count: int
    exclusion_digest: str
    label: str = CALIBRATION_LABEL

    def native_norm_range(self) -> tuple[float, float]:
        """Return ``(min, max)`` of the ordinary rows' norms."""
        return (self.norms.min, self.norms.max)

    def projector_kwargs(self, *, norm_clip: tuple[float, float] | None = None) -> dict[str, float]:
        """Return the six ``ModalityProjector`` keyword arguments.

        Args:
            norm_clip: ``(norm_clip_min, norm_clip_max)``. ``None`` uses the
                native norm range, so projected norms stay where ordinary
                text rows lie. Explicit bounds must satisfy
                ``0 < min < norm_mean < max``.

        Raises:
            TextStatsClipError: for bounds that cannot hold the norm mean.
        """
        low, high = self.native_norm_range() if norm_clip is None else norm_clip
        low = _finite_float(low, "norm_clip_min")
        high = _finite_float(high, "norm_clip_max")
        if not 0.0 < low < self.norm_mean < high:
            raise TextStatsClipError(
                f"norm clip [{low}, {high}] must satisfy 0 < min < {self.norm_mean} < max "
                f"(the resolved text norm mean for {self.key.backend})"
            )
        return {
            "text_norm_mean": self.norm_mean,
            "text_norm_std": self.norm_std,
            "text_elem_mean": self.elem_mean,
            "text_elem_std": self.elem_std,
            "norm_clip_min": low,
            "norm_clip_max": high,
        }

    def provenance(self) -> Mapping[str, str]:
        """Return string metadata naming the calibration and its inputs."""
        return MappingProxyType(
            {
                "label": self.label,
                "backend": self.key.backend,
                "checkpoint": self.key.checkpoint,
                "template": self.key.template,
                "scale": repr(self.key.scale),
                "dtype": self.key.dtype,
                "vocab_size": str(self.vocab_size),
                "ordinary_count": str(self.ordinary_count),
                "reserved_count": str(self.reserved_count),
                "padding_count": str(self.padding_count),
                "exclusion_digest": self.exclusion_digest,
            }
        )


def compute_text_stats(
    embed: Callable[[Tensor], Tensor],
    *,
    key: TextStatsKey,
    vocab_size: int,
    reserved_ids: Iterable[int],
    padding_ids: Iterable[int],
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> TextEmbeddingStats:
    """Compute ``match_text_*`` statistics from a text embedding function.

    Args:
        embed: Maps a 1-D long tensor of IDs to ``[n, D]`` rows (for example a
            backend's ``embed_tokens``). Called under ``torch.no_grad()`` on
            ordinary IDs in increasing order, ``chunk_rows`` at a time.
        key: The entry's identity; its ``scale`` multiplies every row (a Python
            float multiply in the rows' dtype) and its ``dtype`` must be the
            rows' dtype.
        vocab_size: Number of table rows.
        reserved_ids: Special, role and marker token IDs to exclude.
        padding_ids: Pad token IDs and unused table rows to exclude.
        chunk_rows: Rows per ``embed`` call.

    Returns:
        The resolved :class:`TextEmbeddingStats`.

    Raises:
        NonFiniteFeatureError: for a non-finite ordinary row.
        DegenerateFeatureError: for an all-zero or constant ordinary row, or
            ordinary rows that are all identical.
        TextStatsError: for malformed arguments or embedding outputs.
    """
    if not isinstance(key, TextStatsKey):
        raise TextStatsError("key must be a TextStatsKey")
    if not callable(embed):
        raise TextStatsError("embed must be callable")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise TextStatsError(f"chunk_rows must be an integer >= 1; got {chunk_rows!r}")
    exclusion = _Exclusion.build(vocab_size, reserved_ids, padding_ids)
    ids = exclusion.ordinary_ids()
    if ids.numel() < 2:
        raise TextStatsError("at least two ordinary (non-reserved, non-padding) IDs are needed")

    width: int | None = None
    first: Tensor | None = None
    collapsed = True
    norms: list[Tensor] = []
    means: list[Tensor] = []
    stds: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, int(ids.numel()), chunk_rows):
            chunk = ids[start : start + chunk_rows]
            rows = embed(chunk)
            if not isinstance(rows, Tensor) or rows.ndim != 2 or rows.shape[0] != chunk.numel():
                raise TextStatsError(f"embed must return [n, D] rows for {chunk.numel()} IDs")
            if _dtype_name(rows.dtype) != key.dtype:
                raise TextStatsError(
                    f"embedding rows have dtype {_dtype_name(rows.dtype)}; the key says {key.dtype}"
                )
            if width is None:
                width = int(rows.shape[1])
                if width < 2:
                    raise TextStatsError("embedding rows need width >= 2")
            elif rows.shape[1] != width:
                raise TextStatsError("embed returned rows of different widths")
            rows64 = (rows.detach() * key.scale).to(device="cpu", dtype=torch.float64)
            _check_rows(rows64, chunk, "text embedding")
            if first is None:
                first = rows64[0].clone()
            if collapsed:
                collapsed = _same_as(rows64, first)
            norms.append(rows64.norm(dim=1))
            means.append(rows64.mean(dim=1))
            stds.append(rows64.std(dim=1))
    if collapsed:
        raise DegenerateFeatureError(f"all {ids.numel()} ordinary text rows are identical")
    assert width is not None
    norm = torch.cat(norms)
    summary = _summary(norm)
    return TextEmbeddingStats(
        key=key,
        norm_mean=summary.mean,
        norm_std=summary.std,
        elem_mean=float(torch.cat(means).mean()),
        elem_std=float(torch.cat(stds).mean()),
        norms=summary,
        vocab_size=exclusion.vocab_size,
        width=width,
        ordinary_count=int(ids.numel()),
        reserved_count=len(exclusion.reserved),
        padding_count=len(exclusion.padding),
        exclusion_digest=exclusion.digest,
    )


class TextStatsCache:
    """Resolved statistics keyed by :class:`TextStatsKey`.

    Each key owns one entry; entries are never shared, merged or updated. A
    hit returns the stored entry without calling ``embed``; reusing a key with a
    different vocabulary size or exclusion set raises
    :class:`TextStatsKeyConflictError` instead of returning stale values.
    """

    def __init__(self) -> None:
        """Create an empty cache."""
        self._entries: dict[TextStatsKey, TextEmbeddingStats] = {}

    def __len__(self) -> int:
        """Return the number of entries."""
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        """Return True when ``key`` has an entry."""
        return key in self._entries

    def get(self, key: TextStatsKey) -> TextEmbeddingStats | None:
        """Return the entry for ``key`` or None."""
        return self._entries.get(key)

    def keys(self) -> tuple[TextStatsKey, ...]:
        """Return the keys in insertion order."""
        return tuple(self._entries)

    def clear(self) -> None:
        """Drop every entry."""
        self._entries.clear()

    def resolve(
        self,
        key: TextStatsKey,
        embed: Callable[[Tensor], Tensor],
        *,
        vocab_size: int,
        reserved_ids: Iterable[int],
        padding_ids: Iterable[int],
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
    ) -> TextEmbeddingStats:
        """Return the entry for ``key``, computing it on a miss.

        Arguments are those of :func:`compute_text_stats`.

        Raises:
            TextStatsKeyConflictError: if ``key`` is cached with another
                vocabulary size or exclusion set.
        """
        if not isinstance(key, TextStatsKey):
            raise TextStatsError("key must be a TextStatsKey")
        reserved = tuple(reserved_ids)
        padding = tuple(padding_ids)
        cached = self._entries.get(key)
        if cached is not None:
            exclusion = _Exclusion.build(vocab_size, reserved, padding)
            if (cached.vocab_size, cached.exclusion_digest) != (
                exclusion.vocab_size,
                exclusion.digest,
            ):
                raise TextStatsKeyConflictError(
                    f"key {key} is cached with another vocabulary size or exclusion set"
                )
            return cached
        stats = compute_text_stats(
            embed,
            key=key,
            vocab_size=vocab_size,
            reserved_ids=reserved,
            padding_ids=padding,
            chunk_rows=chunk_rows,
        )
        self._entries[key] = stats
        return stats


def reserved_ids_from_tokenizer(tokenizer: Any) -> frozenset[int]:
    """Collect a tokenizer's reserved IDs without importing transformers.

    Unions whichever of these exist: ``all_special_ids`` and the keys of
    ``added_tokens_decoder`` (an HF tokenizer's special tokens and every token
    it adds, which includes role and marker tokens), ``special_ids`` (the
    Nemotron adapter's codec: special added tokens only) and the values of a
    ``special_token_ids`` mapping (U2's bound tokenizer). A codec that exposes
    only its special IDs does not report non-special markers such as
    ``<think>``; pass those to the resolver as well.

    Raises:
        TextStatsError: if the tokenizer exposes none of them.
    """
    found = False
    ids: set[int] = set()
    for name in ("all_special_ids", "added_tokens_decoder", "special_ids"):
        values = getattr(tokenizer, name, None)
        if values is not None:
            found = True
            ids.update(int(i) for i in values)
    mapping = getattr(tokenizer, "special_token_ids", None)
    if mapping is not None:
        found = True
        ids.update(int(i) for i in mapping.values())
    if not found:
        raise TextStatsError(
            "tokenizer exposes no all_special_ids, added_tokens_decoder, special_ids or "
            "special_token_ids"
        )
    return frozenset(ids)


def resolve_backend_text_stats(
    backend: Any,
    *,
    cache: TextStatsCache,
    reserved_ids: Iterable[int],
    padding_ids: Iterable[int],
    template: str | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> TextEmbeddingStats:
    """Resolve statistics for a constructed backend through its ``embed_tokens``.

    Args:
        backend: A :class:`src.backends.execution.LanguageBackend`.
        cache: Where the entry is looked up and stored.
        reserved_ids: The backend tokenizer's special, role and marker IDs; the
            identity's mask and EOS IDs are always added.
        padding_ids: Pad IDs and table rows beyond the tokenizer.
        template: Template identity; defaults to the identity's tokenizer digest.
        chunk_rows: Rows per ``embed_tokens`` call.

    Returns:
        The cached or newly computed :class:`TextEmbeddingStats`. The key is
        ``(backend, <model_id>@<revision>, template, injection_scale(backend),
        dtype of embed_tokens rows)``.
    """
    identity = backend.identity
    reserved = set(reserved_ids)
    reserved.update((identity.mask_token_id, *identity.eos_token_ids))
    padding = tuple(padding_ids)
    exclusion = _Exclusion.build(identity.vocab_size, reserved, padding)
    ordinary = exclusion.ordinary_ids()
    if ordinary.numel() < 2:
        raise TextStatsError("at least two ordinary (non-reserved, non-padding) IDs are needed")
    with torch.no_grad():
        probe = backend.embed_tokens(ordinary[:1])
    key = TextStatsKey(
        backend=identity.backend,
        checkpoint=f"{identity.model_id}@{identity.revision}",
        template=identity.tokenizer_digest if template is None else template,
        scale=injection_scale(identity.backend),
        dtype=_dtype_name(probe.dtype),
    )
    return cache.resolve(
        key,
        backend.embed_tokens,
        vocab_size=identity.vocab_size,
        reserved_ids=reserved,
        padding_ids=padding,
        chunk_rows=chunk_rows,
    )


@dataclass(frozen=True, slots=True)
class NormDistributionRecord:
    """Projected-versus-native norm distributions for one input source."""

    source: str
    key: TextStatsKey
    native: NormSummary
    projected: NormSummary

    @property
    def mean_ratio(self) -> float:
        """Return projected mean norm over native mean norm."""
        return self.projected.mean / self.native.mean

    def as_dict(self) -> dict[str, float | int | str]:
        """Return a flat mapping (``native/...``, ``projected/...``) for logs."""
        out: dict[str, float | int | str] = {
            "source": self.source,
            "backend": self.key.backend,
            "mean_ratio": self.mean_ratio,
        }
        for side, summary in (("native", self.native), ("projected", self.projected)):
            for name, value in summary.as_dict().items():
                out[f"{side}/{name}"] = value
        return out


def record_norm_distributions(
    projected: Tensor,
    native: TextEmbeddingStats,
    *,
    source: str,
    valid: Tensor | None = None,
) -> NormDistributionRecord:
    """Record projected rows' norm distribution next to the native text one.

    Args:
        projected: Projected ``[..., W]`` rows with ``W`` the backend width.
            Read only (no graph is built or changed).
        native: The backend's resolved text statistics.
        source: Name of the input (for example a modality or instance ID).
        valid: Optional bool mask over the leading dimensions (True = usable).

    Raises:
        NonFiniteFeatureError: for non-finite valid projected rows.
        DegenerateFeatureError: for all-zero, constant or collapsed projected rows.
        TextStatsError: for a width other than the native table's.
    """
    if not isinstance(native, TextEmbeddingStats):
        raise TextStatsError("native must be TextEmbeddingStats")
    _name(source, "source")
    if not isinstance(projected, Tensor) or projected.ndim < 2:
        raise TextStatsError("projected must be a [..., W] tensor")
    if projected.shape[-1] != native.width:
        raise TextStatsError(
            f"projected width {projected.shape[-1]} differs from the native width {native.width}"
        )
    summary = summarize_norms(projected, valid, what=f"projected {source}")
    return NormDistributionRecord(
        source=source, key=native.key, native=native.norms, projected=summary
    )


__all__ = (
    "CALIBRATION_LABEL",
    "COLLAPSE_RTOL",
    "DEFAULT_CHUNK_ROWS",
    "INJECTION_SCALES",
    "LEGACY_AR_TEXT_STATS",
    "LEGACY_LABEL",
    "QUANTILE_PROBS",
    "DegenerateFeatureError",
    "LegacyTextStats",
    "NonFiniteFeatureError",
    "NormDistributionRecord",
    "NormSummary",
    "TextEmbeddingStats",
    "TextStatsCache",
    "TextStatsClipError",
    "TextStatsError",
    "TextStatsKey",
    "TextStatsKeyConflictError",
    "compute_text_stats",
    "injection_scale",
    "record_norm_distributions",
    "reserved_ids_from_tokenizer",
    "resolve_backend_text_stats",
    "summarize_norms",
)
