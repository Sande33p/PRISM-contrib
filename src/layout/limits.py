"""Pre-allocation budgets for v2 packs and generation requests.

A backend compiler describes what a pack will hold with small integer budgets
(:class:`SampleBudget`, :class:`InstanceBudget`, :class:`AnswerBudget`,
:class:`GenerationBudget`) and calls :func:`preflight_pack`,
:func:`preflight_generation` or :func:`preflight_nemotron` **before** it
allocates a tensor. A preflight computes every count and byte total from those
integers alone, compares it with the configured
:class:`~src.layout.plan.LayoutLimitsV2` ceiling (or a named memory ceiling)
and returns a :class:`PreflightReport` of calculated versus allowed values, or
raises :class:`LayoutLimitError`, which names each exceeded limit and by how
much. This module is pure Python: it imports no torch and allocates nothing.

Counting rules:

* A sample's **prompt rows** are its prompt text tokens (role delimiters and
  template rows included), its prompt marker rows and its valid observation
  rows. Invalid observation rows never enter the sequence, but the frontend
  allocates them, so they count toward projected bytes.
* An answer of ``n`` natural tokens (its stop marker included) held in ``c``
  copies, ``t`` of which carry an absorbing tail to a multiple of the block
  size ``b``, with ``m`` marker rows per copy, takes
  ``c * (n + m) + t * ((-n) % b)`` physical rows and
  ``n + m + ((-n) % b if t else 0)`` logical positions (clean copies reuse the
  noisy copy's positions). U2 v1 training is ``c = 2`` (noisy and clean),
  ``t = 1`` (the noisy copy) and ``m = 1`` (the begin-of-answer marker);
  Nemotron joint SFT is ``c = 2`` and ``t = 0``.
* A packed pack has one row of the summed sample rows, padded to ``pad_to`` or
  up to a multiple of ``pad_multiple``. A padded batch has ``B`` rows of the
  longest sample, padded the same way, so it takes ``B * L`` physical rows.
  Padding is never free: it counts toward the physical rows and the mask.
* A dense mask is sized from the actual pack (``L * L`` elements per row of
  the pack), never from a model's position limit. A model position limit, when
  given, is checked as its own ceiling on logical positions; it is not a tested
  pack size.
* A generation request of ``n`` response tokens with block size ``b`` and
  ``s`` denoiser calls per block needs ``ceil(n / b)`` blocks, a rounded-up
  extent of ``ceil(n / b) * b`` rows, ``ceil(n / b) * s`` denoising calls and
  commits at most ``n`` tokens.
* Nemotron reservations are separate items (:func:`nemotron_reservations`):
  the rounded-up generation extent, prefill KV, the extent's KV, block logits
  and any dual-stream workspace, from the model's layers, KV heads, head
  dimension, hidden size, vocabulary and dtypes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from .plan import LayoutLimitsV2

#: The reviewed U2 v1 ceilings, repeated here so this module stays free of
#: torch: ``MAX_PREFIX_ROWS`` and ``MAX_PACK_PREFIX_ROWS`` in
#: ``src/backends/u2_native.py`` and ``MAX_COMPILED_POSITIONS`` in
#: ``src/data/diffusion_batch.py``. A v2 configuration may exceed them.
V1_MAX_PREFIX_ROWS: Final = 273
V1_MAX_PACK_ROWS: Final = 768
#: U2 v1's ``MAX_REQUEST_PREFIX_BYTES`` (2 MiB).
V1_MAX_REQUEST_PREFIX_BYTES: Final = 2 * 1024 * 1024

#: Element sizes in bytes by dtype name (a ``torch.dtype`` is accepted through
#: its string form, ``"torch.float32"``).
DTYPE_BYTES: Final = MappingProxyType(
    {
        "float64": 8,
        "float32": 4,
        "fp32": 4,
        "float16": 2,
        "fp16": 2,
        "half": 2,
        "bfloat16": 2,
        "bf16": 2,
        "int64": 8,
        "int32": 4,
        "int16": 2,
        "int8": 1,
        "uint8": 1,
        "bool": 1,
    }
)

Packing = Literal["packed", "padded"]
_PACKINGS = ("packed", "padded")


def _count(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    return value


def dtype_bytes(dtype: object) -> int:
    """Return the element size in bytes of a dtype name such as ``"float32"`` or ``"bf16"``."""
    name = str(dtype).removeprefix("torch.")
    try:
        return DTYPE_BYTES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {dtype!r}; known: {sorted(DTYPE_BYTES)}") from None


def round_up(value: int, multiple: int) -> int:
    """Return the smallest multiple of ``multiple`` that is at least ``value``."""
    _count(value, "value")
    _count(multiple, "multiple", minimum=1)
    return -(-value // multiple) * multiple


def projection_bytes(rows: int, width: int, itemsize: int) -> int:
    """Return the bytes of a dense ``[rows, width]`` projection with ``itemsize``-byte elements."""
    return _count(rows, "rows") * _count(width, "width") * _count(itemsize, "itemsize", minimum=1)


def dense_mask_bytes(rows: int, *, batch: int = 1, itemsize: int = 1) -> int:
    """Return the bytes of ``batch`` dense ``[rows, rows]`` masks (``itemsize`` 1 for bool)."""
    rows = _count(rows, "rows")
    return _count(batch, "batch", minimum=1) * rows * rows * _count(itemsize, "itemsize", minimum=1)


# ----------------------------------------------------------------------------
# Checks, reports and the overflow error
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LimitCheck:
    """One calculated value against its ceiling.

    Attributes:
        limit: The ceiling's name: a :class:`LayoutLimitsV2` field or a named
            memory ceiling.
        scope: What was measured: ``"pack"``, ``"sample <id>"`` or ``"request"``.
        calculated: The value the layout needs.
        allowed: The configured ceiling.
    """

    limit: str
    scope: str
    calculated: int
    allowed: int

    @property
    def ok(self) -> bool:
        """Return True when the calculated value fits the ceiling."""
        return self.calculated <= self.allowed

    @property
    def excess(self) -> int:
        """Return how far the calculated value is over the ceiling (0 when it fits)."""
        return max(0, self.calculated - self.allowed)

    def describe(self) -> str:
        """Return ``"<scope>: <limit> <calculated> of <allowed> allowed (...)"``."""
        status = "ok" if self.ok else f"over by {self.excess:,}"
        return (
            f"{self.scope}: {self.limit} {self.calculated:,} of {self.allowed:,} allowed ({status})"
        )


class LayoutLimitError(ValueError):
    """Raised before allocation when a calculated budget exceeds its ceiling.

    Attributes:
        failures: Every failing :class:`LimitCheck`, in check order.
        limit: The first failing limit's name.
        scope: The first failing check's scope.
        calculated: The first failing check's calculated value.
        allowed: The first failing check's ceiling.
        excess: How far the first failing check is over its ceiling.
    """

    def __init__(self, failures: Sequence[LimitCheck]) -> None:
        """Build the error from the failing checks (at least one)."""
        self.failures = tuple(failures)
        if not self.failures:
            raise ValueError("LayoutLimitError needs at least one failing check")
        first = self.failures[0]
        self.limit = first.limit
        self.scope = first.scope
        self.calculated = first.calculated
        self.allowed = first.allowed
        self.excess = first.excess
        super().__init__(
            "layout preflight refused before allocation: "
            + "; ".join(check.describe() for check in self.failures)
        )


@dataclass(frozen=True, slots=True)
class PreflightReport:
    """Calculated versus allowed values of one preflight; nothing was allocated.

    Attributes:
        checks: Every check, in order.
        usage: Every computed count and byte total, checked or not.
    """

    checks: tuple[LimitCheck, ...]
    usage: Mapping[str, int]

    @property
    def failures(self) -> tuple[LimitCheck, ...]:
        """Return the failing checks."""
        return tuple(check for check in self.checks if not check.ok)

    @property
    def ok(self) -> bool:
        """Return True when every check fits."""
        return not self.failures

    def check(self, limit: str, scope: str | None = None) -> LimitCheck:
        """Return the check of ``limit`` (and ``scope`` when several exist)."""
        found = [c for c in self.checks if c.limit == limit and (scope is None or c.scope == scope)]
        if len(found) != 1:
            raise KeyError(f"{len(found)} checks named {limit!r} with scope {scope!r}")
        return found[0]

    def raise_for_overflow(self) -> None:
        """Raise :class:`LayoutLimitError` when any check fails."""
        if self.failures:
            raise LayoutLimitError(self.failures)

    def describe(self) -> str:
        """Return one line per check, then the unchecked usage values."""
        lines = [check.describe() for check in self.checks]
        lines += [f"usage {name} = {value:,}" for name, value in self.usage.items()]
        return "\n".join(lines)


def _finish(
    checks: list[LimitCheck], usage: dict[str, int], raise_on_overflow: bool
) -> PreflightReport:
    report = PreflightReport(tuple(checks), MappingProxyType(dict(usage)))
    if raise_on_overflow:
        report.raise_for_overflow()
    return report


# ----------------------------------------------------------------------------
# Pack budgets
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InstanceBudget:
    """One observation instance as the frontend will allocate it.

    Attributes:
        rows: Allocated projected rows ``M``, invalid (padding) rows included.
        valid_rows: Rows placed in the sequence (``1..rows``); absent evidence
            has no slot, so it has no budget either.
        width: Projected row width ``W`` (the backend input width).
        itemsize: Bytes per element (4 for FP32).
        modality: The observation modality, for reports.
    """

    rows: int
    valid_rows: int
    width: int
    itemsize: int
    modality: str = "observation"

    def __post_init__(self) -> None:
        _count(self.rows, "rows", minimum=1)
        _count(self.valid_rows, "valid_rows", minimum=1)
        if self.valid_rows > self.rows:
            raise ValueError(f"valid_rows {self.valid_rows} exceeds rows {self.rows}")
        _count(self.width, "width", minimum=1)
        _count(self.itemsize, "itemsize", minimum=1)
        if not isinstance(self.modality, str) or not self.modality:
            raise ValueError("modality must be a nonempty string")

    @property
    def projected_bytes(self) -> int:
        """Return the bytes of the allocated ``[rows, width]`` projection."""
        return projection_bytes(self.rows, self.width, self.itemsize)

    @classmethod
    def from_record(cls, record: object) -> InstanceBudget:
        """Return the budget of an ``ObservationRecord`` (read, never copied).

        Reads ``num_rows``, ``valid_count``, ``width``, ``modality`` and the
        element size of ``values``.
        """
        values = getattr(record, "values", None)
        element_size = getattr(values, "element_size", None)
        if element_size is None:
            raise ValueError("record must be an ObservationRecord with tensor values")
        return cls(
            rows=int(record.num_rows),  # type: ignore[attr-defined]
            valid_rows=int(record.valid_count),  # type: ignore[attr-defined]
            width=int(record.width),  # type: ignore[attr-defined]
            itemsize=int(element_size()),
            modality=str(record.modality),  # type: ignore[attr-defined]
        )


@dataclass(frozen=True, slots=True)
class AnswerBudget:
    """One answer stream of a sample and its physical copies.

    Attributes:
        tokens: Natural answer tokens, the stop marker included.
        block_size: Answer block size; tailed copies round up to it.
        copies: Physical copies of the natural answer (U2 training: noisy and
            clean, so 2).
        tailed_copies: Copies padded with an absorbing tail to a block multiple
            (U2: the noisy copy, so 1). At most ``copies``.
        marker_rows: Structural rows each copy adds (U2: the begin-of-answer
            marker, so 1).
    """

    tokens: int
    block_size: int = 1
    copies: int = 1
    tailed_copies: int = 0
    marker_rows: int = 0

    def __post_init__(self) -> None:
        _count(self.tokens, "tokens")
        _count(self.block_size, "block_size", minimum=1)
        _count(self.copies, "copies", minimum=1)
        _count(self.tailed_copies, "tailed_copies")
        if self.tailed_copies > self.copies:
            raise ValueError(f"tailed_copies {self.tailed_copies} exceeds copies {self.copies}")
        _count(self.marker_rows, "marker_rows")

    @property
    def tail_rows(self) -> int:
        """Return the rows of one absorbing tail: up to the next block multiple."""
        return (-self.tokens) % self.block_size

    @property
    def extent(self) -> int:
        """Return the rounded-up answer extent (tokens plus one tail)."""
        return self.tokens + self.tail_rows

    @property
    def physical_rows(self) -> int:
        """Return every row of every copy: natural tokens, markers and tails."""
        return self.copies * (self.tokens + self.marker_rows) + self.tailed_copies * self.tail_rows

    @property
    def logical_positions(self) -> int:
        """Return the answer's logical positions; copies share one set."""
        return self.tokens + self.marker_rows + (self.tail_rows if self.tailed_copies else 0)


@dataclass(frozen=True, slots=True)
class SampleBudget:
    """Pre-allocation counts of one sample (conversation) in a pack.

    Attributes:
        sample_id: The sample's ID in the pack.
        prompt_tokens: Prompt text tokens, role delimiters and template rows
            included.
        instances: The observation instances in the prompt.
        prompt_marker_rows: Structural rows the compiler adds in the prompt
            (for example modality boundary markers).
        answers: The answer streams (one per supervised or generated turn).
    """

    sample_id: int
    prompt_tokens: int
    instances: tuple[InstanceBudget, ...] = ()
    prompt_marker_rows: int = 0
    answers: tuple[AnswerBudget, ...] = ()

    def __post_init__(self) -> None:
        _count(self.sample_id, "sample_id")
        _count(self.prompt_tokens, "prompt_tokens")
        _count(self.prompt_marker_rows, "prompt_marker_rows")
        if not isinstance(self.instances, tuple) or any(
            type(item) is not InstanceBudget for item in self.instances
        ):
            raise ValueError("instances must be a tuple of InstanceBudget")
        if not isinstance(self.answers, tuple) or any(
            type(item) is not AnswerBudget for item in self.answers
        ):
            raise ValueError("answers must be a tuple of AnswerBudget")

    @property
    def observation_rows(self) -> int:
        """Return the valid observation rows placed in the prompt."""
        return sum(item.valid_rows for item in self.instances)

    @property
    def prompt_rows(self) -> int:
        """Return text tokens, prompt markers and valid observation rows."""
        return self.prompt_tokens + self.prompt_marker_rows + self.observation_rows

    @property
    def answer_rows(self) -> int:
        """Return the physical rows of every answer copy, markers and tails included."""
        return sum(answer.physical_rows for answer in self.answers)

    @property
    def physical_rows(self) -> int:
        """Return the sample's physical rows before pack padding."""
        return self.prompt_rows + self.answer_rows

    @property
    def logical_positions(self) -> int:
        """Return the sample's logical positions (prompt and answer extents)."""
        return self.prompt_rows + sum(answer.logical_positions for answer in self.answers)

    @property
    def projected_bytes(self) -> int:
        """Return the allocated bytes of the sample's projected observations."""
        return sum(item.projected_bytes for item in self.instances)


@dataclass(frozen=True, slots=True)
class PackShape:
    """The physical shape of a pack: ``batch_rows`` rows of ``row_length``.

    Attributes:
        batch_rows: 1 for a packed pack, ``B`` for a padded batch.
        row_length: Physical rows per batch row, padding included.
        content_rows: Rows the samples fill.
        padding_rows: Rows of padding.
    """

    batch_rows: int
    row_length: int
    content_rows: int
    padding_rows: int

    @property
    def physical_rows(self) -> int:
        """Return every physical row of the pack, padding included."""
        return self.batch_rows * self.row_length


def pack_shape(
    samples: Sequence[SampleBudget],
    *,
    packing: Packing = "packed",
    pad_multiple: int = 1,
    pad_to: int | None = None,
) -> PackShape:
    """Return the physical shape of a pack before anything is allocated.

    Raises:
        ValueError: on invalid arguments.
        LayoutLimitError: if ``pad_to`` is shorter than the content; the pack
            is never truncated.
    """
    if packing not in _PACKINGS:
        raise ValueError(f"packing must be one of {list(_PACKINGS)}; got {packing!r}")
    if not isinstance(samples, Sequence) or not samples:
        raise ValueError("samples must be a nonempty sequence of SampleBudget")
    if any(type(sample) is not SampleBudget for sample in samples):
        raise ValueError("samples must contain only SampleBudget")
    _count(pad_multiple, "pad_multiple", minimum=1)
    if pad_to is not None:
        _count(pad_to, "pad_to", minimum=1)
    rows = [sample.physical_rows for sample in samples]
    content = sum(rows)
    if packing == "packed":
        needed, batch_rows = content, 1
    else:
        needed, batch_rows = max(rows), len(rows)
    if pad_to is not None:
        if pad_to < needed:
            raise LayoutLimitError(
                [
                    LimitCheck(
                        "pad_to", "pack row" if packing == "padded" else "pack", needed, pad_to
                    )
                ]
            )
        length = pad_to
    else:
        length = round_up(needed, pad_multiple)
    return PackShape(batch_rows, length, content, batch_rows * length - content)


def preflight_pack(
    samples: Sequence[SampleBudget],
    limits: LayoutLimitsV2,
    *,
    packing: Packing = "packed",
    pad_multiple: int = 1,
    pad_to: int | None = None,
    mask_itemsize: int = 1,
    max_mask_bytes: int | None = None,
    model_position_limit: int | None = None,
    raise_on_overflow: bool = True,
) -> PreflightReport:
    """Check a pack against the v2 limits before allocating it.

    Checks, in order: ``max_samples``, ``max_instances`` and (per sample)
    ``max_prompt_rows`` and ``max_logical_positions``, then the pack's
    ``max_physical_rows`` (markers, copies, tails and padding included) and
    ``max_projected_bytes``, then the optional dense-mask ceiling
    ``max_mask_bytes`` (sized by the actual pack) and the optional
    ``model_position_limit`` per sample.

    Args:
        samples: The pack's samples, in pack order (unique sample IDs).
        limits: The configured v2 ceilings.
        packing: ``"packed"`` (one row) or ``"padded"`` (``B`` rows).
        pad_multiple: Pad each row up to a multiple of this.
        pad_to: Pad each row to exactly this length instead.
        mask_itemsize: Bytes per dense-mask element (1 for bool).
        max_mask_bytes: Optional ceiling on the dense mask's bytes.
        model_position_limit: Optional model position limit; checked against
            each sample's logical positions, never used as a pack size.
        raise_on_overflow: Raise :class:`LayoutLimitError` on any failure
            (otherwise the report lists the failures).

    Returns:
        The report of calculated versus allowed values.
    """
    if type(limits) is not LayoutLimitsV2:
        raise ValueError("limits must be a LayoutLimitsV2")
    _count(mask_itemsize, "mask_itemsize", minimum=1)
    if max_mask_bytes is not None:
        _count(max_mask_bytes, "max_mask_bytes", minimum=1)
    if model_position_limit is not None:
        _count(model_position_limit, "model_position_limit", minimum=1)
    shape = pack_shape(samples, packing=packing, pad_multiple=pad_multiple, pad_to=pad_to)
    seen: set[int] = set()
    for sample in samples:
        if sample.sample_id in seen:
            raise ValueError(f"sample_id {sample.sample_id} appears twice in the pack")
        seen.add(sample.sample_id)

    instances = sum(len(sample.instances) for sample in samples)
    projected = sum(sample.projected_bytes for sample in samples)
    mask = dense_mask_bytes(shape.row_length, batch=shape.batch_rows, itemsize=mask_itemsize)
    checks = [
        LimitCheck("max_samples", "pack", len(samples), limits.max_samples),
        LimitCheck("max_instances", "pack", instances, limits.max_instances),
    ]
    for sample in samples:
        scope = f"sample {sample.sample_id}"
        checks.append(
            LimitCheck("max_prompt_rows", scope, sample.prompt_rows, limits.max_prompt_rows)
        )
        checks.append(
            LimitCheck(
                "max_logical_positions",
                scope,
                sample.logical_positions,
                limits.max_logical_positions,
            )
        )
    checks.append(
        LimitCheck("max_physical_rows", "pack", shape.physical_rows, limits.max_physical_rows)
    )
    checks.append(LimitCheck("max_projected_bytes", "pack", projected, limits.max_projected_bytes))
    if max_mask_bytes is not None:
        checks.append(LimitCheck("max_mask_bytes", "pack", mask, max_mask_bytes))
    if model_position_limit is not None:
        for sample in samples:
            checks.append(
                LimitCheck(
                    "model_position_limit",
                    f"sample {sample.sample_id}",
                    sample.logical_positions,
                    model_position_limit,
                )
            )

    text_rows = sum(sample.prompt_tokens for sample in samples)
    observation_rows = sum(sample.observation_rows for sample in samples)
    marker_rows = sum(
        sample.prompt_marker_rows + sum(a.copies * a.marker_rows for a in sample.answers)
        for sample in samples
    )
    answer_copy_rows = sum(a.copies * a.tokens for sample in samples for a in sample.answers)
    tail_rows = sum(a.tailed_copies * a.tail_rows for sample in samples for a in sample.answers)
    breakdown = text_rows + observation_rows + marker_rows + answer_copy_rows + tail_rows
    if breakdown + shape.padding_rows != shape.physical_rows:
        raise AssertionError("pack row breakdown does not add up")  # pragma: no cover
    usage = {
        "samples": len(samples),
        "instances": instances,
        "max_sample_prompt_rows": max(sample.prompt_rows for sample in samples),
        "max_sample_logical_positions": max(sample.logical_positions for sample in samples),
        "text_rows": text_rows,
        "observation_rows": observation_rows,
        "marker_rows": marker_rows,
        "answer_copy_rows": answer_copy_rows,
        "tail_rows": tail_rows,
        "content_rows": shape.content_rows,
        "padding_rows": shape.padding_rows,
        "batch_rows": shape.batch_rows,
        "row_length": shape.row_length,
        "physical_rows": shape.physical_rows,
        "projected_bytes": projected,
        "mask_bytes": mask,
    }
    return _finish(checks, usage, raise_on_overflow)


# ----------------------------------------------------------------------------
# Generation budgets
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GenerationBudget:
    """One generation request's block-diffusion budget.

    Attributes:
        response_tokens: Requested response length (maximum new tokens).
        block_size: Tokens decoded per block.
        steps_per_block: Denoiser forward calls per block (an upper bound for
            threshold samplers).
    """

    response_tokens: int
    block_size: int
    steps_per_block: int

    def __post_init__(self) -> None:
        _count(self.response_tokens, "response_tokens")
        _count(self.block_size, "block_size", minimum=1)
        _count(self.steps_per_block, "steps_per_block", minimum=1)

    @property
    def blocks(self) -> int:
        """Return ``ceil(response_tokens / block_size)``."""
        return -(-self.response_tokens // self.block_size)

    @property
    def extent_rows(self) -> int:
        """Return the rounded-up generation extent: whole blocks."""
        return self.blocks * self.block_size

    @property
    def denoising_calls(self) -> int:
        """Return the denoiser forward calls: ``steps_per_block`` per block."""
        return self.blocks * self.steps_per_block

    @property
    def committed_tokens(self) -> int:
        """Return the most answer tokens the request can commit."""
        return self.response_tokens


def preflight_generation(
    request: GenerationBudget,
    limits: LayoutLimitsV2,
    *,
    prompt_rows: int | None = None,
    model_position_limit: int | None = None,
    raise_on_overflow: bool = True,
) -> PreflightReport:
    """Check a generation request against the v2 limits before allocating it.

    Checks ``max_generation_blocks``, ``max_denoising_calls`` and
    ``max_committed_tokens``; with ``prompt_rows`` also ``max_prompt_rows``
    and ``max_logical_positions`` (prompt rows plus the rounded-up extent);
    with ``model_position_limit`` also that ceiling on the same positions.
    """
    if type(request) is not GenerationBudget:
        raise ValueError("request must be a GenerationBudget")
    if type(limits) is not LayoutLimitsV2:
        raise ValueError("limits must be a LayoutLimitsV2")
    checks = [
        LimitCheck(
            "max_generation_blocks", "request", request.blocks, limits.max_generation_blocks
        ),
        LimitCheck(
            "max_denoising_calls", "request", request.denoising_calls, limits.max_denoising_calls
        ),
        LimitCheck(
            "max_committed_tokens", "request", request.committed_tokens, limits.max_committed_tokens
        ),
    ]
    usage = {
        "blocks": request.blocks,
        "extent_rows": request.extent_rows,
        "denoising_calls": request.denoising_calls,
        "committed_tokens": request.committed_tokens,
    }
    if prompt_rows is not None:
        _count(prompt_rows, "prompt_rows")
        positions = prompt_rows + request.extent_rows
        checks.append(LimitCheck("max_prompt_rows", "request", prompt_rows, limits.max_prompt_rows))
        checks.append(
            LimitCheck("max_logical_positions", "request", positions, limits.max_logical_positions)
        )
        usage["prompt_rows"] = prompt_rows
        usage["logical_positions"] = positions
        if model_position_limit is not None:
            _count(model_position_limit, "model_position_limit", minimum=1)
            checks.append(
                LimitCheck("model_position_limit", "request", positions, model_position_limit)
            )
    elif model_position_limit is not None:
        raise ValueError("model_position_limit needs prompt_rows")
    return _finish(checks, usage, raise_on_overflow)


# ----------------------------------------------------------------------------
# Nemotron reservations
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecoderShape:
    """Model dimensions for the KV, logits and workspace formulas.

    Attributes:
        layers: Decoder layers.
        kv_heads: Key and value heads per layer.
        head_dim: Head dimension.
        hidden_size: Hidden width.
        vocab_size: Vocabulary size (logits width).
        itemsize: Bytes per KV and activation element (2 for bf16).
        logits_itemsize: Bytes per logit (4 for FP32 logits).
    """

    layers: int
    kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    itemsize: int
    logits_itemsize: int = 4

    def __post_init__(self) -> None:
        for item in fields(self):
            _count(getattr(self, item.name), item.name, minimum=1)

    @property
    def kv_bytes_per_row(self) -> int:
        """Return the K and V bytes of one row across every layer."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.itemsize

    @classmethod
    def from_config(cls, config: Mapping[str, object], *, logits_itemsize: int = 4) -> DecoderShape:
        """Read a released ``config.json`` mapping.

        Uses ``num_hidden_layers``, ``num_key_value_heads`` (default
        ``num_attention_heads``), ``head_dim`` (default ``hidden_size //
        num_attention_heads``), ``hidden_size``, ``vocab_size`` and
        ``torch_dtype`` (or ``dtype``).
        """
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")

        def get(name: str) -> int:
            value = config.get(name)
            if type(value) is not int:
                raise ValueError(f"config field {name!r} must be an integer; got {value!r}")
            return value

        heads = get("num_attention_heads")
        hidden = get("hidden_size")
        kv_heads = config.get("num_key_value_heads", heads)
        head_dim = config.get("head_dim", hidden // heads if heads else 0)
        dtype = config.get("torch_dtype", config.get("dtype"))
        if dtype is None:
            raise ValueError("config needs torch_dtype or dtype")
        return cls(
            layers=get("num_hidden_layers"),
            kv_heads=_count(kv_heads, "num_key_value_heads", minimum=1),
            head_dim=_count(head_dim, "head_dim", minimum=1),
            hidden_size=hidden,
            vocab_size=get("vocab_size"),
            itemsize=dtype_bytes(dtype),
            logits_itemsize=logits_itemsize,
        )

    @classmethod
    def from_released_code(cls, code_dir: str | Path, *, logits_itemsize: int = 4) -> DecoderShape:
        """Read ``config.json`` in a released code folder (a local read; nothing is fetched)."""
        path = Path(code_dir) / "config.json"
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        return cls.from_config(config, logits_itemsize=logits_itemsize)


@dataclass(frozen=True, slots=True)
class NemotronReservations:
    """Separate Nemotron memory reservations of one request, in rows and bytes.

    Attributes:
        extent_rows: The rounded-up generation extent (whole blocks).
        prefill_kv_bytes: K and V of the causal multimodal prefill.
        extent_kv_bytes: K and V cache rows for the extent, filled on commit.
        block_logits_bytes: Logits of one block for the batch.
        dual_stream_bytes: Workspace of a second (noisy) stream, if any.
    """

    extent_rows: int
    prefill_kv_bytes: int
    extent_kv_bytes: int
    block_logits_bytes: int
    dual_stream_bytes: int

    @property
    def total_bytes(self) -> int:
        """Return the sum of every byte reservation."""
        return (
            self.prefill_kv_bytes
            + self.extent_kv_bytes
            + self.block_logits_bytes
            + self.dual_stream_bytes
        )


def nemotron_reservations(
    shape: DecoderShape,
    *,
    prompt_rows: int,
    response_tokens: int,
    block_size: int,
    batch: int = 1,
    dual_stream_rows: int = 0,
) -> NemotronReservations:
    """Return Nemotron's reservations, each computed separately.

    Formulas (``kv_row = 2 * layers * kv_heads * head_dim * itemsize``):

    * extent rows = ``ceil(response_tokens / block_size) * block_size``;
    * prefill KV = ``batch * prompt_rows * kv_row``;
    * extent KV = ``batch * extent_rows * kv_row``;
    * block logits = ``batch * block_size * vocab_size * logits_itemsize``
      (none when nothing is generated);
    * dual-stream workspace = ``batch * dual_stream_rows * (hidden_size *
      itemsize + kv_row)``: the second stream's input rows and their keys and
      values in every layer.
    """
    if type(shape) is not DecoderShape:
        raise ValueError("shape must be a DecoderShape")
    _count(prompt_rows, "prompt_rows")
    _count(response_tokens, "response_tokens")
    _count(block_size, "block_size", minimum=1)
    _count(batch, "batch", minimum=1)
    _count(dual_stream_rows, "dual_stream_rows")
    extent = -(-response_tokens // block_size) * block_size
    kv_row = shape.kv_bytes_per_row
    logits = batch * block_size * shape.vocab_size * shape.logits_itemsize if extent else 0
    return NemotronReservations(
        extent_rows=extent,
        prefill_kv_bytes=batch * prompt_rows * kv_row,
        extent_kv_bytes=batch * extent * kv_row,
        block_logits_bytes=logits,
        dual_stream_bytes=batch * dual_stream_rows * (shape.hidden_size * shape.itemsize + kv_row),
    )


@dataclass(frozen=True, slots=True)
class ReservationCeilings:
    """Configured ceilings of the separate Nemotron reservations (positive integers)."""

    max_extent_rows: int
    max_prefill_kv_bytes: int
    max_extent_kv_bytes: int
    max_block_logits_bytes: int
    max_dual_stream_bytes: int
    max_total_bytes: int

    def __post_init__(self) -> None:
        for item in fields(self):
            _count(getattr(self, item.name), item.name, minimum=1)


def preflight_nemotron(
    reservations: NemotronReservations,
    ceilings: ReservationCeilings,
    *,
    raise_on_overflow: bool = True,
) -> PreflightReport:
    """Check each Nemotron reservation, and their total, against its own ceiling."""
    if type(reservations) is not NemotronReservations:
        raise ValueError("reservations must be NemotronReservations")
    if type(ceilings) is not ReservationCeilings:
        raise ValueError("ceilings must be ReservationCeilings")
    pairs = (
        ("max_extent_rows", reservations.extent_rows),
        ("max_prefill_kv_bytes", reservations.prefill_kv_bytes),
        ("max_extent_kv_bytes", reservations.extent_kv_bytes),
        ("max_block_logits_bytes", reservations.block_logits_bytes),
        ("max_dual_stream_bytes", reservations.dual_stream_bytes),
        ("max_total_bytes", reservations.total_bytes),
    )
    checks = [LimitCheck(name, "request", value, getattr(ceilings, name)) for name, value in pairs]
    usage = {name.removeprefix("max_"): value for name, value in pairs}
    return _finish(checks, usage, raise_on_overflow)
