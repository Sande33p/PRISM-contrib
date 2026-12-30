"""U2 v2 batches: observation rows as a simple prefix before a sample's text.

This is v1's continuous-prefix layout (``u2_prefix_before_sample_text_v1``,
built by ``u2_native._assemble``) with one change of source: the prefix rows
are live :class:`~src.backends.execution.Observation` rows, already projected
to the backend input width, instead of an owned snapshot of frozen 768-wide
features that the batch projects itself. Nothing here copies, detaches,
projects or casts the rows, so gradients reach whatever produced them.

Per sample, its observation rows come first, in the given order (several
observations or modalities form one prefix), then its text rows exactly as
:func:`~src.data.diffusion_batch.compile_text_batch` built them: context,
noisy turns with their delimiters and absorbing tails, and the clean copies at
their noisy positions. Batch padding stays last. Observation rows are valid,
clean type-1 rows of their sample with turn and block ``-1``, input ``-1``, no
label and weight zero, at positions ``0..M_s-1``; valid text positions are
shifted once by ``M_s``. The attention relation is the text batch's
``attention_allowed()`` on the text rows, plus one rule: every valid row of a
sample may read that sample's observation rows (observation rows read nothing
else). With no observation rows the batch is the text batch, row for row.

U2 v2 places observations only before the first turn's text (``turn == 0``):
rows inside a rendered prompt are not part of this layout. Sizes follow v1's
768-row pack bound; v1's 273-row per-prefix bound applies to v1's frozen AION
prefixes only, and v2 limits are set elsewhere.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..backends.execution import Observation
from .diffusion_batch import (
    IGNORE_INDEX,
    MAX_COMPILED_POSITIONS,
    SCHEDULE_VERSION,
    BatchSpan,
    DenoiseBatch,
    DenoiseSample,
    OriginalPosition,
    TextTokenContract,
    compile_text_batch,
)
from .diffusion_batch import SCHEMA_VERSION as TEXT_SCHEMA_VERSION

SCHEMA_VERSION = "prism_u2_observation_batch_v2"
LAYOUT_VERSION = "u2_observation_prefix_before_sample_text_v2"
OBSERVATION_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

_TEXT_FIELDS: dict[str, torch.dtype] = {
    "input_ids": torch.long,
    "labels": torch.long,
    "valid_mask": torch.bool,
    "sample_ids": torch.long,
    "turn_ids": torch.long,
    "type_ids": torch.long,
    "block_ids": torch.long,
    "position_ids": torch.long,
    "is_clean": torch.bool,
    "corruption_mask": torch.bool,
    "supervision_mask": torch.bool,
    "loss_weights": torch.float32,
    "original_position_ids": torch.long,
}
FIELDS: dict[str, torch.dtype] = {**_TEXT_FIELDS, "observation_mask": torch.bool}


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bound = f"of at least {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"{name} must be an integer {bound}")
    return value


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return "sha256:" + digest.hexdigest()


def _tensor_bytes(tensor: Tensor) -> bytes:
    data = tensor.detach().to("cpu").contiguous().reshape(-1)
    header = f"{data.dtype}:{tuple(tensor.shape)}:".encode()
    return header + data.view(torch.uint8).numpy().tobytes()


def _bindings(*tensors: Tensor) -> tuple[Any, ...]:
    return tuple(
        (id(t), t.data_ptr(), t._version, tuple(t.shape), t.dtype, t.device) for t in tensors
    )


@dataclass(frozen=True)
class ObservationSpan:
    """Batch rows ``[start, stop)`` holding observation ``index`` of one sample."""

    sample_id: int
    index: int
    source: str
    start: int
    stop: int


@dataclass(frozen=True, eq=False)
class ObservationBatch:
    """A packed U2 v2 batch: per sample, its observation rows, then its text rows.

    Metadata tensors are 1-D CPU tensors over the ``S`` batch rows, with v1's
    names and dtypes plus ``observation_mask``. Row maps: ``text_rows[i]`` is
    the batch row of text-batch row ``i``; ``observation_rows`` lists the
    observation rows in insertion order (``observations`` in order, each one's
    rows in order); ``target_rows`` lists, ascending, the rows that get logits:
    every valid noisy type-3 text row, masked or not, as in v1.
    ``supervised_rows`` is the subset with a label. ``allowed`` is the bool
    ``[S, S]`` query-to-key relation. ``observations`` holds the caller's live
    ``Observation`` objects; their rows are never copied, and ``verify``
    rejects replaced or in-place modified rows and metadata.
    """

    input_ids: Tensor
    labels: Tensor
    valid_mask: Tensor
    sample_ids: Tensor
    turn_ids: Tensor
    type_ids: Tensor
    block_ids: Tensor
    position_ids: Tensor
    is_clean: Tensor
    corruption_mask: Tensor
    supervision_mask: Tensor
    loss_weights: Tensor
    original_position_ids: Tensor
    observation_mask: Tensor
    text_rows: Tensor
    observation_rows: Tensor
    target_rows: Tensor
    allowed: Tensor
    observations: tuple[Observation, ...]
    observation_spans: tuple[ObservationSpan, ...]
    spans: tuple[BatchSpan, ...]
    original_to_batch: tuple[OriginalPosition, ...]
    contract: TextTokenContract
    block_size: int
    seed: int
    width: int
    digest: str
    _binding: tuple[Any, ...] = field(repr=False)
    schema_version: str = SCHEMA_VERSION
    layout_version: str = LAYOUT_VERSION

    @property
    def length(self) -> int:
        """Return the number of batch rows, including observation and padding rows."""
        return int(self.input_ids.shape[0])

    @property
    def supervised_rows(self) -> Tensor:
        """Return the target rows that carry a label."""
        return self.target_rows[self.labels[self.target_rows] != IGNORE_INDEX]

    def tensors(self) -> tuple[Tensor, ...]:
        """Return every metadata tensor in digest order (not the live rows)."""
        return (
            *(getattr(self, name) for name in FIELDS),
            self.text_rows,
            self.observation_rows,
            self.target_rows,
            self.allowed,
        )

    def verify(self, *, full: bool = False) -> None:
        """Reject replaced or in-place changed tensors; ``full`` re-hashes the metadata."""
        rows = tuple(observation.rows for observation in self.observations)
        if (
            self.schema_version != SCHEMA_VERSION
            or self.layout_version != LAYOUT_VERSION
            or _bindings(*self.tensors(), *rows) != self._binding
        ):
            raise ValueError("observation batch storage changed")
        if full and _digest(self) != self.digest:
            raise ValueError("observation batch bytes changed")


def _digest(batch: ObservationBatch) -> str:
    record = {
        "schema": SCHEMA_VERSION,
        "layout": LAYOUT_VERSION,
        "text_schema": TEXT_SCHEMA_VERSION,
        "schedule": SCHEDULE_VERSION,
        "spans": [dataclasses.astuple(span) for span in batch.spans],
        "observation_spans": [dataclasses.astuple(span) for span in batch.observation_spans],
        "observations": [
            [item.source, list(item.rows.shape), str(item.rows.dtype), str(item.rows.device)]
            for item in batch.observations
        ],
        "original": [dataclasses.astuple(item) for item in batch.original_to_batch],
        "contract": dataclasses.asdict(batch.contract),
        "block_size": batch.block_size,
        "seed": batch.seed,
        "width": batch.width,
    }
    return _sha256(_canonical(record).encode(), *(_tensor_bytes(t) for t in batch.tensors()))


def _check_metadata(observation: object, width: int, *, training: bool) -> Observation:
    if type(observation) is not Observation:
        raise ValueError("observations must be Observation instances")
    rows, source = observation.rows, observation.source
    if observation.turn != 0:
        raise ValueError(
            f"observation {source!r} is attached to turn {observation.turn}; U2 v2 places "
            f"observations only as a simple prefix before the first turn's text (turn 0)"
        )
    if not isinstance(rows, Tensor) or rows.layout != torch.strided or rows.dim() != 2:
        raise ValueError(f"observation {source!r} rows must be a dense 2-D tensor")
    if rows.dtype not in OBSERVATION_DTYPES:
        raise ValueError(
            f"observation {source!r} rows have dtype {rows.dtype}; expected FP16, BF16, "
            f"FP32 or FP64"
        )
    if int(rows.shape[1]) != width:
        raise ValueError(
            f"observation {source!r} has width {int(rows.shape[1])}; the backend input width "
            f"is {width}"
        )
    if rows.shape[0] < 1:
        raise ValueError(f"observation {source!r} needs at least one row")
    if rows.device.type == "meta":
        raise ValueError(f"observation {source!r} rows are not materialized (meta device)")
    if training and rows.is_inference():
        raise ValueError(
            f"observation {source!r} rows are an inference tensor: they carry no autograd "
            f"history, so a training batch would cut the gradient to whatever produced them; "
            f"build them outside torch.inference_mode()"
        )
    return observation


def _check_finite(observation: Observation) -> None:
    if not bool(torch.isfinite(observation.rows).all()):
        raise ValueError(f"observation {observation.source!r} rows are not finite")


def check_observation(observation: object, width: int, *, training: bool) -> Observation:
    """Validate one observation for the U2 v2 prefix; return it unchanged.

    Checks the type, ``turn == 0``, a dense 2-D FP16/BF16/FP32/FP64 tensor of
    ``width`` columns with at least one row, materialized and finite values,
    and, when ``training``, that the rows are not an inference tensor. Nothing
    is copied or detached.
    """
    checked = _check_metadata(observation, width, training=training)
    _check_finite(checked)
    return checked


def _own_text(batch: object) -> DenoiseBatch:
    if type(batch) is not DenoiseBatch:
        raise ValueError("text_batch must be a DenoiseBatch")
    if batch.schema_version != TEXT_SCHEMA_VERSION or batch.schedule_version != SCHEDULE_VERSION:
        raise ValueError("unsupported text batch schema or schedule")
    if type(batch.contract) is not TextTokenContract:
        raise ValueError("text batch contract must be a TextTokenContract")
    length: int | None = None
    for name, dtype in _TEXT_FIELDS.items():
        value = getattr(batch, name)
        if (
            type(value) is not Tensor
            or value.layout != torch.strided
            or value.dtype != dtype
            or value.dim() != 1
            or value.device.type != "cpu"
            or value.requires_grad
        ):
            raise ValueError(f"text batch {name} must be a 1-D CPU {dtype} tensor")
        if length is None:
            length = int(value.shape[0])
        elif int(value.shape[0]) != length:
            raise ValueError("text batch metadata lengths differ")
    if not length:
        raise ValueError("text batch is empty")
    owned = {
        name: getattr(batch, name).detach().clone(memory_format=torch.contiguous_format)
        for name in _TEXT_FIELDS
    }
    return dataclasses.replace(batch, **owned)


def _sample_ranges(valid: list[bool], sample_ids: list[int]) -> list[tuple[int, int, int]]:
    count = sum(valid)
    if count == 0 or any(valid[i] != (i < count) for i in range(len(valid))):
        raise ValueError("valid text rows must precede padding")
    ranges: list[tuple[int, int, int]] = []
    for i in range(count):
        sample_id = sample_ids[i]
        if ranges and ranges[-1][0] == sample_id:
            ranges[-1] = (sample_id, ranges[-1][1], i + 1)
        elif any(item[0] == sample_id for item in ranges):
            raise ValueError("sample rows must be contiguous")
        else:
            ranges.append((sample_id, i, i + 1))
    return ranges


def insert_observations(
    text_batch: DenoiseBatch,
    observations_by_sample: Mapping[int, Sequence[Observation]],
    *,
    width: int,
    max_positions: int = MAX_COMPILED_POSITIONS,
) -> ObservationBatch:
    """Insert each sample's observation rows before its text, as a simple prefix.

    ``observations_by_sample`` maps a sample ID of ``text_batch`` to a tuple or
    list of observations (empty means none). The text batch is copied; the
    observation rows are referenced, never copied. Checks run in this order:
    mode and arguments, the text batch's types and row order, keys and
    observation metadata, the total length ``S_text + rows <= max_positions``,
    then finite values. Training batches are built outside inference mode.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("observation batches must be built outside inference mode")
    _integer(width, "width", 1)
    _integer(max_positions, "max_positions", 1, MAX_COMPILED_POSITIONS)
    if not isinstance(observations_by_sample, Mapping):
        raise ValueError("observations_by_sample must be a mapping of sample ID to observations")
    owned = _own_text(text_batch)
    columns = {name: getattr(owned, name).tolist() for name in _TEXT_FIELDS}
    samples = _sample_ranges(columns["valid_mask"], columns["sample_ids"])
    known = {sample_id for sample_id, _, _ in samples}
    grouped: dict[int, tuple[Observation, ...]] = {}
    devices = set()
    for key, values in observations_by_sample.items():
        if type(key) is not int:
            raise ValueError("observation keys must be integer sample IDs")
        if key not in known:
            raise ValueError(f"observations for sample {key}, which is not in the batch")
        if not isinstance(values, tuple | list):
            raise ValueError(f"observations for sample {key} must be a tuple or list")
        grouped[key] = tuple(_check_metadata(item, width, training=True) for item in values)
        devices.update(item.rows.device for item in grouped[key])
    if len(devices) > 1:
        raise ValueError("observation rows of one batch must share one device")
    count = sum(int(item.rows.shape[0]) for values in grouped.values() for item in values)
    size = len(columns["input_ids"]) + count
    if size > max_positions:
        raise ValueError(f"observation batch length {size} exceeds max_positions={max_positions}")
    for values in grouped.values():
        for item in values:
            _check_finite(item)
    return _assemble(owned, columns, samples, grouped, width)


def _assemble(
    owned: DenoiseBatch,
    text: dict[str, list[Any]],
    samples: list[tuple[int, int, int]],
    grouped: dict[int, tuple[Observation, ...]],
    width: int,
) -> ObservationBatch:
    text_length = len(text["input_ids"])
    columns: dict[str, list[Any]] = {name: [] for name in FIELDS}
    text_rows = [0] * text_length
    observation_rows: list[int] = []
    observation_spans: list[ObservationSpan] = []
    ordered: list[Observation] = []

    def add_text(i: int, shift: int) -> None:
        text_rows[i] = len(columns["input_ids"])
        for name in _TEXT_FIELDS:
            value = text[name][i]
            if name == "position_ids" and text["valid_mask"][i]:
                value += shift
            columns[name].append(value)
        columns["observation_mask"].append(False)

    for sample_id, start, stop in samples:
        shift = 0
        for index, observation in enumerate(grouped.get(sample_id, ())):
            first = len(columns["input_ids"])
            count = int(observation.rows.shape[0])
            for j in range(count):
                observation_rows.append(first + j)
                row = {
                    "input_ids": -1,
                    "labels": IGNORE_INDEX,
                    "valid_mask": True,
                    "sample_ids": sample_id,
                    "turn_ids": -1,
                    "type_ids": 1,
                    "block_ids": -1,
                    "position_ids": shift + j,
                    "is_clean": True,
                    "corruption_mask": False,
                    "supervision_mask": False,
                    "loss_weights": 0.0,
                    "original_position_ids": -1,
                    "observation_mask": True,
                }
                for name, value in row.items():
                    columns[name].append(value)
            observation_spans.append(
                ObservationSpan(sample_id, index, observation.source, first, first + count)
            )
            ordered.append(observation)
            shift += count
        for i in range(start, stop):
            add_text(i, shift)
    for i in range(samples[-1][2], text_length):
        add_text(i, 0)

    tensors = {name: torch.tensor(columns[name], dtype=FIELDS[name]) for name in FIELDS}
    size = len(columns["input_ids"])
    index = torch.tensor(text_rows, dtype=torch.long)
    allowed = torch.zeros((size, size), dtype=torch.bool)
    allowed[index[:, None], index[None, :]] = owned.attention_allowed()
    valid, observed = tensors["valid_mask"], tensors["observation_mask"]
    sample = tensors["sample_ids"]
    allowed |= valid[:, None] & observed[None, :] & (sample[:, None] == sample[None, :])
    target = valid & (tensors["type_ids"] == 3) & ~tensors["is_clean"] & ~observed
    values: dict[str, Any] = {
        **tensors,
        "text_rows": index,
        "observation_rows": torch.tensor(observation_rows, dtype=torch.long),
        "target_rows": target.nonzero().flatten(),
        "allowed": allowed,
        "observations": tuple(ordered),
        "observation_spans": tuple(observation_spans),
        "spans": tuple(
            dataclasses.replace(
                s, start=text_rows[s.start], stop=text_rows[s.start] + s.stop - s.start
            )
            for s in owned.spans
        ),
        "original_to_batch": tuple(
            dataclasses.replace(m, merged_positions=tuple(text_rows[r] for r in m.merged_positions))
            for m in owned.original_to_merged
        ),
        "contract": owned.contract,
        "block_size": owned.block_size,
        "seed": owned.seed,
        "width": width,
    }
    binding = _bindings(
        *(values[name] for name in FIELDS),
        values["text_rows"],
        values["observation_rows"],
        values["target_rows"],
        values["allowed"],
        *(item.rows for item in ordered),
    )
    draft = ObservationBatch(**values, digest="", _binding=binding)
    return dataclasses.replace(draft, digest=_digest(draft))


def compile_observation_batch(
    samples: Sequence[DenoiseSample],
    observations_by_sample: Mapping[int, Sequence[Observation]],
    *,
    contract: TextTokenContract,
    width: int,
    seed: int = 0,
    block_size: int = 32,
    max_positions: int = MAX_COMPILED_POSITIONS,
    pad_to_length: int | None = None,
) -> ObservationBatch:
    """Compile the text with v1's ``compile_text_batch``, then insert the observations.

    Corruption draws depend on the text only, so the text rows are exactly
    v1's for the same ``seed``. ``pad_to_length`` pads the text batch;
    observation rows come on top and count against ``max_positions``.
    """
    text = compile_text_batch(
        samples,
        contract=contract,
        seed=seed,
        block_size=block_size,
        max_positions=max_positions,
        pad_to_length=pad_to_length,
    )
    return insert_observations(
        text, observations_by_sample, width=width, max_positions=max_positions
    )
