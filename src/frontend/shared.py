"""Per-instance observation records from the shared encode-and-project step.

:class:`src.model.UnifiedTransformer` encodes and projects each modality input
with one helper, the same one PR #21's AR merge path calls. This module cuts
that batch output into one :class:`~src.frontend.observation.ObservationRecord`
per bound instance:

* image: one instance per row of a 4-D batch, or per ``image_mask`` slot of a
  padded 5-D batch, in encoder patch order;
* time series: each run of ``tokens_per_instance()`` rows of a batch row (a
  row shorter than that is one instance), so a patch never crosses a series
  boundary;
* crystal: the cached structure of each batch row, its right-padded valid
  prefix (``cached_orb_lengths``);
* DNA: each ``dna_reference`` / ``dna_variant`` span, through the one ``dna``
  encoder and projector, with its own validity (the attention mask) and role.

The caller binds every instance to its plan slot with a :class:`SlotBinding`.
Record values are views of the projected batch, so autograd is intact; rows
the encoder or collator marks as padding are ``valid=False`` with
``projected_rows=-1``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args

import torch
from torch import Tensor

from ..backends.execution import Role
from ..layout.plan import ObservationSlot, SlotPlan
from .observation import (
    DNA_SEQUENCE_ROLES,
    OBSERVATION_MODALITIES,
    AbsentObservationError,
    ObservationRecord,
)
from .widths import encoder_identity, selected_input_path

#: Encoder and projector keys the shared frontend covers.
FRONTEND_MODALITIES: tuple[str, ...] = ("image", "time_series", "crystal", "dna")

_ROLES = frozenset(get_args(Role))


def _index(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0; got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class SlotBinding:
    """Binds one encoded instance to its observation slot.

    Attributes:
        row: Batch row of the modality input that holds the instance. Rows
            need not be samples: two series of one sample may be two rows.
        modality: Observation modality (``image``, ``time_series``,
            ``crystal``, ``dna``, ``dna_reference`` or ``dna_variant``).
        ordinal: Instance index within the row: the ``image_mask`` slot of a
            5-D image batch or the series run of a time-series row; else 0.
        slot: The plan slot the record fills.
        role: Chat role of the turn that holds the slot.
    """

    row: int
    modality: str
    ordinal: int
    slot: ObservationSlot
    role: str

    def __post_init__(self) -> None:
        _index(self.row, "row")
        _index(self.ordinal, "ordinal")
        if type(self.modality) is not str or self.modality not in OBSERVATION_MODALITIES:
            raise ValueError(
                f"modality must be one of {list(OBSERVATION_MODALITIES)}; got {self.modality!r}"
            )
        if type(self.slot) is not ObservationSlot:
            raise ValueError("slot must be an ObservationSlot")
        if type(self.role) is not str or self.role not in _ROLES:
            raise ValueError(f"role must be one of {sorted(_ROLES)}; got {self.role!r}")

    @property
    def source(self) -> tuple[str, int, int]:
        """Return ``(modality, row, ordinal)``, the encoded instance's address."""
        return (self.modality, self.row, self.ordinal)


def bindings_from_plan(
    plan: SlotPlan, sources: Mapping[tuple[int, str], tuple[str, int, int]]
) -> tuple[SlotBinding, ...]:
    """Bind every slot of a plan to its encoded instance.

    Args:
        plan: The batch's slot plan.
        sources: ``(sample_id, instance_id)`` -> ``(modality, row, ordinal)``.

    Returns:
        Bindings in plan slot order, each with its turn's role.

    Raises:
        ValueError: if a slot has no source or a source has no slot.
    """
    remaining = dict(sources)
    bindings = []
    for conversation in plan.conversations:
        for turn in conversation.turns:
            for slot in turn.slots:
                address = (slot.sample_id, slot.instance_id)
                if address not in remaining:
                    raise ValueError(f"no encoded source for slot {slot.key}")
                modality, row, ordinal = remaining.pop(address)
                bindings.append(
                    SlotBinding(
                        row=row, modality=modality, ordinal=ordinal, slot=slot, role=turn.role
                    )
                )
    if remaining:
        raise ValueError(f"sources without a slot: {sorted(remaining)}")
    return tuple(bindings)


def instance_rows_for(rows: int, budget: int) -> int:
    """Return the rows of one instance in a row of ``rows`` encoded rows.

    ``budget`` is the encoder's ``tokens_per_instance()``. A row no longer than
    the budget is one instance; a longer row must hold whole instances.

    Raises:
        ValueError: on a nonpositive budget or a row that is not a whole
            number of instances.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError(f"tokens_per_instance must be an integer >= 1; got {budget!r}")
    if rows <= budget:
        return rows
    if rows % budget:
        raise ValueError(f"{rows} encoded rows are not a whole number of {budget}-row instances")
    return budget


def dna_input_validity(encoder_input: object) -> Tensor | None:
    """Return the bool validity of a DNA encoder input's attention mask, if any.

    The mask is read the way :class:`src.encoders.dna.DNAEncoder` reads it
    (``[B, 1, T]`` is squeezed); 1 marks a usable token.
    """
    if not (isinstance(encoder_input, dict) or hasattr(encoder_input, "keys")):
        return None
    if "attention_mask" not in encoder_input:  # type: ignore[operator]
        return None
    mask = encoder_input["attention_mask"]  # type: ignore[index]
    if not isinstance(mask, Tensor):
        mask = torch.stack(mask) if isinstance(mask, list) else torch.tensor(mask)
    if mask.dim() == 3 and mask.shape[1] == 1:
        mask = mask.squeeze(1)
    return mask.detach().to(torch.bool)


@dataclass(frozen=True, eq=False)
class EncodedModality:
    """One modality's shared-step output for a whole batch.

    Attributes:
        modality: Observation modality the instances carry.
        projected: Floating ``[B, R, D]`` projected rows, autograd intact.
        valid: Bool ``[B, R]``; True marks a usable row.
        instance_rows: Rows per instance; ``R`` must be a multiple of it.
            None with ``lengths``.
        lengths: For variable-length instances (crystal), int ``[B]`` valid
            prefix lengths; each row then holds one instance of that length.
        provenance: Metadata copied into every record.
    """

    modality: str
    projected: Tensor
    valid: Tensor
    instance_rows: int | None = None
    lengths: Tensor | None = None
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in OBSERVATION_MODALITIES:
            raise ValueError(f"unknown observation modality {self.modality!r}")
        if not isinstance(self.projected, Tensor) or self.projected.ndim != 3:
            raise ValueError(f"{self.modality} projected rows must be a [B, R, D] tensor")
        if not self.projected.is_floating_point():
            raise ValueError(f"{self.modality} projected rows must be floating point")
        batch, rows = int(self.projected.shape[0]), int(self.projected.shape[1])
        if (
            not isinstance(self.valid, Tensor)
            or self.valid.dtype != torch.bool
            or tuple(self.valid.shape) != (batch, rows)
        ):
            raise ValueError(f"{self.modality} validity must be bool with shape {(batch, rows)}")
        if self.valid.device != self.projected.device:
            raise ValueError(f"{self.modality} validity and rows must be on one device")
        if self.lengths is None:
            if type(self.instance_rows) is not int or self.instance_rows < 1:
                raise ValueError(f"{self.modality} instance_rows must be an integer >= 1")
            if rows % self.instance_rows:
                raise ValueError(
                    f"{self.modality}: {rows} rows are not a whole number of "
                    f"{self.instance_rows}-row instances"
                )
            return
        if self.instance_rows is not None:
            raise ValueError(f"{self.modality}: give instance_rows or lengths, not both")
        lengths = self.lengths
        if not isinstance(lengths, Tensor) or tuple(lengths.shape) != (batch,):
            raise ValueError(f"{self.modality} lengths must have shape [{batch}]")
        prefix = torch.arange(rows, device=self.valid.device).unsqueeze(0) < lengths.to(
            self.valid.device
        ).unsqueeze(1)
        if not torch.equal(prefix, self.valid):
            raise ValueError(f"{self.modality} valid rows must be the right-padded prefix")

    @property
    def batch_size(self) -> int:
        """Return ``B``."""
        return int(self.projected.shape[0])

    @property
    def instances_per_row(self) -> int:
        """Return how many instances each batch row holds."""
        if self.lengths is not None:
            return 1
        assert self.instance_rows is not None
        return int(self.projected.shape[1]) // self.instance_rows

    def span(self, row: int, ordinal: int) -> tuple[int, int]:
        """Return the ``[start, stop)`` rows of an instance."""
        if self.lengths is not None:
            return (0, int(self.lengths[row]))
        assert self.instance_rows is not None
        start = ordinal * self.instance_rows
        return (start, start + self.instance_rows)

    def is_present(self, row: int, ordinal: int) -> bool:
        """Return True when the instance has at least one valid row."""
        start, stop = self.span(row, ordinal)
        return stop > start and bool(self.valid[row, start:stop].any())


def _blocks_by_modality(blocks: Iterable[EncodedModality]) -> dict[str, EncodedModality]:
    by_modality: dict[str, EncodedModality] = {}
    for block in blocks:
        if block.modality in by_modality:
            raise ValueError(f"two encoded blocks for {block.modality!r}")
        by_modality[block.modality] = block
    return by_modality


def build_observation_records(
    blocks: Iterable[EncodedModality],
    bindings: Sequence[SlotBinding],
    *,
    output_width: int,
    empty: Iterable[str] = (),
) -> tuple[ObservationRecord, ...]:
    """Cut encoded blocks into one record per binding.

    Args:
        blocks: One :class:`EncodedModality` per encoded observation modality.
        bindings: Where each instance goes; every present instance must be
            bound exactly once.
        output_width: The backend input width every block must have.
        empty: Modalities whose input held no valid instance at all (a 5-D
            image batch with every slot padded).

    Returns:
        Records in ``bindings`` order.

    Raises:
        AbsentObservationError: if a binding names an instance with no valid
            row, or a modality with no valid input.
        ValueError: on a width mismatch, an unknown or duplicate binding, a
            binding past the encoded batch, or present evidence left unbound.
    """
    by_modality = _blocks_by_modality(blocks)
    empty = frozenset(empty)
    for block in by_modality.values():
        if int(block.projected.shape[-1]) != output_width:
            raise ValueError(
                f"{block.modality} rows are {int(block.projected.shape[-1])} wide; "
                f"the backend takes {output_width}"
            )

    sources: set[tuple[str, int, int]] = set()
    keys: set[tuple[int, int, int, str]] = set()
    for binding in bindings:
        if type(binding) is not SlotBinding:
            raise ValueError("bindings must contain only SlotBinding instances")
        if binding.source in sources:
            raise ValueError(f"instance {binding.source} is bound twice")
        if binding.slot.key in keys:
            raise ValueError(f"slot {binding.slot.key} is bound twice")
        sources.add(binding.source)
        keys.add(binding.slot.key)
        if binding.modality not in by_modality:
            if binding.modality in empty:
                raise AbsentObservationError(
                    f"slot {binding.slot.key}: the {binding.modality} input has no valid instance"
                )
            raise ValueError(f"slot {binding.slot.key}: no {binding.modality} input was encoded")
        block = by_modality[binding.modality]
        if binding.row >= block.batch_size or binding.ordinal >= block.instances_per_row:
            raise ValueError(
                f"slot {binding.slot.key}: {binding.modality} row {binding.row} instance "
                f"{binding.ordinal} is outside the encoded batch "
                f"({block.batch_size} rows of {block.instances_per_row})"
            )
        if not block.is_present(binding.row, binding.ordinal):
            raise AbsentObservationError(
                f"slot {binding.slot.key}: {binding.modality} row {binding.row} instance "
                f"{binding.ordinal} has no valid rows; leave it out of the plan"
            )

    for modality, block in by_modality.items():
        for row in range(block.batch_size):
            for ordinal in range(block.instances_per_row):
                if (modality, row, ordinal) not in sources and block.is_present(row, ordinal):
                    raise ValueError(
                        f"{modality} row {row} instance {ordinal} holds evidence but no slot"
                    )

    records = []
    for binding in bindings:
        block = by_modality[binding.modality]
        start, stop = block.span(binding.row, binding.ordinal)
        values = block.projected[binding.row, start:stop]
        valid = block.valid[binding.row, start:stop].clone()
        positions = torch.arange(stop - start, device=valid.device, dtype=torch.int64)
        projected_rows = torch.where(valid, positions, torch.full_like(positions, -1))
        provenance = dict(block.provenance)
        provenance.update(
            batch_row=str(binding.row),
            instance_ordinal=str(binding.ordinal),
            instance_rows=str(stop - start),
        )
        records.append(
            ObservationRecord(
                sample_id=binding.slot.sample_id,
                turn_id=binding.slot.turn_id,
                slot=binding.slot.slot,
                modality=binding.modality,
                instance_id=binding.slot.instance_id,
                role=binding.role,
                values=values,
                valid=valid,
                projected_rows=projected_rows,
                provenance=provenance,
            )
        )
    return tuple(records)


def frontend_provenance(
    model: Any, encoder_key: str, modality: str, *, source_width: int, output_width: int
) -> dict[str, str]:
    """Return the provenance every record of one encoded block carries."""
    encoder = model.encoders[encoder_key]
    frozen = bool(getattr(model, "_encoder_frozen_cache", {}).get(encoder_key, False))
    provenance = {
        "encoder": encoder_key,
        "encoder_class": type(encoder).__name__,
        "encoder_id": encoder_identity(encoder_key, model.config),
        "encoder_frozen": "true" if frozen else "false",
        "projector": encoder_key,
        "projector_class": type(model.projectors[encoder_key]).__name__,
        "input_width": str(int(source_width)),
        "output_width": str(int(output_width)),
    }
    path = selected_input_path(encoder_key, model.config)
    if path is not None:
        provenance["input_path"] = path
    if modality in DNA_SEQUENCE_ROLES:
        provenance["sequence_role"] = modality
    if encoder_key == "crystal":
        provenance["feature_source"] = "cached"
    return provenance


def projector_parameter_groups(model: Any) -> list[dict[str, Any]]:
    """Return one optimizer group per frontend projector with trainable weights.

    Each group is ``{"name": <projector key>, "params": [...]}``. Both DNA
    roles share the ``dna`` projector, so its weights appear in one group.
    """
    groups = []
    for key in FRONTEND_MODALITIES:
        if key not in model.projectors:
            continue
        params = [p for p in model.projectors[key].parameters() if p.requires_grad]
        if params:
            groups.append({"name": key, "params": params})
    return groups
