"""Backend-independent observation records from the shared frontend.

An :class:`ObservationRecord` is one observation instance (one image, one time
series, one cached crystal, one DNA span) after projection to a backend's
input width. It carries the identity the slot plan uses (sample, turn, slot,
instance) and the projected rows with their autograd graph intact: the record
never detaches, clones or casts ``values``; it only reads them to validate.

:func:`to_backend_observation` turns a record into the M13
:class:`src.backends.execution.Observation` that adapters consume. It keeps
the valid rows in order through an autograd-preserving index and checks the
backend input width; the caller supplies the backend turn index.

Absent evidence: a record whose ``valid`` mask has no True entry is *absent*
(:attr:`ObservationRecord.is_absent`). It is a legal record, so a frontend can
map a padded batch uniformly and name missing evidence by identity, but it
never reaches a backend: :func:`to_backend_observation` raises
:class:`AbsentObservationError` and :func:`src.layout.plan.bind_records`
refuses to bind it to a slot. This follows PR #21, where an absent span (for
example the missing variant of a single-reference DNA example) has no rows and
no marker pair, and a marker pair without rows fails ("Missing reference").
When absence is expected, leave the instance out of the plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import get_args

import torch
from torch import Tensor

from ..backends.execution import Observation, Role
from ..modalities import Modality

#: DNA sequence roles. In PR #21 both share the parent ``dna`` encoder and its
#: one projector, and each keeps its own span (preset marker keys).
DNA_SEQUENCE_ROLES: tuple[str, ...] = ("dna_reference", "dna_variant")

#: Modality names an observation may carry: every non-text :class:`Modality`
#: value, then the DNA sequence roles. Text is never an observation; each
#: backend tokenizes text with its own codec.
OBSERVATION_MODALITIES: tuple[str, ...] = (
    tuple(m.value for m in Modality if m is not Modality.TEXT) + DNA_SEQUENCE_ROLES
)

#: The ``values`` dtypes a record admits: the four ordinary floating precisions,
#: whose forward and backward passes are verified on both conversion paths.
#: Any other dtype (an FP8 format, for example) is refused, never cast.
SUPPORTED_VALUE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)

_ROLES = frozenset(get_args(Role))
_MAX_LABEL = 256


class AbsentObservationError(ValueError):
    """Raised when an observation with no valid rows would reach a backend."""


def encoder_key(modality: str) -> str:
    """Return the encoder and projector key of an observation modality.

    The DNA sequence roles share the parent ``dna`` encoder and projector;
    every other observation modality is its own key.
    """
    if modality not in OBSERVATION_MODALITIES:
        raise ValueError(
            f"modality must be one of {list(OBSERVATION_MODALITIES)}; got {modality!r}"
        )
    return Modality.DNA.value if modality in DNA_SEQUENCE_ROLES else modality


def _index(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0; got {value!r}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a trimmed nonempty string of at most {_MAX_LABEL} chars")
    return value


def _vector(value: object, name: str, rows: int, dtype: torch.dtype) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}; got {value.dtype}")
    if tuple(value.shape) != (rows,):
        raise ValueError(f"{name} must have shape [{rows}]; got {tuple(value.shape)}")
    return value


def _own(value: Tensor) -> tuple[Tensor, int | Tensor]:
    """Return a private copy of ``value`` and the token that detects changes to it.

    The token is the copy's version counter. An inference tensor (made under
    ``torch.inference_mode()``) tracks no version counter, so its token is a
    CPU snapshot of the copy instead.
    """
    owned = value.clone()
    if owned.is_inference():
        return owned, owned.to("cpu", copy=True)
    return owned, owned._version


def _unchanged(value: Tensor, token: int | Tensor) -> bool:
    if isinstance(token, Tensor):
        current = value.to("cpu")
        return (
            current.dtype == token.dtype
            and current.shape == token.shape
            and torch.equal(current, token)
        )
    return value._version == token


@dataclass(frozen=True, eq=False)
class ObservationRecord:
    """One projected observation instance with its identity and validity.

    Attributes:
        sample_id: Owning sample (conversation) in the batch.
        turn_id: Index of the turn in the sample's conversation.
        slot: Rank of the slot in the sample's conversation order.
        modality: An :data:`OBSERVATION_MODALITIES` name.
        instance_id: The instance's name, unique within its sample; it becomes
            the M13 observation ``source``.
        role: Chat role of the turn holding the slot (``system``, ``user`` or
            ``assistant``, as in :data:`src.backends.execution.Role`).
        values: ``[M, W]`` rows projected to the backend input width ``W``,
            with autograd intact and a dtype in :data:`SUPPORTED_VALUE_DTYPES`
            (other dtypes are refused, never cast). Never detached, cloned or
            cast here.
        valid: Bool ``[M]``; True marks a usable row. Values must be finite on
            valid rows; invalid rows may hold anything. The record's own copy.
        projected_rows: Int64 ``[M]``; the row's index in the instance's
            projected sequence. Strictly increasing over valid rows (order is
            preserved, gaps allowed) and ``-1`` exactly on invalid rows, as in
            :class:`src.backends.execution.ContextStates` ``index_map``. The
            record's own copy.
        provenance: String metadata (feature snapshot, encoder, cache); copied
            into a read-only mapping at construction.

    All three tensors must be on one device; meta tensors are rejected because
    their finiteness cannot be checked.

    The validity metadata (``valid`` and ``projected_rows``) is copied at
    construction, so later changes to the caller's tensors never reach the
    record, and the copies must not be modified afterwards: when either was
    changed in place (seen through its version counter, or for a record built
    under ``torch.inference_mode()`` through a snapshot taken at
    construction), :attr:`valid_count`, :attr:`is_absent` and
    :func:`to_backend_observation` raise ``ValueError``; build a new record
    instead. ``values`` is not copied: its finiteness on valid rows was checked
    once, at construction, and it must not be modified in place afterwards.
    """

    sample_id: int
    turn_id: int
    slot: int
    modality: str
    instance_id: str
    role: str
    values: Tensor
    valid: Tensor
    projected_rows: Tensor
    provenance: Mapping[str, str]
    _valid_count: int = field(init=False, repr=False)
    _validity_tokens: tuple[int | Tensor, int | Tensor] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _index(self.sample_id, "sample_id")
        _index(self.turn_id, "turn_id")
        _index(self.slot, "slot")
        modality = self.modality.value if isinstance(self.modality, Modality) else self.modality
        if type(modality) is not str or modality not in OBSERVATION_MODALITIES:
            raise ValueError(
                f"modality must be one of {list(OBSERVATION_MODALITIES)}; got {self.modality!r}"
            )
        object.__setattr__(self, "modality", modality)
        _label(self.instance_id, "instance_id")
        if type(self.role) is not str or self.role not in _ROLES:
            raise ValueError(f"role must be one of {sorted(_ROLES)}; got {self.role!r}")

        values = self.values
        if not isinstance(values, Tensor):
            raise ValueError("values must be a torch.Tensor")
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError(
                f"values must have shape [M, W] with M >= 1 and W >= 1; got {tuple(values.shape)}"
            )
        if not values.is_floating_point():
            raise ValueError(f"values must be floating point; got {values.dtype}")
        if values.dtype not in SUPPORTED_VALUE_DTYPES:
            supported = ", ".join(str(dtype) for dtype in SUPPORTED_VALUE_DTYPES)
            raise ValueError(
                f"values dtype {values.dtype} is not supported; supported dtypes are {supported}"
            )
        if values.is_meta:
            raise ValueError("values cannot be a meta tensor: finite values cannot be checked")
        rows = int(values.shape[0])
        valid = _vector(self.valid, "valid", rows, torch.bool)
        projected = _vector(self.projected_rows, "projected_rows", rows, torch.int64)
        if not values.device == valid.device == projected.device:
            raise ValueError(
                "values, valid and projected_rows must be on one device; got "
                f"{values.device}, {valid.device} and {projected.device}"
            )
        # The record owns its validity metadata: the content checks and the
        # cached count below read the private copies, which are what it keeps.
        valid, valid_token = _own(valid)
        projected, projected_token = _own(projected)

        with torch.no_grad():
            bad = valid & ~torch.isfinite(values).all(dim=1)
            if bool(bad.any()):
                first = int(torch.nonzero(bad)[0, 0])
                raise ValueError(f"values must be finite on valid rows; row {first} is not")
            if bool((projected[~valid] != -1).any()):
                raise ValueError("projected_rows must be -1 exactly on invalid rows")
            kept = projected[valid]
            if bool((kept < 0).any()):
                raise ValueError("projected_rows must be >= 0 on valid rows")
            if bool((kept[1:] <= kept[:-1]).any()):
                raise ValueError("projected_rows must strictly increase over valid rows")
            count = int(valid.sum())

        if not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be a mapping of str to str")
        copied: dict[str, str] = {}
        for key, value in self.provenance.items():
            if type(key) is not str or not key or type(value) is not str:
                raise ValueError("provenance must map nonempty str keys to str values")
            copied[key] = value
        object.__setattr__(self, "provenance", MappingProxyType(copied))
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "projected_rows", projected)
        object.__setattr__(self, "_valid_count", count)
        object.__setattr__(self, "_validity_tokens", (valid_token, projected_token))

    def _check_validity_unchanged(self) -> None:
        for name, value, token in zip(
            ("valid", "projected_rows"),
            (self.valid, self.projected_rows),
            self._validity_tokens,
            strict=True,
        ):
            if not _unchanged(value, token):
                raise ValueError(
                    f"observation {self.instance_id!r}: validity metadata changed after "
                    f"construction ({name} was modified in place); build a new record"
                )

    @property
    def num_rows(self) -> int:
        """Return ``M``, the number of rows including invalid ones."""
        return int(self.values.shape[0])

    @property
    def width(self) -> int:
        """Return ``W``, the projected row width."""
        return int(self.values.shape[1])

    @property
    def valid_count(self) -> int:
        """Return the number of valid rows.

        Raises:
            ValueError: if ``valid`` or ``projected_rows`` was modified in place
                after construction.
        """
        self._check_validity_unchanged()
        return self._valid_count

    @property
    def is_absent(self) -> bool:
        """Return True when no row is valid (see the module docstring).

        Raises:
            ValueError: as :attr:`valid_count` does.
        """
        return self.valid_count == 0

    @property
    def key(self) -> tuple[int, int, int, str]:
        """Return ``(sample_id, turn_id, slot, instance_id)``, the slot plan's reference."""
        return (self.sample_id, self.turn_id, self.slot, self.instance_id)

    @property
    def encoder_key(self) -> str:
        """Return the encoder and projector key (``dna`` for both DNA roles)."""
        return encoder_key(self.modality)


def to_backend_observation(
    record: ObservationRecord, *, turn: int, input_width: int
) -> Observation:
    """Convert a record into the M13 observation an adapter consumes.

    Args:
        record: The projected observation record.
        turn: Index of the backend example turn the rows are placed before;
            the caller maps plan turns to backend turns.
        input_width: The backend input width the rows must already have.

    Returns:
        An :class:`~src.backends.execution.Observation` whose ``rows`` are the
        record's valid rows in order. When every row is valid ``rows`` is
        ``record.values`` itself; otherwise it is an ``index_select`` of it, so
        gradients flow to ``record.values`` either way. The dtype is unchanged
        and ``source`` is the instance ID. Provenance stays on the record.

    Raises:
        ValueError: if ``turn`` or ``input_width`` is not a valid integer, the
            record's width differs from ``input_width``, or the record's
            validity metadata was modified in place after construction.
        AbsentObservationError: if the record has no valid rows.
    """
    if not isinstance(record, ObservationRecord):
        raise ValueError("record must be an ObservationRecord")
    _index(turn, "turn")
    if type(input_width) is not int or input_width < 1:
        raise ValueError(f"input_width must be an integer >= 1; got {input_width!r}")
    if record.width != input_width:
        raise ValueError(
            f"observation {record.instance_id!r} has width {record.width}; "
            f"the backend input width is {input_width}"
        )
    if record.is_absent:
        raise AbsentObservationError(
            f"observation {record.instance_id!r} (sample {record.sample_id}, slot "
            f"{record.slot}) has no valid rows; leave the instance out of the plan"
        )
    if record.valid_count == record.num_rows:
        rows = record.values
    else:
        index = torch.nonzero(record.valid, as_tuple=False).squeeze(1)
        rows = record.values.index_select(0, index)
    return Observation(turn=turn, rows=rows, source=record.instance_id)
