"""Shared semantic slot plan, built before tokenization.

A :class:`SlotPlan` describes a batch of conversations without committing to
a tokenizer: turns with roles, and in each turn an ordered sequence of text
segments and observation slots, so a modality can sit between two pieces of
text. Backend compilers turn a plan plus bound observation records into native
tensors with their own codec, template and boundary policy. The plan therefore
holds no placeholder token strings and no token IDs.

Rules:

* ``ConversationPlan.turns[i]`` is turn ``i``; every slot in it has
  ``turn_id == i`` and the conversation's ``sample_id``.
* Slots are numbered ``0..K-1`` per conversation in conversation order (turn
  order, then item order), so ``slot`` is the slot's rank.
* ``(sample_id, instance_id)`` is unique in a plan: one slot owns an instance.
  Different samples may reuse an instance name (a repeated source).
* Slots may be adjacent and may open or close a turn. Text segments may not be
  adjacent: merge them so a codec tokenizes the text once.
* ``target`` marks a supervised assistant answer, which holds text only. A
  conversation may have several targets (one prediction task per eligible
  turn, with earlier answers as history); compilers split them.
* Absent evidence has no slot, as PR #21 drops a missing span with its marker
  pair. :func:`bind_records` refuses an absent record.
* Text may not contain PR #21's structural OLMo-tokenizer strings
  (:data:`RESERVED_SUBSTRINGS`, :data:`RESERVED_MARKER_PAIRS`). A backend
  compiler still owns its own codec's special tokens and role headers.

:class:`LayoutLimitsV2` names the validated v2 ceilings. Budget arithmetic
against them belongs to the compilers.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import Literal, Protocol, TypeVar, get_args

#: Chat roles; mirrors :data:`src.backends.execution.Role` without importing torch.
Role = Literal["system", "user", "assistant"]

_ROLES = frozenset(get_args(Role))
_MAX_LABEL = 256

#: Structural strings of PR #21's OLMo tokenizers and prompt formats that may
#: not occur anywhere in plan text: chat delimiters, DNA and crystal span
#: markers, crystal readout queries and the ALM ``<atoms>`` placeholder.
RESERVED_SUBSTRINGS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<dna_ref_start>",
    "<dna_ref_end>",
    "<dna_var_start>",
    "<dna_var_end>",
    "<crystal_start>",
    "<crystal_end>",
    *(f"[atoms_{i}]" for i in range(8)),
    "<atoms>",
)

#: PR #21's adjacent modality marker pairs. A lone tag such as ``<table>`` is
#: ordinary markup in chat data, so only the adjacent pair, which PR #21 reads
#: as an observation placeholder, is reserved.
RESERVED_MARKER_PAIRS: tuple[str, ...] = (
    "<ts><ts/>",
    "<image><image/>",
    "<table><table/>",
    "<graph><graph/>",
    "<geometry><geometry/>",
    "<num><num/>",
)


def _index(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0; got {value!r}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a trimmed nonempty string of at most {_MAX_LABEL} chars")
    return value


@dataclass(frozen=True, slots=True)
class TextSegment:
    """Raw text, before any tokenizer or template; never token IDs."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("a text segment must be a nonempty string (never token IDs)")
        for reserved in RESERVED_SUBSTRINGS + RESERVED_MARKER_PAIRS:
            if reserved in self.text:
                raise ValueError(
                    f"text contains the reserved structural string {reserved!r}; "
                    "use an ObservationSlot or leave delimiters to the backend compiler"
                )


@dataclass(frozen=True, slots=True)
class ObservationSlot:
    """A position for one observation record, referenced by its key only."""

    sample_id: int
    turn_id: int
    slot: int
    instance_id: str

    def __post_init__(self) -> None:
        _index(self.sample_id, "sample_id")
        _index(self.turn_id, "turn_id")
        _index(self.slot, "slot")
        _label(self.instance_id, "instance_id")

    @property
    def key(self) -> tuple[int, int, int, str]:
        """Return ``(sample_id, turn_id, slot, instance_id)``."""
        return (self.sample_id, self.turn_id, self.slot, self.instance_id)


PlanItem = TextSegment | ObservationSlot


@dataclass(frozen=True, slots=True)
class TurnPlan:
    """One turn: a role, ordered items and an optional target flag."""

    role: Role
    items: tuple[PlanItem, ...]
    target: bool = False

    def __post_init__(self) -> None:
        if type(self.role) is not str or self.role not in _ROLES:
            raise ValueError(f"role must be one of {sorted(_ROLES)}; got {self.role!r}")
        if not isinstance(self.items, tuple):
            raise ValueError("items must be a tuple of TextSegment and ObservationSlot")
        for item in self.items:
            if type(item) not in (TextSegment, ObservationSlot):
                raise ValueError("items must contain only TextSegment and ObservationSlot")
        for left, right in zip(self.items, self.items[1:], strict=False):
            if type(left) is TextSegment and type(right) is TextSegment:
                raise ValueError("adjacent text segments must be merged into one")
        if type(self.target) is not bool:
            raise ValueError("target must be a bool")
        if self.target:
            if self.role != "assistant":
                raise ValueError("only assistant turns can be targets")
            if any(type(item) is ObservationSlot for item in self.items):
                raise ValueError("a target turn holds text only, never an observation slot")
            if not any(item.text.strip() for item in self.items if isinstance(item, TextSegment)):
                raise ValueError("a target turn needs nonblank answer text")

    @property
    def slots(self) -> tuple[ObservationSlot, ...]:
        """Return this turn's observation slots in item order."""
        return tuple(item for item in self.items if type(item) is ObservationSlot)


@dataclass(frozen=True, slots=True)
class ConversationPlan:
    """One sample's conversation and the observation slots it owns."""

    sample_id: int
    turns: tuple[TurnPlan, ...]

    def __post_init__(self) -> None:
        _index(self.sample_id, "sample_id")
        if not isinstance(self.turns, tuple) or not self.turns:
            raise ValueError("turns must be a nonempty tuple of TurnPlan")
        expected = 0
        instances: set[str] = set()
        for turn_id, turn in enumerate(self.turns):
            if type(turn) is not TurnPlan:
                raise ValueError("turns must contain only TurnPlan instances")
            for slot in turn.slots:
                if slot.sample_id != self.sample_id:
                    raise ValueError(
                        f"slot {slot.key} is inside sample {self.sample_id} "
                        "but claims another sample"
                    )
                if slot.turn_id != turn_id:
                    raise ValueError(f"slot {slot.key} is inside turn {turn_id}")
                if slot.slot != expected:
                    raise ValueError(
                        f"slot {slot.key} must be number {expected}: slots are numbered "
                        "0..K-1 in conversation order"
                    )
                if slot.instance_id in instances:
                    raise ValueError(
                        f"instance {slot.instance_id!r} has two slots in sample {self.sample_id}"
                    )
                instances.add(slot.instance_id)
                expected += 1

    @property
    def slots(self) -> tuple[ObservationSlot, ...]:
        """Return the conversation's slots in conversation order."""
        return tuple(slot for turn in self.turns for slot in turn.slots)

    @property
    def target_turns(self) -> tuple[int, ...]:
        """Return the indices of the target turns."""
        return tuple(i for i, turn in enumerate(self.turns) if turn.target)


@dataclass(frozen=True, slots=True)
class SlotPlan:
    """The slot plan of a batch: conversations in batch order."""

    conversations: tuple[ConversationPlan, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.conversations, tuple) or not self.conversations:
            raise ValueError("conversations must be a nonempty tuple of ConversationPlan")
        seen: set[int] = set()
        for conversation in self.conversations:
            if type(conversation) is not ConversationPlan:
                raise ValueError("conversations must contain only ConversationPlan instances")
            if conversation.sample_id in seen:
                raise ValueError(f"sample_id {conversation.sample_id} appears twice")
            seen.add(conversation.sample_id)

    @property
    def slots(self) -> tuple[ObservationSlot, ...]:
        """Return every slot in plan order (batch order, then conversation order)."""
        return tuple(slot for conversation in self.conversations for slot in conversation.slots)


class BindableRecord(Protocol):
    """What :func:`bind_records` reads from a record (an ``ObservationRecord``)."""

    @property
    def key(self) -> tuple[int, int, int, str]:
        """Return ``(sample_id, turn_id, slot, instance_id)``."""
        ...

    @property
    def role(self) -> str:
        """Return the chat role of the turn holding the record's slot."""
        ...

    @property
    def is_absent(self) -> bool:
        """Return True when the record has no valid rows."""
        ...


R = TypeVar("R", bound=BindableRecord)


def bind_records(plan: SlotPlan, records: Iterable[R]) -> tuple[R, ...]:
    """Return ``records`` in the plan's slot order, checking every reference.

    Each slot must bind exactly one record with the same key, each record must
    be bound by a slot, a record's role must be its turn's role, and no bound
    record may be absent. These mirror PR #21's "Missing reference" and
    "Unconsumed references" errors.

    Raises:
        ValueError: on a duplicate, missing, unused, absent or mismatched record.
    """
    by_key: dict[tuple[int, int, int, str], R] = {}
    for record in records:
        key = record.key
        if key in by_key:
            raise ValueError(f"two records have key {key}")
        by_key[key] = record
    bound: list[R] = []
    for conversation in plan.conversations:
        for turn in conversation.turns:
            for slot in turn.slots:
                if slot.key not in by_key:
                    raise ValueError(f"missing record for slot {slot.key}")
                match = by_key.pop(slot.key)
                if match.role != turn.role:
                    raise ValueError(
                        f"record {slot.key} has role {match.role!r}; its turn is {turn.role!r}"
                    )
                if match.is_absent:
                    raise ValueError(
                        f"record {slot.key} has no valid rows; leave absent evidence "
                        "out of the plan"
                    )
                bound.append(match)
    if by_key:
        raise ValueError(f"records without a slot: {sorted(by_key)}")
    return tuple(bound)


@dataclass(frozen=True, slots=True)
class LayoutLimitsV2:
    """Validated v2 layout ceilings; every field is a positive integer.

    Units and scopes (compilers define the arithmetic and report calculated
    versus allowed usage; this type only validates):

    Attributes:
        max_samples: Conversations in one compiled pack.
        max_instances: Observation instances in one pack.
        max_prompt_rows: Prompt rows of one sample (U2 v1 analogue: prefix rows).
        max_logical_positions: Logical positions of one sample. Not the model's
            position limit.
        max_physical_rows: Physical rows of one pack, counting markers, copies,
            tails and padding (U2 v1 analogue: pack rows).
        max_projected_bytes: Bytes of projected observation rows in one pack.
        max_generation_blocks: Answer blocks of one generation request.
        max_denoising_calls: Denoiser forward calls of one generation request.
        max_committed_tokens: Committed answer tokens of one generation request.
    """

    max_samples: int
    max_instances: int
    max_prompt_rows: int
    max_logical_positions: int
    max_physical_rows: int
    max_projected_bytes: int
    max_generation_blocks: int
    max_denoising_calls: int
    max_committed_tokens: int

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{item.name} must be an integer >= 1; got {value!r}")
