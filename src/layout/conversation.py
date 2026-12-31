"""Conversation plans from raw records, per-turn prediction tasks and codec rendering.

Three steps sit between a raw PR #21 record and a backend compiler:

1. :func:`plan_conversation` (and :func:`plan_batch`) build S0's
   :class:`~src.layout.plan.ConversationPlan` from a record's original
   ``messages`` before any tokenization: roles, text segments and observation
   slots in order (a modality may sit between two pieces of text), with the
   instance IDs and the owning sample. A record that holds only AR token IDs is
   refused with :class:`ARTokenRecordError`: an AR token ID is never mapped
   into another vocabulary by numeric equality.
2. :func:`prediction_tasks` splits a plan into one :class:`PredictionTask` per
   supervised turn. Earlier answers stay in the history; the task's own
   reference answer is held apart, so its generation prompt never contains it,
   and later turns are dropped.
3. :func:`render` renders a plan with a backend :class:`TextCodec`. The
   template is rendered once per conversation, each text segment (a maximal
   text run: S0 merges adjacent text) is tokenized natively once, and
   observation slots stay structural: their rows carry
   :data:`OBSERVATION_ROW_ID` (``-1``), never a vocabulary or placeholder ID.
   The result holds the token IDs, per-turn role spans, item offsets and
   target spans, all verified after the observation rows are inserted, and a
   cache key versioned by codec, template and layout. :func:`collate` joins
   rendered conversations in order and carries each row's sample, turn and
   instance through.

Raw records. A record is a mapping with ``messages``: a sequence of mappings
with ``role`` (``system``, ``user`` or ``assistant``) and ``content``. Content
is a string or a sequence of parts:

* ``{"type": "text", "text": <str>}``: original text;
* ``{"type": <observation modality>}`` with an optional ``"instance_id"``: an
  observation slot, as in PR #21's KEGG and DREAM records
  (``{"type": "dna_reference"}``).

Inside text, PR #21's placeholder strings (:data:`PR21_PLACEHOLDERS`, for
example ``<ts><ts/>`` in SciTS prompts) become slots of their modality. Every
other reserved structural string (a lone marker, a ChatML delimiter, the ALM
``<atoms>`` placeholder) is refused by :class:`~src.layout.plan.TextSegment`.
A caller can pass its own ``placeholders`` mapping (for example to map
``<atoms>`` to ``crystal``).

Instance names: a part's explicit ``instance_id``; else, when ``references``
is given, the next name in ``references[modality]`` (each slot consumes one,
as each PR #21 marker pair consumes one reference; a missing or unconsumed
reference fails); else ``"<modality>_<n>"``, counting that modality's slots in
the conversation from 0.

Absent evidence: an instance named in ``absent`` loses its slot, and the text
on either side is merged into one run so its native tokenization holds across
the gap (PR #21 drops an absent span with its marker pair).

Supervision: ``"all"`` (PR #21's default: every assistant answer is a target),
``"last"`` (only the last assistant turn; earlier answers are history) or
``"none"`` (a prompt only). A message with ``reasoning_content`` is refused:
the shared plan has no think channel yet.
"""

from __future__ import annotations

import hashlib
import json
import operator
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol

from ..modalities import Modality
from .plan import ConversationPlan, ObservationSlot, PlanItem, Role, SlotPlan, TextSegment, TurnPlan

#: Layout version carried in every cache key; change it when rendering changes.
LAYOUT_VERSION: Final = "prism_conversation_layout_v1"

#: Token ID of an observation row: not a vocabulary ID.
OBSERVATION_ROW_ID: Final = -1

#: Label of an unsupervised position.
IGNORE_INDEX: Final = -100

_DNA_SEQUENCE_ROLES = ("dna_reference", "dna_variant")

#: Observation modalities a record may name: every non-text modality, then the
#: DNA sequence roles (``src.frontend.observation.OBSERVATION_MODALITIES``,
#: repeated here so this module does not import torch).
OBSERVATION_MODALITIES: Final = (
    tuple(m.value for m in Modality if m is not Modality.TEXT) + _DNA_SEQUENCE_ROLES
)

#: PR #21's placeholder strings in original text, and the modality each one
#: holds. ``<num><num/>`` is not an observation and stays refused.
PR21_PLACEHOLDERS: Final = MappingProxyType(
    {
        "<ts><ts/>": "time_series",
        "<image><image/>": "image",
        "<table><table/>": "table",
        "<graph><graph/>": "graph",
        "<geometry><geometry/>": "geometry",
        "<crystal_start><crystal_end>": "crystal",
        "<dna_ref_start><dna_ref_end>": "dna_reference",
        "<dna_var_start><dna_var_end>": "dna_variant",
    }
)

#: Record and part keys that hold AR token IDs (or their bookkeeping) in PR #21
#: examples.
AR_TOKEN_KEYS: Final = ("text", "input_ids", "text_labels", "labels", "token_ids", "ids")
_AR_BOOKKEEPING_KEYS = ("_metadata",)

_REMEDIATION = (
    "rebuild the record from its source data with 'messages' (each with a role and its "
    "original content text; observations as typed parts or PR #21 placeholders) so the "
    "selected backend can retokenize it with its own codec and template. An AR token ID "
    "is never mapped into another vocabulary by numeric equality"
)

_ROLES: Final = ("system", "user", "assistant")
_MAX_LABEL = 256

Supervise = Literal["all", "last", "none"]
_SUPERVISE = ("all", "last", "none")
SlotKey = tuple[int, int, int, str]


class ARTokenRecordError(ValueError):
    """Raised for a record that holds AR token IDs but not its original text."""


def _index(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0; got {value!r}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a trimmed nonempty string of at most {_MAX_LABEL} chars")
    return value


def _looks_like_ids(value: object) -> bool:
    """Return True for token IDs: a tensor or array, or a nonempty sequence of ints."""
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return True
    if isinstance(value, str | bytes | Mapping) or not isinstance(value, Sequence) or not value:
        return False
    return all(type(item) is int for item in value)


# ----------------------------------------------------------------------------
# Plans from raw records
# ----------------------------------------------------------------------------


def _placeholder_pattern(placeholders: Mapping[str, str]) -> re.Pattern[str] | None:
    if not isinstance(placeholders, Mapping):
        raise ValueError("placeholders must map placeholder strings to observation modalities")
    for text, modality in placeholders.items():
        if not isinstance(text, str) or not text:
            raise ValueError(f"placeholder {text!r} must be a nonempty string")
        if modality not in OBSERVATION_MODALITIES:
            raise ValueError(
                f"placeholder {text!r} names {modality!r}; it must be one of "
                f"{list(OBSERVATION_MODALITIES)}"
            )
    if not placeholders:
        return None
    ordered = sorted(placeholders, key=len, reverse=True)
    return re.compile("|".join(re.escape(text) for text in ordered))


# A raw item is ("text", text) or ("slot", modality, explicit instance ID or None).
_RawItem = tuple[str, str] | tuple[str, str, str | None]


def _split_text(
    text: str, pattern: re.Pattern[str] | None, placeholders: Mapping[str, str]
) -> list[_RawItem]:
    if pattern is None:
        return [("text", text)]
    items: list[_RawItem] = []
    cursor = 0
    for match in pattern.finditer(text):
        items.append(("text", text[cursor : match.start()]))
        items.append(("slot", placeholders[match.group(0)], None))
        cursor = match.end()
    items.append(("text", text[cursor:]))
    return items


def _message_items(
    message: object,
    index: int,
    sample_id: int,
    pattern: re.Pattern[str] | None,
    placeholders: Mapping[str, str],
) -> tuple[str, list[_RawItem]]:
    where = f"sample {sample_id} message {index}"
    if not isinstance(message, Mapping):
        raise ValueError(f"{where} must be a mapping with role and content")
    role = message.get("role")
    if role not in _ROLES:
        raise ValueError(f"{where} has role {role!r}; it must be one of {list(_ROLES)}")
    if message.get("reasoning_content"):
        raise ValueError(
            f"{where} has reasoning_content; the shared plan has no think channel yet, so "
            "a backend think policy must be added before such records can be planned"
        )
    content = message.get("content")
    if _looks_like_ids(content):
        raise ARTokenRecordError(f"{where} content holds token IDs, not text; " + _REMEDIATION)
    if isinstance(content, str):
        return str(role), _split_text(content, pattern, placeholders)
    if not isinstance(content, Sequence) or isinstance(content, bytes):
        raise ValueError(f"{where} content must be a string or a sequence of parts")
    items: list[_RawItem] = []
    for number, part in enumerate(content):
        at = f"{where} part {number}"
        if not isinstance(part, Mapping):
            raise ValueError(f"{at} must be a mapping with a 'type'")
        for key in AR_TOKEN_KEYS:
            if key in part and _looks_like_ids(part[key]):
                raise ARTokenRecordError(f"{at} holds token IDs in {key!r}; " + _REMEDIATION)
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{at} is a text part without string 'text'")
            items.extend(_split_text(text, pattern, placeholders))
        elif kind in OBSERVATION_MODALITIES:
            instance = part.get("instance_id")
            if instance is not None:
                _label(instance, f"{at} instance_id")
            items.append(("slot", str(kind), instance))
        else:
            raise ValueError(
                f"{at} has type {kind!r}; it must be 'text' or one of {list(OBSERVATION_MODALITIES)}"
            )
    return str(role), items


def _reject_ar_only(record: Mapping[str, object], sample_id: int) -> None:
    found = [key for key in AR_TOKEN_KEYS if key in record and _looks_like_ids(record[key])]
    found += [key for key in _AR_BOOKKEEPING_KEYS if key in record]
    if found:
        raise ARTokenRecordError(
            f"record for sample {sample_id} holds AR token IDs or their bookkeeping ({found}) "
            "but no original 'messages'; " + _REMEDIATION
        )


def plan_conversation(
    record: Mapping[str, object],
    *,
    sample_id: int,
    supervise: Supervise = "all",
    placeholders: Mapping[str, str] = PR21_PLACEHOLDERS,
    references: Mapping[str, Sequence[str]] | None = None,
    absent: Collection[str] = (),
) -> ConversationPlan:
    """Return the conversation plan of one raw record, before tokenization.

    Args:
        record: A mapping with ``messages`` (see the module docstring).
        sample_id: The owning sample's ID; every slot carries it.
        supervise: Which assistant turns are targets: ``"all"``, ``"last"``
            or ``"none"``.
        placeholders: Placeholder strings recognized inside text, and their
            modalities.
        references: Optional ordered instance names per modality; each slot
            without an explicit ``instance_id`` consumes the next one.
        absent: Instance names whose slots are dropped (absent evidence).

    Returns:
        The :class:`~src.layout.plan.ConversationPlan`: turn ``i`` is message
        ``i``, slots are numbered in conversation order.

    Raises:
        ARTokenRecordError: for token IDs where original text is required.
        ValueError: for any other malformed, ambiguous or reserved content.
    """
    _index(sample_id, "sample_id")
    if supervise not in _SUPERVISE:
        raise ValueError(f"supervise must be one of {list(_SUPERVISE)}; got {supervise!r}")
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping with 'messages'")
    pattern = _placeholder_pattern(placeholders)
    messages = record.get("messages")
    if messages is None:
        _reject_ar_only(record, sample_id)
        raise ValueError(f"record for sample {sample_id} needs a nonempty 'messages' sequence")
    if _looks_like_ids(messages):
        raise ARTokenRecordError(
            f"record for sample {sample_id} 'messages' holds token IDs; " + _REMEDIATION
        )
    if not isinstance(messages, Sequence) or isinstance(messages, str | bytes) or not messages:
        raise ValueError(f"record for sample {sample_id} needs a nonempty 'messages' sequence")

    pending: dict[str, list[str]] | None = None
    if references is not None:
        if not isinstance(references, Mapping):
            raise ValueError("references must map modalities to ordered instance names")
        pending = {}
        for modality, names in references.items():
            if modality not in OBSERVATION_MODALITIES:
                raise ValueError(f"references names unknown modality {modality!r}")
            if isinstance(names, str) or not isinstance(names, Sequence):
                raise ValueError(f"references[{modality!r}] must be a sequence of names")
            pending[modality] = [_label(name, f"references[{modality!r}]") for name in names]
    dropped = set(absent)
    for name in dropped:
        _label(name, "absent instance")

    raw_turns = [
        _message_items(message, index, sample_id, pattern, placeholders)
        for index, message in enumerate(messages)
    ]

    counts: dict[str, int] = {}
    named_turns: list[tuple[str, list[tuple[str, str]]]] = []
    seen_absent: set[str] = set()
    for role, raw_items in raw_turns:
        named: list[tuple[str, str]] = []  # ("text", text) or (modality, instance)
        for raw in raw_items:
            if raw[0] == "text":
                named.append(("text", raw[1]))
                continue
            modality = raw[1]
            instance = raw[2] if len(raw) == 3 else None
            number = counts.get(modality, 0)
            counts[modality] = number + 1
            if instance is None and pending is not None:
                queue = pending.get(modality)
                if not queue:
                    raise ValueError(
                        f"Missing reference: sample {sample_id} has no {modality!r} reference "
                        f"left for its slot number {number} of that modality"
                    )
                instance = queue.pop(0)
            if instance is None:
                instance = f"{modality}_{number}"
            if instance in dropped:
                seen_absent.add(instance)
                continue
            named.append((modality, instance))
        named_turns.append((role, named))
    if pending is not None:
        left = {modality: names for modality, names in pending.items() if names}
        if left:
            raise ValueError(f"Unconsumed references in sample {sample_id}: {left}")
    if dropped - seen_absent:
        raise ValueError(
            f"absent instances {sorted(dropped - seen_absent)} have no slot in sample {sample_id}"
        )

    assistant_turns = [i for i, (role, _) in enumerate(named_turns) if role == "assistant"]
    if supervise == "all":
        targets = set(assistant_turns)
    elif supervise == "last":
        targets = set(assistant_turns[-1:])
    else:
        targets = set()

    slot_number = 0
    turns: list[TurnPlan] = []
    for turn_id, (role, named) in enumerate(named_turns):
        items: list[PlanItem] = []
        text = ""
        for kind, value in named:
            if kind == "text":
                text += value
                continue
            if text:
                items.append(TextSegment(text))
                text = ""
            items.append(ObservationSlot(sample_id, turn_id, slot_number, value))
            slot_number += 1
        if text:
            items.append(TextSegment(text))
        if role == "assistant" and not items:
            raise ValueError(
                f"sample {sample_id} turn {turn_id}: assistant content must not be empty; for a "
                "generation prompt leave the answer turn out and render with generation_prompt=True"
            )
        target = turn_id in targets
        if target:
            if any(type(item) is ObservationSlot for item in items):
                raise ValueError(
                    f"sample {sample_id} turn {turn_id}: an answer holding an observation cannot "
                    "be a target; use supervise='last' or 'none'"
                )
            if not any(type(item) is TextSegment and item.text.strip() for item in items):
                raise ValueError(f"sample {sample_id} turn {turn_id}: a target needs answer text")
        turns.append(TurnPlan(role, tuple(items), target))  # type: ignore[arg-type]
    return ConversationPlan(sample_id, tuple(turns))


def plan_batch(
    records: Sequence[Mapping[str, object]],
    *,
    sample_ids: Sequence[int] | None = None,
    supervise: Supervise = "all",
    placeholders: Mapping[str, str] = PR21_PLACEHOLDERS,
) -> SlotPlan:
    """Return the slot plan of records in batch order (sample IDs ``0..B-1`` by default)."""
    if not isinstance(records, Sequence) or isinstance(records, Mapping) or not records:
        raise ValueError("records must be a nonempty sequence of record mappings")
    ids = tuple(range(len(records))) if sample_ids is None else tuple(sample_ids)
    if len(ids) != len(records):
        raise ValueError(f"{len(ids)} sample_ids for {len(records)} records")
    return SlotPlan(
        tuple(
            plan_conversation(
                record, sample_id=sample_id, supervise=supervise, placeholders=placeholders
            )
            for record, sample_id in zip(records, ids, strict=True)
        )
    )


# ----------------------------------------------------------------------------
# Per-turn prediction tasks
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PredictionTask:
    """One supervised turn of a conversation, with its reference held apart.

    Attributes:
        sample_id: The owning sample.
        turn_id: The target turn's index in the source conversation.
        prompt: Turns ``0..turn_id-1``, none of them a target; earlier answers
            are history. This is the generation prompt.
        reference: The target turn (the reference answer).
    """

    sample_id: int
    turn_id: int
    prompt: ConversationPlan
    reference: TurnPlan

    def __post_init__(self) -> None:
        _index(self.sample_id, "sample_id")
        _index(self.turn_id, "turn_id")
        if type(self.prompt) is not ConversationPlan or type(self.reference) is not TurnPlan:
            raise ValueError("prompt must be a ConversationPlan and reference a TurnPlan")
        if self.prompt.sample_id != self.sample_id:
            raise ValueError("the prompt belongs to another sample")
        if len(self.prompt.turns) != self.turn_id:
            raise ValueError(
                f"the prompt must hold exactly the {self.turn_id} turns before the target"
            )
        if self.prompt.target_turns:
            raise ValueError("a prediction prompt may not hold a target turn")
        if not self.reference.target:
            raise ValueError("the reference must be a target turn")

    @property
    def key(self) -> tuple[int, int]:
        """Return ``(sample_id, turn_id)``."""
        return (self.sample_id, self.turn_id)

    @property
    def generation_plan(self) -> ConversationPlan:
        """Return the generation prompt: the history only, never the reference."""
        return self.prompt

    @property
    def training_plan(self) -> ConversationPlan:
        """Return the history followed by the reference, the only target."""
        return ConversationPlan(self.sample_id, self.prompt.turns + (self.reference,))


def _as_history(turn: TurnPlan) -> TurnPlan:
    return TurnPlan(turn.role, turn.items, target=False) if turn.target else turn


def prediction_tasks(plan: ConversationPlan | SlotPlan) -> tuple[PredictionTask, ...]:
    """Return one task per target turn, in batch order and then turn order.

    A task's prompt is every earlier turn (past answers included, as history);
    its reference is the target turn; later turns are dropped.

    Raises:
        ValueError: for a target turn with no turn before it.
    """
    if type(plan) is SlotPlan:
        conversations = plan.conversations
    elif type(plan) is ConversationPlan:
        conversations = (plan,)
    else:
        raise ValueError("plan must be a ConversationPlan or a SlotPlan")
    tasks: list[PredictionTask] = []
    for conversation in conversations:
        for turn_id in conversation.target_turns:
            if turn_id == 0:
                raise ValueError(
                    f"sample {conversation.sample_id}: target turn 0 has no prompt before it"
                )
            history = tuple(_as_history(turn) for turn in conversation.turns[:turn_id])
            tasks.append(
                PredictionTask(
                    conversation.sample_id,
                    turn_id,
                    ConversationPlan(conversation.sample_id, history),
                    conversation.turns[turn_id],
                )
            )
    return tuple(tasks)


# ----------------------------------------------------------------------------
# Codec rendering
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnTemplate:
    """A backend's delimiters around one turn, as token IDs.

    Attributes:
        open_ids: The role header before the content; never supervised.
        stop_ids: The end-of-turn marker after the content. On a target turn
            it is supervised with the answer, so the model learns to stop.
        separator_ids: Rows after the stop marker; never supervised.
    """

    open_ids: tuple[int, ...]
    stop_ids: tuple[int, ...] = ()
    separator_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ConversationTemplate:
    """A whole conversation's template, rendered once.

    Attributes:
        prefix_ids: Rows before the first turn (for example BOS).
        turns: The delimiters of each plan turn, in order.
        generation: For a generation prompt, the opened assistant turn: its
            ``open_ids`` end the prompt and its ``stop_ids`` are the stop
            policy. ``None`` otherwise.
    """

    prefix_ids: tuple[int, ...]
    turns: tuple[TurnTemplate, ...]
    generation: TurnTemplate | None = None


class TextCodec(Protocol):
    """What :func:`render` needs from a backend tokenizer and chat template."""

    @property
    def codec_id(self) -> str:
        """Return the tokenizer identity (name plus artifact digest or revision)."""
        ...

    @property
    def template_id(self) -> str:
        """Return the chat template identity."""
        ...

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size; every ID is in ``[0, vocab_size)``."""
        ...

    @property
    def reserved_ids(self) -> frozenset[int]:
        """Return structural IDs (delimiters, stop, mask) that content may never produce."""
        ...

    def encode(self, text: str) -> Sequence[int]:
        """Return the native token IDs of ``text``, adding no special tokens."""
        ...

    def template(self, roles: tuple[Role, ...], *, generation_prompt: bool) -> ConversationTemplate:
        """Return the template of a whole conversation whose turns have these roles."""
        ...


@dataclass(frozen=True, slots=True)
class RenderedItem:
    """One plan item after insertion.

    Attributes:
        turn_id: The owning turn.
        start: First position of the item.
        end: One past its last position.
        slot: The observation slot, or None for text.
        text: The original text, or None for a slot.
        ids: The text's native token IDs (empty for a slot).
    """

    turn_id: int
    start: int
    end: int
    slot: ObservationSlot | None
    text: str | None
    ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RenderedTurn:
    """One turn's spans after insertion (half-open positions).

    Attributes:
        turn_id: The turn's index.
        role: Its role.
        start: First position (its opening delimiter).
        content_start: First content position.
        content_end: One past the last content position.
        end: One past its last position (its separator).
        target: True for a target turn.
        target_span: The supervised span (content and stop marker), or None.
    """

    turn_id: int
    role: Role
    start: int
    content_start: int
    content_end: int
    end: int
    target: bool
    target_span: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class RenderedConversation:
    """One conversation rendered with a codec; positions are logical.

    Attributes:
        sample_id: The owning sample.
        token_ids: One entry per position: a vocabulary ID, or
            :data:`OBSERVATION_ROW_ID` on observation rows.
        slot_index: The slot rank on observation rows, else -1.
        turn_index: The owning turn, -1 for the conversation prefix; the opened
            generation turn has index ``len(turns)``.
        target_mask: True on supervised positions (answers and stop markers).
        turns: Per-turn spans.
        items: Per-item spans, in order.
        slots: The conversation's slots, in rank order.
        slot_spans: The span of each slot, in rank order.
        generation_start: Where a generated answer starts, or None.
        stop_ids: The generation stop policy (empty for a training render).
        codec_id: The codec identity.
        template_id: The template identity.
        layout_version: :data:`LAYOUT_VERSION`.
        cache_key: ``sha256:`` digest of everything above.
    """

    sample_id: int
    token_ids: tuple[int, ...]
    slot_index: tuple[int, ...]
    turn_index: tuple[int, ...]
    target_mask: tuple[bool, ...]
    turns: tuple[RenderedTurn, ...]
    items: tuple[RenderedItem, ...]
    slots: tuple[ObservationSlot, ...]
    slot_spans: tuple[tuple[int, int], ...]
    generation_start: int | None
    stop_ids: tuple[int, ...]
    codec_id: str
    template_id: str
    layout_version: str
    cache_key: str

    @property
    def length(self) -> int:
        """Return the number of logical positions."""
        return len(self.token_ids)

    @property
    def positions(self) -> tuple[int, ...]:
        """Return the logical positions ``0..length-1``."""
        return tuple(range(len(self.token_ids)))

    def labels(self, ignore_index: int = IGNORE_INDEX) -> tuple[int, ...]:
        """Return the target ID on supervised positions and ``ignore_index`` elsewhere."""
        return tuple(
            token if supervised else ignore_index
            for token, supervised in zip(self.token_ids, self.target_mask, strict=True)
        )

    def role_mask(self, role: Role) -> tuple[bool, ...]:
        """Return True on every position of a turn with ``role``."""
        mask = [False] * len(self.token_ids)
        for turn in self.turns:
            if turn.role == role:
                mask[turn.start : turn.end] = [True] * (turn.end - turn.start)
        return tuple(mask)

    def turn_token_ids(self, turn_id: int) -> tuple[int, ...]:
        """Return the token IDs of one turn, delimiters and observation rows included."""
        turn = self.turns[turn_id]
        return self.token_ids[turn.start : turn.end]


def slot_rows_from_records(records: Sequence[object]) -> dict[SlotKey, int]:
    """Return ``{record.key: record.valid_count}`` for bound observation records.

    Raises:
        ValueError: on a duplicate key or an absent record.
    """
    rows: dict[SlotKey, int] = {}
    for record in records:
        key = record.key  # type: ignore[attr-defined]
        count = record.valid_count  # type: ignore[attr-defined]
        if key in rows:
            raise ValueError(f"two records have key {key}")
        if type(count) is not int or count < 1:
            raise ValueError(
                f"record {key} has no valid rows; leave absent evidence out of the plan"
            )
        rows[key] = count
    return rows


def _ids(values: object, name: str, vocab_size: int) -> tuple[int, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of token IDs")
    ids: list[int] = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{name} holds a bool, not a token ID")
        try:
            token = operator.index(value)
        except TypeError:
            raise ValueError(f"{name} holds {value!r}, not a token ID") from None
        if not 0 <= token < vocab_size:
            raise ValueError(f"{name} holds ID {token}, outside the vocabulary [0, {vocab_size})")
        ids.append(token)
    return tuple(ids)


def _check_template(
    template: object, turns: int, generation_prompt: bool, vocab_size: int
) -> ConversationTemplate:
    if type(template) is not ConversationTemplate:
        raise ValueError("codec.template must return a ConversationTemplate")
    if len(template.turns) != turns or any(type(t) is not TurnTemplate for t in template.turns):
        raise ValueError(f"codec.template must return one TurnTemplate per turn ({turns})")
    if generation_prompt != (template.generation is not None):
        raise ValueError(
            "codec.template must give a generation turn exactly for a generation prompt"
        )
    pieces = [template.prefix_ids]
    for turn in template.turns + ((template.generation,) if template.generation else ()):
        pieces += [turn.open_ids, turn.stop_ids, turn.separator_ids]
    for piece in pieces:
        _ids(piece, "template IDs", vocab_size)
    return template


def _slot_rows(
    plan: ConversationPlan, slot_rows: Mapping[SlotKey, int] | None
) -> dict[SlotKey, int]:
    keys = [slot.key for slot in plan.slots]
    if not keys:
        if slot_rows:
            raise ValueError(
                f"slot_rows names slots {sorted(slot_rows)} that the plan does not hold"
            )
        return {}
    if slot_rows is None:
        raise ValueError(
            "slot_rows is required for a plan with observation slots (see slot_rows_from_records)"
        )
    wanted = set(keys)
    extra = [key for key in slot_rows if key not in wanted]
    missing = [key for key in keys if key not in slot_rows]
    if extra or missing:
        raise ValueError(f"slot_rows mismatch: missing {missing}, not in the plan {extra}")
    rows: dict[SlotKey, int] = {}
    for key in keys:
        count = slot_rows[key]
        if type(count) is not int or count < 1:
            raise ValueError(f"slot {key} needs an integer row count >= 1; got {count!r}")
        rows[key] = count
    return rows


def cache_key(
    plan: ConversationPlan,
    *,
    codec_id: str,
    template_id: str,
    slot_rows: Mapping[SlotKey, int],
    generation_prompt: bool,
    layout_version: str = LAYOUT_VERSION,
) -> str:
    """Return the ``sha256:`` cache key of a render: layout, codec, template and content."""
    turns = []
    for turn in plan.turns:
        items: list[list[object]] = []
        for item in turn.items:
            if type(item) is TextSegment:
                items.append(["text", item.text])
            else:
                assert type(item) is ObservationSlot
                items.append(["slot", item.slot, item.instance_id, slot_rows[item.key]])
        turns.append({"role": turn.role, "target": turn.target, "items": items})
    payload = {
        "layout": layout_version,
        "codec": codec_id,
        "template": template_id,
        "generation_prompt": bool(generation_prompt),
        "sample_id": plan.sample_id,
        "turns": turns,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def render(
    plan: ConversationPlan,
    codec: TextCodec,
    *,
    slot_rows: Mapping[SlotKey, int] | None = None,
    generation_prompt: bool = False,
) -> RenderedConversation:
    """Render one conversation with a backend codec and verify it after insertion.

    The codec's template is rendered once for the whole conversation; each text
    segment is encoded once with the codec's native tokenizer; each slot takes
    its bound record's valid row count, as :data:`OBSERVATION_ROW_ID` rows.

    Args:
        plan: The conversation plan.
        codec: The backend codec.
        slot_rows: Valid rows per slot key (required when the plan has slots).
        generation_prompt: Open an assistant turn at the end for generation.
            The plan may then hold no target (render a
            :attr:`PredictionTask.generation_plan`).

    Raises:
        ValueError: on a malformed codec output, a reserved ID inside content,
            a slot row mismatch or a target inside a generation prompt.
    """
    if type(plan) is not ConversationPlan:
        raise ValueError("plan must be a ConversationPlan")
    if type(generation_prompt) is not bool:
        raise ValueError("generation_prompt must be a bool")
    codec_id = _label(codec.codec_id, "codec_id")
    template_id = _label(codec.template_id, "template_id")
    vocab_size = codec.vocab_size
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError(f"codec vocab_size must be an integer >= 1; got {vocab_size!r}")
    reserved = frozenset(_ids(tuple(codec.reserved_ids), "reserved_ids", vocab_size))
    if generation_prompt and plan.target_turns:
        raise ValueError(
            "a generation prompt may not hold a target answer; render "
            "PredictionTask.generation_plan instead"
        )
    rows = _slot_rows(plan, slot_rows)
    roles = tuple(turn.role for turn in plan.turns)
    template = _check_template(
        codec.template(roles, generation_prompt=generation_prompt),
        len(roles),
        generation_prompt,
        vocab_size,
    )

    token_ids: list[int] = []
    slot_index: list[int] = []
    turn_index: list[int] = []
    target_mask: list[bool] = []

    def put(values: Sequence[int], turn: int, *, supervised: bool = False, slot: int = -1) -> None:
        token_ids.extend(values)
        slot_index.extend([slot] * len(values))
        turn_index.extend([turn] * len(values))
        target_mask.extend([supervised] * len(values))

    put(template.prefix_ids, -1)
    turns: list[RenderedTurn] = []
    items: list[RenderedItem] = []
    slot_spans: list[tuple[int, int]] = []
    for turn_id, (turn, delimiters) in enumerate(zip(plan.turns, template.turns, strict=True)):
        start = len(token_ids)
        put(delimiters.open_ids, turn_id)
        content_start = len(token_ids)
        for item in turn.items:
            begin = len(token_ids)
            if type(item) is TextSegment:
                encoded = _ids(codec.encode(item.text), f"encoding of {item.text!r}", vocab_size)
                clash = reserved.intersection(encoded)
                if clash:
                    raise ValueError(
                        f"text {item.text!r} encodes to reserved structural IDs {sorted(clash)}; "
                        "content may not forge delimiters or markers"
                    )
                put(encoded, turn_id, supervised=turn.target)
                items.append(RenderedItem(turn_id, begin, len(token_ids), None, item.text, encoded))
            else:
                assert type(item) is ObservationSlot
                count = rows[item.key]
                put((OBSERVATION_ROW_ID,) * count, turn_id, slot=item.slot)
                items.append(RenderedItem(turn_id, begin, len(token_ids), item, None, ()))
                slot_spans.append((begin, len(token_ids)))
        content_end = len(token_ids)
        if turn.target:
            if not delimiters.stop_ids:
                raise ValueError(
                    f"codec {codec_id} gives no stop IDs for target turn {turn_id}; a target "
                    "needs a stop policy"
                )
            if content_end == content_start:
                raise ValueError(f"target turn {turn_id} encodes to no answer tokens")
        put(delimiters.stop_ids, turn_id, supervised=turn.target)
        stop_end = len(token_ids)
        put(delimiters.separator_ids, turn_id)
        turns.append(
            RenderedTurn(
                turn_id,
                turn.role,
                start,
                content_start,
                content_end,
                len(token_ids),
                turn.target,
                (content_start, stop_end) if turn.target else None,
            )
        )
    generation_start: int | None = None
    stop_ids: tuple[int, ...] = ()
    if template.generation is not None:
        if not template.generation.stop_ids:
            raise ValueError(f"codec {codec_id} gives no stop IDs for generation")
        put(template.generation.open_ids, len(plan.turns))
        generation_start = len(token_ids)
        stop_ids = tuple(template.generation.stop_ids)

    rendered = RenderedConversation(
        sample_id=plan.sample_id,
        token_ids=tuple(token_ids),
        slot_index=tuple(slot_index),
        turn_index=tuple(turn_index),
        target_mask=tuple(target_mask),
        turns=tuple(turns),
        items=tuple(items),
        slots=plan.slots,
        slot_spans=tuple(slot_spans),
        generation_start=generation_start,
        stop_ids=stop_ids,
        codec_id=codec_id,
        template_id=template_id,
        layout_version=LAYOUT_VERSION,
        cache_key=cache_key(
            plan,
            codec_id=codec_id,
            template_id=template_id,
            slot_rows=rows,
            generation_prompt=generation_prompt,
        ),
    )
    _verify(rendered, plan, template, rows, vocab_size, reserved)
    return rendered


def _verify(
    rendered: RenderedConversation,
    plan: ConversationPlan,
    template: ConversationTemplate,
    rows: Mapping[SlotKey, int],
    vocab_size: int,
    reserved: frozenset[int],
) -> None:
    """Check labels, offsets and slots after insertion, from the arrays alone."""
    length = rendered.length
    columns = (rendered.slot_index, rendered.turn_index, rendered.target_mask)
    if any(len(column) != length for column in columns):
        raise AssertionError("rendered columns differ in length")
    cursor = len(template.prefix_ids)
    if rendered.token_ids[:cursor] != template.prefix_ids:
        raise AssertionError("the conversation prefix moved")
    slot_ranks: list[int] = []
    for turn, rendered_turn, delimiters in zip(
        plan.turns, rendered.turns, template.turns, strict=True
    ):
        if rendered_turn.start != cursor:
            raise AssertionError(
                f"turn {rendered_turn.turn_id} does not start where the last ended"
            )
        if rendered.token_ids[cursor : rendered_turn.content_start] != delimiters.open_ids:
            raise AssertionError(f"turn {rendered_turn.turn_id} lost its opening delimiter")
        cursor = rendered_turn.content_start
        turn_items = [item for item in rendered.items if item.turn_id == rendered_turn.turn_id]
        if len(turn_items) != len(turn.items):
            raise AssertionError(f"turn {rendered_turn.turn_id} lost an item")
        expected_target: list[int] = []
        for item, planned in zip(turn_items, turn.items, strict=True):
            if item.start != cursor:
                raise AssertionError(f"an item of turn {rendered_turn.turn_id} moved")
            span = range(item.start, item.end)
            if item.slot is None:
                if rendered.token_ids[item.start : item.end] != item.ids:
                    raise AssertionError("text tokens moved during insertion")
                if any(rendered.slot_index[p] != -1 for p in span):
                    raise AssertionError("a text position claims a slot")
                if reserved.intersection(item.ids):
                    raise AssertionError("content holds a reserved ID")
                expected_target += item.ids
            else:
                if item.slot != planned or item.end - item.start != rows[item.slot.key]:
                    raise AssertionError(f"slot {item.slot.key} has the wrong rows")
                if item.slot.sample_id != rendered.sample_id:
                    raise AssertionError("a slot belongs to another sample")
                if any(
                    rendered.token_ids[p] != OBSERVATION_ROW_ID
                    or rendered.slot_index[p] != item.slot.slot
                    or rendered.target_mask[p]
                    for p in span
                ):
                    raise AssertionError(f"slot {item.slot.key} rows are not structural")
                slot_ranks.append(item.slot.slot)
            if any(rendered.turn_index[p] != rendered_turn.turn_id for p in span):
                raise AssertionError("an item claims another turn")
            cursor = item.end
        if cursor != rendered_turn.content_end:
            raise AssertionError(f"turn {rendered_turn.turn_id} content end moved")
        stop = tuple(delimiters.stop_ids)
        after = rendered.token_ids[cursor : cursor + len(stop) + len(delimiters.separator_ids)]
        if after != stop + tuple(delimiters.separator_ids):
            raise AssertionError(f"turn {rendered_turn.turn_id} lost its closing delimiters")
        cursor += len(after)
        if rendered_turn.end != cursor:
            raise AssertionError(f"turn {rendered_turn.turn_id} end moved")
        supervised = [
            p for p in range(rendered_turn.start, rendered_turn.end) if rendered.target_mask[p]
        ]
        if turn.target:
            begin, end = rendered_turn.target_span or (0, 0)
            if supervised != list(range(begin, end)):
                raise AssertionError(f"turn {rendered_turn.turn_id} target span is not exact")
            if list(rendered.token_ids[begin:end]) != expected_target + list(stop):
                raise AssertionError(f"turn {rendered_turn.turn_id} target is not its answer")
        elif supervised:
            raise AssertionError(f"turn {rendered_turn.turn_id} is supervised but not a target")
    if slot_ranks != list(range(len(plan.slots))):
        raise AssertionError("slots are out of order")
    if template.generation is not None:
        if rendered.token_ids[cursor:] != template.generation.open_ids:
            raise AssertionError("the generation header moved")
    elif cursor != length:
        raise AssertionError("rows after the last turn")
    for position in range(length):
        token = rendered.token_ids[position]
        if rendered.slot_index[position] == -1 and not 0 <= token < vocab_size:
            raise AssertionError(f"position {position} holds {token}, not a vocabulary ID")


def render_batch(
    plan: SlotPlan,
    codec: TextCodec,
    *,
    slot_rows: Mapping[SlotKey, int] | None = None,
    generation_prompt: bool = False,
) -> tuple[RenderedConversation, ...]:
    """Render every conversation of a slot plan in batch order."""
    if type(plan) is not SlotPlan:
        raise ValueError("plan must be a SlotPlan")
    given = dict(slot_rows or {})
    known = {slot.key for slot in plan.slots}
    unknown = [key for key in given if key not in known]
    if unknown:
        raise ValueError(f"slot_rows names slots the plan does not hold: {unknown}")
    rendered = []
    for conversation in plan.conversations:
        own = {slot.key: given[slot.key] for slot in conversation.slots if slot.key in given}
        rendered.append(
            render(
                conversation,
                codec,
                slot_rows=own if conversation.slots else None,
                generation_prompt=generation_prompt,
            )
        )
    return tuple(rendered)


@dataclass(frozen=True, slots=True)
class CollatedSlot:
    """A slot's rows in a collated sequence, with its owner."""

    sample_id: int
    turn_id: int
    slot: int
    instance_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class CollatedConversations:
    """Rendered conversations joined in order; every row keeps its owner.

    Attributes:
        token_ids: Joined token IDs (:data:`OBSERVATION_ROW_ID` on observation rows).
        sample_ids: The owning sample of every row.
        turn_ids: The owning turn of every row (-1 for a conversation prefix).
        position_ids: Logical positions, restarting at 0 for each sample.
        target_mask: Supervised rows.
        slots: Every slot with its joined span, in order.
        offsets: Each conversation's ``(start, end)`` in the joined sequence.
        cache_keys: Each conversation's cache key.
    """

    token_ids: tuple[int, ...]
    sample_ids: tuple[int, ...]
    turn_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    target_mask: tuple[bool, ...]
    slots: tuple[CollatedSlot, ...]
    offsets: tuple[tuple[int, int], ...]
    cache_keys: tuple[str, ...]


def collate(rendered: Sequence[RenderedConversation]) -> CollatedConversations:
    """Join rendered conversations in order, carrying sample, turn and instance ownership.

    Raises:
        ValueError: on an empty input, a repeated sample or mixed codec,
            template or layout versions.
    """
    if not isinstance(rendered, Sequence) or not rendered:
        raise ValueError("rendered must be a nonempty sequence of RenderedConversation")
    if any(type(item) is not RenderedConversation for item in rendered):
        raise ValueError("rendered must contain only RenderedConversation")
    versions = {(item.codec_id, item.template_id, item.layout_version) for item in rendered}
    if len(versions) != 1:
        raise ValueError(
            f"cannot collate mixed codec, template or layout versions: {sorted(versions)}"
        )
    samples = [item.sample_id for item in rendered]
    if len(set(samples)) != len(samples):
        raise ValueError("a sample appears twice in the collation")
    token_ids: list[int] = []
    sample_ids: list[int] = []
    turn_ids: list[int] = []
    position_ids: list[int] = []
    target_mask: list[bool] = []
    slots: list[CollatedSlot] = []
    offsets: list[tuple[int, int]] = []
    for item in rendered:
        base = len(token_ids)
        token_ids += item.token_ids
        sample_ids += [item.sample_id] * item.length
        turn_ids += item.turn_index
        position_ids += range(item.length)
        target_mask += item.target_mask
        for slot, (start, end) in zip(item.slots, item.slot_spans, strict=True):
            slots.append(
                CollatedSlot(
                    slot.sample_id,
                    slot.turn_id,
                    slot.slot,
                    slot.instance_id,
                    base + start,
                    base + end,
                )
            )
        offsets.append((base, len(token_ids)))
    return CollatedConversations(
        tuple(token_ids),
        tuple(sample_ids),
        tuple(turn_ids),
        tuple(position_ids),
        tuple(target_mask),
        tuple(slots),
        tuple(offsets),
        tuple(item.cache_key for item in rendered),
    )
