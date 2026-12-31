"""Nemotron layout compilers: masked alignment, joint SFT, generation and structured prediction.

This module compiles S0 conversation plans (:mod:`src.layout.plan`) whose text a
codec has already tokenized into the physical row layouts that the released
Nemotron-Labs-Diffusion model runs. Importing it imports no torch: the tensor
builders, :func:`draw_corruption` and the reference executor
:func:`encode_layout` import torch (and the executor
:mod:`src.backends.nemotron_modes`) when they are called.

Inputs. A :class:`ConversationTokens` holds a
:class:`~src.layout.plan.ConversationPlan`, the native token runs of each turn
(:class:`TurnTokens`: the template header before the turn's content, one run
per text segment, and the end run that closes the content) and the number of
valid projected rows of every observation slot. A turn is laid out as header,
then its items in plan order (text runs and observation rows interleaved as
planned), then its end run. A target answer is its text run plus its end run
(M13: the answer tokens and the end-of-turn token). The compiler never
re-tokenizes: the caller guarantees that the runs concatenate to the native
tokenization of the rendered conversation, as M13's ``_layout`` checks for its
own renderer.

Rows. Each physical row has a :class:`Row`: its kind (``text``,
``observation``, ``query``, ``noisy``, ``block`` or ``padding``), its isolation
task, sample and turn, its logical position (the RoPE position inside its
task), its clean token ID, its slot and row inside the slot (or readout query
number), and on answer rows the answer-relative offset ``j`` and block
``j // block_length``. A noisy row names its clean counterpart. Physical
indices and logical positions are separate: positions restart at 0 in every
task, and padding has none.

Visibility (``True``: the query row, first index, may attend to the key row).
Rows of different tasks never see each other, and padding neither sees nor is
seen. Inside one task:

* ``alignment`` (``nemotron_masked_alignment``): one task per target turn,
  holding the conditioning prefix (every earlier turn, completed earlier
  answers included, and the answer header) and the answer rows. Later turns
  are left out. Every row sees every row of its task, as in the released
  bidirectional objective, so unmasked answer tokens are visible. Corrupted
  rows get the mask embedding and their clean values appear nowhere in the
  task. Corruption and loss masks are separate data, never part of visibility.
* ``joint_sft`` (``nemotron_joint_sft``): one task per sample. A clean causal
  stream (a clean row sees the clean rows at or before its position) runs to
  the end of the last target answer; rows after it are dropped. A noisy copy
  of each target answer follows. Blocks are answer-relative: noisy row ``j``
  of an answer sees the clean rows before ``answer start + (j //
  block_length) * block_length`` and the noisy rows of its own block of the
  same answer. So the first block, partial or not, sees the whole prompt, a
  block ID never depends on how many projected rows precede the answer, and no
  noisy row reaches its own clean copy, a later block or anything after its
  block. Clean rows never see noisy rows. A later answer's noisy rows see the
  earlier answers' clean rows (history).
* ``generation``: one task per request. The permitted prompt (the turns before
  the requested answer and its header, or all turns and the generation header
  of an open request; the requested reference answer is never laid out) is
  prefilled causally. The answer extent follows: ``ceil(max_new_tokens /
  block_length)`` whole blocks. In the ``refine`` view an extent row sees the
  prompt, every earlier block and its whole own block (bidirectional against
  the read-only prefix cache); in the ``commit`` view it sees the prompt,
  earlier blocks and its own block causally (the cache update). Prompt rows
  never see extent rows, so prompt states, and the prefill cache built from
  them, are never rewritten.
* ``structured``: one task per sample: the permitted prompt (as for
  generation) and the task's readout query rows, compacted and causal, as the
  M13 clean-context path (``encode_context``) requires. Training and
  prediction compile the same rows, because the requested answer and every
  later turn are never laid out.

Packing. A layout packs several conversations: tasks in conversation order,
then padding. :attr:`NemotronLayout.strategy` names how the released model
must run it. The released ``diffusion_lm=True`` branch drops every attention
mask, so a shared alignment stream cannot be isolated: alignment runs
``split_by_task``, one forward per task, as M13 does. Structured contexts and
generation requests also run one task at a time (M13's ``encode_context`` and
sampler do). Joint SFT runs through the released causal branch with an
explicit mask, which the released mask helper passes through unchanged:
:func:`encode_layout` runs it ``packed_mask`` (one forward with the visibility
as its mask, padding rows attending only to themselves so that no softmax row
is empty) or ``split_by_task``, and the tests check that both give the same
states. :meth:`NemotronLayout.split` returns the per-task layouts and their
pack rows; loss sums and counts add up exactly over tasks.

Corruption. :func:`draw_corruption` draws each answer from its own generator,
seeded by ``(seed, sample_id, turn_id)``, so packing, batching and order never
change a draw. Like ``nemotron_joint_sft.sample_corruption`` it draws ``t``
first and then one uniform per answer row, with ``p = (1 - eps) * t + eps``.
These draws differ from M13's single-stream draws for the same seed. With
``keys`` (a stable name per sample ID, such as the example ID) the generator
is seeded by ``(seed, key, turn_id)`` instead
(:func:`keyed_corruption_seed`), so the draw does not depend on the integer
sample ID a pack gave the sample either. The Nemotron adapter draws one batch
seed per compile and passes its example IDs as the keys.

Backward compatibility. For a single-turn, prefix-only conversation
(observations before the text of the prompt turns and one final target
answer) the alignment and joint SFT layouts equal M13's ``_layout`` rows, its
positions ``arange(L)``, its full bidirectional alignment visibility and
``nemotron_joint_sft.joint_visibility``; the generation prompt equals M13's
generation prompt layout.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .plan import ConversationPlan, LayoutLimitsV2, SlotPlan, TextSegment, bind_records

if TYPE_CHECKING:
    import torch
    from torch import Tensor

ALIGNMENT = "alignment"
JOINT_SFT = "joint_sft"
GENERATION = "generation"
STRUCTURED = "structured"
#: The four compiler modes.
MODES = (ALIGNMENT, JOINT_SFT, GENERATION, STRUCTURED)

TEXT = "text"
OBSERVATION = "observation"
QUERY = "query"
NOISY = "noisy"
BLOCK = "block"
PADDING = "padding"
#: Physical row kinds.
ROW_KINDS = (TEXT, OBSERVATION, QUERY, NOISY, BLOCK, PADDING)

SPLIT_BY_TASK = "split_by_task"
PACKED_MASK = "packed_mask"
#: Execution strategies (see the module notes).
STRATEGIES = (SPLIT_BY_TASK, PACKED_MASK)

REFINE = "refine"
COMMIT = "commit"
#: Generation visibility views.
GENERATION_VIEWS = (REFINE, COMMIT)

ALIGNMENT_TERM = "nemotron_masked_alignment"
CAUSAL_TERM = "nemotron_causal_ce"
DIFFUSION_TERM = "nemotron_block_diffusion"

DEFAULT_BLOCK_LENGTH = 32
DEFAULT_EPS = 1e-3
#: Default ceiling for one dense boolean visibility mask (bytes).
DEFAULT_MAX_MASK_BYTES = 64 * 1024 * 1024

_KIND_CODE = {kind: index for index, kind in enumerate(ROW_KINDS)}
_SEED_LABEL = "prism.layout.nemotron.corruption.v1"
_KEYED_SEED_LABEL = "prism.layout.nemotron.corruption.keyed.v1"
_CHUNK_ELEMENTS = 1 << 22

SlotKey = tuple[int, int, int, str]


class LayoutError(ValueError):
    """Raised when a plan cannot be compiled (bad input, ownership or request)."""


class LayoutLimitError(LayoutError):
    """Raised when a layout exceeds a configured limit or memory ceiling."""


def _count(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise LayoutError(f"{name} must be an integer >= {minimum}; got {value!r}")
    return value


def _ids(value: object, name: str, *, allow_empty: bool) -> tuple[int, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise LayoutError(f"{name} must be a sequence of token IDs")
    ids = tuple(value)
    for token in ids:
        if type(token) is not int or token < 0:
            raise LayoutError(f"{name} must hold integer token IDs >= 0; got {token!r}")
    if not allow_empty and not ids:
        raise LayoutError(f"{name} must be a nonempty run of token IDs")
    return ids


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class TurnTokens:
    """Native token runs of one plan turn, from the backend's codec and template.

    Attributes:
        header: Template rows before the turn's content (the role header, and
            whatever the template puts between the previous content and this
            one). Never supervised.
        texts: One nonempty run per :class:`~src.layout.plan.TextSegment` of
            the turn, in item order.
        end: Rows that close the turn's content and belong to it. For a target
            answer this is the supervised end-of-turn run (M13: the EOS token).
    """

    header: tuple[int, ...]
    texts: tuple[tuple[int, ...], ...]
    end: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "header", _ids(self.header, "header", allow_empty=True))
        if isinstance(self.texts, str | bytes) or not isinstance(self.texts, Sequence):
            raise LayoutError("texts must be a sequence of token-ID runs")
        texts = tuple(
            _ids(run, f"texts[{index}]", allow_empty=False) for index, run in enumerate(self.texts)
        )
        object.__setattr__(self, "texts", texts)
        object.__setattr__(self, "end", _ids(self.end, "end", allow_empty=True))


@dataclass(frozen=True, eq=False)
class ConversationTokens:
    """One plan conversation with its native token runs and projected row counts.

    Attributes:
        plan: The S0 conversation plan.
        turns: One :class:`TurnTokens` per plan turn.
        slot_rows: Valid projected rows of each slot, keyed by
            :attr:`ObservationSlot.key <src.layout.plan.ObservationSlot.key>`.
            Every slot needs an entry of at least 1, and every key must name a
            slot of this conversation (its own sample).
        closing: Template rows after the last turn: the generation header that
            opens a new answer when the plan has no target turn to answer.
        readout_rows: Task readout query rows that structured prediction
            appends after the permitted prompt (for example 8 for ALM edit).
    """

    plan: ConversationPlan
    turns: tuple[TurnTokens, ...]
    slot_rows: Mapping[SlotKey, int]
    closing: tuple[int, ...] = ()
    readout_rows: int = 0

    def __post_init__(self) -> None:
        plan = self.plan
        if type(plan) is not ConversationPlan:
            raise LayoutError("plan must be a ConversationPlan")
        if isinstance(self.turns, str | bytes) or not isinstance(self.turns, Sequence):
            raise LayoutError("turns must be a sequence of TurnTokens")
        turns = tuple(self.turns)
        if len(turns) != len(plan.turns):
            raise LayoutError(f"the plan has {len(plan.turns)} turns but {len(turns)} token turns")
        for turn_id, (turn, tokens) in enumerate(zip(plan.turns, turns, strict=True)):
            if type(tokens) is not TurnTokens:
                raise LayoutError(f"turns[{turn_id}] must be a TurnTokens")
            segments = sum(1 for item in turn.items if type(item) is TextSegment)
            if len(tokens.texts) != segments:
                raise LayoutError(
                    f"sample {plan.sample_id} turn {turn_id} has {segments} text segments "
                    f"but {len(tokens.texts)} token runs"
                )
        object.__setattr__(self, "turns", turns)
        if not isinstance(self.slot_rows, Mapping):
            raise LayoutError("slot_rows must map slot keys to valid projected row counts")
        expected = {slot.key for slot in plan.slots}
        counts: dict[SlotKey, int] = {}
        for key, rows in self.slot_rows.items():
            if not isinstance(key, tuple) or len(key) != 4:
                raise LayoutError(f"slot_rows key {key!r} must be (sample_id, turn_id, slot, id)")
            if key[0] != plan.sample_id:
                raise LayoutError(
                    f"invalid slot ownership: rows for slot {key} belong to sample {key[0]}, "
                    f"not to sample {plan.sample_id}"
                )
            if key not in expected:
                raise LayoutError(
                    f"invalid slot ownership: sample {plan.sample_id} has no slot {key}"
                )
            counts[key] = _count(rows, f"valid projected rows of slot {key}", minimum=1)
        missing = sorted(expected - set(counts))
        if missing:
            raise LayoutError(f"missing valid projected row counts for slots {missing}")
        object.__setattr__(self, "slot_rows", MappingProxyType(counts))
        object.__setattr__(self, "closing", _ids(self.closing, "closing", allow_empty=True))
        _count(self.readout_rows, "readout_rows", minimum=0)

    @property
    def sample_id(self) -> int:
        """Return the plan's sample ID."""
        return self.plan.sample_id


def slot_rows_from_records(plan: ConversationPlan, records: Iterable[Any]) -> dict[SlotKey, int]:
    """Bind S0 observation records to a conversation's slots; return their valid row counts.

    Uses :func:`src.layout.plan.bind_records`, so a record of another sample, a
    missing, duplicate, absent or role-mismatched record is refused.

    Raises:
        ValueError: as :func:`~src.layout.plan.bind_records` does.
    """
    bound = bind_records(SlotPlan((plan,)), records)
    return {record.key: int(record.valid_count) for record in bound}


# ---------------------------------------------------------------- outputs


@dataclass(frozen=True, slots=True)
class Row:
    """One physical row of a compiled layout (``-1`` marks a field that does not apply).

    Attributes:
        kind: One of :data:`ROW_KINDS`.
        task: Isolation task index; ``-1`` on padding.
        sample_id: Owning sample; ``-1`` on padding.
        turn: Plan turn the row belongs to (a header belongs to its turn; an
            extent row to the requested answer turn).
        position: Logical (RoPE) position inside the task.
        token: Clean native token ID of a text or noisy row.
        slot: Slot rank of an observation row.
        item_row: Row inside its observation slot, or the readout query number.
        offset: Answer-relative index ``j`` of an answer, noisy or extent row.
        block: ``j // block_length`` of a joint SFT or generation answer row.
        copy_of: Physical row of a noisy row's clean counterpart.
    """

    kind: str
    task: int = -1
    sample_id: int = -1
    turn: int = -1
    position: int = -1
    token: int = -1
    slot: int = -1
    item_row: int = -1
    offset: int = -1
    block: int = -1
    copy_of: int = -1


@dataclass(frozen=True, slots=True)
class AnswerSpan:
    """One answer inside a task.

    Attributes:
        sample_id: Owning sample.
        turn_id: The answer's plan turn (``len(turns)`` for an open request).
        length: Answer rows (text run plus end run), or the extent rows.
        position: Logical position of the answer's first row.
        clean_start: Physical row of the first clean answer row, or -1.
        noisy_start: Physical row of the first noisy copy (joint SFT) or the
            first extent row (generation), or -1.
    """

    sample_id: int
    turn_id: int
    length: int
    position: int
    clean_start: int = -1
    noisy_start: int = -1


@dataclass(frozen=True, slots=True)
class LayoutTask:
    """One isolation unit: rows ``start..stop-1`` see only each other.

    Attributes:
        index: Task index in the layout.
        sample_id: Owning sample.
        turn_id: The answer turn of an alignment, generation or structured
            task; -1 for a joint SFT stream (which holds every target).
        start: First physical row.
        stop: One past the last physical row.
        answers: The task's answers in turn order.
        prompt_rows: Conditioning rows (rows that are no answer, noisy or
            extent row).
    """

    index: int
    sample_id: int
    turn_id: int
    start: int
    stop: int
    answers: tuple[AnswerSpan, ...]
    prompt_rows: int

    @property
    def length(self) -> int:
        """Return the number of physical rows."""
        return self.stop - self.start


@dataclass(frozen=True, slots=True)
class Target:
    """One supervised token and the row whose final state predicts it.

    Attributes:
        term: :data:`ALIGNMENT_TERM`, :data:`CAUSAL_TERM` or :data:`DIFFUSION_TERM`.
        sample_id: Owning sample.
        turn_id: The answer turn.
        offset: Answer-relative index of the token.
        token: The clean target token ID.
        row: Physical row whose state feeds the head.
        corruptible: True when the target is scored only if its row is
            corrupted (alignment and diffusion terms).
    """

    term: str
    sample_id: int
    turn_id: int
    offset: int
    token: int
    row: int
    corruptible: bool

    @property
    def key(self) -> tuple[str, int, int, int]:
        """Return ``(term, sample_id, turn_id, offset)``, independent of packing."""
        return (self.term, self.sample_id, self.turn_id, self.offset)


@dataclass(frozen=True, slots=True)
class GenerationExtent:
    """Rounded answer extent of one generation request.

    Attributes:
        max_new_tokens: Requested committed-token budget.
        block_length: Tokens per block (also the most refinement steps a
            block may take, as released).
        blocks: ``ceil(max_new_tokens / block_length)``.
        rows: ``blocks * block_length`` extent rows.
        worst_case_forwards: Denoiser forwards at most: the prefill plus, per
            block, ``block_length`` refinements and one cache extension; 0
            when no token is requested (the sampler returns at once).
    """

    max_new_tokens: int
    block_length: int
    blocks: int
    rows: int
    worst_case_forwards: int


def generation_extent(
    max_new_tokens: int, block_length: int = DEFAULT_BLOCK_LENGTH
) -> GenerationExtent:
    """Return the rounded extent of a request (whole blocks, as the released sampler decodes).

    Raises:
        LayoutError: if ``max_new_tokens < 0`` or ``block_length < 1``.
    """
    tokens = _count(max_new_tokens, "max_new_tokens", minimum=0)
    block = _count(block_length, "block_length", minimum=1)
    blocks = -(-tokens // block)
    forwards = 1 + blocks * (block + 1) if blocks else 0
    return GenerationExtent(tokens, block, blocks, blocks * block, forwards)


@dataclass(frozen=True, eq=False)
class NemotronLayout:
    """A compiled pack: rows, tasks, targets and the execution strategy.

    Attributes:
        mode: One of :data:`MODES`.
        rows: One :class:`Row` per physical row; tasks are contiguous and in
            pack order, padding comes last.
        tasks: The isolation tasks.
        targets: Every candidate target (corruption decides which corruptible
            ones are scored).
        strategy: How the released model runs the pack (:data:`STRATEGIES`).
        block_length: Answer block length (joint SFT, generation) or None.
        extent: The generation extent, or None.
    """

    mode: str
    rows: tuple[Row, ...]
    tasks: tuple[LayoutTask, ...]
    targets: tuple[Target, ...]
    strategy: str
    block_length: int | None = None
    extent: GenerationExtent | None = None

    @property
    def num_rows(self) -> int:
        """Return the number of physical rows, padding included."""
        return len(self.rows)

    @property
    def sample_ids(self) -> tuple[int, ...]:
        """Return the samples in pack order."""
        found: list[int] = []
        for task in self.tasks:
            if task.sample_id not in found:
                found.append(task.sample_id)
        return tuple(found)

    @property
    def padding_rows(self) -> int:
        """Return the number of padding rows."""
        return sum(1 for row in self.rows if row.kind == PADDING)

    @property
    def positions(self) -> tuple[int, ...]:
        """Return every row's logical position (-1 on padding)."""
        return tuple(row.position for row in self.rows)

    @property
    def corruption_rows(self) -> tuple[int, ...]:
        """Return the rows a corruption may replace with the mask embedding.

        Alignment: the answer rows. Joint SFT: the noisy rows. Clean prompt,
        observation and history rows are never eligible.
        """
        if self.mode == ALIGNMENT:
            return tuple(
                i for i, row in enumerate(self.rows) if row.kind == TEXT and row.offset >= 0
            )
        if self.mode == JOINT_SFT:
            return tuple(i for i, row in enumerate(self.rows) if row.kind == NOISY)
        return ()

    def answer(self, sample_id: int, turn_id: int) -> AnswerSpan:
        """Return the answer span of ``(sample_id, turn_id)``.

        Raises:
            KeyError: if the layout has no such answer.
        """
        for task in self.tasks:
            for span in task.answers:
                if span.sample_id == sample_id and span.turn_id == turn_id:
                    return span
        raise KeyError((sample_id, turn_id))

    def efficiency(self) -> dict[str, float | int | str]:
        """Return the execution report: strategy, forwards, real and padded rows."""
        real = self.num_rows - self.padding_rows
        if self.strategy == PACKED_MASK:
            forwards = 1
            computed = self.num_rows
        else:
            forwards = len(self.tasks)
            computed = real
        return {
            "strategy": self.strategy,
            "forwards": forwards,
            "real_rows": real,
            "physical_rows": self.num_rows,
            "computed_rows": computed,
            "utilization": real / computed if computed else 0.0,
        }

    def visibility(
        self, view: str | None = None, *, max_bytes: int = DEFAULT_MAX_MASK_BYTES
    ) -> Tensor:
        """Return the dense ``[N, N]`` boolean visibility (see the module notes).

        Args:
            view: Generation only: ``"refine"`` (default) or ``"commit"``.
            max_bytes: Ceiling for the mask; checked before allocating.

        Raises:
            LayoutLimitError: if ``N * N`` bytes exceed ``max_bytes``.
            LayoutError: for a view that does not apply to the mode.
        """
        return _visibility(self, _view(self.mode, view), max_bytes=max_bytes)

    def attention_mask(
        self,
        view: str | None = None,
        *,
        implementation: str = "sdpa",
        dtype: torch.dtype | None = None,
        max_bytes: int = DEFAULT_MAX_MASK_BYTES,
    ) -> Tensor:
        """Return the explicit ``[1, 1, N, N]`` mask for the released causal branch.

        It is :meth:`visibility` plus a self-edge on each padding row, so no
        softmax row is empty; nothing else sees a padding row. SDPA takes the
        boolean mask, eager an additive ``0`` / ``finfo(dtype).min`` mask.

        Raises:
            LayoutError: for an implementation other than ``sdpa`` or ``eager``.
        """
        import torch

        allowed = self.visibility(view, max_bytes=max_bytes)
        pad = torch.tensor([row.kind == PADDING for row in self.rows], dtype=torch.bool)
        allowed = allowed | torch.diag(pad)
        if implementation == "sdpa":
            return allowed[None, None]
        if implementation == "eager":
            dtype = torch.float32 if dtype is None else dtype
            additive = torch.zeros(allowed.shape, dtype=dtype)
            return additive.masked_fill(~allowed, torch.finfo(dtype).min)[None, None]
        raise LayoutError(f"attention implementation {implementation!r} is not sdpa or eager")

    def split(self) -> tuple[tuple[NemotronLayout, tuple[int, ...]], ...]:
        """Return one single-task layout per task and the pack rows it came from."""
        parts = []
        for task in self.tasks:
            shift = task.start
            rows = tuple(
                replace(
                    row,
                    task=0,
                    copy_of=row.copy_of - shift if row.copy_of >= 0 else -1,
                )
                for row in self.rows[task.start : task.stop]
            )
            answers = tuple(
                replace(
                    span,
                    clean_start=span.clean_start - shift if span.clean_start >= 0 else -1,
                    noisy_start=span.noisy_start - shift if span.noisy_start >= 0 else -1,
                )
                for span in task.answers
            )
            targets = tuple(
                replace(target, row=target.row - shift)
                for target in self.targets
                if task.start <= target.row < task.stop
            )
            single = NemotronLayout(
                mode=self.mode,
                rows=rows,
                tasks=(replace(task, index=0, start=0, stop=task.length, answers=answers),),
                targets=targets,
                strategy=self.strategy,
                block_length=self.block_length,
                extent=self.extent,
            )
            parts.append((single, tuple(range(task.start, task.stop))))
        return tuple(parts)


# ------------------------------------------------------------- compilers


class _Builder:
    """Accumulates rows, tasks and targets of one pack."""

    def __init__(self, mode: str, block_length: int | None) -> None:
        self.mode = mode
        self.block_length = block_length
        self.rows: list[Row] = []
        self.tasks: list[LayoutTask] = []
        self.targets: list[Target] = []

    def run(self, task: int, sample: int, turn: int, ids: Sequence[int], position: int) -> int:
        for token in ids:
            self.rows.append(Row(TEXT, task, sample, turn, position, token))
            position += 1
        return position

    def items(
        self, task: int, conversation: ConversationTokens, turn_id: int, position: int
    ) -> int:
        """Lay out a turn's text runs and observation rows in plan order."""
        sample = conversation.sample_id
        runs = iter(conversation.turns[turn_id].texts)
        for item in conversation.plan.turns[turn_id].items:
            if isinstance(item, TextSegment):
                position = self.run(task, sample, turn_id, next(runs), position)
                continue
            for index in range(conversation.slot_rows[item.key]):
                self.rows.append(
                    Row(
                        OBSERVATION, task, sample, turn_id, position, slot=item.slot, item_row=index
                    )
                )
                position += 1
        return position

    def history(
        self, task: int, conversation: ConversationTokens, turn_id: int, position: int
    ) -> int:
        """Lay out a whole turn as clean context: header, items, end."""
        tokens = conversation.turns[turn_id]
        sample = conversation.sample_id
        position = self.run(task, sample, turn_id, tokens.header, position)
        position = self.items(task, conversation, turn_id, position)
        return self.run(task, sample, turn_id, tokens.end, position)

    def answer(
        self, task: int, conversation: ConversationTokens, turn_id: int, position: int
    ) -> AnswerSpan:
        """Lay out a target answer's clean rows (its header must precede them)."""
        tokens = conversation.turns[turn_id]
        ids = tokens.texts[0] + tokens.end
        start = len(self.rows)
        block = self.block_length
        for offset, token in enumerate(ids):
            self.rows.append(
                Row(
                    TEXT,
                    task,
                    conversation.sample_id,
                    turn_id,
                    position + offset,
                    token,
                    offset=offset,
                    block=offset // block if block else -1,
                )
            )
        return AnswerSpan(conversation.sample_id, turn_id, len(ids), position, clean_start=start)

    def close(self, task: LayoutTask) -> None:
        self.tasks.append(task)

    def prompt_count(self, start: int) -> int:
        return sum(
            1
            for row in self.rows[start:]
            if row.kind in (TEXT, OBSERVATION, QUERY) and row.offset < 0
        )

    def pad(self, pad_to: int | None) -> None:
        if pad_to is None:
            return
        _count(pad_to, "pad_to", minimum=1)
        if pad_to < len(self.rows):
            raise LayoutLimitError(f"the pack needs {len(self.rows)} rows; pad_to is {pad_to}")
        self.rows.extend(Row(PADDING) for _ in range(pad_to - len(self.rows)))

    def build(self, strategy: str, extent: GenerationExtent | None = None) -> NemotronLayout:
        return NemotronLayout(
            mode=self.mode,
            rows=tuple(self.rows),
            tasks=tuple(self.tasks),
            targets=tuple(self.targets),
            strategy=strategy,
            block_length=self.block_length,
            extent=extent,
        )


def _conversations(conversations: object) -> tuple[ConversationTokens, ...]:
    if isinstance(conversations, ConversationTokens) or not isinstance(conversations, Sequence):
        raise LayoutError("conversations must be a sequence of ConversationTokens")
    found = tuple(conversations)
    if not found:
        raise LayoutError("a pack needs at least one conversation")
    seen: set[int] = set()
    for index, conversation in enumerate(found):
        if type(conversation) is not ConversationTokens:
            raise LayoutError(f"conversations[{index}] must be a ConversationTokens")
        if conversation.sample_id in seen:
            raise LayoutError(
                f"invalid ownership: sample {conversation.sample_id} appears twice in one pack"
            )
        seen.add(conversation.sample_id)
    return found


def _targets(conversation: ConversationTokens) -> tuple[int, ...]:
    targets = conversation.plan.target_turns
    if not targets:
        raise LayoutError(
            f"sample {conversation.sample_id} has no target turn; a training layout needs one"
        )
    for turn_id in targets:
        if turn_id == 0:
            raise LayoutError(
                f"sample {conversation.sample_id}: a target answer needs at least one prompt turn"
            )
    return targets


def _check_answer_position(conversation: ConversationTokens, turn_id: int, position: int) -> None:
    if position < 1:
        raise LayoutError(
            f"sample {conversation.sample_id} turn {turn_id}: the answer has no conditioning "
            "rows (it would start at position 0, without a causal predictor)"
        )


def compile_alignment(
    conversations: Sequence[ConversationTokens], *, pad_to: int | None = None
) -> NemotronLayout:
    """Compile a masked-alignment pack: one bidirectional task per target turn.

    Args:
        conversations: The pack's conversations, each with at least one target.
        pad_to: Total physical rows after padding, or None for no padding.

    Returns:
        The layout; its strategy is ``split_by_task`` because the released
        bidirectional branch ignores attention masks.

    Raises:
        LayoutError: on invalid input or ownership.
        LayoutLimitError: if the pack exceeds ``pad_to``.
    """
    builder = _Builder(ALIGNMENT, None)
    for conversation in _conversations(conversations):
        sample = conversation.sample_id
        for turn_id in _targets(conversation):
            index = len(builder.tasks)
            start = len(builder.rows)
            position = 0
            for earlier in range(turn_id):
                position = builder.history(index, conversation, earlier, position)
            header = conversation.turns[turn_id].header
            position = builder.run(index, sample, turn_id, header, position)
            _check_answer_position(conversation, turn_id, position)
            prompt = builder.prompt_count(start)
            span = builder.answer(index, conversation, turn_id, position)
            for offset in range(span.length):
                row = span.clean_start + offset
                builder.targets.append(
                    Target(
                        ALIGNMENT_TERM, sample, turn_id, offset, builder.rows[row].token, row, True
                    )
                )
            builder.close(
                LayoutTask(index, sample, turn_id, start, len(builder.rows), (span,), prompt)
            )
    builder.pad(pad_to)
    return builder.build(SPLIT_BY_TASK)


def compile_joint_sft(
    conversations: Sequence[ConversationTokens],
    *,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    pad_to: int | None = None,
    strategy: str = PACKED_MASK,
) -> NemotronLayout:
    """Compile a joint SFT pack: per sample a clean causal stream plus noisy answer blocks.

    Args:
        conversations: The pack's conversations, each with at least one target.
        block_length: Answer-relative block length (the model's ``block_size``).
        pad_to: Total physical rows after padding, or None for no padding.
        strategy: ``packed_mask`` (one masked forward) or ``split_by_task``.

    Returns:
        The layout with causal and diffusion targets.

    Raises:
        LayoutError: on invalid input, ownership or strategy.
        LayoutLimitError: if the pack exceeds ``pad_to``.
    """
    block = _count(block_length, "block_length", minimum=1)
    if strategy not in STRATEGIES:
        raise LayoutError(f"strategy must be one of {STRATEGIES}; got {strategy!r}")
    builder = _Builder(JOINT_SFT, block)
    for conversation in _conversations(conversations):
        sample = conversation.sample_id
        targets = _targets(conversation)
        index = len(builder.tasks)
        start = len(builder.rows)
        position = 0
        spans: list[AnswerSpan] = []
        for turn_id in range(targets[-1] + 1):
            if turn_id not in targets:
                position = builder.history(index, conversation, turn_id, position)
                continue
            header = conversation.turns[turn_id].header
            position = builder.run(index, sample, turn_id, header, position)
            _check_answer_position(conversation, turn_id, position)
            span = builder.answer(index, conversation, turn_id, position)
            spans.append(span)
            position += span.length
        prompt = builder.prompt_count(start)
        finished: list[AnswerSpan] = []
        for span in spans:
            noisy_start = len(builder.rows)
            for offset in range(span.length):
                clean = span.clean_start + offset
                builder.rows.append(
                    Row(
                        NOISY,
                        index,
                        sample,
                        span.turn_id,
                        span.position + offset,
                        builder.rows[clean].token,
                        offset=offset,
                        block=offset // block,
                        copy_of=clean,
                    )
                )
            finished.append(replace(span, noisy_start=noisy_start))
        for span in finished:
            for offset in range(span.length):
                token = builder.rows[span.clean_start + offset].token
                predictor = start + span.position + offset - 1
                builder.targets.append(
                    Target(CAUSAL_TERM, sample, span.turn_id, offset, token, predictor, False)
                )
            for offset in range(span.length):
                token = builder.rows[span.clean_start + offset].token
                row = span.noisy_start + offset
                builder.targets.append(
                    Target(DIFFUSION_TERM, sample, span.turn_id, offset, token, row, True)
                )
        builder.close(
            LayoutTask(index, sample, -1, start, len(builder.rows), tuple(finished), prompt)
        )
    builder.pad(pad_to)
    return builder.build(strategy)


def _requests(conversation: ConversationTokens) -> tuple[int | None, ...]:
    """Return the requested answer turns: every target turn, or None for one open request."""
    targets = conversation.plan.target_turns
    if targets:
        if targets[0] == 0:
            raise LayoutError(
                f"sample {conversation.sample_id}: a target answer needs at least one prompt turn"
            )
        return targets
    if not conversation.closing:
        raise LayoutError(
            f"sample {conversation.sample_id}: an open request needs the generation header "
            "in closing"
        )
    return (None,)


def _prompt(
    builder: _Builder, index: int, conversation: ConversationTokens, answer_turn: int | None
) -> tuple[int, int]:
    """Lay out the permitted prompt; return ``(position, answer turn ID)``."""
    sample = conversation.sample_id
    position = 0
    if answer_turn is None:
        for turn_id in range(len(conversation.turns)):
            position = builder.history(index, conversation, turn_id, position)
        turn = len(conversation.turns)
        position = builder.run(index, sample, turn, conversation.closing, position)
        return position, turn
    for turn_id in range(answer_turn):
        position = builder.history(index, conversation, turn_id, position)
    header = conversation.turns[answer_turn].header
    position = builder.run(index, sample, answer_turn, header, position)
    return position, answer_turn


def compile_generation(
    conversations: Sequence[ConversationTokens],
    *,
    max_new_tokens: int,
    block_length: int = DEFAULT_BLOCK_LENGTH,
) -> NemotronLayout:
    """Compile generation requests: causal prompt prefill plus whole answer blocks.

    Every target turn of a conversation is one request (one task; requests
    run one at a time, as M13's sampler does): the turns before it, completed
    earlier answers included, and its header. Its reference text and every
    later turn are never laid out. A plan without a target is one open
    request: every turn, then ``closing`` (the generation header).

    Args:
        conversations: The conversations to answer.
        max_new_tokens: Committed-token budget of each request (``>= 0``).
        block_length: Tokens per block.

    Returns:
        The layout; ``extent`` holds the rounded budget.

    Raises:
        LayoutError: on invalid input or request.
    """
    extent = generation_extent(max_new_tokens, block_length)
    builder = _Builder(GENERATION, extent.block_length)
    for conversation in _conversations(conversations):
        sample = conversation.sample_id
        for requested in _requests(conversation):
            index = len(builder.tasks)
            start = len(builder.rows)
            position, turn = _prompt(builder, index, conversation, requested)
            _check_answer_position(conversation, turn, position)
            prompt = builder.prompt_count(start)
            first = len(builder.rows)
            for offset in range(extent.rows):
                builder.rows.append(
                    Row(
                        BLOCK,
                        index,
                        sample,
                        turn,
                        position + offset,
                        offset=offset,
                        block=offset // extent.block_length,
                    )
                )
            noisy_start = first if extent.rows else -1
            span = AnswerSpan(sample, turn, extent.rows, position, noisy_start=noisy_start)
            builder.close(
                LayoutTask(index, sample, turn, start, len(builder.rows), (span,), prompt)
            )
    return builder.build(SPLIT_BY_TASK, extent)


def compile_structured(
    conversations: Sequence[ConversationTokens], *, pad_to: int | None = None
) -> NemotronLayout:
    """Compile structured-prediction contexts for the M13 clean-context path.

    One task per request, chosen as in :func:`compile_generation`: the
    permitted prompt, then the conversation's ``readout_rows`` query rows, all
    causal. Training and prediction give the same rows, because the requested
    answer (the reference outcome) and later turns are never laid out.

    Args:
        conversations: The conversations to read out.
        pad_to: Total physical rows after padding, or None.

    Returns:
        The layout (strategy ``split_by_task``; see :func:`clean_context`).

    Raises:
        LayoutError: on invalid input or request.
    """
    builder = _Builder(STRUCTURED, None)
    for conversation in _conversations(conversations):
        sample = conversation.sample_id
        for requested in _requests(conversation):
            index = len(builder.tasks)
            start = len(builder.rows)
            position, turn = _prompt(builder, index, conversation, requested)
            _check_answer_position(conversation, turn, position)
            for number in range(conversation.readout_rows):
                builder.rows.append(Row(QUERY, index, sample, turn, position, item_row=number))
                position += 1
            prompt = builder.prompt_count(start)
            builder.close(LayoutTask(index, sample, turn, start, len(builder.rows), (), prompt))
    builder.pad(pad_to)
    return builder.build(SPLIT_BY_TASK)


# ------------------------------------------------------------- visibility


def _view(mode: str, view: str | None) -> str | None:
    if mode == GENERATION:
        view = REFINE if view is None else view
        if view not in GENERATION_VIEWS:
            raise LayoutError(f"a generation view must be one of {GENERATION_VIEWS}; got {view!r}")
        return view
    if view is not None:
        raise LayoutError(f"{mode} layouts have one visibility; got view {view!r}")
    return None


def _visibility(layout: NemotronLayout, view: str | None, *, max_bytes: int) -> Tensor:
    import torch

    count = layout.num_rows
    _count(max_bytes, "max_bytes", minimum=1)
    if count * count > max_bytes:
        raise LayoutLimitError(
            f"a dense {count} x {count} visibility mask needs {count * count} bytes; "
            f"the ceiling is {max_bytes}"
        )
    rows = layout.rows
    starts = {
        (task.index, span.turn_id): span.position for task in layout.tasks for span in task.answers
    }
    block = layout.block_length or 0
    limit = [
        starts[(row.task, row.turn)] + row.block * block if row.kind == NOISY else -1
        for row in rows
    ]

    def column(values: Iterable[int]) -> Tensor:
        return torch.tensor(list(values), dtype=torch.long)

    kind = column(_KIND_CODE[row.kind] for row in rows)
    task = column(row.task for row in rows)
    turn = column(row.turn for row in rows)
    position = column(row.position for row in rows)
    blocks = column(row.block for row in rows)
    bound = column(limit)
    noisy = kind == _KIND_CODE[NOISY]
    extent = kind == _KIND_CODE[BLOCK]
    real = task >= 0
    out = torch.zeros((count, count), dtype=torch.bool)
    step = max(1, _CHUNK_ELEMENTS // max(count, 1))
    for first in range(0, count, step):
        last = min(count, first + step)
        q = slice(first, last)
        same = (task[q, None] == task[None, :]) & real[q, None]
        earlier = position[None, :] <= position[q, None]
        if layout.mode == ALIGNMENT:
            allowed = same
        elif layout.mode == STRUCTURED:
            allowed = same & earlier
        elif layout.mode == JOINT_SFT:
            clean_q, clean_k = ~noisy[q, None], ~noisy[None, :]
            clean_clean = clean_q & clean_k & earlier
            noisy_clean = noisy[q, None] & clean_k & (position[None, :] < bound[q, None])
            noisy_noisy = (
                noisy[q, None]
                & noisy[None, :]
                & (turn[q, None] == turn[None, :])
                & (blocks[q, None] == blocks[None, :])
            )
            allowed = same & (clean_clean | noisy_clean | noisy_noisy)
        else:
            prompt_q, prompt_k = ~extent[q, None], ~extent[None, :]
            own = blocks[None, :] == blocks[q, None]
            if view == COMMIT:
                own = own & earlier
            reach = extent[q, None] & extent[None, :] & ((blocks[None, :] < blocks[q, None]) | own)
            allowed = same & (
                (prompt_q & prompt_k & earlier) | (extent[q, None] & prompt_k) | reach
            )
        out[q] = allowed
    return out


# ------------------------------------------------------------- corruption


@dataclass(frozen=True, slots=True)
class AnswerCorruption:
    """The corruption of one answer.

    Attributes:
        sample_id: Owning sample.
        turn_id: The answer turn.
        t: The time draw (an exact float32 value).
        p: ``(1 - eps) * t + eps`` (an exact float32 value).
        masked: One flag per answer row: True replaces the row with the mask.
    """

    sample_id: int
    turn_id: int
    t: float
    p: float
    masked: tuple[bool, ...]


def corruption_seed(seed: int, sample_id: int, turn_id: int) -> int:
    """Return the generator seed of one answer's corruption (stable across packings)."""
    _count(seed, "seed", minimum=0)
    text = f"{_SEED_LABEL}:{seed}:{sample_id}:{turn_id}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def keyed_corruption_seed(seed: int, key: str, turn_id: int) -> int:
    """Return the generator seed of one answer named by a stable sample key.

    The key is the caller's logical sample name (for example an example ID),
    so the seed never depends on the integer sample ID a pack assigned.
    """
    _count(seed, "seed", minimum=0)
    _count(turn_id, "turn_id", minimum=0)
    if type(key) is not str or not key:
        raise LayoutError(f"a sample key must be a nonempty string; got {key!r}")
    text = f"{_KEYED_SEED_LABEL}:{seed}:{turn_id}:{key}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def _sample_keys(layout: NemotronLayout, keys: object) -> Mapping[int, str]:
    if not isinstance(keys, Mapping):
        raise LayoutError("keys must map sample IDs to stable sample keys")
    samples = set(layout.sample_ids)
    if set(keys) != samples:
        raise LayoutError(
            f"keys must name exactly the layout's samples {sorted(samples)}; "
            f"got {sorted(keys, key=repr)}"
        )
    values = list(keys.values())
    for value in values:
        if type(value) is not str or not value:
            raise LayoutError(f"a sample key must be a nonempty string; got {value!r}")
    if len(set(values)) != len(values):
        raise LayoutError("two samples share one key")
    return keys


def draw_corruption(
    layout: NemotronLayout,
    *,
    seed: int,
    eps: float = DEFAULT_EPS,
    keys: Mapping[int, str] | None = None,
) -> dict[tuple[int, int], AnswerCorruption]:
    """Draw every answer's corruption from its own ``(seed, sample, turn)`` generator.

    Args:
        layout: An alignment or joint SFT layout.
        seed: The batch seed (``>= 0``).
        eps: Corruption floor: ``p = (1 - eps) * t + eps``.
        keys: Optional stable key per sample ID. When given, each answer's
            generator is seeded by ``(seed, key, turn)``
            (:func:`keyed_corruption_seed`) instead of the integer sample ID,
            so a sample draws the same flags whatever ID or pack position it
            gets. It must name every sample of the layout, with distinct
            nonempty keys.

    Returns:
        A mapping from ``(sample_id, turn_id)`` to its :class:`AnswerCorruption`.

    Raises:
        LayoutError: for a layout without corruptible answers, a bad ``eps``
            or bad ``keys``.
    """
    import torch

    if layout.mode not in (ALIGNMENT, JOINT_SFT):
        raise LayoutError(f"{layout.mode} layouts have no corruption")
    if isinstance(eps, bool) or not isinstance(eps, int | float) or not 0.0 <= eps < 1.0:
        raise LayoutError(f"eps must be a number in [0, 1); got {eps!r}")
    named = None if keys is None else _sample_keys(layout, keys)
    draws: dict[tuple[int, int], AnswerCorruption] = {}
    for task in layout.tasks:
        for span in task.answers:
            generator = torch.Generator(device="cpu")
            if named is None:
                generator.manual_seed(corruption_seed(seed, span.sample_id, span.turn_id))
            else:
                generator.manual_seed(
                    keyed_corruption_seed(seed, named[span.sample_id], span.turn_id)
                )
            t = torch.rand((), generator=generator, dtype=torch.float32)
            p = (1 - eps) * t + eps
            chosen = torch.rand(span.length, generator=generator, dtype=torch.float32) < p
            draws[(span.sample_id, span.turn_id)] = AnswerCorruption(
                span.sample_id, span.turn_id, float(t), float(p), tuple(bool(v) for v in chosen)
            )
    return draws


def _corruption_for(
    layout: NemotronLayout, corruption: Mapping[tuple[int, int], AnswerCorruption]
) -> None:
    for task in layout.tasks:
        for span in task.answers:
            record = corruption.get((span.sample_id, span.turn_id))
            if record is None:
                raise LayoutError(f"no corruption for sample {span.sample_id} turn {span.turn_id}")
            if (record.sample_id, record.turn_id) != (span.sample_id, span.turn_id):
                raise LayoutError(
                    f"the corruption under sample {span.sample_id} turn {span.turn_id} names "
                    f"sample {record.sample_id} turn {record.turn_id}"
                )
            if len(record.masked) != span.length:
                raise LayoutError(
                    f"the corruption of sample {span.sample_id} turn {span.turn_id} has "
                    f"{len(record.masked)} flags for {span.length} answer rows"
                )


def input_token_ids(
    layout: NemotronLayout,
    corruption: Mapping[tuple[int, int], AnswerCorruption] | None,
    *,
    mask_token_id: int,
) -> tuple[int, ...]:
    """Return the token ID each row embeds; -1 on observation, query and padding rows.

    Corrupted answer rows (alignment) and corrupted noisy rows (joint SFT) get
    ``mask_token_id``; generation extent rows start as the mask. Clean rows
    always keep their clean IDs.
    """
    _count(mask_token_id, "mask_token_id", minimum=0)
    if layout.mode in (ALIGNMENT, JOINT_SFT):
        if corruption is None:
            raise LayoutError(f"{layout.mode} layouts need a corruption")
        _corruption_for(layout, corruption)
    corrupted_kind = TEXT if layout.mode == ALIGNMENT else NOISY
    ids: list[int] = []
    for row in layout.rows:
        if row.kind == BLOCK:
            ids.append(mask_token_id)
        elif row.kind in (TEXT, NOISY):
            if corruption is not None and row.kind == corrupted_kind and row.offset >= 0:
                masked = corruption[(row.sample_id, row.turn)].masked[row.offset]
                ids.append(mask_token_id if masked else row.token)
            else:
                ids.append(row.token)
        else:
            ids.append(-1)
    return tuple(ids)


def loss_weights(
    layout: NemotronLayout, corruption: Mapping[tuple[int, int], AnswerCorruption]
) -> tuple[float, ...]:
    """Return one weight per target: 1 for causal targets, ``1/p`` when corrupted, else 0."""
    _corruption_for(layout, corruption)
    weights = []
    for target in layout.targets:
        if not target.corruptible:
            weights.append(1.0)
            continue
        record = corruption[(target.sample_id, target.turn_id)]
        weights.append(1.0 / record.p if record.masked[target.offset] else 0.0)
    return tuple(weights)


def term_counts(
    layout: NemotronLayout, corruption: Mapping[tuple[int, int], AnswerCorruption]
) -> dict[str, int]:
    """Return each term's effective weight: the number of scored targets."""
    counts: dict[str, int] = {}
    for target, weight in zip(layout.targets, loss_weights(layout, corruption), strict=True):
        counts.setdefault(target.term, 0)
        if weight:
            counts[target.term] += 1
    return counts


# ------------------------------------------------------------- tensors


def input_rows(
    layout: NemotronLayout,
    *,
    embed: Callable[[Tensor], Tensor],
    observations: Mapping[tuple[int, int], Tensor],
    mask_token_id: int,
    corruption: Mapping[tuple[int, int], AnswerCorruption] | None = None,
    queries: Tensor | None = None,
) -> Tensor:
    """Assemble the ``[N, D]`` input rows of a layout, keeping autograd intact.

    Args:
        layout: A compiled layout.
        embed: Native token embedding (``model.encoder.embed_tokens``).
        observations: ``(sample_id, slot)`` to the slot's ``[valid rows, D]``
            projected rows (exactly the counts the layout was compiled with).
        mask_token_id: The mask token ID.
        corruption: Required for alignment and joint SFT.
        queries: Shared ``[R, D]`` readout query rows; query row ``i`` of every
            structured task uses ``queries[i]``.

    Returns:
        Rows in physical order; padding rows are zeros.

    Raises:
        LayoutError: if an observation or the query rows do not match the layout.
    """
    import torch

    ids = input_token_ids(layout, corruption, mask_token_id=mask_token_id)
    counts: dict[tuple[int, int], int] = {}
    readout = 0
    for row in layout.rows:
        if row.kind == OBSERVATION:
            key = (row.sample_id, row.slot)
            counts[key] = max(counts.get(key, 0), row.item_row + 1)
        elif row.kind == QUERY:
            readout = max(readout, row.item_row + 1)
    for key, count in counts.items():
        values = observations.get(key)
        if values is None or values.ndim != 2 or int(values.shape[0]) != count:
            raise LayoutError(f"observation {key} must be a [{count}, D] tensor of valid rows")
    if readout and (queries is None or queries.ndim != 2 or int(queries.shape[0]) < readout):
        raise LayoutError(f"structured tasks need at least {readout} readout query rows")
    pieces: list[Tensor] = []
    pending: list[int] = []
    padding = 0

    def flush_tokens() -> None:
        if pending:
            pieces.append(embed(torch.tensor(pending, dtype=torch.long)))
            pending.clear()

    for row, token in zip(layout.rows, ids, strict=True):
        if token >= 0:
            pending.append(token)
            continue
        flush_tokens()
        if row.kind == OBSERVATION:
            values = observations[(row.sample_id, row.slot)]
            pieces.append(values[row.item_row : row.item_row + 1])
        elif row.kind == QUERY:
            assert queries is not None
            pieces.append(queries[row.item_row : row.item_row + 1])
        else:
            padding += 1
    flush_tokens()
    if not pieces:
        raise LayoutError("the layout has no input rows")
    reference = pieces[0]
    out = torch.cat([piece.to(device=reference.device, dtype=reference.dtype) for piece in pieces])
    if padding:
        zeros = torch.zeros((padding, out.shape[1]), dtype=reference.dtype, device=reference.device)
        out = torch.cat([out, zeros])
    return out


def clean_context(layout: NemotronLayout, rows: Tensor) -> Any:
    """Return the M13 ``CleanContext`` of a structured layout and its row index.

    One batch row per task, left-aligned and padded; visibility is causal over
    each task's valid rows and positions count ``0, 1, ...``, the contract of
    the Nemotron adapter's ``encode_context``.

    Returns:
        ``(context, index)``: the ``CleanContext`` and a ``[B, L]`` long
        tensor of physical layout rows (-1 on invalid rows).
    """
    import torch

    from ..backends.execution import CleanContext

    if layout.mode != STRUCTURED:
        raise LayoutError("clean_context needs a structured layout")
    if rows.ndim != 2 or int(rows.shape[0]) != layout.num_rows:
        raise LayoutError(f"rows must have shape [{layout.num_rows}, D]")
    batch = len(layout.tasks)
    length = max(task.length for task in layout.tasks)
    width = int(rows.shape[1])
    index = torch.full((batch, length), -1, dtype=torch.long)
    for b, task in enumerate(layout.tasks):
        index[b, : task.length] = torch.arange(task.start, task.stop)
    valid = index >= 0
    gathered = rows[index.clamp(min=0).flatten().to(rows.device)].reshape(batch, length, width)
    embeds = torch.where(valid[:, :, None].to(rows.device), gathered, torch.zeros_like(gathered))
    positions = torch.where(valid, torch.arange(length).expand(batch, length), 0)
    causal = torch.ones((length, length), dtype=torch.bool).tril()
    visibility = causal[None] & valid[:, :, None] & valid[:, None, :]
    context = CleanContext(embeds=embeds, valid=valid, positions=positions, visibility=visibility)
    return context, index


# ------------------------------------------------------------- execution


def _implementation(model: Any) -> str:
    found = {layer.self_attn.config._attn_implementation for layer in model.encoder.layers}
    if len(found) != 1 or next(iter(found)) not in ("sdpa", "eager"):
        raise LayoutError(f"explicit masks need sdpa or eager attention; got {sorted(found)}")
    return next(iter(found))


def encode_layout(
    model: Any, layout: NemotronLayout, rows: Tensor, *, strategy: str | None = None
) -> Tensor:
    """Run the released encoder over a compiled training or structured layout.

    Alignment tasks run alone in the bidirectional branch (no mask, as M13's
    masked-alignment term). Joint SFT runs in the causal branch with the
    explicit visibility mask, packed in one forward or per task. Structured
    tasks run alone in the causal branch.

    Args:
        model: A released Nemotron model.
        layout: An alignment, joint SFT or structured layout.
        rows: ``[N, D]`` input rows (:func:`input_rows`).
        strategy: Overrides ``layout.strategy`` (joint SFT only may pack).

    Returns:
        ``[N, D]`` final normalized states in pack order; zeros on padding.
    """
    import torch

    from ..backends.nemotron_modes import attention_mode

    strategy = layout.strategy if strategy is None else strategy
    if layout.mode == GENERATION:
        raise LayoutError("generation layouts run through the native sampler")
    if strategy == PACKED_MASK and layout.mode != JOINT_SFT:
        raise LayoutError(f"{layout.mode} layouts cannot run packed: their branch drops masks")
    if strategy not in STRATEGIES:
        raise LayoutError(f"strategy must be one of {STRATEGIES}; got {strategy!r}")
    if rows.ndim != 2 or int(rows.shape[0]) != layout.num_rows:
        raise LayoutError(f"rows must have shape [{layout.num_rows}, D]")
    encoder = model.encoder
    if getattr(encoder, "gradient_checkpointing", False) and torch.is_grad_enabled():
        raise RuntimeError(
            "gradient checkpointing would recompute layers outside the layout's attention mode"
        )
    implementation = None
    if layout.mode == JOINT_SFT:
        paradigm = getattr(model.config, "dlm_paradigm", None)
        if paradigm not in ("bidirectional", "autoregressive"):
            raise LayoutError(f"dlm_paradigm {paradigm!r} ignores explicit masks")
        if getattr(encoder.config, "sliding_window", None) is not None:
            raise LayoutError("sliding-window attention is not supported")
        implementation = _implementation(model)
    device = rows.device

    def forward(part: NemotronLayout, x: Tensor) -> Tensor:
        # Padding rows have no position; they run at 0 and are masked out.
        position = torch.tensor([max(p, 0) for p in part.positions], device=device)
        extra: dict[str, Any] = {}
        if implementation is not None:
            mask = part.attention_mask(implementation=implementation, dtype=x.dtype)
            extra = {
                "attention_mask": mask.to(device),
                "past_key_values": None,
                "use_causal_mask": True,
            }
        elif part.mode == STRUCTURED:
            extra = {"use_causal_mask": True}
        output = encoder(
            inputs_embeds=x[None],
            position_ids=position[None],
            cache_position=position,
            use_cache=False,
            **extra,
        )
        return output.last_hidden_state[0]

    bidirectional = layout.mode == ALIGNMENT
    with attention_mode(model, diffusion_lm=bidirectional):
        if strategy == PACKED_MASK:
            states = forward(layout, rows)
            real = torch.tensor([row.kind != PADDING for row in layout.rows], device=device)
            return torch.where(real[:, None], states, torch.zeros_like(states))
        pieces = [forward(part, rows[list(pack_rows)]) for part, pack_rows in layout.split()]
    padding = layout.padding_rows
    if padding:
        width = int(pieces[0].shape[1])
        pieces.append(torch.zeros((padding, width), dtype=pieces[0].dtype, device=pieces[0].device))
    return torch.cat(pieces)


# ------------------------------------------------------------- limits


@dataclass(frozen=True, slots=True)
class LayoutUsage:
    """Calculated usage of a layout, in the units of :class:`~src.layout.plan.LayoutLimitsV2`.

    Attributes:
        samples: Conversations in the pack.
        instances: Observation instances in the pack.
        prompt_rows: Largest conditioning row count of one task.
        logical_positions: Largest logical extent (max position + 1) of a task.
        physical_rows: Rows of the pack, noisy copies, extent and padding included.
        projected_bytes: Bytes of the pack's observation rows.
        generation_blocks: Answer blocks of one request (0 for training).
        denoising_calls: Worst-case denoiser forwards of one request.
        committed_tokens: Committed-token budget of one request.
        mask_bytes: Bytes of the dense boolean visibility mask.
    """

    samples: int
    instances: int
    prompt_rows: int
    logical_positions: int
    physical_rows: int
    projected_bytes: int
    generation_blocks: int
    denoising_calls: int
    committed_tokens: int
    mask_bytes: int


def layout_usage(layout: NemotronLayout, *, width: int, itemsize: int) -> LayoutUsage:
    """Return the calculated usage of a layout (pure arithmetic, nothing allocated).

    Args:
        layout: A compiled layout.
        width: Projected row width (the backend input width).
        itemsize: Bytes per projected value (4 for FP32).
    """
    _count(width, "width", minimum=1)
    _count(itemsize, "itemsize", minimum=1)
    observation_rows = sum(1 for row in layout.rows if row.kind == OBSERVATION)
    instances = {(row.sample_id, row.slot) for row in layout.rows if row.kind == OBSERVATION}
    extent = layout.extent
    logical = 0
    for task in layout.tasks:
        top = max((row.position for row in layout.rows[task.start : task.stop]), default=-1)
        logical = max(logical, top + 1)
    return LayoutUsage(
        samples=len(layout.sample_ids),
        instances=len(instances),
        prompt_rows=max((task.prompt_rows for task in layout.tasks), default=0),
        logical_positions=logical,
        physical_rows=layout.num_rows,
        projected_bytes=observation_rows * width * itemsize,
        generation_blocks=extent.blocks if extent else 0,
        denoising_calls=extent.worst_case_forwards if extent else 0,
        committed_tokens=extent.max_new_tokens if extent else 0,
        mask_bytes=layout.num_rows * layout.num_rows,
    )


_LIMIT_FIELDS = (
    ("samples", "max_samples"),
    ("instances", "max_instances"),
    ("prompt_rows", "max_prompt_rows"),
    ("logical_positions", "max_logical_positions"),
    ("physical_rows", "max_physical_rows"),
    ("projected_bytes", "max_projected_bytes"),
    ("generation_blocks", "max_generation_blocks"),
    ("denoising_calls", "max_denoising_calls"),
    ("committed_tokens", "max_committed_tokens"),
)


def check_limits(
    layout: NemotronLayout,
    limits: LayoutLimitsV2,
    *,
    width: int,
    itemsize: int,
    max_mask_bytes: int | None = None,
    max_position_embeddings: int | None = None,
) -> LayoutUsage:
    """Check a layout against the v2 limits; return the usage or refuse every overflow.

    Args:
        layout: A compiled layout.
        limits: The validated v2 ceilings.
        width: Projected row width.
        itemsize: Bytes per projected value.
        max_mask_bytes: Optional ceiling for the dense visibility mask.
        max_position_embeddings: Optional model position capacity; a task's
            logical extent (prompt plus rounded generation extent) must fit.

    Raises:
        LayoutLimitError: listing each calculated versus allowed value that overflows.
    """
    if type(limits) is not LayoutLimitsV2:
        raise LayoutError("limits must be a LayoutLimitsV2")
    usage = layout_usage(layout, width=width, itemsize=itemsize)
    problems = [
        f"{name} {getattr(usage, name)} > {limit} {getattr(limits, limit)}"
        for name, limit in _LIMIT_FIELDS
        if getattr(usage, name) > getattr(limits, limit)
    ]
    if max_mask_bytes is not None and usage.mask_bytes > max_mask_bytes:
        problems.append(f"mask_bytes {usage.mask_bytes} > max_mask_bytes {max_mask_bytes}")
    if max_position_embeddings is not None and usage.logical_positions > max_position_embeddings:
        problems.append(
            f"logical_positions {usage.logical_positions} > max_position_embeddings "
            f"{max_position_embeddings}"
        )
    if problems:
        raise LayoutLimitError("layout exceeds its limits: " + "; ".join(problems))
    return usage
