"""Target-free ``DecoderCondition`` construction after projection (PR 15).

For a structured route the backbone sees a conversation (text, projected
observation rows and eight crystal readout queries), and the decoder reads the
final states. This module builds both halves without touching a target:

* :func:`plan_alm_edit` and :func:`layout_alm_edit` turn an ``alm_edit`` record
  into a slot plan and a run layout. They read only the user prompt, the
  inference-time assistant anchor and whether an input structure exists (with
  its atom count); the target structure, any future value and any scalar label
  are never read. The eight ordered ``[atoms_0]`` .. ``[atoms_7]`` queries are
  appended after the allowed prompt as readout positions that do not depend on
  the atom count.
* :func:`assemble_structured_context` builds the input rows ``[B, L, D]``: text
  through a caller-supplied embedding lookup, observation rows exactly as
  projected (live, never detached) and the eight rows of an
  :class:`~src.connectors.query_table.AtomsQueryTable` inserted directly.
* :func:`build_decoder_condition` turns the backend's final states into a
  :class:`~src.decoders.types.DecoderCondition`, rebasing the per-example
  modality spans after packing, splitting and repadding and refusing a
  misaligned map before gathering. :func:`verify_condition` re-checks any
  condition, and :func:`assert_target_free` refuses a target that reached it.
* :func:`build_decoder_metadata` keeps the decoder-only fields apart from the
  context: a per-task whitelist of inference-time fields, namespaced by
  decoder, with targets rejected.

A mixed text and structured request gets its own target-free structured pass
(:func:`plan_passes`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import torch
from torch import Tensor

from ..connectors.query_table import (
    ATOMS_QUERY_COUNT,
    CRYSTAL_CONTEXT_ROWS,
    AtomsQueryTable,
)
from ..connectors.sequence import TokenIdReadout
from ..connectors.types import BackboneFeatures, ReadoutResult
from ..frontend.observation import ObservationRecord, to_backend_observation
from ..layout.plan import (
    ConversationPlan,
    ObservationSlot,
    SlotPlan,
    TextSegment,
    TurnPlan,
    bind_records,
)
from .task_routes import STRUCTURED_TASK_ROUTES
from .types import DecoderCondition

#: The ``alm_edit`` system text of PR #21's formatter.
ALM_EDIT_SYSTEM_TEXT: Final = (
    "You are an expert materials scientist. When asked to generate a crystal "
    "structure, provide a detailed description and conclude with the structure "
    "generation tokens."
)

#: Edit buckets whose input crystal must be present.
ALM_EDIT_INPUT_BUCKETS: Final = frozenset({"atomtxt", "polymorph", "doping"})

#: Instance name of the input crystal's observation.
INPUT_CRYSTAL_INSTANCE: Final = "input_crystal"

#: Span key of the eight readout queries.
QUERY_SPAN_KEY: Final = "atoms_query"

#: Rows of the crystal gather: 128 context states then the eight queries.
CRYSTAL_GATHER_ROWS: Final = CRYSTAL_CONTEXT_ROWS + ATOMS_QUERY_COUNT

#: Keys that name a supervised target, a future value or a label.
TARGET_KEYS: Final = frozenset(
    {
        "target",
        "targets",
        "label",
        "labels",
        "future",
        "future_values",
        "forecast",
        "target_mask",
        "atoms_struct",
        "answer",
        "response",
        "expression",
    }
)

#: Per task, per decoder, per mode: the inference-time fields a decoder may take.
TASK_WHITELIST: Final[Mapping[str, Mapping[str, Mapping[str, frozenset[str]]]]] = {
    "alm_edit": {
        "crystal": {
            "train": frozenset(),
            "generate": frozenset(
                {"atomic_numbers", "num_samples", "diffusion_steps", "guidance_scale"}
            ),
        }
    },
    "scits_forecast": {
        "time_series": {
            "train": frozenset({"history_mean", "history_scale"}),
            "generate": frozenset({"history_mean", "history_scale"}),
        }
    },
    "dream_expr": {"dna_expression": {"train": frozenset(), "generate": frozenset()}},
}

MODES: Final = ("train", "generate")


class ConditionLeakError(ValueError):
    """Raised when a target, label or future value reaches a condition."""


class ConditionSpanError(ValueError):
    """Raised for a span or row map that does not match the condition's rows."""


# ---------------------------------------------------------------------------
# alm_edit plan and layout
# ---------------------------------------------------------------------------


def plan_alm_edit(
    record: Mapping[str, Any],
    *,
    sample_id: int,
    crystal: ObservationRecord | None = None,
    bucket: str | None = None,
) -> ConversationPlan:
    """Return the target-free conversation plan of one ``alm_edit`` record.

    Turns: system, user (text, the input crystal as an observation slot where
    ``<atoms>`` stood, text) and an assistant turn holding the inference-time
    anchor, with ``target=False``. The readout queries are not plan items; the
    layout appends them. A crystal-free record yields a user turn of text only.

    Raises:
        ValueError: for a malformed record, a missing or unexpected crystal, or
            a crystal whose atom count differs from the input structure's.
    """
    if not isinstance(record, Mapping):
        raise ValueError("alm_edit record must be a mapping")
    user, anchor = record.get("user_prompt"), record.get("assistant_anchor")
    if not isinstance(user, str) or not user.strip() or not isinstance(anchor, str):
        raise ValueError("alm_edit needs a nonempty user prompt and a string assistant anchor")
    struct = record.get("input_atoms_struct")
    has_input = struct is not None
    if bucket is not None and bucket in ALM_EDIT_INPUT_BUCKETS and not has_input:
        raise ValueError(f"alm_edit bucket {bucket!r} requires an input crystal structure")
    if user.count("<atoms>") != int(has_input) or "<atoms>" in anchor:
        raise ValueError("input structure and <atoms> must occur together exactly once")
    if has_input != (crystal is not None):
        raise ValueError(
            "a crystal observation is required with an input structure and refused without"
        )
    if has_input:
        elements = struct.get("elements") if isinstance(struct, Mapping) else None
        if not isinstance(elements, list):
            raise ValueError("input structure must hold an element list")
        if crystal is None or crystal.modality != "crystal":
            raise ValueError("the observation must be a crystal record")
        if crystal.valid_count != len(elements):
            raise ValueError(
                f"crystal rows ({crystal.valid_count}) differ from the input structure's "
                f"atom count ({len(elements)})"
            )
        if crystal.sample_id != sample_id or crystal.role != "user":
            raise ValueError("the crystal record must belong to this sample's user turn")
        before, _, after = user.partition("<atoms>")
        slot = ObservationSlot(sample_id, 1, 0, crystal.instance_id)
        if crystal.key != slot.key:
            raise ValueError(f"crystal record key {crystal.key} must be {slot.key}")
        items: list[TextSegment | ObservationSlot] = []
        if before:
            items.append(TextSegment(before))
        items.append(slot)
        if after:
            items.append(TextSegment(after))
        user_items = tuple(items)
    else:
        user_items = (TextSegment(user),)
    return ConversationPlan(
        sample_id,
        (
            TurnPlan("system", (TextSegment(ALM_EDIT_SYSTEM_TEXT),)),
            TurnPlan("user", user_items),
            TurnPlan("assistant", (TextSegment(anchor),) if anchor else (), target=False),
        ),
    )


class TextCodec(Protocol):
    """Backend text codec: raw text and role headers to token IDs."""

    def encode(self, text: str) -> Sequence[int]:
        """Return the token IDs of ``text``."""
        ...

    def turn_open(self, role: str) -> Sequence[int]:
        """Return the IDs that open a turn of ``role``."""
        ...

    def turn_close(self, role: str) -> Sequence[int]:
        """Return the IDs that close a finished turn of ``role``."""
        ...


@dataclass(frozen=True)
class TextRun:
    """A run of text token IDs."""

    token_ids: tuple[int, ...]
    role: str


@dataclass(frozen=True)
class ObservationRun:
    """One projected observation record."""

    record: ObservationRecord


@dataclass(frozen=True)
class QueryRun:
    """The eight crystal readout queries."""


Run = TextRun | ObservationRun | QueryRun


@dataclass(frozen=True)
class ExampleLayout:
    """One example's ordered runs."""

    sample_id: int
    runs: tuple[Run, ...]


def layout_alm_edit(
    plan: ConversationPlan, records: Iterable[ObservationRecord], codec: TextCodec
) -> ExampleLayout:
    """Return the run layout of an ``alm_edit`` plan, queries last.

    The final assistant turn stays open (the anchor is a prefix), so the
    queries follow the allowed prompt directly.
    """
    return layout_plan(plan, records, codec, queries=True)


def layout_plan(
    plan: ConversationPlan,
    records: Iterable[ObservationRecord],
    codec: TextCodec,
    *,
    queries: bool,
) -> ExampleLayout:
    """Return the run layout of a target-free plan.

    ``queries`` appends the eight crystal readout queries (``alm_edit``); a
    forecast or expression plan passes ``False`` and has no query run.
    """
    bound = iter(bind_records(SlotPlan((plan,)), records))
    runs: list[Run] = []
    last = len(plan.turns) - 1
    for index, turn in enumerate(plan.turns):
        head = list(codec.turn_open(turn.role))
        for item in turn.items:
            if isinstance(item, TextSegment):
                head.extend(codec.encode(item.text))
            else:
                if head:
                    runs.append(TextRun(tuple(head), turn.role))
                    head = []
                runs.append(ObservationRun(next(bound)))
        if index != last:
            head.extend(codec.turn_close(turn.role))
        if head:
            runs.append(TextRun(tuple(head), turn.role))
    if queries:
        runs.append(QueryRun())
    return ExampleLayout(plan.sample_id, tuple(runs))


# ---------------------------------------------------------------------------
# assembled input rows
# ---------------------------------------------------------------------------


@dataclass
class AssembledContext:
    """Input rows of one structured pass, before the backbone runs.

    Attributes:
        embeds: ``[B, L, D]`` rows (live; queries and observations keep autograd).
        valid: bool ``[B, L]``.
        token_ids: int64 ``[B, L]``: text IDs, ``-1`` for observations and
            padding, the table's metadata IDs on the queries.
        spans: key (``text``, a modality name, :data:`QUERY_SPAN_KEY`) to a
            per-example list of half-open spans in this sequence.
        provenance: per-example observation records' identity and provenance.
    """

    embeds: Tensor
    valid: Tensor
    token_ids: Tensor
    spans: dict[str, list[list[tuple[int, int]]]]
    provenance: dict[str, Any]


def assemble_structured_context(
    layouts: Sequence[ExampleLayout],
    *,
    embed_tokens: Callable[[Tensor], Tensor],
    table: AtomsQueryTable,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> AssembledContext:
    """Build the right-padded input rows of a batch of layouts.

    ``embed_tokens`` is wrapped so a metadata or out-of-vocabulary ID cannot
    reach it, and it is never called for an example without text.
    """
    if not layouts:
        raise ValueError("layouts must be nonempty")
    guarded = table.guard_embedding(embed_tokens)
    device = torch.device(device) if device is not None else table.weight.device
    dtype = dtype or table.weight.dtype
    rows_by_example: list[Tensor] = []
    ids_by_example: list[Tensor] = []
    spans: dict[str, list[list[tuple[int, int]]]] = {}
    observations: list[list[dict[str, Any]]] = []
    batch = len(layouts)

    def add_span(key: str, example: int, start: int, end: int) -> None:
        per_example = spans.setdefault(key, [[] for _ in range(batch)])
        per_example[example].append((start, end))

    for example, layout in enumerate(layouts):
        rows: list[Tensor] = []
        ids: list[Tensor] = []
        cursor = 0
        seen: list[dict[str, Any]] = []
        for run in layout.runs:
            if isinstance(run, TextRun):
                token_ids = torch.tensor(run.token_ids, dtype=torch.long, device=device)
                block = guarded(token_ids).to(dtype)
                if block.shape[0] != token_ids.numel():
                    raise ValueError("embed_tokens must return one row per token ID")
                add_span("text", example, cursor, cursor + token_ids.numel())
                rows.append(block)
                ids.append(token_ids)
            elif isinstance(run, ObservationRun):
                record = run.record
                width = int(table.weight.shape[1])
                observation = to_backend_observation(record, turn=0, input_width=width)
                block = observation.rows.to(dtype=dtype, device=device)
                count = int(block.shape[0])
                add_span(record.modality, example, cursor, cursor + count)
                rows.append(block)
                ids.append(torch.full((count,), -1, dtype=torch.long, device=device))
                seen.append(
                    {
                        "sample_id": record.sample_id,
                        "turn_id": record.turn_id,
                        "slot": record.slot,
                        "instance_id": record.instance_id,
                        "modality": record.modality,
                        "role": record.role,
                        "rows": count,
                        "span": (cursor, cursor + count),
                        "provenance": dict(record.provenance),
                    }
                )
                cursor += count
                continue
            else:
                block = table.embeddings(dtype).to(device)
                token_ids = table.query_ids.to(device)
                add_span(QUERY_SPAN_KEY, example, cursor, cursor + ATOMS_QUERY_COUNT)
                rows.append(block)
                ids.append(token_ids)
            cursor += int(block.shape[0])
        rows_by_example.append(torch.cat(rows, dim=0))
        ids_by_example.append(torch.cat(ids, dim=0))
        observations.append(seen)
    length = max(int(r.shape[0]) for r in rows_by_example)
    width = int(rows_by_example[0].shape[1])
    if any(int(r.shape[1]) != width for r in rows_by_example):
        raise ValueError("every row must have the same width")
    token_matrix = torch.full((batch, length), -1, dtype=torch.long, device=device)
    valid = torch.zeros(batch, length, dtype=torch.bool, device=device)
    padded = []
    for example, block in enumerate(rows_by_example):
        count = int(block.shape[0])
        pad = torch.zeros(length - count, width, dtype=dtype, device=device)
        padded.append(torch.cat((block, pad), dim=0))
        token_matrix[example, :count] = ids_by_example[example]
        valid[example, :count] = True
    embeds = torch.stack(padded, dim=0)
    return AssembledContext(
        embeds=embeds,
        valid=valid,
        token_ids=token_matrix,
        spans=spans,
        provenance={"observations": observations},
    )


# ---------------------------------------------------------------------------
# decoder-only metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoderMetadata:
    """Typed decoder-only fields, each namespaced by decoder name."""

    task: str
    mode: str
    native_context: dict[str, dict[str, Any]] = field(default_factory=dict)
    output_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    decoder_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)


def build_decoder_metadata(
    task: str,
    mode: str,
    *,
    native_context: Mapping[str, Mapping[str, Any]] | None = None,
    output_specs: Mapping[str, Mapping[str, Any]] | None = None,
    decoder_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> DecoderMetadata:
    """Return metadata checked against the per-task whitelist.

    Raises:
        ConditionLeakError: for a target, label or future key.
        ValueError: for an unknown task, mode, decoder or non-whitelisted key.
    """
    if task not in TASK_WHITELIST:
        raise ValueError(f"task must be one of {sorted(TASK_WHITELIST)}; got {task!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}; got {mode!r}")
    decoder = STRUCTURED_TASK_ROUTES[task].decoder
    allowed = TASK_WHITELIST[task][decoder][mode]

    def check(label: str, value: Mapping[str, Mapping[str, Any]] | None) -> dict[str, dict]:
        checked: dict[str, dict[str, Any]] = {}
        for namespace, fields in (value or {}).items():
            if namespace != decoder:
                raise ValueError(
                    f"{label} may only use the namespace {decoder!r}; got {namespace!r}"
                )
            if not isinstance(fields, Mapping):
                raise ValueError(f"{label}[{namespace!r}] must be a mapping")
            for key in fields:
                if key in TARGET_KEYS:
                    raise ConditionLeakError(f"{label} carries the target-like field {key!r}")
                if label == "native_context":
                    raise ValueError(
                        f"native_context field {key!r} is not whitelisted for task {task!r}"
                    )
                if key not in allowed:
                    raise ValueError(
                        f"{label} field {key!r} is not whitelisted for task {task!r} in "
                        f"mode {mode!r}"
                    )
            checked[namespace] = dict(fields)
        return checked

    return DecoderMetadata(
        task=task,
        mode=mode,
        native_context=check("native_context", native_context),
        output_specs=check("output_specs", output_specs),
        decoder_kwargs=check("decoder_kwargs", decoder_kwargs),
    )


# ---------------------------------------------------------------------------
# building and verifying the condition
# ---------------------------------------------------------------------------


def _check_row_map(context: AssembledContext, states: Tensor, state_rows: Tensor | None) -> Tensor:
    """Return int64 ``[B, Ls]`` assembled-row index per state row (-1 = none)."""
    batch, length = context.valid.shape
    if states.ndim != 3 or states.shape[0] != batch:
        raise ConditionSpanError("states must be [B, Ls, D] with the context's batch size")
    if state_rows is None:
        if states.shape[1] != length:
            raise ConditionSpanError(
                f"states have {states.shape[1]} rows but the context has {length}; "
                "pass state_rows to map them"
            )
        return torch.arange(length, device=states.device).expand(batch, length).clone()
    if tuple(state_rows.shape) != (batch, states.shape[1]) or state_rows.dtype != torch.long:
        raise ConditionSpanError("state_rows must be int64 [B, Ls]")
    if bool(((state_rows < -1) | (state_rows >= length)).any()):
        raise ConditionSpanError("state_rows hold an index outside the context rows")
    for example in range(batch):
        taken = state_rows[example][state_rows[example] >= 0]
        if int(taken.unique().numel()) != int(taken.numel()):
            raise ConditionSpanError(f"example {example}: a context row is mapped twice")
        if int(taken.numel()) != int(context.valid[example].sum()):
            raise ConditionSpanError(
                f"example {example}: every valid context row must map to exactly one state row"
            )
        if not bool(context.valid[example, taken].all()):
            raise ConditionSpanError(f"example {example}: a padded context row is mapped")
    return state_rows


def build_decoder_condition(
    states: Tensor,
    context: AssembledContext,
    *,
    table: AtomsQueryTable,
    metadata: DecoderMetadata | None = None,
    state_rows: Tensor | None = None,
    targets: Mapping[str, Any] | None = None,
    require_queries: bool = True,
) -> DecoderCondition:
    """Return the target-free condition for the backend's final ``states``.

    Args:
        states: ``[B, Ls, D]`` final states (live; returned unchanged when the
            rows already line up and every row is valid).
        context: The assembled input rows the states were computed from.
        table: The backbone's query table (checks the queries).
        metadata: Checked decoder-only fields, namespaced by decoder.
        state_rows: Optional int64 ``[B, Ls]``: the context row each state row
            came from (``-1`` for a state row with none, such as repadding).
            Defaults to the identity. Spans are rebased through it.
        targets: Supervised targets, scanned so none can reach the condition.
        require_queries: ``True`` (the crystal route) demands the eight
            queries as the last valid rows; ``False`` (forecast, expression)
            demands that no query ID or span is present.

    Raises:
        ConditionSpanError: for a misaligned map or span.
        ConditionLeakError: if a target reached the condition.
    """
    rows = _check_row_map(context, states, state_rows)
    present = rows >= 0
    safe = rows.clamp(min=0)
    token_ids = context.token_ids.gather(1, safe).masked_fill(~present, -1)
    valid = context.valid.gather(1, safe) & present
    identity = state_rows is None and bool(valid.all())
    hidden = states if identity else states.masked_fill(~valid.unsqueeze(-1), 0)
    inverse = torch.full_like(context.token_ids, -1)
    for example in range(rows.shape[0]):
        taken = present[example]
        inverse[example, rows[example, taken]] = torch.nonzero(taken).squeeze(1)
    spans: dict[str, list[list[tuple[int, int]]]] = {}
    for key, per_example in context.spans.items():
        rebased: list[list[tuple[int, int]]] = []
        for example, example_spans in enumerate(per_example):
            mapped = []
            for start, end in example_spans:
                new = inverse[example, start:end]
                if bool((new < 0).any()) or bool((new[1:] != new[:-1] + 1).any()):
                    raise ConditionSpanError(
                        f"example {example}: span {key!r} {(start, end)} is not contiguous "
                        "in the condition's rows"
                    )
                mapped.append((int(new[0]), int(new[-1]) + 1))
            rebased.append(mapped)
        spans[key] = rebased
    meta = metadata
    provenance: dict[str, Any] = {
        **context.provenance,
        "target_free": True,
        "query_ids": list(table.ids),
    }
    if meta is not None:
        provenance["task"] = meta.task
        provenance["mode"] = meta.mode
    condition = DecoderCondition(
        hidden_states=hidden,
        attention_mask=valid.long(),
        modality_spans=spans,
        native_context={k: dict(v) for k, v in (meta.native_context if meta else {}).items()},
        output_spec={k: dict(v) for k, v in (meta.output_specs if meta else {}).items()},
        provenance=provenance,
        token_ids=token_ids,
    )
    verify_condition(condition, table, require_queries=require_queries)
    if targets is not None:
        assert_target_free(condition, targets)
    return condition


def verify_condition(
    condition: DecoderCondition, table: AtomsQueryTable, *, require_queries: bool = True
) -> None:
    """Check a condition's spans against its rows and its queries.

    Every span lies within the example's valid rows and does not overlap
    another of the same key; observation spans hold ``-1`` IDs, text spans
    in-vocabulary IDs, and the query span exactly the table's IDs in order,
    as the example's last valid rows.

    Raises:
        ConditionSpanError: for a misaligned span or query.
    """
    ids, valid = condition.token_ids, condition.attention_mask.bool()
    if ids is None:
        raise ConditionSpanError("the condition needs token_ids")
    batch, length = valid.shape
    query = torch.tensor(table.ids, dtype=torch.long, device=ids.device)
    if require_queries:
        table.locate(ids, valid)
    elif bool(table.is_metadata(ids).any()) or QUERY_SPAN_KEY in condition.modality_spans:
        raise ConditionSpanError("this task takes no readout queries but the condition has them")
    for key, per_example in condition.modality_spans.items():
        if len(per_example) != batch:
            raise ConditionSpanError(f"span {key!r} must list every example")
        for example, example_spans in enumerate(per_example):
            previous = 0
            for start, end in sorted(example_spans):
                if not 0 <= start < end <= length:
                    raise ConditionSpanError(
                        f"example {example}: span {key!r} {(start, end)} is outside 0..{length}"
                    )
                if start < previous:
                    raise ConditionSpanError(f"example {example}: span {key!r} overlaps")
                previous = end
                if not bool(valid[example, start:end].all()):
                    raise ConditionSpanError(f"example {example}: span {key!r} covers invalid rows")
                span_ids = ids[example, start:end]
                if key == QUERY_SPAN_KEY:
                    if not torch.equal(span_ids, query):
                        raise ConditionSpanError(f"example {example}: the query span is misaligned")
                elif key == "text":
                    if bool(((span_ids < 0) | (span_ids >= table.vocab_size)).any()):
                        raise ConditionSpanError(f"example {example}: a text span holds non-text")
                elif bool((span_ids != -1).any()):
                    raise ConditionSpanError(
                        f"example {example}: observation span {key!r} covers text or query rows"
                    )


def _tensors(value: Any) -> Iterable[Tensor]:
    if isinstance(value, Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


def _flat_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _flat_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flat_keys(item)


def assert_target_free(condition: DecoderCondition, targets: Mapping[str, Any]) -> None:
    """Refuse a condition that carries a target, label or future value.

    Checks the metadata and provenance for target-like keys, and every tensor
    they hold (and the hidden states and IDs) for storage shared with, or
    values equal to, a supervised target tensor.

    Raises:
        ConditionLeakError: on any such leak.
    """
    carried = {
        "native_context": condition.native_context,
        "output_spec": condition.output_spec,
        "provenance": condition.provenance,
    }
    for label, value in carried.items():
        for key in _flat_keys(value):
            if key in TARGET_KEYS:
                raise ConditionLeakError(f"{label} carries the target-like field {key!r}")
    target_tensors = list(_tensors(targets))
    pool = [t for value in carried.values() for t in _tensors(value)]
    pool.append(condition.hidden_states)
    if condition.token_ids is not None:
        pool.append(condition.token_ids)
    for held in pool:
        for target in target_tensors:
            if held.numel() == 0 or target.numel() == 0:
                continue
            if held.untyped_storage().data_ptr() == target.untyped_storage().data_ptr():
                raise ConditionLeakError("a tensor in the condition shares storage with a target")
            if (
                held.shape == target.shape
                and held.dtype == target.dtype
                and held.device == target.device
                and torch.equal(held, target)
            ):
                raise ConditionLeakError("a tensor in the condition equals a target")


def assert_context_target_free(context: AssembledContext, targets: Mapping[str, Any]) -> None:
    """Refuse assembled input rows that share storage with, or equal, a target.

    Run before the backbone pass; :func:`assert_target_free` repeats the scan
    on the finished condition.

    Raises:
        ConditionLeakError: on any such leak.
    """
    held_tensors = [context.embeds, context.token_ids, *_tensors(context.provenance)]
    for target in _tensors(targets):
        for held in held_tensors:
            if held.numel() == 0 or target.numel() == 0:
                continue
            if held.untyped_storage().data_ptr() == target.untyped_storage().data_ptr():
                raise ConditionLeakError("the input rows share storage with a target")
            if (
                held.shape == target.shape
                and held.dtype == target.dtype
                and held.device == target.device
                and torch.equal(held, target)
            ):
                raise ConditionLeakError("the input rows equal a target")
    for key in _flat_keys(context.provenance):
        if key in TARGET_KEYS:
            raise ConditionLeakError(f"the input provenance carries the target-like field {key!r}")


def conditions_equal(left: DecoderCondition, right: DecoderCondition) -> bool:
    """Return True when two conditions agree on every tensor and field."""
    if not torch.equal(left.hidden_states, right.hidden_states):
        return False
    if not torch.equal(left.attention_mask, right.attention_mask):
        return False
    if (left.token_ids is None) != (right.token_ids is None):
        return False
    if (
        left.token_ids is not None
        and right.token_ids is not None
        and not torch.equal(left.token_ids, right.token_ids)
    ):
        return False
    return (
        left.modality_spans == right.modality_spans
        and left.native_context == right.native_context
        and left.output_spec == right.output_spec
        and left.provenance == right.provenance
    )


# ---------------------------------------------------------------------------
# the crystal gather and the pass plan
# ---------------------------------------------------------------------------


def gather_crystal_rows(
    condition: DecoderCondition,
    table: AtomsQueryTable,
    *,
    context_tokens: int = CRYSTAL_CONTEXT_ROWS,
) -> ReadoutResult:
    """Return the ``[B, context_tokens + 8, D]`` rows the crystal decoder reads.

    Gathers the last ``context_tokens`` valid states strictly before the first
    query, left-filled by the pinned :class:`TokenIdReadout`, then the eight
    query states; the live tensor is gathered, never detached or copied out
    of the autograd graph.
    """
    if condition.token_ids is None:
        raise ConditionSpanError("the condition needs token_ids")
    table.locate(condition.token_ids, condition.attention_mask.bool())
    features = BackboneFeatures(
        hidden_states=condition.hidden_states,
        attention_mask=condition.attention_mask,
        modality_spans=condition.modality_spans,
        provenance=condition.provenance,
        token_ids=condition.token_ids,
    )
    readout: TokenIdReadout = table.readout(
        context_tokens, d_model=condition.hidden_states.shape[-1]
    )
    result = readout(features)
    expected = (condition.hidden_states.shape[0], context_tokens + ATOMS_QUERY_COUNT)
    if tuple(result.tokens.shape[:2]) != expected:
        raise ConditionSpanError(f"gathered rows have shape {tuple(result.tokens.shape)}")
    return result


@dataclass(frozen=True)
class PassSpec:
    """One backbone pass: its kind and the request indices it serves."""

    kind: str
    indices: tuple[int, ...]


def plan_passes(tasks: Sequence[str | None]) -> tuple[PassSpec, ...]:
    """Split a request into a text pass and a separate target-free structured pass.

    ``tasks[i]`` is the structured task of request ``i`` or ``None`` for a plain
    text request. A mixed batch yields one pass of each kind; structured
    requests are never folded into the text pass.
    """
    structured = tuple(i for i, task in enumerate(tasks) if task is not None)
    text = tuple(i for i, task in enumerate(tasks) if task is None)
    for i in structured:
        if tasks[i] not in STRUCTURED_TASK_ROUTES:
            raise ValueError(f"unknown structured task {tasks[i]!r}")
    passes = []
    if text:
        passes.append(PassSpec("text", text))
    if structured:
        passes.append(PassSpec("structured", structured))
    return tuple(passes)


__all__ = (
    "ALM_EDIT_INPUT_BUCKETS",
    "ALM_EDIT_SYSTEM_TEXT",
    "CRYSTAL_GATHER_ROWS",
    "INPUT_CRYSTAL_INSTANCE",
    "MODES",
    "QUERY_SPAN_KEY",
    "TARGET_KEYS",
    "TASK_WHITELIST",
    "AssembledContext",
    "ConditionLeakError",
    "ConditionSpanError",
    "DecoderMetadata",
    "ExampleLayout",
    "ObservationRun",
    "PassSpec",
    "QueryRun",
    "TextCodec",
    "TextRun",
    "assemble_structured_context",
    "assert_context_target_free",
    "assert_target_free",
    "build_decoder_condition",
    "build_decoder_metadata",
    "conditions_equal",
    "gather_crystal_rows",
    "layout_alm_edit",
    "layout_plan",
    "plan_alm_edit",
    "plan_passes",
    "verify_condition",
)
