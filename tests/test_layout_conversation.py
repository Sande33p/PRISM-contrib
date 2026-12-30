"""Tests for conversation plans, prediction tasks and codec rendering.

The fixture codecs define their own vocabularies and delimiter IDs; no real
tokenizer is loaded. Expected token IDs, offsets and spans are written by hand
from those fixture definitions, never produced by the module under test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from src.layout.conversation import (
    LAYOUT_VERSION,
    OBSERVATION_MODALITIES,
    OBSERVATION_ROW_ID,
    PR21_PLACEHOLDERS,
    ARTokenRecordError,
    ConversationTemplate,
    PredictionTask,
    TurnTemplate,
    cache_key,
    collate,
    plan_batch,
    plan_conversation,
    prediction_tasks,
    render,
    render_batch,
    slot_rows_from_records,
)
from src.layout.plan import ConversationPlan, ObservationSlot, SlotPlan, TextSegment, TurnPlan

REPO_ROOT = Path(__file__).resolve().parents[1]

# PR #21's OLMo marker IDs (time series and crystal start/end): never valid
# outside the OLMo path.
OLMO_MARKER_IDS = frozenset({50280, 50281, 50296, 50297})


class CharCodec:
    """Fixture: character ``c`` is ID ``1000 + ord(c)``; delimiters are 60001..60006."""

    BOS, SYSTEM, USER, ASSISTANT, STOP, SEP = 60001, 60002, 60003, 60004, 60005, 60006
    HEADERS = {"system": 60002, "user": 60003, "assistant": 60004}

    def __init__(
        self,
        codec_id: str = "char-fixture-v1",
        template_id: str = "char-chat-v1",
        *,
        stop: bool = True,
    ) -> None:
        self.codec_id = codec_id
        self.template_id = template_id
        self.vocab_size = 65536
        self.reserved_ids = frozenset(range(60001, 60007))
        self.encode_calls: list[str] = []
        self.template_calls: list[tuple[tuple[str, ...], bool]] = []
        self._stop = (self.STOP,) if stop else ()

    def encode(self, text: str) -> list[int]:
        self.encode_calls.append(text)
        return [1000 + ord(char) for char in text]

    def template(self, roles: tuple[str, ...], *, generation_prompt: bool) -> ConversationTemplate:
        self.template_calls.append((roles, generation_prompt))
        turns = tuple(TurnTemplate((self.HEADERS[r],), self._stop, (self.SEP,)) for r in roles)
        generation = TurnTemplate((self.ASSISTANT,), (self.STOP,)) if generation_prompt else None
        return ConversationTemplate((self.BOS,), turns, generation)


class WordCodec:
    """Fixture: a whitespace codec with its own vocabulary; delimiters 900..904."""

    VOCAB = {"The": 10, "cat": 11, "sat": 12, "ca": 13, "t": 14, "Yes": 15, "No": 16}
    BOS, SYSTEM, USER, ASSISTANT, STOP = 900, 901, 902, 903, 904

    codec_id = "word-fixture-v1"
    template_id = "word-chat-v1"
    vocab_size = 1000
    reserved_ids = frozenset({900, 901, 902, 903, 904})

    def __init__(self) -> None:
        self.encode_calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.encode_calls.append(text)
        return [self.VOCAB[word] for word in text.split()]

    def template(self, roles: tuple[str, ...], *, generation_prompt: bool) -> ConversationTemplate:
        headers = {"system": self.SYSTEM, "user": self.USER, "assistant": self.ASSISTANT}
        turns = tuple(TurnTemplate((headers[role],), (self.STOP,)) for role in roles)
        generation = TurnTemplate((self.ASSISTANT,), (self.STOP,)) if generation_prompt else None
        return ConversationTemplate((self.BOS,), turns, generation)


def chars(text: str) -> list[int]:
    """Return the fixture character codec's IDs (its definition, not the renderer)."""
    return [1000 + ord(char) for char in text]


B, SYS, USR, AST, STP, SEP = 60001, 60002, 60003, 60004, 60005, 60006

DIALOG = {
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Look: <ts><ts/> now?"},
        {"role": "assistant", "content": "Up."},
        {"role": "user", "content": "And <crystal_start><crystal_end>?"},
        {"role": "assistant", "content": "ZEBRA-42"},
    ]
}
DIALOG_ROWS = {(3, 1, 0, "time_series_0"): 2, (3, 3, 1, "crystal_0"): 3}


def dialog_history() -> tuple[TurnPlan, ...]:
    """Return DIALOG's first four turns by hand, the past answer as history."""
    return (
        TurnPlan("system", (TextSegment("Be brief."),)),
        TurnPlan(
            "user",
            (
                TextSegment("Look: "),
                ObservationSlot(3, 1, 0, "time_series_0"),
                TextSegment(" now?"),
            ),
        ),
        TurnPlan("assistant", (TextSegment("Up."),)),
        TurnPlan(
            "user", (TextSegment("And "), ObservationSlot(3, 3, 1, "crystal_0"), TextSegment("?"))
        ),
    )


def dialog_history_ids() -> list[int]:
    """Return the hand-built IDs of DIALOG's history with 2 series and 3 crystal rows."""
    return (
        [B, SYS, *chars("Be brief."), STP, SEP]
        + [USR, *chars("Look: "), -1, -1, *chars(" now?"), STP, SEP]
        + [AST, *chars("Up."), STP, SEP]
        + [USR, *chars("And "), -1, -1, -1, *chars("?"), STP, SEP]
    )


# ----------------------------------------------------------------------------
# Plans from raw records
# ----------------------------------------------------------------------------


def test_observation_modalities_match_the_frontend() -> None:
    from src.frontend.observation import OBSERVATION_MODALITIES as FRONTEND

    assert OBSERVATION_MODALITIES == tuple(FRONTEND)


def test_modality_between_two_texts_keeps_order() -> None:
    plan = plan_conversation(DIALOG, sample_id=3)
    assert plan.turns[:4] == (
        dialog_history()[:2]
        + (TurnPlan("assistant", (TextSegment("Up."),), target=True),)
        + dialog_history()[3:]
    )
    assert plan.turns[4] == TurnPlan("assistant", (TextSegment("ZEBRA-42"),), target=True)
    assert plan.target_turns == (2, 4)
    assert [slot.key for slot in plan.slots] == list(DIALOG_ROWS)


def test_typed_parts_follow_pr21_dna_records() -> None:
    record = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reference: "},
                    {"type": "dna_reference"},
                    {"type": "text", "text": "\nVariant: "},
                    {"type": "dna_variant", "instance_id": "var-7"},
                    {"type": "text", "text": "\nEffect?"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Benign."}]},
        ]
    }
    plan = plan_conversation(record, sample_id=0)
    assert plan.turns[0].items == (
        TextSegment("Reference: "),
        ObservationSlot(0, 0, 0, "dna_reference_0"),
        TextSegment("\nVariant: "),
        ObservationSlot(0, 0, 1, "var-7"),
        TextSegment("\nEffect?"),
    )
    assert plan.turns[1] == TurnPlan("assistant", (TextSegment("Benign."),), target=True)


@pytest.mark.parametrize(("placeholder", "modality"), sorted(PR21_PLACEHOLDERS.items()))
def test_each_pr21_placeholder_becomes_one_slot(placeholder: str, modality: str) -> None:
    record = {"messages": [{"role": "user", "content": f"A {placeholder} B"}]}
    plan = plan_conversation(record, sample_id=1)
    assert plan.turns[0].items == (
        TextSegment("A "),
        ObservationSlot(1, 0, 0, f"{modality}_0"),
        TextSegment(" B"),
    )


def test_supervision_policies() -> None:
    assert plan_conversation(DIALOG, sample_id=3, supervise="all").target_turns == (2, 4)
    assert plan_conversation(DIALOG, sample_id=3, supervise="last").target_turns == (4,)
    assert plan_conversation(DIALOG, sample_id=3, supervise="none").target_turns == ()
    with pytest.raises(ValueError, match="supervise"):
        plan_conversation(DIALOG, sample_id=3, supervise="first")  # type: ignore[arg-type]


def test_references_name_instances_in_order() -> None:
    record = {"messages": [{"role": "user", "content": "<ts><ts/> and <ts><ts/>"}]}
    plan = plan_conversation(record, sample_id=0, references={"time_series": ["hr", "bp"]})
    assert [slot.instance_id for slot in plan.slots] == ["hr", "bp"]
    with pytest.raises(ValueError, match="Missing reference"):
        plan_conversation(record, sample_id=0, references={"time_series": ["hr"]})
    with pytest.raises(ValueError, match="Unconsumed references"):
        plan_conversation(record, sample_id=0, references={"time_series": ["hr", "bp", "x"]})
    with pytest.raises(ValueError, match="Missing reference"):
        plan_conversation(record, sample_id=0, references={"crystal": ["c"]})


def test_absent_instance_drops_its_slot_and_merges_text() -> None:
    record = {"messages": [{"role": "user", "content": "The ca<ts><ts/>t sat"}]}
    codec = WordCodec()
    present = plan_conversation(record, sample_id=0)
    assert present.turns[0].items == (
        TextSegment("The ca"),
        ObservationSlot(0, 0, 0, "time_series_0"),
        TextSegment("t sat"),
    )
    absent = plan_conversation(record, sample_id=0, absent={"time_series_0"})
    assert absent.turns[0].items == (TextSegment("The cat sat"),)
    rendered = render(absent, codec)
    # One native run: "cat" stays one word instead of "ca" + "t".
    assert rendered.token_ids == (900, 902, 10, 11, 12, 904)
    assert codec.encode_calls == ["The cat sat"]
    with pytest.raises(ValueError, match="have no slot"):
        plan_conversation(record, sample_id=0, absent={"crystal_0"})


def test_ar_token_records_are_refused_with_remediation() -> None:
    import torch

    ar_only: list[dict[str, object]] = [
        {"text": [50280, 11, 12, 50281], "text_labels": [-100, 11, 12, -100]},
        {"input_ids": torch.tensor([50296, 5, 50297])},
        {"_metadata": "P T"},
    ]
    for record in ar_only:
        with pytest.raises(ARTokenRecordError, match="retokenize") as excinfo:
            plan_conversation(record, sample_id=4)
        assert "never mapped into another vocabulary by numeric equality" in str(excinfo.value)
        assert "'messages'" in str(excinfo.value)
    with pytest.raises(ARTokenRecordError, match="content holds token IDs"):
        plan_conversation({"messages": [{"role": "user", "content": [50280, 7]}]}, sample_id=4)
    with pytest.raises(ARTokenRecordError, match="holds token IDs in 'ids'"):
        plan_conversation(
            {"messages": [{"role": "user", "content": [{"type": "text", "ids": [3, 4]}]}]},
            sample_id=4,
        )
    with pytest.raises(ARTokenRecordError, match="'messages' holds token IDs"):
        plan_conversation({"messages": [1, 2, 3]}, sample_id=4)
    assert issubclass(ARTokenRecordError, ValueError)
    # A record without messages or token IDs is a plain error.
    with pytest.raises(ValueError, match="nonempty 'messages'") as plain:
        plan_conversation({"text": "plain prose"}, sample_id=4)
    assert type(plain.value) is ValueError


@pytest.mark.parametrize(
    ("message", "pattern"),
    [
        ({"role": "user", "content": "<|im_start|>user"}, "reserved"),
        ({"role": "user", "content": "a <num><num/> b"}, "reserved"),
        ({"role": "user", "content": "edit <atoms> now"}, "reserved"),
        ({"role": "user", "content": "lone <crystal_start> marker"}, "reserved"),
        ({"role": "tool", "content": "x"}, "role"),
        ({"role": "user", "content": [{"type": "image_url", "url": "x"}]}, "type"),
        ({"role": "user", "content": [{"type": "text", "text": 3}]}, "string 'text'"),
        ({"role": "assistant", "content": ""}, "must not be empty"),
        ({"role": "assistant", "content": "a", "reasoning_content": "b"}, "think channel"),
        ({"role": "assistant", "content": "see <ts><ts/>"}, "cannot be a target"),
        ({"role": "assistant", "content": "   "}, "needs answer text"),
    ],
)
def test_malformed_messages_are_refused(message: dict[str, object], pattern: str) -> None:
    record = {"messages": [{"role": "user", "content": "Hi"}, message]}
    with pytest.raises(ValueError, match=pattern):
        plan_conversation(record, sample_id=0)


def test_answer_with_an_observation_can_be_history() -> None:
    record = {
        "messages": [
            {"role": "user", "content": "Plot it"},
            {"role": "assistant", "content": "Here: <ts><ts/>"},
        ]
    }
    plan = plan_conversation(record, sample_id=0, supervise="none")
    assert plan.turns[1].items == (TextSegment("Here: "), ObservationSlot(0, 1, 0, "time_series_0"))


def test_placeholder_seam_maps_atoms() -> None:
    record = {"messages": [{"role": "user", "content": "Edit <atoms> please"}]}
    placeholders = {**PR21_PLACEHOLDERS, "<atoms>": "crystal"}
    plan = plan_conversation(record, sample_id=2, placeholders=placeholders)
    assert plan.turns[0].items == (
        TextSegment("Edit "),
        ObservationSlot(2, 0, 0, "crystal_0"),
        TextSegment(" please"),
    )
    with pytest.raises(ValueError, match="names 'text'"):
        plan_conversation(record, sample_id=2, placeholders={"<atoms>": "text"})


def test_plan_batch_carries_sample_ownership() -> None:
    other = {
        "messages": [
            {"role": "user", "content": "<image><image/>"},
            {"role": "assistant", "content": "Yes"},
        ]
    }
    batch = plan_batch([DIALOG, other], sample_ids=[3, 9])
    assert type(batch) is SlotPlan
    assert [c.sample_id for c in batch.conversations] == [3, 9]
    assert [slot.key for slot in batch.slots] == [*DIALOG_ROWS, (9, 0, 0, "image_0")]
    with pytest.raises(ValueError, match="sample_ids"):
        plan_batch([DIALOG, other], sample_ids=[3])


# ----------------------------------------------------------------------------
# Prediction tasks
# ----------------------------------------------------------------------------


def test_one_task_per_supervised_turn_with_history() -> None:
    tasks = prediction_tasks(plan_conversation(DIALOG, sample_id=3))
    assert [task.key for task in tasks] == [(3, 2), (3, 4)]
    first, second = tasks
    assert first.prompt == ConversationPlan(3, dialog_history()[:2])
    assert first.reference == TurnPlan("assistant", (TextSegment("Up."),), target=True)
    # The past answer stays in the history, unsupervised.
    assert second.prompt == ConversationPlan(3, dialog_history())
    assert second.reference == TurnPlan("assistant", (TextSegment("ZEBRA-42"),), target=True)
    assert second.training_plan.target_turns == (4,)
    assert second.generation_plan == second.prompt


def test_generation_task_never_contains_its_reference() -> None:
    codec = CharCodec()
    task = prediction_tasks(plan_conversation(DIALOG, sample_id=3))[1]
    prompt = render(task.generation_plan, codec, slot_rows=DIALOG_ROWS, generation_prompt=True)
    expected = [*dialog_history_ids(), AST]
    assert list(prompt.token_ids) == expected
    assert prompt.generation_start == len(expected) == 47
    assert prompt.stop_ids == (STP,)
    assert not any(prompt.target_mask)
    answer = chars("ZEBRA-42")
    windows = [list(prompt.token_ids[i : i + len(answer)]) for i in range(prompt.length)]
    assert answer not in windows
    assert "ZEBRA-42" not in codec.encode_calls
    with pytest.raises(ValueError, match="generation prompt may not hold a target"):
        render(task.training_plan, codec, slot_rows=DIALOG_ROWS, generation_prompt=True)


def test_prediction_task_invariants() -> None:
    plan = plan_conversation(DIALOG, sample_id=3)
    reference = plan.turns[4]
    with pytest.raises(ValueError, match="exactly the 4 turns"):
        PredictionTask(3, 4, ConversationPlan(3, plan.turns[:3]), reference)
    with pytest.raises(ValueError, match="may not hold a target"):
        PredictionTask(3, 4, ConversationPlan(3, plan.turns[:4]), reference)
    with pytest.raises(ValueError, match="another sample"):
        PredictionTask(2, 4, ConversationPlan(3, dialog_history()), reference)
    lone = ConversationPlan(0, (TurnPlan("assistant", (TextSegment("Hi"),), target=True),))
    with pytest.raises(ValueError, match="no prompt before it"):
        prediction_tasks(lone)


def test_tasks_over_a_batch_keep_batch_order() -> None:
    other = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}
    tasks = prediction_tasks(plan_batch([other, DIALOG], sample_ids=[8, 3]))
    assert [task.key for task in tasks] == [(8, 1), (3, 2), (3, 4)]


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------


def test_render_ids_spans_and_labels_by_hand() -> None:
    codec = CharCodec()
    task = prediction_tasks(plan_conversation(DIALOG, sample_id=3))[1]
    rendered = render(task.training_plan, codec, slot_rows=DIALOG_ROWS)
    expected = [*dialog_history_ids(), AST, *chars("ZEBRA-42"), STP, SEP]
    assert list(rendered.token_ids) == expected
    assert rendered.length == 57
    spans = [(t.start, t.content_start, t.content_end, t.end) for t in rendered.turns]
    assert spans == [
        (1, 2, 11, 13),
        (13, 14, 27, 29),
        (29, 30, 33, 35),
        (35, 36, 44, 46),
        (46, 47, 55, 57),
    ]
    assert [t.target_span for t in rendered.turns] == [None, None, None, None, (47, 56)]
    assert rendered.slot_spans == ((20, 22), (40, 43))
    items = [(item.start, item.end) for item in rendered.items if item.turn_id == 1]
    assert items == [(14, 20), (20, 22), (22, 27)]
    # Only the reference answer and its stop marker are supervised.
    labels = [-100] * 47 + chars("ZEBRA-42") + [STP] + [-100]
    assert list(rendered.labels()) == labels
    assert [p for p, on in enumerate(rendered.target_mask) if on] == list(range(47, 56))
    user = [p for p, on in enumerate(rendered.role_mask("user")) if on]
    assert user == list(range(13, 29)) + list(range(35, 46))
    assert rendered.turn_index[0] == -1
    assert rendered.turn_index[20:22] == (1, 1)
    assert rendered.slot_index[20:22] == (0, 0)
    assert rendered.slot_index[40:43] == (1, 1, 1)
    assert set(
        rendered.slot_index[:20] + rendered.slot_index[22:40] + rendered.slot_index[43:]
    ) == {-1}
    assert rendered.turn_token_ids(2) == (AST, *chars("Up."), STP, SEP)


def test_every_supervised_turn_in_the_full_plan() -> None:
    rendered = render(plan_conversation(DIALOG, sample_id=3), CharCodec(), slot_rows=DIALOG_ROWS)
    supervised = [p for p, on in enumerate(rendered.target_mask) if on]
    assert supervised == [30, 31, 32, 33] + list(range(47, 56))


def test_template_once_and_one_encode_per_text_run() -> None:
    codec = CharCodec()
    render(plan_conversation(DIALOG, sample_id=3), codec, slot_rows=DIALOG_ROWS)
    roles = ("system", "user", "assistant", "user", "assistant")
    assert codec.template_calls == [(roles, False)]
    assert codec.encode_calls == ["Be brief.", "Look: ", " now?", "Up.", "And ", "?", "ZEBRA-42"]


def test_slots_are_structural_and_olmo_ids_stay_out() -> None:
    text = " ".join(PR21_PLACEHOLDERS)
    record = {"messages": [{"role": "user", "content": text}]}
    plan = plan_conversation(record, sample_id=0)
    rows = {slot.key: 1 + slot.slot for slot in plan.slots}
    rendered = render(plan, CharCodec(), slot_rows=rows)
    assert OBSERVATION_ROW_ID == -1
    for slot, (start, end) in zip(plan.slots, rendered.slot_spans, strict=True):
        assert end - start == 1 + slot.slot
        assert set(rendered.token_ids[start:end]) == {-1}
        assert set(rendered.slot_index[start:end]) == {slot.slot}
    outside = [t for t, s in zip(rendered.token_ids, rendered.slot_index, strict=True) if s == -1]
    assert all(0 <= token < 65536 for token in outside)
    assert OLMO_MARKER_IDS.isdisjoint(rendered.token_ids)
    # Placeholder text never reaches the codec: only the spaces between slots do.
    assert len(outside) == 1 + 1 + (len(PR21_PLACEHOLDERS) - 1) + 2


def test_content_may_not_forge_reserved_ids() -> None:
    class LeakyCodec(CharCodec):
        def encode(self, text: str) -> list[int]:
            return [STP if char == "!" else 1000 + ord(char) for char in text]

    record = {"messages": [{"role": "user", "content": "Stop!"}]}
    with pytest.raises(ValueError, match="reserved structural IDs"):
        render(plan_conversation(record, sample_id=0), LeakyCodec())


def test_codec_output_is_validated() -> None:
    class OutOfRange(CharCodec):
        def encode(self, text: str) -> list[int]:
            return [70000]

    class WrongTurns(CharCodec):
        def template(
            self, roles: tuple[str, ...], *, generation_prompt: bool
        ) -> ConversationTemplate:
            return ConversationTemplate((B,), (), None)

    plan = plan_conversation({"messages": [{"role": "user", "content": "Hi"}]}, sample_id=0)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        render(plan, OutOfRange())
    with pytest.raises(ValueError, match="one TurnTemplate per turn"):
        render(plan, WrongTurns())
    with pytest.raises(ValueError, match="no stop IDs"):
        render(plan_conversation(DIALOG, sample_id=3), CharCodec(stop=False), slot_rows=DIALOG_ROWS)


def test_slot_rows_must_match_the_plan() -> None:
    plan = plan_conversation(DIALOG, sample_id=3)
    with pytest.raises(ValueError, match="slot_rows is required"):
        render(plan, CharCodec())
    with pytest.raises(ValueError, match="missing"):
        render(plan, CharCodec(), slot_rows={(3, 1, 0, "time_series_0"): 2})
    extra = {**DIALOG_ROWS, (3, 1, 9, "x"): 1}
    with pytest.raises(ValueError, match="not in the plan"):
        render(plan, CharCodec(), slot_rows=extra)
    with pytest.raises(ValueError, match=">= 1"):
        render(plan, CharCodec(), slot_rows={**DIALOG_ROWS, (3, 3, 1, "crystal_0"): 0})


def test_slot_rows_from_observation_records() -> None:
    import torch
    from src.frontend.observation import ObservationRecord

    def record(slot: int, instance: str, valid: list[bool]) -> ObservationRecord:
        rows = len(valid)
        projected, nxt = [], 0
        for flag in valid:
            projected.append(nxt if flag else -1)
            nxt += int(flag)
        return ObservationRecord(
            sample_id=3,
            turn_id=1 if slot == 0 else 3,
            slot=slot,
            modality="time_series" if slot == 0 else "crystal",
            instance_id=instance,
            role="user",
            values=torch.zeros(rows, 4),
            valid=torch.tensor(valid),
            projected_rows=torch.tensor(projected, dtype=torch.int64),
            provenance={},
        )

    records = [record(0, "time_series_0", [True, False, True]), record(1, "crystal_0", [True] * 3)]
    assert slot_rows_from_records(records) == DIALOG_ROWS
    with pytest.raises(ValueError, match="no valid rows"):
        slot_rows_from_records([record(0, "time_series_0", [False, False])])
    with pytest.raises(ValueError, match="two records"):
        slot_rows_from_records([records[0], records[0]])


def test_cache_keys_carry_codec_template_and_layout_versions() -> None:
    plan = plan_conversation(DIALOG, sample_id=3)
    base = render(plan, CharCodec(), slot_rows=DIALOG_ROWS)
    assert base.layout_version == LAYOUT_VERSION
    assert (base.codec_id, base.template_id) == ("char-fixture-v1", "char-chat-v1")
    assert base.cache_key.startswith("sha256:") and len(base.cache_key) == 71
    assert render(plan, CharCodec(), slot_rows=DIALOG_ROWS).cache_key == base.cache_key
    variants = {
        render(plan, CharCodec(codec_id="char-fixture-v2"), slot_rows=DIALOG_ROWS).cache_key,
        render(plan, CharCodec(template_id="char-chat-v2"), slot_rows=DIALOG_ROWS).cache_key,
        render(plan, CharCodec(), slot_rows={**DIALOG_ROWS, (3, 3, 1, "crystal_0"): 4}).cache_key,
        render(
            plan_conversation(DIALOG, sample_id=3, supervise="last"),
            CharCodec(),
            slot_rows=DIALOG_ROWS,
        ).cache_key,
        cache_key(
            plan,
            codec_id="char-fixture-v1",
            template_id="char-chat-v1",
            slot_rows=DIALOG_ROWS,
            generation_prompt=False,
            layout_version="prism_conversation_layout_v0",
        ),
    }
    assert base.cache_key not in variants
    assert len(variants) == 5


def test_render_batch_and_collate_carry_ownership() -> None:
    other = {
        "messages": [
            {"role": "user", "content": "Q<image><image/>"},
            {"role": "assistant", "content": "A"},
        ]
    }
    batch = plan_batch([DIALOG, other], sample_ids=[3, 9])
    rows = {**DIALOG_ROWS, (9, 0, 0, "image_0"): 2}
    rendered = render_batch(batch, CharCodec(), slot_rows=rows)
    assert [r.sample_id for r in rendered] == [3, 9]
    second = [B, USR, *chars("Q"), -1, -1, STP, SEP, AST, *chars("A"), STP, SEP]
    assert list(rendered[1].token_ids) == second
    joined = collate(rendered)
    # DIALOG renders to 57 positions (see test_render_ids_spans_and_labels_by_hand).
    assert joined.offsets == ((0, 57), (57, 68))
    assert joined.sample_ids == (3,) * 57 + (9,) * 11
    assert joined.position_ids == tuple(range(57)) + tuple(range(11))
    found = [(s.sample_id, s.turn_id, s.slot, s.instance_id, s.start, s.end) for s in joined.slots]
    assert found == [
        (3, 1, 0, "time_series_0", 20, 22),
        (3, 3, 1, "crystal_0", 40, 43),
        (9, 0, 0, "image_0", 60, 62),
    ]
    for slot in joined.slots:
        assert set(joined.token_ids[slot.start : slot.end]) == {-1}
        assert set(joined.sample_ids[slot.start : slot.end]) == {slot.sample_id}
    assert joined.cache_keys == tuple(r.cache_key for r in rendered)
    with pytest.raises(ValueError, match="twice"):
        collate([rendered[0], rendered[0]])
    mixed = render(
        batch.conversations[1], CharCodec(codec_id="other-v1"), slot_rows={(9, 0, 0, "image_0"): 2}
    )
    with pytest.raises(ValueError, match="mixed codec"):
        collate([rendered[0], mixed])
    with pytest.raises(ValueError, match="does not hold"):
        render_batch(batch, CharCodec(), slot_rows={**rows, (5, 0, 0, "x"): 1})


def test_conversation_import_is_light() -> None:
    code = (
        "import sys\n"
        "import src.layout.conversation\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'transformers', 'numpy', 'scipy'})\n"
        "print(heavy)\n"
        "raise SystemExit(1 if heavy else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
