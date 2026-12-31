"""Tests for the M14 shared semantic slot plan and the v2 layout limits."""

from __future__ import annotations

import ast
import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
import torch
from src.backends import execution, u2_native
from src.frontend.observation import ObservationRecord
from src.layout.plan import (
    RESERVED_MARKER_PAIRS,
    RESERVED_SUBSTRINGS,
    ConversationPlan,
    LayoutLimitsV2,
    ObservationSlot,
    Role,
    SlotPlan,
    TextSegment,
    TurnPlan,
    bind_records,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PR21_TOKENIZERS = (
    "prism-olmo-1b-interleaved",
    "prism-olmo-1b-omnimodal",
    "prism-olmo-3-7b-instruct-interleaved",
)


def _text(text: str) -> TextSegment:
    return TextSegment(text)


def _slot(sample: int, turn: int, slot: int, instance: str) -> ObservationSlot:
    return ObservationSlot(sample, turn, slot, instance)


def _two_conversation_plan() -> SlotPlan:
    # Conversation 0: text, image A, text, a time series, an answer, a second
    # user turn with image B, another answer. Conversation 1: text only.
    first = ConversationPlan(
        7,
        (
            TurnPlan("system", (_text("You are a scientist."),)),
            TurnPlan(
                "user",
                (
                    _text("Compare "),
                    _slot(7, 1, 0, "image-a"),
                    _text(" with the series "),
                    _slot(7, 1, 1, "series-0"),
                ),
            ),
            TurnPlan("assistant", (_text("They match."),), target=True),
            TurnPlan("user", (_slot(7, 3, 2, "image-b"), _text("And this one?"))),
            TurnPlan("assistant", (_text("It differs."),), target=True),
        ),
    )
    second = ConversationPlan(
        2,
        (
            TurnPlan("user", (_text("Hello"),)),
            TurnPlan("assistant", (_text("Hi."),), target=True),
        ),
    )
    return SlotPlan((first, second))


def test_plan_orders_slots_and_keeps_targets() -> None:
    plan = _two_conversation_plan()
    assert [slot.key for slot in plan.slots] == [
        (7, 1, 0, "image-a"),
        (7, 1, 1, "series-0"),
        (7, 3, 2, "image-b"),
    ]
    assert plan.conversations[0].target_turns == (2, 4)
    assert plan.conversations[1].slots == ()
    assert plan.conversations[1].target_turns == (1,)


def test_slots_may_be_adjacent_and_at_either_end() -> None:
    turn = TurnPlan(
        "user",
        (
            _slot(0, 0, 0, "a"),
            _slot(0, 0, 1, "b"),
            _text("between"),
            _slot(0, 0, 2, "c"),
        ),
    )
    conversation = ConversationPlan(0, (turn, TurnPlan("assistant", ())))
    assert [slot.slot for slot in conversation.slots] == [0, 1, 2]


def test_samples_may_reuse_an_instance_name() -> None:
    plans = [
        ConversationPlan(s, (TurnPlan("user", (_slot(s, 0, 0, "shared"), _text("q"))),))
        for s in (0, 1)
    ]
    assert len(SlotPlan(tuple(plans)).slots) == 2


def test_plan_types_are_frozen() -> None:
    plan = _two_conversation_plan()
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.conversations = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.slots[0].slot = 4  # type: ignore[misc]


def test_role_mirrors_m13_roles() -> None:
    assert get_args(Role) == get_args(execution.Role)


@pytest.mark.parametrize("value", ["", [50280, 50281], 50296, b"text", None])
def test_text_segment_rejects_empty_and_non_text(value: object) -> None:
    with pytest.raises(ValueError, match="nonempty string"):
        TextSegment(value)  # type: ignore[arg-type]


def _pr21_structural_tokens() -> dict[str, set[str]]:
    """Return PR #21 structural added tokens per tokenizer (from ``<ts>`` on)."""
    found = {}
    for name in PR21_TOKENIZERS:
        config = json.loads((ROOT / "tokenizers" / name / "tokenizer_config.json").read_text())
        added = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
        first = min(i for i, content in added.items() if content == "<ts>")
        structural = {content for i, content in added.items() if i >= first}
        structural |= {c for c in added.values() if c in ("<|im_start|>", "<|im_end|>")}
        found[name] = structural
    return found


def test_reserved_strings_cover_every_pr21_structural_token() -> None:
    tokens = set().union(*_pr21_structural_tokens().values())
    assert {"<ts>", "<crystal_start>", "[atoms_7]", "<|im_end|>", "<dna_var_end>"} <= tokens
    pairs = {t for t in tokens if t.endswith("/>")}
    starts = {t[:-2] + ">" for t in pairs}
    assert starts <= tokens
    for token in tokens - pairs - starts:
        with pytest.raises(ValueError, match="reserved structural string"):
            TextSegment(f"before {token} after")
    for end in pairs:
        start = end[:-2] + ">"
        with pytest.raises(ValueError, match="reserved structural string"):
            TextSegment(f"x{start}{end}y")
        # Lone tags are ordinary markup (an HTML table in chat data).
        assert TextSegment(f"<p>{start} cell {end}</p>").text
    expected_pairs = {end[:-2] + ">" + end for end in pairs}
    assert set(RESERVED_MARKER_PAIRS) == expected_pairs
    assert set(RESERVED_SUBSTRINGS) == (tokens - pairs - starts) | {"<atoms>"}


def test_pr21_alm_prompt_treats_the_same_strings_as_structural() -> None:
    # Independent oracle: PR #21's ALM Edit formatter refuses these strings
    # before it touches a tokenizer.
    from src.data.alm_tasks import format_alm_edit_prompt

    for token in ("<crystal_start>", "<crystal_end>", "[atoms_0]", "[atoms_7]", "<atoms>"):
        record = {"user_prompt": "Edit it.", "assistant_anchor": f"Done {token}"}
        with pytest.raises(ValueError, match="reserved tokens|<atoms> marker"):
            format_alm_edit_prompt(record, None, max_crystal_atoms=8, max_merged_length=64)
        with pytest.raises(ValueError, match="reserved structural string"):
            TextSegment(f"Done {token}")


def _string_constants(*nodes: ast.AST) -> set[str]:
    return {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _alm_prompt_reserved_literals() -> tuple[set[str], set[str]]:
    """Return ``(markers, searched)``, read from PR #21's ALM Edit formatter source.

    ``markers`` are the string constants of ``format_alm_edit_prompt``'s
    ``markers`` tuple; ``searched`` are the string literals it looks for with
    ``in`` or ``.count(...)`` (``<atoms>``).
    """
    tree = ast.parse((ROOT / "src" / "data" / "alm_tasks.py").read_text())
    (formatter,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "format_alm_edit_prompt"
    ]
    markers: set[str] = set()
    searched: set[str] = set()
    for node in ast.walk(formatter):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "markers" for target in node.targets
        ):
            markers |= _string_constants(*ast.walk(node.value))
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            needles = [operands[i] for i, op in enumerate(node.ops) if isinstance(op, ast.In)]
            searched |= _string_constants(*needles)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "count"
        ):
            searched |= _string_constants(*node.args)
    return markers, searched


def test_pr21_alm_prompt_reserved_literals_are_discovered_from_the_formatter() -> None:
    # The formatter's own literals enter the oracle, so a new prompt-only
    # marker it reserves is checked against TextSegment without editing here.
    from src.data.alm_tasks import format_alm_edit_prompt

    markers, searched = _alm_prompt_reserved_literals()
    assert {"<crystal_start>", "<crystal_end>"} <= markers
    assert "<atoms>" in searched
    # The formatter builds the [atoms_{i}] family with an f-string over
    # range(8); it is expanded here by hand, not discovered.
    atom_tokens = {f"[atoms_{i}]" for i in range(8)}
    for token in sorted(markers | searched | atom_tokens):
        record = {"user_prompt": "Edit it.", "assistant_anchor": f"Done {token}"}
        with pytest.raises(ValueError, match="reserved tokens|<atoms> marker"):
            format_alm_edit_prompt(record, None, max_crystal_atoms=8, max_merged_length=64)
        with pytest.raises(ValueError, match="reserved structural string"):
            TextSegment(f"Done {token}")


def test_observation_slot_rejects_bad_fields() -> None:
    for args in ((-1, 0, 0, "a"), (0, True, 0, "a"), (0, 0, 1.0, "a")):
        with pytest.raises(ValueError, match="must be an integer >= 0"):
            ObservationSlot(*args)  # type: ignore[arg-type]
    for instance in ("", " a", "a" * 257, 3):
        with pytest.raises(ValueError, match="instance_id"):
            ObservationSlot(0, 0, 0, instance)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"role": "tool", "items": ()}, "role"),
        ({"role": "user", "items": [TextSegment("x")]}, "tuple"),
        ({"role": "user", "items": ("raw text",)}, "only TextSegment and ObservationSlot"),
        ({"role": "user", "items": (TextSegment("a"), TextSegment("b"))}, "merged"),
        ({"role": "user", "items": (TextSegment("a"),), "target": True}, "only assistant"),
        ({"role": "assistant", "items": (TextSegment("a"),), "target": 1}, "bool"),
        (
            {
                "role": "assistant",
                "items": (TextSegment("a"), ObservationSlot(0, 0, 0, "x")),
                "target": True,
            },
            "text only",
        ),
        ({"role": "assistant", "items": (TextSegment("  \n"),), "target": True}, "nonblank"),
        ({"role": "assistant", "items": (), "target": True}, "nonblank"),
    ],
)
def test_turn_plan_rejects_bad_turns(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TurnPlan(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("turns", "match"),
    [
        ((), "nonempty tuple"),
        ([TurnPlan("user", (TextSegment("x"),))], "nonempty tuple"),
        (("user: x",), "only TurnPlan"),
        ((TurnPlan("user", (ObservationSlot(1, 0, 0, "a"),)),), "claims another sample"),
        ((TurnPlan("user", (ObservationSlot(0, 1, 0, "a"),)),), "inside turn 0"),
        ((TurnPlan("user", (ObservationSlot(0, 0, 1, "a"),)),), "must be number 0"),
        (
            (
                TurnPlan(
                    "user",
                    (ObservationSlot(0, 0, 0, "a"), ObservationSlot(0, 0, 2, "b")),
                ),
            ),
            "must be number 1",
        ),
        (
            (
                TurnPlan("user", (ObservationSlot(0, 0, 1, "a"),)),
                TurnPlan("user", (ObservationSlot(0, 1, 0, "b"),)),
            ),
            "must be number 0",
        ),
        (
            (
                TurnPlan(
                    "user",
                    (ObservationSlot(0, 0, 0, "a"), ObservationSlot(0, 0, 1, "a")),
                ),
            ),
            "two slots",
        ),
    ],
)
def test_conversation_plan_rejects_bad_ownership_and_numbering(
    turns: tuple[object, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ConversationPlan(0, turns)  # type: ignore[arg-type]


def test_conversation_plan_rejects_bad_sample_id() -> None:
    for sample in (-1, False, "0"):
        with pytest.raises(ValueError, match="sample_id"):
            ConversationPlan(sample, (TurnPlan("user", (TextSegment("x"),)),))  # type: ignore[arg-type]


def test_slot_plan_rejects_bad_batches() -> None:
    one = ConversationPlan(3, (TurnPlan("user", (TextSegment("x"),)),))
    with pytest.raises(ValueError, match="nonempty tuple"):
        SlotPlan(())
    with pytest.raises(ValueError, match="nonempty tuple"):
        SlotPlan([one])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only ConversationPlan"):
        SlotPlan((one, "conversation"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="appears twice"):
        SlotPlan((one, ConversationPlan(3, (TurnPlan("user", (TextSegment("y"),)),))))


def _record(
    key: tuple[int, int, int, str], role: str, *, absent: bool = False
) -> ObservationRecord:
    sample, turn, slot, instance = key
    return ObservationRecord(
        sample_id=sample,
        turn_id=turn,
        slot=slot,
        modality="image",
        instance_id=instance,
        role=role,
        values=torch.randn(2, 4, generator=torch.Generator().manual_seed(slot)),
        valid=torch.tensor([not absent, not absent]),
        projected_rows=torch.tensor([-1, -1] if absent else [0, 1]),
        provenance={},
    )


_KEYS = ((7, 1, 0, "image-a"), (7, 1, 1, "series-0"), (7, 3, 2, "image-b"))


def test_bind_records_returns_plan_order() -> None:
    plan = _two_conversation_plan()
    records = [_record(key, "user") for key in reversed(_KEYS)]
    bound = bind_records(plan, records)
    assert [record.key for record in bound] == list(_KEYS)
    assert bound[0] is records[2]


def test_bind_records_rejects_bad_references() -> None:
    plan = _two_conversation_plan()
    good = [_record(key, "user") for key in _KEYS]
    with pytest.raises(ValueError, match="missing record"):
        bind_records(plan, good[:2])
    with pytest.raises(ValueError, match="without a slot"):
        bind_records(plan, [*good, _record((2, 0, 0, "extra"), "user")])
    with pytest.raises(ValueError, match="two records"):
        bind_records(plan, [*good, _record(_KEYS[0], "user")])
    with pytest.raises(ValueError, match="role 'assistant'"):
        bind_records(plan, [good[0], _record(_KEYS[1], "assistant"), good[2]])
    with pytest.raises(ValueError, match="no valid rows"):
        bind_records(plan, [good[0], good[1], _record(_KEYS[2], "user", absent=True)])


_LIMIT_FIELDS = (
    "max_samples",
    "max_instances",
    "max_prompt_rows",
    "max_logical_positions",
    "max_physical_rows",
    "max_projected_bytes",
    "max_generation_blocks",
    "max_denoising_calls",
    "max_committed_tokens",
)


def _limits(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {name: 1 for name in _LIMIT_FIELDS}
    values.update(overrides)
    return values


def test_layout_limits_names_every_spec_ceiling_without_defaults() -> None:
    fields = dataclasses.fields(LayoutLimitsV2)
    assert tuple(f.name for f in fields) == _LIMIT_FIELDS
    assert all(f.default is dataclasses.MISSING for f in fields)
    assert all(f.default_factory is dataclasses.MISSING for f in fields)


def test_layout_limits_are_not_capped_by_u2_v1_constants() -> None:
    # The reviewed U2 v1 limits (273 prefix rows, 768 pack rows) stay v1's.
    limits = LayoutLimitsV2(
        **_limits(  # type: ignore[arg-type]
            max_prompt_rows=u2_native.MAX_PREFIX_ROWS * 4,
            max_physical_rows=u2_native.MAX_PACK_PREFIX_ROWS * 8,
            max_projected_bytes=273 * 2048 * 4,
        )
    )
    assert limits.max_prompt_rows == 1092
    assert limits.max_physical_rows == 6144
    assert limits.max_projected_bytes == 2_236_416
    with pytest.raises(dataclasses.FrozenInstanceError):
        limits.max_samples = 2  # type: ignore[misc]


@pytest.mark.parametrize("name", _LIMIT_FIELDS)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "4", None])
def test_layout_limits_reject_non_positive_integers(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"{name} must be an integer >= 1"):
        LayoutLimitsV2(**_limits(**{name: value}))  # type: ignore[arg-type]


def test_layout_plan_imports_no_torch() -> None:
    code = "import sys, src.layout.plan; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
