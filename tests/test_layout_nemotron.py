"""Row-map, visibility and model oracles for the Nemotron layout compilers.

The expected row maps and visibility matrices are literal tables written from
the layout rules in ``src/layout/nemotron.py``, never values produced by the
compiler under test; the closure test computes reachability with its own
Warshall loop. The backward-compatibility tests use M13's own functions as the
oracle: the adapter's ``_layout``, ``_embed_sequence`` and ``_encode``, and
``nemotron_joint_sft.joint_visibility``, ``sample_corruption``,
``joint_sft_states`` and ``joint_sft_terms``. The model tests need the released
code and a tiny seeded model; without them they skip as BLOCKED (see
``tests/nemotron_tiny.py``).
"""

from __future__ import annotations

import math
import subprocess
import sys
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from src.layout import nemotron as N
from src.layout.plan import (
    ConversationPlan,
    LayoutLimitsV2,
    ObservationSlot,
    TextSegment,
    TurnPlan,
)

BOS, START, END, USER, ASSISTANT, MASK = 1, 10, 11, 30, 31, 100
#: 33 answer tokens. With the end token the first answer of :func:`rich` has
#: 34 rows, so it crosses the 32-row block boundary (block 0: offsets 0-31).
LONG = tuple(range(50, 83))
PAD = ("padding", -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
WIDTH = 64
RTOL, ATOL = 1e-5, 1e-6
#: A positive control must move a permitted row's logits by more than this. The tiny
#: model's logits stay below 1 in magnitude, so the protected-row tolerance is under
#: 2e-5; the smallest positive-control change measured here is 8.5e-4 (one image of a
#: 50-row structured prompt seen from a readout query).
MOVED = 1e-4


# ------------------------------------------------------------------ inputs


def text(value: str) -> TextSegment:
    return TextSegment(value)


def slot(sample: int, turn: int, number: int, instance: str) -> ObservationSlot:
    return ObservationSlot(sample, turn, number, instance)


def user(*items: TextSegment | ObservationSlot) -> TurnPlan:
    return TurnPlan("user", tuple(items))


def answer(value: str = "answer") -> TurnPlan:
    return TurnPlan("assistant", (text(value),), target=True)


def turn(
    header: tuple[int, ...], *texts: tuple[int, ...], end: tuple[int, ...] = ()
) -> N.TurnTokens:
    return N.TurnTokens(header, texts, end)


def rich(
    sample: int = 7,
    *,
    rows: tuple[int, int, int] = (3, 2, 2),
    first: tuple[int, ...] = LONG,
    second: tuple[int, ...] = (60, 61),
    readout_rows: int = 0,
) -> N.ConversationTokens:
    """Text, image A, text, a time series, a 34-row answer, text with image B, an answer."""
    image_a, series, image_b = rows
    plan = ConversationPlan(
        sample,
        (
            user(
                text("see"), slot(sample, 0, 0, "image-a"), text("then"), slot(sample, 0, 1, "ts")
            ),
            answer("long"),
            user(text("and"), slot(sample, 2, 2, "image-b")),
            answer("short"),
        ),
    )
    return N.ConversationTokens(
        plan,
        (
            turn((BOS, START, USER), (40, 41), (42,), end=(END,)),
            turn((START, ASSISTANT), first, end=(END,)),
            turn((START, USER), (43,), end=(END,)),
            turn((START, ASSISTANT), second, end=(END,)),
        ),
        {
            (sample, 0, 0, "image-a"): image_a,
            (sample, 0, 1, "ts"): series,
            (sample, 2, 2, "image-b"): image_b,
        },
        readout_rows=readout_rows,
    )


def plain(
    sample: int = 3,
    *,
    prompt: tuple[int, ...] = (44, 45),
    reply: tuple[int, ...] = (62, 63),
    readout_rows: int = 0,
) -> N.ConversationTokens:
    """Text only: one user turn and one answer."""
    plan = ConversationPlan(sample, (user(text("hi")), answer("yo")))
    return N.ConversationTokens(
        plan,
        (turn((BOS, START, USER), prompt, end=(END,)), turn((START, ASSISTANT), reply, end=(END,))),
        {},
        readout_rows=readout_rows,
    )


def edges(sample: int = 5) -> N.ConversationTokens:
    """Evidence at both ends: a slot at row 0, and two adjacent slots right before the answer."""
    plan = ConversationPlan(
        sample,
        (
            user(
                slot(sample, 0, 0, "first"),
                text("x"),
                slot(sample, 0, 1, "left"),
                slot(sample, 0, 2, "right"),
            ),
            answer(),
        ),
    )
    return N.ConversationTokens(
        plan,
        (turn((), (40,)), turn((), (60,), end=(END,))),
        {(sample, 0, 0, "first"): 2, (sample, 0, 1, "left"): 1, (sample, 0, 2, "right"): 3},
    )


# ------------------------------------------------------- expected tables


def row_map(layout: N.NemotronLayout) -> list[tuple[object, ...]]:
    return [
        (r.kind, r.task, r.sample_id, r.turn, r.position, r.token, r.slot, r.item_row, r.offset,
         r.block, r.copy_of)
        for r in layout.rows
    ]  # fmt: skip


def ids(
    task: int, sample: int, turn_id: int, position: int, values: tuple[int, ...], *,
    offset: int = -1, block: int = -1,
) -> list[tuple[object, ...]]:  # fmt: skip
    """Text rows at consecutive positions; answer rows also carry consecutive offsets."""
    return [
        ("text", task, sample, turn_id, position + i, value, -1, -1,
         offset + i if offset >= 0 else -1, block, -1)
        for i, value in enumerate(values)
    ]  # fmt: skip


def obs(
    task: int, sample: int, turn_id: int, position: int, number: int, count: int
) -> list[tuple[object, ...]]:
    return [
        ("observation", task, sample, turn_id, position + i, -1, number, i, -1, -1, -1)
        for i in range(count)
    ]


def noisy(
    task: int, sample: int, turn_id: int, position: int, values: tuple[int, ...], *,
    offset: int, block: int, copy: int,
) -> list[tuple[object, ...]]:  # fmt: skip
    return [
        ("noisy", task, sample, turn_id, position + i, value, -1, -1, offset + i, block, copy + i)
        for i, value in enumerate(values)
    ]


def extent(
    task: int, sample: int, turn_id: int, position: int, count: int, *, offset: int, block: int
) -> list[tuple[object, ...]]:
    return [
        ("block", task, sample, turn_id, position + i, -1, -1, -1, offset + i, block, -1)
        for i in range(count)
    ]


def queries(
    task: int, sample: int, turn_id: int, position: int, count: int
) -> list[tuple[object, ...]]:
    return [
        ("query", task, sample, turn_id, position + i, -1, -1, i, -1, -1, -1) for i in range(count)
    ]


def rich_turn_zero(task: int, sample: int = 7) -> list[tuple[object, ...]]:
    """Rows 0-11 of a :func:`rich` task: header, text, image A, text, series, end."""
    return [
        *ids(task, sample, 0, 0, (BOS, START, USER, 40, 41)),
        *obs(task, sample, 0, 5, 0, 3),
        *ids(task, sample, 0, 8, (42,)),
        *obs(task, sample, 0, 9, 1, 2),
        *ids(task, sample, 0, 11, (END,)),
    ]


def rich_history(task: int, sample: int = 7) -> list[tuple[object, ...]]:
    """Rows 0-55 of a :func:`rich` task answering turn 3: turns 0-2 and the turn-3 header."""
    return [
        *rich_turn_zero(task, sample),
        *ids(task, sample, 1, 12, (START, ASSISTANT, *LONG, END)),
        *ids(task, sample, 2, 48, (START, USER, 43)),
        *obs(task, sample, 2, 51, 2, 2),
        *ids(task, sample, 2, 53, (END,)),
        *ids(task, sample, 3, 54, (START, ASSISTANT)),
    ]


def causal(v: torch.Tensor, start: int, stop: int) -> None:
    """Mark rows ``start..stop-1`` as seeing ``start..q`` (a causal span)."""
    for q in range(start, stop):
        v[q, start : q + 1] = True


def blank(size: int) -> torch.Tensor:
    return torch.zeros((size, size), dtype=torch.bool)


# ------------------------------------------------------ joint SFT tables


def test_joint_sft_pack_row_map_targets_and_visibility() -> None:
    layout = N.compile_joint_sft([rich(), plain()], block_length=32, pad_to=120)
    assert row_map(layout) == [
        *rich_turn_zero(0),
        *ids(0, 7, 1, 12, (START, ASSISTANT)),
        *ids(0, 7, 1, 14, LONG[:32], offset=0, block=0),
        *ids(0, 7, 1, 46, (LONG[32], END), offset=32, block=1),
        *ids(0, 7, 2, 48, (START, USER, 43)),
        *obs(0, 7, 2, 51, 2, 2),
        *ids(0, 7, 2, 53, (END,)),
        *ids(0, 7, 3, 54, (START, ASSISTANT)),
        *ids(0, 7, 3, 56, (60, 61, END), offset=0, block=0),
        *noisy(0, 7, 1, 14, LONG[:32], offset=0, block=0, copy=14),
        *noisy(0, 7, 1, 46, (LONG[32], END), offset=32, block=1, copy=46),
        *noisy(0, 7, 3, 56, (60, 61, END), offset=0, block=0, copy=56),
        *ids(1, 3, 0, 0, (BOS, START, USER, 44, 45, END)),
        *ids(1, 3, 1, 6, (START, ASSISTANT)),
        *ids(1, 3, 1, 8, (62, 63, END), offset=0, block=0),
        *noisy(1, 3, 1, 8, (62, 63, END), offset=0, block=0, copy=104),
        *[PAD] * 10,
    ]
    assert layout.strategy == N.PACKED_MASK
    assert [(t.sample_id, t.turn_id, t.start, t.stop, t.prompt_rows) for t in layout.tasks] == [
        (7, -1, 0, 96, 22),
        (3, -1, 96, 110, 8),
    ]
    spans = [
        (a.turn_id, a.length, a.position, a.clean_start, a.noisy_start)
        for a in layout.tasks[0].answers
    ]
    assert spans == [(1, 34, 14, 14, 59), (3, 3, 56, 56, 93)]
    one, two, three = (*LONG, END), (60, 61, END), (62, 63, END)
    assert [(t.term, t.sample_id, t.turn_id, t.offset, t.token, t.row, t.corruptible) for t in layout.targets] == [
        *[(N.CAUSAL_TERM, 7, 1, j, token, 13 + j, False) for j, token in enumerate(one)],
        *[(N.DIFFUSION_TERM, 7, 1, j, token, 59 + j, True) for j, token in enumerate(one)],
        *[(N.CAUSAL_TERM, 7, 3, j, token, 55 + j, False) for j, token in enumerate(two)],
        *[(N.DIFFUSION_TERM, 7, 3, j, token, 93 + j, True) for j, token in enumerate(two)],
        *[(N.CAUSAL_TERM, 3, 1, j, token, 103 + j, False) for j, token in enumerate(three)],
        *[(N.DIFFUSION_TERM, 3, 1, j, token, 107 + j, True) for j, token in enumerate(three)],
    ]  # fmt: skip
    assert layout.corruption_rows == (*range(59, 96), *range(107, 110))
    v = blank(120)
    causal(v, 0, 59)  # sample 7: clean stream through the second answer
    v[59:91, :14] = True  # answer 1, block 0: every prompt row before the answer
    v[59:91, 59:91] = True
    v[91:93, :46] = True  # answer 1, block 1: the prompt and clean block 0
    v[91:93, 91:93] = True
    v[93:96, :56] = True  # answer 2 (one partial block): history through its header
    v[93:96, 93:96] = True
    causal(v, 96, 107)  # sample 3
    v[107:110, 96:104] = True
    v[107:110, 107:110] = True
    assert torch.equal(layout.visibility(), v)


def test_joint_sft_literal_small_matrix_with_three_row_blocks() -> None:
    plan = ConversationPlan(1, (user(slot(1, 0, 0, "img"), text("q")), answer()))
    conversation = N.ConversationTokens(
        plan,
        (turn((BOS,), (40,)), turn((START,), (60, 61, 62, 63), end=(END,))),
        {(1, 0, 0, "img"): 2},
    )
    layout = N.compile_joint_sft([conversation], block_length=3, pad_to=16)
    literal = [
        "1000000000000000",  # 0  BOS
        "1100000000000000",  # 1  image row 0
        "1110000000000000",  # 2  image row 1
        "1111000000000000",  # 3  prompt text
        "1111100000000000",  # 4  answer header
        "1111110000000000",  # 5  answer j=0 (block 0)
        "1111111000000000",  # 6  j=1
        "1111111100000000",  # 7  j=2
        "1111111110000000",  # 8  j=3 (block 1)
        "1111111111000000",  # 9  j=4, the end token
        "1111100000111000",  # 10 noisy j=0: the prompt, its own block
        "1111100000111000",  # 11 noisy j=1
        "1111100000111000",  # 12 noisy j=2
        "1111111100000110",  # 13 noisy j=3: the prompt, clean block 0, its own block
        "1111111100000110",  # 14 noisy j=4
        "0000000000000000",  # 15 padding
    ]
    expected = torch.tensor([[c == "1" for c in line] for line in literal])
    assert torch.equal(layout.visibility(), expected)
    assert [r.block for r in layout.rows] == [-1] * 5 + [0, 0, 0, 1, 1] * 2 + [-1]
    sdpa = layout.attention_mask(implementation="sdpa")
    assert sdpa.shape == (1, 1, 16, 16) and sdpa.dtype == torch.bool
    padding_self = blank(16)
    padding_self[15, 15] = True  # numerical safety only: no real row sees padding
    assert torch.equal(sdpa[0, 0], expected | padding_self)
    eager = layout.attention_mask(implementation="eager", dtype=torch.float32)[0, 0]
    assert torch.equal(eager == 0, expected | padding_self)
    assert bool((eager[~(expected | padding_self)] == torch.finfo(torch.float32).min).all())
    with pytest.raises(N.LayoutError, match="sdpa or eager"):
        layout.attention_mask(implementation="flash_attention_2")


def test_joint_sft_edges_adjacent_slots_and_predictors() -> None:
    layout = N.compile_joint_sft([edges()], block_length=32)
    assert row_map(layout) == [
        *obs(0, 5, 0, 0, 0, 2),
        *ids(0, 5, 0, 2, (40,)),
        *obs(0, 5, 0, 3, 1, 1),
        *obs(0, 5, 0, 4, 2, 3),
        *ids(0, 5, 1, 7, (60, END), offset=0, block=0),
        *noisy(0, 5, 1, 7, (60, END), offset=0, block=0, copy=7),
    ]
    v = blank(11)
    causal(v, 0, 9)
    v[9:11, :7] = True  # the noisy block sees the evidence at both ends
    v[9:11, 9:11] = True
    assert torch.equal(layout.visibility(), v)
    # The first answer token is predicted from the last observation row.
    causal_rows = [t.row for t in layout.targets if t.term == N.CAUSAL_TERM]
    assert causal_rows == [6, 7]


@pytest.mark.parametrize("rows", [(1, 1, 1), (3, 2, 2), (9, 5, 7), (30, 1, 31)])
def test_block_ids_do_not_count_projected_rows(rows: tuple[int, int, int]) -> None:
    layout = N.compile_joint_sft([rich(rows=rows)], block_length=32)
    image_a, series, image_b = rows
    first = 9 + image_a + series  # turn 0 (7 text rows + slots) and the answer header
    blocks = [0] * 32 + [1, 1]
    assert [(r.kind, r.turn, r.offset, r.block) for r in layout.rows if r.offset >= 0] == [
        *[("text", 1, j, b) for j, b in enumerate(blocks)],
        *[("text", 3, j, 0) for j in range(3)],
        *[("noisy", 1, j, b) for j, b in enumerate(blocks)],
        *[("noisy", 3, j, 0) for j in range(3)],
    ]
    v = layout.visibility()
    span = layout.answer(7, 1)
    assert span.position == first
    for j, b in enumerate(blocks):
        row = span.noisy_start + j
        seen = v[row, : span.noisy_start].nonzero().flatten().tolist()
        assert seen == list(range(first + 32 * b))  # the prompt, then whole earlier blocks only
    second = layout.answer(7, 3)
    assert second.position == first + 34 + 6 + image_b
    for j in range(3):
        seen = v[second.noisy_start + j, : span.noisy_start].nonzero().flatten().tolist()
        assert seen == list(range(second.position))


def test_first_partial_block_keeps_its_conditioning() -> None:
    layout = N.compile_joint_sft([rich(), plain(), edges()], block_length=32)
    v = layout.visibility()
    for task in layout.tasks:
        for span in task.answers:
            prompt = [
                i
                for i in range(task.start, task.stop)
                if layout.rows[i].kind != N.NOISY and layout.rows[i].position < span.position
            ]
            assert prompt  # every answer has conditioning rows
            block_zero = [span.noisy_start + j for j in range(min(span.length, 32))]
            assert bool(v[block_zero][:, prompt].all()), (span.sample_id, span.turn_id)


# ------------------------------------------------------ alignment tables


def test_alignment_pack_row_map_targets_and_visibility() -> None:
    layout = N.compile_alignment([rich(), plain()], pad_to=120)
    assert row_map(layout) == [
        *rich_turn_zero(0),
        *ids(0, 7, 1, 12, (START, ASSISTANT)),
        *ids(0, 7, 1, 14, (*LONG, END), offset=0),
        *rich_history(1),  # the first answer is plain history here
        *ids(1, 7, 3, 56, (60, 61, END), offset=0),
        *ids(2, 3, 0, 0, (BOS, START, USER, 44, 45, END)),
        *ids(2, 3, 1, 6, (START, ASSISTANT)),
        *ids(2, 3, 1, 8, (62, 63, END), offset=0),
        PAD,
        PAD,
    ]
    assert layout.strategy == N.SPLIT_BY_TASK
    assert [(t.sample_id, t.turn_id, t.start, t.stop, t.prompt_rows) for t in layout.tasks] == [
        (7, 1, 0, 48, 14),
        (7, 3, 48, 107, 56),
        (3, 1, 107, 118, 8),
    ]
    one, two, three = (*LONG, END), (60, 61, END), (62, 63, END)
    assert [(t.term, t.sample_id, t.turn_id, t.offset, t.token, t.row, t.corruptible) for t in layout.targets] == [
        *[(N.ALIGNMENT_TERM, 7, 1, j, token, 14 + j, True) for j, token in enumerate(one)],
        *[(N.ALIGNMENT_TERM, 7, 3, j, token, 104 + j, True) for j, token in enumerate(two)],
        *[(N.ALIGNMENT_TERM, 3, 1, j, token, 115 + j, True) for j, token in enumerate(three)],
    ]  # fmt: skip
    assert layout.corruption_rows == (*range(14, 48), *range(104, 107), *range(115, 118))
    v = blank(120)
    v[0:48, 0:48] = True  # bidirectional within each task; later turns are left out
    v[48:107, 48:107] = True
    v[107:118, 107:118] = True
    assert torch.equal(layout.visibility(), v)
    assert layout.efficiency() == {
        "strategy": N.SPLIT_BY_TASK,
        "forwards": 3,
        "real_rows": 118,
        "physical_rows": 120,
        "computed_rows": 118,
        "utilization": 1.0,
    }


def test_alignment_corruption_and_loss_masks_are_not_attention() -> None:
    layout = N.compile_alignment([plain(reply=(62, 63, 64, 65, 66, 67))])
    corruption = N.draw_corruption(layout, seed=6)
    record = corruption[(3, 1)]
    assert 0 < sum(record.masked) < len(record.masked)  # this seed masks some rows, not all
    token_ids = N.input_token_ids(layout, corruption, mask_token_id=MASK)
    answer_ids = (62, 63, 64, 65, 66, 67, END)
    assert token_ids[:8] == (BOS, START, USER, 44, 45, END, START, ASSISTANT)
    assert token_ids[8:] == tuple(
        MASK if m else t for m, t in zip(record.masked, answer_ids, strict=True)
    )
    # Attention ignores corruption: every row sees every row, unmasked answer rows included.
    assert bool(layout.visibility().all())
    weights = N.loss_weights(layout, corruption)
    assert weights == tuple(1.0 / record.p if m else 0.0 for m in record.masked)
    assert N.term_counts(layout, corruption) == {N.ALIGNMENT_TERM: sum(record.masked)}


# ----------------------------------------------------- generation tables


def test_generation_requests_row_map_and_views() -> None:
    layout = N.compile_generation([plain(), rich()], max_new_tokens=33, block_length=32)
    assert layout.extent == N.GenerationExtent(33, 32, 2, 64, 67)
    assert row_map(layout) == [
        *ids(0, 3, 0, 0, (BOS, START, USER, 44, 45, END)),
        *ids(0, 3, 1, 6, (START, ASSISTANT)),
        *extent(0, 3, 1, 8, 32, offset=0, block=0),
        *extent(0, 3, 1, 40, 32, offset=32, block=1),
        *rich_turn_zero(1),
        *ids(1, 7, 1, 12, (START, ASSISTANT)),
        *extent(1, 7, 1, 14, 32, offset=0, block=0),
        *extent(1, 7, 1, 46, 32, offset=32, block=1),
        *rich_history(2),  # the second request sees the first answer as history
        *extent(2, 7, 3, 56, 32, offset=0, block=0),
        *extent(2, 7, 3, 88, 32, offset=32, block=1),
    ]
    assert [(t.sample_id, t.turn_id, t.start, t.stop, t.prompt_rows) for t in layout.tasks] == [
        (3, 1, 0, 72, 8),
        (7, 1, 72, 150, 14),
        (7, 3, 150, 270, 56),
    ]
    assert layout.targets == ()
    refine = blank(270)
    causal(refine, 0, 8)
    refine[8:40, 0:40] = True  # block 0: the prompt and its whole block
    refine[40:72, 0:72] = True  # block 1: the prompt, block 0 and its whole block
    causal(refine, 72, 86)
    refine[86:118, 72:118] = True
    refine[118:150, 72:150] = True
    causal(refine, 150, 206)
    refine[206:238, 150:238] = True
    refine[238:270, 150:270] = True
    assert torch.equal(layout.visibility(), refine)
    assert torch.equal(layout.visibility("refine"), refine)
    commit = blank(270)  # the cache update: causal over the prompt and the committed blocks
    causal(commit, 0, 72)
    causal(commit, 72, 150)
    causal(commit, 150, 270)
    assert torch.equal(layout.visibility("commit"), commit)
    token_ids = N.input_token_ids(layout, None, mask_token_id=MASK)
    assert token_ids[:8] == (BOS, START, USER, 44, 45, END, START, ASSISTANT)
    assert token_ids[8:72] == (MASK,) * 64  # extent rows start masked; prompt rows keep their IDs
    with pytest.raises(N.LayoutError, match="view"):
        layout.visibility("prefill")


def test_generation_open_request_and_reference_answer_never_laid_out() -> None:
    plan = ConversationPlan(4, (user(text("hi")),))
    header = (END, START, ASSISTANT)
    open_request = N.ConversationTokens(
        plan, (turn((BOS, START, USER), (44, 45)),), {}, closing=header
    )
    layout = N.compile_generation([open_request], max_new_tokens=1, block_length=4)
    assert row_map(layout) == [
        *ids(0, 4, 0, 0, (BOS, START, USER, 44, 45)),
        *ids(0, 4, 1, 5, header),  # the generation header belongs to the next (answer) turn
        *extent(0, 4, 1, 8, 4, offset=0, block=0),
    ]
    with pytest.raises(N.LayoutError, match="open request"):
        N.compile_generation([N.ConversationTokens(plan, open_request.turns, {})], max_new_tokens=1)
    reference = N.compile_generation([plain(reply=(62, 63))], max_new_tokens=5)
    other = N.compile_generation([plain(reply=(70, 71, 72, 73))], max_new_tokens=5)
    assert row_map(reference) == row_map(other)  # a request never lays out its own answer
    base = N.compile_generation([rich()], max_new_tokens=5)
    later = N.compile_generation([rich(second=(64,))], max_new_tokens=5)
    assert row_map(later) == row_map(base)


# ----------------------------------------------------- structured tables


def test_structured_row_map_visibility_and_clean_context() -> None:
    layout = N.compile_structured([rich(readout_rows=2), plain(readout_rows=2)], pad_to=90)
    assert row_map(layout) == [
        *rich_turn_zero(0),
        *ids(0, 7, 1, 12, (START, ASSISTANT)),
        *queries(0, 7, 1, 14, 2),
        *rich_history(1),
        *queries(1, 7, 3, 56, 2),
        *ids(2, 3, 0, 0, (BOS, START, USER, 44, 45, END)),
        *ids(2, 3, 1, 6, (START, ASSISTANT)),
        *queries(2, 3, 1, 8, 2),
        *[PAD] * 6,
    ]
    assert layout.targets == () and layout.corruption_rows == ()
    v = blank(90)
    causal(v, 0, 16)
    causal(v, 16, 74)
    causal(v, 74, 84)
    assert torch.equal(layout.visibility(), v)
    rows = torch.randn(90, 8, generator=torch.Generator().manual_seed(0))
    context, index = N.clean_context(layout, rows)
    lengths = (16, 58, 10)
    valid = torch.zeros((3, 58), dtype=torch.bool)
    expected_index = torch.full((3, 58), -1)
    starts = (0, 16, 74)
    for b, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        valid[b, :length] = True
        expected_index[b, :length] = torch.arange(start, start + length)
    assert torch.equal(context.valid, valid)
    assert torch.equal(index, expected_index)
    for b, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        assert torch.equal(context.embeds[b, :length], rows[start : start + length])
        assert bool((context.embeds[b, length:] == 0).all())
        assert torch.equal(context.positions[b, :length], torch.arange(length))
        expected_visibility = blank(58)
        causal(expected_visibility, 0, length)
        assert torch.equal(context.visibility[b], expected_visibility)


def test_structured_reference_outcome_and_later_turns_never_laid_out() -> None:
    base = N.compile_structured([rich(readout_rows=3)])
    other = N.compile_structured([rich(first=(70,), second=(71, 72), readout_rows=3)])
    # The first task holds nothing of either answer, the second only answer 1 as history.
    assert row_map(base)[:17] == row_map(other)[:17]
    assert all(r.offset == -1 for r in base.rows)
    turns_seen = {r.turn for r in base.rows if r.task == 0}
    assert turns_seen == {0, 1}  # turn 1 holds only its header and the query rows


# --------------------------------------------------------------- refusals


def test_invalid_slot_ownership_and_inputs_are_refused() -> None:
    good = rich()
    keys = dict(good.slot_rows)
    foreign = {**keys, (8, 0, 0, "image-a"): 3}
    with pytest.raises(N.LayoutError, match="invalid slot ownership"):
        N.ConversationTokens(good.plan, good.turns, foreign)
    unknown = {**keys, (7, 0, 5, "image-z"): 1}
    with pytest.raises(N.LayoutError, match="invalid slot ownership"):
        N.ConversationTokens(good.plan, good.turns, unknown)
    missing = {k: v for k, v in keys.items() if k[3] != "ts"}
    with pytest.raises(N.LayoutError, match="missing"):
        N.ConversationTokens(good.plan, good.turns, missing)
    with pytest.raises(N.LayoutError, match=">= 1"):
        N.ConversationTokens(good.plan, good.turns, {**keys, (7, 0, 1, "ts"): 0})
    with pytest.raises(N.LayoutError, match="text segments"):
        N.ConversationTokens(good.plan, (good.turns[0], good.turns[0], *good.turns[2:]), keys)
    with pytest.raises(N.LayoutError, match="token turns"):
        N.ConversationTokens(good.plan, good.turns[:3], keys)
    with pytest.raises(N.LayoutError, match="appears twice"):
        N.compile_joint_sft([good, rich()])
    with pytest.raises(N.LayoutLimitError, match="pad_to"):
        N.compile_alignment([good], pad_to=10)
    with pytest.raises(N.LayoutError, match="nonempty"):
        N.TurnTokens((), ((),))
    with pytest.raises(N.LayoutError, match="token IDs"):
        N.TurnTokens((-1,), ())


def test_answers_without_conditioning_or_targets_are_refused() -> None:
    plan = ConversationPlan(2, (user(), answer()))
    bare = N.ConversationTokens(plan, (turn(()), turn((), (60,), end=(END,))), {})
    for compile_ in (N.compile_alignment, N.compile_joint_sft, N.compile_structured):
        with pytest.raises(N.LayoutError, match="no conditioning rows"):
            compile_([bare])
    with pytest.raises(N.LayoutError, match="no conditioning rows"):
        N.compile_generation([bare], max_new_tokens=4)
    lone = ConversationPlan(2, (answer(),))
    with pytest.raises(N.LayoutError, match="at least one prompt turn"):
        N.compile_joint_sft([N.ConversationTokens(lone, (turn((1,), (60,)),), {})])
    untargeted = N.ConversationTokens(
        ConversationPlan(2, (user(text("a")),)), (turn((1,), (40,)),), {}
    )
    with pytest.raises(N.LayoutError, match="no target turn"):
        N.compile_alignment([untargeted])
    with pytest.raises(N.LayoutError, match="no corruption"):
        N.draw_corruption(N.compile_structured([plain()]), seed=0)


def test_missing_modality_and_absent_records() -> None:
    from src.frontend.observation import ObservationRecord

    plan = ConversationPlan(
        6, (user(text("look"), slot(6, 0, 0, "photo")), answer())
    )  # an image, no time series

    def record(rows: int, valid: int, sample: int = 6) -> ObservationRecord:
        flags = torch.tensor([i < valid for i in range(rows)])
        return ObservationRecord(
            sample_id=sample,
            turn_id=0,
            slot=0,
            modality="image",
            instance_id="photo",
            role="user",
            values=torch.zeros(rows, WIDTH),
            valid=flags,
            projected_rows=torch.where(flags, torch.arange(rows), -1),
            provenance={},
        )

    assert N.slot_rows_from_records(plan, [record(4, 3)]) == {(6, 0, 0, "photo"): 3}
    with pytest.raises(ValueError):
        N.slot_rows_from_records(plan, [record(4, 0)])  # absent evidence never reaches a layout
    with pytest.raises(ValueError):
        N.slot_rows_from_records(plan, [record(4, 3, sample=9)])  # another sample's record
    with pytest.raises(ValueError):
        N.slot_rows_from_records(plan, [])
    tokens = (turn((BOS,), (40,)), turn((START,), (60,), end=(END,)))
    layout = N.compile_joint_sft(
        [
            N.ConversationTokens(plan, tokens, N.slot_rows_from_records(plan, [record(4, 3)])),
            plain(),
        ]
    )
    kinds = [(r.sample_id, r.kind, r.slot) for r in layout.rows if r.kind == N.OBSERVATION]
    assert kinds == [(6, N.OBSERVATION, 0)] * 3


# ---------------------------------------------------------------- closure


def warshall(v: torch.Tensor) -> torch.Tensor:
    """Transitive closure: ``q`` reaches ``k`` through any chain of allowed rows."""
    c = v.clone()
    for k in range(c.shape[0]):
        c |= c[:, k : k + 1] & c[k : k + 1, :]
    return c


def forbidden(layout: N.NemotronLayout, view: str | None = None) -> torch.Tensor:
    """Pairs that no row may reach, written from the rules and the row attributes."""
    rows = layout.rows
    bad = blank(len(rows))
    spans = {(s.sample_id, s.turn_id): s for task in layout.tasks for s in task.answers}
    block = layout.block_length
    for q, a in enumerate(rows):
        for k, b in enumerate(rows):
            if "padding" in (a.kind, b.kind) or a.task != b.task:
                bad[q, k] = True  # padding, and every other task (another sample or request)
            elif layout.mode == N.JOINT_SFT:
                if a.kind != "noisy":
                    bad[q, k] = b.kind == "noisy" or b.position > a.position
                elif b.kind == "noisy":
                    bad[q, k] = (b.turn, b.block) != (a.turn, a.block)
                else:  # its own clean copy, later clean blocks and later turns
                    assert block is not None
                    bad[q, k] = (
                        b.position >= spans[(a.sample_id, a.turn)].position + a.block * block
                    )
            elif layout.mode == N.GENERATION:
                if a.kind != "block":
                    bad[q, k] = b.kind == "block" or b.position > a.position
                elif b.kind == "block":
                    bad[q, k] = b.block > a.block or (view == N.COMMIT and b.offset > a.offset)
            elif layout.mode == N.STRUCTURED:
                bad[q, k] = b.position > a.position
    return bad


CLOSURE_CASES = {
    "joint_sft_32": (lambda: N.compile_joint_sft([rich(), plain(), edges()], block_length=32, pad_to=140), None),
    "joint_sft_4": (lambda: N.compile_joint_sft([rich(), edges()], block_length=4), None),
    "alignment": (lambda: N.compile_alignment([rich(), plain()], pad_to=120), None),
    "generation_refine": (lambda: N.compile_generation([plain(), rich()], max_new_tokens=33), N.REFINE),
    "generation_commit": (lambda: N.compile_generation([plain(), rich()], max_new_tokens=33), N.COMMIT),
    "generation_small_blocks": (lambda: N.compile_generation([edges()], max_new_tokens=9, block_length=4), None),
    "structured": (lambda: N.compile_structured([rich(readout_rows=2), plain(readout_rows=2)], pad_to=90), None),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CLOSURE_CASES))
def test_no_allowed_row_relays_a_forbidden_target(name: str) -> None:
    factory, view = CLOSURE_CASES[name]
    layout = factory()
    v = layout.visibility(view)
    closure = warshall(v)
    leaks = (closure & forbidden(layout, view)).nonzero().tolist()
    assert leaks == []
    # Depth adds no reach: every relayed row is already directly visible.
    assert torch.equal(closure, v)


# ------------------------------------------------------ packing invariance


def logical_keys(layout: N.NemotronLayout) -> list[tuple[object, ...] | None]:
    """Each physical row's identity, independent of where the pack puts it."""
    keys: list[tuple[object, ...] | None] = []
    for row in layout.rows:
        if row.kind == "padding":
            keys.append(None)
            continue
        request = layout.tasks[row.task].turn_id
        keys.append(
            (row.sample_id, request, row.kind, row.turn, row.position, row.slot, row.item_row,
             row.offset, row.token)
        )  # fmt: skip
    return keys


def fake_loss(key: tuple[object, ...]) -> float:
    """A fixed per-target value standing in for a token loss (depends on the key only)."""
    return 1.0 + (zlib.crc32(repr(key).encode()) % 997) / 997


def logical_view(layout: N.NemotronLayout, view: str | None = None) -> dict[str, object]:
    keys = logical_keys(layout)
    v = layout.visibility(view)
    real = [i for i, key in enumerate(keys) if key is not None]
    corruption = None
    if layout.mode in (N.ALIGNMENT, N.JOINT_SFT):
        corruption = N.draw_corruption(layout, seed=5)
    ids = N.input_token_ids(layout, corruption, mask_token_id=MASK)
    targets: dict[tuple[object, ...], float] = {}
    if corruption is not None:
        weights = N.loss_weights(layout, corruption)
        for target, weight in zip(layout.targets, weights, strict=True):
            key = (
                target.term,
                target.sample_id,
                target.turn_id,
                target.offset,
                target.token,
                keys[target.row],
            )
            assert key not in targets
            targets[key] = weight
    return {
        "rows": sorted(keys[i] for i in real),  # type: ignore[type-var]
        "edges": {(keys[q], keys[k]) for q, k in v.nonzero().tolist()},
        "inputs": {keys[i]: ids[i] for i in real},
        "targets": targets,
    }


def merged(views: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {"rows": [], "edges": set(), "inputs": {}, "targets": {}}
    for view in views:
        out["rows"] = sorted([*out["rows"], *view["rows"]])  # type: ignore[misc]
        out["edges"] = out["edges"] | view["edges"]  # type: ignore[operator]
        out["inputs"] = {**out["inputs"], **view["inputs"]}  # type: ignore[dict-item]
        out["targets"] = {**out["targets"], **view["targets"]}  # type: ignore[dict-item]
    return out


def weighted(view: dict[str, object]) -> dict[str, float]:
    sums: dict[str, list[float]] = {}
    for key, weight in view["targets"].items():  # type: ignore[attr-defined]
        sums.setdefault(key[0], []).append(weight * fake_loss(key))
    return {term: math.fsum(values) for term, values in sums.items()}


PACKERS = {
    "joint_sft": lambda convs, **kw: N.compile_joint_sft(convs, block_length=32, **kw),
    "alignment": lambda convs, **kw: N.compile_alignment(convs, **kw),
    "structured": lambda convs, **kw: N.compile_structured(convs, **kw),
}


@pytest.mark.parametrize("mode", sorted(PACKERS))
def test_packed_single_split_and_reordered_agree(mode: str) -> None:
    pack = PACKERS[mode]
    convs = [rich(readout_rows=2), plain(readout_rows=3), edges()]
    original = pack(convs, pad_to=260)
    reordered = pack([convs[2], convs[0], convs[1]])
    singles = [pack([c]) for c in convs]
    expected = merged([logical_view(single) for single in singles])
    assert logical_view(original) == expected
    assert logical_view(reordered) == expected
    assert merged([logical_view(part) for part, _ in original.split()]) == expected
    assert (
        weighted(logical_view(original)) == weighted(expected) == weighted(logical_view(reordered))
    )
    # Heterogeneous lengths: every task keeps its own extent and positions from 0.
    for task in original.tasks:
        assert min(r.position for r in original.rows[task.start : task.stop]) == 0


def test_generation_requests_agree_across_packings() -> None:
    convs = [rich(), plain(prompt=tuple(range(20, 60))), edges()]
    original = N.compile_generation(convs, max_new_tokens=40, block_length=8)
    reordered = N.compile_generation(
        [convs[1], convs[2], convs[0]], max_new_tokens=40, block_length=8
    )
    for view in (N.REFINE, N.COMMIT):
        singles = [N.compile_generation([c], max_new_tokens=40, block_length=8) for c in convs]
        expected = merged([logical_view(single, view) for single in singles])
        assert logical_view(original, view) == expected
        assert logical_view(reordered, view) == expected


def test_split_parts_equal_compiling_each_conversation_alone() -> None:
    convs = [rich(), plain(), edges()]
    pack = N.compile_joint_sft(convs, block_length=32, pad_to=200)
    parts = pack.split()
    assert [rows[0] for _, rows in parts] == [0, 96, 110]
    for (part, pack_rows), conversation in zip(parts, convs, strict=True):
        alone = N.compile_joint_sft([conversation], block_length=32)
        assert row_map(part) == row_map(alone)
        assert part.targets == alone.targets
        assert part.tasks == alone.tasks
        assert torch.equal(part.visibility(), alone.visibility())
        index = list(pack_rows)
        assert torch.equal(pack.visibility()[index][:, index], alone.visibility())


# ------------------------------------------------------------- corruption


def test_corruption_matches_m13_sampler_and_only_touches_answer_copies() -> None:
    from src.backends.nemotron_joint_sft import JointSftSequence, sample_corruption

    layout = N.compile_joint_sft([rich(), plain()], block_length=32)
    draws = N.draw_corruption(layout, seed=11, eps=0.25)
    assert draws == N.draw_corruption(layout, seed=11, eps=0.25)
    assert draws != N.draw_corruption(layout, seed=12, eps=0.25)
    for task in layout.tasks:
        for span in task.answers:
            record = draws[(span.sample_id, span.turn_id)]
            total = span.position + span.length
            sequence = JointSftSequence(
                clean_embeds=torch.zeros(total, 4),
                target_ids=torch.full((total,), 1),
                answer=torch.arange(total) >= span.position,
            )
            generator = torch.Generator().manual_seed(
                N.corruption_seed(11, span.sample_id, span.turn_id)
            )
            (oracle,) = sample_corruption([sequence], eps=0.25, generator=generator)
            assert record.t == float(oracle.t)
            assert record.masked == tuple(oracle.masked[span.position :].tolist())
            assert record.p == float(torch.tensor(record.t, dtype=torch.float32) * 0.75 + 0.25)
    ids = N.input_token_ids(layout, draws, mask_token_id=MASK)
    for i, row in enumerate(layout.rows):
        if row.kind == "noisy":
            masked = draws[(row.sample_id, row.turn)].masked[row.offset]
            assert ids[i] == (MASK if masked else row.token)
        elif row.kind == "text":
            assert ids[i] == row.token  # clean rows are never corrupted
        else:
            assert ids[i] == -1
    weights = N.loss_weights(layout, draws)
    for target, weight in zip(layout.targets, weights, strict=True):
        record = draws[(target.sample_id, target.turn_id)]
        if target.term == N.CAUSAL_TERM:
            assert weight == 1.0
        else:
            assert weight == (1.0 / record.p if record.masked[target.offset] else 0.0)
    for bad in (1.0, -0.1, True, "0.1"):
        with pytest.raises(N.LayoutError, match="eps"):
            N.draw_corruption(layout, seed=0, eps=bad)  # type: ignore[arg-type]
    with pytest.raises(N.LayoutError, match="no corruption for sample 3 turn 1"):
        N.input_token_ids(
            layout, {k: v for k, v in draws.items() if k != (3, 1)}, mask_token_id=MASK
        )
    swapped = {**draws, (3, 1): draws[(7, 3)]}  # three flags, but drawn for another answer
    with pytest.raises(N.LayoutError, match="names sample 7 turn 3"):
        N.loss_weights(layout, swapped)
    short = N.AnswerCorruption(3, 1, 0.5, 0.5, (True,))
    with pytest.raises(N.LayoutError, match="1 flags for 3 answer rows"):
        N.loss_weights(layout, {**draws, (3, 1): short})


# ---------------------------------------------------------------- extents


EXTENTS = [(0, 0, 0, 0), (1, 1, 32, 34), (31, 1, 32, 34), (32, 1, 32, 34), (33, 2, 64, 67),
           (63, 2, 64, 67), (64, 2, 64, 67), (65, 3, 96, 100)]  # fmt: skip


@pytest.mark.parametrize(("tokens", "blocks", "rows", "forwards"), EXTENTS)
@pytest.mark.parametrize("prompt_length", [1, 7, 40])
def test_generation_extents_and_one_over_refusals(
    tokens: int, blocks: int, rows: int, forwards: int, prompt_length: int
) -> None:
    assert N.generation_extent(tokens, 32) == N.GenerationExtent(tokens, 32, blocks, rows, forwards)
    layout = N.compile_generation(
        [plain(prompt=tuple(range(20, 20 + prompt_length)))], max_new_tokens=tokens
    )
    prompt = 3 + prompt_length + 1 + 2  # header, prompt text, end, answer header
    assert layout.tasks[0].prompt_rows == prompt
    assert layout.num_rows == prompt + rows
    assert [r.position for r in layout.rows] == list(range(prompt + rows))
    assert [(r.offset, r.block) for r in layout.rows[prompt:]] == [
        (j, j // 32) for j in range(rows)
    ]
    expected = {
        "samples": 1, "instances": 0, "prompt_rows": prompt, "logical_positions": prompt + rows,
        "physical_rows": prompt + rows, "projected_bytes": 0, "generation_blocks": blocks,
        "denoising_calls": forwards, "committed_tokens": tokens,
    }  # fmt: skip
    ceilings = {f"max_{name}": max(value, 1) for name, value in expected.items()}
    usage = N.check_limits(
        layout,
        LayoutLimitsV2(**ceilings),
        width=WIDTH,
        itemsize=4,
        max_mask_bytes=(prompt + rows) ** 2,
        max_position_embeddings=prompt + rows,
    )
    assert {name: getattr(usage, name) for name in expected} == expected
    for name, value in expected.items():
        if value < 2:
            continue  # a ceiling must be positive, so a one-over case needs a value of 2 or more
        tight = LayoutLimitsV2(**{**ceilings, f"max_{name}": value - 1})
        with pytest.raises(N.LayoutLimitError, match=f"{name} {value} > max_{name} {value - 1}"):
            N.check_limits(layout, tight, width=WIDTH, itemsize=4)
    with pytest.raises(N.LayoutLimitError, match="max_position_embeddings"):
        N.check_limits(layout, LayoutLimitsV2(**ceilings), width=WIDTH, itemsize=4,
                       max_position_embeddings=prompt + rows - 1)  # fmt: skip
    with pytest.raises(N.LayoutLimitError, match="max_mask_bytes"):
        N.check_limits(layout, LayoutLimitsV2(**ceilings), width=WIDTH, itemsize=4,
                       max_mask_bytes=(prompt + rows) ** 2 - 1)  # fmt: skip


def test_training_limits_count_observation_bytes_and_instances() -> None:
    layout = N.compile_joint_sft([rich(), plain(), edges()], block_length=32, pad_to=150)
    usage = N.layout_usage(layout, width=WIDTH, itemsize=4)
    # rich: 3 + 2 + 2 observation rows (3 slots); edges: 2 + 1 + 3 rows (3 slots).
    assert (usage.samples, usage.instances, usage.projected_bytes) == (3, 6, 13 * WIDTH * 4)
    assert (usage.prompt_rows, usage.logical_positions, usage.physical_rows) == (22, 59, 150)
    assert (usage.generation_blocks, usage.denoising_calls, usage.committed_tokens) == (0, 0, 0)
    assert usage.mask_bytes == 150 * 150
    with pytest.raises(N.LayoutLimitError, match="mask"):
        layout.visibility(max_bytes=150 * 150 - 1)
    with pytest.raises(N.LayoutError, match="block_length"):
        N.compile_joint_sft([plain()], block_length=0)
    with pytest.raises(N.LayoutError, match="max_new_tokens"):
        N.compile_generation([plain()], max_new_tokens=-1)


def test_import_is_lazy() -> None:
    code = (
        "import sys\n"
        "import src.layout.nemotron\n"
        "heavy = ('torch', 'transformers', 'numpy', 'scipy', 'src.backends')\n"
        "print(sorted(name for name in heavy if name in sys.modules))\n"
    )
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# ------------------------------------------------------- tiny model tests


@pytest.fixture(scope="module")
def model() -> Any:
    from tests.nemotron_tiny import released_code_or_skip, tiny_model

    return tiny_model(released_code_or_skip(), seed=0)


def slot_values(
    layout: N.NemotronLayout, seeds: dict[tuple[int, int], int] | None = None
) -> dict[tuple[int, int], torch.Tensor]:
    """Seeded projected rows per ``(sample, slot)``; ``seeds`` replaces a slot's draw."""
    counts: dict[tuple[int, int], int] = {}
    for row in layout.rows:
        if row.kind == "observation":
            key = (row.sample_id, row.slot)
            counts[key] = max(counts.get(key, 0), row.item_row + 1)
    values = {}
    for key, count in counts.items():
        seed = (seeds or {}).get(key, 1000 * key[0] + key[1])
        values[key] = torch.randn(count, WIDTH, generator=torch.Generator().manual_seed(seed))
    return values


def logits_of(
    model: Any, layout: N.NemotronLayout, x: torch.Tensor, **options: Any
) -> torch.Tensor:
    with torch.no_grad():
        return model.diffusion_head(N.encode_layout(model, layout, x, **options))


def rows_of(layout: N.NemotronLayout, predicate: Any) -> list[int]:
    return [i for i, r in enumerate(layout.rows) if r.kind != "padding" and predicate(r)]


def token_row(model: Any, token: int) -> torch.Tensor:
    with torch.no_grad():
        return model.encoder.embed_tokens(torch.tensor([token]))[0]


class Perturbations:
    """Runs one layout, then checks edits against its protected and changed rows."""

    def __init__(self, model: Any, layout: N.NemotronLayout, **inputs: Any) -> None:
        self.model, self.layout, self.inputs = model, layout, inputs
        self.x = self.rows()
        self.base = logits_of(model, layout, self.x)

    def rows(self, seeds: dict[tuple[int, int], int] | None = None) -> torch.Tensor:
        with torch.no_grad():
            return N.input_rows(
                self.layout,
                embed=self.model.encoder.embed_tokens,
                observations=slot_values(self.layout, seeds),
                mask_token_id=MASK,
                **self.inputs,
            )

    def check(self, x: torch.Tensor, protected: list[int], changed: list[int] | None) -> None:
        out = logits_of(self.model, self.layout, x)
        assert protected
        torch.testing.assert_close(out[protected], self.base[protected], rtol=RTOL, atol=ATOL)
        if changed is not None:  # the positive control: permitted evidence moves these logits
            assert changed
            assert float((out[changed] - self.base[changed]).abs().max()) > MOVED


def test_joint_sft_logits_ignore_forbidden_edits(model: Any) -> None:
    layout = N.compile_joint_sft([rich(), plain()], block_length=32, pad_to=120)
    run = Perturbations(model, layout, corruption=N.draw_corruption(layout, seed=3))
    sample7 = rows_of(layout, lambda r: r.sample_id == 7)
    sample3 = rows_of(layout, lambda r: r.sample_id == 3)
    answer1 = rows_of(layout, lambda r: r.kind == "noisy" and (r.sample_id, r.turn) == (7, 1))
    answer2 = rows_of(layout, lambda r: r.kind == "noisy" and (r.sample_id, r.turn) == (7, 3))
    block0 = [i for i in answer1 if layout.rows[i].block == 0]
    block1 = [i for i in answer1 if layout.rows[i].block == 1]

    def clean_before(position: int) -> list[int]:
        return rows_of(
            layout, lambda r: r.sample_id == 7 and r.kind != "noisy" and r.position < position
        )

    def clean_answer_row(offset: int) -> int:
        (row,) = rows_of(
            layout,
            lambda r: r.kind == "text" and (r.turn, r.offset) == (1, offset) and r.sample_id == 7,
        )
        return row

    # An unrelated sample: every row of sample 3 replaced.
    x = run.x.clone()
    x[sample3] = torch.randn(len(sample3), WIDTH, generator=torch.Generator().manual_seed(21))
    run.check(x, sample7, sample3)
    # A future observation: image B (turn 2) never reaches answer 1 or earlier rows.
    run.check(run.rows({(7, 2): 99}), [*clean_before(51), *answer1, *sample3], answer2)
    # The teacher-only clean value of the current target (offset 32, block 1); noisy inputs fixed.
    for offset in (32, 33):
        x = run.x.clone()
        x[clean_answer_row(offset)] = token_row(model, 90)
        run.check(x, [*clean_before(46), *answer1, *sample3], answer2)
    # Positive control: clean offset 5 is permitted evidence for block 1, not for block 0.
    x = run.x.clone()
    x[clean_answer_row(5)] = token_row(model, 90)
    run.check(x, [*clean_before(19), *block0, *sample3], block1)
    # Padded values.
    x = run.x.clone()
    x[110:] = 10 * torch.randn(10, WIDTH, generator=torch.Generator().manual_seed(22))
    run.check(x, [*sample7, *sample3], None)
    # Positive control: image A conditions both blocks of answer 1.
    run.check(run.rows({(7, 0): 77}), [*clean_before(5), *sample3], block0)
    run.check(run.rows({(7, 0): 77}), sample3, block1)


def test_alignment_and_structured_logits_ignore_future_evidence(model: Any) -> None:
    layout = N.compile_alignment([rich(), plain()])
    corruption = N.draw_corruption(layout, seed=2)
    run = Perturbations(model, layout, corruption=corruption)
    task = [rows_of(layout, lambda r, i=i: r.task == i) for i in range(3)]
    run.check(run.rows({(7, 2): 99}), [*task[0], *task[2]], task[1])
    masked = corruption[(7, 1)].masked
    hidden = [i for i in task[0] if layout.rows[i].offset >= 0 and masked[layout.rows[i].offset]]
    shown = [i for i in task[0] if layout.rows[i].offset >= 0 and not masked[layout.rows[i].offset]]
    assert hidden and shown  # this seed masks some answer rows and keeps others
    x = run.x.clone()
    x[shown[0]] = token_row(model, 90)  # bidirectional: an unmasked answer token is evidence
    run.check(x, [*task[1], *task[2]], hidden)

    structured = N.compile_structured([rich(readout_rows=2), plain(readout_rows=2)])
    queries = torch.randn(2, WIDTH, generator=torch.Generator().manual_seed(5))
    run = Perturbations(model, structured, queries=queries)
    task = [rows_of(structured, lambda r, i=i: r.task == i) for i in range(3)]
    readout = [[i for i in rows if structured.rows[i].kind == "query"] for rows in task]
    run.check(run.rows({(7, 2): 99}), [*task[0], *task[2]], readout[1])
    run.check(run.rows({(7, 0): 77}), task[2], readout[0])


def test_joint_sft_packing_keeps_logits_and_weighted_loss(model: Any) -> None:
    import torch.nn.functional as F

    convs = [rich(), plain(), edges()]

    def evaluate(
        layout: N.NemotronLayout, **options: Any
    ) -> tuple[dict[Any, torch.Tensor], dict[str, float]]:
        corruption = N.draw_corruption(layout, seed=8)
        run = Perturbations(model, layout, corruption=corruption)
        logits = logits_of(model, layout, run.x, **options)
        keys = logical_keys(layout)
        by_key = {key: logits[i] for i, key in enumerate(keys) if key is not None}
        sums: dict[str, float] = {}
        for target, weight in zip(layout.targets, N.loss_weights(layout, corruption), strict=True):
            loss = F.cross_entropy(logits[target.row][None].float(), torch.tensor([target.token]))
            sums[target.term] = sums.get(target.term, 0.0) + weight * float(loss)
        return by_key, sums

    packed = N.compile_joint_sft(convs, block_length=32, pad_to=150)
    reference, reference_sums = evaluate(packed)
    singles = [evaluate(N.compile_joint_sft([c], block_length=32)) for c in convs]
    single_keys = {key: value for by_key, _ in singles for key, value in by_key.items()}
    single_sums = {term: sum(s[term] for _, s in singles) for term in reference_sums}
    candidates = {
        "split": evaluate(packed, strategy=N.SPLIT_BY_TASK),
        "reordered": evaluate(N.compile_joint_sft([convs[2], convs[1], convs[0]], block_length=32)),
        "single": (single_keys, single_sums),
    }
    order = sorted(reference)
    for name, (by_key, sums) in candidates.items():
        assert sorted(by_key) == order, name
        torch.testing.assert_close(
            torch.stack([by_key[k] for k in order]), torch.stack([reference[k] for k in order]),
            rtol=RTOL, atol=ATOL, msg=name,
        )  # fmt: skip
        assert sums == pytest.approx(reference_sums, rel=RTOL, abs=ATOL), name


# ------------------------------------------------- M13 oracle (backward compatibility)


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from tests.nemotron_text_fixture import tiny_backend

    return tiny_backend(tmp_path_factory.mktemp("codec"))


def m13_case(
    name: str,
) -> tuple[Any, Any, N.ConversationTokens, dict[tuple[int, int], torch.Tensor]]:
    """An M13 conversation and the same conversation as plan, token runs and slot rows."""
    from src.backends.execution import Observation, Turn
    from tests.nemotron_text_fixture import expected_ids

    def ids_of(*pieces: str) -> tuple[int, ...]:
        return tuple(expected_ids(*pieces))

    image = torch.randn(3, WIDTH, generator=torch.Generator().manual_seed(1))
    series = torch.randn(2, WIDTH, generator=torch.Generator().manual_seed(2))
    first = ids_of("<s>", "<|im_start|>", "user\n")
    to_assistant = ids_of("<|im_end|>", "\n", "<|im_start|>", "assistant\n")
    question, reply = ids_of("what is this?"), ids_of("a cat.")
    if name == "single_turn":
        turns = (Turn("user", "what is this?"), Turn("assistant", "a cat.", True))
        where = 0
        plan_turns: tuple[TurnPlan, ...] = (
            user(slot(0, 0, 0, "image"), slot(0, 0, 1, "series"), text("what is this?")),
            answer("a cat."),
        )
        tokens = (turn(first, question), turn(to_assistant, reply, end=(END,)))
    else:
        turns = (
            Turn("user", "hi"),
            Turn("assistant", "yo"),
            Turn("user", "what is this?"),
            Turn("assistant", "a cat.", True),
        )
        where = 2
        plan_turns = (
            user(text("hi")),
            TurnPlan("assistant", (text("yo"),)),
            user(slot(0, 2, 0, "image"), slot(0, 2, 1, "series"), text("what is this?")),
            answer("a cat."),
        )
        to_user = ids_of("<|im_end|>", "\n", "<|im_start|>", "user\n")
        tokens = (
            turn(first, ids_of("hi")),
            turn(to_assistant, ids_of("yo")),
            turn(to_user, question),
            turn(to_assistant, reply, end=(END,)),
        )
    plan = ConversationPlan(0, plan_turns)
    image_key, series_key = (s.key for s in plan.slots)
    conversation = N.ConversationTokens(plan, tokens, {image_key: 3, series_key: 2})
    observations = (Observation(where, image, "image"), Observation(where, series, "series"))
    return turns, observations, conversation, {(0, 0): image, (0, 1): series}


M13_CASES = ["single_turn", "multi_turn"]


@pytest.mark.parametrize("name", M13_CASES)
def test_rows_positions_and_visibility_match_m13(backend: Any, name: str) -> None:
    from src.backends.nemotron_joint_sft import joint_visibility

    turns, observations, conversation, _ = m13_case(name)
    sequence = backend._layout(
        turns, observations, target=True, add_generation_prompt=False, label="o"
    )
    answer_rows = sequence.answer.nonzero().flatten()
    start, end = int(answer_rows[0]), int(answer_rows[-1]) + 1
    assert end == sequence.length

    def m13_ids(rows: Any) -> list[int]:
        return [r.token if r.kind == "text" else -100 for r in rows]

    alignment = N.compile_alignment([conversation])
    assert m13_ids(alignment.rows) == sequence.token_ids.tolist()
    assert [r.kind == "text" for r in alignment.rows] == sequence.is_token.tolist()
    assert [r.offset >= 0 for r in alignment.rows] == sequence.answer.tolist()
    assert list(alignment.positions) == list(range(sequence.length))
    assert bool(alignment.visibility().all())  # M13 runs the whole sequence bidirectionally
    for block in (3, 4, 32):
        joint = N.compile_joint_sft([conversation], block_length=block)
        assert m13_ids(joint.rows[:end]) == sequence.token_ids.tolist()
        assert [r.copy_of for r in joint.rows[end:]] == list(range(start, end))
        assert list(joint.positions) == [*range(end), *range(start, end)]
        oracle = joint_visibility(answer_start=start, answer_end=end, block_length=block)
        assert torch.equal(joint.visibility(), oracle)
    prompt = backend._layout(
        turns[:-1], observations, target=False, add_generation_prompt=True, label="p"
    )
    generation = N.compile_generation([conversation], max_new_tokens=4, block_length=4)
    assert m13_ids(r for r in generation.rows if r.kind != "block") == prompt.token_ids.tolist()
    opened = N.ConversationTokens(
        ConversationPlan(0, conversation.plan.turns[:-1]),
        conversation.turns[:-1],
        conversation.slot_rows,
        closing=conversation.turns[-1].header,
    )
    assert row_map(N.compile_generation([opened], max_new_tokens=4, block_length=4)) == row_map(
        generation
    )
    structured = N.compile_structured([replace(conversation, readout_rows=2)])
    assert m13_ids(r for r in structured.rows if r.kind != "query") == prompt.token_ids.tolist()


@pytest.mark.parametrize("name", M13_CASES)
def test_states_and_losses_match_m13(backend: Any, name: str) -> None:
    import torch.nn.functional as F
    from src.backends.nemotron_adapter import MaskDraw, NemotronPayload
    from src.backends.nemotron_joint_sft import (
        BlockCorruption,
        JointSftSequence,
        joint_sft_states,
        joint_sft_terms,
    )
    from src.backends.nemotron_modes import attention_mode
    from src.backends.nemotron_options import MASKED_ALIGNMENT

    model = backend.module
    turns, observations, conversation, values = m13_case(name)
    last = len(turns) - 1
    sequence = backend._layout(
        turns, observations, target=True, add_generation_prompt=False, label="o"
    )
    start, end = int(sequence.answer.nonzero()[0]), sequence.length
    embed = model.encoder.embed_tokens

    def full_mask(flags: tuple[bool, ...]) -> torch.Tensor:
        masked = torch.zeros(sequence.length, dtype=torch.bool)
        masked[start:end] = torch.tensor(flags)
        return masked

    def weighted_sums(
        layout: N.NemotronLayout, logits: torch.Tensor, corruption: Any
    ) -> dict[str, torch.Tensor]:
        sums: dict[str, torch.Tensor] = {}
        for target, weight in zip(layout.targets, N.loss_weights(layout, corruption), strict=True):
            if weight:
                loss = F.cross_entropy(
                    logits[target.row][None].float(), torch.tensor([target.token])
                )
                sums[target.term] = sums.get(target.term, torch.zeros(())) + weight * loss
        return sums

    with torch.no_grad():
        # Masked alignment: input rows, bidirectional states and the term.
        alignment = N.compile_alignment([conversation])
        corruption = N.draw_corruption(alignment, seed=0)
        record = corruption[(0, last)]
        assert 0 < sum(record.masked) < len(record.masked)  # seed 0 hides some rows, not all
        clean = {(0, last): N.AnswerCorruption(0, last, 0.5, 0.5, (False,) * (end - start))}
        x_clean = N.input_rows(
            alignment, embed=embed, observations=values, mask_token_id=MASK, corruption=clean
        )
        assert torch.equal(x_clean, backend._embed_sequence(sequence))
        x = N.input_rows(
            alignment, embed=embed, observations=values, mask_token_id=MASK, corruption=corruption
        )
        assert torch.equal(x, backend._embed_sequence(sequence, full_mask(record.masked)))
        with attention_mode(model, diffusion_lm=True):
            oracle = backend._encode(x, causal=False)
        mine = N.encode_layout(model, alignment, x)
        torch.testing.assert_close(mine, oracle, rtol=RTOL, atol=ATOL)
        draw = MaskDraw(
            t=torch.tensor(record.t, dtype=torch.float32),
            p=torch.tensor(record.p, dtype=torch.float32),
            masked=full_mask(record.masked),
        )
        term = backend._masked_alignment_term(
            NemotronPayload(MASKED_ALIGNMENT, (sequence,), (draw,))
        )
        assert term.name == N.ALIGNMENT_TERM  # the term name M13's trainer already reads
        sums = weighted_sums(alignment, model.diffusion_head(mine), corruption)
        torch.testing.assert_close(sums[N.ALIGNMENT_TERM], term.loss_sum, rtol=RTOL, atol=ATOL)
        assert (
            float(term.effective_weight) == N.term_counts(alignment, corruption)[N.ALIGNMENT_TERM]
        )

        # Joint SFT: the combined forward and both terms, at the model's block size.
        block = int(model.config.block_size)
        joint = N.compile_joint_sft([conversation], block_length=block)
        draws = N.draw_corruption(joint, seed=0)
        flags = draws[(0, last)].masked
        assert 0 < sum(flags) < len(flags)
        recorded = BlockCorruption(t=torch.tensor(draws[(0, last)].t), masked=full_mask(flags))
        compact = JointSftSequence(
            clean_embeds=backend._embed_sequence(sequence),
            target_ids=sequence.token_ids,
            answer=sequence.answer,
            positions=torch.arange(sequence.length),
        )
        states = joint_sft_states(model, compact, recorded, block_length=block, mask_token_id=MASK)
        xj = N.input_rows(
            joint, embed=embed, observations=values, mask_token_id=MASK, corruption=draws
        )
        mine = N.encode_layout(model, joint, xj)
        torch.testing.assert_close(mine[:end], states.clean_hidden, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(mine[end:], states.noisy_hidden, rtol=RTOL, atol=ATOL)
        causal, diffusion = joint_sft_terms(
            model, [compact], block_length=block, mask_token_id=MASK, corruption=[recorded]
        )
        assert (causal.name, diffusion.name) == (N.CAUSAL_TERM, N.DIFFUSION_TERM)
        sums = weighted_sums(joint, model.diffusion_head(mine), draws)
        torch.testing.assert_close(sums[N.CAUSAL_TERM], causal.loss_sum, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(sums[N.DIFFUSION_TERM], diffusion.loss_sum, rtol=RTOL, atol=ATOL)
        counts = N.term_counts(joint, draws)
        assert counts == {
            N.CAUSAL_TERM: int(causal.effective_weight),
            N.DIFFUSION_TERM: int(diffusion.effective_weight),
        }
        weights = N.loss_weights(joint, draws)
        causal_rows = [t.row + 1 for t in joint.targets if t.term == N.CAUSAL_TERM]
        assert causal_rows == causal.rows[:, 1].tolist()  # M13 records the supervised row
        scored = [joint.rows[t.row].copy_of for t, w in zip(joint.targets, weights, strict=True)
                  if t.term == N.DIFFUSION_TERM and w]  # fmt: skip
        assert scored == diffusion.rows[:, 1].tolist()

        # Structured prediction: M13's clean-context encoder over the same rows.
        structured = N.compile_structured([replace(conversation, readout_rows=2)])
        queries = torch.randn(2, WIDTH, generator=torch.Generator().manual_seed(5))
        xs = N.input_rows(
            structured, embed=embed, observations=values, mask_token_id=MASK, queries=queries
        )
        context, index = N.clean_context(structured, xs)
        oracle_states = backend.encode_context(context)
        mine = N.encode_layout(model, structured, xs)
        torch.testing.assert_close(oracle_states.hidden[0], mine[index[0]], rtol=RTOL, atol=ATOL)
