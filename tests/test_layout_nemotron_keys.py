"""S4b's optional sample keys: corruption fixed by logical sample and turn.

``draw_corruption(..., keys=...)`` seeds each answer from the batch seed, a
stable sample key and the turn, so the draw no longer depends on the integer
sample ID a pack assigned. Expected draws come from the documented rule in
``tests/nemotron_corruption_oracle.py`` (``hashlib`` and ``torch`` only). The
default (no keys) is S4b's sample-ID rule, covered by ``test_layout_nemotron``.
"""

from __future__ import annotations

import re

import pytest
from src.layout import nemotron as N
from src.layout.plan import ConversationPlan, ObservationSlot, TextSegment, TurnPlan
from tests import nemotron_corruption_oracle as keyed

pytestmark = pytest.mark.unit

BOS, START, END, USER, ASSISTANT = 1, 10, 11, 30, 31
EPS = 0.2


def _chat(sample, *, prompt=(44, 45), replies=((62, 63, 64),), rows=2):
    """A user turn with one observation slot, then alternating answers and user turns."""
    turns = [
        TurnPlan("user", (TextSegment("see"), ObservationSlot(sample, 0, 0, f"image-{sample}")))
    ]
    tokens = [N.TurnTokens((BOS, START, USER), (prompt,), (END,))]
    for index, reply in enumerate(replies):
        if index:
            turns.append(TurnPlan("user", (TextSegment("more"),)))
            tokens.append(N.TurnTokens((START, USER), ((46,),), (END,)))
        turns.append(TurnPlan("assistant", (TextSegment("reply"),), target=True))
        tokens.append(N.TurnTokens((START, ASSISTANT), (reply,), (END,)))
    return N.ConversationTokens(
        ConversationPlan(sample, tuple(turns)),
        tuple(tokens),
        {(sample, 0, 0, f"image-{sample}"): rows},
    )


def _first(sample):
    """Two target answers (turns 1 and 3)."""
    return _chat(sample, replies=((62, 63, 64, 65, 66, 67), (68, 69, 70)))


def _second(sample):
    return _chat(sample, prompt=(47,), replies=((71, 72, 73, 74, 75),), rows=3)


COMPILERS = {
    "alignment": lambda conversations: N.compile_alignment(conversations),
    "joint_split": lambda conversations: N.compile_joint_sft(
        conversations, block_length=4, strategy=N.SPLIT_BY_TASK
    ),
    "joint_packed": lambda conversations: N.compile_joint_sft(
        conversations, block_length=4, strategy=N.PACKED_MASK
    ),
}


def _by_key(layout, corruption, keys):
    return {
        (keys[sample], turn): (record.t, record.p, record.masked)
        for (sample, turn), record in corruption.items()
    }


def _expected(seed, names, layout, keys):
    found = {}
    for task in layout.tasks:
        for span in task.answers:
            key = keys[span.sample_id]
            draw = keyed.answer_draw(seed, key, span.turn_id, span.length, EPS)
            found[(key, span.turn_id)] = (float(draw.t), float(draw.p), tuple(draw.chosen.tolist()))
    assert {key for key, _ in found} == set(names)
    return found


@pytest.mark.parametrize("compiler", sorted(COMPILERS))
def test_keyed_draws_follow_the_documented_rule(compiler):
    layout = COMPILERS[compiler]([_first(0), _second(1)])
    keys = {0: "first", 1: "second"}
    corruption = N.draw_corruption(layout, seed=12345, eps=EPS, keys=keys)
    assert sorted(corruption) == [(0, 1), (0, 3), (1, 1)]
    want = _expected(12345, ["first", "second"], layout, keys)
    assert _by_key(layout, corruption, keys) == want
    # The keyed seed is S4b's documented function of the batch seed, key and turn.
    assert N.keyed_corruption_seed(12345, "first", 3) == keyed.answer_seed(12345, "first", 3)


@pytest.mark.parametrize("compiler", sorted(COMPILERS))
def test_packed_split_single_reordered_and_renumbered_agree(compiler):
    build = COMPILERS[compiler]
    first, second = _first, _second
    seed = 777
    views = []
    for conversations, keys in (
        ([first(0), second(1)], {0: "first", 1: "second"}),
        ([second(0), first(1)], {0: "second", 1: "first"}),
        ([first(5), second(9)], {5: "first", 9: "second"}),
    ):
        layout = build(conversations)
        views.append(
            _by_key(layout, N.draw_corruption(layout, seed=seed, eps=EPS, keys=keys), keys)
        )
    singles = {}
    for make, key in ((first, "first"), (second, "second")):
        layout = build([make(3)])
        singles.update(
            _by_key(layout, N.draw_corruption(layout, seed=seed, eps=EPS, keys={3: key}), {3: key})
        )
    assert views[0] == views[1] == views[2] == singles
    # Packed and split joint SFT layouts of the same pack draw the same flags.
    packed = COMPILERS["joint_packed"]([first(0), second(1)])
    split = COMPILERS["joint_split"]([first(0), second(1)])
    keys = {0: "first", 1: "second"}
    assert N.draw_corruption(packed, seed=seed, eps=EPS, keys=keys) == N.draw_corruption(
        split, seed=seed, eps=EPS, keys=keys
    )


def test_keys_change_the_draw_and_the_default_is_unchanged():
    layout = N.compile_alignment([_first(0), _second(1)])
    default = N.draw_corruption(layout, seed=4, eps=EPS)
    assert N.draw_corruption(layout, seed=4, eps=EPS, keys=None) == default
    named = N.draw_corruption(layout, seed=4, eps=EPS, keys={0: "first", 1: "second"})
    renamed = N.draw_corruption(layout, seed=4, eps=EPS, keys={0: "other", 1: "second"})
    assert named != default
    assert named[(0, 1)] != renamed[(0, 1)] and named[(0, 3)] != renamed[(0, 3)]
    assert named[(1, 1)] == renamed[(1, 1)]
    # Another batch seed changes every draw (positive control).
    reseeded = N.draw_corruption(layout, seed=5, eps=EPS, keys={0: "first", 1: "second"})
    assert all(named[name] != reseeded[name] for name in named)
    # Keyed draws only ever cover answer rows.
    for task in layout.tasks:
        for span in task.answers:
            assert len(named[(span.sample_id, span.turn_id)].masked) == span.length


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["first", "second"], "keys must map sample IDs to stable sample keys"),
        ({0: "first"}, "keys must name exactly the layout's samples [0, 1]; got [0]"),
        (
            {0: "first", 1: "second", 2: "third"},
            "keys must name exactly the layout's samples [0, 1]; got [0, 1, 2]",
        ),
        ({0: "first", 1: ""}, "a sample key must be a nonempty string; got ''"),
        ({0: "first", 1: 1}, "a sample key must be a nonempty string; got 1"),
        ({0: "same", 1: "same"}, "two samples share one key"),
    ],
)
def test_bad_keys_are_refused(keys, message):
    layout = N.compile_alignment([_first(0), _second(1)])
    with pytest.raises(N.LayoutError, match=f"^{re.escape(message)}$"):
        N.draw_corruption(layout, seed=4, eps=EPS, keys=keys)


def test_keyed_seed_arguments_are_checked():
    with pytest.raises(N.LayoutError, match="seed"):
        N.keyed_corruption_seed(-1, "key", 0)
    with pytest.raises(N.LayoutError, match="turn_id"):
        N.keyed_corruption_seed(0, "key", -1)
    for key in ("", 3, None):
        with pytest.raises(N.LayoutError, match="^a sample key must be a nonempty string"):
            N.keyed_corruption_seed(0, key, 0)
