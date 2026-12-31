# ruff: noqa: F811
"""M15 gate (PR 15): conversation compilers, layout limits, decoder conditions, splits and replay.

Each test drives the real pieces: the Nemotron layout compilers
(``src/layout/nemotron.py``), the v2 limit preflights (``src/layout/limits.py``), the
adapter-wired Nemotron backend and U2 backend, the structured condition path
(``src/decoders/condition_builder.py`` through ``UnifiedTransformer``), the split manifest
and the replay trace. Nothing is downloaded. Expected values are hand-written tables,
independent closure loops and naive recomputation, never values taken from the code
under test. Fixture coverage, named plainly:

* the Nemotron layout and limit tests need no model; the logit tests use the released
  architecture at width 64 (``nemotron_tiny``) and run only when the pinned code folder is
  set (otherwise BLOCKED, or a failure under ``PRISM_REQUIRE_NEMOTRON_NATIVE=1``);
* the adapter tests use the fake-model Nemotron backend of ``test_nemotron_layout_wiring``
  and the toy U2 backend of ``test_u2_backend_adapter`` (real adapter, synthetic tokenizer);
* the structured tests use the plumbing backend of ``test_backend_dispatch`` with a causal
  mixing ``encode_context``.

Known behavior reported by the gate, not changed here: U2's ``compile`` and
``compile_text_batch`` draw corruption from one stream in batch order, so U2's corruption
is keyed by batch position, not by logical sample and turn (v1 behavior, kept).
"""

from __future__ import annotations

import collections
import dataclasses
import math

import pytest
import torch
from src.backends.execution import Example, Observation, Turn
from src.decoders.condition_builder import (
    ConditionLeakError,
    conditions_equal,
)
from src.layout import limits as L
from src.layout import nemotron as N
from src.layout.plan import LayoutLimitsV2
from tests.test_backend_dispatch import (  # noqa: F401  (fixtures)
    FACTORY_BACKENDS,
    _config,
    _offline_environment,
    _PlumbingBackend,
    install,
)

import test_layout_nemotron as T
import test_nemotron_layout_wiring as W
import test_split_manifest as S
import test_u2_backend_adapter as U
from test_diffusion_batch_v2 import observation as v2_observation
from test_model_structured_condition import (  # noqa: F401  (fixtures and builders)
    TASKS,
    WIDTH,
    _alm_record,
    _build,
    _causal_encode,
    _decoder_conditions,
    _expected_condition,
    _inputs,
    _layout,
    _run,
)
from test_replay_trace import (
    PAIR_STREAMS,
    SINGLE,
    SINGLE_STREAMS,
    consume,
    kinds,
    pair,
    planned_steps,
    play,
)
from test_replay_trace import preflight_items as _preflight_items  # noqa: F401
from test_u2_native_contract import (
    CONTRACT,
    multi_turn_sample,
    text_pack,
    two_block_sample,
)

from src.backends import u2_adapter  # noqa: F401  isort:skip
from src.data import replay_trace as rt  # isort:skip
from src.data import split_manifest as sm  # isort:skip
from src.data.diffusion_batch import DenoiseSample, TextTurn  # isort:skip
from src.data.diffusion_batch_v2 import compile_observation_batch  # isort:skip
from src.backends.u2_native import prepare_native_batch  # noqa: F401  isort:skip

pytestmark = pytest.mark.unit

MASK = T.MASK
RTOL, ATOL = 1e-5, 1e-6


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def _causal_backend(monkeypatch):
    monkeypatch.setattr(_PlumbingBackend, "encode_context", _causal_encode)


@pytest.fixture(scope="module")
def tiny():
    from tests.nemotron_tiny import released_code_or_skip, tiny_model

    return tiny_model(released_code_or_skip(), seed=0)


# =============================================================================
# Item 1: hand-authored row maps and visibility, both models
# =============================================================================


def _count_rows(layout):
    return collections.Counter((r.task, r.kind, r.turn, r.block) for r in layout.rows)


def test_nemotron_joint_sft_pack_matches_the_hand_written_row_map():
    """Conversation 7 (text, image A, text, series, 34-row answer, image B, answer) + text-only 3."""
    layout = N.compile_joint_sft([T.rich(), T.plain()], block_length=32)
    # (task, kind, turn, block): count. Turn 0 is 7 text and 5 observation rows (3 + 2); the
    # first answer is 2 header + 34 answer rows (33 tokens + end), which crosses the 32-row
    # block boundary (32 + 2 noisy rows); turn 2 is 4 text + 2 image rows; the last answer
    # is 2 header + 3 rows.
    expected = {
        (0, "text", 0, -1): 7, (0, "observation", 0, -1): 5,
        (0, "text", 1, -1): 2, (0, "text", 1, 0): 32, (0, "text", 1, 1): 2,
        (0, "text", 2, -1): 4, (0, "observation", 2, -1): 2,
        (0, "text", 3, -1): 2, (0, "text", 3, 0): 3,
        (0, "noisy", 1, 0): 32, (0, "noisy", 1, 1): 2, (0, "noisy", 3, 0): 3,
        (1, "text", 0, -1): 6, (1, "text", 1, -1): 2, (1, "text", 1, 0): 3, (1, "noisy", 1, 0): 3,
    }  # fmt: skip
    assert dict(_count_rows(layout)) == expected
    assert [(t.start, t.stop) for t in layout.tasks] == [(0, 96), (96, 110)]
    # Positions restart at 0 per conversation; a noisy copy repeats its clean row's position.
    first = layout.rows[0:96]
    assert [r.position for r in first[:59]] == list(range(59))
    assert [r.position for r in layout.rows[96:107]] == list(range(11))
    for row in layout.rows:
        if row.kind == "noisy":
            clean = layout.rows[row.copy_of]
            assert (clean.kind, clean.token, clean.position) == ("text", row.token, row.position)
            assert clean.sample_id == row.sample_id and clean.turn == row.turn
    # The 34-row answer: offsets 0..33, block 0 holds offsets 0..31 and block 1 the last two.
    noisy = [r for r in layout.rows if r.kind == "noisy" and (r.sample_id, r.turn) == (7, 1)]
    assert [(r.offset, r.block) for r in noisy] == [(j, j // 32) for j in range(34)]
    assert noisy[-1].token == T.END


def test_nemotron_joint_sft_visibility_rows_match_hand_written_index_sets():
    layout = N.compile_joint_sft([T.rich(), T.plain()], block_length=32)
    v = layout.visibility()

    def seen(row):
        return v[row].nonzero().flatten().tolist()

    # Clean rows are causal inside their own conversation.
    assert seen(0) == [0]
    assert seen(20) == list(range(21))
    assert seen(58) == list(range(59))
    # Noisy block 0 of answer 1 (rows 59-90, position 14): the 14 earlier clean rows and its own
    # block, bidirectionally; never its own clean copy (rows 14-45) or the later turns.
    assert seen(59) == [*range(14), *range(59, 91)]
    assert seen(75) == seen(59)
    # Noisy block 1 (rows 91-92, offsets 32-33): clean rows before the block (0-45), its block.
    assert seen(91) == [*range(46), 91, 92]
    assert seen(92) == seen(91)
    # The last answer (rows 93-95, position 56) sees all earlier clean rows and its own block.
    assert seen(94) == [*range(56), 93, 94, 95]
    # The text-only conversation sees nothing of conversation 7 (rows 96-109).
    assert seen(96) == [96]
    assert seen(107) == [*range(96, 104), 107, 108, 109]
    assert seen(103) == list(range(96, 104))


def test_nemotron_alignment_generation_and_structured_row_maps():
    align = N.compile_alignment([T.rich(), T.plain()])
    assert [(t.start, t.stop, t.turn_id, t.prompt_rows) for t in align.tasks] == [
        (0, 48, 1, 14),
        (48, 107, 3, 56),
        (107, 118, 1, 8),
    ]
    assert dict(_count_rows(align)) == {
        (0, "text", 0, -1): 7, (0, "observation", 0, -1): 5, (0, "text", 1, -1): 36,
        (1, "text", 0, -1): 7, (1, "observation", 0, -1): 5, (1, "text", 1, -1): 36,
        (1, "text", 2, -1): 4, (1, "observation", 2, -1): 2, (1, "text", 3, -1): 5,
        (2, "text", 0, -1): 6, (2, "text", 1, -1): 5,
    }  # fmt: skip
    gen = N.compile_generation([T.rich(), T.plain()], max_new_tokens=33)
    # 33 tokens at block size 32 reserve two whole blocks (64 rows) per request.
    assert [(t.start, t.stop, t.turn_id, t.prompt_rows) for t in gen.tasks] == [
        (0, 78, 1, 14),
        (78, 198, 3, 56),
        (198, 270, 1, 8),
    ]
    counts = _count_rows(gen)
    assert [counts[(i, "block", t, b)] for i, t in ((0, 1), (1, 3), (2, 1)) for b in (0, 1)] == [
        32
    ] * 6
    struct = N.compile_structured([T.rich(readout_rows=2), T.plain(readout_rows=2)])
    assert [(t.start, t.stop, t.prompt_rows) for t in struct.tasks] == [
        (0, 16, 16),
        (16, 74, 58),
        (74, 84, 10),
    ]
    queries = [(r.task, r.turn, r.item_row) for r in struct.rows if r.kind == "query"]
    assert queries == [(0, 1, 0), (0, 1, 1), (1, 3, 0), (1, 3, 1), (2, 1, 0), (2, 1, 1)]


def test_repeated_adjacent_slots_and_evidence_at_both_ends():
    layout = N.compile_joint_sft([T.edges()], block_length=32)
    obs = [(r.position, r.slot, r.item_row) for r in layout.rows if r.kind == "observation"]
    # slot 0 (2 rows) at the very first rows; then text; then two adjacent slots (1 and 3 rows).
    assert obs == [(0, 0, 0), (1, 0, 1), (3, 1, 0), (4, 2, 0), (5, 2, 1), (6, 2, 2)]
    text = [(r.position, r.token) for r in layout.rows if r.kind == "text" and r.turn == 0]
    assert text == [(2, 40)]
    v = layout.visibility()
    # The first observation row is visible to every later row of the sample, itself first.
    assert v[0].nonzero().flatten().tolist() == [0]
    assert bool(v[:, 0][: layout.rows[-1].position + 1].all())


def test_invalid_slot_ownership_is_refused_by_every_compiler():
    good = T.rich()
    keys = dict(good.slot_rows)
    for bad in (
        {**keys, (8, 0, 0, "image-a"): 3},  # another sample's slot
        {**keys, (7, 0, 5, "image-z"): 1},  # a slot the plan does not own
    ):
        with pytest.raises(N.LayoutError, match="invalid slot ownership"):
            N.ConversationTokens(good.plan, good.turns, bad)
    with pytest.raises(N.LayoutError, match="missing"):
        N.ConversationTokens(good.plan, good.turns, {k: v for k, v in keys.items() if k[3] != "ts"})
    with pytest.raises(N.LayoutError, match=">= 1"):
        N.ConversationTokens(good.plan, good.turns, {**keys, (7, 0, 1, "ts"): 0})
    with pytest.raises(N.LayoutError, match="appears twice"):
        N.compile_alignment([good, T.rich()])
    for compile_ in (N.compile_joint_sft, N.compile_alignment, N.compile_structured):
        with pytest.raises(N.LayoutError):
            compile_([])


def test_missing_modality_conversation_packs_with_evidence_conversations():
    """A text-only conversation next to image conversations: no observation row, no leak."""
    layout = N.compile_joint_sft([T.plain(3), T.rich(7), T.edges(5)], block_length=32)
    by_sample = collections.defaultdict(set)
    for r in layout.rows:
        by_sample[r.sample_id].add(r.kind)
    assert "observation" not in by_sample[3]
    assert by_sample[7] >= {"observation", "noisy", "text"}
    assert by_sample[5] >= {"observation", "noisy", "text"}
    assert by_sample[3] == {"text", "noisy"}


# =============================================================================
# Item 2: corruption by logical sample and turn; packed, batched, reordered
# =============================================================================

CONVS = [T.rich(readout_rows=2), T.plain(readout_rows=3), T.edges()]
PACKERS = {
    "joint_sft": lambda convs, **kw: N.compile_joint_sft(convs, block_length=32, **kw),
    "alignment": lambda convs, **kw: N.compile_alignment(convs, **kw),
    "structured": lambda convs, **kw: N.compile_structured(convs, **kw),
}


@pytest.mark.parametrize("mode", sorted(PACKERS))
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_packed_single_split_and_reordered_agree_after_undoing_the_permutation(mode, order):
    pack = PACKERS[mode]
    original = pack(CONVS, pad_to=260)
    permuted = pack([CONVS[i] for i in order])
    singles = [pack([c]) for c in CONVS]
    want = T.merged([T.logical_view(s) for s in singles])
    for layout in (original, permuted):
        view = T.logical_view(layout)
        assert view["rows"] == want["rows"]  # positions, rows
        assert view["edges"] == want["edges"]  # allowed edges
        assert view["inputs"] == want["inputs"]  # corrupted inputs
        assert view["targets"] == want["targets"]  # target maps and loss weights
        assert T.weighted(view) == T.weighted(want)
    parts = T.merged([T.logical_view(part) for part, _ in original.split()])
    assert parts == want
    # The split restores the original pack order exactly.
    assert [sorted(rows)[0] for _, rows in original.split()] == [
        t.start for t in original.tasks
    ] or mode != "joint_sft"


def test_corruption_is_a_function_of_seed_sample_and_turn_only():
    a = N.compile_joint_sft(CONVS, block_length=32)
    b = N.compile_joint_sft([CONVS[2], CONVS[0], CONVS[1]], block_length=32, pad_to=300)
    c = N.compile_alignment([CONVS[1], CONVS[0]])
    draws = [N.draw_corruption(layout, seed=21) for layout in (a, b, c)]
    for key in draws[0]:
        assert draws[0][key] == draws[1][key]
    for key in draws[2]:
        assert draws[2][key] == draws[0][key]  # alignment and joint SFT share the keyed rule
    other = N.draw_corruption(a, seed=22)
    assert any(other[k] != draws[0][k] for k in other)
    # Another sample ID with the same text draws another mask (keyed by sample, not by content).
    renamed = N.draw_corruption(N.compile_joint_sft([T.plain(sample=9)], block_length=32), seed=21)
    assert renamed[(9, 1)] != draws[0][(3, 1)]
    # Teacher-forced values never enter the draw: the masked flags depend on length only.
    assert len(draws[0][(7, 1)].masked) == 34 and len(draws[0][(3, 1)].masked) == 3


def test_split_by_conversation_restores_order_with_exact_loss_weights():
    layout = N.compile_joint_sft(CONVS, block_length=32, pad_to=300)
    draws = N.draw_corruption(layout, seed=4)
    weights = N.loss_weights(layout, draws)
    whole = collections.defaultdict(list)
    for target, weight in zip(layout.targets, weights, strict=True):
        whole[(target.term, target.sample_id, target.turn_id)].append(weight)
    split_weights = collections.defaultdict(list)
    for part, _ in layout.split():
        part_draws = N.draw_corruption(part, seed=4)
        for target, weight in zip(part.targets, N.loss_weights(part, part_draws), strict=True):
            split_weights[(target.term, target.sample_id, target.turn_id)].append(weight)
    assert dict(split_weights) == dict(whole)
    # Part order matches pack order, and the efficiency report is non-empty.
    parts = layout.split()
    for part, rows in parts:
        for row in part.rows:
            if row.kind == "noisy":
                clean = part.rows[row.copy_of]
                assert (clean.kind, clean.token, clean.position) == (
                    "text",
                    row.token,
                    row.position,
                )
                assert layout.rows[rows[row.copy_of]].token == row.token
    assert [rows[0] for _, rows in parts] == [t.start for t in layout.tasks]
    report = layout.efficiency()
    assert isinstance(report, dict) and report
    assert {sample for part, _ in parts for sample in part.sample_ids} == {7, 3, 5}


def test_generation_requests_agree_across_packings_and_reordering():
    convs = [T.rich(), T.plain(prompt=tuple(range(20, 60))), T.edges()]
    original = N.compile_generation(convs, max_new_tokens=40, block_length=8)
    reordered = N.compile_generation(
        [convs[2], convs[0], convs[1]], max_new_tokens=40, block_length=8
    )
    for view in (N.REFINE, N.COMMIT):
        want = T.merged(
            [
                T.logical_view(N.compile_generation([c], max_new_tokens=40, block_length=8), view)
                for c in convs
            ]
        )
        assert T.logical_view(original, view) == want
        assert T.logical_view(reordered, view) == want


# =============================================================================
# Item 2 (continued): transitive visibility with independent closures
# =============================================================================

CLOSURES = {
    "joint_sft": (lambda: N.compile_joint_sft([T.plain(), T.rich(), T.edges()], block_length=32, pad_to=170), None),
    "joint_sft_small_blocks": (lambda: N.compile_joint_sft([T.rich(), T.edges()], block_length=4), None),
    "alignment": (lambda: N.compile_alignment([T.rich(), T.plain()], pad_to=130), None),
    "generation_refine": (lambda: N.compile_generation([T.rich(), T.plain()], max_new_tokens=33, block_length=8), N.REFINE),
    "generation_commit": (lambda: N.compile_generation([T.rich(), T.plain()], max_new_tokens=33, block_length=8), N.COMMIT),
    "structured": (lambda: N.compile_structured([T.rich(readout_rows=2), T.plain(readout_rows=2)], pad_to=90), None),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CLOSURES))
def test_no_allowed_row_relays_a_forbidden_target(name):
    factory, view = CLOSURES[name]
    layout = factory()
    v = layout.visibility(view)
    closure = T.warshall(v)
    assert (closure & T.forbidden(layout, view)).nonzero().tolist() == []
    assert torch.equal(closure, v)  # depth adds no reach: every relayed row is already visible
    # Padding has no incoming or outgoing edge; no row sees another task.
    for i, row in enumerate(layout.rows):
        if row.kind == "padding":
            assert not bool(v[i].any()) and not bool(v[:, i].any())
        else:
            same = torch.tensor([r.task == row.task and r.kind != "padding" for r in layout.rows])
            assert not bool((v[i] & ~same).any())


def test_alignment_answer_rows_are_visible_by_design_and_the_loss_masks_are_not_attention():
    layout = N.compile_alignment([T.rich(), T.plain()])
    v = layout.visibility()
    draws = N.draw_corruption(layout, seed=2)
    task0 = [i for i, r in enumerate(layout.rows) if r.task == 0]
    answer = [i for i in task0 if layout.rows[i].offset >= 0]
    # The released objective lets unmasked answer tokens be seen by every answer row.
    assert bool(v[answer][:, answer].all())
    masked = draws[(7, 1)].masked
    assert any(masked) and not all(masked)
    # The corruption flags and loss weights differ from rows' attention: all answer rows attend,
    # but only the masked rows carry loss weight.
    weights = N.loss_weights(layout, draws)
    task0_targets = [
        (t, w) for t, w in zip(layout.targets, weights, strict=True) if t.sample_id == 7 and t.turn_id == 1
    ]  # fmt: skip
    assert {w > 0 for _, w in task0_targets} == {True, False}
    # Later turns of the same conversation and other conversations stay unseen.
    outside = [i for i in range(layout.num_rows) if layout.rows[i].task != 0]
    assert not bool(v[answer][:, outside].any())


# =============================================================================
# Item 2/6: model logits (the released architecture at width 64)
# =============================================================================


def _packing_state(tiny, layout, **options):
    """Logits per logical row and weighted per-term loss sums for one layout."""
    import torch.nn.functional as F

    corruption = N.draw_corruption(layout, seed=8) if layout.mode != N.STRUCTURED else None
    inputs = {"corruption": corruption} if corruption is not None else {"queries": _QUERIES}
    run = T.Perturbations(tiny, layout, **inputs)
    logits = T.logits_of(tiny, layout, run.x, **options)
    keys = T.logical_keys(layout)
    by_key = {key: logits[i] for i, key in enumerate(keys) if key is not None}
    sums: dict[str, float] = {}
    if corruption is not None:
        for target, weight in zip(layout.targets, N.loss_weights(layout, corruption), strict=True):
            loss = F.cross_entropy(logits[target.row][None].float(), torch.tensor([target.token]))
            sums[target.term] = sums.get(target.term, 0.0) + weight * float(loss)
    return by_key, sums


_QUERIES = torch.randn(3, T.WIDTH, generator=torch.Generator().manual_seed(5))


@pytest.mark.parametrize("mode", ["joint_sft", "alignment", "structured"])
def test_model_logits_and_weighted_loss_match_across_packing_batching_and_order(tiny, mode):
    pack = PACKERS[mode]
    convs = [T.rich(readout_rows=3), T.plain(readout_rows=3), T.edges()]
    if mode == "structured":
        convs = [T.rich(readout_rows=3), T.plain(readout_rows=3)]
    ref, ref_sums = _packing_state(tiny, pack(convs, pad_to=300))
    singles = [_packing_state(tiny, pack([c])) for c in convs]
    candidates = {
        "single": (
            {k: v for by_key, _ in singles for k, v in by_key.items()},
            {t: sum(s.get(t, 0.0) for _, s in singles) for t in ref_sums},
        ),
        "reordered": _packing_state(tiny, pack(list(reversed(convs)))),
    }
    if mode == "joint_sft":
        candidates["split"] = _packing_state(
            tiny, pack(convs, pad_to=300), strategy=N.SPLIT_BY_TASK
        )
    order = sorted(ref)
    for name, (by_key, sums) in candidates.items():
        assert sorted(by_key) == order, name
        torch.testing.assert_close(
            torch.stack([by_key[k] for k in order]),
            torch.stack([ref[k] for k in order]),
            rtol=RTOL,
            atol=ATOL,
            msg=name,
        )
        assert sums == pytest.approx(ref_sums, rel=RTOL, abs=ATOL), name


def test_protected_joint_sft_logits_stay_fixed_after_many_layers_and_permitted_evidence_moves_them(
    tiny,
):
    assert len(tiny.encoder.layers) >= 2
    layout = N.compile_joint_sft([T.plain(), T.rich(), T.edges()], block_length=32, pad_to=170)
    run = T.Perturbations(tiny, layout, corruption=N.draw_corruption(layout, seed=6))
    rows7 = T.rows_of(layout, lambda r: r.sample_id == 7)
    rows3 = T.rows_of(layout, lambda r: r.sample_id == 3)
    rows5 = T.rows_of(layout, lambda r: r.sample_id == 5)
    block0 = T.rows_of(
        layout, lambda r: r.kind == "noisy" and (r.sample_id, r.turn, r.block) == (7, 1, 0)
    )
    block1 = T.rows_of(
        layout, lambda r: r.kind == "noisy" and (r.sample_id, r.turn, r.block) == (7, 1, 1)
    )
    last = T.rows_of(layout, lambda r: r.kind == "noisy" and (r.sample_id, r.turn) == (7, 3))
    pos = {i: layout.rows[i].position for i in rows7}

    def clean_before(position):
        return [i for i in rows7 if layout.rows[i].kind != "noisy" and pos[i] < position]

    def clean_row(offset):
        (row,) = T.rows_of(
            layout,
            lambda r: r.kind == "text" and (r.sample_id, r.turn, r.offset) == (7, 1, offset),
        )
        return row

    noisy_rows = [i for i, r in enumerate(layout.rows) if r.kind == "noisy"]

    # An unrelated sample: every row of sample 3 and sample 5 replaced.
    x = run.x.clone()
    gen = torch.Generator().manual_seed(31)
    x[rows3] = torch.randn(len(rows3), T.WIDTH, generator=gen)
    x[rows5] = torch.randn(len(rows5), T.WIDTH, generator=gen)
    run.check(x, rows7, [*rows3, *rows5])
    # A future observation (image B, turn 2) never reaches turn-1 rows or earlier ones.
    run.check(run.rows({(7, 2): 99}), [*clean_before(51), *block0, *block1, *rows3, *rows5], last)
    # Future block: editing block 1's noisy inputs leaves block 0 and the earlier rows fixed.
    x = run.x.clone()
    x[block1] = T.token_row(tiny, 91)
    run.check(x, [*clean_before(51), *block0, *rows3, *rows5], None)
    # The teacher-only clean value of the current target (offsets 32 and 33, block 1) with the
    # noisy input fixed: block 1 stays put.
    for offset in (32, 33):
        x = run.x.clone()
        x[clean_row(offset)] = T.token_row(tiny, 90)
        assert torch.equal(x[noisy_rows], run.x[noisy_rows])
        run.check(x, [*clean_before(46), *block0, *block1, *rows3, *rows5], last)
    # The clean copy of an earlier block is permitted evidence for the next block only.
    x = run.x.clone()
    x[clean_row(5)] = T.token_row(tiny, 90)
    run.check(x, [*clean_before(19), *block0, *rows3, *rows5], block1)
    # Padded values.
    x = run.x.clone()
    pad = list(range(110 + 15 * 0 + 0, layout.num_rows))
    pad = [i for i, r in enumerate(layout.rows) if r.kind == "padding"]
    assert pad
    x[pad] = 10 * torch.randn(len(pad), T.WIDTH, generator=torch.Generator().manual_seed(32))
    run.check(x, [i for i, r in enumerate(layout.rows) if r.kind != "padding"], None)
    # Positive control: image A conditions both blocks of answer 1.
    run.check(run.rows({(7, 0): 77}), [*clean_before(5), *rows3, *rows5], block0)
    run.check(run.rows({(7, 0): 77}), [*rows3, *rows5], block1)


def test_alignment_and_structured_logits_ignore_prohibited_evidence_but_see_allowed_context(tiny):
    layout = N.compile_alignment([T.plain(), T.rich(), T.edges()])
    corruption = N.draw_corruption(layout, seed=2)
    run = T.Perturbations(tiny, layout, corruption=corruption)
    tasks = [T.rows_of(layout, lambda r, i=i: r.task == i) for i in range(len(layout.tasks))]
    assert [t.turn_id for t in layout.tasks][:3] == [1, 1, 3]
    # Image B (turn 2) is later evidence for task 1 (turn 1 answer) and a part of task 2's history.
    run.check(run.rows({(7, 2): 99}), [*tasks[0], *tasks[1], *tasks[3]], tasks[2])
    masked = corruption[(7, 1)].masked
    hidden = [i for i in tasks[1] if layout.rows[i].offset >= 0 and masked[layout.rows[i].offset]]
    shown = [
        i for i in tasks[1] if layout.rows[i].offset >= 0 and not masked[layout.rows[i].offset]
    ]
    assert hidden and shown
    x = run.x.clone()
    x[shown[0]] = T.token_row(tiny, 90)
    run.check(x, [*tasks[0], *tasks[2], *tasks[3]], hidden)  # an unmasked token is evidence

    structured = N.compile_structured([T.rich(readout_rows=2), T.plain(readout_rows=2)])
    queries = torch.randn(2, T.WIDTH, generator=torch.Generator().manual_seed(5))
    sruns = T.Perturbations(tiny, structured, queries=queries)
    stasks = [T.rows_of(structured, lambda r, i=i: r.task == i) for i in range(3)]
    readout = [[i for i in rows if structured.rows[i].kind == "query"] for rows in stasks]
    sruns.check(sruns.rows({(7, 2): 99}), [*stasks[0], *stasks[2]], readout[1])
    sruns.check(sruns.rows({(7, 0): 77}), stasks[2], readout[0])


# =============================================================================
# Item 3: generation budgets and response lengths 0, 1, 31, 32, 33, 63, 64, 65
# =============================================================================

RESPONSES = (0, 1, 31, 32, 33, 63, 64, 65)
BLOCKS = {0: 0, 1: 1, 31: 1, 32: 1, 33: 2, 63: 2, 64: 2, 65: 3}  # ceil(n / 32), written by hand


@pytest.mark.parametrize("response", RESPONSES)
@pytest.mark.parametrize("prompt_length", [1, 9, 40])
def test_nemotron_generation_layout_matches_the_extent_arithmetic(response, prompt_length):
    blocks = BLOCKS[response]
    prompt = 3 + prompt_length + 1 + 2  # header, prompt text, end, answer header
    layout = N.compile_generation(
        [T.plain(prompt=tuple(range(20, 20 + prompt_length)))], max_new_tokens=response
    )
    assert layout.tasks[0].prompt_rows == prompt
    assert layout.num_rows == prompt + 32 * blocks
    block_rows = [r for r in layout.rows if r.kind == "block"]
    assert [(r.offset, r.block) for r in block_rows] == [(j, j // 32) for j in range(32 * blocks)]
    assert [r.position for r in layout.rows] == list(range(prompt + 32 * blocks))
    # The reference answer of the conversation is never laid out in a generation request.
    assert 62 not in [r.token for r in layout.rows] and 63 not in [r.token for r in layout.rows]


@pytest.mark.parametrize("response", RESPONSES)
@pytest.mark.parametrize("prompt_rows", [1, 14, 200])
def test_u2_generation_budget_matches_the_same_arithmetic(response, prompt_rows):
    request = L.GenerationBudget(response, 32, 4)
    blocks = BLOCKS[response]
    assert (request.blocks, request.extent_rows) == (blocks, 32 * blocks)
    assert (request.denoising_calls, request.committed_tokens) == (4 * blocks, response)
    limits = LayoutLimitsV2(
        max_samples=1, max_instances=1, max_prompt_rows=max(prompt_rows, 1),
        max_logical_positions=max(prompt_rows + 32 * blocks, 1), max_physical_rows=1,
        max_projected_bytes=1, max_generation_blocks=max(blocks, 1),
        max_denoising_calls=max(4 * blocks, 1), max_committed_tokens=max(response, 1),
    )  # fmt: skip
    report = L.preflight_generation(request, limits, prompt_rows=prompt_rows)
    assert report.usage["logical_positions"] == prompt_rows + 32 * blocks
    # One over on every generation ceiling is refused, naming it.
    for name, value in (
        ("max_generation_blocks", blocks),
        ("max_denoising_calls", 4 * blocks),
        ("max_committed_tokens", response),
        ("max_logical_positions", prompt_rows + 32 * blocks),
        ("max_prompt_rows", prompt_rows),
    ):
        if value < 2:
            continue
        tight = dataclasses.replace(limits, **{name: value - 1})
        with pytest.raises(L.LayoutLimitError) as caught:
            L.preflight_generation(request, tight, prompt_rows=prompt_rows)
        assert caught.value.limit == name and caught.value.excess == 1


def test_generation_blocks_see_the_prompt_and_only_permitted_blocks():
    layout = N.compile_generation([T.plain(), T.rich()], max_new_tokens=40, block_length=8)
    prompt = layout.tasks[1].prompt_rows
    start = layout.tasks[1].start
    rows = {
        b: [
            i
            for i, r in enumerate(layout.rows)
            if r.kind == "block" and r.task == 1 and r.block == b
        ]
        for b in range(5)
    }
    prompt_rows = list(range(start, start + prompt))
    for view in (N.REFINE, N.COMMIT):
        v = layout.visibility(view)
        for b, block in rows.items():
            assert len(block) == 8
            # Every block row reads the whole prompt; the prompt reads no block row.
            assert bool(v[block][:, prompt_rows].all())
            assert not bool(v[prompt_rows][:, block].any())
            # A block never reads a later block.
            for later in range(b + 1, 5):
                assert not bool(v[block][:, rows[later]].any())
        # The block's own rows are bidirectional in refinement, causal within the block in commit.
        own = v[rows[2]][:, rows[2]]
        assert bool(own.all()) == (view == N.REFINE)
        if view == N.COMMIT:
            assert torch.equal(own, torch.tril(torch.ones(8, 8, dtype=torch.bool)))
        # Other requests in the pack never reach this one.
        assert not bool(v[rows[0]][:, : layout.tasks[1].start].any())


# =============================================================================
# Item 3/4: exact limits, one-over refusals, arithmetic before allocation
# =============================================================================


#: Two samples, each a 10-token prompt with one 4-row image (3 valid) and a 33-token answer
#: in U2 v1 shape (two copies, a tail on one, a begin marker per copy): by hand a sample has
#: 13 prompt rows, 2 * (33 + 1) + 31 = 99 answer rows, 13 + 99 = 112 physical rows and
#: 13 + 33 + 1 + 31 = 78 logical positions.
def _two_samples(tokens=33):
    answer = L.AnswerBudget(tokens, 32, copies=2, tailed_copies=1, marker_rows=1)
    image = L.InstanceBudget(rows=4, valid_rows=3, width=8, itemsize=4, modality="image")
    return [L.SampleBudget(i, 10, (image,), answers=(answer,)) for i in range(2)]


def _exact_pack_limits():
    return LayoutLimitsV2(
        max_samples=2, max_instances=2, max_prompt_rows=13, max_logical_positions=78,
        max_physical_rows=224, max_projected_bytes=256, max_generation_blocks=3,
        max_denoising_calls=12, max_committed_tokens=65,
    )  # fmt: skip


def test_pack_limits_hold_exactly_and_refuse_one_over():
    limits = _exact_pack_limits()
    report = L.preflight_pack(_two_samples(), limits)
    assert report.ok
    assert report.usage["physical_rows"] == 224 and report.usage["projected_bytes"] == 256
    assert report.usage["max_sample_prompt_rows"] == 13
    assert report.usage["max_sample_logical_positions"] == 78
    for name in (
        "max_samples",
        "max_instances",
        "max_prompt_rows",
        "max_logical_positions",
        "max_physical_rows",
        "max_projected_bytes",
    ):
        tight = dataclasses.replace(limits, **{name: getattr(limits, name) - 1})
        with pytest.raises(L.LayoutLimitError) as caught:
            L.preflight_pack(_two_samples(), tight)
        assert caught.value.limit == name and caught.value.excess == 1, name
    # Padding counts: one padded row over the ceiling is refused, and pad_to below content too.
    with pytest.raises(L.LayoutLimitError) as caught:
        L.preflight_pack(_two_samples(), limits, pad_to=225)
    assert caught.value.limit == "max_physical_rows"
    with pytest.raises(L.LayoutLimitError):
        L.preflight_pack(_two_samples(), limits, pad_to=223)
    # The dense mask and the model position limit are separate ceilings.
    L.preflight_pack(_two_samples(), limits, max_mask_bytes=224 * 224, model_position_limit=78)
    with pytest.raises(L.LayoutLimitError) as caught:
        L.preflight_pack(_two_samples(), limits, max_mask_bytes=224 * 224 - 1)
    assert caught.value.limit == "max_mask_bytes"
    with pytest.raises(L.LayoutLimitError) as caught:
        L.preflight_pack(_two_samples(), limits, model_position_limit=77)
    assert caught.value.limit == "model_position_limit"


def test_a_legal_v2_case_exceeds_the_v1_limits():
    image = L.InstanceBudget(rows=300, valid_rows=300, width=2048, itemsize=4, modality="image")
    big = [
        L.SampleBudget(i, 20, (image,), answers=(L.AnswerBudget(40, 32, 2, 1, 1),)) for i in (0, 1)
    ]
    v1 = LayoutLimitsV2(
        max_samples=8, max_instances=8, max_prompt_rows=L.V1_MAX_PREFIX_ROWS,
        max_logical_positions=768, max_physical_rows=L.V1_MAX_PACK_ROWS,
        max_projected_bytes=L.V1_MAX_REQUEST_PREFIX_BYTES, max_generation_blocks=1,
        max_denoising_calls=1, max_committed_tokens=1,
    )  # fmt: skip
    assert (L.V1_MAX_PREFIX_ROWS, L.V1_MAX_PACK_ROWS) == (273, 768)
    with pytest.raises(L.LayoutLimitError) as caught:
        L.preflight_pack(big, v1)
    assert {f.limit for f in caught.value.failures} >= {
        "max_prompt_rows",
        "max_physical_rows",
        "max_projected_bytes",
    }
    v2 = dataclasses.replace(
        v1, max_prompt_rows=2048, max_logical_positions=4096, max_physical_rows=4096,
        max_projected_bytes=64 * 2**20,
    )  # fmt: skip
    report = L.preflight_pack(big, v2)
    assert report.ok and report.usage["physical_rows"] > L.V1_MAX_PACK_ROWS
    assert report.usage["max_sample_prompt_rows"] > L.V1_MAX_PREFIX_ROWS


def test_documented_byte_arithmetic_is_checked_before_any_allocation():
    assert L.projection_bytes(273, 2048, 4) == 2_236_416 > 2 * 1024 * 1024
    assert L.dense_mask_bytes(16384) == 256 * 1024 * 1024
    assert L.projection_bytes(1792, 5120, 4) == 35 * 1024 * 1024
    # Sizes that could never be allocated are refused by arithmetic, instantly.
    huge = L.SampleBudget(0, 10**9, answers=(L.AnswerBudget(10**9, 32, 2, 1, 1),))
    limits = _exact_pack_limits()
    with pytest.raises(L.LayoutLimitError):
        L.preflight_pack([huge], limits, max_mask_bytes=2**30)
    shape = L.DecoderShape(
        layers=52, kv_heads=8, head_dim=128, hidden_size=5120, vocab_size=131072, itemsize=2
    )
    row = 2 * 52 * 8 * 128 * 2
    res = L.nemotron_reservations(
        shape, prompt_rows=1000, response_tokens=65, block_size=32, batch=2, dual_stream_rows=7
    )
    assert res.extent_rows == 96
    assert res.prefill_kv_bytes == 2 * 1000 * row and res.extent_kv_bytes == 2 * 96 * row
    assert res.block_logits_bytes == 2 * 32 * 131072 * 4
    assert res.dual_stream_bytes == 2 * 7 * (5120 * 2 + row)
    assert res.total_bytes == (
        res.prefill_kv_bytes + res.extent_kv_bytes + res.block_logits_bytes + res.dual_stream_bytes
    )
    ceilings = L.ReservationCeilings(
        max_extent_rows=96, max_prefill_kv_bytes=res.prefill_kv_bytes,
        max_extent_kv_bytes=res.extent_kv_bytes, max_block_logits_bytes=res.block_logits_bytes,
        max_dual_stream_bytes=res.dual_stream_bytes, max_total_bytes=res.total_bytes,
    )  # fmt: skip
    assert L.preflight_nemotron(res, ceilings).ok
    for name in (
        "max_extent_rows",
        "max_prefill_kv_bytes",
        "max_extent_kv_bytes",
        "max_block_logits_bytes",
        "max_dual_stream_bytes",
        "max_total_bytes",
    ):
        tight = dataclasses.replace(ceilings, **{name: getattr(ceilings, name) - 1})
        with pytest.raises(L.LayoutLimitError) as caught:
            L.preflight_nemotron(res, tight)
        assert caught.value.limit == name
    far = L.nemotron_reservations(shape, prompt_rows=10**9, response_tokens=10**9, block_size=32)
    with pytest.raises(L.LayoutLimitError):
        L.preflight_nemotron(far, ceilings)


def _v2_limits_for(usage, **over):
    values = dict(
        max_samples=usage.samples, max_instances=max(usage.instances, 1),
        max_prompt_rows=usage.prompt_rows, max_logical_positions=usage.logical_positions,
        max_physical_rows=usage.physical_rows, max_projected_bytes=max(usage.projected_bytes, 1),
        max_generation_blocks=max(usage.generation_blocks, 1),
        max_denoising_calls=max(usage.denoising_calls, 1),
        max_committed_tokens=max(usage.committed_tokens, 1),
    )  # fmt: skip
    values.update(over)
    return LayoutLimitsV2(**values)


def test_the_real_layouts_check_limits_exactly_and_one_over_for_each_counted_quantity():
    layout = N.compile_joint_sft([T.rich(), T.plain(), T.edges()], block_length=32, pad_to=150)
    usage = N.layout_usage(layout, width=T.WIDTH, itemsize=4)
    # Atoms/patches are projected rows: 7 + 6 observation rows in 6 instances by hand.
    assert (usage.samples, usage.instances) == (3, 6)
    assert usage.projected_bytes == 13 * T.WIDTH * 4
    assert (usage.prompt_rows, usage.logical_positions, usage.physical_rows) == (22, 59, 150)
    limits = _v2_limits_for(usage)
    assert N.check_limits(layout, limits, width=T.WIDTH, itemsize=4) == usage
    for name in (
        "max_samples",
        "max_instances",
        "max_prompt_rows",
        "max_logical_positions",
        "max_physical_rows",
        "max_projected_bytes",
    ):
        tight = dataclasses.replace(limits, **{name: getattr(limits, name) - 1})
        with pytest.raises(N.LayoutLimitError, match=name):
            N.check_limits(layout, tight, width=T.WIDTH, itemsize=4)
    gen = N.compile_generation([T.plain()], max_new_tokens=65)
    gusage = N.layout_usage(gen, width=T.WIDTH, itemsize=4)
    assert (gusage.generation_blocks, gusage.committed_tokens) == (3, 65)
    glimits = _v2_limits_for(gusage)
    N.check_limits(gen, glimits, width=T.WIDTH, itemsize=4)
    for name in ("max_generation_blocks", "max_committed_tokens", "max_denoising_calls"):
        value = getattr(glimits, name)
        if value < 2:
            continue
        with pytest.raises(N.LayoutLimitError, match=name):
            N.check_limits(
                gen, dataclasses.replace(glimits, **{name: value - 1}), width=T.WIDTH, itemsize=4
            )
    # The mask is sized from the actual pack, not from the model's position limit.
    with pytest.raises(N.LayoutLimitError, match="mask"):
        layout.visibility(max_bytes=150 * 150 - 1)
    assert layout.visibility(max_bytes=150 * 150).shape == (150, 150)


# =============================================================================
# Item 4: identical raw records through both models
# =============================================================================


def _raw_records(texts, width):
    """The same logical records (IDs, roles, evidence rows, modalities) for either tokenizer."""

    def rows(count, seed):
        return torch.randn(count, width, generator=torch.Generator().manual_seed(seed))

    plan = (("a", ("image", 3)), ("b", None), ("c", ("spectrum", 2)))
    out = []
    for i, (name, evidence) in enumerate(plan):
        user, answer = texts[name]
        observations = (
            () if evidence is None else (Observation(0, rows(evidence[1], i), evidence[0]),)
        )
        out.append(
            Example(name, (Turn("user", user), Turn("assistant", answer, True)), observations)
        )
    return out


def test_the_same_raw_records_keep_ids_instances_and_valid_lengths_on_both_models(
    monkeypatch, tmp_path
):
    u2 = U.toy_backend(monkeypatch)
    nemotron = W._backend(tmp_path)
    u2_texts = {"a": ("1 2", "7 8 9"), "b": ("4", "7 8"), "c": ("5 6", "9 9 9 9")}
    nm_texts = {"a": ("see this", "a red cup"), "b": ("hi", "yo"), "c": ("look", "a dog runs.")}
    u2_batch = u2.backend.compile(
        _raw_records(u2_texts, u2.backend.input_width), mode="train", rng=U.generator(3)
    )
    nm_batch = nemotron.compile(
        _raw_records(nm_texts, W.HIDDEN), mode="train", rng=torch.Generator().manual_seed(3)
    )
    assert u2_batch.example_ids == nm_batch.example_ids == ("a", "b", "c")
    u2_obs = {
        u2_batch.example_ids[s.sample_id]: (dataclasses.astuple(s)[2], s.stop - s.start)
        for pack in u2_batch.payload.packs
        for s in getattr(pack, "observation_spans", ())
    }
    layout = nm_batch.payload.layout
    nm_rows = collections.Counter(
        nm_batch.example_ids[r.sample_id] for r in layout.rows if r.kind == "observation"
    )
    assert u2_obs == {"a": ("image", 3), "c": ("spectrum", 2)}
    assert dict(nm_rows) == {"a": 3, "c": 2}
    assert u2_batch.target_tokens > 0 and nm_batch.target_tokens > 0


def test_training_and_generation_place_every_observation_at_the_same_location():
    """Before any teacher-only data are added the evidence sits at identical coordinates."""
    conv = T.rich(readout_rows=2)

    def places(layout, task=None):
        return sorted(
            (r.turn, r.slot, r.item_row, r.position)
            for r in layout.rows
            if r.kind == "observation" and (task is None or r.task == task)
        )

    sft = places(N.compile_joint_sft([conv], block_length=32))
    align = places(N.compile_alignment([conv]), task=1)  # the task answering turn 3 sees both
    struct = places(N.compile_structured([conv]), task=1)
    gen = places(N.compile_generation([conv], max_new_tokens=8), task=1)
    assert sft == align == struct == gen
    assert sft == [(0, 0, 0, 5), (0, 0, 1, 6), (0, 0, 2, 7), (0, 1, 0, 9), (0, 1, 1, 10),
                   (2, 2, 0, 51), (2, 2, 1, 52)]  # fmt: skip


# =============================================================================
# U2: hand-authored visibility, ownership, and the order dependence (v1, reported)
# =============================================================================


def _u2_sample(sample_id, answer_length):
    return DenoiseSample(
        sample_id,
        (
            TextTurn((1, 2), kind="context"),
            TextTurn(tuple(range(5, 5 + answer_length)), kind="answer", add_boa=True),
            TextTurn((3,), kind="context"),
            TextTurn((7, 8), kind="answer"),
        ),
    )


def _closure(allowed):
    c = allowed.clone()
    for k in range(c.shape[0]):
        c |= c[:, k : k + 1] & c[k : k + 1, :]
    return c


def test_u2_packed_samples_never_see_each_other_or_padding_even_transitively():
    text = text_pack(_u2_sample(0, 5), _u2_sample(1, 9), multi_turn_sample(2), block_size=4, pad=3)
    given = {0: (v2_observation(2, seed=1),), 1: (v2_observation(3, seed=2),)}
    batch = compile_observation_batch(
        [_u2_sample(0, 5), _u2_sample(1, 9), multi_turn_sample(2)],
        given,
        contract=CONTRACT,
        width=8,
        seed=3,
        block_size=4,
        pad_to_length=int(text.input_ids.shape[0]),
    )
    allowed = batch.allowed
    closure = _closure(allowed)
    sample = batch.sample_ids
    other_sample = (
        (sample[:, None] != sample[None, :])
        | ~batch.valid_mask[:, None]
        | ~batch.valid_mask[None, :]
    )
    assert not bool((closure & other_sample).any())
    # A noisy row never reads its own clean copy, nor any later block, by any path.
    clean = batch.is_clean
    for q in range(batch.length):
        if not bool(batch.valid_mask[q]) or bool(clean[q]) or int(batch.type_ids[q]) != 3:
            continue
        for k in closure[q].nonzero().flatten().tolist():
            if bool(clean[k]) and int(batch.turn_ids[k]) == int(batch.turn_ids[q]):
                # Only an earlier block's clean copy may be read inside the same turn.
                assert int(batch.block_ids[k]) < int(batch.block_ids[q])
            if (
                not bool(clean[k])
                and int(batch.turn_ids[k]) == int(batch.turn_ids[q])
                and int(batch.type_ids[k]) == 3
            ):
                assert int(batch.block_ids[k]) == int(batch.block_ids[q])


def test_u2_two_block_visibility_literal_table_from_the_pinned_graph():
    text = text_pack(two_block_sample(10), two_block_sample(20), pad=2)
    allowed = text.attention_allowed()
    rows = {
        s: [
            i
            for i in range(len(text.input_ids))
            if int(text.sample_ids[i]) == s and bool(text.valid_mask[i])
        ]
        for s in (10, 20)
    }
    assert len(rows[10]) == len(rows[20])
    assert not bool(allowed[rows[10]][:, rows[20]].any()) and not bool(
        allowed[rows[20]][:, rows[10]].any()
    )
    padding = ~text.valid_mask
    assert not bool(allowed[padding].any()) and not bool(allowed[:, padding].any())
    spans = [s for s in text.spans if s.sample_id == 10 and s.kind == "answer"]
    noisy = next(s for s in spans if s.stream == "noisy")
    clean = next(s for s in spans if s.stream == "clean")
    # The current block's noisy rows cannot see the clean copy of the same block.
    block0 = [i for i in range(noisy.start, noisy.stop) if int(text.block_ids[i]) == 0]
    clean0 = [i for i in range(clean.start, clean.stop) if int(text.block_ids[i]) == 0]
    assert block0 and clean0 and not bool(allowed[block0][:, clean0].any())


def test_u2_corruption_is_drawn_in_batch_order_not_by_logical_sample_v1_behavior(monkeypatch):
    """Reported finding: U2's per-position seeds make corruption order dependent (kept as v1)."""
    toy = U.toy_backend(monkeypatch)
    cases = ("tail-of-two", "long-answer", "longer-answer")
    examples = [U.example(f"e{i}", *U.CASES[c]) for i, c in enumerate(cases)]
    batch = toy.backend.compile(examples, mode="train", rng=U.generator(7))
    permutation = [2, 0, 1]
    shuffled = toy.backend.compile(
        [examples[i] for i in permutation], mode="train", rng=U.generator(7)
    )
    # v1's rule: one draw per batch position; the seed follows the position, not the example.
    assert batch.payload.seeds == shuffled.payload.seeds == tuple(U.compile_seeds(7, 3))
    # Structure that does not depend on the draw is order invariant after undoing the permutation.
    for new, old in enumerate(permutation):
        a, b = batch.payload.packs[old], shuffled.payload.packs[new]
        assert (a.length, int(a.valid_mask.sum()), int(a.is_clean.sum())) == (
            b.length,
            int(b.valid_mask.sum()),
            int(b.is_clean.sum()),
        )
        assert torch.equal(a.input_ids[a.is_clean], b.input_ids[b.is_clean])
    # The draw does depend on position: some example is corrupted differently when reordered.
    changed = [
        not U.same_pack(batch.payload.packs[old], shuffled.payload.packs[new])
        for new, old in enumerate(permutation)
    ]
    assert any(changed)
    # A single example matches its batched pack only at position 0 (seed index 0).
    single = toy.backend.compile([examples[0]], mode="train", rng=U.generator(7))
    assert U.same_pack(single.payload.packs[0], batch.payload.packs[0])


def test_u2_text_batch_draws_follow_pack_order_v1_behavior():
    a, b = _u2_sample(0, 5), _u2_sample(1, 9)
    both = text_pack(a, b, seed=3, block_size=4)
    swapped = text_pack(b, a, seed=3, block_size=4)
    alone = text_pack(a, seed=3, block_size=4)

    def corrupted(batch, sample_id):
        m = batch.sample_ids == sample_id
        return batch.corruption_mask[m].tolist()

    assert corrupted(both, 0) == corrupted(alone, 0)  # the first sample draws first
    assert corrupted(swapped, 0) != corrupted(both, 0)  # order changes the later draws


# =============================================================================
# Item 5: the six structured cases through the condition path
# =============================================================================

SIX = [(name, task, decoder) for name in FACTORY_BACKENDS for task, decoder in TASKS]


def _hidden_of(condition, row):
    valid = int(condition.attention_mask[row].sum())
    return condition.hidden_states[row, :valid], condition.token_ids[row, :valid]


@pytest.mark.parametrize(("name", "task", "decoder"), SIX)
def test_training_and_inference_see_identical_clean_states_and_only_evidence_changes_them(
    install, monkeypatch, _causal_backend, name, task, decoder
):
    _, model, toy = _build(install, monkeypatch, name)
    assert not model.training  # dropout disabled
    conditions = _decoder_conditions(model, toy, decoder)
    layouts = [_layout(task, 0, 11)]
    _run(model, task, layouts)
    extra = {}
    if task == "alm_edit":
        extra["decoder_kwargs"] = {"crystal": {"num_samples": 1, "guidance_scale": 1.0}}
    _run(model, task, layouts, generate=True, **extra)
    trained, predicted = conditions
    for field in ("hidden_states", "attention_mask", "token_ids"):
        assert torch.equal(getattr(trained, field), getattr(predicted, field)), field
    assert trained.modality_spans == predicted.modality_spans
    assert trained.provenance["target_free"] and predicted.provenance["target_free"]
    # Changing only future values, target structures, scalar labels or a teacher-forced answer.
    record = _alm_record(label=-8.0, future=(7.0, 7.0, 7.0), atoms_struct=("O", "O", "O", "O"))
    altered = _layout(task, 0, 11, record if task == "alm_edit" else None)
    _run(model, task, [altered], fill=9.0)
    assert conditions_equal(conditions[0], conditions[2])
    # Positive controls: valid history, raw features or synthetic evidence move the states.
    _run(model, task, [_layout(task, 0, 77)])
    assert not torch.equal(conditions[0].hidden_states, conditions[3].hidden_states)
    # The loss, tested separately, does see the changed target.
    low = _run(model, task, layouts, fill=0.1).loss
    high = _run(model, task, layouts, fill=7.0).loss
    assert not torch.equal(low, high)


@pytest.mark.parametrize(("name", "task", "decoder"), SIX)
def test_batched_reordered_and_padded_examples_match_single_examples(
    install, monkeypatch, _causal_backend, name, task, decoder
):
    _, model, toy = _build(install, monkeypatch, name)
    conditions = _decoder_conditions(model, toy, decoder)
    first = _layout(task, 0, 11)
    second = _layout(task, 1, 12, _alm_record(future=(5.0,)) if task == "alm_edit" else None)
    _run(model, task, [first, second])
    _run(model, task, [second, first])
    _run(model, task, [first])
    _run(model, task, [second])
    batched, swapped, single_first, single_second = conditions
    for row_batched, row_swapped, single in ((0, 1, single_first), (1, 0, single_second)):
        h_b, i_b = _hidden_of(batched, row_batched)
        h_s, i_s = _hidden_of(swapped, row_swapped)
        h_1, i_1 = _hidden_of(single, 0)
        assert torch.equal(h_b, h_1) and torch.equal(i_b, i_1)
        assert torch.equal(h_s, h_1) and torch.equal(i_s, i_1)
    assert batched.attention_mask.shape[0] == 2


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_injected_target_and_misaligned_span_are_detected_for_every_task(
    install, monkeypatch, _causal_backend, name
):
    _, model, toy = _build(install, monkeypatch, name)
    layouts = [_layout("scits_forecast", 0, 11)]
    inputs = _inputs("scits_forecast", layouts)
    with pytest.raises(ConditionLeakError):
        model.predict(
            inputs,
            requested_outputs=["time_series"],
            task_id="scits_forecast",
            output_specs={"time_series": {"future_values": torch.zeros(3)}},
        )
    leaked = _expected_condition(model, "scits_forecast", layouts).hidden_states.detach().clone()
    with pytest.raises(ConditionLeakError):
        model(
            inputs,
            requested_outputs=["time_series"],
            targets={"time_series": leaked},
            task_id="scits_forecast",
        )
    backend = model.execution_backend

    def shifted(context):
        states = _causal_encode(backend, context)
        return dataclasses.replace(states, index_map=states.index_map.roll(1, dims=1))

    backend.encode_context = shifted
    with pytest.raises(ValueError):
        _run(model, "scits_forecast", layouts)


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_structured_only_request_never_calls_a_text_head_or_sampler(
    install, monkeypatch, _causal_backend, name
):
    _, model, toy = _build(install, monkeypatch, name)
    backend = model.execution_backend
    for attribute in ("compile", "training_terms", "generate"):
        monkeypatch.setattr(
            backend, attribute, lambda *a, _n=attribute, **k: pytest.fail(f"{_n} was called")
        )
    monkeypatch.setattr(
        model.decoders["text"], "forward", lambda *a, **k: pytest.fail("text head was called")
    )
    for task, _ in TASKS:
        _run(model, task, [_layout(task, 0, 11)])
    with pytest.raises(ValueError, match="not the structured output route"):
        model(
            _inputs("alm_edit", [_layout("alm_edit")]),
            requested_outputs=["text"],
            targets={"text": torch.zeros(1, 1, dtype=torch.long)},
        )


@pytest.mark.parametrize("name", FACTORY_BACKENDS)
def test_gradients_reach_the_query_table_and_the_live_observation(
    install, monkeypatch, _causal_backend, name
):
    _, model, toy = _build(install, monkeypatch, name)
    layout = _layout("alm_edit", 0, 11)
    record = next(run for run in layout.runs if hasattr(run, "record")).record
    _run(model, "alm_edit", [layout]).loss.backward()
    assert float(model.atoms_query_table.weight.grad.abs().sum()) > 0
    assert float(record.values.grad.abs().sum()) > 0
    gathered, _ = toy.seen[-1]
    assert tuple(gathered.shape) == (1, 136, WIDTH)


# =============================================================================
# Item 6: split manifest and replay
# =============================================================================


def test_splits_stay_disjoint_by_parent_window_and_structure_across_related_tasks():
    shared = S.build(S.pair(train_parent="m1", eval_parent="m1"))
    with pytest.raises(sm.SplitLeakError, match="parent"):
        sm.assert_disjoint(shared)
    related = S.build(
        (
            *S.pair("alm_core", train_parent="m1", eval_parent="m2"),
            S.rec("alm_edit", "train", "train", 3, "m3"),
            S.rec("alm_edit", "final_eval", "eval", 4, "m1"),
        )
    )
    (overlap,) = sm.check_disjointness(related)
    assert overlap.cross_task and overlap.tasks == ("alm_core", "alm_edit")
    windows = S.build(S._windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 50, 150)]))
    assert [o.kind for o in sm.check_disjointness(windows)] == ["time_window"]
    touching = S.build(S._windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 100, 200)]))
    assert sm.check_disjointness(touching) == ()
    structure = S._fp("struct", {"formula": "NaCl", "sites": 2})
    dup = S.build(
        (
            S.rec("alm_core", "train", "train", 1, "m1", fingerprints=(structure,)),
            S.rec("alm_core", "final_eval", "test", 2, "m2", fingerprints=(structure,)),
        )
    )
    assert [o.kind for o in sm.check_disjointness(dup)] == ["fingerprint"]
    clean = S.build(
        (*S.pair(train_parent="m1", eval_parent="m2"), S.rec("alm_core", "train", "train", 3, "m1"))
    )
    sm.assert_disjoint(clean)


def test_a_single_held_out_partition_keeps_its_official_name_and_blocked_tasks_stay_blocked():
    records = (
        S.rec("kegg_qa", "train", "train", 1, "v1", namespace="variant"),
        S.rec("kegg_qa", "final_eval", "test", 3, "v3", namespace="variant"),
    )
    manifest = S.build(records)
    entry = manifest.task_entry("kegg_qa")
    assert entry.validation.kind == "fixed_final_checkpoint"
    assert entry.partition("final_eval").split == "test"
    assert manifest.final_eval_ids("kegg_qa") == (S._eid("kegg_qa", "test", "3"),)
    with pytest.raises(sm.SplitManifestError, match="no validation partition"):
        manifest.example_ids("kegg_qa", "validation")
    with pytest.raises(sm.SplitManifestError, match="fixed_final_checkpoint"):
        sm.TaskEntry(
            "kegg_qa",
            (
                sm.Partition("train", "train"),
                sm.Partition("validation", "val"),
                sm.Partition("final_eval", "test"),
            ),
        )
    blocker = sm.Blocker("dream_training_files_missing", "8 release files are missing")
    tasks = (
        sm.TaskEntry(
            "dream_expr",
            (sm.Partition("train", "train", blocker), sm.Partition("final_eval", "test")),
        ),
    )
    final = S.rec("dream_expr", "final_eval", "test", 1, "seq1", namespace="sequence")
    blocked = S.build((final,), tasks)
    with pytest.raises(sm.SplitBlockedError, match="dream_training_files_missing"):
        blocked.example_ids("dream_expr", "train")
    assert blocked.final_eval_ids("dream_expr") == (final.example_id,)
    train = S.rec("dream_expr", "train", "train", 2, "seq2", namespace="sequence")
    with pytest.raises(sm.SplitManifestError, match="BLOCKED and must hold no records"):
        S.build((final, train), tasks)


def test_three_arms_resharded_differently_replay_identical_logical_batches():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    arms = {
        "u2": rt.PlanFeed(plan, ranks=1),
        "nemotron": rt.PlanFeed(plan, ranks=3, reshard=rt.contiguous_reshard),
        "olmo": rt.PlanFeed(plan, ranks=2, reshard=rt.strided_reshard),
    }
    reference = list(arms["u2"].logical_batches())
    for arm, feed in arms.items():
        assert list(feed.logical_batches()) == reference
        snapshots = []
        for rank in range(feed.ranks):
            recorder = rt.TraceRecorder(plan.digest, arm)
            for view in feed.iter_rank(rank):
                for record in view.records:
                    recorder.record(view.window, view.microbatch, record, rank=rank)
            snapshots.append(recorder.checkpoint(plan.regime.windows))
        assert rt.compare_trace(plan, rt.merge_checkpoints(snapshots)).status == "PASS"


def test_dropped_replaced_reordered_and_restarted_traces_are_all_detected():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    steps = planned_steps(plan)
    assert rt.compare_trace(plan, play(plan, steps)).status == "PASS"
    dropped = steps[:4] + steps[5:]
    assert kinds(rt.compare_trace(plan, play(plan, dropped)))[0][0] == "dropped"
    replaced = list(steps)
    replaced[4] = (1, 0, dataclasses.replace(plan.records[4], example_id="c9"))
    assert kinds(rt.compare_trace(plan, play(plan, replaced)))[0][0] == "replaced"
    swapped = list(steps)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert rt.compare_trace(plan, play(plan, swapped)).status == "FAIL"
    # A resume that restarts the feed at window zero is caught; a correct resume passes.
    single = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    feed = rt.PlanFeed(single, ranks=2)
    first = rt.TraceRecorder(single.digest, "u2")
    consume(feed, first, 0, 2)
    saved = rt.TraceCheckpoint.from_json(first.checkpoint(2).to_json())
    good = rt.TraceRecorder.resume(saved)
    consume(feed, good, rt.resume_point(single, saved), 3)
    assert rt.compare_trace(single, good.checkpoint(3)).status == "PASS"
    bad = rt.TraceRecorder.resume(saved)
    consume(feed, bad, 0, 3)  # restarted at window zero
    assert rt.compare_trace(single, bad.checkpoint(3)).status == "FAIL"


def test_replayed_logical_batches_compile_to_the_same_loss_weights_under_any_resharding():
    """Split and replay together: a rank view's packs sum back to the whole batch exactly."""
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    batch = next(iter(rt.PlanFeed(plan, ranks=1).logical_batches()))
    ids = [record.example_id for record in batch.records]
    sample_of = {name: 100 + i for i, name in enumerate(ids)}
    convs = {
        name: T.plain(sample=sample_of[name], prompt=(44 + i, 45), reply=(62, 63 + i))
        for i, name in enumerate(ids)
    }

    def weights(view_names):
        layout = N.compile_joint_sft([convs[n] for n in view_names], block_length=32)
        draws = N.draw_corruption(layout, seed=3)
        out = {}
        for target, weight in zip(layout.targets, N.loss_weights(layout, draws), strict=True):
            out[(target.sample_id, target.term, target.offset)] = weight
        return out

    whole = weights(ids)
    for reshard in (rt.contiguous_reshard, rt.strided_reshard):
        feed = rt.PlanFeed(plan, ranks=2, reshard=reshard)
        merged = {}
        for view in feed.views(batch):
            if view.records:
                merged.update(weights([record.example_id for record in view.records]))
        assert merged == whole


def test_length_preflight_reports_misfits_without_truncating_the_records():
    from test_replay_trace import preflight_items

    items = preflight_items()
    budgets = [
        rt.ArmLengthBudget("u2", lambda p: len(p["text"].split()) + 2, 6),
        rt.ArmLengthBudget("nemotron", lambda p: len(p["text"]), 20, unit="characters"),
    ]
    report = rt.preflight_lengths(items, budgets)
    assert not report.passed and report.misfits
    for coverage in report.coverage:
        assert coverage.fitting < coverage.total
    assert math.isfinite(len(report.summary()))
