"""Tests for the M15 replay-trace contract in ``src/data/replay_trace.py``.

All fixtures are synthetic. Expected schedules are written out by hand from the reference
loader's documented behaviour: PR #21's ``HomogeneousJointLoader`` draws one source per
microbatch (or one per optimizer window in ``step`` mode) from ``HierarchicalStepSampler`` and
re-iterates an exhausted source. The draw sequences used by multi-source fixtures are checked
here against the standard library's ``random.Random``, which the reference sampler uses, so a
different RNG would flag the fixture rather than the code under test.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
from src.data import replay_trace as rt
from src.data.hierarchical_mixture import HierarchicalStepSampler

REPO_ROOT = Path(__file__).resolve().parents[1]

# One source, two reference ranks, two examples per rank. Rank 0 yields [a0, a1], [a2] and
# rank 1 yields [b0, b1], [b2, b3], so every second microbatch is partial and every pass over
# the source repeats its examples with the next occurrence number.
SINGLE = rt.RegimeSpec(
    name="single",
    seed=42,
    weights=(("alm_core", 1.0),),
    windows=3,
    accumulation=2,
    reference_ranks=2,
    per_rank_batch=2,
)
SINGLE_STREAMS = {"alm_core": [["a0", "a1", "a2"], ["b0", "b1", "b2", "b3"]]}
# (order, window, microbatch, lane, source key, example ID, occurrence)
SINGLE_EXPECTED = [
    (0, 0, 0, 0, "alm_core", "a0", 0),
    (1, 0, 0, 1, "alm_core", "a1", 0),
    (2, 0, 0, 2, "alm_core", "b0", 0),
    (3, 0, 0, 3, "alm_core", "b1", 0),
    (4, 0, 1, 0, "alm_core", "a2", 0),
    (5, 0, 1, 1, "alm_core", "b2", 0),
    (6, 0, 1, 2, "alm_core", "b3", 0),
    (7, 1, 0, 0, "alm_core", "a0", 1),
    (8, 1, 0, 1, "alm_core", "a1", 1),
    (9, 1, 0, 2, "alm_core", "b0", 1),
    (10, 1, 0, 3, "alm_core", "b1", 1),
    (11, 1, 1, 0, "alm_core", "a2", 1),
    (12, 1, 1, 1, "alm_core", "b2", 1),
    (13, 1, 1, 2, "alm_core", "b3", 1),
    (14, 2, 0, 0, "alm_core", "a0", 2),
    (15, 2, 0, 1, "alm_core", "a1", 2),
    (16, 2, 0, 2, "alm_core", "b0", 2),
    (17, 2, 0, 3, "alm_core", "b1", 2),
    (18, 2, 1, 0, "alm_core", "a2", 2),
    (19, 2, 1, 1, "alm_core", "b2", 2),
    (20, 2, 1, 2, "alm_core", "b3", 2),
]

# Two sources (text_lm stands for the Tulu 3 replay source), one rank, two examples per batch.
PAIR_WEIGHTS = (("text_lm", 0.5), ("alm_core", 0.5))
PAIR_STREAMS = {"text_lm": [["t0", "t1", "t2"]], "alm_core": [["c0", "c1", "c2"]]}
# random.Random(seed).choices(["text_lm", "alm_core"], weights=[0.5, 0.5], k=1)[0], in turn.
PAIR_DRAWS = {
    7: ["text_lm", "text_lm", "alm_core", "text_lm"],
    8: ["text_lm", "alm_core", "text_lm", "alm_core"],
}
# Seed 7, one draw per microbatch: text_lm, text_lm, alm_core, text_lm.
PAIR_SEED7 = [
    (0, 0, 0, 0, "text_lm", "t0", 0),
    (1, 0, 0, 1, "text_lm", "t1", 0),
    (2, 0, 1, 0, "text_lm", "t2", 0),
    (3, 1, 0, 0, "alm_core", "c0", 0),
    (4, 1, 0, 1, "alm_core", "c1", 0),
    (5, 1, 1, 0, "text_lm", "t0", 1),
    (6, 1, 1, 1, "text_lm", "t1", 1),
]
# Seed 8, one draw per microbatch: text_lm, alm_core, text_lm, alm_core.
PAIR_SEED8 = [
    (0, 0, 0, 0, "text_lm", "t0", 0),
    (1, 0, 0, 1, "text_lm", "t1", 0),
    (2, 0, 1, 0, "alm_core", "c0", 0),
    (3, 0, 1, 1, "alm_core", "c1", 0),
    (4, 1, 0, 0, "text_lm", "t2", 0),
    (5, 1, 1, 0, "alm_core", "c2", 0),
]
# Seed 8, one draw per optimizer window ("step" mode): text_lm, then alm_core.
PAIR_SEED8_STEP = [
    (0, 0, 0, 0, "text_lm", "t0", 0),
    (1, 0, 0, 1, "text_lm", "t1", 0),
    (2, 0, 1, 0, "text_lm", "t2", 0),
    (3, 1, 0, 0, "alm_core", "c0", 0),
    (4, 1, 0, 1, "alm_core", "c1", 0),
    (5, 1, 1, 0, "alm_core", "c2", 0),
]

# Bucketed source keys as resolve_hierarchical_preset(..., expand_buckets=True) returns them.
BUCKET_WEIGHTS = (("text_lm", 0.2), ("alm_edit/csp", 0.4), ("alm_edit/ood", 0.4))
BUCKET_DRAWS_SEED6 = [
    "alm_edit/ood",
    "alm_edit/ood",
    "alm_edit/csp",
    "alm_edit/csp",
    "text_lm",
    "alm_edit/ood",
]
BUCKETS = rt.RegimeSpec(name="buckets", seed=6, weights=BUCKET_WEIGHTS, windows=3, accumulation=2)
BUCKET_STREAMS = {"text_lm": [["t0"]], "alm_edit/csp": [["p0", "p1"]], "alm_edit/ood": [["o0"]]}
BUCKETS_EXPECTED = [
    (0, 0, 0, 0, "alm_edit/ood", "o0", 0),
    (1, 0, 1, 0, "alm_edit/ood", "o0", 1),
    (2, 1, 0, 0, "alm_edit/csp", "p0", 0),
    (3, 1, 1, 0, "alm_edit/csp", "p1", 0),
    (4, 2, 0, 0, "text_lm", "t0", 0),
    (5, 2, 1, 0, "alm_edit/ood", "o0", 2),
]


def pair(seed: int = 7, sample_every: str = "microbatch") -> rt.RegimeSpec:
    """Return the two-source regime: two windows of two microbatches, two examples each."""
    return rt.RegimeSpec(
        name="pair",
        seed=seed,
        weights=PAIR_WEIGHTS,
        windows=2,
        accumulation=2,
        per_rank_batch=2,
        sample_every=sample_every,
    )


def layout(plan: rt.SchedulePlan) -> list[tuple]:
    """Return the plan as (order, window, microbatch, lane, key, ID, occurrence) rows."""
    return [
        (r.order, r.window, r.microbatch, r.lane, r.source_key, r.example_id, r.occurrence)
        for r in plan.records
    ]


def augmentation_oracle(regime: rt.RegimeSpec, window: int, microbatch: int, lane: int) -> int:
    """Compute the documented augmentation-seed formula independently of the module."""
    text = json.dumps(
        ["augmentation_seed", regime.name, regime.seed, window, microbatch, lane],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:15], 16)


def sha256_json(value: object) -> str:
    """Digest JSON data the documented way: sorted keys, compact separators, UTF-8."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def consume(feed: rt.PlanFeed, recorder: rt.TraceRecorder, start: int, stop: int) -> None:
    """Play one arm: each rank records its views of windows ``[start, stop)`` in order."""
    for rank in range(feed.ranks):
        for view in feed.iter_rank(rank, start_window=start):
            if view.window >= stop:
                break
            for record in view.records:
                recorder.record(view.window, view.microbatch, record, rank=rank)


def play(plan: rt.SchedulePlan, steps: list[tuple]) -> rt.TraceRecorder:
    """Record ``(window, microbatch, record)`` steps on rank 0, in the given order."""
    recorder = rt.TraceRecorder(plan.digest, "arm")
    for window, microbatch, record in steps:
        recorder.record(window, microbatch, record)
    return recorder


def planned_steps(plan: rt.SchedulePlan) -> list[tuple]:
    """Return the plan as ``(window, microbatch, record)`` steps, in plan order."""
    return [(record.window, record.microbatch, record) for record in plan.records]


def kinds(comparison: rt.TraceComparison) -> list[tuple]:
    """Return mismatches as (kind, window, microbatch, lane, planned IDs, observed IDs)."""
    return [
        (m.kind, m.window, m.microbatch, m.lane, m.planned_ids, m.observed_ids)
        for m in comparison.mismatches
    ]


# --------------------------------------------------------------------------------------------
# The plan and the seam to the reference sampler
# --------------------------------------------------------------------------------------------


def test_fixture_draws_match_the_reference_sampler_and_the_stdlib_rng():
    for seed, draws in PAIR_DRAWS.items():
        rng = random.Random(seed)
        stdlib = [rng.choices(["text_lm", "alm_core"], weights=[0.5, 0.5], k=1)[0] for _ in draws]
        sampler = HierarchicalStepSampler(dict(PAIR_WEIGHTS), seed=seed)
        assert stdlib == [sampler.sample_step() for _ in draws] == draws
    sampler = HierarchicalStepSampler(dict(BUCKET_WEIGHTS), seed=6)
    assert [sampler.sample_step() for _ in BUCKET_DRAWS_SEED6] == BUCKET_DRAWS_SEED6


@pytest.mark.parametrize(
    ("regime", "streams", "expected"),
    [
        (SINGLE, SINGLE_STREAMS, SINGLE_EXPECTED),
        (pair(7), PAIR_STREAMS, PAIR_SEED7),
        (pair(8), PAIR_STREAMS, PAIR_SEED8),
        (pair(8, "step"), PAIR_STREAMS, PAIR_SEED8_STEP),
        (BUCKETS, BUCKET_STREAMS, BUCKETS_EXPECTED),
    ],
    ids=["single-two-ranks", "pair-seed7", "pair-seed8", "pair-seed8-step", "buckets-seed6"],
)
def test_schedule_matches_the_hand_written_plan(regime, streams, expected):
    plan = rt.build_schedule(regime, streams)
    assert layout(plan) == expected
    assert [r.augmentation_seed for r in plan.records] == [
        augmentation_oracle(regime, r.window, r.microbatch, r.lane) for r in plan.records
    ]


def test_schedule_is_deterministic_under_its_seed_and_sensitive_to_it():
    first = rt.build_schedule(pair(7), PAIR_STREAMS)
    again = rt.build_schedule(pair(7), PAIR_STREAMS)
    other = rt.build_schedule(pair(8), PAIR_STREAMS)
    assert again.records == first.records and again.digest == first.digest
    assert layout(other) != layout(first) and other.digest != first.digest
    # The seed also feeds the augmentation seeds, slot by slot.
    assert other.records[0].augmentation_seed != first.records[0].augmentation_seed


def test_intentional_repetitions_and_replay_stay_in_the_plan_with_occurrences():
    single = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    a0 = [(r.window, r.microbatch, r.occurrence) for r in single.records if r.example_id == "a0"]
    assert a0 == [(0, 0, 0), (1, 0, 1), (2, 0, 2)]
    replay = rt.build_schedule(pair(7), PAIR_STREAMS)
    t0 = [(r.window, r.microbatch, r.occurrence) for r in replay.records if r.example_id == "t0"]
    assert t0 == [(0, 0, 0), (1, 1, 1)]


def test_bucketed_source_keys_and_realized_counts():
    plan = rt.build_schedule(BUCKETS, BUCKET_STREAMS)
    first, text = plan.records[0], plan.records[4]
    assert (first.source, first.bucket, first.qualified_id) == (
        "alm_edit",
        "ood",
        "alm_edit/ood:o0",
    )
    assert (text.source, text.bucket, text.qualified_id) == ("text_lm", None, "text_lm:t0")
    assert plan.realized_counts() == {
        "alm_edit/csp": {"draws": 2, "examples": 2},
        "alm_edit/ood": {"draws": 3, "examples": 3},
        "text_lm": {"draws": 1, "examples": 1},
    }


def test_seam_batching_matches_torch_dataloader_with_reference_reiteration():
    from torch.utils.data import DataLoader, IterableDataset

    class Ids(IterableDataset):
        def __init__(self, ids):
            super().__init__()
            self.ids = ids

        def __iter__(self):
            return iter(self.ids)

    ids = ["x0", "x1", "x2", "x3", "x4"]
    loader = DataLoader(Ids(ids), batch_size=2, collate_fn=list)
    expected, iterator = [], iter(loader)
    for _ in range(7):
        try:
            batch = next(iterator)
        except StopIteration:  # the reference loader re-iterates an exhausted source
            iterator = iter(loader)
            batch = next(iterator)
        expected.append([f"alm_core:{example_id}" for example_id in batch])
    regime = rt.RegimeSpec(
        name="dl", seed=0, weights=(("alm_core", 1.0),), windows=7, per_rank_batch=2
    )
    plan = rt.build_schedule(regime, {"alm_core": [ids]})
    assert [list(batch.example_ids) for batch in plan.iter_batches()] == expected


def test_unsynchronized_reference_ranks_are_refused():
    regime = rt.RegimeSpec(
        name="pair2", seed=7, weights=PAIR_WEIGHTS, windows=2, accumulation=2, reference_ranks=2
    )
    streams = {"text_lm": [["t0"], ["u0"]], "alm_core": [["c0"], ["d0"]]}
    assert len(rt.build_schedule(regime, streams)) == 8  # same seed on every rank: accepted
    built = []

    def seed_per_rank(source_loaders, weights, *, seed, **kwargs):
        built.append(seed)  # rank r gets seed + r + 1: seeds 8 and 9 differ at microbatch 1
        return rt.reference_joint_loader(source_loaders, weights, seed=seed + len(built), **kwargs)

    with pytest.raises(rt.ReplayTraceError, match="window 0 microbatch 1: reference ranks drew"):
        rt.build_schedule(regime, streams, loader_factory=seed_per_rank)


def test_streams_must_cover_every_enabled_source_and_reference_rank():
    with pytest.raises(rt.ReplayTraceError, match="no example-ID streams"):
        rt.build_schedule(pair(7), {"text_lm": [["t0"]]})
    with pytest.raises(rt.ReplayTraceError, match="one ID sequence per reference rank"):
        rt.build_schedule(pair(7), {"text_lm": [["t0"], ["t1"]], "alm_core": [["c0"]]})
    with pytest.raises(rt.ReplayTraceError, match="outside the regime"):
        rt.build_schedule(pair(7), {**PAIR_STREAMS, "kegg_qa": [["k0"]]})
    with pytest.raises(rt.ReplayTraceError, match="sum to 1.0"):
        rt.RegimeSpec(name="bad", seed=1, weights=(("text_lm", 0.5),), windows=1)


def test_regime_from_preset_expands_buckets_in_reference_order():
    mixture = {
        "sources": {
            "text_lm": {"modality": "text"},
            "alm_core": {"modality": "crystal"},
            "alm_edit": {"modality": "crystal", "buckets": {"csp": 0.5, "ood": 0.5}},
        },
        "presets": {
            "tiny_joint": {
                "modality_weights": {"text": 0.2, "crystal": 0.8},
                "within_modality": {
                    "text": {"text_lm": 1.0},
                    "crystal": {"alm_core": 0.5, "alm_edit": 0.5},
                },
            }
        },
    }
    regime = rt.regime_from_preset(mixture, "tiny_joint", seed=42, windows=4, reference_ranks=3)
    assert (regime.name, regime.seed, regime.windows, regime.reference_ranks) == (
        "tiny_joint",
        42,
        4,
        3,
    )
    assert [key for key, _ in regime.weights] == [
        "text_lm",
        "alm_core",
        "alm_edit/csp",
        "alm_edit/ood",
    ]
    assert [weight for _, weight in regime.weights] == pytest.approx([0.2, 0.4, 0.2, 0.2])


def test_plan_json_round_trips_and_an_edited_plan_is_refused():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    text = plan.to_json()
    again = rt.SchedulePlan.from_json(text)
    assert again == plan and again.records == plan.records
    data = json.loads(text)
    assert data["digest"] == sha256_json({k: v for k, v in data.items() if k != "digest"})
    data["records"][3][6] = "c9"  # example ID of record 3
    with pytest.raises(rt.ReplayTraceError, match="digest mismatch"):
        rt.SchedulePlan.from_json(json.dumps(data))


def test_inconsistent_plans_are_refused():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    records = list(plan.records)
    wrong_occurrence = [*records[:5], dataclasses.replace(records[5], occurrence=0), records[6]]
    with pytest.raises(rt.ReplayTraceError):
        rt.SchedulePlan(plan.regime, wrong_occurrence)
    with pytest.raises(rt.ReplayTraceError):
        rt.SchedulePlan(plan.regime, records[:2] + records[3:])


# --------------------------------------------------------------------------------------------
# Feeding arms
# --------------------------------------------------------------------------------------------


def test_three_arms_with_different_resharding_get_identical_logical_batches():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    feeds = {
        "u2": rt.PlanFeed(plan, ranks=1),
        "nemotron": rt.PlanFeed(plan, ranks=3, reshard=rt.contiguous_reshard),
        "olmo": rt.PlanFeed(plan, ranks=2, reshard=rt.strided_reshard),
    }
    # Hand-written views of window 0: microbatch 0 is a0 a1 b0 b1, microbatch 1 is a2 b2 b3.
    expected_views = {
        "u2": ([["a0", "a1", "b0", "b1"]], [["a2", "b2", "b3"]]),
        "nemotron": ([["a0", "a1"], ["b0"], ["b1"]], [["a2"], ["b2"], ["b3"]]),
        "olmo": ([["a0", "b0"], ["a1", "b1"]], [["a2", "b3"], ["b2"]]),
    }
    reference_batches = list(feeds["u2"].logical_batches())
    for arm, feed in feeds.items():
        assert list(feed.logical_batches()) == reference_batches
        for microbatch in (0, 1):
            views = feed.views(plan.batch(0, microbatch))
            got = [[r.example_id for r in view.records] for view in views]
            assert got == expected_views[arm][microbatch], arm
        for batch in feed.logical_batches():
            union = sorted(
                (r for view in feed.views(batch) for r in view.records), key=lambda r: r.lane
            )
            assert tuple(union) == batch.records
        snapshots = []
        for rank in range(feed.ranks):
            recorder = rt.TraceRecorder(plan.digest, arm)
            for view in feed.iter_rank(rank):
                for record in view.records:
                    recorder.record(view.window, view.microbatch, record, rank=rank)
            snapshots.append(recorder.checkpoint(plan.regime.windows))
        assert rt.compare_trace(plan, rt.merge_checkpoints(snapshots)).status == "PASS"


def test_resharding_may_leave_a_rank_empty_on_a_partial_batch():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    views = rt.PlanFeed(plan, ranks=4).views(plan.batch(0, 1))
    assert [[r.example_id for r in view.records] for view in views] == [["a2"], ["b2"], ["b3"], []]


def test_views_that_do_not_union_back_to_the_plan_are_refused():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    batch = plan.batch(0, 0)
    a0, a1, b0, b1 = batch.records
    foreign = plan.batch(0, 1).records[0]
    with pytest.raises(rt.ReshardError, match=r"window 0 microbatch 0: .*alm_core:b1 .*0 times"):
        rt.check_reshard_union(batch, [[a0, a1], [b0]])
    with pytest.raises(rt.ReshardError, match=r"alm_core:b1 \(lane 3\) appears 2 times"):
        rt.check_reshard_union(batch, [[a0, a1, b1], [b0, b1]])
    with pytest.raises(rt.ReshardError, match="alm_core:a2, which is not in this logical batch"):
        rt.check_reshard_union(batch, [[a0, a1], [b0, b1, foreign]])
    with pytest.raises(rt.ReshardError, match="alm_core:a0 out of plan order"):
        rt.check_reshard_union(batch, [[a1, a0], [b0, b1]])

    def lossy(records, ranks):
        return rt.contiguous_reshard(records[:-1], ranks)

    with pytest.raises(rt.ReshardError, match="alm_core:b1"):
        next(rt.PlanFeed(plan, ranks=2, reshard=lossy).iter_rank(0))
    with pytest.raises(rt.ReshardError, match="returned 1 views for 2 ranks"):
        next(rt.PlanFeed(plan, ranks=2, reshard=lambda records, ranks: [records]).iter_rank(0))


# --------------------------------------------------------------------------------------------
# Observed traces and the comparator
# --------------------------------------------------------------------------------------------


def test_exact_replay_passes():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    comparison = rt.compare_trace(plan, play(plan, planned_steps(plan)))
    assert (comparison.status, comparison.checked_slots, comparison.mismatches) == ("PASS", 7, ())


def test_a_dropped_record_is_named():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    steps = planned_steps(plan)
    del steps[4]
    comparison = rt.compare_trace(plan, play(plan, steps))
    assert kinds(comparison) == [("dropped", 1, 0, 1, ("alm_core:c1",), ())]
    assert comparison.status == "FAIL"
    assert (
        "dropped at window 1 microbatch 0 lane 1: planned ['alm_core:c1']" in comparison.summary()
    )


def test_a_replaced_record_is_named():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    steps = planned_steps(plan)
    steps[4] = (1, 0, dataclasses.replace(plan.records[4], example_id="c9"))
    comparison = rt.compare_trace(plan, play(plan, steps))
    assert kinds(comparison) == [("replaced", 1, 0, 1, ("alm_core:c1",), ("alm_core:c9",))]


def test_reordered_records_are_named():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    r = plan.records
    within = planned_steps(plan)
    within[3], within[4] = within[4], within[3]
    assert kinds(rt.compare_trace(plan, play(plan, within))) == [
        ("reordered", 1, 0, 0, ("alm_core:c0",), ("alm_core:c1", "alm_core:c0"))
    ]
    # Window 1's two microbatches fed in swapped order under the trainer's own counters.
    across = planned_steps(plan)[:3] + [(1, 0, r[5]), (1, 0, r[6]), (1, 1, r[3]), (1, 1, r[4])]
    assert kinds(rt.compare_trace(plan, play(plan, across))) == [
        ("reordered", 1, 0, 0, ("alm_core:c0",), ("text_lm:t0",)),
        ("reordered", 1, 0, 1, ("alm_core:c1",), ("text_lm:t1",)),
        ("reordered", 1, 1, 0, ("text_lm:t0",), ("alm_core:c0",)),
        ("reordered", 1, 1, 1, ("text_lm:t1",), ("alm_core:c1",)),
    ]


def test_a_skipped_record_is_reported_and_never_replaced():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    c1 = plan.records[4]

    def run(refill: bool) -> rt.TraceRecorder:
        recorder = rt.TraceRecorder(plan.digest, "nemotron")
        for window, microbatch, record in planned_steps(plan):
            if record is c1:
                recorder.skip(window, microbatch, record, "longer than the arm's limit")
                if refill:  # the next example taken in its place
                    recorder.record(window, microbatch, dataclasses.replace(c1, example_id="c2"))
            else:
                recorder.record(window, microbatch, record)
        return recorder

    comparison = rt.compare_trace(plan, run(refill=False))
    assert comparison.ok and comparison.status == "FAIL"
    assert [(e.slot, e.qualified_id, e.reason) for e in comparison.skipped] == [
        ((1, 0, 1), "alm_core:c1", "longer than the arm's limit")
    ]
    assert "skipped at window 1 microbatch 0 lane 1: alm_core:c1" in comparison.summary()
    with pytest.raises(rt.ReplayMismatchError):
        comparison.raise_for_mismatch()
    comparison.raise_for_mismatch(allow_skipped=True)

    # Refilling the skipped slot with another example is a replacement, not a skip.
    refilled = rt.compare_trace(plan, run(refill=True))
    assert kinds(refilled) == [
        ("replaced", 1, 0, 1, ("alm_core:c1",), ("alm_core:c1", "alm_core:c2"))
    ]
    assert [e.qualified_id for e in refilled.skipped] == ["alm_core:c1"]


def test_a_skipped_record_consumed_at_another_slot_is_a_replacement():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    r = plan.records
    recorder = rt.TraceRecorder(plan.digest, "nemotron")
    for window, microbatch, record in planned_steps(plan)[:6]:
        if record is r[4]:
            recorder.skip(window, microbatch, record, "longer than the arm's limit")
        else:
            recorder.record(window, microbatch, record)
    # The arm retries c1 (lane 1) in window 1's second microbatch, where t1's second occurrence
    # is planned (PAIR_SEED7 order 6): c1 was skipped, never consumed, so t1 was replaced.
    recorder.record(1, 1, r[4])
    comparison = rt.compare_trace(plan, recorder)
    assert kinds(comparison) == [("replaced", 1, 1, 1, ("text_lm:t1",), ("alm_core:c1",))]
    assert "skipped at its own slot" in comparison.mismatches[0].detail
    assert [(e.slot, e.qualified_id) for e in comparison.skipped] == [((1, 0, 1), "alm_core:c1")]


def test_duplicates_wrong_fields_extra_windows_and_foreign_plans_are_named():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    r = plan.records
    twice = planned_steps(plan)
    twice.insert(4, (1, 0, r[3]))
    assert kinds(rt.compare_trace(plan, play(plan, twice))) == [
        ("duplicated", 1, 0, 0, ("alm_core:c0",), ("alm_core:c0", "alm_core:c0"))
    ]
    reseeded = planned_steps(plan)
    reseeded[3] = (1, 0, dataclasses.replace(r[3], augmentation_seed=r[3].augmentation_seed + 1))
    assert kinds(rt.compare_trace(plan, play(plan, reseeded))) == [
        ("field", 1, 0, 0, ("alm_core:c0",), ("alm_core:c0",))
    ]
    beyond = rt.compare_trace(plan, play(plan, planned_steps(plan)), through_window=1)
    assert kinds(beyond) == [
        ("unplanned", 1, 0, None, (), ("alm_core:c0", "alm_core:c1")),
        ("unplanned", 1, 1, None, (), ("text_lm:t0", "text_lm:t1")),
    ]
    other = rt.build_schedule(pair(8), PAIR_STREAMS)
    assert [
        m.kind for m in rt.compare_trace(plan, play(other, planned_steps(other))).mismatches
    ] == ["plan"]


def test_trace_json_round_trips_and_an_edited_trace_is_refused():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    snapshot = play(plan, planned_steps(plan)).checkpoint(2)
    text = snapshot.to_json()
    assert rt.TraceCheckpoint.from_json(text) == snapshot
    data = json.loads(text)
    assert data["digest"] == sha256_json({k: v for k, v in data.items() if k != "digest"})
    data["events"][4][7] = "c9"  # example ID of event 4
    with pytest.raises(rt.ReplayTraceError, match="digest mismatch"):
        rt.TraceCheckpoint.from_json(json.dumps(data))


# --------------------------------------------------------------------------------------------
# Checkpoints and restarts
# --------------------------------------------------------------------------------------------


def test_resume_at_a_checkpoint_matches_the_uninterrupted_run():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    feed = rt.PlanFeed(plan, ranks=2)
    uninterrupted = rt.TraceRecorder(plan.digest, "u2")
    consume(feed, uninterrupted, 0, 3)

    first = rt.TraceRecorder(plan.digest, "u2")
    consume(feed, first, 0, 2)
    saved = rt.TraceCheckpoint.from_json(first.checkpoint(2).to_json())
    start = rt.resume_point(plan, saved)
    resumed = rt.TraceRecorder.resume(saved)
    consume(feed, resumed, start, 3)
    final = resumed.checkpoint(3)

    assert start == 2 and final.segment_starts == (0, 2)
    assert rt.compare_trace(plan, final).status == "PASS"
    for rank in (0, 1):
        ours = [e for e in final.events if e.rank == rank]
        theirs = [e for e in uninterrupted.events if e.rank == rank]
        assert [dataclasses.replace(e, segment=0) for e in ours] == theirs
        assert {e.segment for e in ours if e.window < 2} == {0}
        assert {e.segment for e in ours if e.window >= 2} == {1}


def test_every_checkpoint_is_checked_and_a_bad_one_names_the_step():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    recorder = rt.TraceRecorder(plan.digest, "olmo")
    feed = rt.PlanFeed(plan)
    for window in range(plan.regime.windows):
        consume(feed, recorder, window, window + 1)
        assert rt.resume_point(plan, recorder.checkpoint(window + 1)) == window + 1
    steps = planned_steps(plan)
    del steps[3]
    with pytest.raises(rt.ReplayMismatchError, match=r"dropped at window 1 microbatch 0 lane 0"):
        rt.resume_point(plan, play(plan, steps).checkpoint(2))


def test_a_resume_that_restarts_the_feed_at_window_zero_is_caught():
    plan = rt.build_schedule(SINGLE, SINGLE_STREAMS)
    feed = rt.PlanFeed(plan, ranks=2)
    first = rt.TraceRecorder(plan.digest, "u2")
    consume(feed, first, 0, 2)
    resumed = rt.TraceRecorder.resume(first.checkpoint(2))
    consume(feed, resumed, 0, 3)  # the bug: ignores the resume point
    comparison = rt.compare_trace(plan, resumed.checkpoint(3))
    restarts = [m for m in comparison.mismatches if m.kind == "restart"]
    assert [(m.window, m.microbatch) for m in restarts] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert (
        restarts[0].planned_ids
        == restarts[0].observed_ids
        == (
            "alm_core:a0",
            "alm_core:a1",
            "alm_core:b0",
            "alm_core:b1",
        )
    )
    assert comparison.status == "FAIL"


def test_a_restarted_schedule_under_a_continuing_step_counter_is_caught():
    # PR #21 restores its step counter on resume but rebuilds its joint loader, so the source
    # schedule starts again from window 0 while the trainer counts on from the checkpoint.
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    first = rt.TraceRecorder(plan.digest, "olmo")
    consume(rt.PlanFeed(plan), first, 0, 1)
    resumed = rt.TraceRecorder.resume(first.checkpoint(1))
    for batch in plan.iter_batches(stop_window=1):
        for record in batch.records:
            resumed.record(1, batch.microbatch, record)
    assert kinds(rt.compare_trace(plan, resumed.checkpoint(2))) == [
        ("duplicated", 1, 0, 0, ("alm_core:c0",), ("text_lm:t0",)),
        ("duplicated", 1, 0, 1, ("alm_core:c1",), ("text_lm:t1",)),
        ("duplicated", 1, 1, 0, ("text_lm:t0",), ("text_lm:t2",)),
        ("dropped", 1, 1, 1, ("text_lm:t1",), ()),
    ]


def test_per_rank_snapshots_must_agree_to_merge():
    plan = rt.build_schedule(pair(7), PAIR_STREAMS)
    recorder = rt.TraceRecorder(plan.digest, "u2")
    with pytest.raises(rt.ReplayTraceError, match="disagree"):
        rt.merge_checkpoints([recorder.checkpoint(1), recorder.checkpoint(2)])


# --------------------------------------------------------------------------------------------
# Frozen held-out feed
# --------------------------------------------------------------------------------------------


def heldout_records() -> list[rt.HeldOutRecord]:
    """Return three synthetic held-out records; q1 carries every field."""
    return [
        rt.HeldOutRecord(
            example_id="q0",
            source="alm_edit",
            bucket="csp",
            split="test",
            prompt="Relax the structure.",
            target="Fm-3m",
            metadata={"temperature": 0.0, "max_new_tokens": 64},
        ),
        rt.HeldOutRecord(
            example_id="q1",
            source="scits_forecast",
            bucket=None,
            split="test",
            prompt="Forecast the next 3 values.",
            target=[1.5, 2.0, 2.5],
            history=[[0.0, 1.0], [0.5, 1.2]],
            metadata={"horizon": 3},
        ),
        rt.HeldOutRecord(
            example_id="q2", source="text_lm", bucket=None, split="test", prompt="Hi.", target="Hi!"
        ),
    ]


def test_frozen_heldout_feed_keeps_order_and_hides_targets_from_arms():
    records = heldout_records()
    manifest = rt.freeze_heldout(records, name="fixture")
    feed = rt.FrozenHeldOutFeed(records, manifest)
    inputs = list(feed.inputs())
    assert [i.example_id for i in inputs] == ["q0", "q1", "q2"]
    assert all(not hasattr(i, "target") for i in inputs)
    assert inputs[1].history == [[0.0, 1.0], [0.5, 1.2]]
    assert [r.target for r in feed.records()] == ["Fm-3m", [1.5, 2.0, 2.5], "Hi!"]
    entry = manifest.entries[1]
    assert entry.prompt_digest == sha256_json("Forecast the next 3 values.")
    assert entry.history_digest == sha256_json([[0.0, 1.0], [0.5, 1.2]])
    assert entry.target_digest == sha256_json([1.5, 2.0, 2.5])
    assert entry.metadata_digest == sha256_json({"horizon": 3})
    assert not feed.diagnostic
    assert rt.HeldOutManifest.from_json(manifest.to_json()) == manifest


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("prompt", "Forecast the next 4 values."),
        ("history", [[0.0, 1.0], [0.5, 1.3]]),
        ("target", [1.5, 2.0, 2.6]),
        ("metadata", {"horizon": 4}),
    ],
)
def test_an_edited_heldout_field_is_refused_by_digest(field_name, value):
    records = heldout_records()
    manifest = rt.freeze_heldout(records, name="fixture")
    records[1] = dataclasses.replace(records[1], **{field_name: value})
    with pytest.raises(rt.HeldOutDigestError) as caught:
        rt.FrozenHeldOutFeed(records, manifest)
    assert caught.value.problems == (("scits_forecast:q1", field_name),)


def test_heldout_order_membership_split_and_in_place_edits_are_refused():
    manifest = rt.freeze_heldout(heldout_records(), name="fixture")
    swapped = heldout_records()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(rt.HeldOutDigestError) as caught:
        rt.FrozenHeldOutFeed(swapped, manifest)
    assert caught.value.problems == (
        ("position 0: expected alm_edit/csp:q0, got scits_forecast:q1", "order"),
        ("position 1: expected scits_forecast:q1, got alm_edit/csp:q0", "order"),
    )
    with pytest.raises(rt.HeldOutDigestError) as caught:
        rt.FrozenHeldOutFeed(heldout_records()[:2], manifest)
    assert caught.value.problems == (("text_lm:q2", "membership"),)
    resplit = heldout_records()
    resplit[0] = dataclasses.replace(resplit[0], split="validation")
    with pytest.raises(rt.HeldOutDigestError) as caught:
        rt.FrozenHeldOutFeed(resplit, manifest)
    assert caught.value.problems == (("alm_edit/csp:q0", "identity"),)

    records = heldout_records()
    feed = rt.FrozenHeldOutFeed(records, manifest)
    records[0].metadata["temperature"] = 0.7  # inference-time metadata edited after freezing
    with pytest.raises(rt.HeldOutDigestError) as caught:
        list(feed.inputs())
    assert caught.value.problems == (("alm_edit/csp:q0", "metadata"),)


def test_an_edited_heldout_manifest_is_refused():
    data = json.loads(rt.freeze_heldout(heldout_records(), name="fixture").to_json())
    data["entries"][0][4] = sha256_json("Relax the structure!")  # prompt digest of q0
    with pytest.raises(rt.ReplayTraceError, match="digest mismatch"):
        rt.HeldOutManifest.from_json(json.dumps(data))


# --------------------------------------------------------------------------------------------
# Length preflight
# --------------------------------------------------------------------------------------------


def preflight_items() -> list[rt.LengthItem]:
    """Return four synthetic examples: 3, 6, 1 and 4 words (13, 27, 3 and 18 characters)."""
    return [
        rt.LengthItem("e0", "alm_core", None, {"text": "one two three"}),
        rt.LengthItem("e1", "alm_edit", "csp", {"text": "one two three four five six"}),
        rt.LengthItem("e2", "alm_edit", "csp", {"text": "one"}),
        rt.LengthItem("e3", "scits_qa", None, {"text": "one two three four"}),
    ]


def test_length_preflight_reports_every_misfit_and_coverage_without_truncating():
    items = preflight_items()
    original = copy.deepcopy([item.payload for item in items])
    seen: dict[str, list[str]] = {"u2": [], "nemotron": [], "olmo": []}

    def length(arm, measure):
        def length_fn(payload):
            seen[arm].append(payload["text"])
            return measure(payload["text"])

        return length_fn

    budgets = [
        # words plus two role delimiters, characters, two positions per word
        rt.ArmLengthBudget("u2", length("u2", lambda t: len(t.split()) + 2), 6),
        rt.ArmLengthBudget("nemotron", length("nemotron", len), 20, unit="characters"),
        rt.ArmLengthBudget("olmo", length("olmo", lambda t: 2 * len(t.split())), 6),
    ]
    report = rt.preflight_lengths(items, budgets)

    assert [(m.arm, m.qualified_id, m.length, m.limit) for m in report.misfits] == [
        ("u2", "alm_edit/csp:e1", 8, 6),
        ("nemotron", "alm_edit/csp:e1", 27, 20),
        ("olmo", "alm_edit/csp:e1", 12, 6),
        ("olmo", "scits_qa:e3", 8, 6),
    ]
    assert [(c.arm, c.fitting, c.total, c.by_source) for c in report.coverage] == [
        ("u2", 3, 4, (("alm_core", 1, 1), ("alm_edit/csp", 1, 2), ("scits_qa", 1, 1))),
        ("nemotron", 3, 4, (("alm_core", 1, 1), ("alm_edit/csp", 1, 2), ("scits_qa", 1, 1))),
        ("olmo", 2, 4, (("alm_core", 1, 1), ("alm_edit/csp", 1, 2), ("scits_qa", 0, 1))),
    ]
    assert not report.passed
    assert "olmo: 2/4 fit (50.0%)" in report.summary()
    assert "nemotron: alm_edit/csp:e1 needs 27 characters, limit 20" in report.summary()
    full = [payload["text"] for payload in original]
    assert seen == {"u2": full, "nemotron": full, "olmo": full}
    assert [item.payload for item in items] == original


def test_a_common_reduced_subset_is_labelled_diagnostic():
    report = rt.preflight_lengths(
        preflight_items(), [rt.ArmLengthBudget("olmo", lambda p: 2 * len(p["text"].split()), 6)]
    )
    subset = report.reduced_subset("olmo context limit")
    assert subset.label == "DIAGNOSTIC" and subset.counts_as_heldout is False
    assert subset.members == (("alm_core", None, "e0"), ("alm_edit", "csp", "e2"))
    assert subset.excluded == (("alm_edit", "csp", "e1"), ("scits_qa", None, "e3"))
    with pytest.raises(rt.ReplayTraceError, match="labelled 'DIAGNOSTIC'"):
        rt.DiagnosticSubset(subset.members, subset.excluded, "reason", label="HELDOUT")

    records = heldout_records()
    feed = rt.FrozenHeldOutFeed(records, rt.freeze_heldout(records, name="fixture"))
    keep = rt.DiagnosticSubset(
        members=(records[0].identity, records[2].identity),
        excluded=(records[1].identity,),
        reason="nemotron context limit",
    )
    reduced = feed.restricted_to(keep)
    assert reduced.diagnostic and reduced.manifest.name == "fixture:diagnostic"
    assert [i.example_id for i in reduced.inputs()] == ["q0", "q2"]
    assert not feed.diagnostic


def test_length_functions_must_return_integer_lengths():
    with pytest.raises(rt.ReplayTraceError, match="expected an integer >= 0"):
        rt.preflight_lengths(preflight_items(), [rt.ArmLengthBudget("u2", lambda p: 3.5, 6)])


# --------------------------------------------------------------------------------------------
# Import hygiene
# --------------------------------------------------------------------------------------------


def test_the_module_and_the_reference_seam_import_no_heavy_dependencies():
    script = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        import src.data.replay_trace as rt
        regime = rt.RegimeSpec(name="r", seed=1, weights=(("text_lm", 1.0),), windows=2)
        plan = rt.build_schedule(regime, {"text_lm": [["t0", "t1"]]})
        assert len(plan) == 2
        heavy = ("torch", "transformers", "numpy", "datasets", "webdataset", "src.training")
        print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] in heavy
                                or m.startswith("src.training"))))
        """
    )
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(REPO_ROOT)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []
