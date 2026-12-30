"""Cost accounting for the PR #21 benchmark: measured allocation segments,
devices versus tiles, throughput, budget selection and no duplicated joint cost.

Every expected value is computed by hand in the test from the spec formula
``node-hours = sum(allocated_nodes * elapsed_seconds) / 3600`` over
non-overlapping allocation segments. Seconds are chosen so that most hours are
exact binary fractions; where a division by 3600 is not exact the comparison
uses ``rel=1e-12`` because the arithmetic is float64 on exact integer seconds.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from src.benchmark import costs
from src.benchmark.olmo_reference import check_publishable

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
DEVICES = 6  # Aurora: six physical GPUs per node
TILES = 2  # two tiles per GPU
SIX_TASKS = ("alm_core", "alm_edit", "scits_qa", "scits_forecast", "kegg_qa", "dream_expr")


def _segment(segment_id, allocation_id, start, end, nodes, **overrides):
    fields = {
        "run_id": "run-a",
        "job_id": f"job-{allocation_id}",
        "allocation_id": allocation_id,
        "segment_id": segment_id,
        "start_s": start,
        "end_s": end,
        "nodes": nodes,
        "devices_per_node": DEVICES,
        "tiles_per_device": TILES,
        "ranks": nodes * DEVICES,
    }
    fields.update(overrides)
    return costs.AllocationSegment(**fields)


def _oracle_segments(**overrides):
    # Spec oracle: 2 nodes x 1800 s + 1 node x 900 s.
    return [
        _segment("seg-1", "alloc-1", 1000, 2800, 2, **overrides),
        _segment("seg-2", "alloc-2", 5000, 5900, 1, **overrides),
    ]


# ----------------------------------------------------------- allocation totals


def test_spec_oracle_node_accelerator_and_tile_hours():
    totals = costs.allocation_totals(_oracle_segments())
    assert totals.node_hours == (2 * 1800 + 1 * 900) / 3600 == 1.25
    assert totals.accelerator_hours == 1.25 * 6 == 7.5
    assert totals.tile_hours == 7.5 * 2 == 15.0
    assert totals.allocated_seconds == 1800 + 900
    assert (totals.allocations, totals.segments) == (2, 2)
    assert totals.queue_delay_s is None
    assert (totals.retry_node_hours, totals.interrupted_node_hours) == (0.0, 0.0)


@pytest.mark.parametrize("ranks", [1, 6, 12])
@pytest.mark.parametrize("tiles", [1, 2])
def test_ranks_and_tiles_never_change_node_or_accelerator_hours(ranks, tiles):
    totals = costs.allocation_totals(_oracle_segments(ranks=ranks, tiles_per_device=tiles))
    assert (totals.node_hours, totals.accelerator_hours) == (1.25, 7.5)
    assert totals.tile_hours == 7.5 * tiles


def test_accelerator_hours_follow_physical_devices_per_node():
    totals = costs.allocation_totals(_oracle_segments(devices_per_node=4))
    assert totals.node_hours == 1.25
    assert totals.accelerator_hours == 1.25 * 4 == 5.0
    assert totals.tile_hours == 5.0 * 2


def test_overlapping_segments_of_one_allocation_are_counted_once():
    # Two telemetry segments of the same 2-node allocation overlap by 900 s:
    # the union is 0..2700 s, so 2 * 2700 / 3600 = 1.5, not 2 * 3600 / 3600 = 2.0.
    segments = [
        _segment("seg-1", "alloc-1", 0, 1800, 2),
        _segment("seg-2", "alloc-1", 900, 2700, 2),
    ]
    totals = costs.allocation_totals(segments)
    assert totals.node_hours == 1.5
    assert totals.accelerator_hours == 1.5 * 6
    assert totals.allocated_seconds == 2700
    assert (totals.allocations, totals.segments) == (1, 2)


def test_touching_segments_and_nested_segments_are_not_double_counted():
    segments = [
        _segment("seg-1", "alloc-1", 0, 900, 1),
        _segment("seg-2", "alloc-1", 900, 1800, 1),
        _segment("seg-3", "alloc-1", 100, 200, 1),  # nested inside seg-1
    ]
    assert costs.allocation_totals(segments).node_hours == 1800 / 3600 == 0.5


def test_distinct_allocations_add_even_when_simultaneous():
    segments = [
        _segment("seg-1", "alloc-1", 0, 1800, 1),
        _segment("seg-2", "alloc-2", 0, 1800, 1),
    ]
    assert costs.allocation_totals(segments).node_hours == 2 * 1800 / 3600 == 1.0


def test_identical_duplicate_segment_is_deduplicated():
    once = costs.allocation_totals(_oracle_segments())
    twice = costs.allocation_totals(_oracle_segments() + _oracle_segments())
    assert twice == once


def test_conflicting_duplicate_segment_is_refused():
    segments = [
        _segment("seg-1", "alloc-1", 0, 1800, 2),
        _segment("seg-1", "alloc-1", 0, 2700, 2),
    ]
    with pytest.raises(costs.CostLedgerError, match="twice with different fields"):
        costs.allocation_totals(segments)


def test_allocation_shape_must_be_constant():
    segments = [
        _segment("seg-1", "alloc-1", 0, 900, 2),
        _segment("seg-2", "alloc-1", 900, 1800, 1),
    ]
    with pytest.raises(costs.CostLedgerError, match="different node, device or tile"):
        costs.allocation_totals(segments)


def test_retries_and_interrupted_work_stay_inside_the_totals():
    segments = [
        _segment("seg-1", "alloc-1", 0, 900, 1, outcome="interrupted"),
        _segment("seg-2", "alloc-2", 1000, 2800, 1, attempt=2),
        _segment("seg-3", "alloc-3", 3000, 3450, 2, attempt=3, outcome="failed"),
    ]
    totals = costs.allocation_totals(segments)
    # 900 + 1800 + 2 * 450 node-seconds.
    assert totals.node_hours == (900 + 1800 + 900) / 3600 == 1.0
    assert totals.interrupted_node_hours == (900 + 2 * 450) / 3600 == 0.5
    assert totals.retry_node_hours == (1800 + 2 * 450) / 3600 == 0.75


def test_queue_delay_is_reported_separately_and_once_per_allocation():
    delays = {"seg-1": 600, "seg-2": 300, "seg-3": 300}  # seg-3 repeats alloc-2's delay

    def segments(with_delay):
        return [
            _segment(
                sid, alloc, start, end, nodes, queue_delay_s=delays[sid] if with_delay else None
            )
            for sid, alloc, start, end, nodes in (
                ("seg-1", "alloc-1", 1000, 2800, 2),
                ("seg-2", "alloc-2", 5000, 5900, 1),
                ("seg-3", "alloc-2", 6000, 6900, 1),
            )
        ]

    totals, without = (
        costs.allocation_totals(segments(True)),
        costs.allocation_totals(segments(False)),
    )
    assert totals.queue_delay_s == 600 + 300
    assert without.queue_delay_s is None
    # Queue delay never enters the hours: 2 x 1800 + 900 + 900 node-seconds either way.
    assert totals.node_hours == without.node_hours == (2 * 1800 + 900 + 900) / 3600 == 1.5
    assert totals.accelerator_hours == without.accelerator_hours == 1.5 * 6
    conflicting = [
        *segments(True)[:2],
        _segment("seg-3", "alloc-2", 6000, 6900, 1, queue_delay_s=5),
    ]
    with pytest.raises(costs.CostLedgerError, match="conflicting queue delays"):
        costs.allocation_totals(conflicting)


@pytest.mark.parametrize(
    ("start", "end", "reason"),
    [
        (None, 1800, "lacks a measured start or end"),
        (0, None, "lacks a measured start or end"),
        (1800, 1800, "nonpositive measured duration"),
        (1800, 900, "nonpositive measured duration"),
    ],
)
def test_missing_telemetry_blocks_the_ledger(start, end, reason):
    segment = _segment("seg-1", "alloc-1", start, end, 1)
    ledger = costs.build_run_ledger("run-a", [segment])
    assert ledger.status == costs.BLOCKED
    assert ledger.totals is None
    assert any(reason in item for item in ledger.reasons)
    with pytest.raises(costs.CostLedgerError):
        costs.allocation_totals([segment])


def test_a_run_without_segments_is_blocked_not_zero():
    ledger = costs.build_run_ledger("run-a", [])
    assert ledger.status == costs.BLOCKED
    assert ledger.totals is None
    assert "missing telemetry" in ledger.reasons[0]
    with pytest.raises(costs.CostLedgerError, match="no measured totals"):
        costs.combined_totals([ledger])


def test_a_segment_of_another_run_is_refused():
    with pytest.raises(costs.CostLedgerError, match="belongs to another run"):
        costs.build_run_ledger("run-b", _oracle_segments())


@pytest.mark.parametrize(
    "field_overrides",
    [
        {"job_id": "a/b"},
        {"allocation_id": "alloc 1"},
        {"segment_id": ""},
        {"nodes": 0},
        {"nodes": True},
        {"devices_per_node": 1.0},
        {"queue_delay_s": -1},
        {"outcome": "retried"},
        {"attempt": 0},
        {"start_s": float("nan")},
    ],
)
def test_segment_fields_are_validated(field_overrides):
    fields = {**_segment("seg-1", "alloc-1", 0, 900, 1).record(), **field_overrides}
    with pytest.raises(costs.CostLedgerError):
        costs.AllocationSegment(**fields)


def test_segment_record_round_trips_and_refuses_unknown_keys():
    segment = _oracle_segments()[0]
    assert costs.AllocationSegment.from_record(segment.record()) == segment
    with pytest.raises(costs.CostLedgerError, match="unknown segment fields"):
        costs.AllocationSegment.from_record({**segment.record(), "hostname": "x"})


# ----------------------------------------------------------------- phases


def _phase_ledger(profiler=True):
    segment = _segment("seg-1", "alloc-1", 0, 1800, 2)
    intervals = [
        costs.PhaseInterval("seg-1", "cold_setup", 0, 120),
        costs.PhaseInterval("seg-1", "backbone", 120, 1320, task="alm_core"),
        costs.PhaseInterval("seg-1", "task_decoder", 1320, 1500, task="kegg_qa"),
        costs.PhaseInterval("seg-1", "checkpoint_io", 1600, 1700),
    ]
    if profiler:
        intervals += [
            costs.PhaseInterval("seg-1", "backbone", 200, 800, kind="profiler"),
            costs.PhaseInterval("seg-1", "backbone", 500, 1100, kind="profiler"),
        ]
    return costs.build_run_ledger("run-a", [segment], intervals)


def test_phase_seconds_and_unassigned_overhead():
    ledger = _phase_ledger()
    assert ledger.status == costs.PASS
    seconds = ledger.phase_seconds
    assert (seconds["cold_setup"], seconds["backbone"]) == (120, 1200)
    assert (seconds["task_decoder"], seconds["checkpoint_io"]) == (180, 100)
    # 1800 s minus 120 + 1200 + 180 + 100 assigned seconds.
    assert seconds[costs.UNASSIGNED_PHASE] == 1800 - 1600 == 200
    assert set(seconds) == {*costs.PHASES, costs.UNASSIGNED_PHASE}
    hours = ledger.phase_node_hours
    assert hours["backbone"] == pytest.approx(2 * 1200 / 3600, rel=1e-12)
    assert hours[costs.UNASSIGNED_PHASE] == pytest.approx(2 * 200 / 3600, rel=1e-12)
    assert sum(hours.values()) == pytest.approx(1.0, rel=1e-12)


def test_profiler_events_are_reported_apart_from_wall_time():
    with_profiler, without = _phase_ledger(), _phase_ledger(profiler=False)
    assert with_profiler.totals == without.totals
    assert with_profiler.phase_seconds == without.phase_seconds
    # Overlapping events sum to 600 + 600 s but cover only 200..1100 s.
    assert with_profiler.profiler_seconds["backbone"] == 1200
    assert with_profiler.profiler_coverage == 900 / 1800 == 0.5
    assert without.profiler_coverage is None


def test_overlapping_wall_intervals_are_refused():
    segment = _segment("seg-1", "alloc-1", 0, 1800, 1)
    intervals = [
        costs.PhaseInterval("seg-1", "backbone", 0, 1000),
        costs.PhaseInterval("seg-1", "communication", 900, 1200),
    ]
    with pytest.raises(costs.CostLedgerError, match="kind='profiler'"):
        costs.build_run_ledger("run-a", [segment], intervals)


@pytest.mark.parametrize(
    ("interval", "message"),
    [
        (lambda: costs.PhaseInterval("seg-1", "backbone", 1700, 1900), "outside its segment"),
        (lambda: costs.PhaseInterval("seg-9", "backbone", 0, 10), "unknown segment"),
    ],
)
def test_wall_intervals_must_lie_inside_a_known_segment(interval, message):
    segment = _segment("seg-1", "alloc-1", 0, 1800, 1)
    with pytest.raises(costs.CostLedgerError, match=message):
        costs.build_run_ledger("run-a", [segment], [interval()])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"phase": "forward"},
        {"phase": costs.UNASSIGNED_PHASE},
        {"phase": "backbone", "task": costs.SHARED_ATTRIBUTION},
        {"phase": "backbone", "kind": "estimate"},
        {"phase": "backbone", "end_s": 0},
    ],
)
def test_phase_interval_fields_are_validated(kwargs):
    fields = {"segment_id": "seg-1", "start_s": 0, "end_s": 10, **kwargs}
    with pytest.raises(costs.CostLedgerError):
        costs.PhaseInterval(**fields)


# ------------------------------------------------- one ledger per joint run


def _joint_ledger():
    # One 2-node joint run of 3600 s: 2.0 node-hours and 12.0 accelerator-hours.
    segment = _segment("seg-joint", "alloc-joint", 0, 3600, 2, run_id="joint-run")
    intervals = [
        costs.PhaseInterval("seg-joint", "backbone", 300 * i, 300 * (i + 1), task=task)
        for i, task in enumerate(SIX_TASKS)
    ]
    intervals.append(costs.PhaseInterval("seg-joint", "backbone", 1800, 2100, task="text_lm"))
    intervals.append(costs.PhaseInterval("seg-joint", "validation", 2100, 2400))
    return costs.build_run_ledger("joint-run", [segment], intervals)


def test_joining_six_task_results_preserves_both_totals():
    ledger = _joint_ledger()
    joined = costs.join_task_results(ledger, SIX_TASKS)
    assert (joined["node_hours"], joined["accelerator_hours"]) == (2.0, 12.0)
    assert [row["task"] for row in joined["rows"]] == list(SIX_TASKS)
    assert {row["run_id"] for row in joined["rows"]} == {"joint-run"}
    exclusive = 2 * 300 / 3600  # nodes * seconds / 3600 per task
    for row in joined["rows"]:
        assert row["exclusive_node_hours"] == pytest.approx(exclusive, rel=1e-12)
        assert row["exclusive_accelerator_hours"] == pytest.approx(exclusive * 6, rel=1e-12)
    assert joined["other_sources"] == pytest.approx({"text_lm": exclusive}, rel=1e-12)
    # 3600 s minus seven tagged 300 s intervals is shared overhead (validation included).
    assert joined["shared_node_hours"] == pytest.approx(2 * (3600 - 7 * 300) / 3600, rel=1e-12)
    parts = sum(row["exclusive_node_hours"] for row in joined["rows"])
    parts += sum(joined["other_sources"].values()) + joined["shared_node_hours"]
    assert parts == pytest.approx(2.0, rel=1e-12)
    accelerator_parts = sum(row["exclusive_accelerator_hours"] for row in joined["rows"])
    accelerator_parts += sum(joined["other_sources_accelerator_hours"].values())
    accelerator_parts += joined["shared_accelerator_hours"]
    assert accelerator_parts == pytest.approx(12.0, rel=1e-12)
    assert sum(ledger.task_attribution.values()) == pytest.approx(2.0, rel=1e-12)


def test_six_task_records_of_one_joint_run_are_never_charged_six_times():
    ledger = _joint_ledger()
    # Six task rows each pointing at the same joint ledger.
    totals = costs.combined_totals([ledger] * len(SIX_TASKS))
    assert (totals.node_hours, totals.accelerator_hours) == (2.0, 12.0)
    assert (totals.allocations, totals.segments) == (1, 1)


def test_join_refuses_duplicate_or_reserved_task_names():
    ledger = _joint_ledger()
    with pytest.raises(costs.CostLedgerError, match="unique"):
        costs.join_task_results(ledger, ["alm_core", "alm_core"])
    with pytest.raises(costs.CostLedgerError, match="unique"):
        costs.join_task_results(ledger, [costs.SHARED_ATTRIBUTION])


def test_runs_sharing_one_physical_allocation_count_it_once():
    first = costs.build_run_ledger(
        "run-a", [_segment("seg-a", "alloc-1", 0, 1800, 1, run_id="run-a")]
    )
    second = costs.build_run_ledger(
        "run-b", [_segment("seg-b", "alloc-1", 900, 2700, 1, run_id="run-b")]
    )
    # Union of 0..1800 and 900..2700 on one node is 2700 s.
    assert costs.combined_totals([first, second]).node_hours == 2700 / 3600 == 0.75


# ------------------------------------------------------- cache amortization


def _ledger(run_id, seconds, nodes=1):
    segment = _segment(f"seg-{run_id}", f"alloc-{run_id}", 0, seconds, nodes, run_id=run_id)
    return costs.build_run_ledger(run_id, [segment])


def test_cache_amortization_charges_the_cache_once():
    ledgers = {
        "cache": _ledger("cache", 3600),  # 1.0 node-hour of offline features
        "run-1": _ledger("run-1", 1800),  # 0.5
        "run-2": _ledger("run-2", 900),  # 0.25
    }
    rows = costs.amortized_costs(ledgers, [costs.CacheShare("cache", ("run-1", "run-2"))])
    assert rows["run-1"]["marginal_node_hours"] == 0.5
    assert rows["run-1"]["cache_share_node_hours"] == 1.0 / 2
    assert rows["run-1"]["fully_loaded_node_hours"] == 0.5 + 0.5
    assert rows["run-2"]["fully_loaded_node_hours"] == 0.25 + 0.5
    assert rows["run-2"]["fully_loaded_accelerator_hours"] == (0.25 + 0.5) * 6
    assert rows["cache"]["role"] == "cache"
    assert rows["cache"]["fully_loaded_node_hours"] == 0.0
    assert rows["cache"]["allocated_to"] == ["run-1", "run-2"]
    assert sum(row["fully_loaded_node_hours"] for row in rows.values()) == 1.0 + 0.5 + 0.25
    assert all(row["rule"] == costs.AMORTIZATION_RULE for row in rows.values())
    unshared = costs.amortized_costs(ledgers)
    assert unshared["run-1"]["fully_loaded_node_hours"] == 0.5


def test_cache_shares_are_validated():
    ledgers = {"cache": _ledger("cache", 3600), "run-1": _ledger("run-1", 1800)}
    share = costs.CacheShare("cache", ("run-1",))
    with pytest.raises(costs.CostLedgerError, match="allocated twice"):
        costs.amortized_costs(ledgers, [share, share])
    with pytest.raises(costs.CostLedgerError, match="has no ledger"):
        costs.amortized_costs(ledgers, [costs.CacheShare("cache", ("run-9",))])
    with pytest.raises(costs.CostLedgerError, match="must not include the cache"):
        costs.CacheShare("cache", ("cache",))
    with pytest.raises(costs.CostLedgerError, match="nonempty tuple"):
        costs.CacheShare("cache", ["run-1"])
    with pytest.raises(costs.CostLedgerError, match="does not match"):
        costs.amortized_costs({"other": ledgers["run-1"]})


# ------------------------------------------------------------ ratios, money


def test_ratio_is_candidate_over_olmo():
    assert costs.ratio(3.0, 1.5) == costs.Ratio(2.0, costs.DEFINED, "candidate / OLMo")
    # Throughput speedup in the same direction: 30 vs 10 examples/s is 3.0x.
    assert costs.ratio(30, 10).value == 3.0
    assert costs.ratio(0.0, 2.0).value == 0.0


@pytest.mark.parametrize(
    ("candidate", "reference", "reason"),
    [
        (1.0, 0.0, "zero OLMo denominator"),
        (1.0, 0, "zero OLMo denominator"),
        (1.0, None, "missing OLMo denominator"),
        (None, 1.0, "missing candidate value"),
        (float("nan"), 1.0, "nonfinite candidate value"),
        (1.0, float("inf"), "nonfinite OLMo denominator"),
    ],
)
def test_ratio_with_missing_or_zero_denominator_is_undefined(candidate, reference, reason):
    result = costs.ratio(candidate, reference)
    assert (result.value, result.status, result.reason) == (None, costs.UNDEFINED, reason)


def test_ratio_refuses_non_numbers():
    with pytest.raises(costs.CostLedgerError):
        costs.ratio(True, 1.0)


def test_money_is_unavailable_without_a_documented_rate():
    totals = _joint_ledger().totals
    cost = costs.apply_rate(totals, None)
    assert (cost.amount, cost.status) == (None, costs.UNAVAILABLE)
    no_hours = costs.apply_rate(
        None, costs.Rate("USD", "node_hour", 3.0, "rate card", "2026-12-01")
    )
    assert (no_hours.amount, no_hours.status) == (None, costs.UNAVAILABLE)


def test_a_documented_rate_is_applied_once_to_the_matching_hours():
    totals = _joint_ledger().totals  # 2.0 node-hours, 12.0 accelerator-hours
    node_rate = costs.Rate("USD", "node_hour", 3.0, "documented rate card", "2026-12-01")
    cost = costs.apply_rate(totals, node_rate)
    assert cost.amount == 2.0 * 3.0 == 6.0  # not 6 tasks x 6.0, not plus device charges
    assert (cost.currency, cost.unit, cost.status) == ("USD", "node_hour", costs.AVAILABLE)
    assert (cost.source, cost.date) == ("documented rate card", "2026-12-01")
    device_rate = costs.Rate("EUR", "accelerator_hour", 0.25, "documented rate card", "2026-12-01")
    assert costs.apply_rate(totals, device_rate).amount == 12.0 * 0.25 == 3.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"currency": "usd"},
        {"unit": "tile_hour"},
        {"amount": -1.0},
        {"source": " "},
        {"date": "2026-13-01"},
        {"date": "Dec 2026"},
    ],
)
def test_rates_are_validated(kwargs):
    fields = {
        "currency": "USD",
        "unit": "node_hour",
        "amount": 1.0,
        "source": "documented rate card",
        "date": "2026-12-01",
        **kwargs,
    }
    with pytest.raises(costs.CostLedgerError):
        costs.Rate(**fields)


# ------------------------------------------------- throughput and latency


def test_latency_percentiles_use_nearest_rank_after_warmup():
    values = list(range(1, 21))
    random.Random(7).shuffle(values)
    summary = costs.latency_percentiles([100.0, 100.0, *values], warmup=2)
    # n = 20: p50 is the ceil(0.50 * 20) = 10th value, p95 the ceil(0.95 * 20) = 19th.
    assert summary == {"n": 20, "warmup": 2, "p50": 10, "p95": 19}
    # n = 5: ranks ceil(2.5) = 3 and ceil(4.75) = 5.
    assert costs.latency_percentiles([5, 1, 3, 2, 4]) == {"n": 5, "warmup": 0, "p50": 3, "p95": 5}
    assert costs.latency_percentiles([0.5]) == {"n": 1, "warmup": 0, "p50": 0.5, "p95": 0.5}
    assert costs.latency_percentiles([1.0], warmup=3) == {
        "n": 0,
        "warmup": 1,
        "p50": None,
        "p95": None,
    }
    with pytest.raises(costs.CostLedgerError):
        costs.latency_percentiles([-1.0])


def test_inference_summary_with_zero_successes():
    summary = costs.inference_summary(
        attempted=10,
        successes=0,
        latencies=[0.2, 0.4, 0.6, 0.8],
        eval_node_hours=0.5,
        wall_s=100.0,
    )
    assert summary["status"] == costs.PASS
    assert summary["examples_per_s"] == 10 / 100.0
    assert summary["cost_per_1000_attempted"] == 0.5 * 1000 / 10 == 50.0
    assert summary["cost_per_success"] is None
    assert summary["undefined"] == {"cost_per_success": "zero successful results"}
    assert (summary["p50_s"], summary["p95_s"]) == (0.4, 0.8)


def test_inference_summary_with_successes():
    summary = costs.inference_summary(
        attempted=8, successes=4, latencies=[1.0] * 8, eval_node_hours=0.25, wall_s=16.0, warmup=2
    )
    assert summary["cost_per_success"] == 0.25 / 4
    assert summary["cost_per_1000_attempted"] == 0.25 * 1000 / 8
    assert (summary["successes_per_s"], summary["latency_samples"]) == (4 / 16.0, 6)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"latencies": None}, "missing latency telemetry"),
        ({"eval_node_hours": None}, "missing dedicated evaluation node-hours"),
        ({"wall_s": None}, "missing evaluation wall time"),
        ({"wall_s": 0.0}, "zero evaluation wall time"),
        ({"attempted": 0, "successes": 0}, "no attempted cases"),
    ],
)
def test_inference_summary_without_telemetry_is_blocked(kwargs, reason):
    fields = {
        "attempted": 4,
        "successes": 2,
        "latencies": [0.1, 0.2],
        "eval_node_hours": 0.5,
        "wall_s": 10.0,
        **kwargs,
    }
    summary = costs.inference_summary(**fields)
    assert summary["status"] == costs.BLOCKED
    assert reason in summary["reasons"]


def test_inference_summary_refuses_more_successes_than_attempts():
    with pytest.raises(costs.CostLedgerError):
        costs.inference_summary(
            attempted=1, successes=2, latencies=[1.0], eval_node_hours=1.0, wall_s=1.0
        )


# ------------------------------------------------------- budget selection


def _curve():
    return [
        costs.CheckpointPoint(2000, 2.0, True, 0.70),
        costs.CheckpointPoint(500, 0.5, True, 0.40),
        costs.CheckpointPoint(1500, 1.5, False),
        costs.CheckpointPoint(1000, 1.0, True, 0.50),
    ]


@pytest.mark.parametrize(
    ("budget", "step"),
    [
        (1.75, 1000),  # 1500 was never evaluated and 2000 is above the budget
        (1.0, 1000),  # exactly at the budget
        (2.0, 2000),
        (9.0, 2000),  # never extrapolated beyond the last evaluated point
        (0.75, 500),
        (0.25, None),  # never reached
    ],
)
def test_budget_selects_the_latest_evaluated_checkpoint_at_or_below_it(budget, step):
    chosen = costs.select_checkpoint(_curve(), budget)
    if step is None:
        assert chosen is None
    else:
        assert chosen in _curve()
        assert chosen is not None and chosen.step == step


def test_hours_to_threshold_and_unreached_thresholds():
    assert costs.hours_to_threshold(_curve(), 0.45, higher_is_better=True) == 1.0
    assert costs.hours_to_threshold(_curve(), 0.70, higher_is_better=True) == 2.0
    assert costs.hours_to_threshold(_curve(), 0.90, higher_is_better=True) is None
    losses = [
        costs.CheckpointPoint(100, 0.25, True, 3.0),
        costs.CheckpointPoint(200, 0.5, True, 1.0),
    ]
    assert costs.hours_to_threshold(losses, 2.0, higher_is_better=False) == 0.5
    assert costs.hours_to_threshold(losses, 0.5, higher_is_better=False) is None


def test_checkpoint_curves_are_validated():
    with pytest.raises(costs.CostLedgerError, match="listed twice"):
        costs.select_checkpoint([*_curve(), costs.CheckpointPoint(500, 0.5, True, 0.4)], 1.0)
    with pytest.raises(costs.CostLedgerError, match="must not decrease"):
        costs.select_checkpoint(
            [costs.CheckpointPoint(1, 2.0, True, 0.1), costs.CheckpointPoint(2, 1.0, True, 0.2)],
            3.0,
        )
    with pytest.raises(costs.CostLedgerError, match="unevaluated"):
        costs.CheckpointPoint(1, 1.0, False, 0.5)


def test_pareto_front_keeps_nondominated_points():
    points = [
        ("a", 1.0, 0.5),
        ("b", 2.0, 0.7),
        ("c", 2.5, 0.6),  # dominated by b
        ("d", 1.0, 0.4),  # dominated by a
        ("e", 3.0, 0.7),  # dominated by b (same quality, more cost)
    ]
    assert costs.pareto_front(points) == ("a", "b")
    # Lower-is-better quality (for example a loss) flips the quality axis.
    assert costs.pareto_front(points, higher_is_better=False) == ("d",)
    assert costs.pareto_front([("x", 1.0, 0.5), ("y", 1.0, 0.5)]) == ("x", "y")
    with pytest.raises(costs.CostLedgerError, match="unique"):
        costs.pareto_front([("x", 1.0, 0.5), ("x", 2.0, 0.6)])


# ------------------------------------------- records, reconciliation, imports


def test_scheduler_reconciliation():
    totals = costs.allocation_totals(_oracle_segments())
    assert costs.reconcile_scheduler(totals, 1.25)[0] == costs.PASS
    assert costs.reconcile_scheduler(totals, 1.26)[0] == costs.PASS  # within 1%
    status, reason = costs.reconcile_scheduler(totals, 1.5)
    assert status == costs.FAIL and "fall short of" in reason
    assert costs.reconcile_scheduler(totals, None)[0] == costs.BLOCKED


def test_public_record_is_json_safe_and_publishable():
    record = _joint_ledger().public_record()
    text = json.dumps(record, allow_nan=False, sort_keys=True)
    assert record["schema"] == costs.COST_SCHEMA
    assert record["totals"]["node_hours"] == 2.0
    check_publishable(record)
    assert json.loads(text) == record
    blocked = costs.build_run_ledger("run-a", []).public_record()
    assert blocked["status"] == costs.BLOCKED and blocked["totals"] is None
    check_publishable(blocked)


def test_importing_costs_stays_light(tmp_path):
    code = textwrap.dedent(
        f"""
        import json
        import sys

        sys.path.insert(0, {str(REPO)!r})
        from src.benchmark import costs

        print(json.dumps(sorted(sys.modules)))
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    modules = {name.split(".")[0] for name in json.loads(result.stdout.splitlines()[-1])}
    assert not {"torch", "transformers", "yaml", "numpy", "omegaconf", "hydra"} & modules
