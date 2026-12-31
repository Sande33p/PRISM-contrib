"""Measured cost ledger for the PR #21 three-arm benchmark.

Node-hours are ``sum(allocated_nodes * elapsed_seconds) / 3600`` over
non-overlapping allocation segments. Physical accelerator-hours are computed the
same way with devices per node, and tile-hours are reported separately; rank
counts never change any total. An allocation is one physical set of nodes, so
overlapping segments of one allocation are merged by time union and counted
once, while different allocations add. Queue delay is kept apart from the
hours. Retried and interrupted work stays inside the totals and is also
reported on its own.

Phases are additive wall intervals on an allocation's timeline, and the time no
wall interval covers is ``unassigned_overhead``. Profiler events may overlap;
they are reported apart from wall time and never added to it. One ledger covers
one joint training run: task attribution splits that run's total into measured
exclusive source time per task or replay source and shared overhead, so the six
task rows of a joint run never charge it six times.

Ratios are ``candidate / OLMo`` and are undefined for a missing or zero
denominator. Money is reported only with a documented rate, multiplied once by
the matching billable hours. A budget selects the latest evaluated checkpoint
at or below it, never an interpolated one.

The module uses only the standard library; it imports no torch, transformers
or YAML.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

COST_SCHEMA = "prism.pr21_cost_ledger.v1"
PASS = "PASS"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
DEFINED = "defined"
UNDEFINED = "undefined"
AVAILABLE = "available"
UNAVAILABLE = "unavailable"
PHASES: tuple[str, ...] = (
    "cold_setup",
    "compilation",
    "offline_features",
    "input_stalls",
    "online_encoder_projector",
    "backbone",
    "task_decoder",
    "backward_optimizer",
    "communication",
    "validation",
    "checkpoint_io",
    "final_evaluation",
)
UNASSIGNED_PHASE = "unassigned_overhead"
SHARED_ATTRIBUTION = "shared"
OUTCOMES: tuple[str, ...] = ("completed", "interrupted", "failed")
INTERVAL_KINDS: tuple[str, ...] = ("wall", "profiler")
RATE_UNITS: tuple[str, ...] = ("node_hour", "accelerator_hour")
AMORTIZATION_RULE = (
    "equal share: each cache run's measured hours are split equally (1/K) across "
    "its K declared consumer runs; the cache cost is charged once in total"
)
SECONDS_PER_HOUR = 3600.0

_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,199}")
_CURRENCY = re.compile(r"[A-Z]{3}")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Remainders computed from exactly measured parts may round slightly below zero.
_ROUNDING = 1e-9


class CostLedgerError(ValueError):
    """Malformed or contradictory cost telemetry."""


def _label(value: object, name: str) -> str:
    if type(value) is not str or not _LABEL.fullmatch(value):
        raise CostLedgerError(
            f"{name} must be a path-free label of letters, digits and ._:+- characters"
        )
    return value


def _real(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CostLedgerError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise CostLedgerError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise CostLedgerError(f"{name} must be at least {minimum}")
    return result


def _count(value: object, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise CostLedgerError(f"{name} must be an integer of at least {minimum}")
    return value


def _union(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(intervals: Iterable[tuple[float, float]]) -> float:
    return sum((end - start for start, end in intervals), 0.0)


def _clamp_remainder(value: float, scale: float, name: str) -> float:
    if value < 0:
        if value < -_ROUNDING * max(1.0, scale):
            raise CostLedgerError(f"{name} is negative: assigned time exceeds the allocation")
        return 0.0
    return value


@dataclass(frozen=True)
class AllocationSegment:
    """One measured, contiguous piece of a physical allocation used by a run.

    ``allocation_id`` names one physical set of nodes (one scheduler
    allocation), so its node, device and tile counts are fixed. ``start_s`` and
    ``end_s`` are measured timestamps in seconds; ``None`` marks a timestamp
    that was never captured. ``ranks`` is recorded but changes no total.
    ``queue_delay_s`` is the allocation's submit-to-start delay; segments of one
    allocation must agree on it. ``outcome`` is ``completed``, ``interrupted``
    or ``failed``; ``attempt`` counts retries from 1.
    """

    run_id: str
    job_id: str
    allocation_id: str
    segment_id: str
    start_s: float | None
    end_s: float | None
    nodes: int
    devices_per_node: int
    tiles_per_device: int
    ranks: int
    queue_delay_s: float | None = None
    attempt: int = 1
    outcome: str = "completed"

    def __post_init__(self) -> None:
        for name in ("run_id", "job_id", "allocation_id", "segment_id"):
            _label(getattr(self, name), name)
        for name in ("start_s", "end_s"):
            if getattr(self, name) is not None:
                _real(getattr(self, name), name)
        for name in ("nodes", "devices_per_node", "tiles_per_device", "ranks", "attempt"):
            _count(getattr(self, name), name)
        if self.queue_delay_s is not None:
            _real(self.queue_delay_s, "queue_delay_s", minimum=0.0)
        if self.outcome not in OUTCOMES:
            raise CostLedgerError(f"outcome must be one of {OUTCOMES}")

    @property
    def elapsed_s(self) -> float | None:
        """Measured duration in seconds, or ``None`` when a timestamp is missing."""
        if self.start_s is None or self.end_s is None:
            return None
        return float(self.end_s) - float(self.start_s)

    def record(self) -> dict[str, Any]:
        """Return a JSON-safe copy of the fields."""
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> AllocationSegment:
        """Build a segment from a ``record()``-shaped mapping; unknown keys are refused."""
        unknown = set(record) - {item.name for item in fields(cls)}
        if unknown:
            raise CostLedgerError(f"unknown segment fields: {sorted(unknown)}")
        return cls(**dict(record))


def _span(segment: AllocationSegment) -> tuple[float, float]:
    if segment.start_s is None or segment.end_s is None:
        raise CostLedgerError(
            f"segment {segment.segment_id!r} lacks a measured start or end timestamp"
        )
    start, end = float(segment.start_s), float(segment.end_s)
    if end <= start:
        raise CostLedgerError(f"segment {segment.segment_id!r} has a nonpositive duration")
    return start, end


@dataclass(frozen=True)
class AllocationTotals:
    """Deduplicated resource totals; queue delay is never part of the hours."""

    node_hours: float
    accelerator_hours: float
    tile_hours: float
    allocated_seconds: float
    queue_delay_s: float | None
    retry_node_hours: float
    interrupted_node_hours: float
    allocations: int
    segments: int

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe copy of the totals."""
        return asdict(self)


def _dedupe(segments: Iterable[AllocationSegment]) -> tuple[AllocationSegment, ...]:
    by_id: dict[str, AllocationSegment] = {}
    for segment in segments:
        if not isinstance(segment, AllocationSegment):
            raise CostLedgerError("segments must be AllocationSegment records")
        previous = by_id.setdefault(segment.segment_id, segment)
        if previous != segment:
            raise CostLedgerError(
                f"segment {segment.segment_id!r} is reported twice with different fields"
            )
    return tuple(by_id.values())


def _allocations(
    segments: Sequence[AllocationSegment],
) -> dict[str, list[AllocationSegment]]:
    groups: dict[str, list[AllocationSegment]] = {}
    for segment in segments:
        groups.setdefault(segment.allocation_id, []).append(segment)
    for allocation_id, members in groups.items():
        shapes = {(item.nodes, item.devices_per_node, item.tiles_per_device) for item in members}
        if len(shapes) != 1:
            raise CostLedgerError(
                f"allocation {allocation_id!r} reports different node, device or tile counts"
            )
        delays = {item.queue_delay_s for item in members if item.queue_delay_s is not None}
        if len(delays) > 1:
            raise CostLedgerError(f"allocation {allocation_id!r} reports conflicting queue delays")
    return groups


def allocation_totals(segments: Iterable[AllocationSegment]) -> AllocationTotals:
    """Sum node, accelerator and tile hours, counting each allocation's time once.

    Raises:
        CostLedgerError: no segments, a missing timestamp, a nonpositive
            duration, a conflicting duplicate or an inconsistent allocation.
    """
    unique = _dedupe(segments)
    if not unique:
        raise CostLedgerError("no allocation segments were recorded")
    spans = {item.segment_id: _span(item) for item in unique}
    node_s = accelerator_s = tile_s = seconds = retry_s = interrupted_s = 0.0
    queue: float | None = None
    for members in _allocations(unique).values():
        first = members[0]
        span = _length(_union(spans[item.segment_id] for item in members))
        retried = _length(_union(spans[item.segment_id] for item in members if item.attempt > 1))
        interrupted = _length(
            _union(spans[item.segment_id] for item in members if item.outcome != "completed")
        )
        seconds += span
        node_s += first.nodes * span
        accelerator_s += first.nodes * first.devices_per_node * span
        tile_s += first.nodes * first.devices_per_node * first.tiles_per_device * span
        retry_s += first.nodes * retried
        interrupted_s += first.nodes * interrupted
        delays = [item.queue_delay_s for item in members if item.queue_delay_s is not None]
        if delays:
            queue = (0.0 if queue is None else queue) + float(delays[0])
    return AllocationTotals(
        node_hours=node_s / SECONDS_PER_HOUR,
        accelerator_hours=accelerator_s / SECONDS_PER_HOUR,
        tile_hours=tile_s / SECONDS_PER_HOUR,
        allocated_seconds=seconds,
        queue_delay_s=queue,
        retry_node_hours=retry_s / SECONDS_PER_HOUR,
        interrupted_node_hours=interrupted_s / SECONDS_PER_HOUR,
        allocations=len({item.allocation_id for item in unique}),
        segments=len(unique),
    )


@dataclass(frozen=True)
class PhaseInterval:
    """A measured phase interval inside one allocation segment.

    ``kind="wall"`` intervals are additive: on one allocation's timeline they
    must not overlap, and each must lie inside its own segment. ``kind=
    "profiler"`` events may overlap, for example across ranks or streams; they
    are reported separately and never added to wall time. ``task`` tags
    measured exclusive source time for one task or replay source.
    ``unassigned_overhead`` is derived and can never be supplied.
    """

    segment_id: str
    phase: str
    start_s: float
    end_s: float
    task: str | None = None
    kind: str = "wall"

    def __post_init__(self) -> None:
        _label(self.segment_id, "segment_id")
        if self.phase not in PHASES:
            raise CostLedgerError(
                f"unknown phase {self.phase!r}; {UNASSIGNED_PHASE!r} is derived, never supplied"
            )
        if _real(self.end_s, "end_s") <= _real(self.start_s, "start_s"):
            raise CostLedgerError("a phase interval needs a positive duration")
        if self.task is not None and (
            _label(self.task, "task") == SHARED_ATTRIBUTION or self.task == UNASSIGNED_PHASE
        ):
            raise CostLedgerError(f"task label {self.task!r} is reserved")
        if self.kind not in INTERVAL_KINDS:
            raise CostLedgerError(f"kind must be one of {INTERVAL_KINDS}")


@dataclass(frozen=True)
class RunLedger:
    """One run's measured cost ledger; a joint training run has exactly one.

    ``status`` is ``PASS`` or ``BLOCKED``; a blocked ledger has no totals and
    names the missing telemetry in ``reasons``. ``phase_seconds`` and
    ``phase_node_hours`` cover every phase plus ``unassigned_overhead``.
    ``task_attribution`` maps each tagged task or source to its exclusive
    node-hours plus ``shared`` for everything else, and sums to the run total.
    """

    run_id: str
    status: str
    reasons: tuple[str, ...]
    segments: tuple[AllocationSegment, ...]
    totals: AllocationTotals | None
    phase_seconds: dict[str, float]
    phase_node_hours: dict[str, float]
    profiler_seconds: dict[str, float]
    profiler_coverage: float | None
    task_attribution: dict[str, float]
    task_attribution_accelerator_hours: dict[str, float]

    def public_record(self) -> dict[str, Any]:
        """Return a JSON-safe record; every label is path-free by construction."""
        return {
            "schema": COST_SCHEMA,
            "run_id": self.run_id,
            "status": self.status,
            "reasons": list(self.reasons),
            "totals": None if self.totals is None else self.totals.as_dict(),
            "segments": [item.record() for item in self.segments],
            "phase_seconds": dict(self.phase_seconds),
            "phase_node_hours": dict(self.phase_node_hours),
            "profiler_seconds": dict(self.profiler_seconds),
            "profiler_coverage": self.profiler_coverage,
            "task_attribution": dict(self.task_attribution),
            "task_attribution_accelerator_hours": dict(self.task_attribution_accelerator_hours),
        }


def _telemetry_gaps(segments: Sequence[AllocationSegment]) -> list[str]:
    if not segments:
        return ["no allocation segments were recorded (missing telemetry)"]
    gaps = []
    for item in segments:
        elapsed = item.elapsed_s
        if elapsed is None:
            gaps.append(f"segment {item.segment_id} lacks a measured start or end timestamp")
        elif elapsed <= 0:
            gaps.append(f"segment {item.segment_id} has a nonpositive measured duration")
    return gaps


def build_run_ledger(
    run_id: str,
    segments: Iterable[AllocationSegment],
    intervals: Iterable[PhaseInterval] = (),
) -> RunLedger:
    """Build one run's ledger from measured segments and phase intervals.

    Missing telemetry gives a ``BLOCKED`` ledger rather than an estimate.

    Raises:
        CostLedgerError: a segment of another run, an interval on an unknown
            segment or outside its segment, or overlapping wall intervals.
    """
    _label(run_id, "run_id")
    unique = _dedupe(segments)
    for member in unique:
        if member.run_id != run_id:
            raise CostLedgerError(f"segment {member.segment_id!r} belongs to another run")
    items = tuple(intervals)
    if any(not isinstance(item, PhaseInterval) for item in items):
        raise CostLedgerError("intervals must be PhaseInterval records")
    gaps = _telemetry_gaps(unique)
    if gaps:
        return RunLedger(run_id, BLOCKED, tuple(gaps), unique, None, {}, {}, {}, None, {}, {})
    totals = allocation_totals(unique)
    groups = _allocations(unique)
    by_segment = {member.segment_id: member for member in unique}
    walls: dict[str, list[PhaseInterval]] = {}
    profiles: dict[str, list[PhaseInterval]] = {}
    for item in items:
        segment = by_segment.get(item.segment_id)
        if segment is None:
            raise CostLedgerError(f"interval references unknown segment {item.segment_id!r}")
        start, end = _span(segment)
        if item.start_s < start or item.end_s > end:
            raise CostLedgerError(f"a {item.phase} interval lies outside its segment")
        target = walls if item.kind == "wall" else profiles
        target.setdefault(segment.allocation_id, []).append(item)

    phase_seconds = dict.fromkeys(PHASES, 0.0)
    phase_node_s = dict.fromkeys(PHASES, 0.0)
    task_node_s: dict[str, float] = {}
    task_accelerator_s: dict[str, float] = {}
    for allocation_id, members in walls.items():
        nodes = groups[allocation_id][0].nodes
        devices = groups[allocation_id][0].devices_per_node
        ordered = sorted(members, key=lambda item: (item.start_s, item.end_s))
        for previous, current in zip(ordered, ordered[1:], strict=False):
            if current.start_s < previous.end_s:
                raise CostLedgerError(
                    f"wall intervals overlap on allocation {allocation_id!r}; "
                    "record overlapping events with kind='profiler'"
                )
        for item in ordered:
            duration = float(item.end_s) - float(item.start_s)
            phase_seconds[item.phase] += duration
            phase_node_s[item.phase] += nodes * duration
            if item.task is not None:
                task_node_s[item.task] = task_node_s.get(item.task, 0.0) + nodes * duration
                task_accelerator_s[item.task] = (
                    task_accelerator_s.get(item.task, 0.0) + nodes * devices * duration
                )
    total_node_s = totals.node_hours * SECONDS_PER_HOUR
    phase_seconds[UNASSIGNED_PHASE] = _clamp_remainder(
        totals.allocated_seconds - sum(phase_seconds.values()),
        totals.allocated_seconds,
        UNASSIGNED_PHASE,
    )
    phase_node_hours = {name: value / SECONDS_PER_HOUR for name, value in phase_node_s.items()}
    phase_node_hours[UNASSIGNED_PHASE] = (
        _clamp_remainder(total_node_s - sum(phase_node_s.values()), total_node_s, UNASSIGNED_PHASE)
        / SECONDS_PER_HOUR
    )

    profiler_seconds = dict.fromkeys(PHASES, 0.0)
    covered_node_s = 0.0
    for allocation_id, members in profiles.items():
        for item in members:
            profiler_seconds[item.phase] += float(item.end_s) - float(item.start_s)
        covered = _length(_union((float(item.start_s), float(item.end_s)) for item in members))
        covered_node_s += groups[allocation_id][0].nodes * covered
    coverage = covered_node_s / total_node_s if profiles else None

    attribution = {task: value / SECONDS_PER_HOUR for task, value in sorted(task_node_s.items())}
    attribution[SHARED_ATTRIBUTION] = _clamp_remainder(
        totals.node_hours - sum(attribution.values()), totals.node_hours, "shared overhead"
    )
    accelerator_total = totals.accelerator_hours
    accelerator_attribution = {
        task: value / SECONDS_PER_HOUR for task, value in sorted(task_accelerator_s.items())
    }
    accelerator_attribution[SHARED_ATTRIBUTION] = _clamp_remainder(
        accelerator_total - sum(accelerator_attribution.values()),
        accelerator_total,
        "shared overhead",
    )
    return RunLedger(
        run_id=run_id,
        status=PASS,
        reasons=(),
        segments=unique,
        totals=totals,
        phase_seconds=phase_seconds,
        phase_node_hours=phase_node_hours,
        profiler_seconds=profiler_seconds,
        profiler_coverage=coverage,
        task_attribution=attribution,
        task_attribution_accelerator_hours=accelerator_attribution,
    )


def _measured(ledger: RunLedger) -> AllocationTotals:
    if not isinstance(ledger, RunLedger):
        raise CostLedgerError("ledgers must be RunLedger records")
    if ledger.status != PASS or ledger.totals is None:
        raise CostLedgerError(f"ledger {ledger.run_id!r} has no measured totals")
    return ledger.totals


def combined_totals(ledgers: Iterable[RunLedger]) -> AllocationTotals:
    """Total several ledgers, counting each physical allocation and segment once."""
    segments: list[AllocationSegment] = []
    for ledger in ledgers:
        _measured(ledger)
        segments.extend(ledger.segments)
    return allocation_totals(segments)


def join_task_results(ledger: RunLedger, tasks: Sequence[str]) -> dict[str, Any]:
    """Join one joint run's ledger to its per-task result rows without re-charging it.

    Each row references the same run and carries only that task's measured
    exclusive time. Other attributed sources (such as the replay source) and
    the shared overhead are listed once, and the joined ``node_hours`` and
    ``accelerator_hours`` equal the ledger's totals.
    """
    totals = _measured(ledger)
    names = tuple(_label(task, "task") for task in tasks)
    if len(set(names)) != len(names) or SHARED_ATTRIBUTION in names:
        raise CostLedgerError("task names must be unique and must not be 'shared'")
    nodes = ledger.task_attribution
    accelerators = ledger.task_attribution_accelerator_hours
    rows: list[dict[str, Any]] = [
        {
            "task": task,
            "run_id": ledger.run_id,
            "exclusive_node_hours": nodes.get(task, 0.0),
            "exclusive_accelerator_hours": accelerators.get(task, 0.0),
        }
        for task in names
    ]
    other = {k: v for k, v in nodes.items() if k not in names and k != SHARED_ATTRIBUTION}
    other_accelerator = {
        k: v for k, v in accelerators.items() if k not in names and k != SHARED_ATTRIBUTION
    }
    checks = (
        ("node", totals.node_hours, "exclusive_node_hours", other, nodes),
        (
            "accelerator",
            totals.accelerator_hours,
            "exclusive_accelerator_hours",
            other_accelerator,
            accelerators,
        ),
    )
    for unit, total, key, others, attribution in checks:
        joined = (
            sum((row[key] for row in rows), 0.0)
            + sum(others.values(), 0.0)
            + attribution[SHARED_ATTRIBUTION]
        )
        if not math.isclose(joined, total, rel_tol=1e-12, abs_tol=1e-12):
            raise CostLedgerError(f"task {unit}-hour attribution does not match the run total")
    return {
        "run_id": ledger.run_id,
        "rows": rows,
        "other_sources": other,
        "other_sources_accelerator_hours": other_accelerator,
        "shared_node_hours": nodes[SHARED_ATTRIBUTION],
        "shared_accelerator_hours": accelerators[SHARED_ATTRIBUTION],
        "node_hours": totals.node_hours,
        "accelerator_hours": totals.accelerator_hours,
    }


@dataclass(frozen=True)
class CacheShare:
    """A stated allocation of one cache run's cost to the runs that consume it."""

    cache_run_id: str
    consumer_run_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _label(self.cache_run_id, "cache_run_id")
        if not isinstance(self.consumer_run_ids, tuple) or not self.consumer_run_ids:
            raise CostLedgerError("consumer_run_ids must be a nonempty tuple")
        consumers = tuple(_label(item, "consumer_run_id") for item in self.consumer_run_ids)
        if len(set(consumers)) != len(consumers) or self.cache_run_id in consumers:
            raise CostLedgerError("consumers must be unique and must not include the cache run")


def amortized_costs(
    ledgers: Mapping[str, RunLedger], shares: Sequence[CacheShare] = ()
) -> dict[str, dict[str, Any]]:
    """Report marginal and fully loaded hours with an equal-share cache allocation.

    Marginal hours are a run's own measured allocation with the cache already
    built. Fully loaded hours add an equal 1/K share of each cache run it
    consumes; a cache run's own fully loaded hours are zero because they are
    allocated to its consumers, so the cache cost is charged once in total.
    """
    measured = {}
    for run_id, ledger in ledgers.items():
        if ledger.run_id != run_id:
            raise CostLedgerError(f"ledger key {run_id!r} does not match its run ID")
        measured[run_id] = _measured(ledger)
    caches: dict[str, CacheShare] = {}
    for share in shares:
        if not isinstance(share, CacheShare):
            raise CostLedgerError("shares must be CacheShare records")
        if share.cache_run_id in caches:
            raise CostLedgerError(f"cache run {share.cache_run_id!r} is allocated twice")
        caches[share.cache_run_id] = share
    received = {run_id: [0.0, 0.0] for run_id in measured}
    for cache_id, share in caches.items():
        if cache_id not in measured:
            raise CostLedgerError(f"cache run {cache_id!r} has no ledger")
        for consumer in share.consumer_run_ids:
            if consumer not in measured:
                raise CostLedgerError(f"consumer {consumer!r} has no ledger")
            if consumer in caches:
                raise CostLedgerError(f"cache run {consumer!r} cannot consume another cache")
            received[consumer][0] += measured[cache_id].node_hours / len(share.consumer_run_ids)
            received[consumer][1] += measured[cache_id].accelerator_hours / len(
                share.consumer_run_ids
            )
    result: dict[str, dict[str, Any]] = {}
    for run_id, totals in measured.items():
        row: dict[str, Any] = {
            "role": "cache" if run_id in caches else "run",
            "marginal_node_hours": totals.node_hours,
            "marginal_accelerator_hours": totals.accelerator_hours,
            "rule": AMORTIZATION_RULE,
        }
        if run_id in caches:
            row.update(
                fully_loaded_node_hours=0.0,
                fully_loaded_accelerator_hours=0.0,
                allocated_to=list(caches[run_id].consumer_run_ids),
            )
        else:
            node_share, accelerator_share = received[run_id]
            row.update(
                cache_share_node_hours=node_share,
                cache_share_accelerator_hours=accelerator_share,
                fully_loaded_node_hours=totals.node_hours + node_share,
                fully_loaded_accelerator_hours=totals.accelerator_hours + accelerator_share,
            )
        result[run_id] = row
    return result


def reconcile_scheduler(
    totals: AllocationTotals, scheduler_node_hours: float | None, *, rel_tol: float = 0.01
) -> tuple[str, str]:
    """Compare measured node-hours with scheduler accounting.

    Returns ``(status, reason)``: ``BLOCKED`` without scheduler accounting,
    ``PASS`` within ``rel_tol`` and ``FAIL`` otherwise.
    """
    if scheduler_node_hours is None:
        return BLOCKED, "scheduler accounting is unavailable"
    charged = _real(scheduler_node_hours, "scheduler_node_hours", minimum=0.0)
    tolerance = _real(rel_tol, "rel_tol", minimum=0.0)
    if math.isclose(totals.node_hours, charged, rel_tol=tolerance, abs_tol=1e-12):
        return PASS, "measured node-hours match scheduler accounting"
    side = "exceed" if totals.node_hours > charged else "fall short of"
    return FAIL, f"measured node-hours {side} scheduler accounting"


@dataclass(frozen=True)
class Ratio:
    """``candidate / OLMo``, or an explicit undefined state with its reason."""

    value: float | None
    status: str
    reason: str


def ratio(candidate: float | None, reference: float | None) -> Ratio:
    """Return ``candidate / OLMo``; a missing or zero denominator is undefined.

    Cost, latency and throughput ratios all use this direction, so a
    throughput ratio above one is a candidate speedup.
    """
    values: list[float] = []
    for value, name in ((candidate, "candidate value"), (reference, "OLMo denominator")):
        if value is None:
            return Ratio(None, UNDEFINED, f"missing {name}")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise CostLedgerError(f"{name} must be a real number or None")
        if not math.isfinite(value):
            return Ratio(None, UNDEFINED, f"nonfinite {name}")
        values.append(float(value))
    numerator, denominator = values
    if denominator == 0:
        return Ratio(None, UNDEFINED, "zero OLMo denominator")
    return Ratio(numerator / denominator, DEFINED, "candidate / OLMo")


@dataclass(frozen=True)
class Rate:
    """A documented price: currency, billable unit, amount, source and rate date."""

    currency: str
    unit: str
    amount: float
    source: str
    date: str

    def __post_init__(self) -> None:
        if type(self.currency) is not str or not _CURRENCY.fullmatch(self.currency):
            raise CostLedgerError("currency must be a three-letter ISO 4217 code")
        if self.unit not in RATE_UNITS:
            raise CostLedgerError(f"unit must be one of {RATE_UNITS}")
        _real(self.amount, "amount", minimum=0.0)
        if type(self.source) is not str or not self.source.strip():
            raise CostLedgerError("a rate needs a documented source")
        if type(self.date) is not str or not _DATE.fullmatch(self.date):
            raise CostLedgerError("date must be an ISO date (YYYY-MM-DD)")
        try:
            datetime.date.fromisoformat(self.date)
        except ValueError as error:
            raise CostLedgerError("date must be a valid ISO date") from error


@dataclass(frozen=True)
class MoneyCost:
    """A monetary cost, or an explicit unavailable state with its reason."""

    amount: float | None
    currency: str | None
    unit: str | None
    status: str
    reason: str
    source: str | None = None
    date: str | None = None


def apply_rate(totals: AllocationTotals | None, rate: Rate | None) -> MoneyCost:
    """Multiply the matching billable hours by a documented rate, once.

    Without a rate the cost is unavailable: no price is ever inferred, and a
    node rate never adds device charges on top.
    """
    if rate is None:
        return MoneyCost(None, None, None, UNAVAILABLE, "no documented rate was supplied")
    if not isinstance(rate, Rate):
        raise CostLedgerError("rate must be a Rate record")
    if totals is None:
        return MoneyCost(None, rate.currency, rate.unit, UNAVAILABLE, "no measured hours")
    hours = totals.node_hours if rate.unit == "node_hour" else totals.accelerator_hours
    return MoneyCost(
        hours * float(rate.amount),
        rate.currency,
        rate.unit,
        AVAILABLE,
        f"measured {rate.unit}s times the documented rate",
        rate.source,
        rate.date,
    )


def _nearest_rank(ordered: Sequence[float], percentile: int) -> float | None:
    if not ordered:
        return None
    rank = (percentile * len(ordered) + 99) // 100
    return ordered[max(rank, 1) - 1]


def latency_percentiles(latencies: Sequence[float], *, warmup: int = 0) -> dict[str, Any]:
    """Return nearest-rank p50 and p95 after dropping the first ``warmup`` samples."""
    _count(warmup, "warmup", minimum=0)
    values = [_real(value, "latency", minimum=0.0) for value in latencies]
    kept = sorted(values[warmup:])
    return {
        "n": len(kept),
        "warmup": min(warmup, len(values)),
        "p50": _nearest_rank(kept, 50),
        "p95": _nearest_rank(kept, 95),
    }


def inference_summary(
    *,
    attempted: int,
    successes: int,
    latencies: Sequence[float] | None,
    eval_node_hours: float | None,
    wall_s: float | None,
    warmup: int = 0,
) -> dict[str, Any]:
    """Summarize a dedicated evaluation interval: throughput, latency and cost.

    Missing telemetry makes the summary ``BLOCKED``. Cost per successful result
    is undefined at zero successes; costs are in node-hours.
    """
    _count(attempted, "attempted", minimum=0)
    _count(successes, "successes", minimum=0)
    if successes > attempted:
        raise CostLedgerError("successes cannot exceed attempted cases")
    reasons: list[str] = []
    undefined: dict[str, str] = {}
    if attempted == 0:
        reasons.append("no attempted cases")
    latency = None
    if latencies is None:
        reasons.append("missing latency telemetry")
    else:
        latency = latency_percentiles(latencies, warmup=warmup)
        if latency["n"] == 0:
            reasons.append("no warmed latency samples")
    hours = None
    if eval_node_hours is None:
        reasons.append("missing dedicated evaluation node-hours")
    else:
        hours = _real(eval_node_hours, "eval_node_hours", minimum=0.0)
    wall = None
    if wall_s is None:
        reasons.append("missing evaluation wall time")
    elif _real(wall_s, "wall_s", minimum=0.0) == 0:
        reasons.append("zero evaluation wall time")
    else:
        wall = float(wall_s)
    cost_per_1000 = cost_per_success = None
    if hours is not None:
        if attempted:
            cost_per_1000 = hours * 1000.0 / attempted
        else:
            undefined["cost_per_1000_attempted"] = "no attempted cases"
        if successes:
            cost_per_success = hours / successes
        else:
            undefined["cost_per_success"] = "zero successful results"
    return {
        "attempted": attempted,
        "successes": successes,
        "examples_per_s": None if wall is None else attempted / wall,
        "successes_per_s": None if wall is None else successes / wall,
        "p50_s": None if latency is None else latency["p50"],
        "p95_s": None if latency is None else latency["p95"],
        "latency_samples": 0 if latency is None else latency["n"],
        "cost_per_1000_attempted": cost_per_1000,
        "cost_per_success": cost_per_success,
        "cost_unit": "node_hour",
        "undefined": undefined,
        "status": BLOCKED if reasons else PASS,
        "reasons": reasons,
    }


@dataclass(frozen=True)
class CheckpointPoint:
    """A saved checkpoint with cumulative training node-hours and evaluation state."""

    step: int
    node_hours: float
    evaluated: bool
    quality: float | None = None

    def __post_init__(self) -> None:
        _count(self.step, "step", minimum=0)
        _real(self.node_hours, "node_hours", minimum=0.0)
        if type(self.evaluated) is not bool:
            raise CostLedgerError("evaluated must be a bool")
        if self.quality is not None:
            _real(self.quality, "quality")
            if not self.evaluated:
                raise CostLedgerError("an unevaluated checkpoint cannot carry a quality value")


def _ordered_points(points: Iterable[CheckpointPoint]) -> list[CheckpointPoint]:
    items = list(points)
    if any(not isinstance(item, CheckpointPoint) for item in items):
        raise CostLedgerError("points must be CheckpointPoint records")
    items.sort(key=lambda item: item.step)
    for previous, current in zip(items, items[1:], strict=False):
        if current.step == previous.step:
            raise CostLedgerError(f"checkpoint step {current.step} is listed twice")
        if current.node_hours < previous.node_hours:
            raise CostLedgerError("cumulative node-hours must not decrease with the step")
    return items


def select_checkpoint(
    points: Iterable[CheckpointPoint], budget_node_hours: float
) -> CheckpointPoint | None:
    """Return the latest evaluated checkpoint at or below the budget.

    Nothing is interpolated or extrapolated; ``None`` means the budget was
    never reached by an evaluated checkpoint.
    """
    budget = _real(budget_node_hours, "budget_node_hours", minimum=0.0)
    chosen = None
    for item in _ordered_points(points):
        if item.evaluated and item.node_hours <= budget:
            chosen = item
    return chosen


def hours_to_threshold(
    points: Iterable[CheckpointPoint], threshold: float, *, higher_is_better: bool
) -> float | None:
    """Return node-hours at the first evaluated checkpoint meeting a threshold.

    ``None`` marks a threshold that was never reached.
    """
    target = _real(threshold, "threshold")
    for item in _ordered_points(points):
        if not item.evaluated or item.quality is None:
            continue
        met = item.quality >= target if higher_is_better else item.quality <= target
        if met:
            return float(item.node_hours)
    return None


def pareto_front(
    points: Sequence[tuple[str, float, float]], *, higher_is_better: bool = True
) -> tuple[str, ...]:
    """Return the labels of nondominated ``(label, cost, quality)`` points.

    A point is dominated when another costs no more and is at least as good,
    and strictly better in one of the two. Labels keep their input order.
    """
    items = []
    for label, cost, quality in points:
        if type(label) is not str or not label:
            raise CostLedgerError("point labels must be nonempty strings")
        items.append((label, _real(cost, "cost", minimum=0.0), _real(quality, "quality")))
    if len({label for label, _, _ in items}) != len(items):
        raise CostLedgerError("point labels must be unique")
    sign = 1.0 if higher_is_better else -1.0
    front = []
    for label, cost, quality in items:
        dominated = any(
            other_cost <= cost
            and sign * other_quality >= sign * quality
            and (other_cost < cost or sign * other_quality > sign * quality)
            for other_label, other_cost, other_quality in items
            if other_label != label
        )
        if not dominated:
            front.append(label)
    return tuple(front)
