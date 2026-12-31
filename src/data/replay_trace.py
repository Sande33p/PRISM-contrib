"""Replay traces: one planned global schedule per regime, fed identically to every arm.

The PR 15 data-lock work asks for one seeded global schedule per training regime, generated from
the reference sampler and consumed identically by every comparison arm, plus observed traces that
are checked against that plan at every checkpoint and restart. A shared RNG seed alone is not
enough: the plan itself is the contract. This module provides:

* :class:`RegimeSpec`, :class:`ScheduleRecord` and :class:`SchedulePlan`: the plan. Each record
  names its optimizer window, microbatch, lane, source, bucket, stable example ID, occurrence,
  augmentation seed and global order. Intentional repetitions stay in the plan with increasing
  occurrence numbers.
* :func:`build_schedule` and :func:`regime_from_preset`: generate a plan by driving the PR #21
  reference loader (``src.data.joint_omnimodal.HomogeneousJointLoader`` and, through it,
  ``HierarchicalStepSampler``) over per-rank example-ID streams through a small seam.
* :class:`PlanFeed`: hands every arm the same logical batches. Private resharding is allowed, but
  every set of per-rank views must union back to the planned logical batch, in order.
* :class:`TraceRecorder`, :class:`TraceCheckpoint`, :func:`compare_trace` and
  :func:`resume_point`: record what an arm actually consumed, snapshot it with each checkpoint,
  resume the same schedule, and name the window, microbatch and example IDs of every mismatch.
  Skipped records are reported, never replaced.
* :class:`FrozenHeldOutFeed` and :class:`HeldOutManifest`: a held-out feed whose order, input
  histories, prompts, targets and inference-time metadata are digest-checked.
* :func:`preflight_lengths`: runs per-arm length functions over every example, reports each misfit
  with its ID and the coverage, never truncates, and labels a common reduced subset as diagnostic.

Example identity is ``(source, bucket, example_id)`` with opaque string IDs; the split manifest
supplies them. The module uses the standard library only: importing it imports no torch,
transformers or dataset code.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "prism-replay-trace/v1"
"""Version tag stored in (and checked on) every serialized plan, trace and held-out manifest."""

SAMPLE_EVERY_MODES = ("microbatch", "step")
"""Source-draw modes of the PR #21 ``HomogeneousJointLoader``."""

CONSUMED = "consumed"
"""Observed-event status: the arm fed the record's content to the model."""

SKIPPED = "skipped"
"""Observed-event status: the arm could not use the record and reported it instead."""

DIAGNOSTIC_LABEL = "DIAGNOSTIC"
"""Label carried by every reduced subset; it never counts as a held-out result."""

Identity = tuple[str, "str | None", str]
"""Example identity: ``(source, bucket, example_id)``; ``bucket`` is ``None`` for unbucketed sources."""

_SEED_LIMIT = 2**63


class ReplayTraceError(ValueError):
    """Raised when a plan, feed, trace or held-out record breaks the replay contract."""


class ReshardError(ReplayTraceError):
    """Raised when per-rank views do not union back to the planned logical batch, in order."""


class ReplayMismatchError(ReplayTraceError):
    """Raised by :meth:`TraceComparison.raise_for_mismatch`; ``comparison`` holds the details."""

    def __init__(self, comparison: TraceComparison) -> None:
        super().__init__(comparison.summary())
        self.comparison = comparison


class HeldOutDigestError(ReplayTraceError):
    """Raised when held-out records no longer match their frozen manifest.

    ``problems`` lists ``(qualified example ID or position, field)`` pairs, where ``field`` is one
    of ``membership``, ``order``, ``identity``, ``prompt``, ``history``, ``target`` or
    ``metadata``.
    """

    def __init__(self, message: str, problems: Sequence[tuple[str, str]]) -> None:
        super().__init__(message)
        self.problems = tuple(problems)


# --------------------------------------------------------------------------------------------
# Canonical serialization and small validators
# --------------------------------------------------------------------------------------------


def _json_data(value: Any, where: str) -> Any:
    """Return ``value`` as plain JSON data (lists and dicts), refusing anything else."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReplayTraceError(f"{where}: non-finite float {value!r} cannot be digested")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_data(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        data: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReplayTraceError(f"{where}: mapping key {key!r} must be a string")
            data[key] = _json_data(item, f"{where}[{key!r}]")
        return data
    raise ReplayTraceError(
        f"{where}: {type(value).__name__} is not JSON data; convert it (for example to a list) "
        "before digesting"
    )


def canonical_json(value: Any) -> str:
    """Serialize JSON data deterministically: sorted keys, compact separators, no NaN.

    Only ``None``, booleans, integers, finite floats, strings, lists, tuples and string-keyed
    mappings are accepted, so equal content always has one serialization.
    """
    return json.dumps(
        _json_data(value, "value"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def content_digest(value: Any) -> str:
    """Return the SHA-256 hex digest of :func:`canonical_json` applied to ``value``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _check_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ReplayTraceError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReplayTraceError(f"{name} must be a nonempty string, got {value!r}")
    return value


def _check_bucket(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or "/" in value:
        raise ReplayTraceError(
            f"{name} must be None or a nonempty string without '/', got {value!r}"
        )
    return value


def split_source_key(source_key: str) -> tuple[str, str | None]:
    """Split a PR #21 source key such as ``"alm_edit/polymorph"`` into source and bucket.

    The source part matches the reference loader's ``_task_id`` (``source_key.split("/", 1)[0]``);
    keys without a ``/`` have bucket ``None``.
    """
    if not isinstance(source_key, str):
        raise ReplayTraceError(f"source key must be a string, got {source_key!r}")
    source, separator, bucket = source_key.partition("/")
    if not source or (separator and (not bucket or "/" in bucket)):
        raise ReplayTraceError(f"malformed source key {source_key!r}")
    return source, (bucket if separator else None)


def join_source_key(source: str, bucket: str | None) -> str:
    """Return the PR #21 source key for ``source`` and ``bucket`` (inverse of the split)."""
    return source if bucket is None else f"{source}/{bucket}"


def qualified_id(identity: Identity) -> str:
    """Render an example identity as ``source[/bucket]:example_id`` for reports and errors."""
    source, bucket, example_id = identity
    return f"{join_source_key(source, bucket)}:{example_id}"


# --------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeSpec:
    """One training regime's schedule parameters, as resolved from the reference config.

    Attributes:
        name: Regime name, for example the PR #21 preset ``joint_6task_tulu3``.
        seed: The reference sampler seed (``training.seed``; 42 for reference replication).
        weights: Resolved source-key weights in the reference sampler's order, as returned by
            ``resolve_hierarchical_preset(..., expand_buckets=True)``. Order matters: the
            sampler draws over the keys in this order.
        windows: Number of optimizer windows (optimizer steps) in the plan.
        accumulation: Microbatches per optimizer window (gradient accumulation steps).
        reference_ranks: Data-parallel ranks of the reference topology.
        per_rank_batch: Examples per rank per microbatch in the reference topology.
        sample_every: ``"microbatch"`` (one source draw per microbatch, the PR #21 default) or
            ``"step"`` (one draw per optimizer window).
    """

    name: str
    seed: int
    weights: tuple[tuple[str, float], ...]
    windows: int
    accumulation: int = 1
    reference_ranks: int = 1
    per_rank_batch: int = 1
    sample_every: str = "microbatch"

    def __post_init__(self) -> None:
        _check_name(self.name, "regime name")
        _check_int(self.seed, "regime seed")
        _check_int(self.windows, "windows", minimum=1)
        _check_int(self.accumulation, "accumulation", minimum=1)
        _check_int(self.reference_ranks, "reference_ranks", minimum=1)
        _check_int(self.per_rank_batch, "per_rank_batch", minimum=1)
        if self.sample_every not in SAMPLE_EVERY_MODES:
            raise ReplayTraceError(
                f"sample_every must be one of {SAMPLE_EVERY_MODES}, got {self.sample_every!r}"
            )
        pairs: list[tuple[str, float]] = []
        for pair in self.weights:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ReplayTraceError(f"weights must be (source_key, weight) pairs, got {pair!r}")
            key, weight = pair
            split_source_key(key)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ReplayTraceError(f"weight for {key!r} must be a number, got {weight!r}")
            if not math.isfinite(weight) or weight < 0:
                raise ReplayTraceError(
                    f"weight for {key!r} must be finite and >= 0, got {weight!r}"
                )
            pairs.append((key, float(weight)))
        keys = [key for key, _ in pairs]
        if not pairs or len(set(keys)) != len(keys):
            raise ReplayTraceError(f"weights must name each source key once, got {keys!r}")
        total = sum(weight for _, weight in pairs)
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ReplayTraceError(f"weights must sum to 1.0 without renormalization, got {total}")
        object.__setattr__(self, "weights", tuple(pairs))

    @property
    def lanes_per_microbatch(self) -> int:
        """Return the largest logical microbatch: ``reference_ranks * per_rank_batch``."""
        return self.reference_ranks * self.per_rank_batch

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON form of the regime."""
        return {
            "name": self.name,
            "seed": self.seed,
            "weights": [[key, weight] for key, weight in self.weights],
            "windows": self.windows,
            "accumulation": self.accumulation,
            "reference_ranks": self.reference_ranks,
            "per_rank_batch": self.per_rank_batch,
            "sample_every": self.sample_every,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegimeSpec:
        """Rebuild a regime from :meth:`as_dict` output."""
        return cls(
            name=data["name"],
            seed=data["seed"],
            weights=tuple((key, weight) for key, weight in data["weights"]),
            windows=data["windows"],
            accumulation=data["accumulation"],
            reference_ranks=data["reference_ranks"],
            per_rank_batch=data["per_rank_batch"],
            sample_every=data["sample_every"],
        )


@dataclass(frozen=True)
class ScheduleRecord:
    """One planned example: where it sits in the schedule and what it is.

    Attributes:
        order: Position in the plan's total order (0-based, contiguous).
        window: Optimizer window (0-based optimizer step).
        microbatch: Accumulation microbatch inside the window (0-based).
        lane: Position inside the logical microbatch (0-based). In plans built from the
            reference loader this is rank-major over the reference topology:
            ``reference_rank * per_rank_batch + position``, compacted when a rank's batch is
            partial.
        source: Task or source name, for example ``alm_edit``.
        bucket: Bucket name, for example ``polymorph``; ``None`` for unbucketed sources.
        example_id: Stable opaque example ID from the split manifest.
        occurrence: Number of earlier plan records with the same identity (0 = first).
        augmentation_seed: Per-record seed every arm must use for any per-example randomness
            (for example diffusion corruption), below ``2**63``. Plans from
            :func:`build_schedule` use the first 15 hex digits (60 bits) of the SHA-256 of
            ``canonical_json(["augmentation_seed", name, seed, window, microbatch, lane])``, so
            the seed does not depend on any arm's resharding.
    """

    order: int
    window: int
    microbatch: int
    lane: int
    source: str
    bucket: str | None
    example_id: str
    occurrence: int
    augmentation_seed: int

    def __post_init__(self) -> None:
        for name in ("order", "window", "microbatch", "lane", "occurrence"):
            _check_int(getattr(self, name), name)
        _check_int(self.augmentation_seed, "augmentation_seed")
        if self.augmentation_seed >= _SEED_LIMIT:
            raise ReplayTraceError(
                f"augmentation_seed must be < 2**63, got {self.augmentation_seed}"
            )
        _check_name(self.source, "source")
        _check_bucket(self.bucket, "bucket")
        _check_name(self.example_id, "example_id")

    @property
    def identity(self) -> Identity:
        """Return ``(source, bucket, example_id)``."""
        return (self.source, self.bucket, self.example_id)

    @property
    def qualified_id(self) -> str:
        """Return ``source[/bucket]:example_id``."""
        return qualified_id(self.identity)

    @property
    def source_key(self) -> str:
        """Return the PR #21 source key (``source`` or ``source/bucket``)."""
        return join_source_key(self.source, self.bucket)

    @property
    def slot(self) -> tuple[int, int, int]:
        """Return the slot address ``(window, microbatch, lane)``."""
        return (self.window, self.microbatch, self.lane)

    def as_row(self) -> list[Any]:
        """Return the compact JSON row used in serialized plans."""
        return [
            self.order,
            self.window,
            self.microbatch,
            self.lane,
            self.source,
            self.bucket,
            self.example_id,
            self.occurrence,
            self.augmentation_seed,
        ]

    @classmethod
    def from_row(cls, row: Sequence[Any]) -> ScheduleRecord:
        """Rebuild a record from :meth:`as_row` output."""
        if len(row) != 9:
            raise ReplayTraceError(f"schedule rows have 9 fields, got {len(row)}: {row!r}")
        return cls(*row)


@dataclass(frozen=True)
class LogicalBatch:
    """The planned records of one ``(window, microbatch)``, in lane order."""

    window: int
    microbatch: int
    records: tuple[ScheduleRecord, ...]

    @property
    def example_ids(self) -> tuple[str, ...]:
        """Return the qualified example IDs in lane order."""
        return tuple(record.qualified_id for record in self.records)


def _validate_plan(regime: RegimeSpec, records: tuple[ScheduleRecord, ...]) -> None:
    seen: Counter[Identity] = Counter()
    batches: dict[tuple[int, int], list[ScheduleRecord]] = defaultdict(list)
    previous: tuple[int, int] = (-1, -1)
    for index, record in enumerate(records):
        if not isinstance(record, ScheduleRecord):
            raise ReplayTraceError(f"plan record {index} is not a ScheduleRecord: {record!r}")
        if record.order != index:
            raise ReplayTraceError(
                f"plan record {index} has order {record.order}; orders must be 0..n-1"
            )
        if record.window >= regime.windows or record.microbatch >= regime.accumulation:
            raise ReplayTraceError(
                f"plan record {index} ({record.qualified_id}) sits at window {record.window} "
                f"microbatch {record.microbatch}, outside {regime.windows} windows x "
                f"{regime.accumulation} microbatches"
            )
        position = (record.window, record.microbatch)
        if position < previous:
            raise ReplayTraceError(f"plan record {index} ({record.qualified_id}) is out of order")
        previous = position
        if record.occurrence != seen[record.identity]:
            raise ReplayTraceError(
                f"plan record {index} ({record.qualified_id}) has occurrence {record.occurrence}, "
                f"but {seen[record.identity]} earlier records share its identity"
            )
        seen[record.identity] += 1
        batches[position].append(record)
    for window in range(regime.windows):
        for microbatch in range(regime.accumulation):
            batch = batches.get((window, microbatch))
            if not batch:
                raise ReplayTraceError(
                    f"plan has no records for window {window} microbatch {microbatch}"
                )
            if [record.lane for record in batch] != list(range(len(batch))):
                raise ReplayTraceError(
                    f"window {window} microbatch {microbatch}: lanes must be 0..{len(batch) - 1} in order"
                )
            if len(batch) > regime.lanes_per_microbatch:
                raise ReplayTraceError(
                    f"window {window} microbatch {microbatch} holds {len(batch)} records, more than "
                    f"reference_ranks x per_rank_batch = {regime.lanes_per_microbatch}"
                )


class SchedulePlan:
    """An immutable, digest-identified global schedule for one regime and seed.

    The plan is the contract between arms: every arm consumes exactly these records in this
    order (see :class:`PlanFeed`), and observed traces are compared against it
    (see :func:`compare_trace`).
    """

    def __init__(self, regime: RegimeSpec, records: Iterable[ScheduleRecord]) -> None:
        if not isinstance(regime, RegimeSpec):
            raise ReplayTraceError(f"regime must be a RegimeSpec, got {regime!r}")
        self._regime = regime
        self._records = tuple(records)
        _validate_plan(regime, self._records)
        batches: dict[tuple[int, int], list[ScheduleRecord]] = defaultdict(list)
        for record in self._records:
            batches[(record.window, record.microbatch)].append(record)
        self._batches = {key: tuple(value) for key, value in batches.items()}
        self._by_slot = {record.slot: record for record in self._records}
        self._digest = content_digest(self._payload())

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "kind": "schedule_plan",
            "regime": self._regime.as_dict(),
            "records": [record.as_row() for record in self._records],
        }

    @property
    def regime(self) -> RegimeSpec:
        """Return the regime this plan was built for."""
        return self._regime

    @property
    def records(self) -> tuple[ScheduleRecord, ...]:
        """Return every planned record in plan order."""
        return self._records

    @property
    def digest(self) -> str:
        """Return the SHA-256 digest over the schema, the regime and every record in order."""
        return self._digest

    def __len__(self) -> int:
        return len(self._records)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SchedulePlan) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self._digest)

    def __repr__(self) -> str:
        return (
            f"SchedulePlan(regime={self._regime.name!r}, seed={self._regime.seed}, "
            f"records={len(self._records)}, digest={self._digest[:12]})"
        )

    def record_at(self, window: int, microbatch: int, lane: int) -> ScheduleRecord | None:
        """Return the record planned at a slot, or ``None`` if the plan has no such slot."""
        return self._by_slot.get((window, microbatch, lane))

    def batch(self, window: int, microbatch: int) -> LogicalBatch:
        """Return the planned logical batch at ``(window, microbatch)``."""
        records = self._batches.get((window, microbatch))
        if records is None:
            raise ReplayTraceError(f"plan has no window {window} microbatch {microbatch}")
        return LogicalBatch(window, microbatch, records)

    def iter_batches(
        self, *, start_window: int = 0, stop_window: int | None = None
    ) -> Iterator[LogicalBatch]:
        """Yield logical batches for windows ``[start_window, stop_window)`` in plan order."""
        stop = self._regime.windows if stop_window is None else stop_window
        _check_int(start_window, "start_window")
        if not start_window <= stop <= self._regime.windows:
            raise ReplayTraceError(
                f"window range [{start_window}, {stop}) is outside the plan's {self._regime.windows} windows"
            )
        for window in range(start_window, stop):
            for microbatch in range(self._regime.accumulation):
                yield self.batch(window, microbatch)

    def realized_counts(self) -> dict[str, dict[str, int]]:
        """Return per source key the planned source draws (microbatches) and examples.

        These are the realized source steps and examples the benchmark logs separately
        (tokens are arm-specific and are counted by the arms).
        """
        draws: Counter[str] = Counter()
        examples: Counter[str] = Counter()
        for records in self._batches.values():
            for key in {record.source_key for record in records}:
                draws[key] += 1
            for record in records:
                examples[record.source_key] += 1
        return {key: {"draws": draws[key], "examples": examples[key]} for key in sorted(examples)}

    def to_json(self) -> str:
        """Serialize the plan, including its digest, as canonical JSON."""
        payload = self._payload()
        payload["digest"] = self._digest
        return canonical_json(payload)

    @classmethod
    def from_json(cls, text: str) -> SchedulePlan:
        """Load a plan and verify its schema and digest; an edited plan is refused."""
        data = json.loads(text)
        if data.get("schema") != SCHEMA_VERSION or data.get("kind") != "schedule_plan":
            raise ReplayTraceError(
                f"not a {SCHEMA_VERSION} schedule plan: schema={data.get('schema')!r}, "
                f"kind={data.get('kind')!r}"
            )
        plan = cls(
            RegimeSpec.from_dict(data["regime"]),
            (ScheduleRecord.from_row(row) for row in data["records"]),
        )
        if data.get("digest") != plan.digest:
            raise ReplayTraceError(
                f"plan digest mismatch: file says {data.get('digest')!r}, content hashes to "
                f"{plan.digest!r}"
            )
        return plan


# --------------------------------------------------------------------------------------------
# Observed traces and the comparator
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservedEvent:
    """One record as an arm actually used it (or reported skipping it).

    ``window`` and ``microbatch`` come from the arm's own trainer counters; ``lane`` and the
    content fields (source, bucket, example ID, occurrence, augmentation seed) describe the
    record that was actually loaded. ``segment`` numbers the run segments: 0 for the fresh start,
    then one more per restart.
    """

    segment: int
    rank: int
    window: int
    microbatch: int
    lane: int
    source: str
    bucket: str | None
    example_id: str
    occurrence: int
    augmentation_seed: int
    status: str = CONSUMED
    reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("segment", "rank", "window", "microbatch", "lane", "occurrence"):
            _check_int(getattr(self, name), name)
        _check_int(self.augmentation_seed, "augmentation_seed")
        _check_name(self.source, "source")
        _check_bucket(self.bucket, "bucket")
        _check_name(self.example_id, "example_id")
        if self.status not in (CONSUMED, SKIPPED):
            raise ReplayTraceError(
                f"status must be {CONSUMED!r} or {SKIPPED!r}, got {self.status!r}"
            )
        if self.status == SKIPPED:
            _check_name(self.reason, "skip reason")
        elif self.reason is not None:
            raise ReplayTraceError("only skipped events carry a reason")

    @property
    def identity(self) -> Identity:
        """Return ``(source, bucket, example_id)``."""
        return (self.source, self.bucket, self.example_id)

    @property
    def qualified_id(self) -> str:
        """Return ``source[/bucket]:example_id``."""
        return qualified_id(self.identity)

    @property
    def slot(self) -> tuple[int, int, int]:
        """Return the observed slot address ``(window, microbatch, lane)``."""
        return (self.window, self.microbatch, self.lane)

    def as_row(self) -> list[Any]:
        """Return the compact JSON row used in serialized traces."""
        return [
            self.segment,
            self.rank,
            self.window,
            self.microbatch,
            self.lane,
            self.source,
            self.bucket,
            self.example_id,
            self.occurrence,
            self.augmentation_seed,
            self.status,
            self.reason,
        ]

    @classmethod
    def from_row(cls, row: Sequence[Any]) -> ObservedEvent:
        """Rebuild an event from :meth:`as_row` output."""
        if len(row) != 12:
            raise ReplayTraceError(f"trace rows have 12 fields, got {len(row)}: {row!r}")
        return cls(*row)


def _events_payload(
    plan_digest: str,
    arm: str,
    next_window: int,
    segment_starts: Sequence[int],
    events: Sequence[ObservedEvent],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "kind": "trace_checkpoint",
        "plan_digest": plan_digest,
        "arm": arm,
        "next_window": next_window,
        "segment_starts": list(segment_starts),
        "events": [event.as_row() for event in events],
    }


@dataclass(frozen=True)
class TraceCheckpoint:
    """An observed-trace snapshot saved next to a model checkpoint.

    ``next_window`` is the first optimizer window the run has not completed: windows
    ``[0, next_window)`` are done. ``segment_starts`` holds the start window of every run segment
    so far. A resumed run continues at ``next_window`` (see :func:`resume_point` and
    :meth:`TraceRecorder.resume`).
    """

    plan_digest: str
    arm: str
    next_window: int
    segment_starts: tuple[int, ...]
    events: tuple[ObservedEvent, ...]

    def __post_init__(self) -> None:
        _check_name(self.plan_digest, "plan_digest")
        _check_name(self.arm, "arm")
        _check_int(self.next_window, "next_window")
        object.__setattr__(self, "segment_starts", tuple(self.segment_starts))
        object.__setattr__(self, "events", tuple(self.events))
        if not self.segment_starts:
            raise ReplayTraceError("a trace checkpoint needs at least one segment")
        for start in self.segment_starts:
            _check_int(start, "segment start")

    @property
    def digest(self) -> str:
        """Return the SHA-256 digest of the snapshot content."""
        return content_digest(
            _events_payload(
                self.plan_digest, self.arm, self.next_window, self.segment_starts, self.events
            )
        )

    def to_json(self) -> str:
        """Serialize the snapshot, including its digest, as canonical JSON."""
        payload = _events_payload(
            self.plan_digest, self.arm, self.next_window, self.segment_starts, self.events
        )
        payload["digest"] = content_digest(payload)
        return canonical_json(payload)

    @classmethod
    def from_json(cls, text: str) -> TraceCheckpoint:
        """Load a snapshot and verify its schema and digest; an edited trace is refused."""
        data = json.loads(text)
        if data.get("schema") != SCHEMA_VERSION or data.get("kind") != "trace_checkpoint":
            raise ReplayTraceError(
                f"not a {SCHEMA_VERSION} trace checkpoint: schema={data.get('schema')!r}, "
                f"kind={data.get('kind')!r}"
            )
        checkpoint = cls(
            plan_digest=data["plan_digest"],
            arm=data["arm"],
            next_window=data["next_window"],
            segment_starts=tuple(data["segment_starts"]),
            events=tuple(ObservedEvent.from_row(row) for row in data["events"]),
        )
        if data.get("digest") != checkpoint.digest:
            raise ReplayTraceError(
                f"trace digest mismatch: file says {data.get('digest')!r}, content hashes to "
                f"{checkpoint.digest!r}"
            )
        return checkpoint


def merge_checkpoints(checkpoints: Sequence[TraceCheckpoint]) -> TraceCheckpoint:
    """Merge per-rank snapshots of one checkpoint into a single snapshot.

    All snapshots must name the same plan, arm, ``next_window`` and segments; each rank's events
    keep their recorded order.
    """
    if not checkpoints:
        raise ReplayTraceError("merge_checkpoints needs at least one checkpoint")
    first = checkpoints[0]
    for other in checkpoints[1:]:
        if (other.plan_digest, other.arm, other.next_window, other.segment_starts) != (
            first.plan_digest,
            first.arm,
            first.next_window,
            first.segment_starts,
        ):
            raise ReplayTraceError(
                "per-rank checkpoints disagree on plan, arm, next_window or segments: "
                f"{(first.arm, first.next_window, first.segment_starts)} vs "
                f"{(other.arm, other.next_window, other.segment_starts)}"
            )
    events = tuple(event for checkpoint in checkpoints for event in checkpoint.events)
    return TraceCheckpoint(
        first.plan_digest, first.arm, first.next_window, first.segment_starts, events
    )


class TraceRecorder:
    """Record what one arm actually consumed, per optimizer window, microbatch and lane.

    Call :meth:`record` for each example the arm feeds to the model (with the trainer's own
    window and microbatch counters) and :meth:`skip` for each planned record it cannot use; never
    substitute another record for a skipped one. Call :meth:`checkpoint` when the model is
    checkpointed and save the snapshot with it; :meth:`resume` continues from a snapshot in a new
    segment. One recorder may hold events from several ranks (``rank=``), or each rank may keep
    its own and :func:`merge_checkpoints` joins them.
    """

    def __init__(self, plan_digest: str, arm: str) -> None:
        self.plan_digest = _check_name(plan_digest, "plan_digest")
        self.arm = _check_name(arm, "arm")
        self._segment_starts: list[int] = [0]
        self._events: list[ObservedEvent] = []

    @classmethod
    def resume(cls, checkpoint: TraceCheckpoint) -> TraceRecorder:
        """Continue a snapshot's trace in a new segment that starts at ``next_window``."""
        recorder = cls(checkpoint.plan_digest, checkpoint.arm)
        recorder._segment_starts = [*checkpoint.segment_starts, checkpoint.next_window]
        recorder._events = list(checkpoint.events)
        return recorder

    @property
    def segment(self) -> int:
        """Return the current segment index (0 for a fresh start)."""
        return len(self._segment_starts) - 1

    @property
    def segment_starts(self) -> tuple[int, ...]:
        """Return the start window of every segment so far."""
        return tuple(self._segment_starts)

    @property
    def events(self) -> tuple[ObservedEvent, ...]:
        """Return every observed event in recording order."""
        return tuple(self._events)

    def _append(
        self,
        window: int,
        microbatch: int,
        record: ScheduleRecord,
        *,
        rank: int,
        status: str,
        reason: str | None,
    ) -> None:
        self._events.append(
            ObservedEvent(
                segment=self.segment,
                rank=rank,
                window=window,
                microbatch=microbatch,
                lane=record.lane,
                source=record.source,
                bucket=record.bucket,
                example_id=record.example_id,
                occurrence=record.occurrence,
                augmentation_seed=record.augmentation_seed,
                status=status,
                reason=reason,
            )
        )

    def record(
        self, window: int, microbatch: int, record: ScheduleRecord, *, rank: int = 0
    ) -> None:
        """Record that the arm fed ``record``'s content to the model at ``(window, microbatch)``."""
        self._append(window, microbatch, record, rank=rank, status=CONSUMED, reason=None)

    def skip(
        self, window: int, microbatch: int, record: ScheduleRecord, reason: str, *, rank: int = 0
    ) -> None:
        """Report that the arm could not use ``record``; the slot stays empty, never refilled."""
        self._append(window, microbatch, record, rank=rank, status=SKIPPED, reason=reason)

    def checkpoint(self, next_window: int) -> TraceCheckpoint:
        """Snapshot the trace for a model checkpoint after windows ``[0, next_window)``."""
        return TraceCheckpoint(
            self.plan_digest,
            self.arm,
            next_window,
            tuple(self._segment_starts),
            tuple(self._events),
        )


@dataclass(frozen=True)
class TraceMismatch:
    """One difference between an observed trace and its plan.

    ``kind`` is one of:

    * ``plan``: the trace was recorded against a different plan;
    * ``restart``: a malformed segment sequence, or a resumed segment that consumed windows
      before its resume point (for example a schedule restarted from window 0);
    * ``dropped``: a planned slot was never observed (neither consumed nor reported skipped);
    * ``replaced``: a planned slot held an example the plan does not have pending there (such as
      a record reported skipped at its own slot), or a skipped record's slot was refilled with
      another example;
    * ``reordered``: a planned slot held an occurrence of an example that is planned at another
      slot of the compared range, or a rank consumed records against plan order;
    * ``duplicated``: a slot was observed more than once, or an occurrence already consumed at
      its own slot was consumed again elsewhere (for example a replayed schedule);
    * ``unplanned``: an event at a slot the plan does not have, or beyond the compared range;
    * ``field``: the right example with the wrong occurrence or augmentation seed.

    ``planned_ids`` and ``observed_ids`` hold qualified example IDs (``source[/bucket]:id``).
    """

    kind: str
    window: int | None
    microbatch: int | None
    lane: int | None
    planned_ids: tuple[str, ...]
    observed_ids: tuple[str, ...]
    detail: str = ""

    def describe(self) -> str:
        """Return a one-line description naming the step, microbatch and example IDs."""
        if self.window is None:
            where = "trace"
        else:
            where = f"window {self.window} microbatch {self.microbatch}"
            if self.lane is not None:
                where += f" lane {self.lane}"
        text = f"{self.kind} at {where}: planned {list(self.planned_ids)}, observed {list(self.observed_ids)}"
        return f"{text} ({self.detail})" if self.detail else text


@dataclass(frozen=True)
class TraceComparison:
    """Result of comparing an observed trace with its plan through ``through_window``.

    ``status`` is ``PASS`` only when there is no mismatch and no skipped record; skipped records
    are listed in ``skipped`` (they are reported, never silently replaced), and mismatches in
    ``mismatches``.
    """

    arm: str
    plan_digest: str
    through_window: int
    checked_slots: int
    mismatches: tuple[TraceMismatch, ...]
    skipped: tuple[ObservedEvent, ...]

    @property
    def ok(self) -> bool:
        """Return whether the trace has no mismatch (skipped records aside)."""
        return not self.mismatches

    @property
    def status(self) -> str:
        """Return ``PASS`` (exact replay, nothing skipped) or ``FAIL``."""
        return "PASS" if self.ok and not self.skipped else "FAIL"

    def summary(self, *, limit: int = 10) -> str:
        """Return a short report: status, counts, and the first ``limit`` problems."""
        lines = [
            f"arm {self.arm}: {self.status} through window {self.through_window} "
            f"({self.checked_slots} planned slots, {len(self.mismatches)} mismatches, "
            f"{len(self.skipped)} skipped)"
        ]
        lines += [f"  {mismatch.describe()}" for mismatch in self.mismatches[:limit]]
        lines += [
            f"  skipped at window {event.window} microbatch {event.microbatch} lane {event.lane}: "
            f"{event.qualified_id} ({event.reason})"
            for event in self.skipped[:limit]
        ]
        return "\n".join(lines)

    def raise_for_mismatch(self, *, allow_skipped: bool = False) -> None:
        """Raise :class:`ReplayMismatchError` on any mismatch (and on skips unless allowed)."""
        if self.mismatches or (self.skipped and not allow_skipped):
            raise ReplayMismatchError(self)


def compare_trace(
    plan: SchedulePlan, trace: TraceRecorder | TraceCheckpoint, *, through_window: int | None = None
) -> TraceComparison:
    """Compare an observed trace with the plan for windows ``[0, through_window)``.

    ``through_window`` defaults to a checkpoint's ``next_window``, or to the plan's last window
    for a live recorder. Every planned slot in range must be observed exactly once with the
    planned identity, occurrence and augmentation seed; each rank must consume in plan order;
    resumed segments must not consume windows before their resume point; nothing may be observed
    beyond the range. Skipped records are listed separately.
    """
    if through_window is None:
        through_window = (
            trace.next_window if isinstance(trace, TraceCheckpoint) else plan.regime.windows
        )
    _check_int(through_window, "through_window")
    if through_window > plan.regime.windows:
        raise ReplayTraceError(
            f"through_window {through_window} exceeds the plan's {plan.regime.windows} windows"
        )
    mismatches: list[TraceMismatch] = []
    skipped: list[ObservedEvent] = []

    def add(
        kind: str,
        window: int | None,
        microbatch: int | None,
        lane: int | None,
        planned: Iterable[str],
        observed: Iterable[str],
        detail: str = "",
    ) -> None:
        mismatches.append(
            TraceMismatch(kind, window, microbatch, lane, tuple(planned), tuple(observed), detail)
        )

    planned = {record.slot: record for record in plan.records if record.window < through_window}
    if trace.plan_digest != plan.digest:
        add(
            "plan",
            None,
            None,
            None,
            (),
            (),
            f"trace was recorded against plan {trace.plan_digest[:16]}, not {plan.digest[:16]}",
        )
        return TraceComparison(
            trace.arm, plan.digest, through_window, len(planned), tuple(mismatches), ()
        )

    starts = tuple(trace.segment_starts)
    if not starts or starts[0] != 0:
        add(
            "restart",
            None,
            None,
            None,
            (),
            (),
            f"the first segment must start at window 0, got {starts}",
        )
    for index in range(1, len(starts)):
        if starts[index] < starts[index - 1]:
            add(
                "restart",
                starts[index],
                None,
                None,
                (),
                (),
                f"segment {index} resumes at window {starts[index]}, before segment "
                f"{index - 1}'s start {starts[index - 1]}",
            )

    by_slot: dict[tuple[int, int, int], list[ObservedEvent]] = defaultdict(list)
    early: dict[tuple[int, int, int], list[ObservedEvent]] = defaultdict(list)
    beyond: dict[tuple[int, int], list[ObservedEvent]] = defaultdict(list)
    for event in trace.events:
        if event.segment >= len(starts):
            add(
                "restart",
                event.window,
                event.microbatch,
                event.lane,
                (),
                (event.qualified_id,),
                f"event names segment {event.segment}, but the trace has {len(starts)} segments",
            )
        elif event.window < starts[event.segment]:
            early[(event.segment, event.window, event.microbatch)].append(event)
        elif event.window >= through_window:
            beyond[(event.window, event.microbatch)].append(event)
        else:
            by_slot[event.slot].append(event)

    for (segment, window, microbatch), events in sorted(early.items()):
        try:
            record_ids = plan.batch(window, microbatch).example_ids
        except ReplayTraceError:
            record_ids = ()
        add(
            "restart",
            window,
            microbatch,
            None,
            record_ids,
            (event.qualified_id for event in events),
            f"segment {segment} resumed at window {starts[segment]} but consumed window {window} again",
        )
    for (window, microbatch), events in sorted(beyond.items()):
        add(
            "unplanned",
            window,
            microbatch,
            None,
            (),
            (event.qualified_id for event in events),
            f"observed beyond the compared range (windows before {through_window})",
        )

    wrong: list[tuple[ScheduleRecord, ObservedEvent]] = []
    missing: list[ScheduleRecord] = []
    correct: Counter[tuple[Identity, int]] = Counter()
    skipped_here: Counter[tuple[Identity, int]] = Counter()
    for slot, record in planned.items():
        events = by_slot.get(slot, [])
        if not events:
            missing.append(record)
        elif len(events) > 1:
            skips = [e for e in events if e.status == SKIPPED and e.identity == record.identity]
            skipped += skips
            refilled = bool(skips) and any(e.status == CONSUMED for e in events)
            add(
                "replaced" if refilled else "duplicated",
                *slot,
                (record.qualified_id,),
                (event.qualified_id for event in events),
                "a skipped record's slot was refilled with another example"
                if refilled
                else f"slot observed {len(events)} times",
            )
        elif events[0].identity != record.identity:
            wrong.append((record, events[0]))
        else:
            event = events[0]
            done = skipped_here if event.status == SKIPPED else correct
            done[(record.identity, record.occurrence)] += 1
            if (event.occurrence, event.augmentation_seed) != (
                record.occurrence,
                record.augmentation_seed,
            ):
                add(
                    "field",
                    *slot,
                    (record.qualified_id,),
                    (event.qualified_id,),
                    f"occurrence/augmentation_seed planned ({record.occurrence}, "
                    f"{record.augmentation_seed}), observed ({event.occurrence}, "
                    f"{event.augmentation_seed})",
                )
            if event.status == SKIPPED:
                skipped.append(event)
    for slot, events in sorted(by_slot.items()):
        if slot not in planned:
            add(
                "unplanned",
                *slot,
                (),
                (event.qualified_id for event in events),
                "the plan has no such slot",
            )

    # Misplaced events are classified by (identity, occurrence): an occurrence still pending at
    # another slot was reordered, one already consumed at its own slot was duplicated (replayed),
    # anything else (including one reported skipped at its own slot) replaced the planned record.
    pending: Counter[tuple[Identity, int]] = Counter(
        (record.identity, record.occurrence) for record, _ in wrong
    )
    pending.update((record.identity, record.occurrence) for record in missing)
    for record, event in wrong:
        key = (event.identity, event.occurrence)
        if pending[key] > 0:
            pending[key] -= 1
            kind, detail = "reordered", "this occurrence is planned at another slot"
        elif correct[key] > 0:
            kind, detail = "duplicated", "this occurrence was already consumed at its own slot"
        elif skipped_here[key] > 0:
            kind, detail = (
                "replaced",
                "this occurrence was reported skipped at its own slot and consumed here instead",
            )
        else:
            kind, detail = (
                "replaced",
                "this occurrence is not pending anywhere in the compared range",
            )
        add(kind, *record.slot, (record.qualified_id,), (event.qualified_id,), detail)
    for record in missing:
        add("dropped", *record.slot, (record.qualified_id,), (), "never consumed or reported")

    per_rank: dict[tuple[int, int], list[ObservedEvent]] = defaultdict(list)
    for event in trace.events:
        if event.slot in planned and event.segment < len(starts):
            per_rank[(event.segment, event.rank)].append(event)
    for (segment, rank), events in sorted(per_rank.items()):
        last: ObservedEvent | None = None
        for event in events:
            if last is not None and planned[event.slot].order < planned[last.slot].order:
                add(
                    "reordered",
                    *event.slot,
                    (planned[event.slot].qualified_id,),
                    (last.qualified_id, event.qualified_id),
                    f"rank {rank} consumed {event.qualified_id} after {last.qualified_id} "
                    f"in segment {segment}, against plan order",
                )
            last = event

    return TraceComparison(
        arm=trace.arm,
        plan_digest=plan.digest,
        through_window=through_window,
        checked_slots=len(planned),
        mismatches=tuple(mismatches),
        skipped=tuple(skipped),
    )


def resume_point(plan: SchedulePlan, checkpoint: TraceCheckpoint) -> int:
    """Verify a checkpoint's trace against the plan and return the window to resume at.

    Raises :class:`ReplayMismatchError` when the trace through ``next_window`` has any mismatch
    (skipped records are allowed; they stay reported in the trace). The resumed run must start
    its feed and its recorder at the returned window: :meth:`PlanFeed.iter_rank` with
    ``start_window=`` and :meth:`TraceRecorder.resume`.
    """
    comparison = compare_trace(plan, checkpoint, through_window=checkpoint.next_window)
    comparison.raise_for_mismatch(allow_skipped=True)
    return checkpoint.next_window


# --------------------------------------------------------------------------------------------
# Generating the plan from the reference sampler (the seam)
# --------------------------------------------------------------------------------------------

_IDS_FIELD = "_replay_example_ids"
_KEY_FIELD = "_replay_source_key"

LoaderFactory = Callable[..., Iterable[Mapping[str, Any]]]
"""Builds a joint loader like the reference: ``factory(source_loaders, weights, *, seed,
grad_accum_steps, max_steps, sample_every)``. It must tag batches with ``_source_id`` and
``_task_id`` as the reference does."""


class _IdBatchLoader:
    """Re-iterable stand-in for one rank's per-source ``DataLoader``, yielding example IDs.

    Mirrors ``DataLoader(iterable_dataset, batch_size=B)`` with PR #21's ``num_workers=0`` and the
    default ``drop_last=False``: contiguous batches of ``B`` IDs, the last one possibly partial,
    starting again from the first ID on every ``iter()``. The reference loader re-iterates an
    exhausted source, which is where intentional repetitions come from.
    """

    def __init__(self, source_key: str, example_ids: Sequence[str], batch_size: int) -> None:
        self._source_key = source_key
        self._ids = tuple(example_ids)
        self._batch_size = batch_size

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for start in range(0, len(self._ids), self._batch_size):
            yield {
                _KEY_FIELD: self._source_key,
                _IDS_FIELD: self._ids[start : start + self._batch_size],
            }


def reference_joint_loader(
    source_loaders: Mapping[str, Iterable[dict[str, Any]]],
    weights: Mapping[str, float],
    *,
    seed: int,
    grad_accum_steps: int,
    max_steps: int,
    sample_every: str,
) -> Iterable[Mapping[str, Any]]:
    """Build the PR #21 ``HomogeneousJointLoader``: the default seam, imported lazily."""
    from src.data.joint_omnimodal import HomogeneousJointLoader

    return HomogeneousJointLoader(
        source_loaders,
        weights,
        seed=seed,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        sample_every=sample_every,
    )


def regime_from_preset(
    mixture_config: Mapping[str, Any],
    preset: str,
    *,
    seed: int,
    windows: int,
    accumulation: int = 1,
    reference_ranks: int = 1,
    per_rank_batch: int = 1,
    sample_every: str = "microbatch",
    name: str | None = None,
) -> RegimeSpec:
    """Resolve a PR #21 mixture preset into a regime the way the reference trainer does.

    Calls ``resolve_hierarchical_preset(mixture_config, preset, expand_buckets=True)``, the call
    ``build_omnimodal_joint_loader`` makes, so the source keys, weights and their order match
    the reference sampler's.
    """
    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    weights = resolve_hierarchical_preset(mixture_config, preset, expand_buckets=True)
    return RegimeSpec(
        name=name or preset,
        seed=seed,
        weights=tuple(weights.items()),
        windows=windows,
        accumulation=accumulation,
        reference_ranks=reference_ranks,
        per_rank_batch=per_rank_batch,
        sample_every=sample_every,
    )


def _augmentation_seed(regime: RegimeSpec, window: int, microbatch: int, lane: int) -> int:
    text = canonical_json(["augmentation_seed", regime.name, regime.seed, window, microbatch, lane])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:15], 16)


def _drawn_source_key(batches: Sequence[Mapping[str, Any]], window: int, microbatch: int) -> str:
    keys: list[str] = []
    for rank, batch in enumerate(batches):
        where = f"rank {rank} window {window} microbatch {microbatch}"
        if not isinstance(batch, Mapping) or _IDS_FIELD not in batch or _KEY_FIELD not in batch:
            raise ReplayTraceError(f"{where}: the loader returned a batch the seam did not create")
        tagged = batch.get("_source_id")
        if tagged != batch[_KEY_FIELD] or batch.get("_task_id") != split_source_key(tagged)[0]:
            raise ReplayTraceError(
                f"{where}: a batch from {batch[_KEY_FIELD]!r} was tagged "
                f"_source_id={tagged!r}, _task_id={batch.get('_task_id')!r}"
            )
        keys.append(tagged)
    if len(set(keys)) != 1:
        raise ReplayTraceError(
            f"window {window} microbatch {microbatch}: reference ranks drew different sources "
            f"{keys}; the sampler must be synchronized by seed"
        )
    return keys[0]


def _check_streams(regime: RegimeSpec, streams: Mapping[str, Sequence[Sequence[str]]]) -> list[str]:
    enabled = [key for key, weight in regime.weights if weight > 0.0]
    unknown = sorted(set(streams) - {key for key, _ in regime.weights})
    if unknown:
        raise ReplayTraceError(f"streams name source keys outside the regime: {unknown}")
    missing = [key for key in enabled if key not in streams]
    if missing:
        raise ReplayTraceError(f"no example-ID streams for enabled source keys {missing}")
    for key in enabled:
        per_rank = streams[key]
        if isinstance(per_rank, str) or len(per_rank) != regime.reference_ranks:
            raise ReplayTraceError(
                f"streams[{key!r}] must hold one ID sequence per reference rank "
                f"({regime.reference_ranks})"
            )
        for rank, example_ids in enumerate(per_rank):
            if isinstance(example_ids, str) or not example_ids:
                raise ReplayTraceError(f"streams[{key!r}][{rank}] must be a nonempty ID sequence")
            for example_id in example_ids:
                _check_name(example_id, f"streams[{key!r}][{rank}] example ID")
    return enabled


def build_schedule(
    regime: RegimeSpec,
    streams: Mapping[str, Sequence[Sequence[str]]],
    *,
    loader_factory: LoaderFactory | None = None,
) -> SchedulePlan:
    """Generate the regime's global schedule by driving the reference loader over ID streams.

    ``streams[source_key][rank]`` lists, in order, the example IDs that reference rank
    ``rank``'s loader for ``source_key`` yields in one pass, after that dataset's own shard
    order, rank partition and exclusions (the split manifest and the resolved PR #21 loaders
    supply this). As each PR #21 rank builds its own joint loader with the same seed, one
    reference loader is built per reference rank; logical microbatch ``k`` is microbatch ``k``
    of every rank, concatenated rank-major.

    The seam reuses the reference for the source draws (``HierarchicalStepSampler``), the
    ``microbatch`` and ``step`` modes, accumulation grouping, ``max_steps``, re-iteration of an
    exhausted source (intentional repetition) and source tagging. It does not reproduce dataset
    internals: per-source order, rank partitioning, the skip filters (``skip_overlength``,
    ``skip_invalid_targets``, the ALM Edit eval filter), resampled SciTS streams and collation
    must already be reflected in ``streams``. Give a resampled source at least as many IDs as
    the plan consumes, or its wrap-around shows up as repetition.

    Args:
        regime: The regime (weights in reference order, seed, windows, topology).
        streams: Per source key, one ordered ID sequence per reference rank.
        loader_factory: The seam; defaults to :func:`reference_joint_loader`.

    Returns:
        The plan: ``regime.windows * regime.accumulation`` logical microbatches.
    """
    enabled = _check_streams(regime, streams)
    factory = loader_factory or reference_joint_loader
    weights = dict(regime.weights)
    iterators: list[Iterator[Mapping[str, Any]]] = []
    for rank in range(regime.reference_ranks):
        loaders = {
            key: _IdBatchLoader(key, streams[key][rank], regime.per_rank_batch) for key in enabled
        }
        loader = factory(
            loaders,
            weights,
            seed=regime.seed,
            grad_accum_steps=regime.accumulation,
            max_steps=regime.windows,
            sample_every=regime.sample_every,
        )
        iterators.append(iter(loader))

    records: list[ScheduleRecord] = []
    seen: Counter[Identity] = Counter()
    total = regime.windows * regime.accumulation
    for index in range(total):
        window, microbatch = divmod(index, regime.accumulation)
        batches: list[Mapping[str, Any]] = []
        for rank, iterator in enumerate(iterators):
            batch = next(iterator, None)
            if batch is None:
                raise ReplayTraceError(
                    f"the loader for reference rank {rank} stopped after {index} of {total} microbatches"
                )
            batches.append(batch)
        source, bucket = split_source_key(_drawn_source_key(batches, window, microbatch))
        lane = 0
        for batch in batches:
            for example_id in batch[_IDS_FIELD]:
                identity = (source, bucket, example_id)
                records.append(
                    ScheduleRecord(
                        order=len(records),
                        window=window,
                        microbatch=microbatch,
                        lane=lane,
                        source=source,
                        bucket=bucket,
                        example_id=example_id,
                        occurrence=seen[identity],
                        augmentation_seed=_augmentation_seed(regime, window, microbatch, lane),
                    )
                )
                seen[identity] += 1
                lane += 1
    for rank, iterator in enumerate(iterators):
        if next(iterator, None) is not None:
            raise ReplayTraceError(
                f"the loader for reference rank {rank} yields more than {total} microbatches"
            )
    return SchedulePlan(regime, records)


# --------------------------------------------------------------------------------------------
# Feeding arms: identical logical batches, private resharding
# --------------------------------------------------------------------------------------------

Resharder = Callable[[Sequence[ScheduleRecord], int], Sequence[Sequence[ScheduleRecord]]]
"""Splits one logical batch into per-rank views: ``reshard(records, ranks)``."""


def contiguous_reshard(
    records: Sequence[ScheduleRecord], ranks: int
) -> tuple[tuple[ScheduleRecord, ...], ...]:
    """Split a logical batch into ``ranks`` contiguous views; earlier ranks take the remainder."""
    base, extra = divmod(len(records), ranks)
    views: list[tuple[ScheduleRecord, ...]] = []
    start = 0
    for rank in range(ranks):
        size = base + (1 if rank < extra else 0)
        views.append(tuple(records[start : start + size]))
        start += size
    return tuple(views)


def strided_reshard(
    records: Sequence[ScheduleRecord], ranks: int
) -> tuple[tuple[ScheduleRecord, ...], ...]:
    """Deal a logical batch round-robin: rank ``r`` takes lanes ``r, r + ranks, ...``."""
    return tuple(tuple(records[rank::ranks]) for rank in range(ranks))


@dataclass(frozen=True)
class RankView:
    """One rank's private share of a planned logical batch."""

    window: int
    microbatch: int
    rank: int
    records: tuple[ScheduleRecord, ...]


def check_reshard_union(batch: LogicalBatch, views: Sequence[Sequence[ScheduleRecord]]) -> None:
    """Check that per-rank views union back to the planned logical batch, in order.

    Every planned record must sit in exactly one view, no view may hold a record from outside
    the batch, and each view must keep plan order. Raises :class:`ReshardError` naming the
    window, microbatch and example IDs otherwise.
    """
    by_order = {record.order: record for record in batch.records}
    seen: Counter[int] = Counter()
    problems: list[str] = []
    for rank, view in enumerate(views):
        last = -1
        for record in view:
            if not isinstance(record, ScheduleRecord) or by_order.get(record.order) != record:
                label = record.qualified_id if isinstance(record, ScheduleRecord) else repr(record)
                problems.append(f"rank {rank} holds {label}, which is not in this logical batch")
                continue
            if record.order < last:
                problems.append(f"rank {rank} holds {record.qualified_id} out of plan order")
            last = max(last, record.order)
            seen[record.order] += 1
    for order, record in by_order.items():
        if seen[order] != 1:
            problems.append(
                f"{record.qualified_id} (lane {record.lane}) appears {seen[order]} times, not once"
            )
    if problems:
        raise ReshardError(
            f"window {batch.window} microbatch {batch.microbatch}: per-rank views do not union "
            "back to the plan: " + "; ".join(problems)
        )


class PlanFeed:
    """Feed one arm the plan's logical batches, privately resharded over its ranks.

    Every arm builds its feed from the same :class:`SchedulePlan`, so the logical batches are
    identical across arms whatever their topology. ``reshard`` may split each logical batch
    differently (for example :func:`contiguous_reshard` or :func:`strided_reshard`), but every
    split is checked with :func:`check_reshard_union` before a rank sees it. A partial logical
    batch can leave some ranks with an empty view; the arm must then weight its loss exactly
    rather than borrow another record. A resumed run starts at :func:`resume_point`.
    """

    def __init__(
        self, plan: SchedulePlan, *, ranks: int = 1, reshard: Resharder = contiguous_reshard
    ) -> None:
        if not isinstance(plan, SchedulePlan):
            raise ReplayTraceError(f"plan must be a SchedulePlan, got {plan!r}")
        self.plan = plan
        self.ranks = _check_int(ranks, "ranks", minimum=1)
        self._reshard = reshard

    def logical_batches(self, *, start_window: int = 0) -> Iterator[LogicalBatch]:
        """Yield the plan's logical batches from ``start_window`` (0, or a resume point) on."""
        return self.plan.iter_batches(start_window=start_window)

    def views(self, batch: LogicalBatch) -> tuple[RankView, ...]:
        """Reshard one of the plan's logical batches and return its checked per-rank views."""
        if self.plan.batch(batch.window, batch.microbatch) != batch:
            raise ReshardError(
                f"window {batch.window} microbatch {batch.microbatch}: not this plan's logical batch"
            )
        views = tuple(tuple(view) for view in self._reshard(batch.records, self.ranks))
        if len(views) != self.ranks:
            raise ReshardError(
                f"window {batch.window} microbatch {batch.microbatch}: reshard returned "
                f"{len(views)} views for {self.ranks} ranks"
            )
        check_reshard_union(batch, views)
        return tuple(
            RankView(batch.window, batch.microbatch, rank, view) for rank, view in enumerate(views)
        )

    def iter_rank(self, rank: int, *, start_window: int = 0) -> Iterator[RankView]:
        """Yield rank ``rank``'s checked view of every logical batch from ``start_window`` on."""
        _check_int(rank, "rank")
        if rank >= self.ranks:
            raise ReplayTraceError(f"rank {rank} is outside this feed's {self.ranks} ranks")
        for batch in self.logical_batches(start_window=start_window):
            yield self.views(batch)[rank]


# --------------------------------------------------------------------------------------------
# Frozen held-out feed
# --------------------------------------------------------------------------------------------

_HELDOUT_FIELDS = ("prompt", "history", "target", "metadata")


@dataclass(frozen=True)
class HeldOutRecord:
    """One held-out example with everything an arm or a scorer may read.

    ``prompt``, ``history``, ``target`` and ``metadata`` must be JSON data (see
    :func:`canonical_json`); convert arrays to lists first. ``history`` holds input histories
    (for example a forecast context) and ``metadata`` the inference-time metadata. ``target``
    is for scorers only: :meth:`FrozenHeldOutFeed.inputs` leaves it out.
    """

    example_id: str
    source: str
    bucket: str | None
    split: str
    prompt: Any
    target: Any
    history: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_name(self.example_id, "example_id")
        _check_name(self.source, "source")
        _check_bucket(self.bucket, "bucket")
        _check_name(self.split, "split")
        if not isinstance(self.metadata, Mapping):
            raise ReplayTraceError(f"metadata of {self.qualified_id} must be a mapping")

    @property
    def identity(self) -> Identity:
        """Return ``(source, bucket, example_id)``."""
        return (self.source, self.bucket, self.example_id)

    @property
    def qualified_id(self) -> str:
        """Return ``source[/bucket]:example_id``."""
        return qualified_id(self.identity)


@dataclass(frozen=True)
class HeldOutInput:
    """The target-free view of a held-out record that arms receive."""

    example_id: str
    source: str
    bucket: str | None
    split: str
    prompt: Any
    history: Any
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class HeldOutEntry:
    """One frozen manifest row: identity, split and per-field content digests."""

    example_id: str
    source: str
    bucket: str | None
    split: str
    prompt_digest: str
    history_digest: str
    target_digest: str
    metadata_digest: str

    @classmethod
    def of(cls, record: HeldOutRecord) -> HeldOutEntry:
        """Digest one record's prompt, history, target and metadata."""
        digests = {name: content_digest(getattr(record, name)) for name in _HELDOUT_FIELDS}
        return cls(
            example_id=record.example_id,
            source=record.source,
            bucket=record.bucket,
            split=record.split,
            prompt_digest=digests["prompt"],
            history_digest=digests["history"],
            target_digest=digests["target"],
            metadata_digest=digests["metadata"],
        )

    @property
    def identity(self) -> Identity:
        """Return ``(source, bucket, example_id)``."""
        return (self.source, self.bucket, self.example_id)

    def as_row(self) -> list[Any]:
        """Return the compact JSON row used in serialized manifests."""
        return [
            self.example_id,
            self.source,
            self.bucket,
            self.split,
            self.prompt_digest,
            self.history_digest,
            self.target_digest,
            self.metadata_digest,
        ]


@dataclass(frozen=True)
class HeldOutManifest:
    """The frozen, ordered digest manifest of one held-out feed.

    ``diagnostic`` marks a manifest frozen from a reduced subset; such a feed never counts as a
    held-out result.
    """

    name: str
    entries: tuple[HeldOutEntry, ...]
    diagnostic: bool = False

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "kind": "heldout_manifest",
            "name": self.name,
            "diagnostic": self.diagnostic,
            "entries": [entry.as_row() for entry in self.entries],
        }

    @property
    def digest(self) -> str:
        """Return the SHA-256 digest over the name, the diagnostic flag and every entry in order."""
        return content_digest(self._payload())

    def to_json(self) -> str:
        """Serialize the manifest, including its digest, as canonical JSON."""
        payload = self._payload()
        payload["digest"] = self.digest
        return canonical_json(payload)

    @classmethod
    def from_json(cls, text: str) -> HeldOutManifest:
        """Load a manifest and verify its schema and digest; an edited manifest is refused."""
        data = json.loads(text)
        if data.get("schema") != SCHEMA_VERSION or data.get("kind") != "heldout_manifest":
            raise ReplayTraceError(
                f"not a {SCHEMA_VERSION} held-out manifest: schema={data.get('schema')!r}, "
                f"kind={data.get('kind')!r}"
            )
        manifest = cls(
            name=data["name"],
            entries=tuple(HeldOutEntry(*row) for row in data["entries"]),
            diagnostic=data["diagnostic"],
        )
        if data.get("digest") != manifest.digest:
            raise ReplayTraceError(
                f"held-out manifest digest mismatch: file says {data.get('digest')!r}, content "
                f"hashes to {manifest.digest!r}"
            )
        return manifest


def freeze_heldout(
    records: Iterable[HeldOutRecord], *, name: str, diagnostic: bool = False
) -> HeldOutManifest:
    """Freeze held-out records, in their given order, into a digest manifest."""
    _check_name(name, "manifest name")
    frozen = tuple(records)
    if not frozen:
        raise ReplayTraceError("a held-out manifest needs at least one record")
    counts = Counter(record.identity for record in frozen)
    duplicates = sorted(qualified_id(identity) for identity, count in counts.items() if count > 1)
    if duplicates:
        raise ReplayTraceError(f"held-out records repeat identities: {duplicates}")
    return HeldOutManifest(name, tuple(HeldOutEntry.of(record) for record in frozen), diagnostic)


def verify_heldout(records: Sequence[HeldOutRecord], manifest: HeldOutManifest) -> None:
    """Check held-out records against a frozen manifest.

    Raises :class:`HeldOutDigestError` naming every problem: added, missing or repeated records
    (``membership``), a changed order (``order``), a changed split (``identity``), or edited
    ``prompt``, ``history``, ``target`` or ``metadata`` content.
    """
    expected = [entry.identity for entry in manifest.entries]
    actual = [record.identity for record in records]
    problems: list[tuple[str, str]] = []
    if Counter(expected) != Counter(actual):
        missing = Counter(expected) - Counter(actual)
        extra = Counter(actual) - Counter(expected)
        problems += [
            (qualified_id(identity), "membership") for identity in sorted(missing, key=qualified_id)
        ]
        problems += [
            (qualified_id(identity), "membership") for identity in sorted(extra, key=qualified_id)
        ]
    elif expected != actual:
        # Same multiset of identities, so both lists have the same length.
        problems += [
            (
                f"position {position}: expected {qualified_id(want)}, got {qualified_id(got)}",
                "order",
            )
            for position, (want, got) in enumerate(zip(expected, actual, strict=True))
            if want != got
        ]
    else:
        for entry, record in zip(manifest.entries, records, strict=True):
            observed = HeldOutEntry.of(record)
            if observed.split != entry.split:
                problems.append((record.qualified_id, "identity"))
            for name in _HELDOUT_FIELDS:
                if getattr(observed, f"{name}_digest") != getattr(entry, f"{name}_digest"):
                    problems.append((record.qualified_id, name))
    if problems:
        listed = ", ".join(f"{where} ({what})" for where, what in problems[:10])
        raise HeldOutDigestError(
            f"held-out feed {manifest.name!r} does not match its frozen manifest: {listed}"
            + (f" and {len(problems) - 10} more" if len(problems) > 10 else ""),
            problems,
        )


class FrozenHeldOutFeed:
    """A held-out feed whose order and content are pinned by a :class:`HeldOutManifest`.

    Construction and every iteration verify the records against the manifest: order,
    membership, input histories, prompt content, targets and inference-time metadata. Arms
    iterate :meth:`inputs` (target-free) in the frozen order; scorers read :meth:`records`. A
    feed restricted to a reduced subset is marked diagnostic.
    """

    def __init__(self, records: Iterable[HeldOutRecord], manifest: HeldOutManifest) -> None:
        self._records = tuple(records)
        self.manifest = manifest
        verify_heldout(self._records, manifest)

    @property
    def diagnostic(self) -> bool:
        """Return whether this feed covers a reduced, diagnostic-only subset."""
        return self.manifest.diagnostic

    def verify(self) -> None:
        """Re-check every record against the manifest (records may hold mutable mappings)."""
        verify_heldout(self._records, self.manifest)

    def records(self) -> tuple[HeldOutRecord, ...]:
        """Return the verified records, targets included, in frozen order (for scorers)."""
        self.verify()
        return self._records

    def inputs(self) -> Iterator[HeldOutInput]:
        """Yield the verified, target-free inputs in frozen order (for arms)."""
        self.verify()
        for record in self._records:
            yield HeldOutInput(
                example_id=record.example_id,
                source=record.source,
                bucket=record.bucket,
                split=record.split,
                prompt=record.prompt,
                history=record.history,
                metadata=record.metadata,
            )

    def restricted_to(self, subset: DiagnosticSubset) -> FrozenHeldOutFeed:
        """Return a diagnostic feed over ``subset``'s members, keeping the frozen order."""
        if not isinstance(subset, DiagnosticSubset):
            raise ReplayTraceError("a reduced held-out feed needs a DiagnosticSubset")
        self.verify()
        members = set(subset.members)
        unknown = members - {record.identity for record in self._records}
        if unknown:
            raise ReplayTraceError(
                f"subset names records outside this feed: {sorted(qualified_id(i) for i in unknown)}"
            )
        kept = [record for record in self._records if record.identity in members]
        manifest = freeze_heldout(kept, name=f"{self.manifest.name}:diagnostic", diagnostic=True)
        return FrozenHeldOutFeed(kept, manifest)


# --------------------------------------------------------------------------------------------
# Length preflight across arms
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LengthItem:
    """One example to preflight; ``payload`` goes unchanged to every arm's length function."""

    example_id: str
    source: str
    bucket: str | None
    payload: Any

    def __post_init__(self) -> None:
        _check_name(self.example_id, "example_id")
        _check_name(self.source, "source")
        _check_bucket(self.bucket, "bucket")

    @property
    def identity(self) -> Identity:
        """Return ``(source, bucket, example_id)``."""
        return (self.source, self.bucket, self.example_id)


@dataclass(frozen=True)
class ArmLengthBudget:
    """One arm's native length function and limit.

    ``length_fn(payload)`` returns the arm's full native length for an example: its own
    tokenizer, role delimiters, observation rows and any copies, tails or markers its layout
    adds. The preflight only compares that length with ``max_length``; it never truncates.
    """

    arm: str
    length_fn: Callable[[Any], int]
    max_length: int
    unit: str = "positions"

    def __post_init__(self) -> None:
        _check_name(self.arm, "arm")
        _check_int(self.max_length, f"max_length of arm {self.arm!r}", minimum=1)
        _check_name(self.unit, "unit")
        if not callable(self.length_fn):
            raise ReplayTraceError(f"length_fn of arm {self.arm!r} must be callable")


@dataclass(frozen=True)
class LengthMisfit:
    """An example that exceeds an arm's limit; it is reported, never truncated."""

    arm: str
    example_id: str
    source: str
    bucket: str | None
    length: int
    limit: int
    unit: str

    @property
    def qualified_id(self) -> str:
        """Return ``source[/bucket]:example_id``."""
        return qualified_id((self.source, self.bucket, self.example_id))

    def describe(self) -> str:
        """Return a one-line description naming the arm, example and lengths."""
        return (
            f"{self.arm}: {self.qualified_id} needs {self.length} {self.unit}, limit {self.limit}"
        )


@dataclass(frozen=True)
class ArmCoverage:
    """How many preflighted examples fit one arm, overall and per source key."""

    arm: str
    fitting: int
    total: int
    by_source: tuple[tuple[str, int, int], ...]

    @property
    def fraction(self) -> float:
        """Return ``fitting / total``."""
        return self.fitting / self.total


@dataclass(frozen=True)
class DiagnosticSubset:
    """A common reduced subset of examples: for diagnostics only, never a held-out result."""

    members: tuple[Identity, ...]
    excluded: tuple[Identity, ...]
    reason: str
    label: str = DIAGNOSTIC_LABEL

    def __post_init__(self) -> None:
        if self.label != DIAGNOSTIC_LABEL:
            raise ReplayTraceError(f"a reduced subset must be labelled {DIAGNOSTIC_LABEL!r}")
        _check_name(self.reason, "reason")

    @property
    def counts_as_heldout(self) -> bool:
        """Return ``False``: a reduced subset never stands in for the held-out split."""
        return False


@dataclass(frozen=True)
class LengthPreflightReport:
    """Per-arm misfits and coverage from :func:`preflight_lengths`."""

    items: tuple[Identity, ...]
    misfits: tuple[LengthMisfit, ...]
    coverage: tuple[ArmCoverage, ...]
    common_fitting: tuple[Identity, ...]

    @property
    def passed(self) -> bool:
        """Return whether every example fits every arm."""
        return not self.misfits

    def summary(self) -> str:
        """Return a short report: per-arm coverage, then every misfit."""
        lines = [
            f"{coverage.arm}: {coverage.fitting}/{coverage.total} fit ({coverage.fraction:.1%})"
            for coverage in self.coverage
        ]
        lines += [f"  {misfit.describe()}" for misfit in self.misfits]
        return "\n".join(lines)

    def reduced_subset(self, reason: str) -> DiagnosticSubset:
        """Return the examples that fit every arm as a labelled diagnostic subset."""
        kept = set(self.common_fitting)
        return DiagnosticSubset(
            members=self.common_fitting,
            excluded=tuple(identity for identity in self.items if identity not in kept),
            reason=reason,
        )


def preflight_lengths(
    items: Iterable[LengthItem], budgets: Sequence[ArmLengthBudget]
) -> LengthPreflightReport:
    """Check every example's native length on every arm before any run.

    Each arm's ``length_fn`` sees each example's full payload; nothing is cut. Every example that
    exceeds an arm's limit is reported with its ID, and per-arm coverage (overall and per
    source key) is computed. Use :meth:`LengthPreflightReport.reduced_subset` for a common
    subset, which is always labelled diagnostic.
    """
    checked = tuple(items)
    if not checked:
        raise ReplayTraceError("preflight_lengths needs at least one example")
    identities = tuple(item.identity for item in checked)
    repeated = sorted(qualified_id(i) for i, count in Counter(identities).items() if count > 1)
    if repeated:
        raise ReplayTraceError(f"preflight items repeat identities: {repeated}")
    if not budgets:
        raise ReplayTraceError("preflight_lengths needs at least one arm budget")
    arms = [budget.arm for budget in budgets]
    if len(set(arms)) != len(arms):
        raise ReplayTraceError(f"arm names must be unique, got {arms}")

    misfits: list[LengthMisfit] = []
    coverage: list[ArmCoverage] = []
    fits_all = dict.fromkeys(identities, True)
    for budget in budgets:
        per_source: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        fitting = 0
        for item in checked:
            length = budget.length_fn(item.payload)
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ReplayTraceError(
                    f"arm {budget.arm!r} returned length {length!r} for "
                    f"{qualified_id(item.identity)}; expected an integer >= 0"
                )
            counts = per_source[join_source_key(item.source, item.bucket)]
            counts[1] += 1
            if length > budget.max_length:
                fits_all[item.identity] = False
                misfits.append(
                    LengthMisfit(
                        arm=budget.arm,
                        example_id=item.example_id,
                        source=item.source,
                        bucket=item.bucket,
                        length=length,
                        limit=budget.max_length,
                        unit=budget.unit,
                    )
                )
            else:
                fitting += 1
                counts[0] += 1
        coverage.append(
            ArmCoverage(
                arm=budget.arm,
                fitting=fitting,
                total=len(checked),
                by_source=tuple(
                    (key, fit, total) for key, (fit, total) in sorted(per_source.items())
                ),
            )
        )
    return LengthPreflightReport(
        items=identities,
        misfits=tuple(misfits),
        coverage=tuple(coverage),
        common_fitting=tuple(identity for identity in identities if fits_all[identity]),
    )
