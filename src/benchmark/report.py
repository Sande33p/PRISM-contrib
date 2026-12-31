"""The PR #21 three-arm benchmark report (spec "PR 16 benchmark", reporting).

The report joins three kinds of evidence for the planned runs and keeps their
statuses apart:

* integrity: each run's record of its inputs and exposure, checked against the
  plan manifest and the inputs declared before training (OLMo revision, split
  manifest, cache rows, projector lock, completed steps, examples per task,
  source counts and draw order);
* quality: every planned cell scored by ``scoring.score_cell`` from one set of
  expected examples per task, and every candidate cell paired with the OLMo
  cell of its seed by ``scoring.paired_contrast`` (shared bootstrap draws);
* cost: one measured ledger per run, scheduler reconciliation, peak memory,
  dedicated per-cell inference intervals and matched-compute checkpoints.

Missing evidence is ``BLOCKED`` and contradicting evidence is ``FAIL``. Rows
are never dropped and full coverage is never claimed while any is missing.
One seed is complete for its scope but labeled preliminary against the
three-seed plan. Strict reporting refuses anything short of ``PASS`` on every
axis, and fixture evidence. Plots are emitted as plot-ready JSON; nothing is
rendered here.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from src.benchmark import costs as C
from src.benchmark import olmo_reference as ref
from src.benchmark import plan as P
from src.benchmark import scoring as S

REPORT_SCHEMA: Final = "prism.pr21_benchmark_report.v1"
EVIDENCE_SCHEMA: Final = "prism.pr21_run_evidence.v1"
PASS: Final = S.PASS
FAIL: Final = S.FAIL
BLOCKED: Final = S.BLOCKED
REAL: Final = "real"
FIXTURE: Final = "fixture"
EVIDENCE_KINDS: Final = (REAL, FIXTURE)
WIDTH_KEY: Final = "out_width"
START_KEY: Final = "start_sha256"
# Spec: only the destination width may differ, 2,048 for OLMo and U2 and
# 5,120 for Nemotron; equal widths must start from identical tensors.
DESTINATION_WIDTHS: Final = MappingProxyType(
    {P.REFERENCE_ARM: 2048, P.U2_ARM: 2048, P.NEMOTRON_ARM: 5120}
)
MEMORY_KEYS: Final = ("device_allocated_gib", "device_reserved_gib", "host_gib")
_SHOWN: Final = 8


class ReportError(ValueError):
    """Report inputs that are malformed rather than merely incomplete."""


def _status(fails: Sequence[str], blocks: Sequence[str]) -> str:
    return FAIL if fails else BLOCKED if blocks else PASS


def _shown(values: Iterable[Any]) -> str:
    items = sorted((str(value) for value in values), key=str)
    text = ", ".join(items[:_SHOWN])
    return text + (f" and {len(items) - _SHOWN} more" if len(items) > _SHOWN else "")


def _digest(value: Any) -> str:
    return hashlib.sha256(P.canonical_json(value).encode("utf-8")).hexdigest()


def cache_rows_digest(rows: Mapping[str, str]) -> str:
    """Return the sha256 of one task's cache rows: canonical JSON of example -> row digest."""
    return _digest(dict(sorted(rows.items())))


def _text(value: Any, what: str) -> str:
    if type(value) is not str or not value:
        raise ReportError(f"{what} must be a nonempty string")
    return value


def _count(value: Any, what: str) -> int:
    if type(value) is not int or value < 0:
        raise ReportError(f"{what} must be a nonnegative integer")
    return value


def _counts(value: Any, what: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ReportError(f"{what} must be a mapping")
    return {
        _text(key, f"{what} key"): _count(item, f"{what}[{key!r}]") for key, item in value.items()
    }


def _rows(value: Any, what: str) -> dict[str, dict[str, str]]:
    if not isinstance(value, Mapping):
        raise ReportError(f"{what} must map tasks to example -> row digest")
    out: dict[str, dict[str, str]] = {}
    for task, rows in value.items():
        if not isinstance(rows, Mapping):
            raise ReportError(f"{what}[{task!r}] must map examples to row digests")
        out[_text(task, f"{what} task")] = {
            _text(key, f"{what}[{task!r}] example"): _text(item, f"{what}[{task!r}][{key!r}]")
            for key, item in rows.items()
        }
    return out


def _settings(value: Any, what: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise ReportError(f"{what} must map modalities to projector settings")
    out: dict[str, dict[str, Any]] = {}
    for modality, settings in value.items():
        if not isinstance(settings, Mapping):
            raise ReportError(f"{what}[{modality!r}] must be a mapping of settings")
        out[_text(modality, f"{what} modality")] = dict(settings)
    return out


@dataclass(frozen=True)
class DeclaredInputs:
    """The frozen inputs every run must use, declared before any run starts.

    ``cache_rows`` maps each cached task to example ID -> row digest (an empty
    mapping for a task without cached features). ``projector_lock`` maps each
    modality to the locked PR #21 projector settings; only ``out_width`` may
    differ between arms, as ``destination_widths`` states.
    """

    split_sha256: str
    cache_rows: Mapping[str, Mapping[str, str]]
    projector_lock: Mapping[str, Mapping[str, Any]]
    olmo_revision: str = ref.OLMO_CHECKPOINT_PIN.revision
    destination_widths: Mapping[str, int] = DESTINATION_WIDTHS

    def __post_init__(self) -> None:
        _text(self.split_sha256, "split_sha256")
        _text(self.olmo_revision, "olmo_revision")
        _rows(self.cache_rows, "cache_rows")
        lock = _settings(self.projector_lock, "projector_lock")
        for modality, settings in lock.items():
            if WIDTH_KEY in settings or START_KEY in settings:
                raise ReportError(
                    f"projector_lock[{modality!r}] must not fix {WIDTH_KEY} or {START_KEY}"
                )
        widths = dict(self.destination_widths)
        if set(widths) != set(P.ARMS) or any(
            type(value) is not int or value <= 0 for value in widths.values()
        ):
            raise ReportError(f"destination_widths must give a positive width for {P.ARMS}")

    def record(self) -> dict[str, Any]:
        """Return the declared inputs as JSON data (cache rows as counts and digests)."""
        return {
            "olmo_revision": self.olmo_revision,
            "split_sha256": self.split_sha256,
            "cache_rows": {
                task: {"rows": len(rows), "sha256": cache_rows_digest(rows)}
                for task, rows in sorted(self.cache_rows.items())
            },
            "projector_lock": {key: dict(value) for key, value in self.projector_lock.items()},
            "destination_widths": dict(self.destination_widths),
        }


_EVIDENCE_FIELDS: Final = (
    "run_id",
    "arm",
    "seed",
    "regime",
    "evidence",
    "composed_config_sha256",
    "backbone_revision",
    "split_sha256",
    "leakage",
    "cache_rows",
    "projectors",
    "completed_steps",
    "task_examples",
    "source_counts",
    "trace_sha256",
    "resumed",
)


@dataclass(frozen=True)
class RunEvidence:
    """What one executed run recorded about its inputs and its exposure.

    A ``None`` item was not recorded, which blocks the run; a recorded value
    that contradicts the plan or the declared inputs fails it. ``evidence``
    says whether the run used real assets or fixtures. ``leakage`` maps a
    split pair to its count of shared examples, ``task_examples`` counts the
    examples each task and the replay source actually supplied, and
    ``trace_sha256`` digests the drawn source sequence across every resume.
    """

    run_id: str
    arm: str
    seed: int
    regime: str
    evidence: str
    composed_config_sha256: str | None = None
    backbone_revision: str | None = None
    split_sha256: str | None = None
    leakage: Mapping[str, int] | None = None
    cache_rows: Mapping[str, Mapping[str, str]] | None = None
    projectors: Mapping[str, Mapping[str, Any]] | None = None
    completed_steps: int | None = None
    task_examples: Mapping[str, int] | None = None
    source_counts: Mapping[str, int] | None = None
    trace_sha256: str | None = None
    resumed: bool = False

    def __post_init__(self) -> None:
        for name in ("run_id", "arm", "regime"):
            _text(getattr(self, name), name)
        if type(self.seed) is not int:
            raise ReportError("seed must be an integer")
        if self.evidence not in EVIDENCE_KINDS:
            raise ReportError(f"evidence must be one of {EVIDENCE_KINDS}")
        for name in ("composed_config_sha256", "backbone_revision", "split_sha256", "trace_sha256"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), name)
        for name in ("leakage", "task_examples", "source_counts"):
            if getattr(self, name) is not None:
                _counts(getattr(self, name), name)
        if self.cache_rows is not None:
            _rows(self.cache_rows, "cache_rows")
        if self.projectors is not None:
            _settings(self.projectors, "projectors")
        if self.completed_steps is not None:
            _count(self.completed_steps, "completed_steps")
        if type(self.resumed) is not bool:
            raise ReportError("resumed must be a bool")

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> RunEvidence:
        """Build evidence from its JSON record, refusing unknown fields."""
        data = dict(record)
        schema = data.pop("schema", EVIDENCE_SCHEMA)
        if schema != EVIDENCE_SCHEMA:
            raise ReportError(f"run evidence has schema {schema!r}, not {EVIDENCE_SCHEMA!r}")
        unknown = sorted(set(data) - set(_EVIDENCE_FIELDS))
        if unknown:
            raise ReportError(f"run evidence has unknown fields {unknown}")
        return cls(**data)

    def record(self) -> dict[str, Any]:
        """Return the full JSON record (cache rows included) for the run folder."""
        out: dict[str, Any] = {"schema": EVIDENCE_SCHEMA}
        for name in _EVIDENCE_FIELDS:
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = {
                    key: dict(item) if isinstance(item, Mapping) else item
                    for key, item in value.items()
                }
            out[name] = value
        return out


@dataclass(frozen=True)
class RunCheck:
    """The integrity verdict on one planned run."""

    run_id: str
    arm: str
    seed: int
    status: str
    reasons: tuple[str, ...]
    evidence: str | None

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready record."""
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "seed": self.seed,
            "status": self.status,
            "reasons": list(self.reasons),
            "evidence": self.evidence,
        }


def _cache_problems(
    task: str, actual: Mapping[str, str], declared: Mapping[str, str]
) -> str | None:
    if dict(actual) == dict(declared):
        return None
    missing = set(declared) - set(actual)
    extra = set(actual) - set(declared)
    changed = {key for key in set(actual) & set(declared) if actual[key] != declared[key]}
    parts = []
    if missing:
        parts.append(f"missing rows {_shown(missing)}")
    if extra:
        parts.append(f"undeclared rows {_shown(extra)}")
    if changed:
        swapped = sorted(actual[key] for key in changed) == sorted(declared[key] for key in changed)
        kind = "swapped rows" if swapped else "changed rows"
        parts.append(f"{kind} {_shown(changed)}")
    return f"cache rows of {task} differ from the declared cache: " + "; ".join(parts)


def _projector_problems(
    projectors: Mapping[str, Mapping[str, Any]], arm: str, declared: DeclaredInputs
) -> list[str]:
    lock = declared.projector_lock
    problems = []
    if set(projectors) != set(lock):
        problems.append(
            f"projector drift: modalities {sorted(projectors)} differ from the lock {sorted(lock)}"
        )
    width = declared.destination_widths[arm]
    for modality in sorted(set(projectors) & set(lock)):
        settings = projectors[modality]
        keys = (set(settings) | set(lock[modality])) - {WIDTH_KEY, START_KEY}
        drifted = sorted(key for key in keys if settings.get(key) != lock[modality].get(key))
        if drifted:
            problems.append(f"projector drift: {modality} differs from the lock in {drifted}")
        if settings.get(WIDTH_KEY) != width:
            problems.append(
                f"projector drift: {modality} projects to {settings.get(WIDTH_KEY)!r}, "
                f"{arm} needs {width}"
            )
        if type(settings.get(START_KEY)) is not str or not settings.get(START_KEY):
            problems.append(f"projector drift: {modality} has no starting-tensor hash")
    return problems


def _exposure_problems(
    evidence: RunEvidence, trace: Mapping[str, Any], max_steps: int
) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    blocks: list[str] = []
    if evidence.completed_steps is None:
        blocks.append("completed steps were not recorded")
    elif evidence.completed_steps != max_steps:
        fails.append(f"unequal exposure: completed {evidence.completed_steps} of {max_steps} steps")
    expected = {key: int(value) for key, value in trace["expected_examples"].items()}
    if evidence.task_examples is None:
        blocks.append("examples per task were not recorded")
    else:
        seen = dict(evidence.task_examples)
        for task in sorted(set(expected) | set(seen)):
            if seen.get(task, 0) != expected.get(task, 0):
                fails.append(
                    f"unequal exposure: {task} supplied {seen.get(task, 0)} examples, "
                    f"the plan {expected.get(task, 0)}"
                )
    planned = {key: int(value) for key, value in trace["source_counts"].items()}
    counts_match = False
    if evidence.source_counts is None:
        blocks.append("source draw counts were not recorded")
    else:
        drawn = dict(evidence.source_counts)
        counts_match = drawn == planned
        for source in sorted(set(planned) | set(drawn)):
            want, got = planned.get(source, 0), drawn.get(source, 0)
            if want and not got:
                kind = "replay source" if source.split("/", 1)[0] in P.UNSCORED_ROUTES else "source"
                fails.append(f"skipped {kind} {source}: 0 of {want} planned draws")
            elif got != want:
                fails.append(f"source {source} drew {got} times, the plan {want}")
    if evidence.trace_sha256 is None:
        blocks.append("the drawn trace digest was not recorded")
    elif evidence.trace_sha256 != trace["sha256"]:
        if counts_match:
            kind = "resume-order drift" if evidence.resumed else "draw-order drift"
            fails.append(f"{kind}: the same draws in another order than the planned trace")
        else:
            fails.append("the drawn trace differs from the planned trace")
    return fails, blocks


def check_run(
    run: Mapping[str, Any],
    evidence: RunEvidence | None,
    *,
    trace: Mapping[str, Any],
    max_steps: int,
    member_tasks: Sequence[str],
    declared: DeclaredInputs,
) -> RunCheck:
    """Check one planned run's evidence against the plan and the declared inputs.

    ``run`` and ``trace`` are the manifest's records for the run and its seed.
    """
    arm, seed, run_id = run["arm"], run["seed"], run["run_id"]
    fails: list[str] = []
    blocks: list[str] = []
    if run["status"] != P.PLANNED:
        blocks.extend(f"the plan blocks this run: {why}" for why in run["reasons"])
        if evidence is not None:
            fails.append("evidence was supplied for a run the plan blocks (unmatched plan)")
        return RunCheck(run_id, arm, seed, _status(fails, blocks), tuple(fails + blocks), None)
    if evidence is None:
        return RunCheck(run_id, arm, seed, BLOCKED, ("no run evidence was recorded",), None)
    identity = (evidence.run_id, evidence.arm, evidence.seed, evidence.regime)
    if identity != (run_id, arm, seed, run["regime"]):
        fails.append(f"the evidence names {identity}, not this run")
    if evidence.composed_config_sha256 is None:
        blocks.append("the composed configuration digest was not recorded")
    elif evidence.composed_config_sha256 != run["composed_config_sha256"]:
        fails.append("unmatched configuration: the composed config differs from the plan")
    if arm == P.REFERENCE_ARM:
        if evidence.backbone_revision is None:
            blocks.append("the loaded OLMo revision was not recorded")
        elif evidence.backbone_revision != declared.olmo_revision:
            fails.append(
                f"wrong OLMo revision {evidence.backbone_revision}, pinned {declared.olmo_revision}"
            )
    if evidence.split_sha256 is None:
        blocks.append("the split manifest digest was not recorded")
    elif evidence.split_sha256 != declared.split_sha256:
        fails.append("changed splits: the split manifest differs from the declared one")
    if evidence.leakage is None:
        blocks.append("cross-split overlap was not measured")
    else:
        fails.extend(
            f"cross-split leakage: {pair} shares {count} examples"
            for pair, count in sorted(evidence.leakage.items())
            if count
        )
    if evidence.cache_rows is None:
        blocks.append("the cache rows were not recorded")
    else:
        for task in sorted(set(declared.cache_rows) | set(evidence.cache_rows)):
            if task not in declared.cache_rows:
                fails.append(f"cache rows of {task} were not declared")
            elif task not in evidence.cache_rows:
                if task in member_tasks:
                    blocks.append(f"the cache rows of {task} were not recorded")
            else:
                problem = _cache_problems(
                    task, evidence.cache_rows[task], declared.cache_rows[task]
                )
                if problem:
                    fails.append(problem)
    if evidence.projectors is None:
        blocks.append("the projector settings were not recorded")
    else:
        fails.extend(_projector_problems(evidence.projectors, arm, declared))
    exposure_fails, exposure_blocks = _exposure_problems(evidence, trace, max_steps)
    fails.extend(exposure_fails)
    blocks.extend(exposure_blocks)
    return RunCheck(
        run_id, arm, seed, _status(fails, blocks), tuple(fails + blocks), evidence.evidence
    )


def start_problems(
    group: Mapping[str, RunEvidence], declared: DeclaredInputs
) -> list[tuple[tuple[str, ...], str]]:
    """Return ``(run IDs, reason)`` where equal widths start from different projector tensors.

    ``group`` maps one seed's planned run IDs to their evidence (the planned
    ID, not the ID the evidence names, so a mislabelled record still lands on
    its run); the spec allows fresh tensors only where the destination width
    differs.
    """
    problems = []
    by_width: dict[int, list[tuple[str, RunEvidence]]] = collections.defaultdict(list)
    for key, item in group.items():
        if item.projectors is not None and item.arm in declared.destination_widths:
            by_width[declared.destination_widths[item.arm]].append((key, item))
    for width, members in sorted(by_width.items()):
        for modality in sorted(declared.projector_lock):
            starts = {
                key: (item.projectors or {}).get(modality, {}).get(START_KEY)
                for key, item in members
            }
            if len(set(starts.values())) > 1:
                problems.append(
                    (
                        tuple(sorted(starts)),
                        f"projector drift: {modality} starts from different tensors in "
                        f"{sorted(item.arm for _, item in members)} at width {width}",
                    )
                )
    return problems


_MANIFEST_KEYS: Final = (
    "schema",
    "regime",
    "seeds",
    "preliminary",
    "member_tasks",
    "budget",
    "traces",
    "runs",
    "cells",
    "contrasts",
)


_ENTRY_KEYS: Final = MappingProxyType(
    {
        "runs": ("run_id", "regime", "arm", "seed", "status", "reasons"),
        "cells": ("cell_id", "run_id", "regime", "arm", "seed", "task"),
        "contrasts": (
            "contrast_id",
            "regime",
            "seed",
            "task",
            "arm",
            "candidate_cell",
            "reference_cell",
        ),
    }
)


def _manifest(plan: Any) -> dict[str, Any]:
    manifest = plan.manifest() if hasattr(plan, "manifest") else plan
    if not isinstance(manifest, Mapping):
        raise ReportError("the report needs a BenchmarkPlan or its manifest")
    missing = [key for key in _MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ReportError(f"the plan manifest lacks {missing}")
    if manifest["schema"] != P.PLAN_SCHEMA:
        raise ReportError(f"the plan manifest has schema {manifest['schema']!r}")
    budget, traces = manifest["budget"], manifest["traces"]
    if not isinstance(budget, Mapping) or type(budget.get("max_steps")) is not int:
        raise ReportError("the plan manifest's budget has no integer max_steps")
    if not isinstance(traces, Mapping) or not all(isinstance(t, Mapping) for t in traces.values()):
        raise ReportError("the plan manifest's traces must map seeds to trace records")
    if not isinstance(manifest["seeds"], list) or not all(
        type(seed) is int for seed in manifest["seeds"]
    ):
        raise ReportError("the plan manifest's seeds must be a list of integers")
    tasks = set(manifest["member_tasks"])
    arms: set[Any] = set()
    for name, keys in _ENTRY_KEYS.items():
        entries = manifest[name]
        if not isinstance(entries, list) or not all(isinstance(e, Mapping) for e in entries):
            raise ReportError(f"the plan manifest's {name} must be a list of records")
        for index, entry in enumerate(entries):
            absent = [key for key in keys if key not in entry]
            if absent:
                raise ReportError(f"the plan manifest's {name}[{index}] lacks {absent}")
            arms.add(entry["arm"])
            if "task" in entry:
                tasks.add(entry["task"])
    unknown_tasks = tasks - set(P.SCIENTIFIC_TASKS)
    if unknown_tasks:
        raise ReportError(f"the plan manifest lists unscorable tasks {_shown(unknown_tasks)}")
    unknown_arms = arms - set(P.ARMS)
    if unknown_arms:
        raise ReportError(f"the plan manifest names unknown arms {_shown(unknown_arms)}")
    return dict(manifest)


def _regime_tasks(regime: str) -> tuple[tuple[str, ...] | None, str]:
    """Return the member tasks the PR #21 mixture gives ``regime`` (or why it cannot)."""
    try:
        return P.regime_plan(regime).member_tasks, ""
    except P.BenchmarkPlanError as exc:
        return None, str(exc)


def _manifest_problems(manifest: Mapping[str, Any]) -> tuple[list[str], frozenset[str]]:
    """Reconcile the manifest's tasks, runs, cells and contrasts with the declared design.

    Returns the problems and the cell IDs the declared design scores.
    """
    regime, seeds, tasks = manifest["regime"], manifest["seeds"], manifest["member_tasks"]
    problems = []
    expected, why = _regime_tasks(regime)
    if expected is None:
        problems.append(f"regime {regime!r} cannot be resolved: {why}")
    elif tuple(tasks) != expected:
        problems.append(
            f"regime {regime!r} scores tasks {list(tasks)}, not its mixture's {list(expected)}"
        )
    if manifest["preliminary"] != (len(seeds) < len(P.SEEDS)):
        problems.append("the manifest's preliminary label disagrees with its seeds")
    # The declared design: every arm and seed, and the tasks the regime's mixture trains.
    design = expected if expected is not None else tuple(tasks)
    runs = {P.run_id(regime, arm, seed): (regime, arm, seed) for arm in P.ARMS for seed in seeds}
    cells = {
        P.cell_id(regime, arm, seed, task): (regime, P.run_id(regime, arm, seed), arm, seed, task)
        for (_, arm, seed) in runs.values()
        for task in design
    }
    contrasts = {
        P.contrast_id(regime, arm, seed, task): (
            regime,
            P.cell_id(regime, arm, seed, task),
            P.cell_id(regime, P.REFERENCE_ARM, seed, task),
            arm,
            seed,
            task,
        )
        for (_, _, arm, seed, task) in cells.values()
        if arm != P.REFERENCE_ARM
    }
    actual_runs = {
        item["run_id"]: (item["regime"], item["arm"], item["seed"]) for item in manifest["runs"]
    }
    actual_cells = {
        item["cell_id"]: (item["regime"], item["run_id"], item["arm"], item["seed"], item["task"])
        for item in manifest["cells"]
    }
    actual_contrasts = {
        item["contrast_id"]: (
            item["regime"],
            item["candidate_cell"],
            item["reference_cell"],
            item["arm"],
            item["seed"],
            item["task"],
        )
        for item in manifest["contrasts"]
    }
    for name, want, got, count in (
        ("runs", runs, actual_runs, len(manifest["runs"])),
        ("cells", cells, actual_cells, len(manifest["cells"])),
        ("contrasts", contrasts, actual_contrasts, len(manifest["contrasts"])),
    ):
        if got != want or count != len(want):
            problems.append(
                f"the manifest's {name} differ from the declared keys: missing "
                f"{_shown(set(want) - set(got)) or 'none'}, unexpected "
                f"{_shown(set(got) - set(want)) or 'none'}, listed {count} for {len(want)}"
            )
    missing_traces = [seed for seed in seeds if str(seed) not in manifest["traces"]]
    if missing_traces:
        problems.append(f"the manifest has no trace for seeds {missing_traces}")
    return problems, frozenset(cells)


@dataclass(frozen=True)
class RunCosts:
    """The measured cost evidence of one run.

    ``checkpoints`` maps each task to the run's saved checkpoints with
    cumulative training node-hours and that task's validation quality.
    """

    run_id: str
    ledger: C.RunLedger | None = None
    scheduler_node_hours: float | None = None
    peak_memory: Mapping[str, float] | None = None
    ooms: int | None = None
    checkpoints: Mapping[str, Sequence[C.CheckpointPoint]] = field(default_factory=dict)


def _run_costs(
    run: Mapping[str, Any],
    costs: RunCosts | None,
    *,
    member_tasks: Sequence[str],
    budgets: Sequence[float],
    examples_per_update: int,
) -> dict[str, Any]:
    fails: list[str] = []
    blocks: list[str] = []
    out: dict[str, Any] = {
        "run_id": run["run_id"],
        "arm": run["arm"],
        "seed": run["seed"],
        "totals": None,
        "scheduler": None,
        "phase_node_hours": None,
        "task_attribution": None,
        "peak_memory": None,
        "ooms": None,
        "matched_compute": {},
    }
    if run["status"] != P.PLANNED:
        blocks.append("the plan blocks this run")
        if costs is not None:
            fails.append("cost evidence was supplied for a run the plan blocks")
    elif costs is None:
        blocks.append("no cost evidence was recorded")
    else:
        if costs.run_id != run["run_id"]:
            fails.append(f"the cost evidence names run {costs.run_id!r}")
        ledger = costs.ledger
        if ledger is None:
            blocks.append("no allocation ledger was recorded")
        elif ledger.run_id != run["run_id"]:
            fails.append(f"the ledger names run {ledger.run_id!r}")
        elif ledger.status != PASS or ledger.totals is None:
            blocks.extend(f"ledger: {why}" for why in ledger.reasons)
        else:
            out["totals"] = ledger.totals.as_dict()
            out["phase_node_hours"] = dict(ledger.phase_node_hours)
            out["task_attribution"] = dict(ledger.task_attribution)
            status, reason = C.reconcile_scheduler(ledger.totals, costs.scheduler_node_hours)
            out["scheduler"] = {
                "status": status,
                "reason": reason,
                "node_hours": costs.scheduler_node_hours,
            }
            (fails if status == FAIL else blocks if status == BLOCKED else []).append(reason)
        if costs.peak_memory is None:
            blocks.append("peak memory was not measured")
        else:
            absent = [key for key in MEMORY_KEYS if key not in costs.peak_memory]
            if absent:
                blocks.append(f"peak memory lacks {absent}")
            out["peak_memory"] = dict(costs.peak_memory)
        if costs.ooms is None:
            blocks.append("the OOM count was not recorded")
        else:
            out["ooms"] = _count(costs.ooms, "ooms")
        for task in member_tasks:
            points = costs.checkpoints.get(task)
            if not points:
                blocks.append(f"no evaluated checkpoints were recorded for {task}")
                continue
            for budget in budgets:
                chosen = C.select_checkpoint(points, budget)
                out["matched_compute"].setdefault(str(budget), {})[task] = (
                    {"reached": False, "reason": "no evaluated checkpoint at or below the budget"}
                    if chosen is None
                    else {
                        "reached": True,
                        "step": chosen.step,
                        "node_hours": chosen.node_hours,
                        "examples": chosen.step * examples_per_update,
                        "quality": chosen.quality,
                    }
                )
    out["status"] = _status(fails, blocks)
    out["reasons"] = fails + blocks
    return out


def _inference(cell: Mapping[str, Any], summary: Mapping[str, Any] | None) -> dict[str, Any]:
    if summary is None:
        return {
            "cell_id": cell["cell_id"],
            "status": BLOCKED,
            "reasons": ["no dedicated evaluation interval was recorded"],
        }
    out = {"cell_id": cell["cell_id"], **dict(summary)}
    if summary.get("status") not in (PASS, BLOCKED):
        raise ReportError(f"inference summary of {cell['cell_id']} has no PASS/BLOCKED status")
    return out


def _budget(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ReportError("a matched-compute budget must be a finite number of node-hours")
    if value < 0:
        raise ReportError("a matched-compute budget cannot be negative")
    return float(value)


def _ratio_record(item: C.Ratio) -> dict[str, Any]:
    return {"value": item.value, "status": item.status, "reason": item.reason}


def _headline(task: str) -> S.MetricSpec:
    scorer = S.task_scorer(task)
    return next(spec for spec in scorer.metrics if spec.name == scorer.headline)


@dataclass(frozen=True)
class BenchmarkReport:
    """The assembled report: publishable JSON data plus the scored objects."""

    data: Mapping[str, Any]
    runs: Mapping[str, RunCheck] = field(repr=False)
    cells: Mapping[str, S.CellScore | None] = field(repr=False)
    contrasts: Mapping[str, S.ContrastScore | None] = field(repr=False)

    @property
    def status(self) -> dict[str, str]:
        """Return the integrity, quality and cost statuses."""
        return dict(self.data["status"])

    def strict_problems(self) -> list[str]:
        """Return why strict reporting refuses this report (empty when it passes)."""
        problems = []
        for axis in ("integrity", "quality", "cost"):
            status = self.data["status"][axis]
            if status != PASS:
                reasons = self.data["reasons"][axis]
                shown = "; ".join(reasons[:3]) + (
                    f" and {len(reasons) - 3} more" if len(reasons) > 3 else ""
                )
                problems.append(f"{axis} is {status}: {shown}")
        fixture = self.data["evidence"]["fixture_runs"]
        if fixture:
            problems.append(f"fixture substitution: {_shown(fixture)} used fixture evidence")
        return problems

    def json(self) -> str:
        """Return the report as sorted, indented JSON (no NaN)."""
        return json.dumps(self.data, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False)

    def markdown(self) -> str:
        """Return the human-readable report."""
        return render_markdown(self.data)


def check_strict(report: BenchmarkReport) -> None:
    """Raise ``ReportError`` unless the report passes strict reporting."""
    problems = report.strict_problems()
    if problems:
        raise ReportError("strict reporting refused the report: " + " | ".join(problems))


def build_report(
    plan: Any,
    *,
    declared: DeclaredInputs,
    split: str,
    items: Mapping[str, Sequence[S.ExpectedItem]],
    predictions: Mapping[str, Sequence[S.PredictionRecord]],
    evidence: Mapping[str, RunEvidence] | None = None,
    costs: Mapping[str, RunCosts] | None = None,
    inference: Mapping[str, Mapping[str, Any]] | None = None,
    budgets: Sequence[float] = (),
    rate: C.Rate | None = None,
    scorers: S.Pr21Scorers | None = None,
    draws: int = S.BOOTSTRAP_DRAWS,
    bootstrap_seed: int = S.BOOTSTRAP_SEED,
) -> BenchmarkReport:
    """Assemble the integrity, quality and cost report for one plan.

    ``plan`` is a ``BenchmarkPlan`` or its manifest; ``items`` maps each
    member task to its expected held-out examples, ``predictions`` and
    ``inference`` are keyed by cell ID, and ``evidence`` and ``costs`` by run
    ID. Every planned cell is scored with the same scorer and examples; a
    missing input blocks the cells it concerns and never removes them.
    """
    manifest = _manifest(plan)
    evidence = dict(evidence or {})
    costs = dict(costs or {})
    inference = dict(inference or {})
    regime, seeds = manifest["regime"], list(manifest["seeds"])
    member_tasks = tuple(manifest["member_tasks"])
    max_steps = int(manifest["budget"]["max_steps"])
    examples_per_update = int(manifest["budget"].get("global_examples_per_update", 0))
    runs = {item["run_id"]: item for item in manifest["runs"]}
    cells = {item["cell_id"]: item for item in manifest["cells"]}
    contrasts_planned = {item["contrast_id"]: item for item in manifest["contrasts"]}
    budget_list = [_budget(value) for value in budgets]
    if len(set(budget_list)) != len(budget_list):
        raise ReportError("matched-compute budgets must be distinct")
    fns = scorers if scorers is not None else S.pr21_scorers()

    manifest_problems, design_cells = _manifest_problems(manifest)
    integrity_fails = [f"manifest: {why}" for why in manifest_problems]
    integrity_blocks: list[str] = []
    for name, given, planned in (
        ("evidence", evidence, runs),
        ("cost evidence", costs, runs),
        ("predictions", predictions, cells),
        ("inference intervals", inference, cells),
    ):
        extra = set(given) - set(planned)
        if extra:
            integrity_fails.append(f"{name} for unplanned keys {_shown(extra)}")
    unknown_tasks = set(items) - set(member_tasks)
    if unknown_tasks:
        integrity_fails.append(f"expected examples for unplanned tasks {_shown(unknown_tasks)}")

    checks: dict[str, RunCheck] = {}
    for identifier, run in runs.items():
        trace = manifest["traces"].get(str(run["seed"]))
        if trace is None:
            checks[identifier] = RunCheck(
                identifier, run["arm"], run["seed"], FAIL, ("the seed has no planned trace",), None
            )
            continue
        checks[identifier] = check_run(
            run,
            evidence.get(identifier),
            trace=trace,
            max_steps=max_steps,
            member_tasks=member_tasks,
            declared=declared,
        )
    for seed in seeds:
        group = {
            key: evidence[key]
            for key, run in runs.items()
            if run["seed"] == seed and key in evidence and run["status"] == P.PLANNED
        }
        for members, problem in start_problems(group, declared):
            for key in members:
                check = checks[key]
                checks[key] = RunCheck(
                    check.run_id,
                    check.arm,
                    check.seed,
                    FAIL,
                    (problem, *check.reasons),
                    check.evidence,
                )
    for check in checks.values():
        target = integrity_fails if check.status == FAIL else integrity_blocks
        if check.status != PASS:
            target.extend(f"{check.run_id}: {why}" for why in check.reasons)

    quality_fails: list[str] = []
    quality_blocks: list[str] = []
    scored: dict[str, S.CellScore | None] = {}
    cell_records: dict[str, Any] = {}
    for identifier, cell in cells.items():
        task, run_check = cell["task"], checks.get(cell["run_id"])
        reasons: list[str] = []
        score = None
        if task not in items:
            reasons.append(f"no expected examples were supplied for {task}")
        elif identifier not in predictions:
            reasons.append("no prediction records (missing task)")
        else:
            score = S.score_cell(
                task,
                items[task],
                predictions[identifier],
                split=split,
                arm=cell["arm"],
                seed=cell["seed"],
                scorers=fns,
            )
            reasons.extend(score.reasons)
        scored[identifier] = score
        fails = [why for why in reasons if score is not None and score.status == FAIL]
        if run_check is None:
            fails.insert(
                0, f"the cell names run {cell['run_id']!r}, which the manifest does not list"
            )
        elif runs[cell["run_id"]]["status"] != P.PLANNED and identifier in predictions:
            fails.insert(0, "predictions were supplied for a run the plan blocks (unmatched plan)")
        if run_check is not None and run_check.status == FAIL:
            fails.append("the run failed its integrity checks")
        blocks = [why for why in reasons if why not in fails]
        if run_check is not None and run_check.status == BLOCKED:
            blocks.append("the run's integrity is not established")
        status = _status(fails, blocks)
        cell_records[identifier] = {
            "status": status,
            "reasons": fails + blocks,
            "score": None if score is None else score.record(),
        }
        if status != PASS:
            (quality_fails if status == FAIL else quality_blocks).extend(
                f"{identifier}: {why}" for why in fails + blocks
            )

    contrasts: dict[str, S.ContrastScore | None] = {}
    contrast_records: dict[str, Any] = {}
    for identifier, item in contrasts_planned.items():
        pair = (cells.get(item["candidate_cell"]), cells.get(item["reference_cell"]))
        cand, refc = scored.get(item["candidate_cell"]), scored.get(item["reference_cell"])
        unpaired: tuple[str, str] | None = None
        if pair[0] is None or pair[1] is None:
            unpaired = (FAIL, "a paired cell is not in the manifest")
        elif [(c["arm"], c["seed"], c["task"]) for c in pair if c is not None] != [
            (item["arm"], item["seed"], item["task"]),
            (P.REFERENCE_ARM, item["seed"], item["task"]),
        ]:
            unpaired = (FAIL, "the contrast pairs cells of other arms, seeds or tasks")
        elif cand is None or refc is None:
            unpaired = (BLOCKED, "a paired cell has no score")
        if unpaired is not None:
            verdict, why = unpaired
            contrasts[identifier] = None
            contrast_records[identifier] = {"status": verdict, "reasons": [why], "contrast": None}
            (quality_fails if verdict == FAIL else quality_blocks).append(f"{identifier}: {why}")
            continue
        assert cand is not None and refc is not None
        contrast = S.paired_contrast(cand, refc, draws=draws, seed=bootstrap_seed)
        fails = [why for why in contrast.reasons if contrast.status == FAIL]
        blocks = [why for why in contrast.reasons if contrast.status == BLOCKED]
        for cell_key in (item["candidate_cell"], item["reference_cell"]):
            cell_status = cell_records[cell_key]["status"]
            if cell_status == FAIL:
                fails.append(f"cell {cell_key} failed")
            elif cell_status == BLOCKED:
                blocks.append(f"cell {cell_key} is blocked")
        status = _status(fails, blocks)
        if status != contrast.status or fails + blocks != list(contrast.reasons):
            contrast = _replace_status(contrast, status, fails + blocks)
        contrasts[identifier] = contrast
        contrast_records[identifier] = {
            "status": status,
            "reasons": fails + blocks,
            "contrast": contrast.record(),
        }
        if status != PASS:
            (quality_fails if status == FAIL else quality_blocks).extend(
                f"{identifier}: {why}" for why in fails + blocks
            )

    spread = _seed_spreads(contrasts_planned, contrasts, member_tasks)
    primary = _primary_rows(cells, cell_records, scored, contrasts_planned, contrast_records, seeds)
    cost_section, cost_fails, cost_blocks = _cost_section(
        runs,
        cells,
        costs,
        inference,
        scored,
        member_tasks=member_tasks,
        budgets=budget_list,
        examples_per_update=examples_per_update,
        rate=rate,
    )

    kinds = sorted({check.evidence for check in checks.values() if check.evidence is not None})
    fixture_runs = sorted(key for key, check in checks.items() if check.evidence == FIXTURE)
    # Coverage counts the declared design's cells, never the manifest's own listing.
    in_design = [key for key in cells if key in design_cells]
    scored_cells = [key for key in in_design if scored.get(key) is not None]
    passing = [key for key in in_design if cell_records[key]["status"] == PASS]
    integrity = _status(integrity_fails, integrity_blocks)
    quality = _status(quality_fails, quality_blocks)
    cost = _status(cost_fails, cost_blocks)
    preliminary = bool(manifest["preliminary"])
    data: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "plan": {
            "schema": manifest["schema"],
            "sha256": _digest(manifest),
            "regime": regime,
            "seeds": seeds,
            "preliminary": preliminary,
            "scope": (
                f"preliminary: {len(seeds)} of the plan's {len(P.SEEDS)} seeds"
                if preliminary
                else f"all {len(P.SEEDS)} planned seeds"
            ),
            "member_tasks": list(member_tasks),
            "cells_per_seed": len(cells) // max(len(seeds), 1),
        },
        "scoring": {
            "schema": S.SCORING_SCHEMA,
            "definition_sha256": S.scoring_definition_sha256(),
            "split": split,
            "draws": draws,
            "bootstrap_seed": bootstrap_seed,
            "confidence": S.CONFIDENCE,
        },
        "declared": declared.record(),
        "status": {
            "integrity": integrity,
            "quality": quality,
            "cost": cost,
            "overall": _status(
                [x for x in (integrity, quality, cost) if x == FAIL],
                [x for x in (integrity, quality, cost) if x == BLOCKED],
            ),
        },
        "reasons": {
            "integrity": integrity_fails + integrity_blocks,
            "quality": quality_fails + quality_blocks,
            "cost": cost_fails + cost_blocks,
        },
        "evidence": {"kinds": kinds, "fixture_runs": fixture_runs},
        "coverage": {
            "planned_cells": len(design_cells),
            "listed_cells": len(cells),
            "scored_cells": len(scored_cells),
            "passing_cells": len(passing),
            "complete": not manifest_problems and len(passing) == len(design_cells),
            "missing_cells": sorted(design_cells - set(scored_cells)),
            "items": {
                task: {"examples": len(items[task]), "sha256": S.items_digest(items[task])}
                for task in member_tasks
                if task in items
            },
        },
        "runs": {key: check.record() for key, check in sorted(checks.items())},
        "cells": dict(sorted(cell_records.items())),
        "contrasts": dict(sorted(contrast_records.items())),
        "seed_spread": spread,
        "primary": primary,
        "costs": cost_section,
        "plots": _plots(primary, cost_section),
        "limitations": _limitations(preliminary, member_tasks),
    }
    ref.check_publishable(data)
    return BenchmarkReport(
        data=data, runs=MappingProxyType(checks), cells=scored, contrasts=contrasts
    )


def _replace_status(
    contrast: S.ContrastScore, status: str, reasons: Sequence[str]
) -> S.ContrastScore:
    import dataclasses

    return dataclasses.replace(contrast, status=status, reasons=tuple(reasons))


def _seed_spreads(
    planned: Mapping[str, Mapping[str, Any]],
    contrasts: Mapping[str, S.ContrastScore | None],
    member_tasks: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for task in member_tasks:
        for arm in P.CANDIDATE_ARMS:
            group = [
                contrast
                for key, contrast in contrasts.items()
                if contrast is not None
                and contrast.status == PASS
                and planned[key]["task"] == task
                and planned[key]["arm"] == arm
            ]
            metrics: dict[str, Any] = {}
            for spec in S.task_scorer(task).metrics:
                metrics[spec.name] = (
                    S.seed_spread(group, spec.name)
                    if group
                    else {"metric": spec.name, "n_seeds": 0, "note": "no passing contrast"}
                )
            out[f"{task}|{arm}"] = {"task": task, "arm": arm, "metrics": metrics}
    return out


def _primary_rows(
    cells: Mapping[str, Mapping[str, Any]],
    cell_records: Mapping[str, Mapping[str, Any]],
    scored: Mapping[str, S.CellScore | None],
    contrasts: Mapping[str, Mapping[str, Any]],
    contrast_records: Mapping[str, Mapping[str, Any]],
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    rows = []
    by_key = {(c["arm"], c["seed"], c["task"]): key for key, c in cells.items()}
    pairs = {(c["arm"], c["seed"], c["task"]): key for key, c in contrasts.items()}
    tasks = list(dict.fromkeys(c["task"] for c in cells.values()))
    for seed in seeds:
        for task in tasks:
            spec = _headline(task)
            values: dict[str, Any] = {}
            statuses: dict[str, str] = {}
            for arm in P.ARMS:
                key = by_key.get((arm, seed, task))
                score = scored.get(key) if key else None
                values[arm] = None if score is None else score.metrics.get(spec.name)
                statuses[arm] = cell_records[key]["status"] if key else BLOCKED
            deltas: dict[str, Any] = {}
            for arm in P.CANDIDATE_ARMS:
                key = pairs.get((arm, seed, task))
                record = contrast_records.get(key) if key else None
                contrast = record["contrast"] if record else None
                metric = (
                    next((m for m in contrast["metrics"] if m["metric"] == spec.name), None)
                    if contrast
                    else None
                )
                deltas[arm] = {
                    "status": record["status"] if record else BLOCKED,
                    "delta": None if metric is None else metric["delta"],
                    "delta_pp": None if metric is None else metric["delta_pp"],
                    "ci": None if metric is None else metric["ci"],
                    "ci_pp": None if metric is None else metric["ci_pp"],
                    "ci_reason": None if metric is None else metric["ci_reason"],
                    "favours": None if metric is None else metric["favours"],
                }
            rows.append(
                {
                    "seed": seed,
                    "task": task,
                    "metric": spec.name,
                    "kind": spec.kind,
                    "direction": spec.direction,
                    "arrow": spec.arrow,
                    "unit": spec.unit,
                    "values": values,
                    "cell_status": statuses,
                    "deltas": deltas,
                }
            )
    return rows


def _cost_section(
    runs: Mapping[str, Mapping[str, Any]],
    cells: Mapping[str, Mapping[str, Any]],
    costs: Mapping[str, RunCosts],
    inference: Mapping[str, Mapping[str, Any]],
    scored: Mapping[str, S.CellScore | None],
    *,
    member_tasks: Sequence[str],
    budgets: Sequence[float],
    examples_per_update: int,
    rate: C.Rate | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    fails: list[str] = []
    blocks: list[str] = []
    per_run = {
        key: _run_costs(
            run,
            costs.get(key),
            member_tasks=member_tasks,
            budgets=budgets,
            examples_per_update=examples_per_update,
        )
        for key, run in runs.items()
    }
    if not budgets:
        blocks.append("no matched-compute budgets were declared before evaluation")
    for key, record in per_run.items():
        if record["status"] != PASS:
            (fails if record["status"] == FAIL else blocks).extend(
                f"{key}: {why}" for why in record["reasons"]
            )
    reference = {run["seed"]: key for key, run in runs.items() if run["arm"] == P.REFERENCE_ARM}
    ratios = {}
    for key, run in runs.items():
        if run["arm"] == P.REFERENCE_ARM:
            continue
        mine = per_run[key]["totals"] or {}
        theirs: Mapping[str, Any] = {}
        if run["seed"] in reference:
            theirs = per_run[reference[run["seed"]]]["totals"] or {}
        ratios[key] = {
            "reference_run": reference.get(run["seed"]),
            "node_hours": _ratio_record(C.ratio(mine.get("node_hours"), theirs.get("node_hours"))),
            "accelerator_hours": _ratio_record(
                C.ratio(mine.get("accelerator_hours"), theirs.get("accelerator_hours"))
            ),
        }
    per_cell = {key: _inference(cell, inference.get(key)) for key, cell in cells.items()}
    for key, record in per_cell.items():
        owner = runs.get(cells[key]["run_id"])
        if key in inference and owner is not None and owner["status"] != P.PLANNED:
            fails.append(f"{key}: inference: an interval was supplied for a run the plan blocks")
        if record["status"] != PASS:
            blocks.extend(f"{key}: inference: {why}" for why in record["reasons"])
    reference_cells = {
        (cell["seed"], cell["task"]): key
        for key, cell in cells.items()
        if cell["arm"] == P.REFERENCE_ARM
    }
    inference_ratios = {}
    for key, cell in cells.items():
        if cell["arm"] == P.REFERENCE_ARM:
            continue
        mine = per_cell[key]
        theirs = per_cell.get(reference_cells.get((cell["seed"], cell["task"]), ""), {})
        inference_ratios[key] = {
            name: _ratio_record(C.ratio(mine.get(name), theirs.get(name)))
            for name in ("p50_s", "p95_s", "examples_per_s", "cost_per_1000_attempted")
        }
    measured = [
        costs[key].ledger
        for key, record in per_run.items()
        if record["totals"] is not None and costs[key].ledger is not None
    ]
    combined = (
        C.combined_totals([item for item in measured if item is not None]) if measured else None
    )
    money = C.apply_rate(combined, rate)
    pareto: dict[str, Any] = {}
    for seed in sorted({run["seed"] for run in runs.values()}):
        for task in member_tasks:
            spec = _headline(task)
            points = []
            for key, cell in cells.items():
                if cell["seed"] != seed or cell["task"] != task:
                    continue
                score = scored.get(key)
                totals = per_run.get(cell["run_id"], {}).get("totals")
                value = None if score is None else score.metrics.get(spec.name)
                if value is not None and totals is not None:
                    points.append((cell["arm"], float(totals["node_hours"]), float(value)))
            pareto[f"{seed}|{task}"] = {
                "metric": spec.name,
                "direction": spec.direction,
                "points": [
                    {"arm": arm, "node_hours": hours, "quality": value}
                    for arm, hours, value in points
                ],
                "front": (
                    list(C.pareto_front(points, higher_is_better=spec.direction == "higher"))
                    if points and spec.direction != "nominal"
                    else []
                ),
            }
    section = {
        "schema": C.COST_SCHEMA,
        "runs": dict(sorted(per_run.items())),
        "ratios": dict(sorted(ratios.items())),
        "combined": None if combined is None else combined.as_dict(),
        "money": {
            "amount": money.amount,
            "currency": money.currency,
            "unit": money.unit,
            "status": money.status,
            "reason": money.reason,
            "source": money.source,
            "date": money.date,
        },
        "inference": dict(sorted(per_cell.items())),
        "inference_ratios": dict(sorted(inference_ratios.items())),
        "budgets": list(budgets),
        "pareto": pareto,
        "ratio_direction": "candidate / OLMo; a throughput ratio above one is a speedup",
    }
    return section, fails, blocks


def _plots(primary: Sequence[Mapping[str, Any]], costs: Mapping[str, Any]) -> dict[str, Any]:
    deltas = [
        {
            "seed": row["seed"],
            "task": row["task"],
            "metric": row["metric"],
            "arm": arm,
            "direction": row["direction"],
            "arrow": row["arrow"],
            "delta": item["delta"],
            "ci": item["ci"],
        }
        for row in primary
        for arm, item in row["deltas"].items()
    ]
    return {
        "rendered": False,
        "delta_forest": deltas,
        "quality_vs_cost": costs["pareto"],
        "note": "plot-ready data; every series carries its interval and direction",
    }


def _limitations(preliminary: bool, member_tasks: Sequence[str]) -> list[str]:
    notes = [
        "Intervals are paired cluster bootstrap percentile intervals over source groups with "
        "draws shared by every arm; they cover example sampling, not seed variation, which "
        "is reported separately as the seed spread.",
        "Failed, timed-out, invalid and empty outputs stay in every categorical denominator; "
        "continuous metrics use valid samples and contrasts use the common support.",
        "Plots are emitted as plot-ready JSON and are not rendered here.",
    ]
    if "alm_core" in member_tasks:
        notes.append(
            "alm_core: no verified PR #21 evaluator exists; ROUGE-L F1 is a text-overlap proxy "
            "computed by PR #21's compute_rouge_l, whose difflib matching blocks are not an "
            "exact LCS."
        )
    if "dream_expr" in member_tasks:
        notes.append(
            "dream_expr: the training objective is logged separately and is not a quality score."
        )
    if preliminary:
        notes.append(
            "One training run per arm: the report is complete for its declared scope and "
            "preliminary against the three-seed plan."
        )
    return notes


def _fmt(value: Any, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "proportion":
        return f"{100.0 * value:.1f}%"
    return f"{value:.4g}"


def _fmt_delta(item: Mapping[str, Any], kind: str) -> str:
    if item["delta"] is None:
        return item["status"]
    if kind == "proportion":
        text = f"{item['delta_pp']:+.1f} pp"
        interval = item["ci_pp"]
        if interval is not None:
            text += f" [{interval[0]:+.1f}, {interval[1]:+.1f}]"
    else:
        text = f"{item['delta']:+.4g}"
        interval = item["ci"]
        if interval is not None:
            text += f" [{interval[0]:+.4g}, {interval[1]:+.4g}]"
    if item["ci"] is None:
        text += " (no CI)"
    return text if item["status"] == PASS else f"{text} {item['status']}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ")


def render_markdown(data: Mapping[str, Any]) -> str:
    """Render a report's data as Markdown tables."""
    plan, status, coverage = data["plan"], data["status"], data["coverage"]
    lines = [
        "# PR #21 three-arm benchmark report",
        "",
        f"- Regime `{plan['regime']}`, seeds {plan['seeds']}: {plan['scope']}.",
        f"- Plan manifest sha256 `{plan['sha256'][:16]}`; scoring "
        f"`{data['scoring']['schema']}` definition `{data['scoring']['definition_sha256'][:16]}` "
        f"on split `{data['scoring']['split']}`.",
        f"- Status: integrity **{status['integrity']}**, quality **{status['quality']}**, "
        f"cost **{status['cost']}**.",
        f"- Coverage: {coverage['scored_cells']} of {coverage['planned_cells']} planned cells "
        f"scored, {coverage['passing_cells']} PASS; full coverage "
        f"{'established' if coverage['complete'] else 'NOT established'}.",
        f"- Evidence: {', '.join(data['evidence']['kinds']) or 'none'}"
        + (
            f"; fixture runs: {len(data['evidence']['fixture_runs'])}"
            if data["evidence"]["fixture_runs"]
            else ""
        )
        + ".",
        "",
    ]
    names = {P.REFERENCE_ARM: "OLMo", P.U2_ARM: "U2", P.NEMOTRON_ARM: "Nemotron"}
    for seed in plan["seeds"]:
        rows = [row for row in data["primary"] if row["seed"] == seed]
        lines += [
            f"## Primary results, seed {seed} ({len(rows) * len(P.ARMS)} cells)",
            "",
            "| Task | Metric | OLMo | U2 | Nemotron | U2 - OLMo [95% CI] "
            "| Nemotron - OLMo [95% CI] | Cells |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            values = [
                _fmt(row["values"][arm], row["kind"])
                if row["values"][arm] is not None or row["cell_status"][arm] == PASS
                else row["cell_status"][arm]
                for arm in P.ARMS
            ]
            deltas = [_fmt_delta(row["deltas"][arm], row["kind"]) for arm in P.CANDIDATE_ARMS]
            cells = "/".join(row["cell_status"][arm] for arm in P.ARMS)
            lines.append(
                f"| {row['task']} | {row['metric']} {row['arrow']} | "
                + " | ".join(values + deltas)
                + f" | {cells} |"
            )
        lines.append("")
    lines += [
        "Proportions are percentages and their deltas percentage points; other metrics are in "
        "their original units. Arrows: higher is better, lower is better, or the nominal target.",
        "",
        "## Seed spread of the headline deltas",
        "",
        "| Task | Arm | Seeds | Mean delta | SD | Min | Max |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in data["seed_spread"].values():
        spec = _headline(item["task"])
        spread = item["metrics"][spec.name]
        lines.append(
            f"| {item['task']} | {names[item['arm']]} | {spread['n_seeds']} | "
            + " | ".join(
                "-" if spread.get(key) is None else f"{spread[key]:+.4g}"
                for key in ("mean", "sd", "min", "max")
            )
            + " |"
        )
    costs = data["costs"]
    lines += [
        "",
        "## Inference per cell (dedicated evaluation intervals)",
        "",
        "| Cell | p50 s | p95 s | Examples/s | Node-h per 1,000 | p50 ratio "
        "| Throughput ratio | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, item in costs["inference"].items():
        ratio = costs["inference_ratios"].get(key, {})
        lines.append(
            f"| {key} | "
            + " | ".join(
                _fmt(item.get(name), "value")
                for name in ("p50_s", "p95_s", "examples_per_s", "cost_per_1000_attempted")
            )
            + " | "
            + " | ".join(
                _fmt(ratio[name]["value"], "value") if name in ratio else "-"
                for name in ("p50_s", "examples_per_s")
            )
            + f" | {item['status']} |"
        )
    lines += [
        "",
        "## Joint training cost by run ID",
        "",
        "| Run ID | Node-h | Accelerator-h | Tile-h | Scheduler | Peak device GiB "
        "| Node-h ratio vs OLMo | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, item in costs["runs"].items():
        totals = item["totals"] or {}
        ratio = costs["ratios"].get(key)
        lines.append(
            f"| {key} | "
            + " | ".join(
                _fmt(totals.get(name), "value")
                for name in ("node_hours", "accelerator_hours", "tile_hours")
            )
            + f" | {(item['scheduler'] or {}).get('status', '-')} | "
            + _fmt((item["peak_memory"] or {}).get("device_allocated_gib"), "value")
            + " | "
            + (
                "-"
                if ratio is None
                else (
                    _fmt(ratio["node_hours"]["value"], "value")
                    if ratio["node_hours"]["value"] is not None
                    else f"undefined ({ratio['node_hours']['reason']})"
                )
            )
            + f" | {item['status']} |"
        )
    money = costs["money"]
    lines += [
        "",
        f"Money: {money['status']} ({money['reason']}). Ratios are {costs['ratio_direction']}.",
        "",
        "## Integrity by run ID",
        "",
        "| Run ID | Evidence | Status | Reasons |",
        "|---|---|---|---|",
    ]
    for key, item in data["runs"].items():
        reasons = "; ".join(item["reasons"][:3]) + (
            f" and {len(item['reasons']) - 3} more" if len(item["reasons"]) > 3 else ""
        )
        lines.append(
            f"| {key} | {item['evidence'] or '-'} | {item['status']} | {_cell(reasons) or '-'} |"
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {note}" for note in data["limitations"]]
    return "\n".join(lines) + "\n"
