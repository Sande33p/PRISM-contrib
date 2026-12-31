#!/usr/bin/env python3
"""Coverage matrix: reconcile collected test evidence against a manifest of expected keys.

The expected-key manifest is assembled first, from the built-in test groups,
the benchmark plan (one row per planned cell, by regime and run ID) and any
``--expected`` files other slices supply. Optional dependencies are probed only
afterwards, so a missing package can block a row but never remove it.

Collected evidence comes from any number of shards: pytest JUnit XML files
(one row per test group, evidence tier given by ``--junit-evidence``), JSONL
row files, and benchmark ``report.json`` files. Shards are unioned and checked
against the manifest:

- statuses are ``PASS``, ``FAIL``, ``BLOCKED`` and ``NOT_APPLICABLE``, each with reasons;
- a fixture pass never satisfies a real-tier row (the row stays ``BLOCKED``);
- a required row is never ``NOT_APPLICABLE`` (it becomes ``FAIL``);
- a required row no shard reported is ``FAIL`` (missing), unless a probed
  external dependency is absent, which makes it ``BLOCKED``;
- a collected row that the manifest does not expect, or one reported twice
  with different results, fails the reconciliation.

``--strict`` exits 1 unless every required row passes and the reconciliation
is clean. Output is a table, JSON or CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

PASS, FAIL, BLOCKED, NOT_APPLICABLE = "PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE"
STATUSES = (PASS, FAIL, BLOCKED, NOT_APPLICABLE)
FIXTURE, REAL = "fixture", "real"
TIERS = (FIXTURE, REAL)
SCHEMA = "prism.coverage_matrix.v1"
ROW_FIELDS = ("section", "name", "backend", "task", "tier")
DETAIL_FIELDS = (
    "base_sha",
    "candidate_sha",
    "requested_output",
    "decoder",
    "assets",
    "encoder",
    "variant",
    "projector",
    "layout",
    "precision",
    "trainable_modules",
    "entry_points",
    "objective",
    "weights_revision",
    "regime",
    "run_id",
    "seed",
    "arm",
)
ANY = "any"

# The offline test groups the benchmark slice (M16) owns. Other slices add
# their groups and per-pair keys with --expected files.
BENCHMARK_GROUPS = (
    "test_benchmark_plan",
    "test_objective_reduction",
    "test_pr21_six_task_report",
    "test_pr21_cost_accounting",
    "test_benchmark_runner",
)


@dataclass(frozen=True)
class Expected:
    """One expected row of the matrix."""

    section: str
    name: str
    tier: str
    backend: str = ANY
    task: str = ANY
    required: bool = True
    dependencies: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Return the row key ``section/name/backend/task/tier``."""
        return "/".join((self.section, self.name, self.backend, self.task, self.tier))


@dataclass(frozen=True)
class Collected:
    """One collected result from a shard."""

    section: str
    name: str
    tier: str
    status: str
    reasons: tuple[str, ...] = ()
    backend: str = ANY
    task: str = ANY
    command: str = ""
    shard: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Return the row key, as for ``Expected``."""
        return "/".join((self.section, self.name, self.backend, self.task, self.tier))

    @property
    def slot(self) -> str:
        """Return the key without the tier: rows of one slot differ only in evidence."""
        return "/".join((self.section, self.name, self.backend, self.task))


class MatrixError(ValueError):
    """A manifest or shard that cannot be read."""


# --- expected-key manifest ------------------------------------------------------------------


def group_rows(groups: Iterable[str], tier: str = FIXTURE) -> list[Expected]:
    """Return one required row per offline test group."""
    return [Expected("tests", group, tier) for group in groups]


def benchmark_rows(manifest: Mapping[str, Any]) -> list[Expected]:
    """Return one required real-tier row per planned cell, keyed by regime and run ID."""
    if manifest.get("schema") != "prism.pr21_benchmark_plan.v1":
        raise MatrixError("the benchmark plan has another schema")
    rows = []
    for cell in manifest["cells"]:
        rows.append(
            Expected(
                "benchmark",
                cell["cell_id"],
                REAL,
                backend=cell["arm"],
                task=cell["task"],
                details={
                    "regime": cell["regime"],
                    "run_id": cell["run_id"],
                    "seed": cell["seed"],
                    "arm": cell["arm"],
                },
            )
        )
    return rows


def expected_from_record(record: Mapping[str, Any]) -> Expected:
    """Read one expected row from a JSON record, refusing unknown fields."""
    known = {*ROW_FIELDS, "required", "dependencies", "details"}
    unknown = sorted(set(record) - known)
    if unknown:
        raise MatrixError(f"expected row has unknown fields {unknown}")
    if record.get("tier") not in TIERS:
        raise MatrixError(f"expected row {record.get('name')!r} has tier {record.get('tier')!r}")
    if not isinstance(record.get("section"), str) or not isinstance(record.get("name"), str):
        raise MatrixError("expected row needs a section and a name")
    return Expected(
        section=record["section"],
        name=record["name"],
        tier=record["tier"],
        backend=record.get("backend", ANY),
        task=record.get("task", ANY),
        required=bool(record.get("required", True)),
        dependencies=tuple(record.get("dependencies", ())),
        details=dict(record.get("details", {})),
    )


def build_manifest(
    *,
    groups: Sequence[str] = BENCHMARK_GROUPS,
    plan: Mapping[str, Any] | None = None,
    extra: Iterable[Mapping[str, Any]] = (),
    backend: str | None = None,
    task: str | None = None,
    tier: str | None = None,
) -> list[Expected]:
    """Assemble the expected keys before anything is probed; refuse duplicate keys."""
    rows = [*group_rows(groups)]
    if plan is not None:
        rows += benchmark_rows(plan)
    rows += [expected_from_record(item) for item in extra]
    seen: dict[str, Expected] = {}
    for row in rows:
        if row.key in seen:
            raise MatrixError(f"the manifest lists {row.key} twice")
        seen[row.key] = row
    return [
        row
        for row in rows
        if (backend is None or row.backend in (backend, ANY))
        and (task is None or row.task in (task, ANY))
        and (tier is None or row.tier == tier)
    ]


def shard(rows: Sequence[Expected], index: int, count: int) -> list[Expected]:
    """Return the rows of shard ``index`` of ``count`` (stable: by key digest)."""
    if count < 1 or not 0 <= index < count:
        raise MatrixError(f"shard {index} of {count} does not exist")
    return [
        row
        for row in rows
        if int(hashlib.sha256(row.key.encode("utf-8")).hexdigest(), 16) % count == index
    ]


Probe = Callable[[str], bool]


def probe_dependency(module: str) -> bool:
    """Return whether an optional dependency can be found, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


# --- collected shards -----------------------------------------------------------------------


def collected_from_record(record: Mapping[str, Any], shard_name: str = "") -> Collected:
    """Read one collected row from a JSONL record, refusing unknown fields."""
    known = {*ROW_FIELDS, "status", "reasons", "command", "details"}
    unknown = sorted(set(record) - known)
    if unknown:
        raise MatrixError(f"collected row has unknown fields {unknown}")
    if record.get("status") not in STATUSES:
        raise MatrixError(
            f"collected row {record.get('name')!r} has status {record.get('status')!r}"
        )
    if record.get("tier") not in TIERS:
        raise MatrixError(f"collected row {record.get('name')!r} has tier {record.get('tier')!r}")
    return Collected(
        section=record["section"],
        name=record["name"],
        tier=record["tier"],
        status=record["status"],
        reasons=tuple(record.get("reasons", ())),
        backend=record.get("backend", ANY),
        task=record.get("task", ANY),
        command=record.get("command", ""),
        shard=shard_name,
        details=dict(record.get("details", {})),
    )


def collected_from_junit(text: str, *, tier: str, shard_name: str = "") -> list[Collected]:
    """Roll a pytest JUnit report up to one row per test module (``tests/<group>.py``).

    A module with a failure or error FAILs; one with no executed test but
    ``BLOCKED:`` skips is BLOCKED; one with a skip of any other kind and no
    pass is FAIL (an unexplained skip proves nothing).
    """
    if tier not in TIERS:
        raise MatrixError(f"tier must be one of {TIERS}")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise MatrixError(f"the JUnit report is not XML: {exc}") from exc
    groups: dict[str, dict[str, list[str]]] = {}
    for case in root.iter("testcase"):
        module = (case.get("classname") or "").split(".")
        if len(module) < 2 or module[0] != "tests":
            continue
        tally = groups.setdefault(module[1], {"pass": [], "fail": [], "skip": []})
        name = case.get("name", "")
        failure = case.find("failure")
        if failure is None:
            failure = case.find("error")
        skipped = case.find("skipped")
        if failure is not None:
            tally["fail"].append(f"{name}: {failure.get('message', '').strip()[:200]}")
        elif skipped is not None:
            tally["skip"].append(skipped.get("message", "").strip())
        else:
            tally["pass"].append(name)
    rows = []
    for group, tally in sorted(groups.items()):
        if tally["fail"]:
            status, reasons = FAIL, tally["fail"]
        elif tally["pass"]:
            status, reasons = PASS, [f"{len(tally['pass'])} passed, {len(tally['skip'])} skipped"]
        elif all("BLOCKED:" in why for why in tally["skip"]):
            status, reasons = BLOCKED, sorted(set(tally["skip"]))
        else:
            status, reasons = FAIL, ["skipped without a BLOCKED: reason"]
        rows.append(Collected("tests", group, tier, status, tuple(reasons), shard=shard_name))
    return rows


def collected_from_report(
    report: Mapping[str, Any], manifest: Mapping[str, Any], shard_name: str = ""
) -> list[Collected]:
    """Turn a benchmark report into one row per cell; its tier is the run's evidence."""
    if report.get("schema") != "prism.pr21_benchmark_report.v1":
        raise MatrixError("the benchmark report has another schema")
    runs = report.get("runs", {})
    rows = []
    for cell in manifest["cells"]:
        record = report.get("cells", {}).get(cell["cell_id"])
        if record is None:
            continue
        evidence = runs.get(cell["run_id"], {}).get("evidence")
        status = record["status"]
        reasons = list(record["reasons"])
        if evidence is None:
            tier = REAL
            if status == PASS:
                status, reasons = BLOCKED, ["the run recorded no evidence kind"]
        else:
            tier = evidence
        rows.append(
            Collected(
                "benchmark",
                cell["cell_id"],
                tier,
                status,
                tuple(reasons),
                backend=cell["arm"],
                task=cell["task"],
                shard=shard_name,
                details={"regime": cell["regime"], "run_id": cell["run_id"], "seed": cell["seed"]},
            )
        )
    return rows


# --- reconciliation -------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixRow:
    """One resolved row of the matrix."""

    key: str
    section: str
    name: str
    backend: str
    task: str
    tier: str
    required: bool
    status: str
    reasons: tuple[str, ...]
    evidence: str | None
    command: str = ""
    shards: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """Return the row as JSON data."""
        return {
            "key": self.key,
            "section": self.section,
            "name": self.name,
            "backend": self.backend,
            "task": self.task,
            "tier": self.tier,
            "required": self.required,
            "status": self.status,
            "reasons": list(self.reasons),
            "evidence": self.evidence,
            "command": self.command,
            "shards": list(self.shards),
            **{name: self.details.get(name) for name in DETAIL_FIELDS if name in self.details},
        }


@dataclass(frozen=True)
class Matrix:
    """The resolved matrix and its reconciliation."""

    rows: tuple[MatrixRow, ...]
    unexpected: tuple[str, ...]
    conflicts: tuple[str, ...]

    def strict_problems(self) -> list[str]:
        """Return why strict qualification fails (empty when it passes)."""
        problems = [
            f"{row.key}: {row.status}: {'; '.join(row.reasons)}"
            for row in self.rows
            if row.required and row.status != PASS
        ]
        problems += [f"{key}: collected but not expected" for key in self.unexpected]
        problems += [f"{key}: collected with different results" for key in self.conflicts]
        return problems

    def counts(self) -> dict[str, Any]:
        """Count required, collected and passing rows per section, backend and tier."""
        out: dict[str, dict[str, int]] = {}
        for row in self.rows:
            bucket = out.setdefault(
                f"{row.section}/{row.backend}/{row.tier}",
                {"rows": 0, "required": 0, "collected": 0, **{status: 0 for status in STATUSES}},
            )
            bucket["rows"] += 1
            bucket["required"] += int(row.required)
            bucket["collected"] += int(row.evidence is not None)
            bucket[row.status] += 1
        return dict(sorted(out.items()))

    def record(self) -> dict[str, Any]:
        """Return the matrix as JSON data."""
        return {
            "schema": SCHEMA,
            "rows": [row.record() for row in self.rows],
            "unexpected": list(self.unexpected),
            "conflicts": list(self.conflicts),
            "counts": self.counts(),
            "strict_problems": self.strict_problems(),
        }


def reconcile(
    expected: Sequence[Expected],
    collected: Iterable[Collected],
    *,
    probe: Probe = probe_dependency,
) -> Matrix:
    """Union the shards and resolve every expected row; see the module docstring."""
    by_key: dict[str, list[Collected]] = {}
    for item in collected:
        by_key.setdefault(item.key, []).append(item)
    conflicts = sorted(
        key
        for key, items in by_key.items()
        if len({(item.status, item.reasons) for item in items}) > 1
    )
    expected_keys = {row.key for row in expected}
    expected_slots = {
        "/".join((row.section, row.name, row.backend, row.task)): row for row in expected
    }
    unexpected = sorted(
        key
        for key, items in by_key.items()
        if key not in expected_keys and items[0].slot not in expected_slots
    )
    rows = []
    for row in expected:
        items = by_key.get(row.key, [])
        slot = "/".join((row.section, row.name, row.backend, row.task))
        others = [
            item
            for key, group in by_key.items()
            for item in group
            if item.slot == slot and item.tier != row.tier
        ]
        rows.append(_resolve(row, items, others, probe, row.key in conflicts))
    return Matrix(tuple(rows), tuple(unexpected), tuple(conflicts))


def _resolve(
    row: Expected,
    items: Sequence[Collected],
    others: Sequence[Collected],
    probe: Probe,
    conflicted: bool,
) -> MatrixRow:
    base = MatrixRow(
        row.key,
        row.section,
        row.name,
        row.backend,
        row.task,
        row.tier,
        row.required,
        FAIL,
        (),
        None,
        details=dict(row.details),
    )
    if items:
        first = items[0]
        status, reasons = first.status, list(first.reasons)
        if conflicted:
            status, reasons = FAIL, ["the shards report this row with different results"]
        elif status == NOT_APPLICABLE and row.required:
            status = FAIL
            reasons = ["a required row cannot be NOT_APPLICABLE", *reasons]
        return replace(
            base,
            status=status,
            reasons=tuple(reasons),
            evidence=row.tier,
            command=first.command,
            shards=tuple(sorted({item.shard for item in items if item.shard})),
            details={**dict(row.details), **dict(first.details)},
        )
    if row.tier == REAL and any(item.tier == FIXTURE and item.status == PASS for item in others):
        return replace(
            base,
            status=BLOCKED,
            reasons=(
                "only fixture evidence was collected; a fixture pass cannot satisfy a real row",
            ),
            evidence=FIXTURE,
        )
    absent = [module for module in row.dependencies if not probe(module)]
    if absent:
        return replace(
            base, status=BLOCKED, reasons=(f"BLOCKED: missing external dependency {absent}",)
        )
    if row.required:
        return replace(base, status=FAIL, reasons=("missing: no shard reported this row",))
    return replace(base, status=BLOCKED, reasons=("not collected (optional row)",))


# --- output ---------------------------------------------------------------------------------

CSV_COLUMNS = (
    "key",
    "section",
    "name",
    "backend",
    "task",
    "tier",
    "required",
    "status",
    "evidence",
    "reasons",
    "command",
)


def render(matrix: Matrix, form: str) -> str:
    """Render the matrix as ``table``, ``json`` or ``csv``."""
    if form == "json":
        return json.dumps(matrix.record(), sort_keys=True, indent=1) + "\n"
    if form == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in matrix.rows:
            data = row.record()
            data["reasons"] = "; ".join(row.reasons)
            writer.writerow([data[name] for name in CSV_COLUMNS])
        return buffer.getvalue()
    lines = [f"{'status':<15} {'tier':<8} {'req':<4} key", "-" * 72]
    for row in matrix.rows:
        lines.append(
            f"{row.status:<15} {row.tier:<8} {'yes' if row.required else 'no':<4} {row.key}"
        )
        if row.status != PASS and row.reasons:
            lines.append(f"{'':<29}{'; '.join(row.reasons)[:200]}")
    lines += [f"unexpected: {key}" for key in matrix.unexpected]
    lines += [f"conflict: {key}" for key in matrix.conflicts]
    for bucket, counts in matrix.counts().items():
        summary = ", ".join(f"{status} {counts[status]}" for status in STATUSES)
        lines.append(
            f"{bucket}: {counts['required']} required, {counts['collected']} collected; {summary}"
        )
    return "\n".join(lines) + "\n"


def _load_json(path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatrixError(f"cannot read {Path(path).name}: {exc}") from exc


def _jsonl(path: str) -> list[Mapping[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="tools/coverage_matrix.py", description=__doc__.split("\n\n")[0]
    )
    top.add_argument("--plan", help="benchmark plan.json: one real row per planned cell")
    top.add_argument("--expected", action="append", default=[], help="JSONL of extra expected rows")
    top.add_argument("--groups", help="comma-separated test groups (default: the benchmark groups)")
    top.add_argument("--backend", help="keep rows of this backend (and backend-neutral rows)")
    top.add_argument("--task", help="keep rows of this task (and task-neutral rows)")
    top.add_argument("--tier", choices=TIERS, help="keep rows of one evidence tier")
    top.add_argument("--shard", help="i/n: list only this shard's expected rows")
    top.add_argument("--list", action="store_true", help="print the expected keys and stop")
    top.add_argument("--junit", action="append", default=[], help="pytest JUnit XML shard")
    top.add_argument("--junit-evidence", choices=TIERS, default=FIXTURE)
    top.add_argument("--rows", action="append", default=[], help="JSONL shard of collected rows")
    top.add_argument("--report", action="append", default=[], help="benchmark report.json")
    top.add_argument("--format", choices=("table", "json", "csv"), default="table")
    top.add_argument("--output", help="write here instead of standard output")
    top.add_argument("--strict", action="store_true", help="exit 1 unless all required rows pass")
    return top


def main(argv: Sequence[str] | None = None, *, probe: Probe = probe_dependency) -> int:
    args = parser().parse_args(argv)
    try:
        plan = _load_json(args.plan) if args.plan else None
        extra = [row for path in args.expected for row in _jsonl(path)]
        groups = tuple(args.groups.split(",")) if args.groups else BENCHMARK_GROUPS
        expected = build_manifest(
            groups=groups,
            plan=plan,
            extra=extra,
            backend=args.backend,
            task=args.task,
            tier=args.tier,
        )
        if args.shard:
            if not args.list:
                raise MatrixError("--shard lists one shard's keys; check the union of all shards")
            index, count = (int(part) for part in args.shard.split("/"))
            expected = shard(expected, index, count)
        if args.list:
            print("\n".join(row.key for row in expected))
            return 0
        collected: list[Collected] = []
        for path in args.junit:
            text = Path(path).read_text(encoding="utf-8")
            collected += collected_from_junit(
                text, tier=args.junit_evidence, shard_name=Path(path).name
            )
        for path in args.rows:
            collected += [collected_from_record(row, Path(path).name) for row in _jsonl(path)]
        for path in args.report:
            if plan is None:
                raise MatrixError("a benchmark report needs --plan")
            collected += collected_from_report(_load_json(path), plan, Path(path).name)
        matrix = reconcile(expected, collected, probe=probe)
    except (MatrixError, OSError, ValueError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    text = render(matrix, args.format)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.strict and matrix.strict_problems():
        for problem in matrix.strict_problems():
            print(f"STRICT: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
