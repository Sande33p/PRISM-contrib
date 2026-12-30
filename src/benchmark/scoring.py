"""One scorer for every arm of the PR #21 six-task benchmark.

Spec PR 16, "Scoring all six tasks". Every arm goes through the same code
path. Where PR #21 ships a scorer, its source is read from the repository,
checked against a pinned sha256 and executed in an isolated namespace, so
the benchmark cannot drift from PR #21 without failing closed. Two PR #21
definitions that live in torch modules (the time-series pinball loss and the
regression metrics) are pinned the same way and reimplemented here in plain
Python; the tests compare both against the PR #21 code. Every metric PR #21
does not define is labeled ``fallback:`` and says what it measures.

Records are keyed by (task, split, example_id, arm, seed, sample_index).
Scoring starts only when the expected keys are covered exactly. Failed
answers (invalid, timed out, empty or errored) stay in every categorical
denominator; continuous metrics report their valid support and failure rate,
and contrasts use the common support of both arms. Contrasts use a paired
cluster bootstrap over independent source groups: the draws depend only on
the task, the split and a fixed seed, so every arm sees the same draws, and
nonlinear metrics are recomputed from additive statistics in every draw.

Importing this module loads only the standard library; the bootstrap
imports numpy when it runs.
"""

from __future__ import annotations

import ast
import builtins
import collections
import difflib
import functools
import hashlib
import json
import math
import os
import random
import re
import statistics
import string
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

SCORING_SCHEMA: Final = "prism.pr21_scoring.v1"
PASS: Final = "PASS"
FAIL: Final = "FAIL"
BLOCKED: Final = "BLOCKED"
OK: Final = "ok"
FAILED_OUTCOMES: Final = ("invalid", "timeout", "empty", "error")
OUTCOMES: Final = (OK, *FAILED_OUTCOMES)
BOOTSTRAP_DRAWS: Final = 2000
BOOTSTRAP_SEED: Final = 1616
CONFIDENCE: Final = 0.95
FORECAST_QUANTILES: Final = (0.1, 0.5, 0.9)
NOMINAL_COVERAGE: Final = 0.8
NUMBER_PATTERN: Final = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER_RE: Final = re.compile(NUMBER_PATTERN)
_UNIT_RE: Final = re.compile(r"\s*([^\W\d_]+|%)")
_LIST_LIMIT: Final = 20

RecordKey = tuple[str, str, str, str, int, int]
_REPO_ROOT: Final = Path(__file__).resolve().parents[2]


class ScoringError(ValueError):
    """A scoring input or a pinned PR #21 scorer failed a check."""


@dataclass(frozen=True)
class PinnedSource:
    """One PR #21 source segment the scorer depends on, pinned by sha256.

    ``executed`` sources run as they are; the others are definitions this
    module reimplements, pinned so that a change in PR #21 fails closed.
    """

    name: str
    path: str
    qualname: str
    sha256: str
    executed: bool

    @property
    def source(self) -> str:
        """Return the label used in metric definitions."""
        prefix = "pr21" if self.executed else "pr21-definition"
        return f"{prefix}:{self.path}:{self.qualname}"

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready description."""
        return {
            "name": self.name,
            "path": self.path,
            "qualname": self.qualname,
            "sha256": self.sha256,
            "executed": self.executed,
        }


PINNED_SOURCES: Final = (
    PinnedSource(
        "rouge_l",
        "applications/timeseries/scits_f1.py",
        "compute_rouge_l",
        "aaa1a4ddc3fb443883c16f8776aef1b244c0df7923395cf238b9d393ad3a5816",
        True,
    ),
    PinnedSource(
        "normalize_answer",
        "src/eval/tasks/modality_tasks.py",
        "SciTSEvaluator._normalize_answer",
        "1545b9a569cec141ab2874f68cad5c749ec4125fd1ae724169f6c2be5f40bfa7",
        True,
    ),
    PinnedSource(
        "token_f1",
        "src/eval/tasks/modality_tasks.py",
        "SciTSEvaluator._token_f1",
        "8033c35f8e955423a851d54e6dcc1abd3ac8e6ac17bd788816024acf0b6530ba",
        True,
    ),
    PinnedSource(
        "kegg_answer_re",
        "applications/bioreason/eval_kegg_aurora.py",
        "ANSWER_RE",
        "87254ea2a2e32dadcd1ef01d2160bf9a9372b8399ad2d6062da44deba4ff4471",
        True,
    ),
    PinnedSource(
        "kegg_extract_answer",
        "applications/bioreason/eval_kegg_aurora.py",
        "extract_answer",
        "02feba4f5085ee8017f80336531a2b186e3275f8d543e910f17f0d09dc9c541f",
        True,
    ),
    PinnedSource(
        "kegg_prf",
        "applications/bioreason/eval_kegg_aurora.py",
        "_prf",
        "ce8bfa53d8b1264bdfca4ce55c6c5b8aede0046638d7209ed994e63fcf154ad7",
        True,
    ),
    PinnedSource(
        "clean_kegg_answer",
        "src/data/multimodal.py",
        "clean_kegg_answer",
        "9d8f63329c5fecdd544b392a19ba16ba9552b5c9c404ac5da1b2c62099ec41fc",
        True,
    ),
    PinnedSource(
        "pinball_loss",
        "src/decoders/time_series.py",
        "TimeSeriesDecoder.pinball_loss",
        "f61a5c70089ae9428d5c21d71168c352f621a9343e951591c51fd39fb1565ca9",
        False,
    ),
    PinnedSource(
        "regression_metrics",
        "src/decoders/regression.py",
        "regression_metrics",
        "020ac78d6e157bbd0a97ee14b95e26086c837cf94609e80bfc127369120aca56",
        False,
    ),
)
_PINNED: Final = {item.name: item for item in PINNED_SOURCES}


def _defines(node: ast.stmt, name: str) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.Assign):
        return any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    return False


def source_segment(text: str, qualname: str) -> str:
    """Return the exact source of ``qualname`` (``Class.method`` allowed) in ``text``."""
    body: list[ast.stmt] = ast.parse(text).body
    node: ast.stmt | None = None
    for part in qualname.split("."):
        node = next((item for item in body if _defines(item, part)), None)
        if node is None:
            raise ScoringError(f"PR #21 source has no {qualname}")
        body = list(getattr(node, "body", []))
    segment = ast.get_source_segment(text, node) if node is not None else None
    if segment is None:
        raise ScoringError(f"PR #21 source for {qualname} cannot be read")
    return segment


def pinned_segments(root: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Read every pinned segment and fail closed when one differs from its pin."""
    base = Path(root) if root is not None else _REPO_ROOT
    segments: dict[str, str] = {}
    for item in PINNED_SOURCES:
        path = base / item.path
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ScoringError(f"PR #21 scorer source {item.path} is missing") from exc
        segment = source_segment(text, item.qualname)
        digest = hashlib.sha256(segment.encode("utf-8")).hexdigest()
        if digest != item.sha256:
            raise ScoringError(
                f"PR #21 {item.path}:{item.qualname} differs from its pin "
                f"({digest[:12]} != {item.sha256[:12]})"
            )
        segments[item.name] = segment
    return segments


@dataclass(frozen=True)
class Pr21Scorers:
    """The PR #21 scorers, executed from their pinned source."""

    rouge_l: Callable[[str, str], float]
    normalize_answer: Callable[[str], str]
    token_f1: Callable[[str, str], float]
    answer_re: re.Pattern[str]
    extract_answer: Callable[[str], str]
    prf: Callable[[list[dict[str, Any]]], dict[str, float]]
    clean_kegg_answer: Callable[[str], str]


def _run_segment(name: str, segment: str, names: Mapping[str, Any]) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": f"pr21_pinned_{name}", **names}
    if "__builtins__" not in namespace:
        namespace["__builtins__"] = _guarded_builtins({})
    exec(compile(segment, f"<pr21:{_PINNED[name].path}>", "exec"), namespace)
    return namespace


def _guarded_builtins(modules: Mapping[str, Any]) -> dict[str, Any]:
    table = dict(vars(builtins))

    def guarded_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level == 0 and name in modules and set(fromlist or ()) <= set(vars(modules[name])):
            return modules[name]
        raise ScoringError(f"a pinned PR #21 scorer imported {name!r}")

    table["__import__"] = guarded_import
    return table


@functools.lru_cache(maxsize=4)
def _load_scorers(root: str) -> Pr21Scorers:
    segments = pinned_segments(root)
    rouge = _run_segment("rouge_l", segments["rouge_l"], {"difflib": difflib})["compute_rouge_l"]
    normalize = _run_segment(
        "normalize_answer", segments["normalize_answer"], {"string": string, "re": re}
    )["_normalize_answer"]
    owner = types.SimpleNamespace(_normalize_answer=normalize)
    token_f1_method = _run_segment("token_f1", segments["token_f1"], {"collections": collections})[
        "_token_f1"
    ]
    clean = _run_segment("clean_kegg_answer", segments["clean_kegg_answer"], {"re": re})[
        "clean_kegg_answer"
    ]
    answer_re = _run_segment("kegg_answer_re", segments["kegg_answer_re"], {"re": re})["ANSWER_RE"]
    multimodal = types.SimpleNamespace(clean_kegg_answer=clean)
    extract = _run_segment(
        "kegg_extract_answer",
        segments["kegg_extract_answer"],
        {
            "ANSWER_RE": answer_re,
            "__builtins__": _guarded_builtins({"src.data.multimodal": multimodal}),
        },
    )["extract_answer"]
    prf = _run_segment("kegg_prf", segments["kegg_prf"], {"Counter": collections.Counter})["_prf"]

    def token_f1(pred: str, gold: str) -> float:
        return float(token_f1_method(owner, pred, gold))

    return Pr21Scorers(
        rouge_l=rouge,
        normalize_answer=normalize,
        token_f1=token_f1,
        answer_re=answer_re,
        extract_answer=extract,
        prf=prf,
        clean_kegg_answer=clean,
    )


def pr21_scorers(root: str | os.PathLike[str] | None = None) -> Pr21Scorers:
    """Return the PR #21 scorers loaded from ``root`` (the repository by default)."""
    base = Path(root) if root is not None else _REPO_ROOT
    return _load_scorers(str(base.resolve()))


@dataclass(frozen=True)
class ExpectedItem:
    """One expected example of a split, from the frozen split manifest.

    ``group_id`` names the independent source group the bootstrap resamples;
    ``family`` is the SciTS task family, KEGG answer type or ALM Edit bucket;
    ``samples`` is the fixed number of samples scored per example.
    """

    task: str
    split: str
    example_id: str
    group_id: str
    reference: Any
    family: str = "all"
    samples: int = 1


@dataclass(frozen=True)
class PredictionRecord:
    """One scored sample of one arm, seed and example."""

    task: str
    split: str
    example_id: str
    arm: str
    seed: int
    sample_index: int
    outcome: str
    output: Any = None
    judge: str | None = None
    judgments: Mapping[str, bool | None] | None = None
    output_tokens: int | None = None
    truncated: bool | None = None
    forced: bool = False

    @property
    def key(self) -> RecordKey:
        """Return (task, split, example_id, arm, seed, sample_index)."""
        return (self.task, self.split, self.example_id, self.arm, self.seed, self.sample_index)

    @property
    def failed(self) -> bool:
        """Whether this sample produced no usable answer (it still counts)."""
        if self.outcome != OK or self.output is None:
            return True
        return isinstance(self.output, str) and not self.output.strip()

    @property
    def effective_outcome(self) -> str:
        """Return the outcome, reading an ``ok`` sample with no output as ``empty``."""
        if self.outcome == OK and self.failed:
            return "empty"
        return self.outcome

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> PredictionRecord:
        """Build a record from a JSON mapping, refusing unknown or missing fields."""
        names = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - names)
        if unknown:
            raise ScoringError(f"prediction record has unknown fields {unknown}")
        try:
            return cls(**dict(data))
        except TypeError as exc:
            raise ScoringError(f"prediction record is incomplete: {exc}") from exc


@dataclass(frozen=True)
class Coverage:
    """Whether a cell's records cover its expected keys exactly."""

    status: str
    expected: int
    observed: int
    missing: tuple[RecordKey, ...]
    duplicates: tuple[RecordKey, ...]
    unexpected: tuple[RecordKey, ...]
    reasons: tuple[str, ...]

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready summary (the first keys of each kind)."""
        return {
            "status": self.status,
            "expected": self.expected,
            "observed": self.observed,
            "missing": len(self.missing),
            "duplicates": len(self.duplicates),
            "unexpected": len(self.unexpected),
            "first_missing": [list(key) for key in self.missing[:_LIST_LIMIT]],
            "first_duplicates": [list(key) for key in self.duplicates[:_LIST_LIMIT]],
            "first_unexpected": [list(key) for key in self.unexpected[:_LIST_LIMIT]],
            "reasons": list(self.reasons),
        }


def _item_problems(items: Sequence[ExpectedItem], task: str, split: str) -> list[str]:
    problems: list[str] = []
    if not items:
        problems.append(f"no expected examples for {task}/{split}")
    seen: set[str] = set()
    for item in items:
        if item.task != task or item.split != split:
            problems.append(f"expected example {item.example_id!r} is for {item.task}/{item.split}")
        if not isinstance(item.example_id, str) or not item.example_id:
            problems.append("an expected example has no example_id")
        elif item.example_id in seen:
            problems.append(f"expected example {item.example_id!r} is listed twice")
        seen.add(item.example_id)
        if not isinstance(item.group_id, str) or not item.group_id:
            problems.append(f"expected example {item.example_id!r} has no source group")
        if isinstance(item.samples, bool) or not isinstance(item.samples, int) or item.samples < 1:
            problems.append(f"expected example {item.example_id!r} has a bad sample count")
    return problems


def check_coverage(
    items: Sequence[ExpectedItem],
    records: Iterable[PredictionRecord],
    *,
    task: str,
    split: str,
    arm: str,
    seed: int,
) -> Coverage:
    """Compare a cell's records with its expected keys.

    Missing keys make the cell BLOCKED. Duplicate keys, records for another
    cell or example, unknown outcomes and a malformed manifest make it FAIL.
    Nothing is ever dropped to make coverage pass.
    """
    rows = list(records)
    problems = _item_problems(items, task, split)
    reasons = list(problems)
    expected = {
        (task, split, item.example_id, arm, seed, index)
        for item in items
        for index in range(item.samples if isinstance(item.samples, int) else 0)
    }
    counts = collections.Counter(row.key for row in rows)
    duplicates = tuple(sorted((key for key, count in counts.items() if count > 1), key=repr))
    unexpected = tuple(sorted((key for key in counts if key not in expected), key=repr))
    missing = tuple(sorted(expected - set(counts), key=repr))
    outcomes = sorted({row.outcome for row in rows} - set(OUTCOMES), key=str)
    if outcomes:
        reasons.append(f"unknown outcomes {outcomes}")
    if duplicates:
        reasons.append(f"{len(duplicates)} duplicate prediction keys")
    if unexpected:
        reasons.append(f"{len(unexpected)} predictions outside the expected keys")
    if missing:
        reasons.append(f"{len(missing)} of {len(expected)} expected predictions are missing")
    if problems or outcomes or duplicates or unexpected:
        status = FAIL
    elif missing:
        status = BLOCKED
    else:
        status = PASS
    return Coverage(
        status=status,
        expected=len(expected),
        observed=len(rows),
        missing=missing,
        duplicates=duplicates,
        unexpected=unexpected,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class MetricSpec:
    """How one metric is defined, read and compared.

    ``support`` is ``all`` for categorical metrics (failed samples count as
    wrong) and ``valid`` for continuous ones (computed on valid samples,
    reported with the failure rate, compared on the common support).
    """

    name: str
    kind: str
    direction: str
    unit: str
    support: str
    source: str
    label: str
    nominal: float | None = None

    @property
    def arrow(self) -> str:
        """Return the arrow for the better direction."""
        if self.direction == "higher":
            return "\u2191"
        if self.direction == "lower":
            return "\u2193"
        return f"\u2192{self.nominal:.2f}"

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready description."""
        return {
            "name": self.name,
            "kind": self.kind,
            "direction": self.direction,
            "arrow": self.arrow,
            "unit": self.unit,
            "support": self.support,
            "source": self.source,
            "label": self.label,
            "nominal": self.nominal,
        }


def _failure_spec() -> MetricSpec:
    return MetricSpec(
        "failure_rate",
        "proportion",
        "lower",
        "share of samples",
        "all",
        "fallback:failure_rate",
        "fallback: invalid, timed-out, empty, errored or malformed samples over all samples",
    )


@dataclass(frozen=True)
class ItemRow:
    """The additive statistics of one expected example over its samples."""

    example_id: str
    group_id: str
    valid: bool
    stats: Mapping[str, float]
    breakdown: Mapping[str, float]


Totals = Mapping[str, float]


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _text(record: PredictionRecord) -> str:
    return "" if record.failed or not isinstance(record.output, str) else record.output


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class _Stats(collections.defaultdict[str, float]):
    def __init__(self) -> None:
        super().__init__(float)


class TaskScorer:
    """Base class: one task's reference checks, per-example rows and metrics."""

    task: str = ""
    headline: str = ""
    metrics: tuple[MetricSpec, ...] = ()

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Return why ``item``'s reference cannot be scored, or None."""
        return None

    def context(
        self,
        items: Sequence[ExpectedItem],
        records: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
    ) -> dict[str, Any]:
        """Return cell-level facts the rows and metrics need."""
        return {}

    def problems(
        self, records: Sequence[PredictionRecord], context: Mapping[str, Any]
    ) -> list[str]:
        """Return reasons the cell must FAIL before any row is scored."""
        return []

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Score one example over its samples."""
        raise NotImplementedError

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Turn summed statistics into metric values (None when undefined)."""
        raise NotImplementedError

    def unavailable(self, context: Mapping[str, Any]) -> dict[str, str]:
        """Return metrics that should exist but cannot be computed (they block)."""
        return {}

    def not_applicable(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, str]:
        """Return metrics that do not apply to this split (they do not block)."""
        return {}

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Return point-estimate breakdowns from the summed breakdown statistics."""
        return {}

    def cross_check(
        self,
        items: Sequence[ExpectedItem],
        samples: Mapping[str, Sequence[PredictionRecord]],
        scorers: Pr21Scorers,
        metrics: Mapping[str, float | None],
        context: Mapping[str, Any],
    ) -> list[str]:
        """Return disagreements between these metrics and a pinned PR #21 summary."""
        return []

    def spec(self, name: str) -> MetricSpec:
        """Return the definition of metric ``name``."""
        for item in self.metrics:
            if item.name == name:
                return item
        raise ScoringError(f"{self.task} has no metric {name!r}")


def _grouped(stats: Totals, prefix: str, fields: Sequence[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, value in stats.items():
        if not key.startswith(prefix):
            continue
        name, _, stat = key[len(prefix) :].rpartition(":")
        if stat in fields:
            out.setdefault(name, dict.fromkeys(fields, 0.0))[stat] = value
    return dict(sorted(out.items()))


def _alm_reference(reference: Any) -> tuple[str, dict[str, str]]:
    text: Any
    fields: Any
    if isinstance(reference, str):
        text, fields = reference, {}
    elif isinstance(reference, Mapping) and set(reference) <= {"text", "fields"}:
        text, fields = reference.get("text"), reference.get("fields") or {}
    else:
        raise ScoringError("ALM reference must be a string or {text, fields}")
    if not isinstance(text, str) or not text.strip():
        raise ScoringError("ALM reference text is empty")
    if not isinstance(fields, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in fields.items()
    ):
        raise ScoringError("ALM reference fields must map names to strings")
    return text, dict(fields)


def _token_run(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    width = len(needle)
    return any(
        list(haystack[i : i + width]) == list(needle) for i in range(len(haystack) - width + 1)
    )


class AlmCoreScorer(TaskScorer):
    """ALM core: a text-overlap proxy plus frozen field matching (no PR #21 evaluator)."""

    task = "alm_core"
    headline = "rouge_l_f1"
    metrics = (
        MetricSpec(
            "rouge_l_f1",
            "proportion",
            "higher",
            "F1 (0-1)",
            "all",
            _PINNED["rouge_l"].source,
            "proxy: token overlap with the reference answer (PR #21 compute_rouge_l, which "
            "sums difflib matching blocks); not a verified ALM evaluator",
        ),
        MetricSpec(
            "field_match",
            "proportion",
            "higher",
            "share of fields",
            "all",
            "fallback:frozen_field_match",
            "fallback: share of the frozen reference fields whose normalized value appears as "
            "a whole-token run in the answer (PR #21 SciTS normalization); only where defined",
        ),
        _failure_spec(),
    )

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Refuse empty references and fields that normalize to nothing."""
        try:
            _, fields = _alm_reference(item.reference)
        except ScoringError as exc:
            return f"{item.example_id}: {exc}"
        for name, value in fields.items():
            if not scorers.normalize_answer(value).split():
                return f"{item.example_id}: field {name!r} normalizes to nothing"
        return None

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Score each sample's answer against the reference text and fields."""
        text, fields = _alm_reference(item.reference)
        wanted = [scorers.normalize_answer(value).split() for value in fields.values()]
        stats, extra = _Stats(), _Stats()
        for record in samples:
            answer = _text(record)
            rouge = float(scorers.rouge_l(text, answer))
            stats["attempts"] += 1
            stats["failed"] += record.failed
            stats["rouge"] += rouge
            extra[f"family:{item.family}:attempts"] += 1
            extra[f"family:{item.family}:rouge"] += rouge
            if wanted:
                tokens = scorers.normalize_answer(answer).split()
                stats["field_attempts"] += 1
                stats["field_score"] += sum(_token_run(want, tokens) for want in wanted) / len(
                    wanted
                )
        return ItemRow(item.example_id, item.group_id, True, stats, extra)

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Average overlap and field scores over every sample."""
        return {
            "rouge_l_f1": _ratio(totals.get("rouge", 0.0), totals.get("attempts", 0.0)),
            "field_match": _ratio(
                totals.get("field_score", 0.0), totals.get("field_attempts", 0.0)
            ),
            "failure_rate": _ratio(totals.get("failed", 0.0), totals.get("attempts", 0.0)),
        }

    def not_applicable(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, str]:
        """Field matching applies only where the manifest froze reference fields."""
        if totals.get("field_attempts", 0.0):
            return {}
        return {"field_match": "no frozen reference fields in this split"}

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report the proxy overlap by family."""
        return {
            "family": {
                name: {
                    "attempts": int(v["attempts"]),
                    "rouge_l_f1": _ratio(v["rouge"], v["attempts"]),
                }
                for name, v in _grouped(totals, "family:", ("attempts", "rouge")).items()
            }
        }


JUDGMENT_KEYS: Final = ("success", "valid", "composition_match")
_EDIT_JUDGED: Final = (
    "success_macro",
    "success_weighted",
    "validity_rate",
    "composition_agreement",
)


class AlmEditScorer(TaskScorer):
    """ALM Edit: success by bucket from a declared structure judge (no PR #21 evaluator)."""

    task = "alm_edit"
    headline = "success_macro"
    metrics = (
        MetricSpec(
            "success_macro",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:declared_edit_judge",
            "fallback: edit success from the structure judge named in the records, averaged "
            "over the buckets present; PR #21 has no ALM Edit evaluator",
        ),
        MetricSpec(
            "success_weighted",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:declared_edit_judge",
            "fallback: edit success over all samples (support-weighted over buckets)",
        ),
        MetricSpec(
            "validity_rate",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:declared_edit_judge",
            "fallback: samples the judge finds structurally valid, over all samples",
        ),
        MetricSpec(
            "composition_agreement",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:declared_edit_judge",
            "fallback: samples whose composition matches the reference edit, over all samples",
        ),
        _failure_spec(),
    )

    def context(
        self,
        items: Sequence[ExpectedItem],
        records: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
    ) -> dict[str, Any]:
        """Collect the judge, the buckets and the sample counts."""
        judged = [record for record in records if not record.failed]
        return {
            "judges": sorted({str(record.judge) for record in judged if record.judge is not None}),
            "unjudged": sum(record.judge is None or record.judgments is None for record in judged),
            "absent": {
                key: sum(
                    record.judgments is not None and record.judgments.get(key) is None
                    for record in judged
                )
                for key in JUDGMENT_KEYS
            },
            "judgment_problems": sorted(
                {
                    f"{record.example_id}: {key!r}"
                    for record in judged
                    if record.judgments is not None
                    for key, value in record.judgments.items()
                    if key not in JUDGMENT_KEYS or not (value is None or isinstance(value, bool))
                }
            ),
            "buckets": sorted({item.family for item in items}),
            "samples": sorted({item.samples for item in items}),
        }

    def problems(
        self, records: Sequence[PredictionRecord], context: Mapping[str, Any]
    ) -> list[str]:
        """Require one sample count, one judge and boolean judgments."""
        out = []
        if len(context["samples"]) > 1:
            out.append(f"ALM Edit needs one fixed sample count, got {context['samples']}")
        if len(context["judges"]) > 1:
            out.append(f"ALM Edit records name more than one judge: {context['judges']}")
        if context["judgment_problems"]:
            out.append(f"ALM Edit judgments are malformed: {context['judgment_problems'][:5]}")
        return out

    def unavailable(self, context: Mapping[str, Any]) -> dict[str, str]:
        """Judged metrics are unavailable without a judge or a judgment."""
        if context["unjudged"]:
            reason = (
                f"{context['unjudged']} answered samples have no declared judge or judgments "
                "(PR #21 has no ALM Edit evaluator)"
            )
            return dict.fromkeys(_EDIT_JUDGED, reason)
        out: dict[str, str] = {}
        absent = context["absent"]
        if absent["success"]:
            out["success_macro"] = out["success_weighted"] = (
                f"the judge did not report edit success for {absent['success']} samples"
            )
        if absent["valid"]:
            out["validity_rate"] = (
                f"the judge did not report validity for {absent['valid']} samples"
            )
        if absent["composition_match"]:
            out["composition_agreement"] = (
                f"the judge did not report composition for {absent['composition_match']} samples"
            )
        return out

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Count successes, valid structures and composition matches per bucket."""
        bucket = item.family
        stats, extra = _Stats(), _Stats()
        for record in samples:
            stats["attempts"] += 1
            stats[f"bucket:{bucket}:attempts"] += 1
            if record.failed:
                stats["failed"] += 1
                continue
            judgments = record.judgments or {}
            success = judgments.get("success") is True
            stats["success"] += success
            stats[f"bucket:{bucket}:success"] += success
            stats["valid"] += judgments.get("valid") is True
            stats["composition"] += judgments.get("composition_match") is True
            extra[f"bucket:{bucket}:valid"] += judgments.get("valid") is True
            extra[f"bucket:{bucket}:composition"] += judgments.get("composition_match") is True
        return ItemRow(item.example_id, item.group_id, True, stats, extra)

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Macro over present buckets, support-weighted totals and rates over all samples."""
        rates = [
            totals.get(f"bucket:{bucket}:success", 0.0) / totals[f"bucket:{bucket}:attempts"]
            for bucket in context["buckets"]
            if totals.get(f"bucket:{bucket}:attempts", 0.0)
        ]
        attempts = totals.get("attempts", 0.0)
        return {
            "success_macro": sum(rates) / len(rates) if rates else None,
            "success_weighted": _ratio(totals.get("success", 0.0), attempts),
            "validity_rate": _ratio(totals.get("valid", 0.0), attempts),
            "composition_agreement": _ratio(totals.get("composition", 0.0), attempts),
            "failure_rate": _ratio(totals.get("failed", 0.0), attempts),
        }

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report success, validity and composition by bucket."""
        fields = ("attempts", "success", "valid", "composition")
        return {
            "bucket": {
                name: {
                    "attempts": int(v["attempts"]),
                    "success": _ratio(v["success"], v["attempts"]),
                    "validity": _ratio(v["valid"], v["attempts"]),
                    "composition": _ratio(v["composition"], v["attempts"]),
                }
                for name, v in _grouped(totals, "bucket:", fields).items()
            }
        }


def parse_number(text: str, units: Mapping[str, float] | None = None) -> float | None:
    """Return the first number in ``text``, converted by a declared unit suffix.

    Labeled fallback parser: thousands separators are dropped, the first
    match of ``NUMBER_PATTERN`` is read, and a unit word right after it is
    converted to the reference unit when the item declares that unit.
    """
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    match = _NUMBER_RE.search(cleaned)
    if match is None:
        return None
    value = float(match.group())
    if not math.isfinite(value):
        return None
    if units:
        unit = _UNIT_RE.match(cleaned, match.end())
        if unit is not None and unit.group(1) in units:
            value *= float(units[unit.group(1)])
    return value


@dataclass(frozen=True)
class _SciTSReference:
    kind: str
    answer: str
    value: float = 0.0
    tolerance_abs: float = 0.0
    tolerance_rel: float = 0.0
    unit: str = ""
    units: Mapping[str, float] = field(default_factory=dict)

    def tolerance(self) -> float:
        return max(self.tolerance_abs, self.tolerance_rel * abs(self.value))


def _scits_reference(reference: Any) -> _SciTSReference:
    allowed = {"answer", "type", "value", "abs_tol", "rel_tol", "unit", "units"}
    if not isinstance(reference, Mapping) or not set(reference) <= allowed:
        raise ScoringError(f"SciTS reference must be a mapping with keys from {sorted(allowed)}")
    answer, kind = reference.get("answer"), reference.get("type")
    if not isinstance(answer, str) or not answer.strip():
        raise ScoringError("SciTS reference answer is empty")
    if kind == "discrete":
        return _SciTSReference("discrete", answer)
    if kind != "numeric":
        raise ScoringError(f"SciTS reference type must be discrete or numeric, got {kind!r}")
    value: Any = reference.get("value")
    tolerances: list[Any] = [reference.get("abs_tol"), reference.get("rel_tol")]
    if not _finite(value):
        raise ScoringError("SciTS numeric reference needs a finite value")
    if all(item is None for item in tolerances) or not all(
        item is None or (_finite(item) and item >= 0) for item in tolerances
    ):
        raise ScoringError("SciTS numeric reference needs a declared non-negative tolerance")
    units = reference.get("units") or {}
    if not isinstance(units, Mapping) or not all(
        isinstance(key, str) and _finite(scale) and scale > 0 for key, scale in units.items()
    ):
        raise ScoringError("SciTS units must map unit words to positive factors")
    unit = reference.get("unit") or ""
    if not isinstance(unit, str):
        raise ScoringError("SciTS unit must be a string")
    return _SciTSReference(
        "numeric",
        answer,
        float(value),
        float(tolerances[0] or 0.0),
        float(tolerances[1] or 0.0),
        unit,
        dict(units),
    )


class SciTSQAScorer(TaskScorer):
    """SciTS QA: typed accuracy, PR #21 exact match and token F1, numeric tolerance."""

    task = "scits_qa"
    headline = "accuracy"
    metrics = (
        MetricSpec(
            "accuracy",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:scits_typed_accuracy",
            "fallback: discrete items by PR #21 normalized exact match, numeric items by the "
            "declared tolerance, over all samples",
        ),
        MetricSpec(
            "exact_match_discrete",
            "proportion",
            "higher",
            "share of samples",
            "all",
            _PINNED["normalize_answer"].source,
            "PR #21 normalized exact match on discrete items; failed samples count as wrong",
        ),
        MetricSpec(
            "token_f1_discrete",
            "proportion",
            "higher",
            "F1 (0-1)",
            "all",
            _PINNED["token_f1"].source,
            "PR #21 token F1 on discrete items; failed samples score 0",
        ),
        MetricSpec(
            "tolerance_accuracy_numeric",
            "proportion",
            "higher",
            "share of samples",
            "all",
            "fallback:declared_tolerance",
            "fallback: numeric answers within max(abs_tol, rel_tol*|value|) of the reference "
            "after unit conversion; unparsed answers count as wrong",
        ),
        MetricSpec(
            "numeric_mae",
            "continuous",
            "lower",
            "reference unit",
            "valid",
            "fallback:numeric_mae",
            "fallback: mean absolute error of parsed numeric answers (pooled only when every "
            "numeric item shares one unit)",
        ),
        MetricSpec(
            "numeric_parse_failure_rate",
            "proportion",
            "lower",
            "share of samples",
            "all",
            "fallback:number_parser",
            f"fallback: numeric samples with no number matching {NUMBER_PATTERN}",
        ),
        _failure_spec(),
    )

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Refuse malformed references and answers that normalize to nothing."""
        try:
            reference = _scits_reference(item.reference)
        except ScoringError as exc:
            return f"{item.example_id}: {exc}"
        if reference.kind == "discrete" and not scorers.normalize_answer(reference.answer):
            return f"{item.example_id}: the reference answer normalizes to nothing"
        return None

    def context(
        self,
        items: Sequence[ExpectedItem],
        records: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
    ) -> dict[str, Any]:
        """Collect the numeric units."""
        units = {
            reference.unit
            for reference in (_scits_reference(item.reference) for item in items)
            if reference.kind == "numeric"
        }
        return {"units": sorted(units)}

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Score discrete samples with the PR #21 scorers and numeric ones by tolerance."""
        reference = _scits_reference(item.reference)
        family = item.family
        stats, extra = _Stats(), _Stats()
        valid = True
        for record in samples:
            answer = _text(record)
            stats["attempts"] += 1
            stats["failed"] += record.failed
            extra[f"family:{family}:attempts"] += 1
            if reference.kind == "discrete":
                correct = float(
                    scorers.normalize_answer(answer) == scorers.normalize_answer(reference.answer)
                )
                stats["discrete_attempts"] += 1
                stats["discrete_correct"] += correct
                stats["discrete_f1"] += scorers.token_f1(answer, reference.answer)
            else:
                stats["numeric_attempts"] += 1
                value = parse_number(answer, reference.units) if answer else None
                if value is None:
                    stats["numeric_unparsed"] += 1
                    valid = False
                    correct = 0.0
                else:
                    error = abs(value - reference.value)
                    correct = float(error <= reference.tolerance())
                    stats["numeric_parsed"] += 1
                    stats["numeric_abs_error"] += error
                    extra[f"family:{family}:parsed"] += 1
                    extra[f"family:{family}:abs_error"] += error
            stats["correct"] += correct
            extra[f"family:{family}:correct"] += correct
        return ItemRow(item.example_id, item.group_id, valid, stats, extra)

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Typed accuracy over all samples; MAE over parsed numeric samples."""
        get = totals.get
        return {
            "accuracy": _ratio(get("correct", 0.0), get("attempts", 0.0)),
            "exact_match_discrete": _ratio(
                get("discrete_correct", 0.0), get("discrete_attempts", 0.0)
            ),
            "token_f1_discrete": _ratio(get("discrete_f1", 0.0), get("discrete_attempts", 0.0)),
            "tolerance_accuracy_numeric": _ratio(
                get("correct", 0.0) - get("discrete_correct", 0.0), get("numeric_attempts", 0.0)
            ),
            "numeric_mae": (
                _ratio(get("numeric_abs_error", 0.0), get("numeric_parsed", 0.0))
                if len(context["units"]) == 1
                else None
            ),
            "numeric_parse_failure_rate": _ratio(
                get("numeric_unparsed", 0.0), get("numeric_attempts", 0.0)
            ),
            "failure_rate": _ratio(get("failed", 0.0), get("attempts", 0.0)),
        }

    def not_applicable(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, str]:
        """Typed metrics apply only to items of that type."""
        out: dict[str, str] = {}
        if not totals.get("discrete_attempts", 0.0):
            for name in ("exact_match_discrete", "token_f1_discrete"):
                out[name] = "no discrete items in this split"
        if not totals.get("numeric_attempts", 0.0):
            for name in ("tolerance_accuracy_numeric", "numeric_mae", "numeric_parse_failure_rate"):
                out[name] = "no numeric items in this split"
        elif len(context["units"]) > 1:
            out["numeric_mae"] = (
                f"numeric units differ ({context['units']}); read the per-family MAE"
            )
        elif not totals.get("numeric_parsed", 0.0):
            out["numeric_mae"] = "no numeric answer parsed"
        return out

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report accuracy and numeric MAE by task family."""
        fields = ("attempts", "correct", "parsed", "abs_error")
        return {
            "family": {
                name: {
                    "attempts": int(v["attempts"]),
                    "accuracy": _ratio(v["correct"], v["attempts"]),
                    "numeric_parsed": int(v["parsed"]),
                    "numeric_mae": _ratio(v["abs_error"], v["parsed"]),
                }
                for name, v in _grouped(totals, "family:", fields).items()
            }
        }


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _matrix(value: Any, what: str) -> list[list[float]]:
    """Read a horizon list (one variate) or a horizon-by-variate list of numbers."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ScoringError(f"{what} must be a nonempty list")
    if all(_number(item) for item in value):
        return [[float(item)] for item in value]
    rows: list[list[float]] = []
    for row in value:
        if (
            not isinstance(row, Sequence)
            or isinstance(row, (str, bytes))
            or not row
            or not all(_number(item) for item in row)
        ):
            raise ScoringError(f"{what} must hold numbers")
        rows.append([float(item) for item in row])
    if len({len(row) for row in rows}) != 1:
        raise ScoringError(f"{what} rows differ in length")
    return rows


def _bool_matrix(value: Any, rows: int, columns: int) -> list[list[bool]]:
    """Read a mask shaped like the target (a flat list for one variate)."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != rows:
        raise ScoringError("forecast mask must match the target shape")
    out: list[list[bool]] = []
    for row in value:
        cells = [row] if isinstance(row, bool) else row
        if (
            not isinstance(cells, Sequence)
            or isinstance(cells, (str, bytes))
            or len(cells) != columns
            or not all(isinstance(cell, bool) for cell in cells)
        ):
            raise ScoringError("forecast mask must match the target shape with booleans")
        out.append(list(cells))
    return out


def _forecast_reference(reference: Any) -> tuple[list[list[float]], list[list[bool]], str | None]:
    if not isinstance(reference, Mapping) or not {"target"} <= set(reference) <= {
        "target",
        "mask",
        "series",
    }:
        raise ScoringError("forecast reference must be {target, mask?, series?}")
    target = _matrix(reference["target"], "forecast target")
    raw_mask = reference.get("mask")
    mask = (
        [[True] * len(row) for row in target]
        if raw_mask is None
        else _bool_matrix(raw_mask, len(target), len(target[0]))
    )
    evaluated = [
        [keep and math.isfinite(value) for keep, value in zip(mask_row, row, strict=True)]
        for mask_row, row in zip(mask, target, strict=True)
    ]
    if not any(any(row) for row in evaluated):
        raise ScoringError("forecast reference has no evaluated cell")
    series = reference.get("series")
    if series is not None and (not isinstance(series, str) or not series):
        raise ScoringError("forecast series must be a nonempty string")
    return target, evaluated, series


_QUANTILE_KEYS: Final = ("q10", "q50", "q90")


def _pinball(quantile: float, error: float) -> float:
    return max(quantile * error, (quantile - 1.0) * error)


class SciTSForecastScorer(TaskScorer):
    """SciTS forecasting: pinball, median errors, interval coverage and width."""

    task = "scits_forecast"
    headline = "pinball"
    metrics = (
        MetricSpec(
            "pinball",
            "continuous",
            "lower",
            "original units",
            "valid",
            _PINNED["pinball_loss"].source,
            "masked mean pinball over quantiles 0.1/0.5/0.9 and evaluated cells (PR #21 "
            "TimeSeriesDecoder.pinball_loss definition), in original units",
        ),
        MetricSpec(
            "median_mae",
            "continuous",
            "lower",
            "original units",
            "valid",
            "fallback:median_mae",
            "fallback: mean |q50 - target| over evaluated cells",
        ),
        MetricSpec(
            "rmse",
            "continuous",
            "lower",
            "original units",
            "valid",
            "fallback:median_rmse",
            "fallback: root mean squared q50 error over evaluated cells",
        ),
        MetricSpec(
            "coverage_10_90",
            "proportion",
            "nominal",
            "share of cells",
            "valid",
            "fallback:interval_coverage",
            "fallback: evaluated cells with q10 <= target <= q90; nominal 0.80",
            NOMINAL_COVERAGE,
        ),
        MetricSpec(
            "interval_width",
            "continuous",
            "lower",
            "original units",
            "valid",
            "fallback:interval_width",
            "fallback: mean q90 - q10 over evaluated cells; read it with coverage",
        ),
        _failure_spec(),
    )

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Refuse references without an evaluated cell."""
        try:
            _forecast_reference(item.reference)
        except ScoringError as exc:
            return f"{item.example_id}: {exc}"
        return None

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Score each sample's three quantile forecasts on the evaluated cells."""
        target, evaluated, series = _forecast_reference(item.reference)
        series_name = series or item.family
        stats, extra = _Stats(), _Stats()
        valid = True
        for record in samples:
            stats["attempts"] += 1
            grids = None if record.failed else self._quantiles(record.output, target, evaluated)
            if grids is None:
                stats["failed"] += 1
                stats["malformed"] += not record.failed
                valid = False
                continue
            low, mid, high = grids
            for h, row in enumerate(target):
                for v, y in enumerate(row):
                    if not evaluated[h][v]:
                        continue
                    lo, med, hi = low[h][v], mid[h][v], high[h][v]
                    values = {
                        "cells": 1.0,
                        "pinball": (
                            _pinball(FORECAST_QUANTILES[0], y - lo)
                            + _pinball(FORECAST_QUANTILES[1], y - med)
                            + _pinball(FORECAST_QUANTILES[2], y - hi)
                        )
                        / 3.0,
                        "abs_error": abs(med - y),
                        "sq_error": (med - y) ** 2,
                        "covered": float(lo <= y <= hi),
                        "width": hi - lo,
                    }
                    for key, value in values.items():
                        stats[key] += value
                        extra[f"horizon:{h + 1}:{key}"] += value
                        extra[f"series:{series_name}:{key}"] += value
                    extra["quantile_crossings"] += not (lo <= med <= hi)
        return ItemRow(item.example_id, item.group_id, valid, stats, extra)

    @staticmethod
    def _quantiles(
        output: Any, target: list[list[float]], evaluated: list[list[bool]]
    ) -> tuple[list[list[float]], ...] | None:
        if not isinstance(output, Mapping) or set(output) != set(_QUANTILE_KEYS):
            return None
        try:
            grids = tuple(_matrix(output[key], key) for key in _QUANTILE_KEYS)
        except ScoringError:
            return None
        shape = (len(target), len(target[0]))
        for grid in grids:
            if (len(grid), len(grid[0])) != shape:
                return None
            for h, row in enumerate(grid):
                if any(evaluated[h][v] and not math.isfinite(value) for v, value in enumerate(row)):
                    return None
        return grids

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Pool every evaluated cell of the valid samples."""
        return _forecast_metrics(totals) | {
            "failure_rate": _ratio(totals.get("failed", 0.0), totals.get("attempts", 0.0))
        }

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report the forecast metrics by horizon and by series."""
        fields = ("cells", "pinball", "abs_error", "sq_error", "covered", "width")

        def table(prefix: str) -> dict[str, Any]:
            groups = _grouped(totals, prefix, fields)
            if prefix == "horizon:":
                groups = dict(sorted(groups.items(), key=lambda item: int(item[0])))
            return {
                name: _forecast_metrics(v) | {"cells": int(v["cells"])}
                for name, v in groups.items()
            }

        return {
            "horizon": table("horizon:"),
            "series": table("series:"),
            "quantile_crossings": int(totals.get("quantile_crossings", 0.0)),
            "malformed_samples": int(totals.get("malformed", 0.0)),
        }


def _forecast_metrics(totals: Totals) -> dict[str, float | None]:
    cells = totals.get("cells", 0.0)
    mean_square = _ratio(totals.get("sq_error", 0.0), cells)
    return {
        "pinball": _ratio(totals.get("pinball", 0.0), cells),
        "median_mae": _ratio(totals.get("abs_error", 0.0), cells),
        "rmse": math.sqrt(mean_square) if mean_square is not None else None,
        "coverage_10_90": _ratio(totals.get("covered", 0.0), cells),
        "interval_width": _ratio(totals.get("width", 0.0), cells),
    }


def _kegg_answer(reference: Any) -> str:
    if isinstance(reference, Mapping) and set(reference) == {"answer"}:
        reference = reference["answer"]
    if not isinstance(reference, str) or not reference.strip():
        raise ScoringError("KEGG reference must be a nonempty answer string")
    return reference


def _additive_prf(totals: Totals, labels: Sequence[str]) -> dict[str, float | None]:
    """PR #21 ``_prf`` from summed counts, over the labels present in ``totals``."""
    per: list[tuple[float, float, float, float]] = []
    count = 0.0
    for label in labels:
        support = totals.get(f"label:{label}:support", 0.0)
        if support <= 0:
            continue
        tp = totals.get(f"label:{label}:tp", 0.0)
        fp = totals.get(f"pred:{label}:fp", 0.0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per.append((precision, recall, f1, support))
        count += support
    if not per:
        return dict.fromkeys(("precision_macro", "recall_macro", "f1_macro", "f1_weighted"))
    return {
        "precision_macro": sum(item[0] for item in per) / len(per),
        "recall_macro": sum(item[1] for item in per) / len(per),
        "f1_macro": sum(item[2] for item in per) / len(per),
        "f1_weighted": sum(item[2] * item[3] for item in per) / count,
    }


class KeggQAScorer(TaskScorer):
    """KEGG QA: the PR #21 extractor, accuracy and label F1, plus parse diagnostics."""

    task = "kegg_qa"
    headline = "accuracy"
    metrics = (
        MetricSpec(
            "accuracy",
            "proportion",
            "higher",
            "share of samples",
            "all",
            _PINNED["kegg_extract_answer"].source,
            "PR #21 KEGG accuracy: extract_answer(completion) == clean_kegg_answer(answer); "
            "failed samples count as wrong",
        ),
        MetricSpec(
            "f1_macro",
            "proportion",
            "higher",
            "F1 (0-1)",
            "all",
            _PINNED["kegg_prf"].source,
            "PR #21 _prf macro F1 over the answer labels present, recomputed in every draw",
        ),
        MetricSpec(
            "f1_weighted",
            "proportion",
            "higher",
            "F1 (0-1)",
            "all",
            _PINNED["kegg_prf"].source,
            "PR #21 _prf support-weighted F1",
        ),
        MetricSpec(
            "precision_macro",
            "proportion",
            "higher",
            "share",
            "all",
            _PINNED["kegg_prf"].source,
            "PR #21 _prf macro precision",
        ),
        MetricSpec(
            "recall_macro",
            "proportion",
            "higher",
            "share",
            "all",
            _PINNED["kegg_prf"].source,
            "PR #21 _prf macro recall",
        ),
        MetricSpec(
            "token_f1",
            "proportion",
            "higher",
            "F1 (0-1)",
            "all",
            "fallback:kegg_token_f1",
            "fallback: PR #21 SciTS token F1 between the extracted and the reference answer",
        ),
        MetricSpec(
            "unparseable_rate",
            "proportion",
            "lower",
            "share of samples",
            "all",
            "fallback:kegg_unparseable",
            "fallback: samples whose final completion has no <answer> tag (the PR #21 "
            "extractor then cleans the whole completion)",
        ),
        MetricSpec(
            "format_rate",
            "proportion",
            "higher",
            "share of samples",
            "all",
            _PINNED["kegg_answer_re"].source,
            "PR #21 format rate: an answer tag in the model's own generation, before any "
            "forced-answer step",
        ),
        MetricSpec(
            "forced_answer_rate",
            "proportion",
            "lower",
            "share of samples",
            "all",
            "fallback:kegg_forced_answers",
            "fallback: samples the generator marked as forced; forcing is part of the PR #21 "
            "generation protocol, not of scoring",
        ),
        _failure_spec(),
    )

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Refuse references that clean to nothing."""
        try:
            answer = _kegg_answer(item.reference)
        except ScoringError as exc:
            return f"{item.example_id}: {exc}"
        if not scorers.clean_kegg_answer(answer):
            return f"{item.example_id}: the reference answer cleans to nothing"
        return None

    def context(
        self,
        items: Sequence[ExpectedItem],
        records: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
    ) -> dict[str, Any]:
        """Collect the cleaned answer labels."""
        labels = {scorers.clean_kegg_answer(_kegg_answer(item.reference)) for item in items}
        return {"labels": sorted(labels)}

    def _judge(
        self, item: ExpectedItem, record: PredictionRecord, scorers: Pr21Scorers
    ) -> tuple[str, str, bool, bool]:
        gold = scorers.clean_kegg_answer(_kegg_answer(item.reference))
        completion = _text(record)
        pred = scorers.extract_answer(completion)
        tagged = bool(completion) and scorers.answer_re.search(completion) is not None
        return gold, pred, (not record.failed) and pred == gold, tagged

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Extract each answer with the PR #21 extractor and count label hits."""
        labels = set(context["labels"])
        stats, extra = _Stats(), _Stats()
        for record in samples:
            gold, pred, correct, tagged = self._judge(item, record, scorers)
            stats["attempts"] += 1
            stats["failed"] += record.failed
            stats["correct"] += correct
            stats["tagged"] += tagged
            stats["natural"] += tagged and not record.forced
            stats["forced"] += record.forced
            stats["token_f1"] += scorers.token_f1(pred, gold)
            stats[f"label:{gold}:support"] += 1
            if correct:
                stats[f"label:{gold}:tp"] += 1
            elif pred in labels:
                stats[f"pred:{pred}:fp"] += 1
            extra[f"family:{item.family}:attempts"] += 1
            extra[f"family:{item.family}:correct"] += correct
        return ItemRow(item.example_id, item.group_id, True, stats, extra)

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Accuracy and label F1 over every sample, failed ones included."""
        attempts = totals.get("attempts", 0.0)
        return {
            "accuracy": _ratio(totals.get("correct", 0.0), attempts),
            **_additive_prf(totals, context["labels"]),
            "token_f1": _ratio(totals.get("token_f1", 0.0), attempts),
            "unparseable_rate": _ratio(attempts - totals.get("tagged", 0.0), attempts),
            "format_rate": _ratio(totals.get("natural", 0.0), attempts),
            "forced_answer_rate": _ratio(totals.get("forced", 0.0), attempts),
            "failure_rate": _ratio(totals.get("failed", 0.0), attempts),
        }

    def cross_check(
        self,
        items: Sequence[ExpectedItem],
        samples: Mapping[str, Sequence[PredictionRecord]],
        scorers: Pr21Scorers,
        metrics: Mapping[str, float | None],
        context: Mapping[str, Any],
    ) -> list[str]:
        """Compare the summed label F1 with the pinned PR #21 ``_prf`` itself."""
        rows = []
        for item in items:
            for record in samples.get(item.example_id, ()):
                gold, pred, correct, _ = self._judge(item, record, scorers)
                rows.append({"answer": gold, "pred": pred, "correct": correct})
        pinned = scorers.prf(rows)
        return [
            f"KEGG {name} {metrics.get(name)} differs from PR #21 _prf {pinned[name]}"
            for name in ("precision_macro", "recall_macro", "f1_macro", "f1_weighted")
            if metrics.get(name) is None or abs(float(metrics[name] or 0.0) - pinned[name]) > 1e-12
        ]

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report accuracy by answer type and by label, with the majority baseline."""
        attempts = totals.get("attempts", 0.0)
        labels = {
            label: {
                "support": int(totals.get(f"label:{label}:support", 0.0)),
                "correct": int(totals.get(f"label:{label}:tp", 0.0)),
            }
            for label in context["labels"]
        }
        largest = max((item["support"] for item in labels.values()), default=0)
        return {
            "family": {
                name: {
                    "attempts": int(v["attempts"]),
                    "accuracy": _ratio(v["correct"], v["attempts"]),
                }
                for name, v in _grouped(totals, "family:", ("attempts", "correct")).items()
            },
            "label": labels,
            "majority_baseline": _ratio(largest, attempts),
        }


def _vector(value: Any) -> list[float] | None:
    if _finite(value):
        return [float(value)]
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and value
        and all(_finite(item) for item in value)
    ):
        return [float(item) for item in value]
    return None


def _pearson(totals: Totals) -> float | None:
    """Pearson r from shifted sums; None below two values or with zero variance."""
    n = totals.get("n", 0.0)
    if n < 2:
        return None
    sx, sy = totals.get("sx", 0.0), totals.get("sy", 0.0)
    sxx, syy = totals.get("sxx", 0.0), totals.get("syy", 0.0)
    var_x, var_y = sxx - sx * sx / n, syy - sy * sy / n
    # Shifted sums lose about 1e-16 of sxx to rounding; a variance below
    # 1e-12 of it is a constant series, which PR #21 reports as undefined.
    if var_x <= 1e-12 * sxx or var_y <= 1e-12 * syy:
        return None
    value = (totals.get("sxy", 0.0) - sx * sy / n) / math.sqrt(var_x * var_y)
    return min(1.0, max(-1.0, value))


class DreamExprScorer(TaskScorer):
    """DREAM expression: Pearson, MSE and RMSE in original units over the whole split."""

    task = "dream_expr"
    headline = "pearson"
    metrics = (
        MetricSpec(
            "pearson",
            "correlation",
            "higher",
            "Pearson r",
            "valid",
            _PINNED["regression_metrics"].source,
            "Pearson r in original units over the whole held-out partition (PR #21 "
            "regression_metrics definition; undefined below two values or with zero variance)",
        ),
        MetricSpec(
            "mse",
            "continuous",
            "lower",
            "original units squared",
            "valid",
            _PINNED["regression_metrics"].source,
            "MSE in original units (PR #21 regression_metrics definition)",
        ),
        MetricSpec(
            "rmse",
            "continuous",
            "lower",
            "original units",
            "valid",
            "fallback:rmse",
            "fallback: square root of the PR #21 MSE",
        ),
        _failure_spec(),
    )

    def reference_problem(self, item: ExpectedItem, scorers: Pr21Scorers) -> str | None:
        """Refuse references that are not finite numbers."""
        if _vector(item.reference) is None:
            return f"{item.example_id}: DREAM reference must be finite numbers"
        return None

    def context(
        self,
        items: Sequence[ExpectedItem],
        records: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
    ) -> dict[str, Any]:
        """Shift every value by the mean reference value (exact for these metrics)."""
        values = [value for item in items for value in _vector(item.reference) or []]
        return {"shift": math.fsum(values) / len(values) if values else 0.0}

    def row(
        self,
        item: ExpectedItem,
        samples: Sequence[PredictionRecord],
        scorers: Pr21Scorers,
        context: Mapping[str, Any],
    ) -> ItemRow:
        """Accumulate shifted sums for Pearson and squared errors for MSE."""
        targets = _vector(item.reference) or []
        shift = context["shift"]
        stats = _Stats()
        valid = True
        for record in samples:
            stats["attempts"] += 1
            values = None if record.failed else _vector(record.output)
            if values is None or len(values) != len(targets):
                stats["failed"] += 1
                stats["malformed"] += not record.failed
                valid = False
                continue
            for x, y in zip(values, targets, strict=True):
                dx, dy = x - shift, y - shift
                stats["n"] += 1
                stats["sx"] += dx
                stats["sy"] += dy
                stats["sxx"] += dx * dx
                stats["syy"] += dy * dy
                stats["sxy"] += dx * dy
                stats["sq_error"] += (x - y) ** 2
        return ItemRow(item.example_id, item.group_id, valid, stats, {})

    def finalize(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, float | None]:
        """Pearson and MSE over every valid value."""
        mse = _ratio(totals.get("sq_error", 0.0), totals.get("n", 0.0))
        return {
            "pearson": _pearson(totals),
            "mse": mse,
            "rmse": math.sqrt(mse) if mse is not None else None,
            "failure_rate": _ratio(totals.get("failed", 0.0), totals.get("attempts", 0.0)),
        }

    def breakdown(self, totals: Totals, context: Mapping[str, Any]) -> dict[str, Any]:
        """Report the valid value count and malformed samples."""
        return {
            "values": int(totals.get("n", 0.0)),
            "malformed_samples": int(totals.get("malformed", 0.0)),
        }


TASK_SCORERS: Final[Mapping[str, TaskScorer]] = types.MappingProxyType(
    {
        scorer.task: scorer
        for scorer in (
            AlmCoreScorer(),
            AlmEditScorer(),
            SciTSQAScorer(),
            SciTSForecastScorer(),
            KeggQAScorer(),
            DreamExprScorer(),
        )
    }
)


def task_scorer(task: str) -> TaskScorer:
    """Return the scorer of a scientific task."""
    try:
        return TASK_SCORERS[task]
    except KeyError:
        raise ScoringError(f"no scorer for task {task!r}") from None


@dataclass(frozen=True)
class CellScore:
    """One (task, split, arm, seed) cell: coverage, metrics and their support."""

    task: str
    split: str
    arm: str
    seed: int
    status: str
    reasons: tuple[str, ...]
    coverage: Coverage
    metrics: Mapping[str, float | None]
    unavailable: Mapping[str, str]
    not_applicable: Mapping[str, str]
    support: Mapping[str, Any]
    breakdown: Mapping[str, Any]
    diagnostics: Mapping[str, Any]
    items_sha256: str
    rows: tuple[ItemRow, ...] = field(default=(), repr=False, compare=False)
    context: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def headline(self) -> str:
        """Return the task's headline metric name."""
        return task_scorer(self.task).headline

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready record (rows stay out)."""
        return {
            "schema": SCORING_SCHEMA,
            "task": self.task,
            "split": self.split,
            "arm": self.arm,
            "seed": self.seed,
            "status": self.status,
            "reasons": list(self.reasons),
            "coverage": self.coverage.record(),
            "headline": self.headline,
            "metrics": dict(self.metrics),
            "unavailable": dict(self.unavailable),
            "not_applicable": dict(self.not_applicable),
            "support": dict(self.support),
            "breakdown": dict(self.breakdown),
            "diagnostics": dict(self.diagnostics),
            "items_sha256": self.items_sha256,
        }


def _json_default(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, set, frozenset)):
        return sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
    return repr(value)


def items_digest(items: Sequence[ExpectedItem]) -> str:
    """Return the sha256 of the expected examples, references included."""
    rows = sorted(
        (
            [item.task, item.split, item.example_id, item.group_id, item.family, item.samples]
            + [item.reference]
            for item in items
        ),
        key=lambda row: repr(row[2]),
    )
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sum(rows: Iterable[Mapping[str, float]]) -> dict[str, float]:
    totals: dict[str, float] = collections.defaultdict(float)
    for row in rows:
        for key, value in row.items():
            totals[key] += value
    return dict(totals)


def _diagnostics(records: Sequence[PredictionRecord]) -> dict[str, Any]:
    tokens = [
        record.output_tokens
        for record in records
        if isinstance(record.output_tokens, int) and not isinstance(record.output_tokens, bool)
    ]
    truncated = [record.truncated for record in records if isinstance(record.truncated, bool)]
    return {
        "output_tokens": {
            "reported": len(tokens),
            "unreported": len(records) - len(tokens),
            "mean": statistics.fmean(tokens) if tokens else None,
            "max": max(tokens) if tokens else None,
        },
        "truncation": {
            "reported": len(truncated),
            "truncated": sum(truncated),
            "rate": _ratio(sum(truncated), len(truncated)),
        },
        "judges": sorted({str(record.judge) for record in records if record.judge is not None}),
    }


def score_cell(
    task: str,
    items: Sequence[ExpectedItem],
    records: Iterable[PredictionRecord],
    *,
    split: str,
    arm: str,
    seed: int,
    scorers: Pr21Scorers | None = None,
) -> CellScore:
    """Score one cell with the one implementation every arm shares.

    Metrics exist only when coverage passes; a malformed reference or a
    failed cross-check against the pinned PR #21 code makes the cell FAIL,
    and an unavailable metric makes it BLOCKED.
    """
    scorer = task_scorer(task)
    rows_in = list(records)
    items = list(items)
    coverage = check_coverage(items, rows_in, task=task, split=split, arm=arm, seed=seed)
    fns = scorers if scorers is not None else pr21_scorers()
    reasons = list(coverage.reasons)
    reference_problems = [
        problem for item in items if (problem := scorer.reference_problem(item, fns)) is not None
    ]
    reasons.extend(reference_problems)
    context: dict[str, Any] = {}
    if coverage.status == PASS and not reference_problems:
        context = scorer.context(items, rows_in, fns)
        reasons.extend(scorer.problems(rows_in, context))

    def blocked_cell(status: str) -> CellScore:
        return CellScore(
            task=task,
            split=split,
            arm=arm,
            seed=seed,
            status=status,
            reasons=tuple(reasons),
            coverage=coverage,
            metrics={},
            unavailable={},
            not_applicable={},
            support={"examples": len(items), "samples": len(rows_in)},
            breakdown={},
            diagnostics=_diagnostics(rows_in),
            items_sha256=items_digest(items),
        )

    if coverage.status == BLOCKED and not reference_problems:
        return blocked_cell(BLOCKED)
    if reasons:
        return blocked_cell(FAIL)
    by_id: dict[str, list[PredictionRecord]] = collections.defaultdict(list)
    for record in rows_in:
        by_id[record.example_id].append(record)
    for samples in by_id.values():
        samples.sort(key=lambda record: record.sample_index)
    ordered = sorted(items, key=lambda item: item.example_id)
    rows = tuple(scorer.row(item, by_id[item.example_id], fns, context) for item in ordered)
    totals = _sum(row.stats for row in rows)
    metrics = scorer.finalize(totals, context)
    unavailable = scorer.unavailable(context)
    for name in unavailable:
        metrics[name] = None
    not_applicable = {
        name: reason
        for name, reason in scorer.not_applicable(totals, context).items()
        if name not in unavailable
    }
    for name in not_applicable:
        metrics[name] = None
    problems = scorer.cross_check(ordered, by_id, fns, metrics, context)
    status = FAIL if problems else BLOCKED if unavailable else PASS
    attempts = totals.get("attempts", 0.0)
    support = {
        "examples": len(items),
        "samples": len(rows_in),
        "valid_examples": sum(row.valid for row in rows),
        "valid_samples": int(attempts - totals.get("failed", 0.0)),
        "failed_samples": int(totals.get("failed", 0.0)),
        "outcomes": dict(sorted(collections.Counter(r.effective_outcome for r in rows_in).items())),
    }
    return CellScore(
        task=task,
        split=split,
        arm=arm,
        seed=seed,
        status=status,
        reasons=tuple(problems)
        + tuple(f"{name} unavailable: {why}" for name, why in sorted(unavailable.items())),
        coverage=coverage,
        metrics=metrics,
        unavailable=unavailable,
        not_applicable=not_applicable,
        support=support,
        breakdown=scorer.breakdown(
            _sum([*(r.stats for r in rows), *(r.breakdown for r in rows)]), context
        ),
        diagnostics=_diagnostics(rows_in),
        items_sha256=items_digest(items),
        rows=rows,
        context=context,
    )


def bootstrap_stream_seed(task: str, split: str, seed: int = BOOTSTRAP_SEED) -> int:
    """Return the bootstrap stream seed: it depends on the task and split only.

    Arms and training seeds never enter it, so every arm of a task and split
    is resampled with the same draws.
    """
    digest = hashlib.sha256(f"{SCORING_SCHEMA}|{seed}|{task}|{split}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def bootstrap_multiplicities(
    clusters: int, draws: int, *, task: str, split: str, seed: int = BOOTSTRAP_SEED
) -> Iterable[list[int]]:
    """Yield, per draw, how often each sorted source group is resampled."""
    rng = random.Random(bootstrap_stream_seed(task, split, seed))
    population = range(clusters)
    for _ in range(draws):
        counts = [0] * clusters
        for index in rng.choices(population, k=clusters):
            counts[index] += 1
        yield counts


def percentile(values: Sequence[float], quantile: float) -> float:
    """Return a percentile of ``values`` with linear interpolation between order statistics."""
    if not values or not 0.0 <= quantile <= 1.0:
        raise ScoringError("percentile needs values and a quantile in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class MetricContrast:
    """Candidate minus reference for one metric, in original units."""

    spec: MetricSpec
    support: str
    candidate: float | None
    reference: float | None
    delta: float | None
    ci: tuple[float, float] | None
    ci_reason: str | None
    common_examples: int | None

    @property
    def metric(self) -> str:
        """Return the metric name."""
        return self.spec.name

    @property
    def delta_pp(self) -> float | None:
        """Return the delta in percentage points for proportions."""
        if self.spec.kind != "proportion" or self.delta is None:
            return None
        return 100.0 * self.delta

    @property
    def ci_pp(self) -> tuple[float, float] | None:
        """Return the interval in percentage points for proportions."""
        if self.spec.kind != "proportion" or self.ci is None:
            return None
        return (100.0 * self.ci[0], 100.0 * self.ci[1])

    @property
    def favours(self) -> str | None:
        """Name the arm the interval favours, ``inconclusive``, or None."""
        if self.ci is None or self.spec.direction == "nominal":
            return None
        low, high = self.ci
        better_high = self.spec.direction == "higher"
        if low > 0:
            return "candidate" if better_high else "reference"
        if high < 0:
            return "reference" if better_high else "candidate"
        return "inconclusive"

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready record."""
        return {
            "metric": self.metric,
            "kind": self.spec.kind,
            "direction": self.spec.direction,
            "arrow": self.spec.arrow,
            "unit": self.spec.unit,
            "source": self.spec.source,
            "support": self.support,
            "candidate": self.candidate,
            "reference": self.reference,
            "delta": self.delta,
            "delta_pp": self.delta_pp,
            "ci": list(self.ci) if self.ci is not None else None,
            "ci_pp": list(self.ci_pp) if self.ci_pp is not None else None,
            "ci_reason": self.ci_reason,
            "common_examples": self.common_examples,
            "favours": self.favours,
        }


@dataclass(frozen=True)
class ContrastScore:
    """A paired comparison of a candidate cell with the reference cell of the same seed."""

    task: str
    split: str
    seed: int
    candidate_arm: str
    reference_arm: str
    status: str
    reasons: tuple[str, ...]
    metrics: tuple[MetricContrast, ...]
    clusters: int
    draws: int
    bootstrap_seed: int
    confidence: float
    common_support: Mapping[str, int]

    def metric(self, name: str) -> MetricContrast:
        """Return the contrast of metric ``name``."""
        for item in self.metrics:
            if item.metric == name:
                return item
        raise ScoringError(f"contrast has no metric {name!r}")

    def record(self) -> dict[str, Any]:
        """Return a JSON-ready record."""
        return {
            "schema": SCORING_SCHEMA,
            "task": self.task,
            "split": self.split,
            "seed": self.seed,
            "candidate_arm": self.candidate_arm,
            "reference_arm": self.reference_arm,
            "status": self.status,
            "reasons": list(self.reasons),
            "headline": task_scorer(self.task).headline,
            "metrics": [item.record() for item in self.metrics],
            "clusters": self.clusters,
            "draws": self.draws,
            "bootstrap_seed": self.bootstrap_seed,
            "confidence": self.confidence,
            "interval": "paired cluster bootstrap percentile interval",
            "common_support": dict(self.common_support),
        }


def _cluster_matrix(
    rows: Sequence[ItemRow],
    groups: Sequence[str],
    keys: Sequence[str],
    keep: Callable[[ItemRow], bool],
) -> list[list[float]]:
    index = {group: position for position, group in enumerate(groups)}
    column = {key: position for position, key in enumerate(keys)}
    matrix = [[0.0] * len(keys) for _ in groups]
    for row in rows:
        if keep(row):
            target = matrix[index[row.group_id]]
            for key, value in row.stats.items():
                target[column[key]] += value
    return matrix


def _pair_problems(candidate: CellScore, reference: CellScore) -> tuple[str, list[str]]:
    reasons = [f"{cell.arm}: {why}" for cell in (candidate, reference) for why in cell.reasons]
    if FAIL in (candidate.status, reference.status):
        return FAIL, reasons
    if candidate.coverage.status != PASS or reference.coverage.status != PASS:
        return BLOCKED, reasons
    if candidate.items_sha256 != reference.items_sha256:
        return FAIL, [*reasons, "the arms were scored against different expected examples"]
    judges = [set(cell.diagnostics.get("judges", ())) for cell in (candidate, reference)]
    if all(judges) and judges[0] != judges[1]:
        return FAIL, [
            *reasons,
            f"the arms were judged by different judges {sorted(judges[0] | judges[1])}",
        ]
    if BLOCKED in (candidate.status, reference.status):
        return BLOCKED, reasons
    return PASS, reasons


def paired_contrast(
    candidate: CellScore,
    reference: CellScore,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> ContrastScore:
    """Compare candidate and reference cells of one task, split and seed.

    Categorical metrics use every example; continuous metrics use the
    examples valid in both arms. Each draw resamples the source groups with
    the shared stream of ``bootstrap_stream_seed`` and recomputes every
    metric from the resampled sums.
    """
    if (candidate.task, candidate.split, candidate.seed) != (
        reference.task,
        reference.split,
        reference.seed,
    ):
        raise ScoringError("a contrast pairs cells of the same task, split and seed")
    if draws < 1 or not 0.0 < confidence < 1.0:
        raise ScoringError("a contrast needs at least one draw and a confidence in (0, 1)")
    scorer = task_scorer(candidate.task)
    status, reasons = _pair_problems(candidate, reference)

    def result(
        metrics: tuple[MetricContrast, ...], clusters: int, common: Mapping[str, int]
    ) -> ContrastScore:
        return ContrastScore(
            task=candidate.task,
            split=candidate.split,
            seed=candidate.seed,
            candidate_arm=candidate.arm,
            reference_arm=reference.arm,
            status=status,
            reasons=tuple(reasons),
            metrics=metrics,
            clusters=clusters,
            draws=draws,
            bootstrap_seed=seed,
            confidence=confidence,
            common_support=common,
        )

    if status == FAIL or not candidate.rows or not reference.rows:
        return result((), 0, {})
    valid_both = {row.example_id for row in candidate.rows if row.valid} & {
        row.example_id for row in reference.rows if row.valid
    }
    common = {
        "examples": len(candidate.rows),
        f"valid_{candidate.arm}": sum(row.valid for row in candidate.rows),
        f"valid_{reference.arm}": sum(row.valid for row in reference.rows),
        "valid_both": len(valid_both),
    }
    groups = sorted({row.group_id for row in candidate.rows})
    keys = sorted(
        {key for cell in (candidate, reference) for row in cell.rows for key in row.stats}
    )
    cells = {"candidate": candidate, "reference": reference}
    tables = {
        (role, support): _cluster_matrix(
            cell.rows,
            groups,
            keys,
            (lambda row: True) if support == "all" else (lambda row: row.example_id in valid_both),
        )
        for role, cell in cells.items()
        for support in ("all", "common")
    }

    def values(cell: CellScore, totals: Mapping[str, float]) -> dict[str, float | None]:
        out = scorer.finalize(totals, cell.context)
        for name in (*cell.unavailable, *cell.not_applicable):
            out[name] = None
        return out

    def point(role: str, support: str) -> dict[str, float | None]:
        matrix = tables[(role, support)]
        totals = {key: math.fsum(row[i] for row in matrix) for i, key in enumerate(keys)}
        return values(cells[role], totals)

    points = {
        (role, support): point(role, support) for role in cells for support in ("all", "common")
    }
    samples = _bootstrap(cells, groups, keys, tables, values, draws, seed)
    alpha = 1.0 - confidence
    contrasts = []
    for spec in scorer.metrics:
        support = "all" if spec.support == "all" else "common"
        cand = points[("candidate", support)][spec.name]
        ref_value = points[("reference", support)][spec.name]
        delta = cand - ref_value if cand is not None and ref_value is not None else None
        draws_for = samples[spec.name]
        missing = sum(value is None for value in draws_for)
        ci: tuple[float, float] | None = None
        why: str | None = None
        blocked = candidate.unavailable.get(spec.name) or reference.unavailable.get(spec.name)
        absent = candidate.not_applicable.get(spec.name) or reference.not_applicable.get(spec.name)
        if blocked:
            why = f"unavailable: {blocked}"
        elif absent:
            why = f"not applicable: {absent}"
        elif delta is None:
            why = "undefined on this support"
        elif len(groups) < 2:
            why = "fewer than two source groups: no example-level interval"
        elif missing:
            why = f"undefined in {missing} of {draws} draws"
        else:
            defined = [value for value in draws_for if value is not None]
            ci = (percentile(defined, alpha / 2.0), percentile(defined, 1.0 - alpha / 2.0))
        contrasts.append(
            MetricContrast(
                spec=spec,
                support=support,
                candidate=cand,
                reference=ref_value,
                delta=delta,
                ci=ci,
                ci_reason=why,
                common_examples=len(valid_both) if support == "common" else None,
            )
        )
    return result(tuple(contrasts), len(groups), common)


def _bootstrap(
    cells: Mapping[str, CellScore],
    groups: Sequence[str],
    keys: Sequence[str],
    tables: Mapping[tuple[str, str], list[list[float]]],
    values: Callable[[CellScore, Mapping[str, float]], dict[str, float | None]],
    draws: int,
    seed: int,
) -> dict[str, list[float | None]]:
    import numpy as np

    first = cells["candidate"]
    scorer = task_scorer(first.task)
    arrays = {name: np.asarray(table, dtype=np.float64) for name, table in tables.items()}
    out: dict[str, list[float | None]] = {spec.name: [] for spec in scorer.metrics}
    stream = bootstrap_multiplicities(
        len(groups), draws, task=first.task, split=first.split, seed=seed
    )
    for counts in stream:
        weights = np.asarray(counts, dtype=np.float64)
        drawn = {
            (role, support): values(
                cell, dict(zip(keys, (weights @ arrays[(role, support)]).tolist(), strict=True))
            )
            for role, cell in cells.items()
            for support in ("all", "common")
        }
        for spec in scorer.metrics:
            support = "all" if spec.support == "all" else "common"
            cand = drawn[("candidate", support)][spec.name]
            ref_value = drawn[("reference", support)][spec.name]
            out[spec.name].append(
                cand - ref_value if cand is not None and ref_value is not None else None
            )
    return out


def seed_spread(contrasts: Sequence[ContrastScore], metric: str) -> dict[str, Any]:
    """Summarize one metric's paired deltas across training seeds.

    The bootstrap interval of each contrast covers example sampling only; this
    is the separate across-seed spread. One seed yields no spread at all.
    """
    pairs = {(item.task, item.split, item.candidate_arm, item.reference_arm) for item in contrasts}
    if len(pairs) != 1:
        raise ScoringError("seed spread needs contrasts of one task, split and arm pair")
    seeds = [item.seed for item in contrasts]
    if len(set(seeds)) != len(seeds):
        raise ScoringError("seed spread got a seed twice")
    deltas = {
        item.seed: item.metric(metric).delta
        for item in sorted(contrasts, key=lambda contrast: contrast.seed)
        if item.status == PASS
    }
    defined = [value for value in deltas.values() if value is not None]
    count = len(defined)
    return {
        "metric": metric,
        "seeds": sorted(seeds),
        "n_seeds": count,
        "deltas": {str(key): value for key, value in deltas.items()},
        "mean": statistics.fmean(defined) if defined else None,
        "sd": statistics.stdev(defined) if count >= 2 else None,
        "min": min(defined) if defined else None,
        "max": max(defined) if defined else None,
        "note": (
            "one training run per arm: intervals cover example sampling only, not seed variation"
            if count < 2
            else f"sample standard deviation of the paired deltas over {count} seeds"
        ),
    }


def scoring_definition(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return the versioned scoring definition, after verifying every PR #21 pin."""
    pinned_segments(root)
    return {
        "schema": SCORING_SCHEMA,
        "record_key": ["task", "split", "example_id", "arm", "seed", "sample_index"],
        "outcomes": list(OUTCOMES),
        "failed_outcomes": list(FAILED_OUTCOMES),
        "pinned": [item.record() for item in PINNED_SOURCES],
        "tasks": {
            task: {
                "headline": scorer.headline,
                "metrics": [spec.record() for spec in scorer.metrics],
            }
            for task, scorer in TASK_SCORERS.items()
        },
        "number_pattern": NUMBER_PATTERN,
        "forecast_quantiles": list(FORECAST_QUANTILES),
        "nominal_coverage": NOMINAL_COVERAGE,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
            "clusters": "independent source groups (ExpectedItem.group_id), sorted",
            "stream": "random.Random(sha256(schema|seed|task|split)); shared by every arm and seed",
            "interval": "percentile with linear interpolation; none if any draw is undefined",
        },
        "rules": [
            "scoring starts only when the expected keys are covered exactly",
            "failed samples stay in every categorical denominator",
            "continuous metrics use valid samples; contrasts use the common support",
            "one implementation scores every arm; the same draws resample every arm",
        ],
    }


def scoring_definition_sha256(root: str | os.PathLike[str] | None = None) -> str:
    """Return the sha256 of the canonical scoring definition."""
    text = json.dumps(scoring_definition(root), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
