"""Per-task split resolvers for the locked split manifest.

Each resolver reads one PR #21 source's release files under its data root and
returns a :class:`TaskResolution`: the task's partitions, one
:class:`~src.data.split_manifest.SplitRecord` per example, exclusions, source
revisions and training-only statistic checks. Resolvers follow three rules:

* a split comes from the release's own split labels or split files, never from
  a directory's existence and never from a training iterator;
* a missing input is an explicit BLOCKED partition with a reason, never an
  empty split;
* upstream overlaps are recorded as they are (the builder reports them), never
  silently fixed.

Data roots follow ``src/conf/data/omnimodal_mixture.yaml``: see :data:`ROOT_ENV`
and :data:`CACHE_ENV`. Everything here is standard library only (the ALM
Edit resolver also calls ``src.data.alm_splits.structure_fingerprint``, which
is too), except that the KEGG and Tulu 3 resolvers import ``pyarrow`` lazily
to read Arrow and Parquet files; without it their partitions are BLOCKED.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import tarfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.split_manifest import (
    SCORED_TASKS,
    SOURCES,
    Blocker,
    Correction,
    Exclusion,
    Partition,
    SourceRevision,
    SplitManifest,
    SplitManifestError,
    SplitRecord,
    StatisticCheck,
    TaskEntry,
    ValidationPolicy,
    assert_training_only,
    compare_statistics,
    content_digest,
    make_example_id,
    make_fingerprint,
    make_group_id,
)

__all__ = [
    "ALM_EDIT_BUCKETS",
    "ALM_EDIT_INPUT_BUCKETS",
    "CACHE_ENV",
    "DATA_ROOT_ENV",
    "DREAM_FILES",
    "EXPECTED_SPLITS",
    "FitStatistic",
    "KEGG_COLUMNS",
    "KEGG_SPLIT_DIRS",
    "ORB_CHECKPOINT_SHA256",
    "PINNED_STATISTICS",
    "RESOLVERS",
    "ROOT_ENV",
    "ResolveContext",
    "Resolver",
    "TULU3_EVAL_FRACTION",
    "UNRESOLVED_SPLIT",
    "TaskResolution",
    "blocked_resolution",
    "check_fit",
    "edit_target_valid",
    "resolve_alm_core",
    "resolve_alm_edit",
    "resolve_dream_expr",
    "resolve_kegg_qa",
    "resolve_scits_forecast",
    "resolve_scits_qa",
    "resolve_text_lm",
    "scits_stream_shards",
]

# Task -> (environment variable, sub-directory) as in PR #21's
# ``src/conf/data/omnimodal_mixture.yaml``.
ROOT_ENV: Mapping[str, tuple[str, str | None]] = {
    "alm_core": ("PRISM_ALM_ROOT", "understanding"),
    "alm_edit": ("PRISM_ALM_ROOT", "generation"),
    "scits_qa": ("PRISM_SCITS_ROOT", "text"),
    "scits_forecast": ("PRISM_SCITS_ROOT", "numerical"),
    "kegg_qa": ("PRISM_KEGG_ROOT", None),
    "dream_expr": ("PRISM_DREAM_ROOT", None),
    "text_lm": ("PRISM_TULU3_ROOT", None),
}
# Precomputed OrbV3 crystal caches paired with the ALM tasks.
CACHE_ENV: Mapping[str, tuple[str, str | None]] = {
    "alm_core": ("PRISM_ALM_ORB_CACHE", "understanding"),
    "alm_edit": ("PRISM_ALM_ORB_CACHE", "generation"),
}
# ``src/data/datasets_config.json`` resolves streamed sources (the KEGG
# ``dna_bioreason`` stream among them) under this root.
DATA_ROOT_ENV = "PRISM_DATA_ROOT"

# Task -> (prompt_version, preprocessing) recorded on every record: the PR #21
# loader that renders the example and the preprocessing applied before it.
_RENDERING: Mapping[str, tuple[str, str]] = {
    "dream_expr": ("pr21-dream-expression", "target-standardized-pinned"),
    "kegg_qa": ("pr21-kegg-bioreason-sft", "clean-kegg-answer"),
    "scits_qa": ("pr21-scits-qa", "none"),
    "scits_forecast": ("pr21-scits-forecast", "none"),
    "text_lm": ("pr21-tulu3-sft", "assistant-only-labels"),
}

# Train-split statistics PR #21 pins: DREAM expression targets are standardized
# with ``model.dna_expression.target_mean`` / ``target_std`` from
# ``src/conf/model/prism_olmo_1b_omnimodal.yaml``.
PINNED_STATISTICS: Mapping[str, Mapping[str, Mapping[str, float]]] = {
    "dream_expr": {"target_standardization": {"target_mean": 11.146762, "target_std": 2.370940}},
}


@dataclass(frozen=True, slots=True)
class ResolveContext:
    """Inputs handed to one resolver.

    Attributes:
        task: Source key (one of :data:`~src.data.split_manifest.SOURCES`).
        release: PR #21 release label recorded in the manifest.
        root: The task's data root, or ``None`` when it is not configured.
        cache_root: The task's precomputed cache root, if the task has one.
        data_root: ``PRISM_DATA_ROOT``, for sources whose training stream
            resolves its files from ``datasets_config.json``.
    """

    task: str
    release: str
    root: Path | None
    cache_root: Path | None = None
    data_root: Path | None = None


@dataclass(frozen=True, slots=True)
class FitStatistic:
    """A fitted preprocessing statistic refitted on training rows, not yet checked.

    ``fit_ids`` are the example IDs the refit used, ``refit`` the refitted
    values and ``pinned`` the values PR #21 pins (``None`` when it pins none).
    :func:`check_fit` turns it into a
    :class:`~src.data.split_manifest.StatisticCheck` once the split records
    exist, so the training-only check runs against the manifest itself.
    """

    task: str
    name: str
    fit_ids: tuple[str, ...]
    refit: Mapping[str, float] = field(default_factory=dict)
    pinned: Mapping[str, float] | None = None


@dataclass(frozen=True, slots=True)
class TaskResolution:
    """Everything one resolver contributes to the manifest.

    ``statistics`` holds checks that are already decided (for example a
    BLOCKED check whose training split is missing); ``fits`` holds refits the
    builder checks with :func:`check_fit` after assembling the records.
    ``notes`` are public, path-free remarks the builder prints in its summary.
    """

    entry: TaskEntry
    records: tuple[SplitRecord, ...] = ()
    exclusions: tuple[Exclusion, ...] = ()
    corrections: tuple[Correction, ...] = ()
    sources: tuple[SourceRevision, ...] = ()
    statistics: tuple[StatisticCheck, ...] = ()
    fits: tuple[FitStatistic, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entry, TaskEntry):
            raise SplitManifestError("a resolution needs a TaskEntry")
        task = self.entry.task
        for name in ("records", "exclusions", "statistics", "fits"):
            for item in getattr(self, name):
                if item.task != task:
                    raise SplitManifestError(
                        f"{task} resolution holds a {name} entry for {item.task}"
                    )
        if any(not isinstance(note, str) or not note.isprintable() for note in self.notes):
            raise SplitManifestError(f"{task} resolution notes must be printable text")


Resolver = Callable[[ResolveContext], TaskResolution]


UNRESOLVED_SPLIT = "unresolved"


def check_fit(
    manifest: SplitManifest, fit: FitStatistic, *, rtol: float = 1e-5, atol: float = 1e-6
) -> StatisticCheck:
    """Check one refit against the manifest's training rows and PR #21's pinned values.

    Raises :class:`~src.data.split_manifest.SplitLeakError` when a fit row is
    not a training row of the task: that is a resolver bug, not a data
    finding. A refit with nothing pinned is recorded as ``blocked``.
    """
    digest = assert_training_only(manifest, fit.task, fit.fit_ids)
    count = len(set(fit.fit_ids))
    if fit.pinned is None:
        return StatisticCheck(fit.task, fit.name, "blocked", "no_pinned_values", count, digest)
    problems = compare_statistics(fit.pinned, fit.refit, rtol=rtol, atol=atol)
    errors = [
        abs(float(fit.refit[k]) - float(fit.pinned[k])) for k in set(fit.pinned) & set(fit.refit)
    ]
    worst = max(errors, default=None)
    if worst is not None and not math.isfinite(worst):
        worst = None
    status, code = (
        ("fail", "pinned_value_mismatch") if problems else ("pass", "pinned_values_match")
    )
    return StatisticCheck(fit.task, fit.name, status, code, count, digest, worst)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _revision(file_digests: Iterable[tuple[str, str]]) -> str:
    """Return a source revision label pinning release files by name and SHA-256."""
    return "sha256:" + content_digest(sorted(file_digests))


def _missing_root(task: str, root: Path | None, env: str) -> TaskResolution | None:
    if root is not None and root.is_dir():
        return None
    return blocked_resolution(
        task,
        "data_root_missing",
        f"{env} is configured but names no directory",
        EXPECTED_SPLITS.get(task),
    )


def blocked_resolution(
    task: str, code: str, detail: str, splits: Mapping[str, str] | None = None
) -> TaskResolution:
    """Return a resolution whose partitions are all BLOCKED for one reason.

    Scored tasks get BLOCKED ``train`` and ``final_eval`` partitions; the
    training-only Tulu 3 source gets a BLOCKED ``train`` partition. ``splits``
    maps a role to its expected official split name; a role without one is
    labelled :data:`UNRESOLVED_SPLIT`.
    """
    if task not in SOURCES:
        raise SplitManifestError(f"unknown task {task!r}")
    blocker = Blocker(code, detail)
    names = dict(splits or {})
    roles = ("train", "final_eval") if task in SCORED_TASKS else ("train",)
    partitions = tuple(Partition(r, names.get(r, UNRESOLVED_SPLIT), blocker) for r in roles)
    return TaskResolution(entry=TaskEntry(task, partitions))


# Task -> {role: official split name} as the PR #21 loaders name them; used to
# label BLOCKED partitions when a task cannot be resolved at all.
EXPECTED_SPLITS: dict[str, Mapping[str, str]] = {}

RESOLVERS: dict[str, Resolver] = {}


# --------------------------------------------------------------------------- DREAM

# ``DreamExpressionDataset`` (``src/data/omnimodal_builder.py``) reads one
# tab-separated ``sequence<TAB>value`` file per split under PRISM_DREAM_ROOT;
# the trainer reads ``train`` only.
DREAM_FILES: Mapping[str, str] = {
    "train": "train.txt",
    "val": "val.txt",
    "test": "filtered_test_data_with_MAUDE_expression.txt",
}
_DREAM_ROLES: Mapping[str, str] = {"train": "train", "val": "validation", "test": "final_eval"}
EXPECTED_SPLITS["dream_expr"] = {role: split for split, role in _DREAM_ROLES.items()}


@dataclass(frozen=True, slots=True)
class _DreamRow:
    line: int
    sequence: str
    value: str


def _read_dream_file(path: Path) -> tuple[list[_DreamRow], list[int], str, str | None]:
    """Parse one DREAM split file the way ``DreamExpressionDataset`` does.

    The loader strips each line, skips blank lines and lines with fewer than
    two tab-separated fields, and reads ``float(field[1])``. Returns the rows
    (1-based physical line numbers), the lines skipped for having no value, the
    file's SHA-256 and, when a value does not parse (the loader would raise),
    the first such problem.
    """
    rows: list[_DreamRow] = []
    skipped: list[int] = []
    problem: str | None = None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            digest.update(raw)
            if problem is not None:
                continue
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                problem = f"{path.name} line {number} is not UTF-8"
                continue
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                skipped.append(number)
                continue
            try:
                float(parts[1])
            except ValueError:
                problem = f"{path.name} line {number}: the expression value is not a number"
                continue
            rows.append(_DreamRow(number, parts[0], parts[1]))
    return rows, skipped, digest.hexdigest(), problem


def resolve_dream_expr(ctx: ResolveContext) -> TaskResolution:
    """Resolve DREAM from its official split files.

    ``train`` is the only split the trainer reads; validation is the official
    ``val`` file and final evaluation the official ``test`` file. A missing,
    empty or unparseable file BLOCKS its partition. Each record's group is its
    sequence, so a sequence shared across splits shows up as an overlap. The
    pinned target standardization is refitted on the training rows only
    (mean and population standard deviation).
    """
    task = "dream_expr"
    missing = _missing_root(task, ctx.root, "PRISM_DREAM_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    prompt, preprocessing = _RENDERING[task]
    partitions: list[Partition] = []
    records: list[SplitRecord] = []
    exclusions: list[Exclusion] = []
    files: list[tuple[str, str]] = []
    train_values: dict[str, float] = {}
    for split, role in _DREAM_ROLES.items():
        name = DREAM_FILES[split]
        path = ctx.root / name
        if not path.is_file():
            code = "dream_training_file_missing" if role == "train" else "dream_split_file_missing"
            detail = f"{name} is missing under PRISM_DREAM_ROOT"
            partitions.append(Partition(role, split, Blocker(code, detail)))
            continue
        rows, skipped, sha, problem = _read_dream_file(path)
        files.append((name, sha))
        if problem is not None or not rows:
            blocker = (
                Blocker("dream_unparseable_row", problem)
                if problem is not None
                else Blocker("dream_split_file_empty", f"{name} holds no rows")
            )
            partitions.append(Partition(role, split, blocker))
            continue
        partitions.append(Partition(role, split))
        for row in rows:
            example_id = make_example_id(task, split, row.line)
            records.append(
                SplitRecord(
                    example_id=example_id,
                    task=task,
                    split=split,
                    role=role,
                    bucket="default",
                    parent_id=make_group_id("dream_sequence", row.sequence),
                    source="dream",
                    shard_key=name,
                    row_key=f"line:{row.line}",
                    source_digest=_text_sha256(row.sequence),
                    target_digest=_text_sha256(row.value),
                    prompt_version=prompt,
                    preprocessing=preprocessing,
                )
            )
            if role == "train":
                train_values[example_id] = float(row.value)
        exclusions.extend(
            Exclusion(
                make_example_id(task, split, n), task, split, "default", "dream_line_no_value"
            )
            for n in skipped
        )
    entry = TaskEntry(task, tuple(partitions), ValidationPolicy("official_split"))
    statistics: tuple[StatisticCheck, ...] = ()
    fits: tuple[FitStatistic, ...] = ()
    pinned = PINNED_STATISTICS[task]["target_standardization"]
    if train_values:
        values = list(train_values.values())
        mean = math.fsum(values) / len(values)
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
        refit = {"target_mean": mean, "target_std": std}
        fits = (FitStatistic(task, "target_standardization", tuple(train_values), refit, pinned),)
    else:
        statistics = (
            StatisticCheck(task, "target_standardization", "blocked", "training_split_blocked"),
        )
    return TaskResolution(
        entry=entry,
        records=tuple(records),
        exclusions=tuple(exclusions),
        sources=(SourceRevision("dream", _revision(files)),) if files else (),
        statistics=statistics,
        fits=fits,
    )


RESOLVERS["dream_expr"] = resolve_dream_expr


# --------------------------------------------------------------------------- SciTS

# ``applications/timeseries/split_scits_tasks.py`` writes one directory per
# task (``text`` for QA, ``numerical`` for forecasting) with ``manifest.json``
# listing the ``shards`` it wrote under ``shards/`` (train) and the
# ``val_shards`` under ``val_shards/``. Both use the same file-name pattern, so
# shards are compared by content, never by name.
_SCITS_SPLITS: Mapping[str, tuple[str, str, str, str]] = {
    # split: (role, manifest list key, manifest count key, sub-directory)
    "train": ("train", "shards", "train_samples", "shards"),
    "val": ("final_eval", "val_shards", "val_samples", "val_shards"),
}
_SCITS_SOURCE = {"scits_qa": "scits_text", "scits_forecast": "scits_numerical"}
for _task in _SCITS_SOURCE:
    EXPECTED_SPLITS[_task] = {"train": "train", "final_eval": "val"}


def scits_stream_shards(task_dir: Path) -> tuple[Path, tuple[str, ...]]:
    """Return the directory and shard names the SciTS training stream reads.

    Mirrors ``src/data/omnimodal_builder.py`` (``<task>/shards`` when it is a
    directory, else the task directory) and
    ``ModalityAwareWebDatasetWrapper._discover_local_shards`` (the non-empty
    ``shards`` list of ``local_manifest.json``, else every ``*.tar``).
    """
    shard_dir = task_dir / "shards" if (task_dir / "shards").is_dir() else task_dir
    local = shard_dir / "local_manifest.json"
    if local.is_file():
        try:
            names = json.loads(local.read_text(encoding="utf-8")).get("shards") or []
        except (OSError, ValueError, AttributeError):
            names = []
        if names:
            return shard_dir, tuple(str(name) for name in names)
    return shard_dir, tuple(sorted(path.name for path in shard_dir.glob("*.tar")))


def _read_wds_shard(path: Path) -> dict[str, dict[str, bytes]]:
    """Return ``{key: {extension: bytes}}`` for one WebDataset shard.

    Members are grouped by the text before the first ``.`` of their name, as
    the SciTS evaluator and WebDataset do.
    """
    samples: dict[str, dict[str, bytes]] = {}
    with tarfile.open(path, "r") as archive:
        for member in archive:
            if not member.isfile():
                continue
            key, _, extension = member.name.partition(".")
            handle = archive.extractfile(member)
            samples.setdefault(key, {})[extension] = handle.read() if handle else b""
    return samples


def _scits_record(
    task: str, split: str, role: str, shard_key: str, key: str, members: Mapping[str, bytes]
) -> SplitRecord:
    meta: Any = json.loads(members["meta.json"]) if "meta.json" in members else {}
    if not isinstance(meta, dict):
        meta = {}
    series = hashlib.sha256(members["ts.npy"]).hexdigest()
    origin = meta.get("source_path")
    # The group is the underlying series file, shared by text and numerical
    # samples cut from it; a sample without one is its own group.
    parent = (
        make_group_id("scits_series", origin)
        if isinstance(origin, str) and origin
        else make_group_id("scits_sample", key)
    )
    member_digest = {
        name: hashlib.sha256(data).hexdigest() for name, data in sorted(members.items())
    }
    answer = json.dumps(
        [meta.get("gt_result"), meta.get("gt_text")], sort_keys=True, ensure_ascii=True
    )
    prompt, preprocessing = _RENDERING[task]
    return SplitRecord(
        example_id=make_example_id(task, split, key),
        task=task,
        split=split,
        role=role,
        bucket="default",
        parent_id=parent,
        source=_SCITS_SOURCE[task],
        shard_key=shard_key,
        row_key=key,
        source_digest=content_digest(
            ["scits_input", member_digest["ts.npy"], member_digest.get("text")]
        ),
        target_digest=content_digest(
            [
                "scits_target",
                member_digest.get("gt_ts.npy"),
                member_digest.get("gt_ts_mask.npy"),
                _text_sha256(answer),
            ]
        ),
        prompt_version=prompt,
        preprocessing=preprocessing,
        fingerprints=(
            make_fingerprint("scits_series_bytes", series),
            make_fingerprint("scits_key", key),
        ),
    )


def _scits_listed(release: Mapping[str, Any], list_key: str) -> list[tuple[str, int]] | None:
    listed = release.get(list_key)
    if not isinstance(listed, list) or not listed:
        return None
    shards = []
    for entry in listed:
        if not isinstance(entry, dict):
            return None
        name, samples = entry.get("name"), entry.get("samples")
        if not isinstance(name, str) or "/" in name or type(samples) is not int:
            return None
        shards.append((name, samples))
    return shards


def _resolve_scits(ctx: ResolveContext) -> TaskResolution:
    """Resolve one SciTS task directory (``text`` or ``numerical``) on its own.

    Training draws resampled batches from the ``train`` shards, so its records
    are the set it draws from; final evaluation is the finite, exhaustive list
    of every sample in the listed ``val`` shards, each count checked against
    ``manifest.json``. The training stream's shard set must be exactly the
    listed training shards and must share no shard content with ``val``.
    """
    task = ctx.task
    sub = ROOT_ENV[task][1]
    missing = _missing_root(task, ctx.root, "PRISM_SCITS_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    root = ctx.root
    manifest_path = root / "manifest.json"
    release: Any = None
    if manifest_path.is_file():
        try:
            release = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            release = None
    if not isinstance(release, dict):
        return blocked_resolution(
            task,
            "scits_manifest_missing",
            f"{sub}/manifest.json from split_scits_tasks.py is missing or unreadable",
            EXPECTED_SPLITS[task],
        )
    files: dict[str, str] = {f"{sub}/manifest.json": _file_sha256(manifest_path)}
    listed = {split: _scits_listed(release, spec[1]) for split, spec in _SCITS_SPLITS.items()}
    # Content of every listed shard that exists, by split.
    contents: dict[str, set[str]] = {split: set() for split in _SCITS_SPLITS}
    for split, shards in listed.items():
        for name, _ in shards or ():
            path = root / _SCITS_SPLITS[split][3] / name
            if path.is_file():
                digest = _file_sha256(path)
                files[f"{sub}/{_SCITS_SPLITS[split][3]}/{name}"] = digest
                contents[split].add(digest)
    partitions: list[Partition] = []
    records: list[SplitRecord] = []
    for split, (role, list_key, count_key, subdir) in _SCITS_SPLITS.items():
        shards = listed[split]
        blocker = None
        if shards is None:
            blocker = Blocker("scits_split_not_listed", f"{sub}/manifest.json lists no {list_key}")
        elif split == "train":
            blocker = _scits_stream_blocker(root, sub, shards, contents["val"])
        split_records: list[SplitRecord] = []
        for name, samples in shards if blocker is None and shards else ():
            path = root / subdir / name
            if not path.is_file():
                blocker = Blocker("scits_shard_missing", f"{sub}/{subdir}/{name} is missing")
                break
            found = _read_wds_shard(path)
            incomplete = sorted(key for key, members in found.items() if "ts.npy" not in members)
            if len(found) != samples or incomplete:
                detail = (
                    f"{sub}/{subdir}/{name} holds {len(found)} samples, manifest.json lists "
                    f"{samples}; {len(incomplete)} have no ts.npy"
                )
                blocker = Blocker("scits_shard_count_mismatch", detail)
                break
            shard_key = f"{subdir}/{name}"
            split_records.extend(
                _scits_record(task, split, role, shard_key, key, members)
                for key, members in found.items()
            )
        if blocker is None and len(split_records) != release.get(count_key):
            blocker = Blocker(
                "scits_shard_count_mismatch",
                f"{sub}/{subdir} holds {len(split_records)} samples, manifest.json "
                f"{count_key} is {release.get(count_key)!r}",
            )
        if blocker is None and not split_records:
            blocker = Blocker("scits_split_empty", f"{sub}/{subdir} holds no samples")
        if blocker is None:
            partitions.append(Partition(role, split))
            records.extend(split_records)
        else:
            partitions.append(Partition(role, split, blocker))
    return TaskResolution(
        entry=TaskEntry(task, tuple(partitions)),
        records=tuple(records),
        sources=(SourceRevision(_SCITS_SOURCE[task], _revision(files.items())),),
    )


def _scits_stream_blocker(
    root: Path, sub: str, shards: list[tuple[str, int]], held_out: set[str]
) -> Blocker | None:
    """Check that the training stream reads exactly the listed training shards."""
    stream_dir, names = scits_stream_shards(root)
    stream_files = [stream_dir / name for name in names]
    stream_content = {_file_sha256(path) for path in stream_files if path.is_file()}
    if stream_content & held_out:
        return Blocker(
            "scits_stream_reads_heldout",
            f"the {sub} training stream reads {len(stream_content & held_out)} shard(s) "
            "whose content is a listed val shard",
        )
    expected = {name for name, _ in shards}
    if stream_dir != root / "shards" or set(names) != expected:
        return Blocker(
            "scits_stream_mismatch",
            f"the {sub} training stream reads {len(names)} shard(s) from "
            f"{stream_dir.relative_to(root).as_posix() or '.'}; manifest.json lists "
            f"{len(expected)} under shards",
        )
    return None


def resolve_scits_qa(ctx: ResolveContext) -> TaskResolution:
    """Resolve SciTS question answering from ``PRISM_SCITS_ROOT/text``."""
    return _resolve_scits(ctx)


def resolve_scits_forecast(ctx: ResolveContext) -> TaskResolution:
    """Resolve SciTS forecasting from ``PRISM_SCITS_ROOT/numerical``."""
    return _resolve_scits(ctx)


RESOLVERS["scits_qa"] = resolve_scits_qa
RESOLVERS["scits_forecast"] = resolve_scits_forecast


# --------------------------------------------------------------------------- ALM

# ``data.orb_checkpoint_sha256`` in ``src/conf/config.yaml`` (also the default in
# ``src/data/omnimodal_builder.py``): every OrbV3 cache manifest must name it.
ORB_CHECKPOINT_SHA256 = "5b8dcf334f0bd47a9a84b62f07cee1f819e2293cb665fe423213b23b5f9c3c49"
_ORB_FEATURE_WIDTH = 256
# ``alm_edit`` buckets in ``src/conf/data/omnimodal_mixture.yaml``; the trainer reads
# each one as source ``alm_edit/<bucket>``. The source-conditioned buckets
# (``_EDIT_INPUT_BUCKETS`` in ``omnimodal_builder.py``) read cached OrbV3
# features of ``input_atoms_struct``; the other buckets are source-free.
ALM_EDIT_BUCKETS = ("describe", "csp", "ood", "app", "atomtxt", "polymorph", "doping")
ALM_EDIT_INPUT_BUCKETS = frozenset({"atomtxt", "polymorph", "doping"})
# ALM Core as PR #21 defined it at 392444b, which the arm mixture
# (``src/conf/data/omnimodal_u2.yaml``) keeps: one task, read from ``understanding/describe``.
# The five ALM Core buckets of PR #21 at 5dd4ee9 are not resolved here.
_ALM_CORE_BUCKET = "describe"
_ALM_CORE_ROLES: Mapping[str, str] = {
    "train": "train",
    "validation": "validation",
    "test": "final_eval",
}
_ALM_EDIT_ROLES: Mapping[str, str] = {"train": "train", "eval": "final_eval"}
EXPECTED_SPLITS["alm_core"] = {role: split for split, role in _ALM_CORE_ROLES.items()}
EXPECTED_SPLITS["alm_edit"] = {role: split for split, role in _ALM_EDIT_ROLES.items()}
# Release split names that can become manifest labels.
_RELEASE_LABEL = re.compile(r"[A-Za-z0-9_.:+=@-]{1,128}")
# The element symbols ``ase.data.atomic_numbers`` maps, without the dummy ``X``;
# ``prepare_alm_edit_target`` rejects any other symbol.
_ELEMENTS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
    "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U "
    "Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)


@dataclass(frozen=True, slots=True)
class _AlmListing:
    """One bucket's ``manifest.json`` from ``convert_alm_to_webdataset.py``."""

    shards: Mapping[str, tuple[tuple[str, int], ...]]
    samples: Mapping[str, int]
    sha256: str


def _read_alm_listing(bucket_dir: Path) -> _AlmListing | str:
    """Read a bucket's release manifest, or return why it cannot be used."""
    path = bucket_dir / "manifest.json"
    label = f"{bucket_dir.name}/manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{label} is missing or unreadable"
    if (
        not isinstance(data, dict)
        or data.get("format") != "alm-source-records-v1"
        or data.get("complete") is not True
        or not isinstance(data.get("splits"), dict)
    ):
        return f"{label} is not a complete alm-source-records-v1 manifest"
    shards: dict[str, tuple[tuple[str, int], ...]] = {}
    samples: dict[str, int] = {}
    for split, info in data["splits"].items():
        listed = info.get("shards") if isinstance(info, dict) else None
        count = info.get("samples") if isinstance(info, dict) else None
        if not _RELEASE_LABEL.fullmatch(split) or ".." in split or not isinstance(listed, list):
            return f"{label} lists a malformed split"
        if type(count) is not int:
            return f"{label} gives no sample count for split {split}"
        entries = []
        for entry in listed:
            name = entry.get("name") if isinstance(entry, dict) else None
            number = entry.get("samples") if isinstance(entry, dict) else None
            if (
                not isinstance(name, str)
                or not _RELEASE_LABEL.fullmatch(name)
                or not name.endswith(".tar")
                or type(number) is not int
                or number < 0
            ):
                return f"{label} lists a malformed shard in split {split}"
            entries.append((name, number))
        shards[split] = tuple(sorted(entries))
        samples[split] = count
    return _AlmListing(shards, samples, _file_sha256(path))


def _read_alm_members(
    path: Path, label: str, *, payload: bool = True
) -> tuple[list[tuple[str, bytes]], str | None]:
    """Read ``(key, JSON bytes)`` per member, checked as the ALM loaders check them.

    Every member must be a ``<decimal key>.json`` file with a key unique in the
    shard (``_iter_source_shard`` and ``iter_cached_shard`` raise otherwise).
    """
    members: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    try:
        with tarfile.open(path, "r") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    return members, f"{label} holds a member that is not a .json file"
                key = member.name[:-5]
                if not key.isdecimal() or key in seen:
                    return members, f"{label} member keys must be unique decimal strings"
                seen.add(key)
                handle = archive.extractfile(member) if payload else None
                members.append((key, handle.read() if handle is not None else b""))
    except (OSError, tarfile.TarError):
        return members, f"{label} is not a readable tar file"
    return members, None


def _alm_sample(raw: bytes) -> dict[str, Any] | None:
    """Return a source sample (a mapping with a ``record`` mapping), or None."""
    try:
        sample = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(sample, dict) or not isinstance(sample.get("record"), dict):
        return None
    return sample


def _npy_rows(data: bytes) -> int | None:
    """Return the rows of a ``.npy`` member holding a 2-D ``<f4`` array of width 256.

    Only the header and the payload size are checked. The loader's value check
    (finite features) stays with the loader: it raises rather than drops, so
    it cannot change a split.
    """
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        return None
    major = data[6]
    if major == 1:
        start, length = 10, int.from_bytes(data[8:10], "little")
    elif major in (2, 3) and len(data) >= 12:
        start, length = 12, int.from_bytes(data[8:12], "little")
    else:
        return None
    try:
        text = data[start : start + length].decode("utf-8" if major == 3 else "latin-1")
        header = ast.literal_eval(text)
    except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
        return None
    if not isinstance(header, dict) or header.get("descr") != "<f4":
        return None
    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 2 or any(type(n) is not int for n in shape):
        return None
    rows, width = shape
    if width != _ORB_FEATURE_WIDTH or rows < 1:
        return None
    if len(data) - start - length != rows * width * 4:
        return None
    return rows


@dataclass(slots=True)
class _CacheCheck:
    excluded: frozenset[str] = frozenset()
    samples: dict[str, dict[str, Any]] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)
    problem: str | None = None


def _verify_orb_cache(
    source: Path,
    source_sha: str,
    members: list[tuple[str, bytes]],
    cache_dir: Path,
    structure_field: str,
) -> _CacheCheck:
    """Check one source/cache pair the way ``iter_cached_shard`` checks it.

    Returns the cache's excluded keys, the parsed samples it pairs, the cache
    files' SHA-256 and the first problem (where the loader would raise).
    """
    out = _CacheCheck()
    label = f"the OrbV3 cache of {source.parent.name}/{source.name}"
    manifest_path = cache_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out.problem = f"{label} has an unreadable manifest.json"
        return out
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "alm-orbv3-node-features-v1"
        or manifest.get("complete") is not True
        or manifest.get("model") != "orb_v3_direct_20_omat"
        or manifest.get("checkpoint_sha256") != ORB_CHECKPOINT_SHA256
        or manifest.get("structure_field") != structure_field
        or manifest.get("feature_width") != _ORB_FEATURE_WIDTH
        or manifest.get("feature_dtype") != "float32"
        or type(manifest.get("samples")) is not int
        or manifest["samples"] < 1
        or type(manifest.get("atoms")) is not int
        or manifest["atoms"] < 1
    ):
        out.problem = f"{label} has an invalid or incompatible manifest"
        return out
    entries = manifest.get("excluded", [])
    if not isinstance(entries, list) or any(
        not isinstance(e, dict)
        or not isinstance(e.get("key"), str)
        or not e["key"].isdecimal()
        or not isinstance(e.get("reason"), str)
        for e in entries
    ):
        out.problem = f"{label} lists invalid excluded entries"
        return out
    excluded = frozenset(e["key"] for e in entries)
    if len(excluded) != len(entries):
        out.problem = f"{label} lists an excluded key twice"
        return out
    out.digests["manifest.json"] = _file_sha256(manifest_path)
    if source_sha != manifest.get("source_sha256"):
        out.problem = f"{label} was built from a different source shard"
        return out
    features_path = cache_dir / "features.tar"
    if not features_path.is_file():
        out.problem = f"{label} has no features.tar"
        return out
    out.digests["features.tar"] = _file_sha256(features_path)
    if out.digests["features.tar"] != manifest.get("features_sha256"):
        out.problem = f"{label} features.tar does not match its manifest"
        return out
    count = atoms = 0
    skipped: set[str] = set()
    try:
        with tarfile.open(features_path, "r") as archive:
            stream = iter(archive)
            for key, raw in members:
                if key in excluded:
                    skipped.add(key)
                    continue
                member = next(stream, None)
                if member is None:
                    out.problem = f"{label} holds fewer feature members than the source"
                    return out
                if not member.isfile() or member.name != key + ".npy":
                    out.problem = f"{label} feature keys differ from the source keys"
                    return out
                sample = _alm_sample(raw)
                if sample is None:
                    out.problem = f"{label}: source member {key} is not an ALM source sample"
                    return out
                record = sample["record"]
                if record.get(structure_field) is None:
                    out.problem = f"{label}: source member {key} has no {structure_field}"
                    return out
                handle = archive.extractfile(member)
                rows = _npy_rows(handle.read() if handle is not None else b"")
                if rows is None:
                    out.problem = f"{label}: features for member {key} are not float32 [N, 256]"
                    return out
                if structure_field != "cif_structure":
                    struct = record[structure_field]
                    if not isinstance(struct, dict) or not isinstance(struct.get("elements"), list):
                        out.problem = (
                            f"{label}: source member {key} has an invalid {structure_field}"
                        )
                        return out
                    if len(struct["elements"]) != rows:
                        out.problem = f"{label}: atom count differs for member {key}"
                        return out
                out.samples[key] = sample
                count += 1
                atoms += rows
            if next(stream, None) is not None:
                out.problem = f"{label} holds more feature members than the source"
                return out
    except (OSError, tarfile.TarError):
        out.problem = f"{label} features.tar is not a readable tar file"
        return out
    if skipped != excluded:
        out.problem = f"{label} excludes keys absent from the source shard"
    elif count != manifest["samples"] or atoms != manifest["atoms"]:
        out.problem = f"{label} sample or atom counts do not match its manifest"
    out.excluded = excluded
    return out


@dataclass(slots=True)
class _AlmSplit:
    """The rows one ALM split yields, as its loader would read them."""

    rows: list[tuple[str, str, dict[str, Any], str | None]] = field(default_factory=list)
    dropped: list[tuple[str, str, str]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    cache_files: dict[str, str] = field(default_factory=dict)
    uncached: int = 0
    blocker: Blocker | None = None


def _read_alm_split(
    root: Path,
    cache_root: Path | None,
    bucket: str,
    split: str,
    listing: _AlmListing,
    *,
    cached: bool,
    structure_field: str,
    training: bool,
) -> _AlmSplit:
    """Resolve one split of one bucket from the release listing and its shards.

    The listed shards must be exactly the ``shard-*.tar`` files the trainer
    globs, with the listed sample counts. In a cached bucket every shard is
    paired with ``<cache root>/<bucket>/<split>/<shard stem>/`` as
    ``_pair_cached_shards`` pairs it: a training shard without a completed
    cache is dropped by the trainer (recorded as exclusions) and a split with
    no pair stops it (BLOCKED); a held-out shard without one keeps its rows
    with no cache key. Keys the cache excludes are exclusions.
    """
    out = _AlmSplit()
    label = f"{bucket}/{split}"
    listed = listing.shards.get(split)
    if listed is None:
        out.blocker = Blocker("alm_split_not_listed", f"{bucket}/manifest.json lists no {split}")
        return out
    split_dir = root / bucket / split
    names = [name for name, _ in listed]
    on_disk = sorted(path.name for path in split_dir.glob("shard-*.tar"))
    if on_disk != names:
        out.blocker = Blocker(
            "alm_shards_mismatch",
            f"{label} holds {len(on_disk)} shard-*.tar file(s); "
            f"{bucket}/manifest.json lists {len(names)}",
        )
        return out
    if sum(number for _, number in listed) != listing.samples[split]:
        out.blocker = Blocker(
            "alm_shard_count_mismatch", f"{bucket}/manifest.json {split} shard counts disagree"
        )
        return out
    paired = 0
    for name, number in listed:
        path = split_dir / name
        shard_label = f"{label}/{name}"
        members, problem = _read_alm_members(path, shard_label)
        if problem is not None:
            out.blocker = Blocker("alm_source_shard_invalid", problem)
            return out
        if len(members) != number:
            out.blocker = Blocker(
                "alm_shard_count_mismatch",
                f"{shard_label} holds {len(members)} samples, manifest.json lists {number}",
            )
            return out
        sha = _file_sha256(path)
        out.files[shard_label] = sha
        check = _CacheCheck()
        cache_base = None
        if cached:
            cache_dir = None if cache_root is None else cache_root / bucket / split / path.stem
            if cache_dir is None or not (cache_dir / "manifest.json").is_file():
                if training:
                    out.dropped.extend(
                        (name, key, "alm_cache_unpaired_shard") for key, _ in members
                    )
                    continue
                out.uncached += 1
            else:
                check = _verify_orb_cache(path, sha, members, cache_dir, structure_field)
                if check.problem is not None:
                    out.blocker = Blocker("alm_cache_invalid", check.problem)
                    return out
                paired += 1
                stem = f"{bucket}/{split}/{path.stem}"
                out.cache_files.update({f"{stem}/{n}": d for n, d in check.digests.items()})
                cache_base = f"{stem}/features.tar"
        for key, raw in members:
            if key in check.excluded:
                out.dropped.append((name, key, "alm_cache_excluded"))
                continue
            sample = check.samples.get(key) or _alm_sample(raw)
            if sample is None:
                out.blocker = Blocker(
                    "alm_source_shard_invalid",
                    f"{shard_label} member {key} is not an ALM source sample",
                )
                return out
            cache_key = None if cache_base is None else f"{cache_base}:{key}.npy"
            out.rows.append((name, key, sample, cache_key))
    if cached and training and not paired:
        out.blocker = Blocker(
            "alm_orb_cache_missing",
            f"no {label} shard has a completed OrbV3 cache, so the trainer stops",
        )
    elif not out.rows:
        out.blocker = Blocker("alm_split_empty", f"{label} yields no rows")
    return out


def _unused_alm_rows(
    root: Path, bucket: str, split: str, listing: _AlmListing
) -> tuple[list[tuple[str, str]], int]:
    """Return ``(shard, key)`` of every row of a release split no loader reads.

    Also returns the number of listed shards that could not be read.
    """
    rows: list[tuple[str, str]] = []
    unreadable = 0
    for name, _ in listing.shards[split]:
        path = root / bucket / split / name
        members, problem = _read_alm_members(path, f"{bucket}/{split}/{name}", payload=False)
        if problem is not None:
            unreadable += 1
            continue
        rows.extend((name, key) for key, _ in members)
    return rows, unreadable


def _value_digest(tag: str, value: object) -> str:
    """Digest a JSON value canonically; non-finite numbers fall back to their JSON text."""
    try:
        return content_digest([tag, value])
    except (TypeError, ValueError):
        return content_digest([tag, json.dumps(value, sort_keys=True, ensure_ascii=True)])


def _one_blocker(blockers: list[Blocker]) -> Blocker | None:
    """Fold per-bucket blockers into one partition blocker (the first, plus a count)."""
    if not blockers:
        return None
    first = blockers[0]
    if len(blockers) == 1:
        return first
    return Blocker(first.code, f"{first.detail} (and {len(blockers) - 1} more blocked bucket(s))")


def _alm_core_record(
    split: str, role: str, shard: str, key: str, sample: Mapping[str, Any], cache_key: str | None
) -> SplitRecord:
    task, bucket = "alm_core", _ALM_CORE_BUCKET
    record = sample["record"]
    cif = record.get("cif_structure")
    return SplitRecord(
        example_id=make_example_id(task, bucket, split, shard, key),
        task=task,
        split=split,
        role=role,
        bucket=bucket,
        # The group is the exact crystal text: a structure listed in two splits
        # (for example by two LLM4Mat datasets) shows up as an overlap.
        parent_id=make_group_id("alm_cif", _value_digest("alm_cif", cif)),
        source="alm_understanding_describe",
        shard_key=f"{bucket}/{split}/{shard}",
        row_key=key,
        source_digest=_value_digest("alm_core_input", cif),
        target_digest=_value_digest("alm_core_target", record.get("description")),
        prompt_version="pr21-alm-describe",
        preprocessing="orbv3-cached-cif",
        cache_key=cache_key,
    )


def resolve_alm_core(ctx: ResolveContext) -> TaskResolution:
    """Resolve ALM Core: the ``understanding/describe`` bucket and its OrbV3 caches.

    PR #21's trainer at 392444b reads only ``describe/train`` paired with the
    cache, so that is the training partition; LLM4Mat's official ``validation``
    and ``test`` splits are validation and final evaluation. Rows of any other
    release split (GPT-Narratives' ``unspecified``) are exclusions, never mapped.
    """
    task = "alm_core"
    missing = _missing_root(task, ctx.root, "PRISM_ALM_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    if ctx.cache_root is None:
        return blocked_resolution(
            task,
            "alm_orb_cache_not_configured",
            "alm_core reads cached OrbV3 features: set PRISM_ALM_ORB_CACHE or pass --alm-orb-cache",
            EXPECTED_SPLITS[task],
        )
    bucket = _ALM_CORE_BUCKET
    listing = _read_alm_listing(ctx.root / bucket)
    if isinstance(listing, str):
        return blocked_resolution(
            task, "alm_release_manifest_invalid", listing, EXPECTED_SPLITS[task]
        )
    partitions: list[Partition] = []
    records: list[SplitRecord] = []
    exclusions: list[Exclusion] = []
    files = {f"{bucket}/manifest.json": listing.sha256}
    cache_files: dict[str, str] = {}
    notes: list[str] = []
    for split, role in _ALM_CORE_ROLES.items():
        found = _read_alm_split(
            ctx.root,
            ctx.cache_root,
            bucket,
            split,
            listing,
            cached=True,
            structure_field="cif_structure",
            training=role == "train",
        )
        files.update(found.files)
        cache_files.update(found.cache_files)
        if found.blocker is not None:
            partitions.append(Partition(role, split, found.blocker))
            continue
        partitions.append(Partition(role, split))
        records.extend(_alm_core_record(split, role, *row) for row in found.rows)
        exclusions.extend(
            Exclusion(make_example_id(task, bucket, split, shard, key), task, split, bucket, code)
            for shard, key, code in found.dropped
        )
        if found.uncached:
            notes.append(
                f"{task} {split}: {found.uncached} shard(s) have no OrbV3 cache; "
                "their records carry no cache key"
            )
    for split in sorted(set(listing.shards) - set(_ALM_CORE_ROLES)):
        unused, unreadable = _unused_alm_rows(ctx.root, bucket, split, listing)
        exclusions.extend(
            Exclusion(
                make_example_id(task, bucket, split, shard, key),
                task,
                split,
                bucket,
                "alm_split_not_used",
            )
            for shard, key in unused
        )
        if unreadable:
            notes.append(f"{task} {split}: {unreadable} unused shard(s) could not be listed")
    return TaskResolution(
        entry=TaskEntry(task, tuple(partitions), ValidationPolicy("official_split")),
        records=tuple(records),
        exclusions=tuple(exclusions),
        sources=(
            SourceRevision(
                "alm_understanding_describe",
                _revision(files.items()),
                _revision(cache_files.items()) if cache_files else None,
            ),
        ),
        notes=tuple(notes),
    )


RESOLVERS["alm_core"] = resolve_alm_core


def edit_target_valid(struct: object) -> bool:
    """Return whether ``prepare_alm_edit_target`` accepts an Edit target structure.

    Mirrors its Stage 3 geometry filter without numpy or ase: more than one
    atom, known element symbols other than ``X``, a finite 3x3 lattice whose
    determinant is at least 1e-3 and at most 100 per atom, finite ``(N, 3)``
    coordinates and a boolean ``cartesian`` flag. The trainer skips rows that
    fail it (``skip_invalid_targets=True``).
    """
    if not isinstance(struct, dict):
        return False
    elements = struct.get("elements")
    if not isinstance(elements, list) or len(elements) <= 1:
        return False
    symbols = [e.strip() if isinstance(e, str) else e for e in elements]
    if any(not isinstance(s, str) or s not in _ELEMENTS for s in symbols):
        return False
    cell = _finite_rows(struct.get("lattice_mat"), 3)
    coords = _finite_rows(struct.get("coords"), len(symbols))
    if cell is None or coords is None:
        return False
    (a, b, c), (d, e, f), (g, h, i) = cell
    volume = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if volume < 1e-3 or volume / len(symbols) > 100.0:
        return False
    return isinstance(struct.get("cartesian", False), bool)


def _finite_rows(value: object, rows: int) -> list[list[float]] | None:
    """Return ``value`` as ``rows`` finite rows of three floats, or None."""
    if not isinstance(value, list) or len(value) != rows:
        return None
    out = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            return None
        try:
            numbers = [float(x) for x in row]
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(x) for x in numbers):
            return None
        out.append(numbers)
    return out


def _edit_eval_filter(
    eval_dir: Path, fingerprint: Callable[[Any], bytes | None]
) -> tuple[set[str], set[bytes]] | str:
    """Collect eval row IDs and target fingerprints as ``_load_edit_eval_filter`` does.

    It globs ``shard-*.tar``, skips members that are not ``.json`` files, keeps
    a ``row_id`` only when it is truthy and fingerprints ``atoms_struct``.
    Returns a reason when a shard would make it raise.
    """
    row_ids: set[str] = set()
    fingerprints: set[bytes] = set()
    for shard in sorted(eval_dir.glob("shard-*.tar")):
        try:
            with tarfile.open(shard, "r") as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".json"):
                        continue
                    handle = archive.extractfile(member)
                    record = json.loads(handle.read() if handle is not None else b"")["record"]
                    row_id = record.get("row_id")
                    if row_id:
                        row_ids.add(str(row_id))
                    fp = fingerprint(record.get("atoms_struct"))
                    if fp is not None:
                        fingerprints.add(fp)
        except (OSError, tarfile.TarError, ValueError, KeyError, TypeError, AttributeError):
            return f"{eval_dir.parent.name}/eval/{shard.name} would stop the trainer's eval filter"
    return row_ids, fingerprints


def _alm_edit_record(
    bucket: str,
    split: str,
    role: str,
    shard: str,
    key: str,
    sample: Mapping[str, Any],
    cache_key: str | None,
    fingerprint: bytes | None,
) -> SplitRecord:
    task = "alm_edit"
    record = sample["record"]
    row_id = record.get("row_id")
    # Row IDs are bucket-local upstream (the eval filter is per bucket), so the
    # group is scoped to the bucket; a row without one is its own group.
    parent = (
        make_group_id("alm_edit_row", bucket, str(row_id))
        if row_id
        else make_group_id("alm_edit_sample", bucket, split, shard, key)
    )
    source = record.get("input_atoms_struct")
    return SplitRecord(
        example_id=make_example_id(task, bucket, split, shard, key),
        task=task,
        split=split,
        role=role,
        bucket=bucket,
        parent_id=parent,
        source=f"alm_generation_{bucket}",
        shard_key=f"{bucket}/{split}/{shard}",
        row_key=key,
        source_digest=None if source is None else _value_digest("alm_edit_input", source),
        target_digest=_value_digest("alm_edit_target", record.get("atoms_struct")),
        prompt_version="pr21-alm-edit",
        preprocessing="orbv3-cached-input" if bucket in ALM_EDIT_INPUT_BUCKETS else "source-free",
        cache_key=cache_key,
        fingerprints=(
            ()
            if fingerprint is None
            else (make_fingerprint("alm_target_structure", fingerprint.hex()),)
        ),
    )


def resolve_alm_edit(ctx: ResolveContext) -> TaskResolution:
    """Resolve ALM Edit: seven ``generation`` buckets, each with its own eval hygiene.

    Final evaluation is every row of each bucket's upstream ``eval`` split
    (``describe`` and ``csp`` have none). Training rows follow the trainer's
    order (sorted shards, member order) through the same steps: cache pairing
    for source-conditioned buckets, then, when the bucket's ``eval`` directory
    exists, ``EditSplitFilter`` (an eval ``row_id``, then an eval target
    fingerprint, then a repeated ``row_id``), then the target geometry check.
    Every dropped row is an exclusion naming the record that caused it.
    """
    from src.data.alm_splits import structure_fingerprint  # standard library only

    task = "alm_edit"
    missing = _missing_root(task, ctx.root, "PRISM_ALM_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    root = ctx.root
    listings: dict[str, _AlmListing] = {}
    train_blockers: list[Blocker] = []
    eval_blockers: list[Blocker] = []
    for bucket in ALM_EDIT_BUCKETS:
        listing = _read_alm_listing(root / bucket)
        if isinstance(listing, str):
            blocker = Blocker("alm_release_manifest_invalid", listing)
            train_blockers.append(blocker)
            eval_blockers.append(blocker)
        else:
            listings[bucket] = listing
    files: dict[str, dict[str, str]] = {
        bucket: {f"{bucket}/manifest.json": listing.sha256} for bucket, listing in listings.items()
    }
    cache_files: dict[str, dict[str, str]] = {bucket: {} for bucket in listings}
    notes: list[str] = []
    # Pass 1: the eval rows of every bucket, so the training exclusions can
    # name the eval record that caused them.
    eval_records: list[SplitRecord] = []
    eval_exclusions: list[Exclusion] = []
    owners: dict[str, tuple[dict[str, str], dict[bytes, str]]] = {}
    for bucket, listing in listings.items():
        if "eval" not in listing.shards and not (root / bucket / "eval").is_dir():
            notes.append(f"{task}/{bucket}: the release has no eval split, so no bucket score")
            continue
        found = _read_alm_split(
            root,
            ctx.cache_root,
            bucket,
            "eval",
            listing,
            cached=bucket in ALM_EDIT_INPUT_BUCKETS,
            structure_field="input_atoms_struct",
            training=False,
        )
        files[bucket].update(found.files)
        cache_files[bucket].update(found.cache_files)
        if found.blocker is not None:
            eval_blockers.append(found.blocker)
            continue
        by_row: dict[str, str] = {}
        by_print: dict[bytes, str] = {}
        for shard, key, sample, cache_key in found.rows:
            record = sample["record"]
            fp = structure_fingerprint(record.get("atoms_struct"))
            made = _alm_edit_record(bucket, "eval", "final_eval", shard, key, sample, cache_key, fp)
            eval_records.append(made)
            if record.get("row_id"):
                by_row.setdefault(str(record["row_id"]), made.example_id)
            if fp is not None:
                by_print.setdefault(fp, made.example_id)
        owners[bucket] = (by_row, by_print)
        eval_exclusions.extend(
            Exclusion(make_example_id(task, bucket, "eval", shard, key), task, "eval", bucket, code)
            for shard, key, code in found.dropped
        )
        if found.uncached:
            notes.append(
                f"{task}/{bucket} eval: {found.uncached} shard(s) have no OrbV3 cache; "
                "their records carry no cache key"
            )
    if not eval_records and not eval_blockers:
        eval_blockers.append(Blocker("alm_edit_no_eval_split", "no alm_edit bucket has eval rows"))
    eval_ready = not eval_blockers
    # Pass 2: the training rows, through the trainer's own filter order.
    train_records: list[SplitRecord] = []
    train_exclusions: list[Exclusion] = []
    for bucket, listing in listings.items():
        cached = bucket in ALM_EDIT_INPUT_BUCKETS
        if cached and ctx.cache_root is None:
            train_blockers.append(
                Blocker(
                    "alm_orb_cache_not_configured",
                    f"alm_edit/{bucket} reads cached OrbV3 input features: set "
                    "PRISM_ALM_ORB_CACHE or pass --alm-orb-cache",
                )
            )
            continue
        eval_dir = root / bucket / "eval"
        hygiene = _edit_eval_filter(eval_dir, structure_fingerprint) if eval_dir.is_dir() else None
        if isinstance(hygiene, str):
            train_blockers.append(Blocker("alm_edit_eval_filter_unreadable", hygiene))
            continue
        found = _read_alm_split(
            root,
            ctx.cache_root,
            bucket,
            "train",
            listing,
            cached=cached,
            structure_field="input_atoms_struct",
            training=True,
        )
        files[bucket].update(found.files)
        cache_files[bucket].update(found.cache_files)
        if found.blocker is not None:
            train_blockers.append(found.blocker)
            continue
        train_exclusions.extend(
            Exclusion(
                make_example_id(task, bucket, "train", shard, key), task, "train", bucket, code
            )
            for shard, key, code in found.dropped
        )
        by_row, by_print = owners.get(bucket, ({}, {})) if eval_ready else ({}, {})
        seen: set[str] = set()
        kept: dict[str, str] = {}
        for shard, key, sample, cache_key in found.rows:
            record = sample["record"]
            example_id = make_example_id(task, bucket, "train", shard, key)
            fp = structure_fingerprint(record.get("atoms_struct"))
            row_id = str(record.get("row_id", ""))
            code, related = None, None
            if hygiene is not None:
                eval_rows, eval_prints = hygiene
                if row_id and row_id in eval_rows:
                    code, related = "eval_row_id_overlap", by_row.get(row_id)
                elif fp is not None and fp in eval_prints:
                    code, related = "eval_target_overlap", by_print.get(fp)
                elif row_id and row_id in seen:
                    code, related = "train_duplicate_row_id", kept.get(row_id)
                elif row_id:
                    seen.add(row_id)
            if code is None and not edit_target_valid(record.get("atoms_struct")):
                code = "alm_edit_invalid_target"
            if code is not None:
                train_exclusions.append(Exclusion(example_id, task, "train", bucket, code, related))
                continue
            if hygiene is not None and row_id:
                kept.setdefault(row_id, example_id)
            train_records.append(
                _alm_edit_record(bucket, "train", "train", shard, key, sample, cache_key, fp)
            )
    train_blocker = _one_blocker(train_blockers)
    eval_blocker = _one_blocker(eval_blockers)
    records = ([] if train_blocker else train_records) + ([] if eval_blocker else eval_records)
    exclusions = ([] if train_blocker else train_exclusions) + (
        [] if eval_blocker else eval_exclusions
    )
    return TaskResolution(
        entry=TaskEntry(
            task,
            (
                Partition("train", "train", train_blocker),
                Partition("final_eval", "eval", eval_blocker),
            ),
        ),
        records=tuple(records),
        exclusions=tuple(exclusions),
        sources=tuple(
            SourceRevision(
                f"alm_generation_{bucket}",
                _revision(files[bucket].items()),
                _revision(cache_files[bucket].items()) if cache_files[bucket] else None,
            )
            for bucket in listings
        ),
        notes=tuple(notes),
    )


RESOLVERS["alm_edit"] = resolve_alm_edit


# --------------------------------------------------------------------------- KEGG

# PR #21's trainer only checks that PRISM_KEGG_ROOT exists. Its ``kegg_qa``
# stream is ``StreamingMultimodalDataset`` (``src/data/multimodal.py``), whose
# ``dna_bioreason`` entry in ``src/data/datasets_config.json`` reads
# ``${PRISM_DATA_ROOT}/dna_local_shards/kegg``. That local branch ignores the
# configured split: it streams WebDataset shards when it finds a shard listing
# or ``*.tar`` files and otherwise every top-level ``*.arrow`` file, all as
# "train". The staged splits are Hugging Face ``save_to_disk`` directories
# (``applications/bioreason/helpers/download_bioreason_dna_datasets.py``);
# ``applications/bioreason/eval_kegg_aurora.py`` opens the test one with
# ``load_from_disk`` and scores it row by row, in ``state.json`` file order.
KEGG_SPLIT_DIRS: Mapping[str, str] = {
    "train": "dna_local_shards/kegg",
    "val": "dna_local_shards_val/kegg",
    "test": "dna_local_shards_test/kegg",
}
_KEGG_ROLES: Mapping[str, str] = {"train": "train", "val": "validation", "test": "final_eval"}
EXPECTED_SPLITS["kegg_qa"] = {role: split for split, role in _KEGG_ROLES.items()}
# The ``required_keys`` of the ``dna_bioreason`` entry, in the order rows are read.
KEGG_COLUMNS = ("question", "answer", "reasoning", "reference_sequence", "variant_sequence")
_KEGG_STREAM_LISTINGS = ("local_manifest.json", "manifest.json")
_KEGG_DATA_FILE = re.compile(r"[A-Za-z0-9_+=@-][A-Za-z0-9_.+=@-]{0,90}\.arrow")
_KEGG_NOTE = (
    "kegg_qa: the manifest follows the local Arrow stream; it assumes USE_MULTI_DATASET is "
    "unset, WEBDATASET_LOCAL_MODALITY is not dna and the stream is not forced remote"
)


def _visible(directory: Path, suffix: str) -> list[str]:
    """Return the names ``glob.glob`` matches for ``*<suffix>``: visible entries only."""
    return sorted(
        p.name
        for p in directory.iterdir()
        if p.name.endswith(suffix) and not p.name.startswith(".")
    )


def _kegg_stream_blocker(kegg_root: Path, stream_dir: Path) -> Blocker | None:
    """Return why the training stream does not read the staged Arrow train split, if so."""
    if kegg_root.resolve() != stream_dir.resolve():
        return Blocker(
            "kegg_root_not_read_by_stream",
            "PRISM_KEGG_ROOT is not PRISM_DATA_ROOT/dna_local_shards/kegg: the trainer only "
            "checks that PRISM_KEGG_ROOT exists and streams the latter",
        )
    listed = [name for name in _KEGG_STREAM_LISTINGS if (stream_dir / name).exists()]
    shards = stream_dir / "shards"
    tars = _visible(stream_dir, ".tar") + (_visible(shards, ".tar") if shards.is_dir() else [])
    if listed or tars:
        what = listed[0] if listed else "tar shards"
        return Blocker(
            "kegg_stream_not_arrow",
            f"the training stream directory holds {what}, so the stream would read "
            "WebDataset shards, not the staged Arrow train split",
        )
    return None


def _kegg_data_files(
    split_dir: Path, split: str, *, streamed: bool
) -> tuple[list[str], str | None]:
    """Return the data files ``state.json`` lists for one ``save_to_disk`` split, or a problem.

    ``state.json`` must name ``split`` and list distinct top-level ``.arrow``
    files. For the streamed train split the listed set must equal the
    ``.arrow`` files on disk, because the stream reads every one of them (a
    ``map`` cache file left there would be trained on). ``load_from_disk``
    reads only the listed files and needs ``dataset_info.json``.
    """
    try:
        state = json.loads((split_dir / "state.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], "state.json is missing"
    except (OSError, UnicodeDecodeError, ValueError):
        return [], "state.json is unreadable"
    if not isinstance(state, dict) or state.get("_split") != split:
        return [], f"state.json does not name the {split!r} split"
    entries = state.get("_data_files")
    names = (
        [entry.get("filename") if isinstance(entry, dict) else None for entry in entries]
        if isinstance(entries, list)
        else []
    )
    if not names:
        return [], "state.json lists no data files"
    if len(set(map(str, names))) != len(names) or not all(
        isinstance(name, str) and _KEGG_DATA_FILE.fullmatch(name) for name in names
    ):
        return [], "state.json lists a data file that is not a distinct top-level .arrow file"
    listed = [str(name) for name in names]
    if streamed:
        if sorted(listed) != _visible(split_dir, ".arrow"):
            return [], "the .arrow files on disk differ from the data files state.json lists"
    elif not all((split_dir / name).is_file() for name in listed):
        return [], "a data file state.json lists is missing"
    elif not (split_dir / "dataset_info.json").is_file():
        return [], "dataset_info.json is missing, so load_from_disk cannot open the split"
    return listed, None


def _read_kegg_rows(path: Path) -> tuple[list[tuple[Any, ...]], tuple[str, str] | None]:
    """Read :data:`KEGG_COLUMNS` from one Arrow IPC stream file (the ``save_to_disk`` format).

    Returns the rows and, when the file cannot be used, a ``(code, detail)``
    problem. ``pyarrow`` is imported here, only when a KEGG split is read.
    """
    try:
        import pyarrow.ipc as pa_ipc
        import pyarrow.types as pa_types
        from pyarrow import ArrowException
    except ImportError:
        return [], ("arrow_reader_unavailable", "pyarrow is not installed in this environment")
    try:
        with path.open("rb") as handle:
            reader = pa_ipc.open_stream(handle)
            schema = reader.schema
            lacking = [name for name in KEGG_COLUMNS if schema.get_field_index(name) < 0]
            if lacking:
                return [], ("kegg_columns_missing", f"{path.name} lacks {', '.join(lacking)}")
            not_text = [
                name
                for name in KEGG_COLUMNS
                if not (
                    pa_types.is_string(schema.field(name).type)
                    or pa_types.is_large_string(schema.field(name).type)
                )
            ]
            if not_text:
                return [], ("kegg_columns_not_text", f"{path.name}: {', '.join(not_text)} not text")
            rows: list[tuple[Any, ...]] = []
            for batch in reader:
                columns = [batch.column(name).to_pylist() for name in KEGG_COLUMNS]
                rows.extend(zip(*columns, strict=True))
    except (OSError, ValueError, ArrowException):
        return [], ("kegg_rows_unreadable", f"{path.name} is not a readable Arrow stream")
    return rows, None


def resolve_kegg_qa(ctx: ResolveContext) -> TaskResolution:
    """Resolve KEGG from the staged ``save_to_disk`` splits the stream and evaluator read.

    ``train`` is what the training stream reads, ``val`` the official
    validation split and ``test`` the split ``eval_kegg_aurora.py`` scores;
    each split is verified by its ``state.json``, never by a directory's
    existence. The training partition is BLOCKED when PRISM_KEGG_ROOT is not
    the directory the stream reads, or when the stream would read WebDataset
    shards instead of the staged Arrow files. IDs follow the global row order
    of the listed files, which is the evaluator's order. Each record's group is
    its reference and variant sequence pair, so a variant shared across splits
    shows up as an overlap. The stream never drops a row (it substitutes a
    fallback for a bad one), so KEGG has no exclusions.
    """
    task = "kegg_qa"
    missing = _missing_root(task, ctx.root, "PRISM_KEGG_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    expected = EXPECTED_SPLITS[task]
    if ctx.data_root is None:
        detail = "set PRISM_DATA_ROOT or pass --data-root: the kegg_qa stream reads files under it"
        return blocked_resolution(task, "data_root_not_configured", detail, expected)
    if not ctx.data_root.is_dir():
        detail = "PRISM_DATA_ROOT is configured but names no directory"
        return blocked_resolution(task, "data_root_missing", detail, expected)
    prompt, preprocessing = _RENDERING[task]
    partitions: list[Partition] = []
    records: list[SplitRecord] = []
    files: list[tuple[str, str]] = []
    for split, role in _KEGG_ROLES.items():
        label = KEGG_SPLIT_DIRS[split]
        split_dir = ctx.data_root / label
        streamed = role == "train"
        blocker: Blocker | None = None
        names: list[str] = []
        if not split_dir.is_dir():
            code = "kegg_training_stream_missing" if streamed else "kegg_split_missing"
            blocker = Blocker(code, f"{label} is missing under PRISM_DATA_ROOT")
        elif streamed:
            blocker = _kegg_stream_blocker(ctx.root, split_dir)
        if blocker is None:
            names, problem = _kegg_data_files(split_dir, split, streamed=streamed)
            if problem is not None:
                blocker = Blocker("kegg_split_state_invalid", f"{label}: {problem}")
        split_records: list[SplitRecord] = []
        split_files: list[tuple[str, str]] = []
        for name in names:
            path = split_dir / name
            rows, unusable = _read_kegg_rows(path)
            if unusable is not None:
                blocker = Blocker(unusable[0], f"{label}: {unusable[1]}")
                break
            split_files.append((f"{label}/{name}", _file_sha256(path)))
            for question, answer, reasoning, reference, variant in rows:
                index = len(split_records)
                split_records.append(
                    SplitRecord(
                        example_id=make_example_id(task, split, index),
                        task=task,
                        split=split,
                        role=role,
                        bucket="default",
                        parent_id=make_group_id(
                            "kegg_variant", _value_digest("kegg_variant", [reference, variant])
                        ),
                        source="kegg",
                        shard_key=f"{label}/{name}",
                        row_key=f"row:{index}",
                        source_digest=_value_digest("kegg_prompt", [question, reference, variant]),
                        target_digest=_value_digest("kegg_target", [answer, reasoning]),
                        prompt_version=prompt,
                        preprocessing=preprocessing,
                    )
                )
        if blocker is None and not split_records:
            blocker = Blocker("kegg_split_empty", f"{label} holds no rows")
        partitions.append(Partition(role, split, blocker))
        if blocker is not None:
            continue
        for meta in ("state.json", "dataset_info.json"):
            if (split_dir / meta).is_file():
                split_files.append((f"{label}/{meta}", _file_sha256(split_dir / meta)))
        records.extend(split_records)
        files.extend(split_files)
    return TaskResolution(
        entry=TaskEntry(task, tuple(partitions), ValidationPolicy("official_split")),
        records=tuple(records),
        sources=(SourceRevision("kegg", _revision(files)),) if files else (),
        notes=(_KEGG_NOTE,),
    )


RESOLVERS["kegg_qa"] = resolve_kegg_qa


# --------------------------------------------------------------------------- Tulu 3

# ``Tulu3ParquetDataset`` (``src/data/omnimodal_builder.py``) streams the
# sorted ``data/*.parquet`` files under PRISM_TULU3_ROOT (else the sorted
# top-level ``*.parquet`` files) and keeps a row only when
# ``assign_tulu3_split`` (``src/data/tulu3.py``) hashes it to ``train`` at its
# default eval fraction; ``encode_tulu3_sft`` then skips the rows it cannot
# encode. ``tulu3.py`` imports torch, so both rules are restated here and the
# tests check the restatement against the loader.
TULU3_EVAL_FRACTION = 0.01
EXPECTED_SPLITS["text_lm"] = {"train": "train"}
_TULU3_ROLES = ("system", "user", "assistant")
_TULU3_MARKERS = ("<crystal_start>", "<crystal_end>")
_TULU3_FILE = re.compile(r"[A-Za-z0-9_+=@-][A-Za-z0-9_.+=@-]{0,100}\.parquet")
_TULU3_NOTE = (
    "text_lm: rows longer than the trainer's max_length are skipped by a tokenizer-dependent "
    "check the manifest does not model"
)


def _tulu3_key(record: Mapping[str, Any]) -> str:
    key = record.get("id")
    if not isinstance(key, str) or not key.strip():
        messages = record.get("messages") or []
        key = "\0".join(
            f"{m.get('role', '')}:{m.get('content', '')}"
            for m in messages
            if isinstance(m, Mapping)
        )
    return key


def _tulu3_split(record: Mapping[str, Any], eval_fraction: float = TULU3_EVAL_FRACTION) -> str:
    """Restate ``assign_tulu3_split``: ``"eval"`` or ``"train"`` for one Tulu 3 row."""
    key = _tulu3_key(record).encode("utf-8")
    bucket = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / float(1 << 64)
    return "eval" if bucket < eval_fraction else "train"


def _tulu3_encodable(record: Mapping[str, Any]) -> bool:
    """Restate the tokenizer-independent checks of ``encode_tulu3_sft``."""
    messages = record.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        return False
    assistant = False
    for message in messages:
        if not isinstance(message, Mapping):
            return False
        role, content = message.get("role"), message.get("content")
        if role not in _TULU3_ROLES or not isinstance(content, str):
            return False
        if any(marker in content for marker in _TULU3_MARKERS):
            return False
        if role == "assistant":
            if not content.strip():
                return False
            assistant = True
    return assistant


def _tulu3_record(rel: str, row: int, record: Mapping[str, Any]) -> SplitRecord:
    task = "text_lm"
    prompt, preprocessing = _RENDERING[task]
    messages = record["messages"]
    turns = [[m["role"], m["content"]] for m in messages if m["role"] != "assistant"]
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    return SplitRecord(
        example_id=make_example_id(task, "train", rel, row),
        task=task,
        split="train",
        role="train",
        bucket="default",
        parent_id=make_group_id("tulu3_row", _tulu3_key(record)),
        source="tulu3",
        shard_key=rel,
        row_key=f"row:{row}",
        source_digest=_value_digest("tulu3_prompt", turns),
        target_digest=_value_digest("tulu3_target", answers),
        prompt_version=prompt,
        preprocessing=preprocessing,
    )


def resolve_text_lm(ctx: ResolveContext) -> TaskResolution:
    """Resolve the training-only Tulu 3 source the way ``Tulu3ParquetDataset`` reads it.

    The release has one upstream split, ``train``. Rows the loader's split
    hash sends to ``eval`` and rows ``encode_tulu3_sft`` cannot encode are
    recorded as exclusions, in the loader's order of checks. Each record's
    group is the key the split hash uses. Missing, unnamed or unreadable
    Parquet files BLOCK the source.
    """
    task = "text_lm"
    missing = _missing_root(task, ctx.root, "PRISM_TULU3_ROOT")
    if missing is not None:
        return missing
    assert ctx.root is not None
    expected = EXPECTED_SPLITS[task]
    paths = sorted((ctx.root / "data").glob("*.parquet")) or sorted(ctx.root.glob("*.parquet"))
    if not paths:
        detail = "PRISM_TULU3_ROOT holds no data/*.parquet or *.parquet files"
        return blocked_resolution(task, "tulu3_parquet_missing", detail, expected)
    if not all(_TULU3_FILE.fullmatch(path.name) for path in paths):
        detail = "a Parquet file the loader reads has a hidden or unusual name"
        return blocked_resolution(task, "tulu3_file_name_unusable", detail, expected)
    try:
        import pyarrow.parquet as pq
        from pyarrow import ArrowException
    except ImportError:
        detail = "pyarrow is not installed in this environment"
        return blocked_resolution(task, "parquet_reader_unavailable", detail, expected)
    records: list[SplitRecord] = []
    exclusions: list[Exclusion] = []
    files: list[tuple[str, str]] = []
    for path in paths:
        rel = path.relative_to(ctx.root).as_posix()
        unreadable = f"{rel} is not a readable Parquet file"
        try:
            handle = pq.ParquetFile(path)
            names = set(handle.schema_arrow.names)
        except (OSError, ValueError, ArrowException):
            return blocked_resolution(task, "tulu3_parquet_unreadable", unreadable, expected)
        if "messages" not in names:
            detail = f"{rel} has no messages column"
            return blocked_resolution(task, "tulu3_columns_missing", detail, expected)
        columns = ["messages", *(["id"] if "id" in names else [])]
        row = 0
        for group in range(handle.num_row_groups):
            try:
                items = handle.read_row_group(group, columns=columns).to_pylist()
            except (OSError, ValueError, ArrowException):
                return blocked_resolution(task, "tulu3_parquet_unreadable", unreadable, expected)
            for item in items:
                if _tulu3_split(item) != "train":
                    code: str | None = "tulu3_hash_eval"
                elif not _tulu3_encodable(item):
                    code = "tulu3_not_encodable"
                else:
                    code = None
                if code is None:
                    records.append(_tulu3_record(rel, row, item))
                else:
                    example_id = make_example_id(task, "train", rel, row)
                    exclusions.append(Exclusion(example_id, task, "train", "default", code))
                row += 1
        files.append((rel, _file_sha256(path)))
    if not records:
        detail = "no Tulu 3 row is both hashed to train and encodable"
        return blocked_resolution(task, "tulu3_training_rows_missing", detail, expected)
    return TaskResolution(
        entry=TaskEntry(task, (Partition("train", "train"),)),
        records=tuple(records),
        exclusions=tuple(exclusions),
        sources=(SourceRevision("tulu3", _revision(files)),),
        notes=(_TULU3_NOTE,),
    )


RESOLVERS["text_lm"] = resolve_text_lm
