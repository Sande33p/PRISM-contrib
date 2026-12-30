"""Locked, versioned split manifest for the PR #21 benchmark sources.

The manifest freezes, before any model-specific tokenization or sharding, which
examples each benchmark source uses for training, validation and final
evaluation, so every comparison arm sees exactly the same examples.

Format
    Canonical JSON (sorted keys, compact separators, ASCII, no NaN) of a body
    holding ``schema``, ``schema_version``, ``release``, ``sources``,
    ``tasks``, ``records``, ``exclusions``, ``corrections`` and
    ``statistics``, plus ``digest``: the SHA-256 of the canonical body.
    Loading recomputes the digest and refuses an edited, non-canonical or
    differently versioned manifest. Consumers pin the digest
    (``load_manifest(path, expected_digest=...)``).

Records
    One :class:`SplitRecord` per example: task, official upstream split name,
    benchmark role, bucket, stable opaque example ID, parent/group ID, source
    revision, shard, row and cache keys, source and target digests, prompt
    version and preprocessing label, structure fingerprints and an optional
    time window. Records always hold the upstream reference assignment.
    Explicit :class:`Correction` entries exclude records in the corrected
    view, so the reference split is kept next to the corrected one.

Partitions
    Each task lists its partitions (:class:`Partition`). A partition is ready,
    with at least one record, or BLOCKED, with a reason and no records; an
    empty ready partition is refused. ``harness_only`` partitions carry the
    reserved ``harness-only:`` label and can never pass as an upstream split.

Public API (for replay traces and the benchmark harness)
    :func:`load_manifest`, :func:`write_manifest`, :class:`SplitManifest`
    (``digest``, ``example_ids``, ``final_eval_ids``, ``harness_ids``,
    ``partition_digest``, ``group_of``, ``record``, ``records_for``,
    ``task_entry``), :func:`check_disjointness`, :func:`assert_disjoint`,
    :func:`split_sizes`, :func:`public_view`, :func:`assert_training_only`
    and the ID helpers :func:`make_example_id`, :func:`make_group_id` and
    :func:`make_fingerprint`. Everything here is standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

__all__ = [
    "CARVE_OUT_METHOD",
    "HARNESS_ONLY_PREFIX",
    "HELD_OUT_ROLES",
    "NON_AUTHORITATIVE_SPLIT_LABELS",
    "ROLES",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "SCORED_TASKS",
    "SOURCES",
    "TRAINING_ONLY_SOURCES",
    "Blocker",
    "Correction",
    "Exclusion",
    "ManifestIntegrityError",
    "ManifestOverwriteError",
    "Overlap",
    "Partition",
    "SizeRow",
    "SourceRevision",
    "SplitBlockedError",
    "SplitLeakError",
    "SplitManifest",
    "SplitManifestError",
    "SplitRecord",
    "StatisticCheck",
    "TaskEntry",
    "TimeWindow",
    "ValidationPolicy",
    "assert_disjoint",
    "assert_training_only",
    "canonical_json",
    "carve_out_selects",
    "carve_out_validation",
    "check_disjointness",
    "compare_statistics",
    "content_digest",
    "dumps_manifest",
    "load_manifest",
    "loads_manifest",
    "make_example_id",
    "make_fingerprint",
    "make_group_id",
    "public_view",
    "split_sizes",
    "write_manifest",
]

SCHEMA_NAME = "prism.split_manifest"
SCHEMA_VERSION = 1

SCORED_TASKS: tuple[str, ...] = (
    "alm_core",
    "alm_edit",
    "scits_qa",
    "scits_forecast",
    "kegg_qa",
    "dream_expr",
)
# Tulu 3 carries PR #21's mixture source key, ``text_lm``.
TRAINING_ONLY_SOURCES: tuple[str, ...] = ("text_lm",)
SOURCES: tuple[str, ...] = SCORED_TASKS + TRAINING_ONLY_SOURCES

Role = Literal["train", "validation", "final_eval", "harness_only"]
ROLES: tuple[str, ...] = get_args(Role)
HELD_OUT_ROLES: tuple[str, ...] = ("validation", "final_eval")

ValidationKind = Literal["fixed_final_checkpoint", "training_carve_out", "official_split"]
_VALIDATION_KINDS = frozenset(get_args(ValidationKind))
CARVE_OUT_METHOD = "sha256-threshold-v1"
_CARVE_OUT_TAG = "prism-carve-out-v1"

OverlapKind = Literal["parent", "fingerprint", "time_window"]
StatisticStatus = Literal["pass", "fail", "blocked"]
_STATISTIC_STATUSES = frozenset(get_args(StatisticStatus))

HARNESS_ONLY_PREFIX = "harness-only:"
NON_AUTHORITATIVE_SPLIT_LABELS = frozenset(
    {"unspecified", "unknown", "unlabeled", "unlabelled", "none", "null", "n/a", "na", "all"}
)

_ID_HEX = 24
_HEX64 = re.compile(r"[0-9a-f]{64}")
_SLUG = re.compile(r"[a-z][a-z0-9_]{0,63}")
_NAMESPACE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_NAMESPACED = re.compile(rf"[a-z][a-z0-9_]{{0,31}}:[0-9a-f]{{{_ID_HEX}}}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+=@-]{0,127}")
_DRIVE = re.compile(r"[A-Za-z]:[\\/]")
_ABSOLUTE_IN_TEXT = re.compile(r"(?:^|[\s'\"(\[=,;])(?:/|~|[A-Za-z]:[\\/]|\\\\)")


class SplitManifestError(ValueError):
    """A split manifest, one of its entries or a request against it is invalid."""


class ManifestIntegrityError(SplitManifestError):
    """A serialized manifest fails its digest, schema or canonical-form check."""


class ManifestOverwriteError(SplitManifestError):
    """Refused to replace an existing manifest file that holds different content."""


class SplitBlockedError(SplitManifestError):
    """The requested partition is BLOCKED, so it has no example IDs."""


class SplitLeakError(SplitManifestError):
    """Examples were used, or shared, across partitions that must stay separate."""


# --------------------------------------------------------------------------- validators


def _slug(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise SplitManifestError(f"{name} must be a lowercase slug [a-z][a-z0-9_]*; got {value!r}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value) or ".." in value.split("/"):
        raise SplitManifestError(
            f"{name} must be a label of at most 128 chars from [A-Za-z0-9_.:/+=@-] "
            f"with no '..' segment; got {value!r}"
        )
    return value


def _key(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 512
        or not value.isprintable()
    ):
        raise SplitManifestError(f"{name} must be a trimmed printable key of at most 512 chars")
    if (
        value.startswith(("/", "~", "\\"))
        or _DRIVE.match(value)
        or "\\" in value
        or ".." in value.split("/")
    ):
        raise SplitManifestError(f"{name} must be a relative key inside the data release")
    return value


def _detail(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 2000
        or not value.isprintable()
    ):
        raise SplitManifestError(f"{name} must be trimmed printable text of at most 2000 chars")
    if _ABSOLUTE_IN_TEXT.search(value):
        raise SplitManifestError(f"{name} must not contain absolute or home paths")
    return value


def _hex64(value: object, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise SplitManifestError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _namespaced(value: object, name: str) -> str:
    if not isinstance(value, str) or not _NAMESPACED.fullmatch(value):
        raise SplitManifestError(
            f"{name} must be an opaque '<namespace>:<{_ID_HEX} hex>' ID from "
            f"make_group_id or make_fingerprint; got {value!r}"
        )
    return value


def _count(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise SplitManifestError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: object, name: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SplitManifestError(f"{name} must be a finite int or float")
    return value


def _source(value: object, name: str = "task") -> str:
    if not isinstance(value, str) or value not in SOURCES:
        raise SplitManifestError(f"{name} must be one of {SOURCES}; got {value!r}")
    return value


def _role(value: object, name: str = "role") -> str:
    if not isinstance(value, str) or value not in ROLES:
        raise SplitManifestError(f"{name} must be one of {ROLES}; got {value!r}")
    return value


def _split_label(split: object, role: str, *, ready: bool) -> str:
    label = _label(split, "split")
    harness = label.startswith(HARNESS_ONLY_PREFIX)
    if role == "harness_only" and (not harness or label == HARNESS_ONLY_PREFIX):
        raise SplitManifestError(
            f"a harness_only split must be labelled {HARNESS_ONLY_PREFIX!r}<name> so it "
            "can never be presented as an upstream split"
        )
    if role != "harness_only" and harness:
        raise SplitManifestError(
            f"the {HARNESS_ONLY_PREFIX!r} label is reserved for harness_only partitions"
        )
    if ready and role in HELD_OUT_ROLES and label.lower() in NON_AUTHORITATIVE_SPLIT_LABELS:
        raise SplitManifestError(
            f"split label {label!r} is not authoritative; it can never be mapped to "
            f"{role}. Mark the partition BLOCKED instead"
        )
    return label


def _tuple_of(value: object, kind: type, name: str) -> tuple[Any, ...]:
    if not isinstance(value, tuple) or not all(isinstance(item, kind) for item in value):
        raise SplitManifestError(f"{name} must be a tuple of {kind.__name__}")
    return value


def _exact_keys(obj: object, keys: Iterable[str], name: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise ManifestIntegrityError(f"{name} must be a JSON object")
    expected = set(keys)
    if set(obj) != expected:
        missing = sorted(expected - set(obj))
        unknown = sorted(set(obj) - expected)
        raise ManifestIntegrityError(f"{name} fields differ: missing {missing}, unknown {unknown}")
    return obj


def _list(obj: object, name: str) -> list[Any]:
    if not isinstance(obj, list):
        raise ManifestIntegrityError(f"{name} must be a JSON array")
    return obj


# --------------------------------------------------------------------------- canonical JSON and IDs


def canonical_json(value: object) -> bytes:
    """Return the canonical JSON bytes used for manifest files and digests.

    Keys are sorted, separators are compact, output is ASCII and NaN or
    infinities are refused, so equal content always gives equal bytes.
    """
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise SplitManifestError(f"value is not canonical JSON: {exc}") from exc
    return text.encode("ascii")


def content_digest(value: object) -> str:
    """Return the SHA-256 hex digest of ``canonical_json(value)``."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _parts(parts: tuple[object, ...], name: str) -> None:
    if not parts:
        raise SplitManifestError(f"{name} needs at least one identifying part")
    for part in parts:
        if type(part) not in (str, int):
            raise SplitManifestError(f"{name} parts must be str or int; got {type(part).__name__}")


def make_example_id(task: str, *parts: str | int) -> str:
    """Return the stable opaque example ID ``"<task>:<24 hex>"``.

    ``parts`` identify the example inside the pinned data release, for example
    the upstream split, shard key and row key, or an upstream example ID. The
    same parts always give the same ID, and the ID reveals nothing about them.
    """
    _source(task)
    _parts(parts, "make_example_id")
    return f"{task}:{content_digest(['example', task, *parts])[:_ID_HEX]}"


def make_group_id(namespace: str, *parts: str | int) -> str:
    """Return an opaque parent/group or series ID ``"<namespace>:<24 hex>"``.

    Use one namespace per kind of source entity (for example ``material`` for
    ALM structures). Related tasks that share an entity must use the same
    namespace and parts, so shared parents are detected across tasks.
    """
    if not isinstance(namespace, str) or not _NAMESPACE.fullmatch(namespace):
        raise SplitManifestError(f"namespace must be a short lowercase slug; got {namespace!r}")
    _parts(parts, "make_group_id")
    return f"{namespace}:{content_digest(['group', namespace, *parts])[:_ID_HEX]}"


def make_fingerprint(namespace: str, payload: object) -> str:
    """Return an opaque structure fingerprint ``"<namespace>:<24 hex>"``.

    ``payload`` is the canonical, JSON-serializable form of the structure; two
    records whose payloads are equal get the same fingerprint.
    """
    if not isinstance(namespace, str) or not _NAMESPACE.fullmatch(namespace):
        raise SplitManifestError(f"namespace must be a short lowercase slug; got {namespace!r}")
    return f"{namespace}:{content_digest(['fingerprint', namespace, payload])[:_ID_HEX]}"


# --------------------------------------------------------------------------- entries


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """Half-open window ``[start, end)`` over one series, for overlap checks."""

    series: str
    start: float | int
    end: float | int

    def __post_init__(self) -> None:
        _namespaced(self.series, "time_window.series")
        _number(self.start, "time_window.start")
        _number(self.end, "time_window.end")
        if not self.start < self.end:
            raise SplitManifestError("time_window must satisfy start < end")

    def overlaps(self, other: TimeWindow) -> bool:
        """Return whether both windows cover a common instant of the same series."""
        return self.series == other.series and self.start < other.end and other.start < self.end

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {"series": self.series, "start": self.start, "end": self.end}

    @classmethod
    def from_dict(cls, obj: object) -> TimeWindow:
        """Rebuild a window from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("series", "start", "end"), "time_window")
        return cls(data["series"], data["start"], data["end"])


@dataclass(frozen=True, slots=True)
class SplitRecord:
    """One example of one task, with its upstream (reference) split assignment.

    ``split`` is the official upstream split name, verbatim; ``role`` is how the
    benchmark uses it. ``source_digest`` is None for a source-free example.
    ``shard_key``, ``row_key`` and ``cache_key`` locate the example in the data
    release and its feature cache; they are private and never enter the
    public view.
    """

    example_id: str
    task: str
    split: str
    role: str
    bucket: str
    parent_id: str
    source: str
    shard_key: str
    row_key: str
    source_digest: str | None
    target_digest: str
    prompt_version: str
    preprocessing: str
    cache_key: str | None = None
    fingerprints: tuple[str, ...] = ()
    time_window: TimeWindow | None = None

    def __post_init__(self) -> None:
        _source(self.task)
        if not isinstance(self.example_id, str) or not re.fullmatch(
            rf"{self.task}:[0-9a-f]{{{_ID_HEX}}}", self.example_id
        ):
            raise SplitManifestError(
                f"example_id must be the opaque make_example_id({self.task!r}, ...) ID; "
                f"got {self.example_id!r}"
            )
        _role(self.role)
        _split_label(self.split, self.role, ready=True)
        _label(self.bucket, "bucket")
        _namespaced(self.parent_id, "parent_id")
        _slug(self.source, "source")
        _key(self.shard_key, "shard_key")
        _key(self.row_key, "row_key")
        if self.cache_key is not None:
            _key(self.cache_key, "cache_key")
        if self.source_digest is not None:
            _hex64(self.source_digest, "source_digest")
        _hex64(self.target_digest, "target_digest")
        _label(self.prompt_version, "prompt_version")
        _label(self.preprocessing, "preprocessing")
        fingerprints = _tuple_of(self.fingerprints, str, "fingerprints")
        for fingerprint in fingerprints:
            _namespaced(fingerprint, "fingerprints")
        if len(set(fingerprints)) != len(fingerprints):
            raise SplitManifestError("fingerprints must be distinct")
        object.__setattr__(self, "fingerprints", tuple(sorted(fingerprints)))
        if self.time_window is not None and not isinstance(self.time_window, TimeWindow):
            raise SplitManifestError("time_window must be a TimeWindow or None")

    @property
    def source_free(self) -> bool:
        """Whether the example has no source input (for example an unconditional edit)."""
        return self.source_digest is None

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "example_id": self.example_id,
            "task": self.task,
            "split": self.split,
            "role": self.role,
            "bucket": self.bucket,
            "parent_id": self.parent_id,
            "source": self.source,
            "shard_key": self.shard_key,
            "row_key": self.row_key,
            "cache_key": self.cache_key,
            "source_digest": self.source_digest,
            "target_digest": self.target_digest,
            "prompt_version": self.prompt_version,
            "preprocessing": self.preprocessing,
            "fingerprints": list(self.fingerprints),
            "time_window": None if self.time_window is None else self.time_window.to_dict(),
        }

    @classmethod
    def from_dict(cls, obj: object) -> SplitRecord:
        """Rebuild a record from :meth:`to_dict` output, refusing unknown fields."""
        data = _exact_keys(obj, _RECORD_FIELDS, "record")
        window = data["time_window"]
        return cls(
            example_id=data["example_id"],
            task=data["task"],
            split=data["split"],
            role=data["role"],
            bucket=data["bucket"],
            parent_id=data["parent_id"],
            source=data["source"],
            shard_key=data["shard_key"],
            row_key=data["row_key"],
            cache_key=data["cache_key"],
            source_digest=data["source_digest"],
            target_digest=data["target_digest"],
            prompt_version=data["prompt_version"],
            preprocessing=data["preprocessing"],
            fingerprints=tuple(_list(data["fingerprints"], "fingerprints")),
            time_window=None if window is None else TimeWindow.from_dict(window),
        )


_RECORD_FIELDS = (
    "example_id",
    "task",
    "split",
    "role",
    "bucket",
    "parent_id",
    "source",
    "shard_key",
    "row_key",
    "cache_key",
    "source_digest",
    "target_digest",
    "prompt_version",
    "preprocessing",
    "fingerprints",
    "time_window",
)


@dataclass(frozen=True, slots=True)
class Exclusion:
    """An upstream example that a loader excludes from a split, with its reason code.

    ``related_id`` names the record that caused the exclusion, for example the
    ALM Edit ``eval`` row whose row ID or target fingerprint a training row
    shares.
    """

    example_id: str
    task: str
    split: str
    bucket: str
    code: str
    related_id: str | None = None

    def __post_init__(self) -> None:
        _source(self.task)
        if not isinstance(self.example_id, str) or not re.fullmatch(
            rf"{self.task}:[0-9a-f]{{{_ID_HEX}}}", self.example_id
        ):
            raise SplitManifestError("exclusion example_id must be an opaque ID of its task")
        _label(self.split, "exclusion split")
        _label(self.bucket, "exclusion bucket")
        _slug(self.code, "exclusion code")
        if self.related_id is not None and not re.fullmatch(
            rf"[a-z_0-9]+:[0-9a-f]{{{_ID_HEX}}}", self.related_id
        ):
            raise SplitManifestError("exclusion related_id must be an opaque example ID")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "example_id": self.example_id,
            "task": self.task,
            "split": self.split,
            "bucket": self.bucket,
            "code": self.code,
            "related_id": self.related_id,
        }

    @classmethod
    def from_dict(cls, obj: object) -> Exclusion:
        """Rebuild an exclusion from :meth:`to_dict` output."""
        data = _exact_keys(
            obj, ("example_id", "task", "split", "bucket", "code", "related_id"), "exclusion"
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Correction:
    """An explicit, reasoned exclusion applied on top of the reference split.

    The record keeps its reference assignment; only the corrected view (the
    default for queries) drops it.
    """

    example_id: str
    code: str

    def __post_init__(self) -> None:
        if not isinstance(self.example_id, str) or not re.fullmatch(
            rf"[a-z_0-9]+:[0-9a-f]{{{_ID_HEX}}}", self.example_id
        ):
            raise SplitManifestError("correction example_id must be an opaque example ID")
        _slug(self.code, "correction code")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {"example_id": self.example_id, "code": self.code}

    @classmethod
    def from_dict(cls, obj: object) -> Correction:
        """Rebuild a correction from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("example_id", "code"), "correction")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Blocker:
    """Why a partition is BLOCKED: a public reason code and a private detail."""

    code: str
    detail: str

    def __post_init__(self) -> None:
        _slug(self.code, "blocker code")
        _detail(self.detail, "blocker detail")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {"code": self.code, "detail": self.detail}

    @classmethod
    def from_dict(cls, obj: object) -> Blocker:
        """Rebuild a blocker from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("code", "detail"), "blocker")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Partition:
    """One role of one task: its official split name and ready or BLOCKED state."""

    role: str
    split: str
    blocker: Blocker | None = None

    def __post_init__(self) -> None:
        _role(self.role)
        _split_label(self.split, self.role, ready=self.blocker is None)
        if self.blocker is not None and not isinstance(self.blocker, Blocker):
            raise SplitManifestError("partition blocker must be a Blocker or None")

    @property
    def ready(self) -> bool:
        """Whether the partition holds examples (it is not BLOCKED)."""
        return self.blocker is None

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "role": self.role,
            "split": self.split,
            "blocker": None if self.blocker is None else self.blocker.to_dict(),
        }

    @classmethod
    def from_dict(cls, obj: object) -> Partition:
        """Rebuild a partition from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("role", "split", "blocker"), "partition")
        blocker = data["blocker"]
        return cls(
            data["role"], data["split"], None if blocker is None else Blocker.from_dict(blocker)
        )


@dataclass(frozen=True, slots=True)
class ValidationPolicy:
    """How a task gets validation examples (one policy, shared by every arm).

    ``fixed_final_checkpoint``: no validation partition; the primary run scores
    the fixed final checkpoint. ``training_carve_out``: whole training groups
    selected by :func:`carve_out_selects` (seeded, documented, training data
    only) form the validation partition. ``official_split``: an upstream
    validation partition distinct from the final evaluation partition.
    """

    kind: str = "fixed_final_checkpoint"
    seed: int | None = None
    fraction: float | None = None
    method: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALIDATION_KINDS:
            raise SplitManifestError(f"validation kind must be one of {sorted(_VALIDATION_KINDS)}")
        if self.kind == "training_carve_out":
            _count(self.seed, "carve-out seed")
            if type(self.fraction) is not float or not 0.0 < self.fraction < 1.0:
                raise SplitManifestError("carve-out fraction must be a float in (0, 1)")
            if self.method != CARVE_OUT_METHOD:
                raise SplitManifestError(f"carve-out method must be {CARVE_OUT_METHOD!r}")
        elif (self.seed, self.fraction, self.method) != (None, None, None):
            raise SplitManifestError(f"{self.kind} takes no seed, fraction or method")

    @classmethod
    def carve_out(cls, seed: int, fraction: float) -> ValidationPolicy:
        """Return the documented training-only carve-out policy."""
        return cls("training_carve_out", seed, fraction, CARVE_OUT_METHOD)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "kind": self.kind,
            "seed": self.seed,
            "fraction": self.fraction,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, obj: object) -> ValidationPolicy:
        """Rebuild a policy from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("kind", "seed", "fraction", "method"), "validation")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class TaskEntry:
    """The partitions and validation policy of one task or training source.

    A scored task needs a ``train`` and a ``final_eval`` partition (either may
    be BLOCKED); a task without authoritative held-out IDs has a BLOCKED
    ``final_eval`` partition and may add a ``harness_only`` partition.
    """

    task: str
    partitions: tuple[Partition, ...]
    validation: ValidationPolicy = field(default_factory=ValidationPolicy)

    def __post_init__(self) -> None:
        _source(self.task)
        partitions = _tuple_of(self.partitions, Partition, "partitions")
        roles = [partition.role for partition in partitions]
        if len(set(roles)) != len(roles):
            raise SplitManifestError(f"{self.task} lists a role twice: {roles}")
        object.__setattr__(
            self, "partitions", tuple(sorted(partitions, key=lambda p: ROLES.index(p.role)))
        )
        if not isinstance(self.validation, ValidationPolicy):
            raise SplitManifestError("validation must be a ValidationPolicy")
        train = self.partition("train")
        if train is None:
            raise SplitManifestError(f"{self.task} needs a train partition (it may be BLOCKED)")
        final = self.partition("final_eval")
        if self.task in SCORED_TASKS and final is None:
            raise SplitManifestError(
                f"{self.task} needs a final_eval partition; mark it BLOCKED when no "
                "authoritative held-out IDs exist"
            )
        validation = self.partition("validation")
        kind = self.validation.kind
        if kind == "fixed_final_checkpoint" and validation is not None:
            raise SplitManifestError(f"{self.task}: fixed_final_checkpoint has no validation")
        if kind != "fixed_final_checkpoint" and validation is None:
            raise SplitManifestError(f"{self.task}: {kind} needs a validation partition")
        if kind == "training_carve_out" and validation is not None:
            if validation.split != train.split or not train.ready:
                raise SplitManifestError(
                    f"{self.task}: a carve-out validation partition comes from the ready "
                    "train split and keeps its official name"
                )
        if kind == "official_split" and validation is not None:
            if validation.split == train.split or (
                final is not None and validation.split == final.split
            ):
                raise SplitManifestError(
                    f"{self.task}: an official validation split differs from train and final_eval"
                )
        if final is not None and final.ready and train.ready and final.split == train.split:
            raise SplitManifestError(f"{self.task}: final_eval and train name the same split")

    def partition(self, role: str) -> Partition | None:
        """Return the partition for ``role``, or None when the task has none."""
        for partition in self.partitions:
            if partition.role == role:
                return partition
        return None

    @property
    def blockers(self) -> tuple[tuple[str, Blocker], ...]:
        """Return ``(role, blocker)`` for every BLOCKED partition."""
        return tuple((p.role, p.blocker) for p in self.partitions if p.blocker is not None)

    @property
    def status(self) -> str:
        """Return ``"ready"``, or ``"blocked"`` when any partition is BLOCKED.

        A blocked task is BLOCKED for PR #21 parity; its ready partitions can
        still be inspected.
        """
        return "blocked" if self.blockers else "ready"

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "task": self.task,
            "partitions": [p.to_dict() for p in self.partitions],
            "validation": self.validation.to_dict(),
        }

    @classmethod
    def from_dict(cls, obj: object) -> TaskEntry:
        """Rebuild an entry from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("task", "partitions", "validation"), "task entry")
        return cls(
            data["task"],
            tuple(Partition.from_dict(p) for p in _list(data["partitions"], "partitions")),
            ValidationPolicy.from_dict(data["validation"]),
        )


@dataclass(frozen=True, slots=True)
class SourceRevision:
    """A pinned data source: its revision and, when used, its feature-cache revision."""

    name: str
    revision: str
    cache_revision: str | None = None

    def __post_init__(self) -> None:
        _slug(self.name, "source name")
        _label(self.revision, "source revision")
        if self.cache_revision is not None:
            _label(self.cache_revision, "cache revision")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {"name": self.name, "revision": self.revision, "cache_revision": self.cache_revision}

    @classmethod
    def from_dict(cls, obj: object) -> SourceRevision:
        """Rebuild a source from :meth:`to_dict` output."""
        data = _exact_keys(obj, ("name", "revision", "cache_revision"), "source")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class StatisticCheck:
    """The outcome of checking a fitted preprocessing statistic against training data.

    ``fit_ids_digest`` is the :func:`assert_training_only` digest of the rows
    the statistic was refitted on; ``max_abs_error`` compares the refit with
    the value PR #21 pins. A check that needs the real data and has not run is
    ``blocked``.
    """

    task: str
    name: str
    status: str
    code: str
    n_examples: int = 0
    fit_ids_digest: str | None = None
    max_abs_error: float | None = None

    def __post_init__(self) -> None:
        _source(self.task)
        _label(self.name, "statistic name")
        if self.status not in _STATISTIC_STATUSES:
            raise SplitManifestError(
                f"statistic status must be one of {sorted(_STATISTIC_STATUSES)}"
            )
        _slug(self.code, "statistic code")
        _count(self.n_examples, "n_examples")
        if self.fit_ids_digest is not None:
            _hex64(self.fit_ids_digest, "fit_ids_digest")
        if self.max_abs_error is not None:
            _number(self.max_abs_error, "max_abs_error")
        if self.status != "blocked" and (self.fit_ids_digest is None or self.n_examples < 1):
            raise SplitManifestError("a run statistic check records its fit rows")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form."""
        return {
            "task": self.task,
            "name": self.name,
            "status": self.status,
            "code": self.code,
            "n_examples": self.n_examples,
            "fit_ids_digest": self.fit_ids_digest,
            "max_abs_error": self.max_abs_error,
        }

    @classmethod
    def from_dict(cls, obj: object) -> StatisticCheck:
        """Rebuild a check from :meth:`to_dict` output."""
        data = _exact_keys(
            obj,
            ("task", "name", "status", "code", "n_examples", "fit_ids_digest", "max_abs_error"),
            "statistic",
        )
        return cls(**data)


# --------------------------------------------------------------------------- carve-out


def carve_out_selects(seed: int, fraction: float, parent_id: str) -> bool:
    """Return whether the documented carve-out moves group ``parent_id`` to validation.

    Rule ``sha256-threshold-v1``: hash the UTF-8 text
    ``"prism-carve-out-v1|<seed>|<parent_id>"`` with SHA-256, read its first 16
    hex digits as an unsigned integer ``u`` and select the group when
    ``u < floor(fraction * 2**64)``. The choice depends only on the seed, the
    fraction and the group ID, so related tasks that share group IDs and the
    policy carve out the same groups; all arms share it through the manifest.
    """
    _count(seed, "carve-out seed")
    _namespaced(parent_id, "parent_id")
    digest = hashlib.sha256(f"{_CARVE_OUT_TAG}|{seed}|{parent_id}".encode()).hexdigest()
    return int(digest[:16], 16) < math.floor(fraction * 2**64)


def carve_out_validation(
    records: Iterable[SplitRecord], policy: ValidationPolicy
) -> tuple[SplitRecord, ...]:
    """Move every training record whose group the policy selects to ``validation``.

    Whole groups move, so validation never shares a parent with training. The
    records keep their official split name.
    """
    if policy.kind != "training_carve_out":
        raise SplitManifestError("carve_out_validation needs a training_carve_out policy")
    assert policy.seed is not None and policy.fraction is not None
    out = []
    for record in records:
        if record.role == "train" and carve_out_selects(
            policy.seed, policy.fraction, record.parent_id
        ):
            out.append(replace(record, role="validation"))
        else:
            out.append(record)
    return tuple(out)


# --------------------------------------------------------------------------- manifest


@dataclass(frozen=True, eq=False, repr=False)
class SplitManifest:
    """The immutable, versioned split manifest for one pinned data release.

    Construction sorts every collection canonically, validates all
    cross-references and computes :attr:`digest`. Queries default to the
    corrected view (reference records minus explicit corrections).
    """

    release: str
    sources: tuple[SourceRevision, ...]
    tasks: tuple[TaskEntry, ...]
    records: tuple[SplitRecord, ...]
    exclusions: tuple[Exclusion, ...] = ()
    corrections: tuple[Correction, ...] = ()
    statistics: tuple[StatisticCheck, ...] = ()
    digest: str = field(init=False)
    # The digest of the same manifest with no statistic checks. Fit digests bind
    # to it, so recording a check never changes the digest the check names.
    split_digest: str = field(init=False)
    _index: Mapping[str, SplitRecord] = field(init=False, repr=False)
    _corrected: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _label(self.release, "release")
        ordered = {
            "sources": sorted(
                _tuple_of(self.sources, SourceRevision, "sources"), key=lambda s: s.name
            ),
            "tasks": sorted(
                _tuple_of(self.tasks, TaskEntry, "tasks"), key=lambda t: SOURCES.index(t.task)
            ),
            "records": sorted(
                _tuple_of(self.records, SplitRecord, "records"), key=lambda r: r.example_id
            ),
            "exclusions": sorted(
                _tuple_of(self.exclusions, Exclusion, "exclusions"), key=lambda e: e.example_id
            ),
            "corrections": sorted(
                _tuple_of(self.corrections, Correction, "corrections"),
                key=lambda c: c.example_id,
            ),
            "statistics": sorted(
                _tuple_of(self.statistics, StatisticCheck, "statistics"),
                key=lambda s: (SOURCES.index(s.task), s.name),
            ),
        }
        for name, items in ordered.items():
            object.__setattr__(self, name, tuple(items))
        self._validate()
        body = self.body()
        digest = content_digest(body)
        object.__setattr__(self, "digest", digest)
        object.__setattr__(
            self,
            "split_digest",
            content_digest({**body, "statistics": []}) if self.statistics else digest,
        )

    def __repr__(self) -> str:
        return (
            f"SplitManifest(release={self.release!r}, digest={self.digest[:12]}..., "
            f"tasks={len(self.tasks)}, records={len(self.records)})"
        )

    def _validate(self) -> None:
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise SplitManifestError("source names must be unique")
        entries: dict[str, TaskEntry] = {}
        for entry in self.tasks:
            if entry.task in entries:
                raise SplitManifestError(f"task {entry.task} is listed twice")
            entries[entry.task] = entry
        index: dict[str, SplitRecord] = {}
        for record in self.records:
            if record.example_id in index:
                raise SplitManifestError(f"duplicate example_id {record.example_id}")
            index[record.example_id] = record
            entry = entries.get(record.task)
            if entry is None:
                raise SplitManifestError(f"record task {record.task} has no task entry")
            if record.source not in names:
                raise SplitManifestError(f"record source {record.source!r} is not declared")
            partition = entry.partition(record.role)
            if partition is None:
                raise SplitManifestError(f"{record.task} has no {record.role} partition")
            if not partition.ready:
                raise SplitManifestError(
                    f"{record.task} {record.role} is BLOCKED and must hold no records"
                )
            if partition.split != record.split:
                raise SplitManifestError(
                    f"{record.example_id}: split {record.split!r} differs from the "
                    f"{record.role} partition split {partition.split!r}"
                )
        counts = Counter((record.task, record.role) for record in self.records)
        for entry in self.tasks:
            for partition in entry.partitions:
                if partition.ready and counts[(entry.task, partition.role)] == 0:
                    raise SplitManifestError(
                        f"{entry.task} {partition.role} is ready but empty; represent a "
                        "missing partition as BLOCKED, never as an empty split"
                    )
            if entry.validation.kind == "training_carve_out":
                self._verify_carve_out(entry)
        excluded: set[str] = set()
        for exclusion in self.exclusions:
            if exclusion.example_id in index or exclusion.example_id in excluded:
                raise SplitManifestError(
                    f"exclusion {exclusion.example_id} duplicates a record or exclusion"
                )
            excluded.add(exclusion.example_id)
            if exclusion.task not in entries:
                raise SplitManifestError(f"exclusion task {exclusion.task} has no task entry")
            if exclusion.related_id is not None and exclusion.related_id not in index:
                raise SplitManifestError(f"exclusion related_id {exclusion.related_id} is unknown")
        corrected: set[str] = set()
        for correction in self.corrections:
            if correction.example_id not in index or correction.example_id in corrected:
                raise SplitManifestError(
                    f"correction {correction.example_id} must name one record once"
                )
            corrected.add(correction.example_id)
        checks = set()
        for check in self.statistics:
            if check.task not in entries or (check.task, check.name) in checks:
                raise SplitManifestError(f"statistic {check.task}/{check.name} is invalid")
            checks.add((check.task, check.name))
        object.__setattr__(self, "_index", MappingProxyType(index))
        object.__setattr__(self, "_corrected", frozenset(corrected))

    def _verify_carve_out(self, entry: TaskEntry) -> None:
        policy = entry.validation
        assert policy.seed is not None and policy.fraction is not None
        train = {r.parent_id for r in self.records if r.task == entry.task and r.role == "train"}
        held = {
            r.parent_id for r in self.records if r.task == entry.task and r.role == "validation"
        }
        selected = {p for p in train | held if carve_out_selects(policy.seed, policy.fraction, p)}
        if held != selected or train & selected:
            raise SplitManifestError(
                f"{entry.task}: the validation partition does not follow {CARVE_OUT_METHOD} "
                f"with seed {policy.seed} and fraction {policy.fraction}"
            )

    # ------------------------------------------------------------------ serialization

    def body(self) -> dict[str, Any]:
        """Return the canonical JSON body (everything the digest covers)."""
        return {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "release": self.release,
            "sources": [source.to_dict() for source in self.sources],
            "tasks": [entry.to_dict() for entry in self.tasks],
            "records": [record.to_dict() for record in self.records],
            "exclusions": [exclusion.to_dict() for exclusion in self.exclusions],
            "corrections": [correction.to_dict() for correction in self.corrections],
            "statistics": [check.to_dict() for check in self.statistics],
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the body plus its ``digest``: the manifest file content."""
        return {**self.body(), "digest": self.digest}

    @classmethod
    def from_body(cls, body: Mapping[str, Any]) -> SplitManifest:
        """Build a manifest from a body, refusing unknown fields or another schema."""
        data = _exact_keys(dict(body), _BODY_FIELDS, "manifest")
        if data["schema"] != SCHEMA_NAME:
            raise ManifestIntegrityError(f"not a split manifest: schema {data['schema']!r}")
        if data["schema_version"] != SCHEMA_VERSION:
            raise ManifestIntegrityError(
                f"split manifest schema_version {data['schema_version']!r} is not "
                f"{SCHEMA_VERSION}; rebuild it with this version of the builder"
            )
        return cls(
            release=data["release"],
            sources=tuple(SourceRevision.from_dict(s) for s in _list(data["sources"], "sources")),
            tasks=tuple(TaskEntry.from_dict(t) for t in _list(data["tasks"], "tasks")),
            records=tuple(SplitRecord.from_dict(r) for r in _list(data["records"], "records")),
            exclusions=tuple(
                Exclusion.from_dict(e) for e in _list(data["exclusions"], "exclusions")
            ),
            corrections=tuple(
                Correction.from_dict(c) for c in _list(data["corrections"], "corrections")
            ),
            statistics=tuple(
                StatisticCheck.from_dict(s) for s in _list(data["statistics"], "statistics")
            ),
        )

    # ------------------------------------------------------------------ queries

    def task_entry(self, task: str) -> TaskEntry:
        """Return the entry of ``task``; raise when the manifest does not cover it."""
        for entry in self.tasks:
            if entry.task == task:
                return entry
        raise SplitManifestError(f"the manifest does not cover task {task!r}")

    def record(self, example_id: str) -> SplitRecord:
        """Return the reference record of ``example_id``."""
        try:
            return self._index[example_id]
        except KeyError:
            raise SplitManifestError(f"unknown example_id {example_id!r}") from None

    def is_corrected(self, example_id: str) -> bool:
        """Return whether a correction excludes ``example_id`` from the corrected view."""
        self.record(example_id)
        return example_id in self._corrected

    def records_for(
        self, task: str | None = None, role: str | None = None, *, corrected: bool = True
    ) -> tuple[SplitRecord, ...]:
        """Return records (sorted by example ID), optionally filtered by task and role."""
        if task is not None:
            _source(task)
        if role is not None:
            _role(role)
        return tuple(
            record
            for record in self.records
            if (task is None or record.task == task)
            and (role is None or record.role == role)
            and not (corrected and record.example_id in self._corrected)
        )

    def example_ids(self, task: str, role: str, *, corrected: bool = True) -> tuple[str, ...]:
        """Return the sorted example IDs of one partition.

        Raises :class:`SplitBlockedError` when the partition is BLOCKED (or every
        example was corrected away) and :class:`SplitManifestError` when the task
        has no such partition.
        """
        partition = self.task_entry(task).partition(_role(role))
        if partition is None:
            raise SplitManifestError(f"{task} has no {role} partition")
        if partition.blocker is not None:
            raise SplitBlockedError(
                f"{task} {role} ({partition.split}) is BLOCKED: {partition.blocker.code}"
            )
        ids = tuple(r.example_id for r in self.records_for(task, role, corrected=corrected))
        if not ids:
            raise SplitBlockedError(f"{task} {role}: every example was excluded by corrections")
        return ids

    def final_eval_ids(self, task: str) -> tuple[str, ...]:
        """Return the official held-out IDs reserved for final scoring of ``task``.

        Never returns harness-only IDs; raises :class:`SplitBlockedError` when the
        task has no authoritative held-out IDs.
        """
        if task not in SCORED_TASKS:
            raise SplitManifestError(f"{task!r} is not a scored task")
        return self.example_ids(task, "final_eval")

    def harness_ids(self, task: str) -> tuple[str, ...]:
        """Return the IDs of a ``harness-only:`` common split (never an upstream split)."""
        return self.example_ids(task, "harness_only")

    def partition_digest(self, task: str, role: str, *, corrected: bool = True) -> str:
        """Return the digest of one partition's full records, for run provenance.

        It covers every field of every record in the partition (IDs, keys,
        cache rows and digests), so a single swapped cache row changes it, and
        it does not change when other partitions change. Raises like
        :meth:`example_ids` when the partition is BLOCKED.
        """
        self.example_ids(task, role, corrected=corrected)
        records = self.records_for(task, role, corrected=corrected)
        return content_digest(["partition", task, role, [r.to_dict() for r in records]])

    def group_of(self, example_id: str) -> str:
        """Return the parent/group ID of ``example_id`` (the bootstrap cluster)."""
        return self.record(example_id).parent_id


_BODY_FIELDS = (
    "schema",
    "schema_version",
    "release",
    "sources",
    "tasks",
    "records",
    "exclusions",
    "corrections",
    "statistics",
)


# --------------------------------------------------------------------------- files


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ManifestIntegrityError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _no_constants(name: str) -> None:
    raise ManifestIntegrityError(f"JSON constant {name} is not allowed")


def dumps_manifest(manifest: SplitManifest) -> bytes:
    """Return the canonical file bytes of ``manifest`` (with a trailing newline)."""
    return canonical_json(manifest.to_dict()) + b"\n"


def loads_manifest(data: bytes | str, *, expected_digest: str | None = None) -> SplitManifest:
    """Parse manifest bytes, verifying the digest, schema and canonical form.

    Raises :class:`ManifestIntegrityError` when any record or field was edited
    (the digest no longer matches), when the content is not in canonical order,
    or when it differs from ``expected_digest``.
    """
    try:
        obj = json.loads(data, object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constants)
    except ValueError as exc:
        if isinstance(exc, ManifestIntegrityError):
            raise
        raise ManifestIntegrityError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict) or "digest" not in obj:
        raise ManifestIntegrityError("manifest must be a JSON object with a digest")
    recorded = obj.pop("digest")
    if not isinstance(recorded, str) or not _HEX64.fullmatch(recorded):
        raise ManifestIntegrityError("manifest digest must be a SHA-256 hex digest")
    if content_digest(obj) != recorded:
        raise ManifestIntegrityError(
            "manifest content does not match its digest: a record or field was edited"
        )
    try:
        manifest = SplitManifest.from_body(obj)
    except ManifestIntegrityError:
        raise
    except SplitManifestError as exc:
        raise ManifestIntegrityError(f"manifest content is invalid: {exc}") from exc
    if manifest.digest != recorded:
        raise ManifestIntegrityError("manifest content is not in canonical form")
    if expected_digest is not None and manifest.digest != expected_digest:
        raise ManifestIntegrityError(
            f"manifest digest {manifest.digest} differs from the pinned {expected_digest}"
        )
    return manifest


def load_manifest(
    path: str | os.PathLike[str], *, expected_digest: str | None = None
) -> SplitManifest:
    """Read and verify a manifest file (see :func:`loads_manifest`)."""
    return loads_manifest(Path(path).read_bytes(), expected_digest=expected_digest)


def write_manifest(path: str | os.PathLike[str], manifest: SplitManifest) -> bool:
    """Write ``manifest`` to ``path``; return False when the same content is already there.

    Raises :class:`ManifestOverwriteError` and leaves the file untouched when
    ``path`` already holds anything else. The write is atomic: a temporary
    file is hard-linked into place, so a concurrent writer cannot be clobbered.
    """
    target = Path(path)
    data = dumps_manifest(manifest)

    def same_content() -> bool:
        existing = target.read_bytes()
        if existing == data:
            return True
        try:
            return loads_manifest(existing).digest == manifest.digest
        except SplitManifestError:
            return False

    if target.exists():
        if same_content():
            return False
        raise ManifestOverwriteError(
            f"refusing to overwrite {target.name}: it holds a different manifest"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if same_content():
                return False
            raise ManifestOverwriteError(
                f"refusing to overwrite {target.name}: it holds a different manifest"
            ) from None
    finally:
        os.unlink(temporary)
    return True


# --------------------------------------------------------------------------- checks


@dataclass(frozen=True, slots=True)
class Overlap:
    """Examples in different roles that share a source-appropriate group.

    ``kind`` is ``parent`` (shared parent/group ID, also across tasks),
    ``fingerprint`` (duplicate structure) or ``time_window`` (intersecting
    windows of one series). ``key`` is the opaque shared ID or series.
    """

    kind: str
    key: str
    roles: tuple[str, ...]
    tasks: tuple[str, ...]
    example_ids: tuple[str, ...]

    @property
    def cross_task(self) -> bool:
        """Whether the overlap spans more than one task."""
        return len(self.tasks) > 1

    def to_dict(self) -> dict[str, Any]:
        """Return the public JSON form (opaque IDs only)."""
        return {
            "kind": self.kind,
            "key": self.key,
            "roles": list(self.roles),
            "tasks": list(self.tasks),
            "examples": len(self.example_ids),
            "example_ids": list(self.example_ids),
        }


def _overlap(kind: str, key: str, members: Iterable[SplitRecord]) -> Overlap:
    members = list(members)
    return Overlap(
        kind=kind,
        key=key,
        roles=tuple(sorted({r.role for r in members}, key=ROLES.index)),
        tasks=tuple(sorted({r.task for r in members}, key=SOURCES.index)),
        example_ids=tuple(sorted({r.example_id for r in members})),
    )


def _shared_key_overlaps(kind: str, pairs: Iterable[tuple[str, SplitRecord]]) -> list[Overlap]:
    groups: dict[str, list[SplitRecord]] = defaultdict(list)
    for key, record in pairs:
        groups[key].append(record)
    return [
        _overlap(kind, key, members)
        for key, members in groups.items()
        if len({record.role for record in members}) > 1
    ]


def _time_window_overlaps(records: Iterable[SplitRecord]) -> list[Overlap]:
    by_series: dict[str, list[tuple[TimeWindow, SplitRecord]]] = defaultdict(list)
    for record in records:
        if record.time_window is not None:
            by_series[record.time_window.series].append((record.time_window, record))
    out = []
    for series, members in by_series.items():
        members.sort(key=lambda item: (item[0].start, item[0].end, item[1].example_id))
        active: list[tuple[TimeWindow, SplitRecord]] = []
        involved: dict[str, SplitRecord] = {}
        for window, record in members:
            # Sorted by start: every window still active starts at or before this
            # one and ends after its start, so it intersects this window.
            active = [(w, a) for w, a in active if w.end > window.start]
            for _, other in active:
                if other.role != record.role:
                    involved[other.example_id] = other
                    involved[record.example_id] = record
            active.append((window, record))
        if involved:
            out.append(_overlap("time_window", series, involved.values()))
    return out


def check_disjointness(manifest: SplitManifest, *, corrected: bool = True) -> tuple[Overlap, ...]:
    """Return every cross-role overlap: shared parents, duplicate structures, time windows.

    Parent and fingerprint keys are compared across all tasks, so a parent
    shared by related tasks is found. Time windows overlap when their
    half-open intervals over one series intersect, not only when keys match.
    Overlaps are reported, never fixed.
    """
    records = manifest.records_for(corrected=corrected)
    overlaps = (
        _shared_key_overlaps("parent", ((r.parent_id, r) for r in records))
        + _shared_key_overlaps("fingerprint", ((fp, r) for r in records for fp in r.fingerprints))
        + _time_window_overlaps(records)
    )
    return tuple(sorted(overlaps, key=lambda o: (o.kind, o.key)))


def assert_disjoint(manifest: SplitManifest, *, corrected: bool = True) -> None:
    """Raise :class:`SplitLeakError` when :func:`check_disjointness` finds anything."""
    overlaps = check_disjointness(manifest, corrected=corrected)
    if overlaps:
        kinds = Counter(overlap.kind for overlap in overlaps)
        raise SplitLeakError(
            f"{len(overlaps)} cross-role overlaps ({dict(sorted(kinds.items()))}); "
            f"first: {overlaps[0].kind} {overlaps[0].key} in {overlaps[0].roles}"
        )


def assert_training_only(manifest: SplitManifest, task: str, example_ids: Iterable[str]) -> str:
    """Check that a fitted statistic used only training rows of ``task``.

    Every ID must be a training record of ``task`` in the corrected view.
    Returns the digest of the sorted distinct IDs bound to
    :attr:`SplitManifest.split_digest` (``fit_ids_digest``) and raises
    :class:`SplitLeakError` naming the offending rows otherwise.
    """
    _source(task)
    ids = sorted(set(example_ids))
    if not ids:
        raise SplitLeakError(f"a fitted statistic for {task} names no training rows")
    problems = []
    for example_id in ids:
        record = manifest._index.get(example_id)
        if record is None:
            problems.append(f"{example_id} is not in the manifest")
        elif record.task != task:
            problems.append(f"{example_id} belongs to {record.task}")
        elif record.role != "train":
            problems.append(f"{example_id} is a {record.role} row")
        elif example_id in manifest._corrected:
            problems.append(f"{example_id} is excluded by a correction")
    if problems:
        raise SplitLeakError(
            f"fitted statistics for {task} must use training data only; "
            f"{len(problems)} rows are not training rows: {'; '.join(problems[:5])}"
        )
    return content_digest(["fit", manifest.split_digest, task, ids])


def compare_statistics(
    pinned: Mapping[str, float],
    refit: Mapping[str, float],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[str, ...]:
    """Return mismatches between pinned PR #21 values and their training-split refit."""
    problems = []
    for key in sorted(set(pinned) | set(refit)):
        if key not in refit:
            problems.append(f"{key}: pinned but not refitted")
            continue
        if key not in pinned:
            problems.append(f"{key}: refitted but not pinned")
            continue
        expected, actual = float(pinned[key]), float(refit[key])
        if not (math.isfinite(expected) and math.isfinite(actual)) or abs(
            actual - expected
        ) > atol + rtol * abs(expected):
            problems.append(f"{key}: pinned {expected!r}, training split gives {actual!r}")
    return tuple(problems)


# --------------------------------------------------------------------------- reports


@dataclass(frozen=True, slots=True)
class SizeRow:
    """The number of examples (and source-free examples) in one task/role/split/bucket."""

    task: str
    role: str
    split: str
    bucket: str
    examples: int
    source_free: int

    def to_dict(self) -> dict[str, Any]:
        """Return the public JSON form."""
        return {
            "task": self.task,
            "role": self.role,
            "split": self.split,
            "bucket": self.bucket,
            "examples": self.examples,
            "source_free": self.source_free,
        }


def split_sizes(manifest: SplitManifest, *, corrected: bool = True) -> tuple[SizeRow, ...]:
    """Return split sizes per task, role, official split and bucket."""
    examples: Counter[tuple[str, str, str, str]] = Counter()
    source_free: Counter[tuple[str, str, str, str]] = Counter()
    for record in manifest.records_for(corrected=corrected):
        key = (record.task, record.role, record.split, record.bucket)
        examples[key] += 1
        source_free[key] += int(record.source_free)
    return tuple(
        SizeRow(*key, examples[key], source_free[key])
        for key in sorted(
            examples, key=lambda k: (SOURCES.index(k[0]), ROLES.index(k[1]), k[2], k[3])
        )
    )


def public_view(manifest: SplitManifest, *, include_records: bool = False) -> dict[str, Any]:
    """Return the shareable summary: opaque IDs, hashes, sizes and reason codes only.

    Shard, row and cache keys and blocker details are private and never
    included, so the view holds no raw text and no paths. With
    ``include_records`` each record contributes only its opaque IDs, role,
    split, bucket and digests.
    """
    overlaps = check_disjointness(manifest)
    reference_overlaps = (
        check_disjointness(manifest, corrected=False) if manifest.corrections else overlaps
    )
    exclusions: Counter[tuple[str, str, str, str]] = Counter(
        (e.task, e.split, e.bucket, e.code) for e in manifest.exclusions
    )
    corrections: Counter[tuple[str, str]] = Counter(
        (manifest.record(c.example_id).task, c.code) for c in manifest.corrections
    )
    tasks = []
    for entry in manifest.tasks:
        partitions = []
        for partition in entry.partitions:
            item: dict[str, Any] = {
                "role": partition.role,
                "split": partition.split,
                "status": "ready" if partition.ready else "BLOCKED",
                "reason": None if partition.blocker is None else partition.blocker.code,
                "upstream": partition.role != "harness_only",
            }
            if partition.ready:
                try:
                    item["partition_digest"] = manifest.partition_digest(entry.task, partition.role)
                except SplitBlockedError:
                    item.update(status="BLOCKED", reason="all_examples_corrected")
            partitions.append(item)
        tasks.append(
            {
                "task": entry.task,
                "status": "BLOCKED" if entry.status == "blocked" else "ready",
                "partitions": partitions,
                "validation": entry.validation.to_dict(),
            }
        )
    view: dict[str, Any] = {
        "schema": f"{SCHEMA_NAME}.public",
        "schema_version": SCHEMA_VERSION,
        "manifest_digest": manifest.digest,
        "release": manifest.release,
        "sources": [source.to_dict() for source in manifest.sources],
        "tasks": tasks,
        "blocked": [
            {"task": entry.task, "role": role, "reason": blocker.code}
            for entry in manifest.tasks
            for role, blocker in entry.blockers
        ],
        "sizes": [row.to_dict() for row in split_sizes(manifest)],
        "reference_sizes": [row.to_dict() for row in split_sizes(manifest, corrected=False)],
        "exclusions": [
            {"task": t, "split": s, "bucket": b, "code": c, "count": n}
            for (t, s, b, c), n in sorted(exclusions.items())
        ],
        "corrections": [
            {"task": t, "code": c, "count": n} for (t, c), n in sorted(corrections.items())
        ],
        "overlaps": [overlap.to_dict() for overlap in overlaps],
        "reference_overlaps": [overlap.to_dict() for overlap in reference_overlaps],
        "statistics": [check.to_dict() for check in manifest.statistics],
    }
    if include_records:
        view["records"] = [
            {
                "example_id": r.example_id,
                "task": r.task,
                "role": r.role,
                "split": r.split,
                "bucket": r.bucket,
                "parent_id": r.parent_id,
                "source_digest": r.source_digest,
                "target_digest": r.target_digest,
                "corrected": r.example_id in manifest._corrected,
            }
            for r in manifest.records
        ]
    return view
