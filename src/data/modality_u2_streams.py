"""Shared parts of the U2 streams for the modality tasks (ALM core, SciTS QA, KEGG QA).

Each task keeps its native reader (see ``alm_u2_stream``, ``scits_u2_stream`` and
``kegg_u2_stream``); this module holds what they share:

* ``row_fingerprint``: a content hash over the raw text and the bytes of every modality
  tensor, so two arms can be compared by content without per-example IDs;
* ``ModalityU2Stream``: one example per planned record for one task, built on the Tulu 3
  stream's per-rank iteration, resume and fingerprint-sidecar logic;
* ``CombinedStream``: routes planned records of several tasks to their streams;
* ``stream_from_options``: builds the streams from ``options.native_streams``.

Rows have the shape ``backend_train`` accepts: ``system``, ``user`` and ``answer`` are raw
text with the modality markers removed, and ``observations`` holds the raw modality input
(never precomputed features). ``UnifiedTransformer.observation_records`` runs those through
PRISM's library encoder and projector, as for the autoregressive arm.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from src.data.tulu3_u2_stream import Tulu3U2Stream, check_layout

FINGERPRINT_FILE = "u2_stream_{task}_rank{rank}.jsonl"
NATIVE_TASKS = ("alm_core", "scits_qa", "kegg_qa")


def _u2_markers() -> tuple[str, ...]:
    from src.backends.u2_adapter import _INPUT_MARKERS

    return tuple(_INPUT_MARKERS)


def has_u2_marker(*texts: str | None) -> bool:
    """Return whether any text holds a reserved U2 marker (U2's codec refuses those)."""
    markers = _u2_markers()
    return any(marker in text for text in texts if text for marker in markers)


def check_positive(name: str, value: Any, *, allow_none: bool = False) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive integer (or None if allowed)."""
    if value is None and allow_none:
        return
    if type(value) is not int or value < 1:
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be a positive integer{suffix}")


def _hash_value(digest: Any, value: Any) -> None:
    """Feed one observation input (tensors, mappings, sequences, scalars) into ``digest``."""
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().contiguous().reshape(-1)
        digest.update(f"T{value.dtype}{tuple(value.shape)}".encode())
        if flat.numel():
            digest.update(flat.view(torch.uint8).numpy().tobytes())
    elif isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value):
            digest.update(f"{key}=".encode())
            _hash_value(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, (list, tuple)):
        digest.update(b"[")
        for item in value:
            _hash_value(digest, item)
        digest.update(b"]")
    else:
        digest.update(json.dumps(value, sort_keys=True, default=str).encode())


def row_fingerprint(row: Mapping[str, Any]) -> str:
    """Return a stable hash of a row: the raw text plus the bytes of every modality tensor."""
    digest = hashlib.sha256()
    text = json.dumps(
        [row.get("system"), row["user"], row["answer"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest.update(text.encode("utf-8"))
    for spec in row.get("observations") or ():
        digest.update(f"|{spec['modality']}:{spec['turn']}:".encode())
        _hash_value(digest, spec["input"])
    return digest.hexdigest()[:32]


class _Lazy:
    """Build a per-rank dataset on first iteration (the stream creates one per rank)."""

    def __init__(self, factory: Callable[[], Iterable[Any]]) -> None:
        self._factory = factory
        self.dataset: Iterable[Any] | None = None

    def __iter__(self) -> Iterator[Any]:
        if self.dataset is None:
            self.dataset = self._factory()
        return iter(self.dataset)


class ModalityU2Stream(Tulu3U2Stream):
    """Example provider for one modality task: the next row of the rank's native stream.

    Same contract as ``Tulu3U2Stream``: the plan fixes the schedule, the content comes from
    the stream in order, one stream per reference rank (``lane % ranks``), the record's
    example ID is carried through and says nothing about the content, the per-rank file
    ``u2_stream_<task>_rank<r>.jsonl`` in ``trace_dir`` holds a content fingerprint per
    consumed example (text plus tensor bytes) with a chained hash, fresh run or resume
    follows :meth:`begin`, and :meth:`replace` serves the next row for a rejected one. Each
    entry also holds the running count of rows the dataset skipped (``skipped``: over a cap,
    a reserved marker, malformed) and, for a dataset that changes rows (SciTS), its running
    ``adjusted`` counters.

    ``factories[rank]()`` builds that rank's dataset on first use. Streams that are seeded but
    not rank-ordered (SciTS, KEGG) reproduce only for the same seed, shard layout and worker
    count: resume replays the stream and skips the rows already consumed.
    """

    def __init__(
        self,
        *,
        task: str,
        label: str,
        factories: Mapping[int, Callable[[], Iterable[Any]]],
        ranks: int,
        trace_dir: str | Path,
    ) -> None:
        check_positive("ranks", ranks)
        if set(factories) != set(range(ranks)):
            raise ValueError("factories must hold one dataset factory per rank")
        self.ranks = ranks
        self.tasks = (task,)
        self.label = label
        self.trace_dir = Path(trace_dir)
        self._lazy = {rank: _Lazy(factories[rank]) for rank in range(ranks)}
        self._datasets = self._lazy
        self._iters: dict[int, Iterator[Any]] = {}
        self._state: dict[int, dict[str, Any]] = {}

    def _path(self, rank: int) -> Path:
        return self.trace_dir / FINGERPRINT_FILE.format(task=self.tasks[0], rank=rank)

    def _reset(self) -> None:
        """Forget every rank's position and counters; datasets are rebuilt at the next load."""
        super()._reset()
        self._lazy = {rank: _Lazy(lazy._factory) for rank, lazy in self._lazy.items()}
        self._datasets = self._lazy

    def skip_counts(self) -> dict[str, int]:
        """Return the rows skipped so far, by reason, summed over ranks.

        That is the datasets' own skips plus the rows replaced through ``replace`` (for
        example ``over_positions``).
        """
        total: Counter[str] = Counter(super().skip_counts())
        for lazy in self._lazy.values():
            total.update(getattr(lazy.dataset, "skipped", {}) or {})
        return dict(total)

    def adjusted_counts(self) -> dict[str, int]:
        """Return the datasets' ``adjusted`` counters (rows they changed), summed over ranks."""
        total: Counter[str] = Counter()
        for lazy in self._lazy.values():
            total.update(getattr(lazy.dataset, "adjusted", {}) or {})
        return dict(total)

    def _skipped(self, rank: int) -> int:
        return sum((getattr(self._lazy[rank].dataset, "skipped", None) or {}).values())

    @staticmethod
    def _fingerprint(row: Mapping[str, Any]) -> str:
        return row_fingerprint(row)

    def _entry_counts(self, rank: int) -> dict[str, Any]:
        counts: dict[str, Any] = {"skipped": self._skipped(rank)}
        adjusted = getattr(self._lazy[rank].dataset, "adjusted", None)
        if adjusted:
            counts["adjusted"] = dict(sorted(adjusted.items()))
        return counts

    @staticmethod
    def _shape(record: Any, row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "example_id": record.example_id,
            "system": row.get("system"),
            "user": row["user"],
            "answer": row["answer"],
            "features": None,
            "observations": list(row["observations"]),
        }


class CombinedStream:
    """Route planned records to the stream that serves their task."""

    def __init__(self, streams: Sequence[Any]) -> None:
        by_task: dict[str, Any] = {}
        for stream in streams:
            for task in stream.tasks:
                if task in by_task:
                    raise ValueError(f"task {task!r} is served by two streams")
                by_task[task] = stream
        self._by_task = by_task
        self.tasks = tuple(by_task)

    def _streams(self) -> list[Any]:
        return list({id(s): s for s in self._by_task.values()}.values())

    def begin(
        self, start_window: int, plan: Any = None, cursors: Mapping[str, Any] | None = None
    ) -> None:
        """Pass the run's start window, plan and saved cursors to every stream.

        See ``Tulu3U2Stream.begin``: each stream checks its own files against the cursors it
        finds there. Every stream checks its files even when an earlier one fails; one
        ``ValueError`` lists the problems of all of them.
        """
        problems = []
        for stream in self._streams():
            try:
                if cursors is None:
                    stream.begin(start_window, plan)
                else:
                    stream.begin(start_window, plan, cursors)
            except ValueError as exc:
                problems.append(str(exc))
        if problems:
            raise ValueError("; ".join(problems))

    def cursors(self, rank: int) -> dict[str, dict[str, Any]]:
        """Return the cursors of rank ``rank`` in every stream, keyed by file name."""
        merged: dict[str, dict[str, Any]] = {}
        for stream in self._streams():
            merged.update(stream.cursors(rank))
        return merged

    def load(self, record: Any) -> dict[str, Any]:
        return self._by_task[record.source].load(record)  # type: ignore[no-any-return]

    def replace(self, record: Any, reason: str) -> dict[str, Any]:
        """Serve the next row of the record's stream in place of a rejected one."""
        return self._by_task[record.source].replace(record, reason)  # type: ignore[no-any-return]

    def skip_counts(self) -> dict[str, int]:
        total: Counter[str] = Counter()
        for stream in self._streams():
            if hasattr(stream, "skip_counts"):
                total.update(stream.skip_counts())
        return dict(total)

    def adjusted_counts(self) -> dict[str, int]:
        total: Counter[str] = Counter()
        for stream in self._streams():
            if hasattr(stream, "adjusted_counts"):
                total.update(stream.adjusted_counts())
        return dict(total)


def _require(options: Mapping[str, Any], key: str, task: str) -> Any:
    value = options.get(key)
    if value is None or value == "":
        raise ValueError(f"native_streams.{task}.{key} is required")
    return value


def _check_keys(task: str, options: Mapping[str, Any], allowed: frozenset[str]) -> None:
    if not isinstance(options, Mapping):
        raise ValueError(f"native_streams.{task} must be a mapping")
    unknown = sorted(set(options) - allowed - {"trace_dir"})
    if unknown:
        raise ValueError(f"unknown native_streams.{task} options: {unknown}")


def build_task_stream(task: str, options: Mapping[str, Any], config: Any) -> ModalityU2Stream:
    """Build the stream of one task from its ``native_streams`` entry and the workflow config."""
    ranks = config.ranks
    trace_dir = options.get("trace_dir") or Path(config.output_dir) / "stream_trace"
    if task == "alm_core":
        from src.data import alm_u2_stream as module
    elif task == "scits_qa":
        from src.data import scits_u2_stream as module
    elif task == "kegg_qa":
        from src.data import kegg_u2_stream as module
    else:
        raise ValueError(f"native_streams has no reader for task {task!r}; use {NATIVE_TASKS}")
    _check_keys(task, options, module.OPTION_KEYS)
    factories = module.factories_from_options(options, ranks=ranks)
    return ModalityU2Stream(
        task=task,
        label=module.LABEL,
        factories=factories,
        ranks=ranks,
        trace_dir=trace_dir,
    )


def stream_from_options(options: Mapping[str, Any], config: Any) -> CombinedStream:
    """Build the streams from ``options.native_streams`` (a mapping task -> its options)."""
    if not isinstance(options, Mapping) or not options:
        raise ValueError("options['native_streams'] must be a nonempty mapping")
    check_layout(config)
    streams = [build_task_stream(str(task), entry, config) for task, entry in options.items()]
    return CombinedStream(streams)
