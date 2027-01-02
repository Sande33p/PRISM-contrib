"""Tulu 3 rows as ``{system, user, answer}`` strings for the U2 text route.

U2 trains through PRISM's native Tulu 3 parquet reader, not through a new on-disk format
and not through per-example IDs. ``Tulu3U2Dataset`` subclasses ``Tulu3ParquetDataset``
(``src.data.omnimodal_builder``): it reuses the shard discovery, the rank and worker
partition (``_worker_partition``) and the eval-split hash (``assign_tulu3_split``), so a
rank sees the same rows in the same order as on the autoregressive path. Only the last
step differs: instead of OLMo token IDs it yields the strings U2's own text codec renders
and tokenizes.

Row mapping:

* the answer is the last assistant message;
* system messages that precede every user and assistant message become ``system``;
* every other message before the answer is folded into ``user``: a lone user message
  stays as it is, a longer history is written as ``User: ...`` / ``Assistant: ...`` blocks
  separated by blank lines;
* messages after the answer are dropped.

A row is skipped where the autoregressive path skips it for a reason that is not about
OLMo tokens: no assistant message, an empty assistant message, a malformed message, or a
crystal marker (the check is ``encode_tulu3_sft`` itself, run with a tokenizer that
returns no IDs). It is also skipped when no user text is left, when the text holds a
reserved U2 marker (U2's codec refuses those), or when it is longer than ``max_chars``
characters (an optional, conservative stand-in for U2's 768-position cap, which the
autoregressive ``max_length`` cannot express; the exact check stays in U2's compile step, and
the trainer replaces a row that fails it by the stream's next row, see ``replace``).

``Tulu3U2Stream`` serves one example per planned record for the arm workflow, without
looking at the record's example ID, and logs a content fingerprint per example in a
per-rank file so two arms can be compared by content.

On the U2 path Tulu 3 is the language-only task: its rows carry no observation and no
features, so while the U2 backbone is frozen they train nothing, and the U2 run configs leave
``text_lm`` out (``options.exclude_tasks``; a run that excludes it refuses a ``text_stream``
block at startup). A run that does train it reads it through ``stream_from_options``, which
builds the stream the trainers use and serves only ``text_lm`` records and only rows the frozen
split manifest holds as training rows: the ``train`` side of the eval hash, at the manifest's
fraction (``TULU3_EVAL_FRACTION``). Those option checks run when the stream is built, with the
run's provider, not at startup. The root is the exception: when the plan draws ``text_lm`` from
this stream, the trainer checks at startup that it is set and holds parquet shards
(``check_root``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.omnimodal_builder import Tulu3ParquetDataset, _worker_partition
from src.data.split_resolvers import TULU3_EVAL_FRACTION
from src.data.tulu3 import assign_tulu3_split, encode_tulu3_sft

TEXT_TASK = "text_lm"
# The job variable that holds the Tulu 3 root when text_stream.root is not set.
ROOT_ENV = "PRISM_TULU3_ROOT"
FINGERPRINT_FILE = "u2_stream_rank{rank}.jsonl"
_OPTION_KEYS = frozenset({"root", "tasks", "eval_fraction", "split", "max_chars", "trace_dir"})


class _NoTokens:
    """Tokenizer stand-in: ``encode_tulu3_sft`` then runs only its row checks."""

    eos_token_id = 0

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        return []


def _u2_markers() -> tuple[str, ...]:
    from src.backends.u2_adapter import _INPUT_MARKERS

    return tuple(_INPUT_MARKERS)


def fold_messages(messages: Any) -> dict[str, str | None] | None:
    """Return ``{system, user, answer}`` for one ``messages`` list, or ``None`` to skip it."""
    try:
        encode_tulu3_sft({"messages": messages}, _NoTokens(), max_length=1 << 30)
    except ValueError:
        return None
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    before = list(messages[:last])
    lead = 0
    while lead < len(before) and before[lead]["role"] == "system":
        lead += 1
    system = "\n\n".join(m["content"] for m in before[:lead]) if lead else None
    rest = before[lead:]
    if len(rest) == 1 and rest[0]["role"] == "user":
        user = rest[0]["content"]
    else:
        label = {"system": "System", "user": "User", "assistant": "Assistant"}
        user = "\n\n".join(f"{label[m['role']]}: {m['content']}" for m in rest)
    if not user.strip():
        return None
    return {"system": system, "user": user, "answer": messages[last]["content"]}


def fingerprint(example: Mapping[str, Any]) -> str:
    """Return a stable hash of an example's raw text (system, user, answer)."""
    text = json.dumps(
        [example.get("system"), example["user"], example["answer"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


_ENTRY_INTS = ("window", "microbatch", "lane", "position")
_ENTRY_TEXTS = ("fingerprint", "chain")
# The cursor of a rank stream that has served no row.
_NO_ROWS: Mapping[str, Any] = {"rows": 0, "chain": ""}


def _slot(entry: Mapping[str, Any]) -> tuple[int, int, int]:
    return (entry["window"], entry["microbatch"], entry["lane"])


def _rejected_counts(entry: Mapping[str, Any] | None) -> Counter[str] | None:
    """Return an entry's running ``rejected`` counts (empty before the first), None if malformed."""
    if entry is None:
        return Counter()
    counts = entry.get("rejected", {})
    if not isinstance(counts, dict) or not all(
        isinstance(reason, str) and type(count) is int and count >= 0
        for reason, count in counts.items()
    ):
        return None
    return Counter(counts)


def _replacement_problem(
    entry: Mapping[str, Any], previous: Mapping[str, Any] | None
) -> str | None:
    """Return why ``entry`` cannot follow ``previous`` in a rank's file, or None when it can.

    A replacement (an entry with ``replaces``) comes right after the row it replaces, in the same
    slot, and holds that row's fingerprint; a second row for the slot of the entry before it is
    always a replacement; and the running ``rejected`` counts grow by one at a replacement and
    stay the same at any other entry.
    """
    replaces = entry.get("replaces")
    follows = previous is not None and _slot(previous) == _slot(entry)
    if replaces is not None:
        if previous is None or not follows or replaces != previous["fingerprint"]:
            return "its replacement entry does not come right after the row it replaces"
    elif follows:
        return "a second row for the slot of the entry before it is not marked as a replacement"
    before, after = _rejected_counts(previous), _rejected_counts(entry)
    if before is None or after is None:
        return "its rejected counts are not a mapping of reasons to counts"
    if before - after or sum((after - before).values()) != int(replaces is not None):
        return "its running rejected counts do not follow the entry before it"
    return None


def _end_of(kept: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the cursor the kept entries of a rank end at: rows consumed and the chain hash."""
    if not kept:
        return dict(_NO_ROWS)
    return {"rows": kept[-1]["position"], "chain": kept[-1]["chain"]}


def _read_entries(path: Path, where: str) -> list[dict[str, Any]]:
    """Return the entries of a stream file; ``where`` starts the error message.

    A last line with no newline that is not an entry is a write a crash cut short, so it is
    dropped. Any other line that is not an entry raises ``ValueError``.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    entries = []
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not (
            isinstance(entry, dict)
            and all(type(entry.get(key)) is int for key in _ENTRY_INTS)
            and all(isinstance(entry.get(key), str) for key in _ENTRY_TEXTS)
        ):
            if number == len(lines) and not text.endswith("\n"):
                break
            raise ValueError(f"{where} line {number} is not a stream entry")
        entries.append(entry)
    return entries


def _write_whole(path: Path, text: str) -> None:
    """Replace ``path`` by ``text`` in one step: a crash or a reader sees the old or new file."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class Tulu3U2Dataset(Tulu3ParquetDataset):
    """The native Tulu 3 reader, yielding U2 strings in the same row order."""

    def __init__(
        self,
        root: str | Path,
        *,
        rank: int,
        world_size: int,
        split: str = "train",
        eval_fraction: float = 0.01,
        max_chars: int | None = None,
    ) -> None:
        super().__init__(
            root,
            None,
            max_length=1,
            rank=rank,
            world_size=world_size,
            split=split,
            eval_fraction=eval_fraction,
        )
        if max_chars is not None and (type(max_chars) is not int or max_chars < 1):
            raise ValueError("max_chars must be a positive integer or None")
        self.max_chars = max_chars

    def __iter__(self) -> Iterator[dict[str, str | None]]:
        import pyarrow.parquet as pq

        markers = _u2_markers()
        part, total_parts = _worker_partition(self.rank, self.world_size)
        row_idx = 0
        for path in self.parquets:
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg).to_pylist():
                    mine = row_idx % total_parts == part
                    row_idx += 1
                    if not mine:
                        continue
                    if assign_tulu3_split(row, eval_fraction=self.eval_fraction) != self.split:
                        continue
                    folded = fold_messages(row.get("messages"))
                    if folded is None:
                        continue
                    texts = [folded["user"], folded["answer"], folded["system"] or ""]
                    if any(marker in text for text in texts for marker in markers):
                        continue
                    if self.max_chars is not None and sum(map(len, texts)) > self.max_chars:
                        continue
                    yield folded


class Tulu3U2Stream:
    """Example provider: the next row of the rank's stream for each planned text record.

    The plan still fixes the schedule (windows, microbatches, lanes, augmentation seeds);
    the content comes from the stream, in order, one stream per reference rank (the rank
    of a record is ``lane % ranks``, which needs one lane per rank: see :func:`check_layout`).
    The record's example ID is carried through unchanged so the plan and the trace still line
    up, and it says nothing about the content: the per-rank file ``u2_stream_rank<r>.jsonl``
    in ``trace_dir`` holds, per consumed example, its window, microbatch, lane, stream
    position, epoch and content fingerprint, plus a chained hash of the fingerprints so far.

    Fresh run or resume follows the run's start window, which the trainer gives to
    :meth:`begin` with the plan before the first load (``0`` for a fresh run, the checkpoint's
    window for a resume), not the window of a rank's first record: in a multi-task plan a task
    may first appear after window 0. On a fresh run the first load of a rank starts a new file
    (an older one is truncated). On a resume at window ``W``, :meth:`begin` checks the file of
    every rank that the plan gives a record of this stream before ``W``, before any row is read:
    also a rank this process never loads and a rank with no record from ``W`` on. The entries
    before ``W`` must come first, at stream positions 1, 2, ... with an unbroken chain hash, and
    serve exactly the plan's records of this stream and rank before ``W``; a missing file is
    refused. A last line cut short by a crash is dropped (it was written after the checkpoint
    the run resumes from). The first load of a rank then reads its file again, rewrites it with
    the kept entries (in one step: a crash leaves the old file or the new one) and skips as
    many rows as they consumed. Without :meth:`begin` (a caller other than the trainer) the
    window of a rank's first record stands in for the start window and the rank's file is
    checked at that load. A stream that runs out starts again (epoch + 1).

    A rank stream's cursor (:meth:`cursors`) is where it stands: the rows it has consumed and the
    chain hash of their fingerprints. The trainer saves every rank's cursor with each checkpoint
    and gives them back to :meth:`begin` on a resume, where the kept entries of each rank must end
    exactly at its saved cursor. The plan's slots cannot show a lost last entry when it is the
    replacement of a rejected row (both rows share one slot); the cursor can.

    A row the caller cannot use (for example a compiled example over U2's 768 positions) is
    replaced through :meth:`replace` by the next row of the same rank stream. Both rows keep
    their entry, the second one holds the first one's fingerprint in ``replaces``, and every
    later entry carries the running ``rejected`` counts by reason, so a replay consumes the
    same rows (one per entry) and :meth:`skip_counts` reports the rejections. A resume checks
    that chain too: a replacement comes right after the row it replaces, in the same slot, and
    the ``rejected`` counts grow by one there and nowhere else.
    """

    label = "Tulu 3"
    # Set by ``begin``: the run's start window and, per rank, the plan's slots of this stream
    # before it (None without a plan).
    _start_window: int | None = None
    _planned: dict[int, set[tuple[int, int, int]]] | None = None
    # Set by ``begin`` with a plan: per rank, the cursor its kept entries end at.
    _begun: dict[int, dict[str, Any]] | None = None

    def __init__(
        self,
        *,
        root: str | Path,
        ranks: int,
        trace_dir: str | Path,
        tasks: tuple[str, ...] = (TEXT_TASK,),
        split: str = "train",
        eval_fraction: float = 0.01,
        max_chars: int | None = None,
    ) -> None:
        if type(ranks) is not int or ranks < 1:
            raise ValueError("ranks must be a positive integer")
        self.ranks = ranks
        self.tasks = tuple(tasks)
        self.trace_dir = Path(trace_dir)
        self._datasets = {
            rank: Tulu3U2Dataset(
                root,
                rank=rank,
                world_size=ranks,
                split=split,
                eval_fraction=eval_fraction,
                max_chars=max_chars,
            )
            for rank in range(ranks)
        }
        self._iters: dict[int, Iterator[dict[str, str | None]]] = {}
        self._state: dict[int, dict[str, Any]] = {}

    def _path(self, rank: int) -> Path:
        return self.trace_dir / FINGERPRINT_FILE.format(rank=rank)

    def begin(
        self, start_window: int, plan: Any = None, cursors: Mapping[str, Any] | None = None
    ) -> None:
        """Start the run at ``start_window`` (0: fresh, else a resume); see the class docstring.

        ``plan`` is the run's schedule plan (anything with ``records``). With a plan, a resume
        checks every rank's file now and raises one ``ValueError`` that lists each rank whose
        file cannot resume. Every process of a run reads the same files, so every rank reaches
        the same verdict. Each rank re-reads its file at its next load, so a later call (another
        segment of the same run) replays from the file instead of trusting rows a stopped
        segment may have consumed.

        ``cursors`` are the cursors the checkpoint saved (:meth:`cursors` of every rank, merged
        into one mapping keyed by file), or None for a checkpoint saved without them, which
        resumes as before. With them, the kept entries of each rank must end at its saved
        cursor (the same stream position and chain hash); they need the plan.
        """
        if type(start_window) is not int or start_window < 0:
            raise ValueError(f"start_window must be a nonnegative integer, got {start_window!r}")
        if cursors is not None and (plan is None or not isinstance(cursors, Mapping)):
            raise ValueError("stream cursors must be a mapping and need the run's plan")
        self._reset()
        self._start_window = start_window
        self._planned = None if plan is None else self._slots_before(plan, start_window)
        self._begun = {}
        if self._planned is None:
            return
        problems = []
        for rank in range(self.ranks):
            try:
                end = _end_of(self._kept(rank, start_window, self._path(rank)))
                if cursors is not None:
                    self._check_cursor(rank, start_window, end, cursors)
                self._begun[rank] = end
            except ValueError as exc:
                problems.append(str(exc))
        if problems:
            raise ValueError("; ".join(problems))

    def _check_cursor(
        self, rank: int, start: int, end: Mapping[str, Any], cursors: Mapping[str, Any]
    ) -> None:
        """Raise ``ValueError`` unless the kept entries of ``rank`` end at its saved cursor."""
        name = self._path(rank).name
        where = f"cannot resume rank {rank} at window {start}: {name}"
        saved = cursors.get(name)
        if not (
            isinstance(saved, Mapping)
            and type(saved.get("rows")) is int
            and saved["rows"] >= 0
            and isinstance(saved.get("chain"), str)
        ):
            raise ValueError(f"{where}: the checkpoint holds no stream cursor for it")
        if (saved["rows"], saved["chain"]) != (end["rows"], end["chain"]):
            raise ValueError(
                f"{where}: its entries before that window end at stream position {end['rows']} "
                f"(chain {end['chain'][:8] or '-'}), but the checkpoint saved this stream at "
                f"position {saved['rows']} (chain {saved['chain'][:8] or '-'}): an entry is "
                "missing, such as the last replacement of a rejected row, or the file was "
                "changed or written by another run"
            )

    def cursors(self, rank: int) -> dict[str, dict[str, Any]]:
        """Return the cursor of rank ``rank``'s stream, keyed by its file name.

        The cursor is ``{"rows": <rows consumed>, "chain": <chain hash of their fingerprints>}``.
        A rank that has not loaded a row since :meth:`begin` stands where its kept entries end
        (no rows on a fresh run). The trainer saves the cursors with each checkpoint.
        """
        if type(rank) is not int or not 0 <= rank < self.ranks:
            raise ValueError(f"rank must be an integer in [0, {self.ranks}), got {rank!r}")
        state = self._state.get(rank)
        if state is not None:
            cursor = {"rows": state["position"], "chain": state["chain"]}
        else:
            cursor = dict((self._begun or {}).get(rank, _NO_ROWS))
        return {self._path(rank).name: cursor}

    def _slots_before(self, plan: Any, window: int) -> dict[int, set[tuple[int, int, int]]]:
        """Return per rank the ``(window, microbatch, lane)`` of this stream's records before."""
        slots: dict[int, set[tuple[int, int, int]]] = {rank: set() for rank in range(self.ranks)}
        for record in plan.records:
            if record.window < window and record.source in self.tasks:
                slots[record.lane % self.ranks].add((record.window, record.microbatch, record.lane))
        return slots

    def _reset(self) -> None:
        """Forget every rank's position; the next load of a rank re-reads its file."""
        self._iters.clear()
        self._state.clear()

    def _next(self, rank: int) -> dict[str, Any]:
        state = self._state[rank]
        for attempt in range(2):
            if rank not in self._iters:
                self._iters[rank] = iter(self._datasets[rank])
                state["yielded_this_epoch"] = 0
            try:
                row = next(self._iters[rank])
            except StopIteration:
                if state["yielded_this_epoch"] == 0 or attempt == 1:
                    raise ValueError(
                        f"the {self.label} stream of rank {rank} has no usable rows"
                    ) from None
                del self._iters[rank]
                state["epoch"] += 1
                continue
            state["yielded_this_epoch"] += 1
            state["position"] += 1
            return row
        raise ValueError(f"the {self.label} stream of rank {rank} has no usable rows")

    def _start(self, rank: int, window: int) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._state[rank] = {
            "epoch": 0,
            "position": 0,
            "yielded_this_epoch": 0,
            "chain": "",
            "rejected": Counter(),
            "last": None,
        }
        path = self._path(rank)
        start = window if self._start_window is None else self._start_window
        kept = self._kept(rank, start, path)
        for _ in kept:
            self._next(rank)
        if kept:
            self._state[rank]["chain"] = kept[-1]["chain"]
            self._state[rank]["rejected"].update(kept[-1].get("rejected", {}))
        text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in kept)
        _write_whole(path, text)

    def _kept(self, rank: int, start: int, path: Path) -> list[dict[str, Any]]:
        """Return the entries of ``path`` a run that starts at window ``start`` keeps.

        Raises ``ValueError`` when the file cannot resume the rank: it is missing, a line other
        than a cut-short last one is not an entry, the entries before ``start`` do not come
        first at positions 1, 2, ... with an unbroken chain hash, a replacement does not follow
        the row it replaces (see :func:`_replacement_problem`), or (with a plan) they do not
        serve exactly the plan's records of this stream and rank before ``start``.
        """
        planned = None if self._planned is None else self._planned[rank]
        if start == 0 or planned == set():
            # A fresh run, or a resume before this rank's first record of this stream: a new
            # file (an older one cannot belong to this run).
            return []
        where = f"cannot resume rank {rank} at window {start}: {path.name}"
        if not path.exists():
            raise ValueError(f"{where} is missing")
        kept = [entry for entry in _read_entries(path, where) if entry["window"] < start]
        chain = ""
        previous: dict[str, Any] | None = None
        for position, entry in enumerate(kept, start=1):
            chain = hashlib.sha256((chain + entry["fingerprint"]).encode()).hexdigest()[:32]
            if entry["position"] != position or entry["chain"] != chain:
                raise ValueError(
                    f"{where} breaks at stream position {position}: an entry before that "
                    "window is missing, out of order or changed"
                )
            problem = _replacement_problem(entry, previous)
            if problem is not None:
                raise ValueError(f"{where} breaks at stream position {position}: {problem}")
            previous = entry
        if planned is not None:
            served = {(entry["window"], entry["microbatch"], entry["lane"]) for entry in kept}
            if served != planned:
                raise ValueError(
                    f"{where} lacks {len(planned - served)} of the plan's {len(planned)} records "
                    f"of this stream and rank before that window and holds "
                    f"{len(served - planned)} others"
                )
        return kept

    def _rank_of(self, record: Any) -> int:
        if record.source not in self.tasks:
            raise ValueError(
                f"task {record.source!r} is not served by the {self.label} stream {list(self.tasks)}"
            )
        return int(record.lane) % self.ranks

    def load(self, record: Any) -> dict[str, Any]:
        """Return the next row of the record's rank stream, in the loader's row shape."""
        rank = self._rank_of(record)
        if rank not in self._state:
            self._start(rank, record.window)
        return self._serve(record, rank, None)

    def replace(self, record: Any, reason: str) -> dict[str, Any]:
        """Serve the next row of the same rank stream for ``record``, whose row was rejected.

        ``reason`` is the rejection's tag (``over_positions``: the compiled example is over
        the backend's position budget) and is counted like a skip; see the class docstring.
        The rejected row must be the last one this rank served: with one lane per rank (see
        :func:`check_layout`) a rank stream serves one lane per microbatch, so it always is.
        """
        if not isinstance(reason, str) or not reason or reason != reason.strip():
            raise ValueError(f"reason must be a trimmed nonempty string, got {reason!r}")
        rank = self._rank_of(record)
        state = self._state.get(rank)
        slot = (record.window, record.microbatch, record.lane)
        if state is None or state["last"] is None or state["last"][0] != slot:
            raise ValueError(
                f"the {self.label} stream of rank {rank} served no row at window {slot[0]} "
                f"microbatch {slot[1]} lane {slot[2]} to replace"
            )
        state["rejected"][reason] += 1
        return self._serve(record, rank, state["last"][1])

    def skip_counts(self) -> dict[str, int]:
        """Return the rows replaced so far (``replace``), by reason, summed over ranks."""
        total: Counter[str] = Counter()
        for state in self._state.values():
            total.update(state["rejected"])
        return dict(total)

    def _serve(self, record: Any, rank: int, replaces: str | None) -> dict[str, Any]:
        """Take the rank's next row, log its entry and return it in the loader's row shape."""
        row = self._next(rank)
        state = self._state[rank]
        digest = self._fingerprint(row)
        state["chain"] = hashlib.sha256((state["chain"] + digest).encode()).hexdigest()[:32]
        entry = {
            "window": record.window,
            "microbatch": record.microbatch,
            "lane": record.lane,
            "position": state["position"],
            "epoch": state["epoch"],
            "fingerprint": digest,
            "chain": state["chain"],
            **self._entry_counts(rank),
        }
        if state["rejected"]:
            entry["rejected"] = dict(sorted(state["rejected"].items()))
        if replaces is not None:
            entry["replaces"] = replaces
        with self._path(rank).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        state["last"] = ((record.window, record.microbatch, record.lane), digest)
        return self._shape(record, row)

    @staticmethod
    def _fingerprint(row: Mapping[str, Any]) -> str:
        return fingerprint(row)

    def _entry_counts(self, rank: int) -> dict[str, Any]:
        """Return the counters a subclass logs with each entry (none here)."""
        return {}

    @staticmethod
    def _shape(record: Any, row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "example_id": record.example_id,
            "system": row["system"],
            "user": row["user"],
            "answer": row["answer"],
            "features": None,
            "observations": [],
        }


def check_layout(config: Any) -> None:
    """Refuse a ``per_rank_batch`` other than 1: the rank streams need one lane per rank.

    A stream serves lane ``L`` of a microbatch from the rank stream ``L % ranks``, which is the
    rank that trains the lane only when every rank holds one lane. With more, a rank holds a run
    of lanes (``contiguous_reshard``), so lanes of one rank stream sit on two processes, which
    would read the same rows and write one trace file (``per_rank_batch`` 2 on six ranks puts
    lanes 0 and 6, both of rank stream 0, on ranks 0 and 3). Above ``ranks`` lanes per rank, one
    rank also holds two lanes of one rank stream, and ``replace`` cannot take back the earlier
    row.
    """
    batch = getattr(config, "per_rank_batch", 1)
    if batch != 1:
        raise ValueError(
            f"per_rank_batch is {batch!r}, but the U2 data streams (text_stream, native_streams) "
            "need per_rank_batch 1: they serve lane L from the rank stream L % ranks, which is "
            "the rank that trains it only with one lane per rank; with more, two processes "
            "would read the same rows and write one trace file"
        )


def stream_root(options: Mapping[str, Any]) -> str:
    """Return the Tulu 3 root of a ``text_stream`` block: ``root``, else ``PRISM_TULU3_ROOT``."""
    root = options.get("root") or os.environ.get(ROOT_ENV)
    if not root:
        raise ValueError(f"text_stream.root (or {ROOT_ENV}) is required")
    return str(root)


def check_root(options: Mapping[str, Any]) -> Path:
    """Return the stream's Tulu 3 root once it is known to hold parquet shards; read nothing.

    The root is resolved as the stream resolves it (:func:`stream_root`) and searched as the
    native reader searches it (``Tulu3ParquetDataset``: ``data/*.parquet``, else ``*.parquet``),
    so a root that passes here is one the stream opens. The trainer calls this at startup
    (``backend_train.workflow_config``) when its plan draws ``text_lm`` from this stream, so a
    missing or empty root is refused before the manifest and the model load. ``ValueError``
    says what is wrong and where the root came from.
    """
    where = "text_stream.root" if options.get("root") else ROOT_ENV
    try:
        root = Path(stream_root(options))
    except ValueError:
        raise ValueError(f"neither text_stream.root nor {ROOT_ENV} is set") from None
    if not root.is_dir():
        raise ValueError(f"its Tulu 3 root {str(root)!r} (from {where}) is not a directory")
    try:
        Tulu3ParquetDataset(root, None, max_length=1, rank=0, world_size=1)
    except FileNotFoundError as exc:
        raise ValueError(
            f"its Tulu 3 root {str(root)!r} (from {where}) holds no data/*.parquet or *.parquet "
            "files"
        ) from exc
    return root


def stream_from_options(options: Mapping[str, Any], config: Any) -> Tulu3U2Stream:
    """Build the trainer's stream from ``options.text_stream`` and the workflow config.

    The stream serves the language-only task ``text_lm`` for training, and only rows the split
    manifest holds as training rows, so ``tasks`` must be ``[text_lm]``, ``split`` must be
    ``train`` and ``eval_fraction`` must be the manifest's ``TULU3_EVAL_FRACTION``; each may be
    left out. Another value is refused: it would put Tulu rows in a modality task's slots, or
    serve rows other than the manifest's training rows (a smaller fraction, or the ``eval``
    side, serves rows the manifest keeps out of training).
    """
    if not isinstance(options, Mapping):
        raise ValueError("options['text_stream'] must be a mapping")
    check_layout(config)
    unknown = sorted(set(options) - _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown text_stream options: {unknown}")
    root = stream_root(options)
    tasks = options.get("tasks", [TEXT_TASK])
    if not isinstance(tasks, Sequence) or isinstance(tasks, str) or list(tasks) != [TEXT_TASK]:
        raise ValueError(
            f"text_stream.tasks must be [{TEXT_TASK!r}], got {tasks!r}: Tulu 3 rows are language "
            "only, so this stream serves the text task and no modality task"
        )
    split = options.get("split", "train")
    if split != "train":
        raise ValueError(
            f"text_stream.split must be 'train', got {split!r}: the stream serves Tulu 3 for "
            "training, and its held-out rows stay out of training"
        )
    eval_fraction = options.get("eval_fraction", TULU3_EVAL_FRACTION)
    if eval_fraction != TULU3_EVAL_FRACTION:
        raise ValueError(
            f"text_stream.eval_fraction must be {TULU3_EVAL_FRACTION} (the split manifest's "
            f"fraction), got {eval_fraction!r}: with another fraction the stream's rows differ "
            "from the manifest's training rows"
        )
    return Tulu3U2Stream(
        root=root,
        ranks=config.ranks,
        trace_dir=options.get("trace_dir") or Path(config.output_dir) / "stream_trace",
        tasks=(TEXT_TASK,),
        split="train",
        eval_fraction=TULU3_EVAL_FRACTION,
        max_chars=options.get("max_chars"),
    )
