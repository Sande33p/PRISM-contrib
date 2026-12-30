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
autoregressive ``max_length`` cannot express; the exact check stays in U2's compile step).

``Tulu3U2Stream`` serves one example per planned record for the arm workflow, without
looking at the record's example ID, and logs a content fingerprint per example in a
per-rank file so two arms can be compared by content.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from src.data.omnimodal_builder import Tulu3ParquetDataset, _worker_partition
from src.data.tulu3 import assign_tulu3_split, encode_tulu3_sft

TEXT_TASK = "text_lm"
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
    of a record is ``lane % ranks``). The record's example ID is carried through unchanged
    so the plan and the trace still line up, and it says nothing about the content: the
    per-rank file ``u2_stream_rank<r>.jsonl`` in ``trace_dir`` holds, per consumed example,
    its window, microbatch, lane, stream position, epoch and content fingerprint, plus a
    chained hash of the fingerprints so far.

    Resume: the first load of a rank reads that file, drops entries from the resume window
    on, and skips as many rows as the kept entries consumed. Without the file a run cannot
    resume at a window above 0. A stream that runs out starts again (epoch + 1).
    """

    label = "Tulu 3"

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

    def _next(self, rank: int) -> dict[str, str | None]:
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
        self._state[rank] = {"epoch": 0, "position": 0, "yielded_this_epoch": 0, "chain": ""}
        path = self._path(rank)
        kept: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                if entry["window"] < window:
                    kept.append(entry)
        elif window > 0:
            raise ValueError(
                f"cannot resume rank {rank} at window {window}: {path.name} is missing"
            )
        for _ in kept:
            self._next(rank)
        if kept:
            self._state[rank]["chain"] = kept[-1]["chain"]
        text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in kept)
        path.write_text(text, encoding="utf-8")

    def load(self, record: Any) -> dict[str, Any]:
        """Return the next row of the record's rank stream, in the loader's row shape."""
        if record.source not in self.tasks:
            raise ValueError(
                f"task {record.source!r} is not served by the {self.label} stream {list(self.tasks)}"
            )
        rank = record.lane % self.ranks
        if rank not in self._state:
            self._start(rank, record.window)
        row = self._next(rank)
        state = self._state[rank]
        digest = fingerprint(row)
        state["chain"] = hashlib.sha256((state["chain"] + digest).encode()).hexdigest()[:32]
        entry = {
            "window": record.window,
            "microbatch": record.microbatch,
            "lane": record.lane,
            "position": state["position"],
            "epoch": state["epoch"],
            "fingerprint": digest,
            "chain": state["chain"],
        }
        with self._path(rank).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return {
            "example_id": record.example_id,
            "system": row["system"],
            "user": row["user"],
            "answer": row["answer"],
            "features": None,
            "observations": [],
        }


def stream_from_options(options: Mapping[str, Any], config: Any) -> Tulu3U2Stream:
    """Build the stream from ``options.text_stream`` and the workflow config."""
    if not isinstance(options, Mapping):
        raise ValueError("options['text_stream'] must be a mapping")
    unknown = sorted(set(options) - _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown text_stream options: {unknown}")
    root = options.get("root") or os.environ.get("PRISM_TULU3_ROOT")
    if not root:
        raise ValueError("text_stream.root (or PRISM_TULU3_ROOT) is required")
    tasks = options.get("tasks", [TEXT_TASK])
    return Tulu3U2Stream(
        root=root,
        ranks=config.ranks,
        trace_dir=options.get("trace_dir") or Path(config.output_dir) / "stream_trace",
        tasks=tuple(tasks),
        split=options.get("split", "train"),
        eval_fraction=options.get("eval_fraction", 0.01),
        max_chars=options.get("max_chars"),
    )
