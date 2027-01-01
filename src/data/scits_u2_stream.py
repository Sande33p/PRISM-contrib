"""SciTS QA rows as raw question/answer text plus the series, fitted to U2's position budget.

``ScitsU2Dataset`` subclasses ``ModalityAwareWebDatasetWrapper`` (``src.data.multi_webdataset``)
and keeps its shard discovery, rank partition, sampling and its ``transform_sample`` (the
series decoding, the history cap and the forecast statistics). The tokenizer is a stand-in
that returns no IDs, so only the caption text is kept: it is split at the first ``Answer:``
into the user text (the question, without the delimiter) and the answer. The series goes along
as a raw modality input, float32 ``[1, T, C]`` (a one-element batch) that
``UnifiedTransformer.observation_records`` encodes and projects. The history mean and scale
the autoregressive transform emits are not part of a text-route row and are dropped.

A series is never skipped for its shape; it is fitted to the linear time-series encoder of
``u2_native_omnimodal``, which emits one observation row per row of the series:

* steps: each row takes one of U2's 768 positions, which the observation rows and the text
  tokens share, so a series gets at most ``max_steps`` rows (default 128, leaving 640
  positions for the text; it must not exceed the model's ``max_ts_length``). ``pooling`` sets
  how a longer series fits:

  - ``pooling: null`` (the default): the wrapper's history cap keeps only the most recent
    ``max_steps`` steps, one row each. This is not what PR #21 does: its Intern-S2-397B
    encoder reads up to ``ts_max_history`` (300,000) steps and pools them into patches, so it
    sees a long series whole, while this cap drops all but the last ``max_steps`` steps;
  - ``pooling: mean`` (or ``max``): the history cap keeps the most recent ``max_history``
    steps (default 300,000, PR #21's ``ts_max_history``), and a series with more steps than
    ``max_steps`` is pooled over time into exactly ``max_steps`` rows (``pool_series``: the
    adaptive pooling bins PR #21 uses to pool its encoder's tokens). Each row then averages
    (or takes the largest value of) one stretch of the whole kept history, in time order. A
    shorter series keeps one row per step, as with ``pooling: null``. The U2 smoke and
    production run configs use ``mean``.

  The steps the history cap drops are counted (``truncated_steps``) so a run can be checked
  for how much it lost;
* channels: that linear encoder reads exactly ``ts_variates`` channels (10, PR #21's value). A
  narrower series gets zero channels, as PR #21's encoder pads a batch to its widest series; a
  wider one keeps its first ``ts_variates`` channels, as PRISM's variate cap does
  (``StreamingMultimodalDataset._process_ts_qa``). ``ts_variates: null`` keeps the stored
  channels, for an encoder that takes any count (``intern_s2_397b``);
* NaN and infinite values become zero, as PR #21's encoder makes them.

``adjusted`` counts the yielded rows whose series changed (``truncated``, ``channels_cut``,
``nonfinite``, ``pooled``), the total of steps the history cap dropped (``truncated_steps``)
and the total of kept steps that pooled series summarize (``pooled_steps``; divided by
``pooled`` times ``max_steps`` it is the mean number of steps per row); the U2 stream logs
these counters in each fingerprint entry. A row is skipped, and counted in
``skipped``, when the caption has no ``Answer:`` delimiter or no answer text (``no_answer``),
when the text is longer than ``max_chars`` characters (``too_long_text``), when the text holds
a reserved U2 marker (``marker``), or when the wrapper cannot decode the sample (``invalid``).
A row that still compiles over 768 positions is replaced in training by the next row of the
stream (``Tulu3U2Stream.replace``, counted as ``over_positions``). A rank that reads
``max_consecutive_skips`` candidates in a row without a usable row, or ends a pass without one,
raises ``ScitsStarvationError`` with its rank and skip counts instead of reading on forever.

Order: with ``resampled: false`` (the default) each pass reads the rank's shards in an order
seeded by the wrapper's fixed seed and the pass number, through a seeded shuffle buffer, so the
stream repeats for the same shard layout and worker count: a resume replay meets the rows it
consumed before, and two arms read the same rows. A stream that runs out starts a new epoch
(``ModalityU2Stream``). ``resampled: true`` is the wrapper's endless sampling (the PR #21
setting); webdataset seeds those shard draws from the process ID and the clock, so that stream
does not repeat and neither resume nor a cross-arm fingerprint comparison holds. A row has no
ID. ``partition: shards`` (the default) is the wrapper's ``shards[rank::ranks]``;
``partition: samples`` reads every shard on every rank and keeps candidate ``i`` when
``i % ranks == rank``, for a shard layout that leaves a rank without usable rows (finite mode
only: resampled draws differ per rank, so a stride would not split them).
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from src.data.modality_u2_streams import check_positive, has_u2_marker
from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper

LABEL = "SciTS QA"
TASK = "scits_qa"
OPTION_KEYS = frozenset(
    {
        "root",
        "subdir",
        "max_steps",
        "max_chars",
        "ts_variates",
        "resampled",
        "shuffle_buffer",
        "partition",
        "max_consecutive_skips",
        "pooling",
        "max_history",
    }
)
# One U2 position per row: 128 leaves 640 of the 768 positions for the text tokens.
DEFAULT_MAX_STEPS = 128
DEFAULT_MAX_CHARS = 1200
# model.ts_variates of u2_native_omnimodal (PR #21's 10): the linear encoder's input channels.
DEFAULT_TS_VARIATES = 10
DEFAULT_SHUFFLE_BUFFER = 32768
DEFAULT_MAX_CONSECUTIVE_SKIPS = 10_000
PARTITIONS = ("shards", "samples")
POOLING_MODES = ("mean", "max")
# The most recent steps a pooled series keeps: PR #21's ts_max_history (src/config.py), the
# value of TimeSeriesEncoder.INTERN_S2_397B_MAX_HISTORY (a test keeps them equal).
DEFAULT_MAX_HISTORY = 300_000
ANSWER_DELIMITER = ModalityAwareWebDatasetWrapper._QA_ANSWER_DELIM


class ScitsStarvationError(ValueError):
    """A rank's SciTS stream finds no usable row; raised instead of reading on forever."""


class _NoTokens:
    """Tokenizer stand-in: the wrapper's transform then yields empty ID tensors."""

    eos_token_id = 0

    def __call__(self, text: str, **kwargs: Any) -> Any:
        return SimpleNamespace(input_ids=torch.zeros(1, 0, dtype=torch.long))


@contextmanager
def _local_rank_env(rank: int, world_size: int) -> Iterator[None]:
    """Set the node-local rank variables the shard partition reads, then restore them."""
    keys = {"LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(world_size)}
    saved = {key: os.environ.get(key) for key in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _caption(sample: Mapping[str, Any]) -> str:
    caption = sample.get("text") or sample.get("caption", "")
    if isinstance(caption, (bytes, bytearray)):
        caption = caption.decode("utf-8", errors="replace")
    return str(caption)


def split_caption(caption: str) -> tuple[str, str] | None:
    """Split a QA caption at the first ``Answer:`` into ``(question, answer)``, or ``None``."""
    head, found, tail = caption.partition(ANSWER_DELIMITER)
    if not found or not head.strip() or not tail.strip():
        return None
    return head.strip(), tail.strip()


def fit_series(series: torch.Tensor, channels: int | None) -> tuple[torch.Tensor, list[str]]:
    """Return a float32 ``[T, C]`` series in the encoder's channel width, and what changed.

    Non-finite values become zero; with ``channels`` set, a narrower series gets zero channels
    on the right and a wider one keeps its first ``channels`` channels. The result owns its
    storage, so a row does not keep a long decoded series alive.
    """
    changes: list[str] = []
    series = series.float()
    finite = torch.isfinite(series)
    if not bool(finite.all()):
        series = torch.where(finite, series, torch.zeros_like(series))
        changes.append("nonfinite")
    if channels is not None:
        width = int(series.shape[1])
        if width > channels:
            series = series[:, :channels]
            changes.append("channels_cut")
        elif width < channels:
            series = torch.nn.functional.pad(series, (0, channels - width))
    return series.clone(memory_format=torch.contiguous_format), changes


def pool_series(series: torch.Tensor, rows: int, mode: str) -> torch.Tensor:
    """Pool a float32 ``[T, C]`` series over time into ``rows`` rows, in time order.

    The bins are those of torch's adaptive pooling, which PR #21 uses to pool its encoder's
    tokens (``TimeSeriesEncoder._pad_intern_s2_tokens``): row ``i`` covers steps
    ``floor(i * T / rows)`` up to ``ceil((i + 1) * T / rows)`` (exclusive), so every step is in
    a bin and two neighbours share at most one step. ``mean`` averages each bin in float64 (a
    long bin of large values cannot overflow) and returns float32; ``max`` keeps each bin's
    largest value. A series of at most ``rows`` steps is returned unchanged. Each channel is
    pooled on its own, so zero channels stay zero.
    """
    check_positive("rows", rows)
    if mode not in POOLING_MODES:
        raise ValueError(f"pooling must be one of {POOLING_MODES}, got {mode!r}")
    if series.dim() != 2:
        raise ValueError(f"pool_series expects a [T, C] series, got shape {tuple(series.shape)}")
    if int(series.shape[0]) <= rows:
        return series
    # [T, C] -> [1, C, T], contiguous so the pooling kernel sums every bin in time order.
    values = series.t().contiguous().unsqueeze(0)
    if mode == "mean":
        pooled = torch.nn.functional.adaptive_avg_pool1d(values.double(), rows).float()
    else:
        pooled = torch.nn.AdaptiveMaxPool1d(rows)(values)
    return pooled.squeeze(0).t().contiguous()


def check_options(
    *,
    max_steps: Any,
    max_chars: Any,
    ts_variates: Any,
    resampled: Any,
    shuffle_buffer: Any,
    partition: Any,
    max_consecutive_skips: Any,
    pooling: Any,
    max_history: Any,
) -> None:
    """Raise ``ValueError`` on a stream option the reader cannot use."""
    check_positive("max_steps", max_steps, allow_none=True)
    check_positive("max_chars", max_chars, allow_none=True)
    check_positive("ts_variates", ts_variates, allow_none=True)
    check_positive("shuffle_buffer", shuffle_buffer)
    check_positive("max_consecutive_skips", max_consecutive_skips)
    check_positive("max_history", max_history, allow_none=True)
    if type(resampled) is not bool:
        raise ValueError("resampled must be a bool")
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}, got {partition!r}")
    if partition == "samples" and resampled:
        raise ValueError(
            "partition samples needs resampled: false; resampled shard draws differ per "
            "rank, so a sample stride would not split them"
        )
    if pooling is None:
        return
    if pooling not in POOLING_MODES:
        raise ValueError(f"pooling must be null or one of {POOLING_MODES}, got {pooling!r}")
    if max_steps is None:
        raise ValueError("pooling needs max_steps, the number of rows a pooled series gets")
    if max_history is not None and max_history < max_steps:
        raise ValueError(
            f"max_history ({max_history}) must be at least max_steps ({max_steps}) with pooling"
        )


class ScitsU2Dataset(ModalityAwareWebDatasetWrapper):
    """The native SciTS wrapper, yielding raw text and the series in the encoder's form."""

    def __init__(
        self,
        *,
        local_shards_dir: str | None = None,
        rank: int = 0,
        world_size: int = 1,
        max_steps: int | None = DEFAULT_MAX_STEPS,
        max_chars: int | None = DEFAULT_MAX_CHARS,
        ts_variates: int | None = DEFAULT_TS_VARIATES,
        resampled: bool = False,
        shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER,
        partition: str = "shards",
        max_consecutive_skips: int = DEFAULT_MAX_CONSECUTIVE_SKIPS,
        pooling: str | None = None,
        max_history: int | None = DEFAULT_MAX_HISTORY,
        inner: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        """Build the reader; ``inner`` replaces the shard pipeline with a sample iterable.

        ``max_history`` is read only with ``pooling`` (``mean`` or ``max``).
        """
        check_options(
            max_steps=max_steps,
            max_chars=max_chars,
            ts_variates=ts_variates,
            resampled=resampled,
            shuffle_buffer=shuffle_buffer,
            partition=partition,
            max_consecutive_skips=max_consecutive_skips,
            pooling=pooling,
            max_history=max_history,
        )
        check_positive("world_size", world_size)
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError(f"rank must be an integer in [0, {world_size}), got {rank!r}")
        self.rank = rank
        self.world_size = world_size
        self.max_steps = max_steps
        self.max_chars = max_chars
        self.ts_variates = ts_variates
        self.max_consecutive_skips = max_consecutive_skips
        self.pooling = pooling
        self.max_history = max_history if pooling is not None else None
        self.skipped: Counter[str] = Counter()
        self.adjusted: Counter[str] = Counter()
        self._inner = inner
        # A sample partition keeps every world_size-th candidate of a stream that every rank
        # reads in the same order (all shards, fixed seed, no resampling).
        self._stride = (rank, world_size) if partition == "samples" and world_size > 1 else None
        if inner is not None:
            stub = self.sample_transform(_NoTokens(), "time_series")
            self.__dict__.update(stub.__dict__)
        else:
            # Local-shard mode builds its pipeline in the constructor and partitions by the
            # node-local rank in the environment. The stream keeps one dataset per reference
            # rank in one process, so the constructor sees that reference rank as the local
            # rank (rank 0 of 1 for a sample partition, which reads every shard).
            part_rank, part_size = (0, 1) if partition == "samples" else (rank, world_size)
            with _local_rank_env(part_rank, part_size):
                super().__init__(
                    tokenizer=_NoTokens(),
                    modalities=["time_series"],
                    local_shards_dir=local_shards_dir,
                    world_size=part_size,
                    rank=part_rank,
                    max_length=1,
                    resampled=resampled,
                    shuffle_buffer=shuffle_buffer,
                )
        # The wrapper's history cap: transform_sample keeps the most recent steps. Without
        # pooling every kept step is a U2 position, so the cap is max_steps and drops most of a
        # long series (counted as truncated_steps). With pooling the cap is max_history (PR #21's
        # ts_max_history for an encoder that pools a long history into patches), and _row pools
        # the kept steps into at most max_steps rows.
        self._ts_history_cap = self.max_history if pooling is not None else max_steps

    def transform_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        out = super().transform_sample(sample)
        if out is None:
            return None
        out["text"] = _caption(sample)
        for key in ("_prompt_len", "_metadata"):
            out.pop(key, None)
        return out

    def _row(self, sample: Mapping[str, Any]) -> dict[str, Any] | None:
        shape = getattr(sample.get("time_series"), "shape", None)
        stored_steps = int(shape[0]) if shape is not None and len(shape) > 0 else None
        try:
            out = self.transform_sample(dict(sample))
        except Exception:  # noqa: BLE001 - the wrapper skips a bad sample the same way
            self.skipped["invalid"] += 1
            return None
        if out is None:
            self.skipped["invalid"] += 1
            return None
        parts = split_caption(out["text"])
        if parts is None:
            self.skipped["no_answer"] += 1
            return None
        user, answer = parts
        series = out["time_series"]
        if series.dim() == 1:
            series = series.unsqueeze(-1)
        if series.dim() != 2 or series.shape[0] < 1 or series.shape[1] < 1:
            self.skipped["invalid"] += 1
            return None
        if has_u2_marker(user, answer):
            self.skipped["marker"] += 1
            return None
        if self.max_chars is not None and len(user) + len(answer) > self.max_chars:
            self.skipped["too_long_text"] += 1
            return None
        series, changes = fit_series(series, self.ts_variates)
        kept = int(series.shape[0])
        if stored_steps is not None and stored_steps > kept:
            changes.append("truncated")
            self.adjusted["truncated_steps"] += stored_steps - kept
        if self.pooling is not None and self.max_steps is not None and kept > self.max_steps:
            series = pool_series(series, self.max_steps, self.pooling)
            changes.append("pooled")
            self.adjusted["pooled_steps"] += kept
        self.adjusted.update(changes)
        return {
            "system": None,
            "user": user,
            "answer": answer,
            "observations": [{"modality": "time_series", "turn": 0, "input": series.unsqueeze(0)}],
        }

    def _starved(self, span: str) -> ScitsStarvationError:
        counts = ", ".join(f"{reason} {count}" for reason, count in sorted(self.skipped.items()))
        return ScitsStarvationError(
            f"the {LABEL} stream ({TASK}) of rank {self.rank} of {self.world_size} found no "
            f"usable row in {span}; rows skipped so far: {counts or 'none'}. Check the rank's "
            "shards, raise max_chars, or set partition: samples with resampled: false"
        )

    def __len__(self) -> int:
        raise TypeError("a SciTS stream has no length")

    def __iter__(self) -> Iterator[dict[str, Any]]:
        samples = self._inner if self._inner is not None else self.multi_ds
        run = 0
        found = False
        for index, sample in enumerate(samples):
            if self._stride is not None and index % self._stride[1] != self._stride[0]:
                continue
            row = self._row(sample)
            if row is None:
                run += 1
                if run >= self.max_consecutive_skips:
                    raise self._starved(f"{run} candidates in a row")
                continue
            run = 0
            found = True
            yield row
        if not found:
            raise self._starved("a full pass")


def factories_from_options(
    options: Mapping[str, Any], *, ranks: int
) -> dict[int, Callable[[], ScitsU2Dataset]]:
    """Return one dataset factory per reference rank from ``native_streams.scits_qa``."""
    kwargs = {
        "max_steps": options.get("max_steps", DEFAULT_MAX_STEPS),
        "max_chars": options.get("max_chars", DEFAULT_MAX_CHARS),
        "ts_variates": options.get("ts_variates", DEFAULT_TS_VARIATES),
        "resampled": options.get("resampled", False),
        "shuffle_buffer": options.get("shuffle_buffer", DEFAULT_SHUFFLE_BUFFER),
        "partition": options.get("partition", "shards"),
        "max_consecutive_skips": options.get(
            "max_consecutive_skips", DEFAULT_MAX_CONSECUTIVE_SKIPS
        ),
        "pooling": options.get("pooling"),
        "max_history": options.get("max_history", DEFAULT_MAX_HISTORY),
    }
    # Checked here so a bad option fails when the provider is built, not at the first row.
    check_options(**kwargs)
    if "max_history" in options and kwargs["pooling"] is None:
        raise ValueError(
            "native_streams.scits_qa.max_history is read only with pooling (mean or max); "
            "without pooling max_steps is the history cap"
        )
    # ``${VAR}`` in a path is read from the job environment, so a run config holds no path.
    root = os.path.expandvars(options["root"]) if options.get("root") else None
    if not root:
        raise ValueError("native_streams.scits_qa.root is required")
    shard_dir = Path(root) / (options.get("subdir") or "text")
    if (shard_dir / "shards").is_dir():
        shard_dir = shard_dir / "shards"
    if not shard_dir.is_dir():
        raise FileNotFoundError(f"SciTS shard directory not found: {shard_dir}")

    def factory(rank: int) -> Callable[[], ScitsU2Dataset]:
        return lambda: ScitsU2Dataset(
            local_shards_dir=str(shard_dir), rank=rank, world_size=ranks, **kwargs
        )

    return {rank: factory(rank) for rank in range(ranks)}
