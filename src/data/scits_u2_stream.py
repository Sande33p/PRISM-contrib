"""SciTS QA rows as raw question/answer text plus the raw time series.

``ScitsU2Dataset`` subclasses ``ModalityAwareWebDatasetWrapper`` (``src.data.multi_webdataset``)
and keeps its shard discovery, rank partition, sampling and its ``transform_sample`` (the
series decoding, the history cap and the forecast statistics). The tokenizer is a stand-in
that returns no IDs, so only the caption text is kept: it is split at the first ``Answer:``
into the user text (the question, without the delimiter) and the answer. The series goes along
as a raw modality input, float32 ``[1, T, C]`` (a one-element batch) that
``UnifiedTransformer.observation_records`` encodes and projects. The history mean and scale
the autoregressive transform emits are not part of a text-route row and are dropped.

Order: the stream is the wrapper's, which samples shards at random (``resampled``) with a
seeded shuffle buffer. It is reproducible for the same seed, shard layout and worker count,
not rank-ordered, and a row has no ID.

A row is skipped, and counted in ``skipped``, when the caption has no ``Answer:`` delimiter
or no answer text (``no_answer``), when the series has more than ``max_steps`` time steps
(``too_many_rows``; one row per step is an upper bound, because the encoder patches steps),
when the text is longer than ``max_chars`` characters (``too_long_text``), when the text holds
a reserved U2 marker (``marker``), or when the wrapper cannot decode the sample (``invalid``).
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
OPTION_KEYS = frozenset({"root", "subdir", "max_steps", "max_chars", "resampled", "shuffle_buffer"})
DEFAULT_MAX_STEPS = 512
DEFAULT_MAX_CHARS = 1200
ANSWER_DELIMITER = ModalityAwareWebDatasetWrapper._QA_ANSWER_DELIM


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


class ScitsU2Dataset(ModalityAwareWebDatasetWrapper):
    """The native SciTS wrapper, yielding raw text and the raw series."""

    def __init__(
        self,
        *,
        local_shards_dir: str | None = None,
        rank: int = 0,
        world_size: int = 1,
        max_steps: int | None = DEFAULT_MAX_STEPS,
        max_chars: int | None = DEFAULT_MAX_CHARS,
        resampled: bool = True,
        shuffle_buffer: int = 32768,
        inner: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        """Build the reader; ``inner`` replaces the shard pipeline with a sample iterable."""
        check_positive("max_steps", max_steps, allow_none=True)
        check_positive("max_chars", max_chars, allow_none=True)
        self.max_steps = max_steps
        self.max_chars = max_chars
        self.skipped: Counter[str] = Counter()
        self._inner = inner
        if inner is not None:
            stub = self.sample_transform(_NoTokens(), "time_series")
            self.__dict__.update(stub.__dict__)
            return
        # Local-shard mode builds its pipeline in the constructor and partitions by the
        # node-local rank in the environment. The stream keeps one dataset per reference rank
        # in one process, so the constructor sees that reference rank as the local rank.
        with _local_rank_env(rank, world_size):
            super().__init__(
                tokenizer=_NoTokens(),
                modalities=["time_series"],
                local_shards_dir=local_shards_dir,
                world_size=world_size,
                rank=rank,
                max_length=1,
                resampled=resampled,
                shuffle_buffer=shuffle_buffer,
            )

    def transform_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        out = super().transform_sample(sample)
        if out is None:
            return None
        out["text"] = _caption(sample)
        for key in ("_prompt_len", "_metadata"):
            out.pop(key, None)
        return out

    def _row(self, sample: Mapping[str, Any]) -> dict[str, Any] | None:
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
        if series.dim() != 2 or series.shape[0] < 1:
            self.skipped["invalid"] += 1
            return None
        if self.max_steps is not None and series.shape[0] > self.max_steps:
            self.skipped["too_many_rows"] += 1
            return None
        if has_u2_marker(user, answer):
            self.skipped["marker"] += 1
            return None
        if self.max_chars is not None and len(user) + len(answer) > self.max_chars:
            self.skipped["too_long_text"] += 1
            return None
        return {
            "system": None,
            "user": user,
            "answer": answer,
            "observations": [
                {"modality": "time_series", "turn": 0, "input": series.float().unsqueeze(0)}
            ],
        }

    def __len__(self) -> int:
        raise TypeError("a SciTS stream has no length")

    def __iter__(self) -> Iterator[dict[str, Any]]:
        source = self._inner if self._inner is not None else self.multi_ds
        for sample in source:
            row = self._row(sample)
            if row is not None:
                yield row


def factories_from_options(
    options: Mapping[str, Any], *, ranks: int
) -> dict[int, Callable[[], ScitsU2Dataset]]:
    """Return one dataset factory per reference rank from ``native_streams.scits_qa``."""
    # ``${VAR}`` in a path is read from the job environment, so a run config holds no path.
    root = os.path.expandvars(options["root"]) if options.get("root") else None
    if not root:
        raise ValueError("native_streams.scits_qa.root is required")
    shard_dir = Path(root) / (options.get("subdir") or "text")
    if (shard_dir / "shards").is_dir():
        shard_dir = shard_dir / "shards"
    if not shard_dir.is_dir():
        raise FileNotFoundError(f"SciTS shard directory not found: {shard_dir}")
    kwargs = {
        "max_steps": options.get("max_steps", DEFAULT_MAX_STEPS),
        "max_chars": options.get("max_chars", DEFAULT_MAX_CHARS),
        "resampled": options.get("resampled", True),
        "shuffle_buffer": options.get("shuffle_buffer", 32768),
    }

    def factory(rank: int) -> Callable[[], ScitsU2Dataset]:
        return lambda: ScitsU2Dataset(
            local_shards_dir=str(shard_dir), rank=rank, world_size=ranks, **kwargs
        )

    return {rank: factory(rank) for rank in range(ranks)}
