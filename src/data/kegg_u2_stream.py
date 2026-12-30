"""KEGG QA rows as raw question/reasoning/answer text plus the two DNA sequences.

``KeggU2Dataset`` subclasses ``StreamingMultimodalDataset`` (``src.data.multimodal``) and
reuses ``_process_dna_bioreason`` for the question, the reasoning and the cleaned answer, the
same stream recipe as its ``__iter__`` (per-rank shard or strided filter, then a seeded
shuffle) and the same NT tokenizer call (padding to ``max_dna_length``). The streaming
dataset's own constructor is not run: it opens every configured dataset and loads further
tokenizers, none of which this stream needs.

Row: ``user`` is the question; the reference and the variant sequence go along as one ``dna``
modality input holding ``dna_reference`` and ``dna_variant`` (``input_ids`` and
``attention_mask``, each ``[1, max_dna_length]``), as the autoregressive path hands them to
``UnifiedTransformer.observation_records``, which gives one projected record per role.

Answer text: the autoregressive target is ``<think>reasoning</think>`` then
``Answer: <answer>X</answer>`` and the OLMo end token. U2 refuses ``<think>``, ``</think>``,
``<answer>`` and ``</answer>`` inside text (its driver generates those tokens), so the answer
here is plain: ``answer_style="reasoning_answer"`` writes ``<reasoning>`` + a blank line +
``Answer: X``, ``"answer_only"`` writes ``Answer: X``. There is no end token.

Placement: the autoregressive path puts reference and variant DNA before the question, which
is a prefix. Here both DNA rows form the turn-0 prefix, reference first.

A row is skipped, and counted in ``skipped``, when the record lacks a field the dataset
needs (``invalid``; ``_process_dna_bioreason`` would otherwise substitute a placeholder
example), when the text holds a reserved U2 marker (``marker``), or when it is longer than
``max_chars`` characters (``too_long_text``). The DNA rows are fixed at ``2 * max_dna_length``
by the padding; the dataset refuses a ``max_dna_length`` that leaves no room under U2's
768 positions.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from src.data.modality_u2_streams import check_positive, has_u2_marker
from src.data.multimodal import StreamingMultimodalDataset

LABEL = "KEGG QA"
OPTION_KEYS = frozenset(
    {
        "root",
        "dna_tokenizer",
        "max_dna_length",
        "answer_style",
        "max_chars",
        "seed",
        "shuffle_buffer",
    }
)
ANSWER_STYLES = ("reasoning_answer", "answer_only")
DEFAULT_MAX_CHARS = 2000
U2_POSITIONS = 768
_FIELDS = ("question", "answer", "reference_sequence", "variant_sequence")
_JSON_SUFFIXES = (".jsonl", ".json")
_MANIFEST_NAMES = frozenset({"manifest.json", "local_manifest.json"})


def load_local_dna_tokenizer(path: str | Path) -> Any:
    """Load the NT tokenizer from a local directory; never reaches for the network."""
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f"native_streams.kegg_qa.dna_tokenizer must be a local directory: {path}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(directory), trust_remote_code=True, local_files_only=True
    )


def open_local_stream(root: str | Path) -> Any:
    """Open the local KEGG files (Arrow, else JSON lines) the way the native reader does."""
    from datasets import load_dataset

    directory = Path(root)
    arrow = sorted(str(p) for p in directory.glob("*.arrow"))
    if arrow:
        dataset = load_dataset("arrow", data_files=arrow, split="train", streaming=True)
    else:
        files = sorted(
            str(p)
            for p in directory.iterdir()
            if p.suffix in _JSON_SUFFIXES and p.name not in _MANIFEST_NAMES
        )
        if not files:
            raise ValueError(f"no .arrow, .jsonl or .json files in {directory}")
        dataset = load_dataset("json", data_files=files, split="train", streaming=True)
    return dataset


class KeggU2Dataset(StreamingMultimodalDataset):
    """The native KEGG reader, yielding raw text and the DNA sequences."""

    def __init__(
        self,
        source: Callable[[], Any],
        *,
        dna_tokenizer: Any,
        max_dna_length: int,
        rank: int,
        world_size: int,
        answer_style: str = "reasoning_answer",
        max_chars: int | None = DEFAULT_MAX_CHARS,
        seed: int = 0,
        shuffle_buffer: int = 10000,
    ) -> None:
        check_positive("max_dna_length", max_dna_length)
        check_positive("max_chars", max_chars, allow_none=True)
        check_positive("world_size", world_size)
        check_positive("shuffle_buffer", shuffle_buffer)
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be an integer in [0, world_size)")
        if 2 * max_dna_length >= U2_POSITIONS:
            raise ValueError(
                f"max_dna_length {max_dna_length} leaves no room: two DNA spans take "
                f"{2 * max_dna_length} of U2's {U2_POSITIONS} positions"
            )
        if answer_style not in ANSWER_STYLES:
            raise ValueError(f"answer_style must be one of {ANSWER_STYLES}")
        if dna_tokenizer is None:
            raise ValueError("a DNA tokenizer is required")
        # Only what ``_process_dna_bioreason`` reads; ``tokenizer`` stays None so the
        # reasoning is not clipped to an OLMo token budget.
        self.tokenizer = None
        self.model_name = "dna-llm"
        self.is_sft = True
        self.use_reasoning_traces = answer_style == "reasoning_answer"
        self.class_weights_map: dict[str, float] = {}
        self.source = source
        self.dna_tokenizer = dna_tokenizer
        self.max_dna_length = max_dna_length
        self.rank = rank
        self.world_size = world_size
        self.answer_style = answer_style
        self.max_chars = max_chars
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.skipped: Counter[str] = Counter()

    def _stream(self) -> Any:
        """Shard for this rank, then shuffle, as ``StreamingMultimodalDataset.__iter__`` does."""
        stream = self.source()
        if self.world_size > 1 and hasattr(stream, "shard"):
            n_shards = getattr(stream, "n_shards", None)
            if (
                isinstance(n_shards, int)
                and n_shards < self.world_size
                and hasattr(stream, "filter")
            ):
                stream = stream.filter(
                    lambda _ex, idx, _r=self.rank, _w=self.world_size: (idx % _w) == _r,
                    with_indices=True,
                )
            else:
                stream = stream.shard(num_shards=self.world_size, index=self.rank)
        if hasattr(stream, "shuffle"):
            stream = stream.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed)
        return stream

    def _tokens(self, sequence: str) -> dict[str, torch.Tensor]:
        encoded = self.dna_tokenizer(
            sequence,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_dna_length,
        )
        return {
            "input_ids": encoded["input_ids"].reshape(1, -1),
            "attention_mask": encoded["attention_mask"].reshape(1, -1),
        }

    def _row(self, item: Any) -> dict[str, Any] | None:
        if not isinstance(item, Mapping) or any(
            not isinstance(item.get(field), str) or not item[field].strip() for field in _FIELDS
        ):
            self.skipped["invalid"] += 1
            return None
        reasoning = item.get("reasoning", "")
        if reasoning is not None and not isinstance(reasoning, str):
            self.skipped["invalid"] += 1
            return None
        try:
            processed = self._process_dna_bioreason(dict(item))
            question = processed["prompt"][0]["content"][2]["text"]
            thought = processed["prompt"][1].get("reasoning_content", "")
            final = f"Answer: {processed['answer'].strip()}"
        except Exception:  # noqa: BLE001
            self.skipped["invalid"] += 1
            return None
        answer = f"{thought}\n\n{final}" if thought else final
        if not question.strip() or not processed["answer"].strip():
            self.skipped["invalid"] += 1
            return None
        if has_u2_marker(question, answer):
            self.skipped["marker"] += 1
            return None
        if self.max_chars is not None and len(question) + len(answer) > self.max_chars:
            self.skipped["too_long_text"] += 1
            return None
        dna = {
            "dna_reference": self._tokens(item["reference_sequence"]),
            "dna_variant": self._tokens(item["variant_sequence"]),
        }
        return {
            "system": None,
            "user": question,
            "answer": answer,
            "observations": [{"modality": "dna", "turn": 0, "input": dna}],
        }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for item in self._stream():
            row = self._row(item)
            if row is not None:
                yield row


def factories_from_options(
    options: Mapping[str, Any], *, ranks: int
) -> dict[int, Callable[[], KeggU2Dataset]]:
    """Return one dataset factory per reference rank from ``native_streams.kegg_qa``."""
    # ``${VAR}`` in a path is read from the job environment, so a run config holds no path.
    root = os.path.expandvars(options["root"]) if options.get("root") else None
    tokenizer_path = (
        os.path.expandvars(options["dna_tokenizer"]) if options.get("dna_tokenizer") else None
    )
    if not root or not tokenizer_path or options.get("max_dna_length") is None:
        raise ValueError(
            "native_streams.kegg_qa.root, .dna_tokenizer and .max_dna_length are required"
        )
    if not Path(root).is_dir():
        raise FileNotFoundError(f"KEGG dataset root not found: {root}")
    if not Path(tokenizer_path).is_dir():
        raise ValueError("native_streams.kegg_qa.dna_tokenizer must be a local directory")
    kwargs = {
        "max_dna_length": options["max_dna_length"],
        "answer_style": options.get("answer_style", "reasoning_answer"),
        "max_chars": options.get("max_chars", DEFAULT_MAX_CHARS),
        "seed": options.get("seed", 0),
        "shuffle_buffer": options.get("shuffle_buffer", 10000),
    }
    holder: dict[str, Any] = {}

    def tokenizer() -> Any:
        if "tokenizer" not in holder:
            holder["tokenizer"] = load_local_dna_tokenizer(tokenizer_path)
        return holder["tokenizer"]

    def factory(rank: int) -> Callable[[], KeggU2Dataset]:
        return lambda: KeggU2Dataset(
            lambda: open_local_stream(root),
            dna_tokenizer=tokenizer(),
            rank=rank,
            world_size=ranks,
            **kwargs,
        )

    return {rank: factory(rank) for rank in range(ranks)}
