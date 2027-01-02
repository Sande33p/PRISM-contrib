"""ALM core (crystal description or property) rows as raw text plus the cached crystal.

``AlmU2Dataset`` subclasses ``CachedALMLLM4MatDataset``: it keeps the verified source/cache
shard pairs, the whole-shard partition by rank and worker (``_partition``) and the cached
Orb feature reader (``iter_cached_shard``), so a rank reads the same shards in the same
order as on the autoregressive path. Only the last step differs: the tokenizing formatter
is not called. The system and user prompt of the task and the answer are yielded as raw
text with the ``<crystal_start><crystal_end>`` markers removed, and the crystal goes along
as a raw modality input (cached Orb float32 ``[N, 256]``, as a one-element batch list) that
``UnifiedTransformer.observation_records`` encodes and projects.

Placement: the autoregressive path puts the crystal rows where the markers stand (the start
of the user turn). U2 compiles a simple prefix, so the crystal rows come before the text;
for this task that is the same order.

A row is skipped, and counted in ``skipped``, when the crystal has more than ``max_atoms``
rows (``too_many_rows``), when the text is longer than ``max_chars`` characters
(``too_long_text``), when the answer holds crystal markers or a reserved U2 marker
(``marker``), or when the record has no usable description or property (``invalid``).
The caps stand in for U2's 768-position limit, which counts the crystal rows too; the exact
check stays in U2's compile step, and the trainer replaces a row that fails it by the stream's
next row (``Tulu3U2Stream.replace``).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from src.data.alm_cached_shard import iter_cached_shard
from src.data.alm_dataset import CachedALMLLM4MatDataset, _partition
from src.data.modality_u2_streams import check_positive, has_u2_marker

LABEL = "ALM core"
OPTION_KEYS = frozenset(
    {
        "alm_root",
        "orb_cache",
        "orb_sha256",
        "task",
        "property_name",
        "subdir",
        "max_atoms",
        "max_chars",
    }
)
DEFAULT_MAX_ATOMS = 256
DEFAULT_MAX_CHARS = 1200
_MARKERS = ("<crystal_start>", "<crystal_end>")
# The prompt texts of ``src.data.alm_tasks.format_alm_describe`` / ``format_alm_property``;
# a test compares them with what those functions pass to the tokenizing formatter.
DESCRIBE_SYSTEM = "You are an expert at materials science and atomistic structure."
DESCRIBE_USER = "Describe the structure of this material."
PROPERTY_SYSTEM = (
    "You are a material scientist. Look at the atomistic structure of the given crystalline "
    "material and predict its property. The output must be in JSON format, e.g. "
    '{"property_name": predicted_value}. Answer as precisely and concisely as possible.'
)


def _texts(task: str, record: Mapping[str, Any], property_name: str | None) -> tuple[str, str, str]:
    """Return ``(system, user, answer)`` for one record, or raise ``ValueError``."""
    if task == "describe":
        description = record.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("ALM describe requires a nonempty description")
        return DESCRIBE_SYSTEM, DESCRIBE_USER, description
    if not isinstance(property_name, str) or not re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_]*", property_name
    ):
        raise ValueError("ALM property name must be an identifier")
    value = record.get(property_name)
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"ALM property {property_name!r} must be a finite number")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"ALM property {property_name!r} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"ALM property {property_name!r} must be a finite number")
    answer = json.dumps({property_name: number}, allow_nan=False)
    return PROPERTY_SYSTEM, f"Property name: {property_name}.", answer


class AlmU2Dataset(CachedALMLLM4MatDataset):
    """The native cached ALM reader, yielding raw text and the cached crystal."""

    def __init__(
        self,
        shard_pairs: Any,
        *,
        checkpoint_sha256: str,
        rank: int,
        world_size: int,
        task: str = "describe",
        property_name: str | None = None,
        max_atoms: int = DEFAULT_MAX_ATOMS,
        max_chars: int | None = DEFAULT_MAX_CHARS,
    ) -> None:
        check_positive("max_atoms", max_atoms)
        check_positive("max_chars", max_chars, allow_none=True)
        super().__init__(
            shard_pairs,
            None,
            task=task,
            checkpoint_sha256=checkpoint_sha256,
            max_crystal_atoms=max_atoms,
            max_merged_length=1,
            rank=rank,
            world_size=world_size,
            property_name=property_name,
            skip_overlength=True,
        )
        if task == "property" and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", property_name):
            raise ValueError("ALM property name must be an identifier")
        self.max_atoms = max_atoms
        self.max_chars = max_chars
        self.skipped: Counter[str] = Counter()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for source, cache in _partition(self.shard_pairs, self.rank, self.world_size):
            for _key, sample, crystal in iter_cached_shard(
                source,
                cache,
                structure_field="cif_structure",
                checkpoint_sha256=self.checkpoint_sha256,
            ):
                try:
                    system, user, answer = _texts(self.task, sample["record"], self.property_name)
                except ValueError:
                    self.skipped["invalid"] += 1
                    continue
                if any(marker in answer for marker in _MARKERS) or has_u2_marker(
                    system, user, answer
                ):
                    self.skipped["marker"] += 1
                    continue
                if len(crystal) > self.max_atoms:
                    self.skipped["too_many_rows"] += 1
                    continue
                if (
                    self.max_chars is not None
                    and len(system) + len(user) + len(answer) > self.max_chars
                ):
                    self.skipped["too_long_text"] += 1
                    continue
                yield {
                    "system": system,
                    "user": user,
                    "answer": answer,
                    "observations": [{"modality": "crystal", "turn": 0, "input": [crystal]}],
                }


def factories_from_options(
    options: Mapping[str, Any], *, ranks: int
) -> dict[int, Callable[[], AlmU2Dataset]]:
    """Return one dataset factory per reference rank from ``native_streams.alm_core``."""
    from src.data.omnimodal_builder import DEFAULT_ORB_SHA256, _pair_cached_shards

    # ``${VAR}`` in a path is read from the job environment, so a run config holds no path.
    root = os.path.expandvars(options["alm_root"]) if options.get("alm_root") else None
    cache = os.path.expandvars(options["orb_cache"]) if options.get("orb_cache") else None
    if not root or not cache:
        raise ValueError("native_streams.alm_core.alm_root and .orb_cache are required")
    task = options.get("task", "describe")
    subdir = options.get("subdir") or (
        "understanding/describe/train" if task == "describe" else None
    )
    if not subdir:
        raise ValueError("native_streams.alm_core.subdir is required for the property task")
    subdir = Path(subdir)
    sha = str(options.get("orb_sha256") or DEFAULT_ORB_SHA256)
    kwargs = {
        "checkpoint_sha256": sha,
        "task": task,
        "property_name": options.get("property_name"),
        "max_atoms": options.get("max_atoms", DEFAULT_MAX_ATOMS),
        "max_chars": options.get("max_chars", DEFAULT_MAX_CHARS),
    }
    pairs = _pair_cached_shards(Path(root) / subdir, Path(cache) / subdir)

    def factory(rank: int) -> Callable[[], AlmU2Dataset]:
        return lambda: AlmU2Dataset(pairs, rank=rank, world_size=ranks, **kwargs)

    return {rank: factory(rank) for rank in range(ranks)}
