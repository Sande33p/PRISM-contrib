"""Local-file example loader and text-route mixture for the production ``u2_native`` arm.

Reference the factory from a run config as ``options.example_loader:
src.training.u2_example_store:make_loader``; its settings are ``options.example_store``.

On-disk layout (the contract; the files are produced on Aurora, nothing here downloads)::

    <rows_dir>/<task>.jsonl            one JSON object per line, one file per text-route task
    <features_dir>/<task>/<hex>.pt     optional, one tensor file per example that has features

A row holds ``example_id`` (the frozen manifest's ID), ``task``, ``user`` and ``answer``
(strings), ``system`` (string or null) and ``features`` (true when a feature file exists).
``<hex>`` is the 24 hex digits of the example ID, so a path never depends on free text. A
feature file is a floating ``[N, 768]`` tensor written with ``torch.save`` and read with
``weights_only=True``. A multi-turn conversation is flattened by whoever writes the rows
(earlier turns into ``user``, the final assistant turn is ``answer``).

The loader serves only IDs that are training records of the frozen manifest, only for
text-route tasks, and refuses everything else: an unknown or held-out ID, a task that does
not match the record, a row that is missing, duplicated or labelled with another ID, a
feature file that is missing although the row promises it. Construction checks that every
training ID of every text-route task has a row, so a gap is found before the first step.

``text_route_mixture`` derives the mixture of the U2 runs: the PR #21 preset restricted to
text-route tasks, less any task the run config excludes (``options.exclude_tasks``), with the
remaining weights renormalized per modality and across modalities. It is not the matched
six-task plan, and its plan digest differs.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.benchmark import plan as bplan
from src.data import split_manifest as sm
from src.modules.projector import U2_FEATURE_DIM
from src.training import arm_workflow as aw

_ID = re.compile(r"(?P<task>[a-z][a-z0-9_]{0,63}):(?P<hex>[0-9a-f]{24})")
_STORE_KEYS = frozenset({"rows_dir", "features_dir"})


class ExampleStoreError(aw.WorkflowError):
    """The rows or features on disk cannot support a faithful run."""


def text_route_tasks() -> tuple[str, ...]:
    """Return the tasks whose only route is text, in the benchmark's order."""
    return tuple(task for task, routes in bplan.TASK_ROUTES.items() if routes == ("text",))


def text_route_mixture(
    mixture: Mapping[str, Any], preset: str, *, exclude: Sequence[str] = ()
) -> dict[str, Any]:
    """Return ``mixture`` with ``preset`` restricted to text-route tasks.

    Tasks with a structured decoder are dropped, and so is every task in ``exclude``; then the
    weights inside each modality and across the remaining modalities are renormalized (the
    hierarchical resolver refuses a distribution that does not sum to one). A task in
    ``exclude`` must be a text-route task the preset draws, so a misspelt one is refused
    instead of leaving the mixture as it was. Every other preset is left as it was.
    """
    out = copy.deepcopy(dict(mixture))
    presets = out.get("presets")
    if not isinstance(presets, dict) or preset not in presets:
        raise ExampleStoreError(f"the mixture has no preset {preset!r}")
    chosen = presets[preset]
    keep = set(text_route_tasks())
    drawn = {
        task
        for modality, weight in chosen["modality_weights"].items()
        if weight > 0
        for task, value in chosen["within_modality"].get(modality, {}).items()
        if task in keep and value > 0
    }
    absent = sorted(set(exclude) - drawn)
    if absent:
        raise ExampleStoreError(
            f"cannot exclude {absent}: preset {preset!r} draws no such text-route task "
            f"(it draws {sorted(drawn)})"
        )
    keep -= set(exclude)
    within: dict[str, dict[str, float]] = {}
    modality_weight: dict[str, float] = {}
    for modality, weight in chosen["modality_weights"].items():
        tasks = {
            task: float(value)
            for task, value in chosen["within_modality"].get(modality, {}).items()
            if task in keep and value > 0
        }
        if weight > 0 and tasks:
            total = sum(tasks.values())
            within[modality] = {task: value / total for task, value in tasks.items()}
            modality_weight[modality] = float(weight)
    if not within:
        left = f" once {sorted(exclude)} are excluded" if exclude else ""
        raise ExampleStoreError(f"preset {preset!r} holds no text-route task{left}")
    total = sum(modality_weight.values())
    chosen["modality_weights"] = {key: value / total for key, value in modality_weight.items()}
    chosen["within_modality"] = within
    return out


def _safe_dir(value: object, key: str) -> Path:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ExampleStoreError(f"options.example_store.{key} must be a nonempty path string")
    return Path(value)


class U2ExampleStore:
    """Rows JSONL plus a feature store, restricted to a manifest's training IDs."""

    def __init__(
        self, manifest: sm.SplitManifest, rows_dir: Path, features_dir: Path | None
    ) -> None:
        self.rows_dir = rows_dir
        self.features_dir = features_dir
        self.train: dict[str, str] = {}
        for task in text_route_tasks():
            for record in manifest.records_for(task, "train"):
                self.train[record.example_id] = record.task
        self._offsets: dict[str, tuple[Path, int]] = {}
        for task in sorted(set(self.train.values())):
            self._index(task)
        missing = sorted(set(self.train) - set(self._offsets))
        if missing:
            raise ExampleStoreError(
                f"{len(missing)} training IDs have no row (first: {missing[0]!r}); "
                "the rows files must cover every training ID of every text-route task"
            )

    def _index(self, task: str) -> None:
        path = self.rows_dir / f"{task}.jsonl"
        if not path.is_file():
            raise ExampleStoreError(f"the rows file for task {task!r} is missing")
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = self._parse(line, path)
                example_id = row["example_id"]
                if self.train.get(example_id) != task:
                    continue
                if example_id in self._offsets:
                    raise ExampleStoreError(f"duplicate row for {example_id!r}")
                self._offsets[example_id] = (path, offset)

    @staticmethod
    def _parse(line: bytes, path: Path) -> dict[str, Any]:
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ExampleStoreError(f"{path.name}: a row is not valid JSON") from exc
        if not isinstance(row, dict) or not isinstance(row.get("example_id"), str):
            raise ExampleStoreError(f"{path.name}: a row needs a string example_id")
        return row

    def load(self, example_id: str, task: str) -> dict[str, Any]:
        """Return the example of one training ID, or raise."""
        want = self.train.get(example_id)
        if want is None:
            raise ExampleStoreError(f"{example_id!r} is not a training ID of the frozen manifest")
        if task != want:
            raise ExampleStoreError(f"{example_id!r} belongs to task {want!r}, not {task!r}")
        path, offset = self._offsets[example_id]
        with path.open("rb") as handle:
            handle.seek(offset)
            row = self._parse(handle.readline(), path)
        if row["example_id"] != example_id or row.get("task") != task:
            raise ExampleStoreError(f"the row at the indexed offset is not {example_id!r}")
        for key in ("user", "answer"):
            if not isinstance(row.get(key), str):
                raise ExampleStoreError(f"{example_id!r}: row field {key!r} must be a string")
        system = row.get("system")
        if system is not None and not isinstance(system, str):
            raise ExampleStoreError(f"{example_id!r}: row field 'system' must be a string")
        flag = row.get("features")
        if type(flag) is not bool:
            raise ExampleStoreError(f"{example_id!r}: row field 'features' must be true or false")
        return {
            "example_id": example_id,
            "user": row["user"],
            "answer": row["answer"],
            "system": system,
            "features": self._features(example_id, task) if flag else None,
        }

    def feature_path(self, example_id: str, task: str) -> Path:
        """Return where the feature file of ``example_id`` lives."""
        if self.features_dir is None:
            raise ExampleStoreError(
                "the row has features but options.example_store has no features_dir"
            )
        match = _ID.fullmatch(example_id)
        if match is None or match["task"] != task:
            raise ExampleStoreError(f"{example_id!r} is not an opaque ID of task {task!r}")
        return self.features_dir / task / f"{match['hex']}.pt"

    def _features(self, example_id: str, task: str) -> torch.Tensor:
        path = self.feature_path(example_id, task)
        if not path.is_file():
            raise ExampleStoreError(f"{example_id!r}: the feature file {path.name} is missing")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 2
            or value.shape[0] < 1
            or value.shape[1] != U2_FEATURE_DIM
            or not value.is_floating_point()
        ):
            raise ExampleStoreError(
                f"{example_id!r}: features must be a floating [N, {U2_FEATURE_DIM}]"
            )
        return value

    def verify_features(self) -> int:
        """Load every promised feature file once (slow on a large store); return the count."""
        count = 0
        for example_id, task in sorted(self.train.items()):
            path, offset = self._offsets[example_id]
            with path.open("rb") as handle:
                handle.seek(offset)
                row = self._parse(handle.readline(), path)
            if row.get("features") is True:
                self._features(example_id, task)
                count += 1
        return count


def make_loader(config: aw.WorkflowConfig) -> Any:
    """Factory for ``options.example_loader``: ``factory(config) -> loader(example_id, task)``."""
    options = dict(config.options).get("example_store")
    if not isinstance(options, Mapping):
        raise ExampleStoreError("options['example_store'] (rows_dir, features_dir) is required")
    unknown = sorted(set(options) - _STORE_KEYS)
    if unknown:
        raise ExampleStoreError(f"unknown example_store options: {unknown}")
    features = options.get("features_dir")
    store = U2ExampleStore(
        aw.load_manifest(config),
        _safe_dir(options.get("rows_dir"), "rows_dir"),
        None if features is None else _safe_dir(features, "features_dir"),
    )
    return store.load


def main(argv: Sequence[str] | None = None) -> int:
    """Check a run config's rows (and with ``--features`` every feature file); print counts."""
    import argparse

    parser = argparse.ArgumentParser(description="Check the U2 example store of a run config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--features", action="store_true")
    args = parser.parse_args(argv)
    config = aw.load_config(args.config)
    options = dict(config.options).get("example_store")
    if not isinstance(options, Mapping):
        raise SystemExit("error: options['example_store'] is required")
    features = options.get("features_dir")
    try:
        store = U2ExampleStore(
            aw.load_manifest(config),
            _safe_dir(options.get("rows_dir"), "rows_dir"),
            None if features is None else _safe_dir(features, "features_dir"),
        )
        found = store.verify_features() if args.features else None
    except aw.WorkflowError as exc:
        print(f"error: {exc}")
        return 2
    per_task: dict[str, int] = {}
    for task in store.train.values():
        per_task[task] = per_task.get(task, 0) + 1
    print(aw.canonical_json({"train_ids": per_task, "feature_files_checked": found}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
