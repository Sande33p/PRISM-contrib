"""Production Nemotron adapter and example provider for ``src.training.arm_workflow``.

``create_arm_adapter`` and ``create_example_provider`` are the ``module:callable``
factories a real ``nemotron_diffusion_14b`` run uses as ``adapter`` and ``provider``::

    adapter: src.training.nemotron_arm:create_arm_adapter
    provider: src.training.nemotron_arm:create_example_provider

The adapter wraps :class:`~src.backends.nemotron_adapter.NemotronDiffusionBackend`, so a batch
runs the M15 layout path (``compile_joint_sft`` or ``compile_alignment`` and
``encode_layout``) that the benchmark's Nemotron backend runs. Released NVIDIA code is never
vendored: the backend loads it from ``PRISM_NEMOTRON_CODE_DIR`` (or ``code_dir``) and the
weights from ``PRISM_NEMOTRON_WEIGHTS_DIR`` (or ``weights_dir``), both local folders.

Components. Joint SFT (``nemotron_joint_sft``) has two: ``nemotron_causal_ce`` (every answer
row, the numerator is the sum of token losses and the count is the number of answer rows) and
``nemotron_block_diffusion`` (the sum of ``CE / p`` over the corrupted noisy rows, counted by
those rows). The diffusion coefficient is applied once, as the component weight
(``objective_weights``). Masked alignment (``nemotron_masked_alignment``) has one. The numerator
is the backend's ``loss_sum`` and the count its ``effective_weight``, so the S7 reduction
(``src.training.reduction``) divides by the global count; nothing here normalizes a batch.

Corruption. Each answer's flags come from ``draw_corruption`` with the run seed and the key
``"<example id>|<augmentation seed>"`` for the answer's turn. The draw therefore depends on the
logical sample, its occurrence in the plan and its turn, and not on the batch it landed in,
its position there, the rank or the resharding. The counts are fixed in ``prepare`` from the
same draw, before any forward pass.

Carried IDs. ``Prepared.carried_ids`` are the IDs of the compiled batch (the examples the
provider actually returned), so a provider that returns the wrong example shows up in the trace.

Scope. Text tasks only (``alm_core``, ``scits_qa``, ``kegg_qa``, ``text_lm``); the structured
tasks need their decoders and are refused with an error. The trainable set is explicit
(``options.trainable``, glob patterns over parameter paths); nothing is trainable by default.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from src.backends import nemotron_adapter as backend_module
from src.backends.execution import BackendBatch, Example, Observation, Turn
from src.backends.nemotron_options import (
    CODE_DIR_ENV,
    JOINT_SFT,
    WEIGHTS_DIR_ENV,
    parse_options,
)
from src.benchmark import plan as bplan
from src.data import split_manifest as sm
from src.data.replay_trace import ScheduleRecord
from src.layout import nemotron as layouts
from src.training import arm_workflow as aw
from src.training import reduction as red

IMPLEMENTATION = "nemotron-arm-adapter-v1"
PRESET = bplan.NEMOTRON_ARM
GROUP = "language"
TEXT_TASKS = tuple(task for task, route in bplan.TASK_ROUTES.items() if route == ("text",))
ADAPTER_OPTIONS = ("backend_options", "trainable", "device")
PROVIDER_OPTIONS = ("row_reader", "rows_path")


class NemotronArmError(aw.WorkflowError):
    """The Nemotron arm cannot build or run what the config asks for."""


# --------------------------------------------------------------------------------------------
# Adapter
# --------------------------------------------------------------------------------------------


def corruption_key(example_id: str, augmentation_seed: int) -> str:
    """Return the stable key of one planned example's corruption."""
    return f"{example_id}|{augmentation_seed}"


def _components(objective: str) -> tuple[str, ...]:
    if objective == JOINT_SFT:
        return (layouts.CAUSAL_TERM, layouts.DIFFUSION_TERM)
    return (layouts.ALIGNMENT_TERM,)


class NemotronArmAdapter:
    """The ``ArmAdapter`` of the Nemotron arm: collation, counts and loss terms.

    Args:
        backend: A constructed Nemotron backend (its policy is the arm's objective).
        config: The workflow config (``arm``, ``seed`` and ``options``).
        trainable: Glob patterns over the model's parameter paths; the matching parameters are
            made trainable and every other parameter is frozen.
    """

    arm = bplan.NEMOTRON_ARM

    def __init__(
        self,
        backend: backend_module.NemotronDiffusionBackend,
        config: aw.WorkflowConfig,
        *,
        trainable: Sequence[str],
    ) -> None:
        if config.arm != bplan.NEMOTRON_ARM:
            raise NemotronArmError(f"this adapter trains {bplan.NEMOTRON_ARM}, not {config.arm!r}")
        self.backend = backend
        self.config = config
        self.objective = backend.options.policy
        wanted = config.objective or JOINT_SFT
        if self.objective != wanted:
            raise NemotronArmError(
                f"the backend policy is {self.objective!r} but the config trains {wanted!r}"
            )
        self.components = _components(self.objective)
        self.coefficient = float(backend.options.diffusion_coefficient)
        self._selected = self._select(trainable)
        self._eval_rng = torch.Generator().manual_seed(config.seed)

    # The workflow puts ``adapter.model`` in training mode before the first window.
    @property
    def model(self) -> nn.Module:
        """Return the wrapped released model."""
        return self.backend.module  # type: ignore[no-any-return]

    def _select(self, patterns: Sequence[str]) -> dict[str, nn.Parameter]:
        import fnmatch

        if isinstance(patterns, str) or not patterns:
            raise NemotronArmError(
                "options.trainable must list glob patterns over parameter paths "
                "(use ['*'] to train everything); nothing is trainable by default"
            )
        chosen: dict[str, nn.Parameter] = {}
        for path, parameter in self.model.named_parameters():
            if any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns):
                chosen[path] = parameter
        unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(k, p) for k in chosen)]
        if unmatched:
            raise NemotronArmError(f"trainable patterns match no parameter: {unmatched}")
        self.model.requires_grad_(False)
        for parameter in chosen.values():
            parameter.requires_grad_(True)
        return chosen

    # -- identity and parameters ---------------------------------------------------------

    def identity(self) -> dict[str, str]:
        """Return what a checkpoint must match before it is loaded."""
        ident = self.backend.identity
        options = self.backend.options
        shapes = [(path, list(p.shape), str(p.dtype)) for path, p in self._selected.items()]
        return {
            "arm": self.arm,
            "backend": ident.backend,
            "objective": self.objective,
            "implementation": IMPLEMENTATION,
            "model_id": ident.model_id,
            "revision": ident.revision,
            "tokenizer_digest": ident.tokenizer_digest,
            "backend_implementation": ident.implementation_digest,
            "eps": repr(options.eps),
            "diffusion_coefficient": repr(self.coefficient),
            "components": ",".join(self.components),
            "trainable": aw.digest_of(shapes),
        }

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return the trainable parameters (one group, at the base learning rate)."""
        return {GROUP: list(self._selected.values())}

    def component_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return the parameters each component reaches (the whole selected set)."""
        return {name: list(self._selected.values()) for name in self.components}

    def objective_weights(self) -> dict[str, float]:
        """Return the objective's own coefficients (applied once, as component weights)."""
        if self.objective == JOINT_SFT:
            return {layouts.CAUSAL_TERM: 1.0, layouts.DIFFUSION_TERM: self.coefficient}
        return {}

    def trainable_state(self) -> dict[str, Tensor]:
        """Return a copy of every trainable tensor, keyed by parameter path."""
        return {path: p.detach().clone() for path, p in self._selected.items()}

    def load_trainable_state(self, state: Mapping[str, Tensor]) -> None:
        """Assign trainable tensors after checking every key, shape and dtype first."""
        if set(state) != set(self._selected):
            missing = sorted(set(self._selected) - set(state))
            extra = sorted(set(state) - set(self._selected))
            raise NemotronArmError(f"trainable keys differ: missing {missing}, unexpected {extra}")
        for path, parameter in self._selected.items():
            value = state[path]
            if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
                raise NemotronArmError(f"trainable tensor {path!r} has the wrong shape or dtype")
        with torch.no_grad():
            for path, parameter in self._selected.items():
                parameter.copy_(state[path])

    # -- batches -------------------------------------------------------------------------

    def prepare(
        self, records: Sequence[ScheduleRecord], examples: Sequence[Mapping[str, Any]]
    ) -> aw.Prepared:
        """Lay out one microbatch, fix its corruption by logical sample and turn, count targets."""
        if len(records) != len(examples):
            raise NemotronArmError("one example per record is required")
        items: list[Example] = []
        for example in examples:
            task = example.get("task")
            if task not in TEXT_TASKS:
                raise NemotronArmError(
                    f"task {task!r} needs a structured decoder; this adapter trains the text "
                    f"tasks {TEXT_TASKS}"
                )
            item = example.get("example")
            if not isinstance(item, Example):
                raise NemotronArmError("the provider's example must carry an Example")
            if item.target_index is None:
                raise NemotronArmError(
                    f"example {item.example_id!r} has no target answer; the arm trains answers"
                )
            items.append(item)
        batch = self.backend.compile(items, mode="train", rng=self._eval_rng)
        keys = {
            index: corruption_key(item.example_id, record.augmentation_seed)
            for index, (item, record) in enumerate(zip(items, records, strict=True))
        }
        payload = batch.payload
        assert payload.layout is not None
        corruption = layouts.draw_corruption(
            payload.layout, seed=self.config.seed, eps=self.backend.options.eps, keys=keys
        )
        draws = payload.draws
        if draws is not None:
            draws = tuple(
                _mask_draw(sequence, corruption[(index, _turn(payload.layout, index))])
                for index, sequence in enumerate(payload.sequences)
            )
        payload = dataclasses.replace(
            payload,
            corruption=corruption,
            draws=draws,
            seed=self.config.seed,
        )
        batch = dataclasses.replace(batch, payload=payload)
        counts = layouts.term_counts(payload.layout, corruption)
        return aw.Prepared(
            carried_ids=tuple(batch.example_ids),
            counts={name: float(value) for name, value in counts.items() if value > 0},
            payload=batch,
        )

    def forward_terms(self, prepared: aw.Prepared) -> list[red.ComponentTerm]:
        """Run the layout path and return one sum-and-count term per scored component."""
        batch = prepared.payload
        if not isinstance(batch, BackendBatch):
            raise NemotronArmError("the prepared batch was not compiled by this adapter")
        terms = []
        for term in self.backend.training_terms(batch, rng=self._eval_rng):
            count = term.effective_weight.detach().to(term.loss_sum.dtype)
            if float(count) == 0.0:
                continue
            terms.append(red.ComponentTerm(term.name, term.loss_sum, count))
        return terms


def _turn(layout: layouts.NemotronLayout, sample_id: int) -> int:
    (turn,) = {s.turn_id for task in layout.tasks for s in task.answers if s.sample_id == sample_id}
    return turn


def _mask_draw(
    sequence: backend_module.CompactSequence, record: layouts.AnswerCorruption
) -> backend_module.MaskDraw:
    masked = torch.zeros(sequence.length, dtype=torch.bool)
    masked[sequence.answer] = torch.tensor(record.masked, dtype=torch.bool)
    return backend_module.MaskDraw(
        t=torch.tensor(record.t, dtype=torch.float32),
        p=torch.tensor(record.p, dtype=torch.float32),
        masked=masked,
    )


def create_arm_adapter(config: aw.WorkflowConfig) -> NemotronArmAdapter:
    """Build the adapter from the local released code and weights folders (no download).

    ``config.options`` may hold ``backend_options`` (the backend's own options; ``code_dir``
    and ``weights_dir`` default to ``PRISM_NEMOTRON_CODE_DIR`` and ``PRISM_NEMOTRON_WEIGHTS_DIR``),
    ``trainable`` (required glob patterns) and ``device``. ``config.objective`` picks joint SFT
    (default) or the masked-alignment sensitivity run.
    """
    options = dict(config.options)
    unknown = sorted(set(options) - set(ADAPTER_OPTIONS) - set(PROVIDER_OPTIONS))
    if unknown:
        raise NemotronArmError(f"unknown adapter options {unknown}; allowed {ADAPTER_OPTIONS}")
    raw = dict(options.get("backend_options") or {})
    objective = config.objective or JOINT_SFT
    if raw.setdefault("policy", objective) != objective:
        raise NemotronArmError("backend_options.policy contradicts the config objective")
    for key, env in (("code_dir", CODE_DIR_ENV), ("weights_dir", WEIGHTS_DIR_ENV)):
        if raw.get(key) is None and os.environ.get(env):
            raw[key] = os.environ[env]
    parsed = parse_options(raw)
    device = options.get("device")
    backend = backend_module.create_backend(
        parsed, preset=PRESET, device=torch.device(device) if device else None
    )
    return NemotronArmAdapter(backend, config, trainable=options.get("trainable") or ())


# --------------------------------------------------------------------------------------------
# Provider
# --------------------------------------------------------------------------------------------


class RowReader:
    """Reads the conversation behind one split-manifest record (the contract of a reader).

    ``read`` returns a mapping with ``turns`` (a list of ``{"role", "text", "target"}``) and
    optionally ``observations`` (a list of ``{"turn", "rows", "label"}`` whose ``rows`` are
    projected ``[n, width]`` tensors).
    """

    def read(self, record: sm.SplitRecord) -> Mapping[str, Any]:  # pragma: no cover - interface
        """Return the conversation of ``record``."""
        raise NotImplementedError


class JsonlRowReader(RowReader):
    """Rows exported to a JSON-lines file: one ``{"example_id", "turns"}`` object per line."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.rows: dict[str, Mapping[str, Any]] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                self.rows[str(row["example_id"])] = row

    def read(self, record: sm.SplitRecord) -> Mapping[str, Any]:
        """Return the exported row of ``record`` (an error when the file lacks it)."""
        try:
            return self.rows[record.example_id]
        except KeyError:
            raise NemotronArmError(f"the rows file has no row for {record.example_id!r}") from None


class NemotronExampleProvider:
    """Builds backend examples for planned records of the frozen manifest, training rows only."""

    def __init__(self, manifest: sm.SplitManifest, reader: RowReader) -> None:
        self.reader = reader
        self.records = {record.example_id: record for record in manifest.records}

    def load(self, record: ScheduleRecord) -> Mapping[str, Any]:
        """Return the example the plan assigns to ``record``, built from the manifest's row."""
        found = self.records.get(record.example_id)
        if found is None:
            raise NemotronArmError(f"{record.example_id!r} is not in the frozen manifest")
        if found.role != "train":
            raise NemotronArmError(f"{record.example_id!r} is a {found.role} record, not training")
        if found.task not in TEXT_TASKS:
            raise NemotronArmError(
                f"{record.example_id!r} is a {found.task!r} record; this arm trains {TEXT_TASKS}"
            )
        row = self.reader.read(found)
        turns = tuple(
            Turn(str(turn["role"]), str(turn["text"]), bool(turn.get("target", False)))
            for turn in row["turns"]
        )
        observations = tuple(
            Observation(int(item["turn"]), item["rows"], str(item.get("label", "row")))
            for item in row.get("observations", ())
        )
        example = Example(found.example_id, turns, observations)
        return {"example_id": found.example_id, "task": found.task, "example": example}


def create_example_provider(config: aw.WorkflowConfig) -> NemotronExampleProvider:
    """Build the provider: the frozen manifest plus the reader chosen by ``options.row_reader``.

    ``row_reader`` is a ``module:callable`` taking the config, or empty with ``rows_path`` set
    for :class:`JsonlRowReader`.
    """
    options = dict(config.options)
    manifest = aw.load_manifest(config)
    reference = options.get("row_reader")
    if reference:
        reader = aw._resolve(reference)(config)
    elif options.get("rows_path"):
        reader = JsonlRowReader(options["rows_path"])
    else:
        raise NemotronArmError("options.row_reader or options.rows_path is required")
    return NemotronExampleProvider(manifest, reader)
