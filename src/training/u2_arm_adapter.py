"""Production ``u2_native`` adapter and example provider for ``src.training.arm_workflow``.

Reference both factories from a run config as ``adapter:
src.training.u2_arm_adapter:build_adapter`` and ``provider:
src.training.u2_arm_adapter:build_provider``.

The adapter wraps the M13/M14 backend path and reimplements nothing of it:

* The model is ``U2Backend`` (``src.backends.u2_adapter``): the strict-loaded, frozen v1
  ``U2NativeForward``. Its weights never train. What trains is the admitted
  ``U2ContinuousProjector`` (768 -> 2048), which turns an example's frozen encoder
  features into turn-0 observation rows. That projector is the ``connector`` group and
  takes the connector learning rate.
* ``prepare`` compiles each example on its own with ``U2Backend.compile`` and a generator
  seeded from the record's ``augmentation_seed``, so the corruption plan is fixed before
  any forward pass and does not depend on batch composition or resharding. The counts
  are read from the compiled packs: the sum of the fixed loss weights at supervised rows,
  computed as ``masked_categorical_sums`` computes its effective weight.
* ``forward_terms`` runs ``U2Backend.training_terms`` per example and returns one ``text``
  term: the summed weighted CE as numerator and the effective weight as count, so
  numerator = batch mean x count (the S7 reduction divides by the global count).
* The IDs a microbatch carries are the IDs of the examples that were compiled, taken from
  the loaded examples and not from the plan record. A wrong example therefore shows up in
  the trace.
* An example over U2's 768 positions is rejected (``ExampleRejected``, ``over_positions``);
  with ``options.text_stream`` the trainer replaces it by the stream's next row.

Only text-route tasks are handled; a structured-decoder record is refused (the decoders
are not part of this adapter). Nothing is downloaded; assets come from the pinned local
paths in the backend options.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from src.backends import u2_adapter
from src.backends.execution import BackendBatch, Example, Observation, PositionBudgetError, Turn
from src.backends.factory import parse_backend_options
from src.backends.u2_options import ASSET_ENV
from src.benchmark import plan as bplan
from src.data.diffusion_batch import IGNORE_INDEX
from src.data.replay_trace import ScheduleRecord
from src.modules.projector import U2_FEATURE_DIM, U2ContinuousProjector, check_u2_projector
from src.training import arm_workflow as aw
from src.training.reduction import ComponentTerm

TEXT = "text"
CONNECTOR = aw.CONNECTOR_GROUP
OBSERVATION_SOURCE = "evidence"
IMPLEMENTATION = "u2-arm-adapter-v1"
# Why a compiled example is replaced by the next row of its stream (``ExampleRejected.reason``).
OVER_POSITIONS = "over_positions"
_ALLOWED_OPTIONS = frozenset(
    {
        "backend_options",
        "preset",
        "device",
        "projector_seed",
        "projector_state",
        "example_loader",
        "example_store",
        "text_route_only",
        "text_stream",
    }
)


class U2ArmError(aw.WorkflowError):
    """The U2 arm's options, examples or batch cannot support a faithful run."""


# --------------------------------------------------------------------------------------------
# Provider
# --------------------------------------------------------------------------------------------

ExampleLoader = Callable[[str, str], Mapping[str, Any]]


class U2ExampleProvider:
    """Load and check the example a plan record points to.

    ``loader(example_id, task)`` returns a mapping with ``example_id``, ``user``, ``answer``,
    optionally ``system`` and ``features`` (a floating ``[N, 768]`` tensor of frozen encoder
    features). The returned ``example_id`` is not forced to equal the record's: the adapter
    carries the loaded one into the trace, which is what exposes a wrong example.
    """

    def __init__(self, loader: ExampleLoader) -> None:
        if not callable(loader):
            raise U2ArmError("the example loader must be callable")
        self._loader = loader

    def load(self, record: ScheduleRecord) -> Mapping[str, Any]:
        """Return the checked example for ``record`` (text-route tasks only)."""
        _require_text_task(record.source)
        loaded = self._loader(record.example_id, record.source)
        if not isinstance(loaded, Mapping):
            raise U2ArmError(f"the loader returned {type(loaded).__name__}, not a mapping")
        return check_example(loaded)


def check_example(example: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one loaded example and return a plain copy."""
    out: dict[str, Any] = {}
    for key in ("example_id", "user", "answer"):
        if not isinstance(example.get(key), str):
            raise U2ArmError(f"example field {key!r} must be a string")
        out[key] = example[key]
    if not out["example_id"]:
        raise U2ArmError("example_id must not be empty")
    system = example.get("system")
    if system is not None and not isinstance(system, str):
        raise U2ArmError("example field 'system' must be a string")
    out["system"] = system
    features = example.get("features")
    if features is not None:
        if (
            not isinstance(features, Tensor)
            or features.ndim != 2
            or features.shape[0] < 1
            or features.shape[1] != U2_FEATURE_DIM
            or not features.is_floating_point()
        ):
            raise U2ArmError(f"example features must be a floating [N, {U2_FEATURE_DIM}] tensor")
        if not bool(torch.isfinite(features).all()):
            raise U2ArmError("example features must be finite")
    out["features"] = features
    return out


def _require_text_task(task: str) -> None:
    if bplan.TASK_ROUTES.get(task) != (TEXT,):
        raise U2ArmError(
            f"task {task!r} is not a text-route task; structured decoders are not part of the "
            "u2_native production adapter"
        )


def _resolve_callable(reference: str) -> Callable[..., Any]:
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise U2ArmError(f"{reference!r} must look like 'package.module:callable'")
    return getattr(importlib.import_module(module_name), attribute)  # type: ignore[no-any-return]


class _StreamRoutedProvider:
    """Serve the text-stream tasks from the Tulu 3 stream, the rest from the ID loader."""

    def __init__(self, stream: Any, fallback: U2ExampleProvider | None) -> None:
        self._stream = stream
        self._fallback = fallback

    def begin(self, start_window: int, plan: Any, cursors: Mapping[str, Any] | None = None) -> None:
        """Tell the stream the run's start window: fresh at 0, a resume otherwise.

        ``cursors`` are the stream cursors of the checkpoint a run resumes from (None when it
        saved none); the stream checks its files against them.
        """
        try:
            if cursors is None:
                self._stream.begin(start_window, plan)
            else:
                self._stream.begin(start_window, plan, cursors)
        except ValueError as exc:
            raise U2ArmError(str(exc)) from exc

    def stream_cursors(self, rank: int) -> dict[str, dict[str, Any]] | None:
        """Return the stream's cursors of rank ``rank`` for a checkpoint (None: none kept)."""
        cursors = getattr(self._stream, "cursors", None)
        return None if cursors is None else dict(cursors(rank))

    def load(self, record: ScheduleRecord) -> Mapping[str, Any]:
        _require_text_task(record.source)
        if record.source in self._stream.tasks:
            return check_example(self._stream.load(record))
        if self._fallback is None:
            raise U2ArmError(
                f"task {record.source!r} is not served by options.text_stream and no "
                "options.example_loader is set"
            )
        return self._fallback.load(record)

    def replace(self, record: ScheduleRecord, reason: str) -> Mapping[str, Any]:
        """Return the next row of the record's stream in place of a rejected one."""
        if record.source not in self._stream.tasks:
            raise U2ArmError(
                f"task {record.source!r} is looked up by example ID, so its rejected example "
                f"({reason}) has no next row to take its place"
            )
        return check_example(self._stream.replace(record, reason))


def build_provider(config: aw.WorkflowConfig) -> U2ExampleProvider | _StreamRoutedProvider:
    """Provider factory: ``options['example_loader']`` is a ``module:callable`` loader factory.

    The factory takes the config and returns ``loader(example_id, task) -> mapping``. With
    ``options['text_stream']`` the ``text_lm`` task is read from the native Tulu 3 parquet
    rows (``src.data.tulu3_u2_stream``) and ``example_loader`` is only needed for the other
    text-route tasks.
    """
    options = dict(config.options)
    reference = options.get("example_loader")
    fallback = None
    if isinstance(reference, str):
        fallback = U2ExampleProvider(_resolve_callable(reference)(config))
    stream_options = options.get("text_stream")
    if stream_options is not None:
        from src.data import tulu3_u2_stream as ts

        try:
            stream = ts.stream_from_options(stream_options, config)
        except ValueError as exc:
            raise U2ArmError(str(exc)) from exc
        return _StreamRoutedProvider(stream, fallback)
    if fallback is None:
        raise U2ArmError("options['example_loader'] (module:callable) is required")
    return fallback


# --------------------------------------------------------------------------------------------
# Adapter
# --------------------------------------------------------------------------------------------


@dataclass
class U2Prepared:
    """One collated microbatch: carried IDs, counts and one compiled batch per example."""

    carried_ids: tuple[str, ...]
    counts: Mapping[str, float]
    payload: tuple[BackendBatch, ...]


class U2ArmAdapter:
    """``ArmAdapter`` for the ``u2_native`` arm over one ``U2Backend`` and one projector."""

    arm = bplan.U2_ARM
    components = (TEXT,)

    def __init__(self, backend: Any, projector: U2ContinuousProjector) -> None:
        check_u2_projector(projector, trainable=True)
        forward = backend._forward
        self.backend = backend
        self.projector = projector.to(device=forward.device)
        self.model = backend.module
        self.device = forward.device
        self.dtype = torch.float64 if forward.dtype == torch.float64 else torch.float32
        self.objective = next(
            item.objective for item in bplan.ARM_SPECS if item.name == bplan.U2_ARM
        )

    # -- identity and parameters ---------------------------------------------------------

    def identity(self) -> dict[str, str]:
        """Return what a checkpoint must match before it is loaded."""
        identity = self.backend.identity
        binding = sorted(self.backend.binding.items())
        return {
            "arm": self.arm,
            "backend": identity.backend,
            "objective": self.objective,
            "implementation": IMPLEMENTATION,
            "backend_implementation": identity.implementation_digest,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "tokenizer_digest": identity.tokenizer_digest,
            "binding": hashlib.sha256(repr(binding).encode()).hexdigest(),
            "components": ",".join(self.components),
        }

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return the projector as the ``connector`` group; U2's own weights are frozen."""
        return {CONNECTOR: list(self.projector.parameters())}

    def component_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return the parameters the text component can reach."""
        return {TEXT: list(self.projector.parameters())}

    def objective_weights(self) -> dict[str, float]:
        """Return the objective's own coefficients (none for masked-diffusion CE)."""
        return {}

    def _named(self) -> dict[str, nn.Parameter]:
        return {f"{CONNECTOR}.{key}": value for key, value in self.projector.named_parameters()}

    def trainable_state(self) -> dict[str, Tensor]:
        """Return a copy of every trainable tensor."""
        return {key: value.detach().clone() for key, value in self._named().items()}

    def load_trainable_state(self, state: Mapping[str, Tensor]) -> None:
        """Assign trainable tensors after checking every key, shape and dtype first."""
        own = self._named()
        if set(state) != set(own):
            raise U2ArmError(
                f"trainable keys differ: missing {sorted(set(own) - set(state))}, "
                f"unexpected {sorted(set(state) - set(own))}"
            )
        for key, parameter in own.items():
            value = state[key]
            if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
                raise U2ArmError(f"trainable tensor {key!r} has the wrong shape or dtype")
        with torch.no_grad():
            for key, parameter in own.items():
                parameter.copy_(state[key])

    # -- batches -------------------------------------------------------------------------

    def prepare(
        self, records: Sequence[ScheduleRecord], examples: Sequence[Mapping[str, Any]]
    ) -> U2Prepared:
        """Compile each example with its record's seed and count the supervised weight.

        An example over U2's position budget raises ``ExampleRejected`` (``over_positions``);
        the trainer then takes the next row of the same stream for that record.
        """
        if len(records) != len(examples):
            raise U2ArmError("one example per record is required")
        batches: list[BackendBatch] = []
        total: Tensor | None = None
        for index, (record, raw) in enumerate(zip(records, examples, strict=True)):
            _require_text_task(record.source)
            example = check_example(raw)
            try:
                batch = self._compile(record, example)
            except PositionBudgetError as exc:
                raise aw.ExampleRejected(str(exc), index=index, reason=OVER_POSITIONS) from exc
            batches.append(batch)
            weight = self._effective_weight(batch)
            total = weight if total is None else total + weight
        count = 0.0 if total is None else float(total)
        return U2Prepared(
            carried_ids=tuple(batch.example_ids[0] for batch in batches),
            counts={TEXT: count} if count > 0.0 else {},
            payload=tuple(batches),
        )

    def _compile(self, record: ScheduleRecord, example: Mapping[str, Any]) -> BackendBatch:
        turns = (
            *((Turn("system", example["system"]),) if example["system"] is not None else ()),
            Turn("user", example["user"]),
            Turn("assistant", example["answer"], target=True),
        )
        observations: tuple[Observation, ...] = ()
        if example["features"] is not None:
            rows = self.projector(example["features"].to(self.device))
            observations = (Observation(0, rows, OBSERVATION_SOURCE),)
        generator = torch.Generator().manual_seed(int(record.augmentation_seed))
        with torch.enable_grad():
            return self.backend.compile(
                [Example(example["example_id"], turns, observations)],
                mode="train",
                rng=generator,
            )

    def _effective_weight(self, batch: BackendBatch) -> Tensor:
        """Return the pack's effective weight as ``masked_categorical_sums`` computes it."""
        (pack,) = batch.payload.packs
        supervised = pack.labels != IGNORE_INDEX
        return pack.loss_weights.detach().to(dtype=self.dtype)[supervised].sum()

    def forward_terms(self, prepared: U2Prepared) -> list[ComponentTerm]:
        """Run the frozen model over the microbatch and return its one ``text`` term."""
        generator = torch.Generator().manual_seed(0)
        numerator: Tensor | None = None
        count: Tensor | None = None
        for batch in prepared.payload:
            (term,) = self.backend.training_terms(batch, rng=generator)
            numerator = term.loss_sum if numerator is None else numerator + term.loss_sum
            weight = term.effective_weight
            count = weight if count is None else count + weight
        if numerator is None or count is None:
            return []
        return [ComponentTerm(TEXT, numerator, count.detach())]


# --------------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------------


def _projector(config: aw.WorkflowConfig, options: Mapping[str, Any]) -> U2ContinuousProjector:
    seed = options.get("projector_seed", config.seed)
    if type(seed) is not int or seed < 0:
        raise U2ArmError("options['projector_seed'] must be a nonnegative integer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        projector = U2ContinuousProjector()
    state_path = options.get("projector_state")
    if state_path is not None:
        state = torch.load(Path(str(state_path)), map_location="cpu", weights_only=True)
        projector.load_state_dict(state)
    return projector


def _with_environment(backend_options: Mapping[str, Any]) -> dict[str, Any]:
    """Fill asset options the config leaves unset from the preset's environment variables."""
    filled = dict(backend_options)
    for key, variable in ASSET_ENV.items():
        if filled.get(key) is None and os.environ.get(variable):
            filled[key] = os.environ[variable]
    return filled


def build_adapter(config: aw.WorkflowConfig) -> U2ArmAdapter:
    """Adapter factory: build the pinned local U2 backend and a seeded projector.

    ``config.options`` holds ``backend_options`` (the ``u2_native`` option mapping with the
    pinned local assets), ``device`` (``cpu``, ``cuda:<i>`` or ``xpu:<i>``), optional
    ``preset``, ``projector_seed`` and ``projector_state`` (a state dict file, loaded with
    ``weights_only``). An asset option the config leaves unset is read from its
    ``PRISM_U2_*`` variable (``src.backends.u2_options.ASSET_ENV``). ``example_store`` and
    ``text_route_only`` belong to the provider and the plan (``src.training.u2_example_store``)
    and are only accepted here. Nothing is downloaded.
    """
    if config.arm != bplan.U2_ARM:
        raise U2ArmError(f"this adapter trains {bplan.U2_ARM}, not {config.arm!r}")
    if config.objective is not None:
        raise U2ArmError("the u2_native arm has no objective override")
    options = dict(config.options)
    unknown = sorted(set(options) - _ALLOWED_OPTIONS)
    if unknown:
        raise U2ArmError(f"unknown u2_native arm options: {unknown}")
    backend_options = options.get("backend_options")
    if not isinstance(backend_options, Mapping):
        raise U2ArmError("options['backend_options'] (a mapping) is required")
    parsed = parse_backend_options(bplan.U2_ARM, _with_environment(backend_options))
    backend = u2_adapter.create_backend(
        parsed, preset=str(options.get("preset", "u2_native")), device=options.get("device")
    )
    return U2ArmAdapter(backend, _projector(config, options))
