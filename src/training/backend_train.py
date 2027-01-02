"""Train an adapter-built backend (first: ``u2_native``) through ``src/train.py``.

``src/train.py`` selects this module when ``model.backend`` is an adapter-built backend
that has a training workflow here (``ADAPTER_TRAINING_BACKENDS``); every other adapter-built
backend still fails with a precise error. Nothing in the AR path (backbone helpers,
tokenizer, collators, trainers) runs for these backends.

What is reused, not copied:

* The model is PRISM's ``UnifiedTransformer`` built with the backend on this rank's device.
  Its frozen backbone is never wrapped, moved or given an optimizer. What trains is the
  library frontend: the encoders and projectors the config leaves trainable
  (``freeze_encoders``), and optionally the admitted ``U2ContinuousProjector``. Opt-in, for a
  separate experiment that is not matched with the frozen arms, ``options.backbone_lora``
  attaches low-rank adapters to the backbone (``src.backends.u2_lora``; the base weights stay
  frozen) and trains them as the ``backbone_lora`` group, so language-only rows train them too.
* The loop is ``trainer_zone_a_new.ModelTrainer``: the schedule plan from the frozen split
  manifest, the S7 reduction (counts pass, per-microbatch backward, clip, clear inactive
  gradients), the replay trace with one snapshot per rank next to each checkpoint, and the
  verified resume. Data parallelism comes from ``torch.distributed``: ``all_reduce`` for the
  counts, and ``GradientSync`` for the gradient mean over the trainable tensors only.
* Examples are looked up by the plan's example ID through ``options.example_loader`` (a
  ``module:callable``, for example ``src.training.u2_example_store:make_loader``). A row may
  carry ``features`` (frozen 768-wide encoder features, for the U2 projector) and/or
  ``observations`` (raw modality inputs for the library encoder and projector, which go
  through ``UnifiedTransformer.observation_records``).

Everything is configured by a ``u2_train`` mapping in the Hydra config (see
``docs/training/training.md``); this module imports no backend adapter at import time. The
Hydra settings a ``src/train.py`` run already has are not ignored: ``system.seed`` is the run
seed, the training budget keys (``training.max_steps`` and the rest of ``HYDRA_FIELDS``) fill
the run-config fields the file leaves out and must agree with the ones it sets, and
``training.resume_from_checkpoint`` is the checkpoint a run resumes from.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
import torch.distributed as dist
from torch import Tensor, nn

from src.backends.execution import BackendBatch, Example, Observation, PositionBudgetError, Turn
from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.data.diffusion_batch import IGNORE_INDEX
from src.training import arm_workflow as aw
from src.training.reduction import ComponentTerm
from src.training.trainer_zone_a_new import (
    BackendTrainError,
    ExampleRejected,
    GradientSync,
    ModelTrainer,
    _accelerator_all_reduce,
    accelerator_runtime,
)

TEXT = "text"
CONNECTOR = aw.CONNECTOR_GROUP
ENCODER = "encoder"
# The optimizer group of the opt-in backbone adapters (options.backbone_lora).
LORA = "backbone_lora"
# What a window of a run with backbone adapters logs (train_log.jsonl "adapter", perf.jsonl
# "adapter/<key>"): the adapted F.linear calls of its training forwards, summed over the ranks,
# and the total L2 norm of the lora_b tensors after its update.
LORA_CALLS = "lora_adapted_calls"
LORA_B_NORM = "lora_b_norm"
SECTION = "u2_train"
IMPLEMENTATION = "backend-train-v1"
# Why a compiled row is replaced by the next row of its stream (``ExampleRejected.reason``).
OVER_POSITIONS = "over_positions"
ADAPTER_TRAINING_BACKENDS: dict[str, str] = {"u2_native": bplan.U2_ARM}
OBSERVATION_MODALITIES = ("image", "time_series", "crystal", "dna")
ALLOWED_OPTIONS = frozenset(
    {
        "example_loader",
        "example_store",
        "text_route_only",
        "exclude_tasks",
        "text_stream",
        "native_streams",
        "u2_projector",
        "projector_seed",
        "projector_state",
        LORA,
    }
)
_SECTION_KEYS = frozenset({"config", "resume", "until_window", "use_accelerate"})
# The longest output directory the ranks exchange (bytes of its UTF-8 form; PATH_MAX).
_PATH_BYTES = 4096
# Options of tools/train_arm.py run configs (u2_arm_adapter) that this path takes elsewhere.
TRAIN_ARM_OPTIONS = frozenset({"device", "backend_options"})
REPO_ROOT: Final = Path(__file__).resolve().parents[2]
# Run-config fields that a src/train.py run also sets through Hydra, with that Hydra key. A
# field the run config leaves out takes the Hydra value; one it sets must agree with it.
HYDRA_FIELDS: Final = (
    ("windows", "training.max_steps"),
    ("accumulation", "training.gradient_accumulation_steps"),
    ("per_rank_batch", "training.batch_size"),
    ("learning_rate", "training.learning_rate"),
    ("lr_connector", "training.lr_connector"),
    ("weight_decay", "training.weight_decay"),
    ("scheduler_type", "training.scheduler_type"),
    ("warmup_steps", "training.warmup_steps"),
    ("save_every", "training.save_every_n_steps"),
    ("eval_every", "training.eval_every_n_steps"),
    ("sample_every", "data.sample_every"),
    ("grad_clip", "training.u2.grad_clip"),
    ("dry_run", "training.u2.dry_run"),
    ("manifest_path", "training.u2.manifest_path"),
    ("manifest_digest", "training.u2.manifest_digest"),
    ("plan_digest", "training.u2.plan_digest"),
    ("options.text_route_only", "training.u2.text_route_only"),
)
# training.u2 keys with no run-config counterpart here: a value other than null is refused.
UNREAD_U2_KEYS: Final = (
    "plan",
    "trace_dir",
    "example_store.rows_dir",
    "example_store.features_dir",
)


# --------------------------------------------------------------------------------------------
# Counts
# --------------------------------------------------------------------------------------------

CountFn = Callable[[BackendBatch], Mapping[str, float]]


def u2_counts(batch: BackendBatch) -> dict[str, float]:
    """Return the supervised weight of one compiled U2 batch (one example, one pack).

    This is the effective weight ``masked_categorical_sums`` computes: the sum of the fixed
    loss weights at supervised rows, known before any forward pass.
    """
    (pack,) = batch.payload.packs
    supervised = pack.labels != IGNORE_INDEX
    dtype = torch.float64 if pack.loss_weights.dtype == torch.float64 else torch.float32
    weight = pack.loss_weights.detach().to(dtype=dtype)[supervised].sum()
    count = float(weight)
    return {TEXT: count} if count > 0.0 else {}


_COUNTERS: dict[str, CountFn] = {"u2_native": u2_counts}


# --------------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------------


def _check_observations(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise BackendTrainError("example field 'observations' must be a list")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise BackendTrainError("each observation must be a mapping")
        unknown = sorted(set(item) - {"modality", "turn", "input"})
        if unknown:
            raise BackendTrainError(f"unknown observation keys: {unknown}")
        modality, turn = item.get("modality"), item.get("turn")
        if modality not in OBSERVATION_MODALITIES:
            raise BackendTrainError(f"observation modality must be one of {OBSERVATION_MODALITIES}")
        if modality in seen:
            raise BackendTrainError(f"two observations of modality {modality!r} in one example")
        if type(turn) is not int or turn < 0:
            raise BackendTrainError("observation 'turn' must be a nonnegative integer")
        if item.get("input") is None:
            raise BackendTrainError("an observation needs its 'input'")
        seen.add(modality)
        out.append({"modality": modality, "turn": turn, "input": item["input"]})
    return out


def check_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one loaded row (the U2 text fields plus optional observations)."""
    from src.training import u2_arm_adapter as ua

    try:
        out = ua.check_example({key: value for key, value in row.items() if key != "observations"})
    except aw.WorkflowError as exc:
        raise BackendTrainError(str(exc)) from exc
    out["observations"] = _check_observations(row.get("observations"))
    return out


class BackendExampleProvider:
    """Load and check the row a plan record points to (text-route tasks only)."""

    def __init__(self, loader: Callable[[str, str], Mapping[str, Any]]) -> None:
        if not callable(loader):
            raise BackendTrainError("the example loader must be callable")
        self._loader = loader

    def load(self, record: rt.ScheduleRecord) -> Mapping[str, Any]:
        """Return the checked row for ``record``; the loaded ID is not forced to the plan's."""
        if bplan.TASK_ROUTES.get(record.source) != (TEXT,):
            raise BackendTrainError(
                f"task {record.source!r} is not a text-route task; structured decoders are not "
                "part of this training path"
            )
        loaded = self._loader(record.example_id, record.source)
        if not isinstance(loaded, Mapping):
            raise BackendTrainError(f"the loader returned {type(loaded).__name__}, not a mapping")
        return check_row(loaded)


class _StreamRoutedProvider:
    """Serve the text-stream tasks from the Tulu 3 stream, the rest from the ID loader."""

    def __init__(self, stream: Any, fallback: BackendExampleProvider | None) -> None:
        self._stream = stream
        self._fallback = fallback

    def begin(
        self,
        start_window: int,
        plan: rt.SchedulePlan,
        cursors: Mapping[str, Any] | None = None,
    ) -> None:
        """Tell the streams the run's start window: fresh at 0, a resume otherwise.

        ``cursors`` are the stream cursors of the checkpoint a run resumes from (None when it
        saved none); each stream checks its files against them.
        """
        try:
            if cursors is None:
                self._stream.begin(start_window, plan)
            else:
                self._stream.begin(start_window, plan, cursors)
        except ValueError as exc:
            raise BackendTrainError(str(exc)) from exc

    def stream_cursors(self, rank: int) -> dict[str, dict[str, Any]] | None:
        """Return the streams' cursors of rank ``rank`` for a checkpoint (None: none kept)."""
        cursors = getattr(self._stream, "cursors", None)
        return None if cursors is None else dict(cursors(rank))

    def load(self, record: rt.ScheduleRecord) -> Mapping[str, Any]:
        if record.source in self._stream.tasks:
            return check_row(self._stream.load(record))
        if self._fallback is None:
            raise BackendTrainError(
                f"task {record.source!r} is not served by options.text_stream and no "
                "options.example_loader is set"
            )
        return self._fallback.load(record)

    def replace(self, record: rt.ScheduleRecord, reason: str) -> Mapping[str, Any]:
        """Return the next row of the record's stream in place of a rejected one."""
        if record.source not in self._stream.tasks:
            raise BackendTrainError(
                f"task {record.source!r} is looked up by example ID, so its rejected example "
                f"({reason}) has no next row to take its place"
            )
        return check_row(self._stream.replace(record, reason))


def build_provider(config: aw.WorkflowConfig) -> BackendExampleProvider | _StreamRoutedProvider:
    """Provider factory: ``options['example_loader']`` is a ``module:callable`` factory.

    With ``options['text_stream']`` the text-stream tasks (``text_lm``) are read from the
    native Tulu 3 parquet rows (``src.data.tulu3_u2_stream``), and with
    ``options['native_streams']`` the modality tasks from their native files;
    ``example_loader`` is only needed for a planned task no stream serves. Which streams a run
    may configure is checked at startup (:func:`check_streams`); the streams check their own
    options here, when the provider is built.
    """
    options = dict(config.options)
    reference = options.get("example_loader")
    fallback = None
    if isinstance(reference, str):
        fallback = BackendExampleProvider(aw._resolve(reference)(config))
    stream_options = options.get("text_stream")
    native_options = options.get("native_streams")
    if stream_options is not None or native_options is not None:
        streams: list[Any] = []
        try:
            if stream_options is not None:
                from src.data import tulu3_u2_stream as ts

                streams.append(ts.stream_from_options(stream_options, config))
            if native_options is not None:
                from src.data import modality_u2_streams as ms

                streams.append(ms.stream_from_options(native_options, config))
            if len(streams) > 1:
                from src.data import modality_u2_streams as ms

                streams = [ms.CombinedStream(streams)]
        except ValueError as exc:
            raise BackendTrainError(str(exc)) from exc
        return _StreamRoutedProvider(streams[0], fallback)
    if fallback is None:
        raise BackendTrainError("options['example_loader'] (module:callable) is required")
    return fallback


# --------------------------------------------------------------------------------------------
# Adapter over UnifiedTransformer
# --------------------------------------------------------------------------------------------


@dataclass
class _Prepared:
    carried_ids: tuple[str, ...]
    counts: Mapping[str, float]
    payload: tuple[BackendBatch, ...]


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_device(item, device) for item in value)
    return value


class ModelArmAdapter:
    """``ModelAdapter`` over a ``UnifiedTransformer`` that holds an adapter-built backend.

    The backend's own module is frozen and stays where the backend put it. Trainable are the
    frontend projectors (group ``connector``, the connector learning rate), the encoders left
    unfrozen (group ``encoder``) and the optional ``U2ContinuousProjector`` (``connector``).
    ``backbone_lora``, the adapters attached to the backend by ``options.backbone_lora``, is the
    group ``backbone_lora`` at ``lora_learning_rate``; its tensors are kept as
    ``backbone_lora.<parameter>`` and it adds a ``backbone_lora`` entry to the identity, and each
    window's log gets their changed-call count and ``lora_b`` norm (``window_counts``,
    ``window_metrics``). Without it the groups, keys, identity and log are those of the frozen
    backbone.
    """

    components = (TEXT,)

    def __init__(
        self,
        model: nn.Module,
        *,
        arm: str,
        count_fn: CountFn,
        u2_projector: nn.Module | None = None,
        backbone_lora: nn.Module | None = None,
        lora_learning_rate: float | None = None,
    ) -> None:
        backend = getattr(model, "_execution_backend", None)
        if backend is None:
            raise BackendTrainError("the model holds no adapter-built backend")
        frozen = model.language_backend
        if any(parameter.requires_grad for parameter in frozen.parameters()):
            raise BackendTrainError("the backend's own weights must be frozen")
        from src.frontend import widths
        from src.frontend.shared import projector_parameter_groups

        self.arm = arm
        self.model = model
        self.backend = backend
        self.count_fn = count_fn
        self.u2_projector = u2_projector
        self.input_width = widths.backend_input_width(model)
        self.device = next(frozen.parameters()).device
        connector: list[nn.Parameter] = [
            p for group in projector_parameter_groups(model) for p in group["params"]
        ]
        if u2_projector is not None:
            connector.extend(u2_projector.parameters())
        encoders = [
            p
            for module in getattr(model, "encoders", {}).values()
            for p in module.parameters()
            if p.requires_grad
        ]
        self.backbone_lora = backbone_lora
        self._rates: dict[str, float] = {}
        lora: list[nn.Parameter] = []
        if backbone_lora is not None:
            lora = list(backbone_lora.parameters())
            if not lora or not all(p.requires_grad for p in lora):
                raise BackendTrainError("the backbone adapters must have trainable tensors")
            if (
                isinstance(lora_learning_rate, bool)
                or not isinstance(lora_learning_rate, int | float)
                or not math.isfinite(lora_learning_rate)
                or lora_learning_rate < 0
            ):
                raise BackendTrainError(
                    f"the backbone adapters need a finite nonnegative learning rate, got "
                    f"{lora_learning_rate!r}"
                )
            self._rates[LORA] = float(lora_learning_rate)
        elif lora_learning_rate is not None:
            raise BackendTrainError("lora_learning_rate is set but no backbone adapter is given")
        self._groups = {CONNECTOR: connector, ENCODER: encoders, LORA: lora}
        self._groups = {key: params for key, params in self._groups.items() if params}
        flat = [id(p) for params in self._groups.values() for p in params]
        if len(flat) != len(set(flat)):
            raise BackendTrainError("a trainable parameter is listed in two groups")
        if not flat:
            raise aw.NothingToTrainError(
                "the model exposes no trainable frontend parameter (check freeze_encoders and "
                "the modalities); the backend itself is frozen"
            )
        self._tensors = self._named()

    # -- identity and parameters ---------------------------------------------------------

    def _named(self) -> dict[str, nn.Parameter]:
        by_id = {id(p): key for key, p in self.model.named_parameters()}
        if self.backbone_lora is not None:
            by_id.update((id(p), key) for key, p in self.backbone_lora.named_parameters())
        out: dict[str, nn.Parameter] = {}
        for group, params in self._groups.items():
            for index, parameter in enumerate(params):
                key = by_id.get(id(parameter))
                if key is None:
                    key = f"u2_projector.{index}"
                out[f"{group}.{key}"] = parameter
        return out

    def identity(self) -> dict[str, str]:
        """Return what a checkpoint must match before it is loaded."""
        identity = self.backend.identity
        layout = sorted((key, tuple(p.shape)) for key, p in self._tensors.items())
        objective = next(
            (item.objective for item in bplan.ARM_SPECS if item.name == self.arm), identity.backend
        )
        record = {
            "arm": self.arm,
            "backend": identity.backend,
            "objective": objective,
            "implementation": IMPLEMENTATION,
            "backend_implementation": identity.implementation_digest,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "tokenizer_digest": identity.tokenizer_digest,
            "trainable": hashlib.sha256(repr(layout).encode()).hexdigest(),
            "components": ",".join(self.components),
        }
        lora_identity = getattr(self.backbone_lora, "identity", None)
        if callable(lora_identity):
            record[LORA] = str(lora_identity())
        return record

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return the trainable parameters by optimizer group."""
        return {key: list(params) for key, params in self._groups.items()}

    def group_learning_rates(self) -> dict[str, float]:
        """Return the learning rates of groups with a rate of their own (``backbone_lora``).

        The trainer gives every other group its usual rate (``lr_connector`` for ``connector``,
        ``learning_rate`` otherwise); without backbone adapters this is empty.
        """
        return dict(self._rates)

    def window_counts(self) -> dict[str, int]:
        """Return this process's counts for the window that just ran; the trainer sums the ranks.

        With backbone adapters: ``lora_adapted_calls``, the ``F.linear`` calls the adapters
        changed in the window's training forwards (each forward has already checked that every
        adapted linear was changed once per backbone pass). Without them nothing, so a frozen
        run's window log is unchanged.
        """
        lora: Any = self.backbone_lora
        if lora is None:
            return {}
        return {LORA_CALLS: int(lora.take_calls())}

    def window_metrics(self) -> dict[str, float | str]:
        """Return values read after the window's update, the same on every rank.

        With backbone adapters: ``lora_b_norm``, the total L2 norm of the ``lora_b`` tensors.
        They start at zero, so it turns positive at the first update with a nonzero rate (with
        a warm-up the first window's rate is 0). Without them nothing.
        """
        lora: Any = self.backbone_lora
        if lora is None:
            return {}
        norm = float(lora.b_norm())
        return {LORA_B_NORM: norm if math.isfinite(norm) else str(norm)}

    def component_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return the parameters the text component can reach."""
        return {TEXT: [p for params in self._groups.values() for p in params]}

    def objective_weights(self) -> dict[str, float]:
        """Return the objective's own coefficients (none for masked-diffusion CE)."""
        return {}

    def trainable_state(self) -> dict[str, Tensor]:
        """Return a copy of every trainable tensor."""
        return {key: value.detach().clone() for key, value in self._tensors.items()}

    def load_trainable_state(self, state: Mapping[str, Tensor]) -> None:
        """Assign trainable tensors after checking every key, shape and dtype first."""
        if set(state) != set(self._tensors):
            raise BackendTrainError(
                f"trainable keys differ: missing {sorted(set(self._tensors) - set(state))}, "
                f"unexpected {sorted(set(state) - set(self._tensors))}"
            )
        for key, parameter in self._tensors.items():
            value = state[key]
            if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
                raise BackendTrainError(f"trainable tensor {key!r} has the wrong shape or dtype")
        with torch.no_grad():
            for key, parameter in self._tensors.items():
                parameter.copy_(state[key])

    # -- batches -------------------------------------------------------------------------

    def prepare(
        self, records: Sequence[rt.ScheduleRecord], examples: Sequence[Mapping[str, Any]]
    ) -> _Prepared:
        """Compile each example with its record's seed and count the supervised weight.

        An example over the backend's position budget (for U2, text plus observation rows
        above 768) raises ``ExampleRejected`` with reason ``over_positions``; the trainer then
        takes the next row of the same stream for that record.
        """
        if len(records) != len(examples):
            raise BackendTrainError("one example per record is required")
        batches: list[BackendBatch] = []
        total = 0.0
        for index, (record, raw) in enumerate(zip(records, examples, strict=True)):
            row = check_row(raw)
            try:
                batch = self._compile(record, row)
            except PositionBudgetError as exc:
                raise ExampleRejected(str(exc), index=index, reason=OVER_POSITIONS) from exc
            batches.append(batch)
            total += float(self.count_fn(batch).get(TEXT, 0.0))
        return _Prepared(
            carried_ids=tuple(batch.example_ids[0] for batch in batches),
            counts={TEXT: total} if total > 0.0 else {},
            payload=tuple(batches),
        )

    def _observations(
        self, row: Mapping[str, Any], turns: Sequence[Turn]
    ) -> tuple[Observation, ...]:
        out: list[Observation] = []
        features = row["features"]
        if features is not None:
            if self.u2_projector is None:
                raise BackendTrainError("the row carries features but options.u2_projector is off")
            rows = self.u2_projector(features.to(self.device))
            out.append(Observation(0, rows, "evidence"))
        specs = row["observations"]
        if specs:
            from src.frontend.observation import DNA_SEQUENCE_ROLES, to_backend_observation
            from src.frontend.shared import SlotBinding
            from src.layout.plan import ObservationSlot

            inputs: dict[str, Any] = {}
            bindings = []
            for spec in specs:
                turn = spec["turn"]
                if turn >= len(turns) or turns[turn].target:
                    raise BackendTrainError(f"observation turn {turn} is not a context turn")
                modality = spec["modality"]
                value = _to_device(spec["input"], self.device)
                inputs[modality] = value
                # A dna input holding the reference and/or variant sequence is one input
                # with one record per role, reference first, as in the AR path.
                names = [modality]
                if modality == "dna" and isinstance(value, Mapping):
                    names = [role for role in DNA_SEQUENCE_ROLES if role in value] or names
                for name in names:
                    slot = len(bindings)
                    bindings.append(
                        SlotBinding(
                            0,
                            name,
                            0,
                            ObservationSlot(0, turn, slot, f"{name}{slot}"),
                            turns[turn].role,
                        )
                    )
            records = self.model.observation_records(inputs, bindings)
            out.extend(
                to_backend_observation(
                    record, turn=binding.slot.turn_id, input_width=self.input_width
                )
                for record, binding in zip(records, bindings, strict=True)
            )
        return tuple(sorted(out, key=lambda item: item.turn))

    def _compile(self, record: rt.ScheduleRecord, row: Mapping[str, Any]) -> BackendBatch:
        turns = (
            *((Turn("system", row["system"]),) if row["system"] is not None else ()),
            Turn("user", row["user"]),
            Turn("assistant", row["answer"], target=True),
        )
        generator = torch.Generator().manual_seed(int(record.augmentation_seed))
        with torch.enable_grad():
            observations = self._observations(row, turns)
            return self.backend.compile(
                [Example(row["example_id"], turns, observations)], mode="train", rng=generator
            )

    def forward_terms(self, prepared: _Prepared) -> list[ComponentTerm]:
        """Run the frozen backend over the microbatch and return its one ``text`` term."""
        generator = torch.Generator().manual_seed(0)
        numerator: Tensor | None = None
        count: Tensor | None = None
        for batch in prepared.payload:
            terms = tuple(self.backend.training_terms(batch, rng=generator))
            if len(terms) != 1:
                raise BackendTrainError(
                    f"expected one loss term per example, the backend returned {len(terms)}"
                )
            term = terms[0]
            numerator = term.loss_sum if numerator is None else numerator + term.loss_sum
            weight = term.effective_weight
            count = weight if count is None else count + weight
        if numerator is None or count is None:
            return []
        return [ComponentTerm(TEXT, numerator, count.detach())]


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    if hasattr(value, "keys") and not isinstance(value, dict):
        from omegaconf import OmegaConf

        return OmegaConf.to_container(value, resolve=True)
    return value


def run_output_dir(configured: Any, run_dir: str | os.PathLike[str]) -> str:
    """Return the arm output directory of a ``src/train.py`` run.

    ``run_dir`` is the run's own output directory (Hydra's runtime output directory). With no
    configured value the outputs go there; a relative configured value is placed under it and
    an absolute one is used as is, so nothing lands relative to the working directory.
    """
    root = Path(run_dir).absolute()
    if configured is None:
        return str(root)
    if not isinstance(configured, str | os.PathLike) or not os.fspath(configured).strip():
        raise BackendTrainError(f"{SECTION}.output_dir must be a nonempty path, got {configured!r}")
    path = Path(configured)
    return str(path if path.is_absolute() else root / path)


def shared_output_dir(
    path: str, *, rank: int, all_reduce: Callable[[Tensor], Any] | None = None
) -> str:
    """Return rank 0's output directory on every rank of a multi-process run.

    Without a pinned ``hydra.run.dir`` each rank's Hydra makes its own time-stamped run
    directory (``src/conf/config.yaml``), so ranks that start in different seconds would split
    one run's checkpoints, logs and stream traces. Rank 0's directory is authoritative: its
    path bytes reach every rank in one float64 sum all-reduce (the other ranks add zeros), the
    collective the trainer already uses. A rank whose own directory differs logs a warning.
    The Aurora launchers pin ``hydra.run.dir``, so their ranks already agree.
    """
    data = os.fsencode(path)
    if not data or len(data) > _PATH_BYTES:
        raise BackendTrainError(
            f"the output directory must be 1 to {_PATH_BYTES} bytes long, got {len(data)}"
        )
    buffer = torch.zeros(_PATH_BYTES + 1, dtype=torch.float64)
    if rank == 0:
        buffer[0] = len(data)
        buffer[1 : len(data) + 1] = torch.tensor(list(data), dtype=torch.float64)
    returned = (all_reduce or _accelerator_all_reduce)(buffer)
    if returned is not None:
        buffer = returned
    # A sum of integers is exact in float64; anything else means the reduction was not a sum.
    length = buffer[0].item()
    values = buffer[1 : int(length) + 1].tolist() if 1 <= length <= _PATH_BYTES else []
    if (
        not values
        or length != len(values)
        or not all(0 <= value <= 255 and value == int(value) for value in values)
    ):
        raise BackendTrainError("the ranks did not receive rank 0's output directory intact")
    agreed = os.fsdecode(bytes(int(value) for value in values))
    if agreed != path:
        logging.getLogger(__name__).warning(
            "rank %d writes to rank 0's output directory %s instead of its own %s; pin "
            "hydra.run.dir to give every rank one run directory",
            rank,
            agreed,
            path,
        )
    return agreed


def hydra_value(cfg: Any, dotted: str) -> Any:
    """Return the plain value at ``dotted`` in a Hydra config (or mapping); None when unset."""
    node = cfg
    for part in dotted.split("."):
        if node is None or not hasattr(node, "get"):
            return None
        node = node.get(part)
    return _plain(node)


def _agree(ours: Any, theirs: Any) -> bool:
    """Equal settings: numbers by value (``5.0e-05`` is ``5e-05``), booleans only to booleans."""
    if isinstance(ours, bool) or isinstance(theirs, bool):
        return type(ours) is type(theirs) and ours == theirs
    if isinstance(ours, int | float) and isinstance(theirs, int | float):
        return float(ours) == float(theirs)
    return bool(ours == theirs)


def apply_hydra_settings(base: dict[str, Any], cfg: Any) -> None:
    """Fill or check, in place, the run-config fields the Hydra config also sets.

    For each pair of :data:`HYDRA_FIELDS` with a non-null Hydra value, a field the run config
    (file plus inline keys) leaves out takes that value and a field it sets must agree with it,
    so neither silently wins; every disagreement is listed in one error. The ``training.u2``
    keys in :data:`UNREAD_U2_KEYS` must stay null and ``training.u2.resume_verify`` must stay
    true: this path has nothing that reads them, and its resume is always verified.
    """
    if cfg is None:
        return
    conflicts = []
    for field, key in HYDRA_FIELDS:
        value = hydra_value(cfg, key)
        if value is None:
            continue
        holder, name = base, field
        if field.startswith("options."):
            options = base.get("options", {})
            if not isinstance(options, Mapping):
                raise BackendTrainError(f"{SECTION} options must be a mapping")
            holder = base["options"] = dict(options)
            name = field.split(".", 1)[1]
        if name not in holder:
            holder[name] = value
        elif not _agree(holder[name], value):
            conflicts.append(f"{field} is {holder[name]!r} but {key} is {value!r}")
    if conflicts:
        raise BackendTrainError(
            f"the {SECTION} run config disagrees with the Hydra config: {'; '.join(conflicts)}. "
            "Under src/train.py the Hydra value is the setting: leave the field out of the run "
            "config or make the two equal"
        )
    unread = [
        f"training.u2.{key}"
        for key in UNREAD_U2_KEYS
        if hydra_value(cfg, f"training.u2.{key}") is not None
    ]
    if unread:
        raise BackendTrainError(
            f"{unread} are not read by this training path; leave them null and set the "
            f"matching option in the {SECTION} run config (a stream's trace_dir, "
            "options.example_store)"
        )
    verify = hydra_value(cfg, "training.u2.resume_verify")
    if verify is not None and verify is not True:
        raise BackendTrainError(
            "training.u2.resume_verify must stay true: this path always verifies a resume"
        )


def resume_checkpoint(inline: Any, cfg: Any) -> str | None:
    """Return the checkpoint directory a run resumes from, or None.

    It is ``training.resume_from_checkpoint`` (what the launchers' ``--resume-from-checkpoint``
    sets) or the inline ``u2_train.resume``; when both are set they must point at one directory.
    ``training.resume_weights_only`` is refused: a resume restores the trainable state, the
    optimizer, the schedule and the traces together, after ``ModelTrainer.resume`` has checked
    the checkpoint against the run.
    """
    if hydra_value(cfg, "training.resume_weights_only"):
        raise BackendTrainError(
            "training.resume_weights_only (--resume-weights-only) is not supported for "
            "adapter-built backends; use training.resume_from_checkpoint "
            "(--resume-from-checkpoint), which resumes every state after verifying it"
        )
    chosen = []
    for key, value in (
        ("training.resume_from_checkpoint", hydra_value(cfg, "training.resume_from_checkpoint")),
        (f"{SECTION}.resume", inline),
    ):
        if value is None or value == "":
            continue
        if not isinstance(value, str | os.PathLike):
            raise BackendTrainError(f"{key} must be a checkpoint directory, got {value!r}")
        chosen.append((key, os.fspath(value)))
    if len(chosen) == 2 and os.path.abspath(chosen[0][1]) != os.path.abspath(chosen[1][1]):
        raise BackendTrainError(
            f"training.resume_from_checkpoint is {chosen[0][1]!r} but {SECTION}.resume is "
            f"{chosen[1][1]!r}; give one checkpoint"
        )
    return chosen[0][1] if chosen else None


def _mixture_file(path: Any) -> Path:
    candidate = Path(os.fspath(path))
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return REPO_ROOT / candidate


def _weights_text(weights: Mapping[str, float]) -> str:
    return ", ".join(f"{key} {value:.4g}" for key, value in sorted(weights.items()))


def _plan_label(config: aw.WorkflowConfig) -> str:
    """Describe the mixture a run's plan samples, for error messages."""
    label = f"regime {config.regime!r}"
    if dict(config.options).get("text_route_only"):
        label += " restricted to text-route tasks"
        excluded = aw.excluded_tasks(config)
        if excluded:
            label += f" without {list(excluded)}"
    return label


def plan_tasks(config: aw.WorkflowConfig) -> tuple[str, ...]:
    """Return the tasks the run's plan draws, in the mixture's order.

    The plan samples the run config's ``regime`` of the arm mixture
    (``trainer_zone_a_new.ARM_MIXTURE_PATH``), restricted to the text-route tasks when
    ``options.text_route_only`` is set and without the tasks of ``options.exclude_tasks`` (see
    ``trainer_zone_a_new.excluded_tasks``). Only the mixture file is read, so
    :func:`workflow_config` refuses an option the plan cannot honour before the manifest and
    the model load.
    """
    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    try:
        mixture = aw._text_route_mixture(config) or aw.load_arm_mixture()
        weights = resolve_hierarchical_preset(mixture, config.regime)
    except (OSError, ValueError) as exc:
        raise BackendTrainError(str(exc)) from exc
    return tuple(task for task, weight in weights.items() if weight > 0)


def check_streams(config: aw.WorkflowConfig, tasks: Sequence[str]) -> None:
    """Refuse data streams that do not match the planned ``tasks``, before any data opens.

    Every stream must serve a task the plan draws. A stream for another task would still open
    and check its data although no record asks for a row: a ``text_stream`` block in a run that
    excludes ``text_lm`` would need ``PRISM_TULU3_ROOT`` and read the Tulu 3 files, so it is
    refused rather than ignored. Without ``options.example_loader`` every planned task also
    needs a stream; otherwise the run would stop at that task's first record, after the
    manifest and the model load.
    """
    options = dict(config.options)
    served: dict[str, str] = {}
    if options.get("text_stream") is not None:
        from src.data.tulu3_u2_stream import TEXT_TASK

        served[TEXT_TASK] = f"options.text_stream ({TEXT_TASK})"
    native = options.get("native_streams")
    if isinstance(native, Mapping):
        for task in native:
            served[str(task)] = f"options.native_streams.{task}"
    unused = [where for task, where in served.items() if task not in tasks]
    if unused:
        raise BackendTrainError(
            f"the plan draws {list(tasks)} ({_plan_label(config)}), so {unused} would serve no "
            f"record: remove {'it' if len(unused) == 1 else 'them'} from the run config (a "
            "stream opens and checks its data even when no record reads it)"
        )
    if options.get("example_loader") is None:
        missing = [task for task in tasks if task not in served]
        if missing:
            if any(bplan.TASK_ROUTES.get(task) != (TEXT,) for task in missing):
                advice = "set options.text_route_only: structured decoders are not trained here"
            else:
                advice = (
                    "give each a stream (options.native_streams, or options.text_stream for "
                    "text_lm) or leave it out of the plan (options.exclude_tasks for text_lm)"
                )
            raise BackendTrainError(
                f"the plan draws {missing} ({_plan_label(config)}), but no stream serves them "
                f"and options.example_loader is not set: {advice}. The run would otherwise stop "
                "at their first record"
            )


def check_mixture(config: aw.WorkflowConfig, cfg: Any) -> None:
    """Refuse a run whose ``data.mixture_preset`` is not the mixture its plan samples.

    The plan samples the run config's ``regime`` of the arm mixture
    (``trainer_zone_a_new.ARM_MIXTURE_PATH``), restricted to the text-route tasks when
    ``options.text_route_only`` is set and without the tasks of ``options.exclude_tasks``. The
    design states its mixture as ``data.mixture_preset`` of ``data.mixture_config``, or of the
    arm mixture when ``data.mixture_config`` is not set; both must give the same task and
    bucket weights. Without ``data.mixture_preset`` there is nothing to compare.
    """
    preset = hydra_value(cfg, "data.mixture_preset")
    if preset is None:
        return
    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    path = hydra_value(cfg, "data.mixture_config")
    try:
        # Not bplan.load_mixture(None): that is PR #21's current omnimodal_mixture.yaml, whose
        # ALM Core buckets (5dd4ee9) the arm plans do not sample, so every preset drawing
        # alm_core would be refused.
        if path is None:
            named = aw.load_arm_mixture()
        else:
            named = bplan.load_mixture(_mixture_file(path))
        planned = aw._text_route_mixture(config) or aw.load_arm_mixture()
        want = resolve_hierarchical_preset(named, str(preset), expand_buckets=True)
        got = resolve_hierarchical_preset(planned, config.regime, expand_buckets=True)
    except (OSError, ValueError) as exc:
        raise BackendTrainError(
            f"cannot compare data.mixture_preset {preset!r} with the plan's mixture: {exc}"
        ) from exc
    same = set(want) == set(got) and all(
        math.isclose(want[key], got[key], rel_tol=1e-9, abs_tol=1e-12) for key in want
    )
    if not same:
        raise BackendTrainError(
            f"data.mixture_preset {preset!r} ({_weights_text(want)}) is not the mixture the plan "
            f"samples, {_plan_label(config)} ({_weights_text(got)})"
        )


def lora_settings(config: aw.WorkflowConfig) -> Any:
    """Return the parsed ``options.backbone_lora`` of a run, or None (no backbone adapter).

    The settings are checked here, at startup, before the manifest and the model load
    (``src.backends.u2_lora.parse_settings``). The option is part of the config digest and of
    ``run_manifest.json``, so a checkpoint records it and only a run with the same settings
    resumes it.
    """
    value = dict(config.options).get(LORA)
    if value is None:
        return None
    from src.backends.u2_lora import parse_settings

    try:
        return parse_settings(value)
    except ValueError as exc:
        raise BackendTrainError(str(exc)) from exc


def check_text_root(config: aw.WorkflowConfig, tasks: Sequence[str]) -> None:
    """Refuse a Tulu 3 stream whose root is not set or holds no parquet shards, at startup.

    Only when the plan draws ``text_lm`` and ``options.text_stream`` serves it. The root is
    ``text_stream.root``, else ``PRISM_TULU3_ROOT``, resolved and searched as the stream does
    (``src.data.tulu3_u2_stream.check_root``; nothing is read). Without this check the run
    would stop only when the stream opens, after the manifest and the model load (about 19
    minutes for U2). A run that excludes ``text_lm``, or serves it from
    ``options.example_loader``, reads no Tulu 3 root and is not checked.
    """
    stream = dict(config.options).get("text_stream")
    if stream is None:
        return
    from src.data import tulu3_u2_stream as ts

    if ts.TEXT_TASK not in tasks:
        return
    if not isinstance(stream, Mapping):
        raise BackendTrainError(f"options.text_stream must be a mapping, got {stream!r}")
    try:
        ts.check_root(stream)
    except ValueError as exc:
        raise BackendTrainError(
            f"the plan draws {ts.TEXT_TASK} from options.text_stream, but {exc}: set "
            f"{ts.ROOT_ENV} (or text_stream.root) to the Tulu 3 dataset directory. Refused at "
            "startup, before the manifest and the model load"
        ) from exc


def workflow_config(
    section: Mapping[str, Any] | None,
    *,
    arm: str,
    seed: int,
    world_size: int,
    output_dir: str,
    cfg: Any = None,
) -> tuple[aw.WorkflowConfig, dict[str, Any]]:
    """Build the run config from the ``u2_train`` mapping; return it with the run controls.

    ``config`` is the path of a JSON or YAML file in the arm-workflow format; inline keys override it.
    The arm is fixed by the backend. ``seed`` is the run's seed (``system.seed``): the run config
    may repeat it but not differ from it. ``ranks`` falls back to the world size when neither the
    file nor an inline key sets it. ``cfg`` is the composed Hydra config of the run: see
    :func:`apply_hydra_settings` (the budget keys), :func:`resume_checkpoint` (the ``resume``
    control) and :func:`check_mixture`. The plan's tasks and the configured data streams must
    match (:func:`plan_tasks`, :func:`check_streams`), and a Tulu 3 stream the plan draws from
    needs a root with parquet shards (:func:`check_text_root`). ``output_dir`` is the run's own
    output directory and receives the arm outputs (see :func:`run_output_dir`). ``ranks`` is the
    plan's reference topology: it must equal the world size, or the process must be alone (it
    then simulates the reference ranks in turn).
    """
    data = dict(_plain(section) or {})
    controls = {key: data.pop(key) for key in list(data) if key in _SECTION_KEYS}
    path = controls.get("config")
    # Only the keys the file sets: a config built from the file would fill every default
    # (output_dir "arm_run", seed 42, ranks 6) and hide the run's own values below.
    base: dict[str, Any] = aw.read_config_file(path) if path is not None else {}
    base.update(data)
    if base.get("arm", arm) != arm:
        raise BackendTrainError(f"this backend trains the arm {arm!r}, not {base['arm']!r}")
    base["arm"] = arm
    if "seed" in base and not _agree(base["seed"], seed):
        raise BackendTrainError(
            f"the {SECTION} seed {base['seed']!r} is not system.seed {seed!r}; the run seed is "
            "system.seed, so leave seed out of the run config or set the two equal"
        )
    base["seed"] = seed
    base.setdefault("ranks", world_size)
    apply_hydra_settings(base, cfg)
    resume = resume_checkpoint(controls.pop("resume", None), cfg)
    if resume is not None:
        controls["resume"] = resume
    base["output_dir"] = run_output_dir(base.get("output_dir"), output_dir)
    config = aw.WorkflowConfig.from_mapping(base)
    if config.objective is not None:
        raise BackendTrainError("this arm has no objective override")
    misplaced = sorted(set(config.options) & TRAIN_ARM_OPTIONS)
    if misplaced:
        raise BackendTrainError(
            f"{SECTION} options {misplaced} are tools/train_arm.py settings: under src/train.py "
            "the device comes from the launch and the backend options from "
            "model.backend_options. Use a run config for this path, such as "
            "configs/u2_production_train.yaml"
        )
    unknown = sorted(set(config.options) - ALLOWED_OPTIONS)
    if unknown:
        raise BackendTrainError(f"unknown {SECTION} options: {unknown}")
    lora_settings(config)
    tasks = plan_tasks(config)
    if any(config.options.get(key) is not None for key in ("text_stream", "native_streams")):
        # Refused here, before the manifest and the model load, not only when the streams open.
        from src.data.tulu3_u2_stream import check_layout

        try:
            check_layout(config)
        except ValueError as exc:
            raise BackendTrainError(str(exc)) from exc
        check_streams(config, tasks)
        check_text_root(config, tasks)
    if world_size > 1 and config.ranks != world_size:
        raise BackendTrainError(
            f"the plan's reference topology has {config.ranks} ranks but the job runs "
            f"{world_size}; the schedule plan is built for exactly the reference ranks"
        )
    if world_size == 1 and config.ranks != 1:
        controls["simulated"] = True
    check_mixture(config, cfg)
    return config, controls


# --------------------------------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------------------------------


def require_backend(name: str) -> str:
    """Return the arm trained for backend ``name``, or raise the precise refusal."""
    arm = ADAPTER_TRAINING_BACKENDS.get(name)
    if arm is None:
        raise NotImplementedError(
            f"src/train.py has no training workflow for adapter-built backend {name!r}; "
            "it would otherwise build the AR tokenizer, collators and trainers (no fallback)"
        )
    return arm


def build_model(model_config: Any, device: torch.device | str) -> nn.Module:
    """Build ``UnifiedTransformer`` with the backend on ``device``; move the frontend there.

    The backend places its own weights (and refuses later moves); everything else the model
    owns (encoders, projectors, decoders) goes to the same device.
    """
    from src.model import UnifiedTransformer

    device = torch.device(device)
    model = UnifiedTransformer(model_config, backend_device=device)
    for child in model.children():
        if child is not model.language_backend:
            child.to(device)
    return model


def _u2_projector(config: aw.WorkflowConfig, device: torch.device) -> nn.Module | None:
    options = dict(config.options)
    if not options.get("u2_projector", False):
        return None
    from src.training import u2_arm_adapter as ua

    return ua._projector(config, options).to(device)


@contextmanager
def _backbone_lora(model: nn.Module, config: aw.WorkflowConfig) -> Iterator[Any]:
    """Attach the run's backbone adapters for the block and detach them after; None if off.

    Without ``options.backbone_lora`` nothing is attached and the block gets None. The adapters
    start from ``system.seed`` (the run seed); the backend's ``attach_backbone_lora`` refuses a
    backend that has none.
    """
    settings = lora_settings(config)
    if settings is None:
        yield None
        return
    backend = getattr(model, "_execution_backend", None)
    attach = getattr(backend, "attach_backbone_lora", None)
    if not callable(attach):
        raise BackendTrainError(
            f"options.{LORA} needs a backend with backbone adapters; "
            f"{type(backend).__name__} has none"
        )
    lora = attach(settings, seed=config.seed)
    try:
        yield lora
    finally:
        backend.detach_backbone_lora(lora)


def _report_peak_memory(device: torch.device, rank: int) -> None:
    """Print this rank's peak device memory (a backbone-adapter run; no-op on the CPU)."""
    module = getattr(torch, device.type, None)
    peak = getattr(module, "max_memory_allocated", None)
    if device.type == "cpu" or not callable(peak):
        return
    reserved = getattr(module, "max_memory_reserved", None)
    record = {
        "event": "u2_backbone_lora_peak_memory",
        "rank": rank,
        "device": str(device),
        "peak_allocated_bytes": int(peak(device)),
        "peak_reserved_bytes": int(reserved(device)) if callable(reserved) else None,
    }
    print(json.dumps(record, sort_keys=True), flush=True)


def train_adapter_backend(
    cfg: Any,
    model_config: Any,
    *,
    rank: int,
    world_size: int,
    device: str | torch.device,
    output_dir: str,
    seed: int,
    model: nn.Module | None = None,
    count_fn: CountFn | None = None,
    stop: Callable[[int, int], bool] | None = None,
) -> aw.RunResult:
    """Train the configured backend over the schedule plan; return this rank's result.

    ``model`` and ``count_fn`` are for tests (a prebuilt model; a counts function for a
    backend without one). Multi-process runs use either Accelerate or an existing group.
    """
    name = model_config.backend
    arm = require_backend(name)
    section = cfg.get(SECTION) if hasattr(cfg, "get") else None
    use_accelerate = section.get("use_accelerate", False) if section is not None else False
    if type(use_accelerate) is not bool:
        raise BackendTrainError("u2_train.use_accelerate must be a boolean")
    if use_accelerate and dist.is_available() and dist.is_initialized():
        raise BackendTrainError("use Accelerate or native distributed setup, not both")
    count = count_fn or _COUNTERS.get(name)
    if count is None:
        raise BackendTrainError(f"no counts function for backend {name!r}")
    with accelerator_runtime(enabled=use_accelerate, cpu=str(device) == "cpu") as accelerator:
        if accelerator is not None:
            topology = accelerator.process_index, accelerator.num_processes
            if world_size > 1 and (rank, world_size) != topology:
                raise BackendTrainError("Accelerate ranks do not match the launch topology")
            rank, world_size = topology
            device = accelerator.device
        config, controls = workflow_config(
            section, arm=arm, seed=seed, world_size=world_size, output_dir=output_dir, cfg=cfg
        )
        if world_size > 1 and not (dist.is_available() and dist.is_initialized()):
            raise BackendTrainError(
                "world size > 1 needs an initialized process group (launch with USE_NATIVE_DDP=1)"
            )
        if world_size > 1:
            # Every rank writes where rank 0 does (checkpoints, traces, stream traces).
            agreed = shared_output_dir(config.output_dir, rank=dist.get_rank())
            config = dataclasses.replace(config, output_dir=agreed)
        torch_device = torch.device(device)
        manifest = aw.load_manifest(config)
        plan = aw.build_plan(config, manifest, mixture=aw._text_route_mixture(config))
        if model is None:
            model = build_model(model_config, torch_device)
        with _backbone_lora(model, config) as lora:
            rate = None
            if lora is not None:
                own = lora.settings.learning_rate
                rate = config.learning_rate if own is None else own
            adapter = ModelArmAdapter(
                model,
                arm=arm,
                count_fn=count,
                u2_projector=_u2_projector(config, torch_device),
                backbone_lora=lora,
                lora_learning_rate=rate,
            )
            trainer = ModelTrainer(
                config,
                adapter,
                build_provider(config),
                plan,
                manifest_digest=manifest.digest,
                distributed=world_size > 1,
                accelerator=accelerator,
            )
            resume = controls.get("resume")
            if resume:
                trainer.resume(resume)
            result = trainer.train(stop=stop, until_window=controls.get("until_window"))
            if lora is not None:
                _report_peak_memory(torch_device, rank)
    if rank == 0:
        print(result.summary_json(), flush=True)
    return result


__all__ = [
    "ADAPTER_TRAINING_BACKENDS",
    "HYDRA_FIELDS",
    "BackendExampleProvider",
    "BackendTrainError",
    "GradientSync",
    "LORA",
    "LORA_B_NORM",
    "LORA_CALLS",
    "ModelArmAdapter",
    "apply_hydra_settings",
    "build_model",
    "build_provider",
    "check_mixture",
    "check_row",
    "check_streams",
    "check_text_root",
    "hydra_value",
    "lora_settings",
    "plan_tasks",
    "require_backend",
    "resume_checkpoint",
    "run_output_dir",
    "shared_output_dir",
    "train_adapter_backend",
    "u2_counts",
    "workflow_config",
]
