"""Shared Zone A training loop for autoregressive and diffusion model adapters.

One entry trains ``olmo_pr21_ar``, ``u2_native`` or ``nemotron_diffusion_14b`` on
the same data order with the same optimizer budget:

* The data order is the S6b ``SchedulePlan``. It is generated from the frozen split
  manifest's training partitions and the PR #21 mixture sampler, never from an
  arm's own loader, and every arm feeds from it through ``PlanFeed``.
* The loss is the S7 reduction (``src.training.reduction``): one component per text
  objective term and per structured decoder, a counts pass before the first
  forward, per-microbatch backward under the window's scales, clipping after
  normalization, inactive gradients unset, and the optimizer and schedule skipped
  together on a globally empty window or a window whose gradient norm is not finite
  (``max_nonfinite_windows`` consecutive such windows stop the run).
* Each arm records the IDs its collated batch actually carries into a trace
  checkpoint saved next to every model checkpoint. A checkpoint stores
  ``next_window = windows completed``; a resume feeds from that window. Each rank also
  saves its random state and its data streams' cursors (``state_rank<r>.pt``), and a
  resume moves the log entries of the windows it replays to ``*.rolled_back.jsonl``.
* An arm is a ``ModelAdapter``. The dry run uses the CPU toy arms in
  ``src.training.arm_toy`` (no weights). A real run gives its adapter and example
  provider as ``module:callable`` in the config; it is refused otherwise.

Example (dry run, one arm, two simulated ranks)::

    python tools/train_arm.py run --dry-run --arm u2_native --seed 42 \\
        --windows 4 --ranks 2 --output-dir /tmp/arm-run
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import torch
import torch.distributed as dist
from torch import Tensor, nn

from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.data import split_manifest as sm
from src.training import reduction as red
from src.utils.perf_log import log_perf_record

if TYPE_CHECKING:
    from accelerate import Accelerator

_LOG = logging.getLogger(__name__)

CHECKPOINT_SCHEMA: Final = "prism.arm_workflow_checkpoint.v1"
RUN_SCHEMA: Final = "prism.arm_workflow_run.v1"
STATE_FILE: Final = "state.pt"
META_FILE: Final = "meta.json"
PLAN_FILE: Final = "schedule_plan.json"
# The mixture every plan of this loop samples, for every arm it trains (U2, Nemotron and
# olmo_pr21_ar alike; ``load_arm_mixture``): PR #21's mixture at 392444b, ALM Core unbucketed,
# kept in omnimodal_u2.yaml until the arms adopt 5dd4ee9's ALM Core buckets. PR #21's own file
# (``olmo_reference.MIXTURE_PATH``) splits ALM Core into five buckets since 5dd4ee9: PR #21's
# launcher reads it (the src/train.py path, which the benchmark's OLMo reference run takes), and
# so do ``bplan.load_mixture()`` and ``bplan.build_plan``. The split manifests the arms read and
# U2's streams serve ALM Core as one task.
ARM_MIXTURE_PATH: Final = "src/conf/data/omnimodal_u2.yaml"
RUN_FILE: Final = "run_manifest.json"
LOG_FILE: Final = "train_log.jsonl"
# The metrics log ``src.utils.perf_log`` writes in the output directory, and this trainer's site
# in it.
PERF_FILE: Final = "perf.jsonl"
PERF_SITE: Final = "trainer_zone_a_new"
# Where a run start moves the log entries of the windows it runs again (see ``roll_back_log``).
ROLLED_BACK_SUFFIX: Final = ".rolled_back.jsonl"
# Per rank, next to the trace snapshot: the random state and the data streams' cursors.
RANK_STATE_SCHEMA: Final = "prism.arm_workflow_rank_state.v1"
RANK_STATE_FILE: Final = "state_rank{rank}.pt"
# Accelerators whose random state a checkpoint saves with the CPU's.
ACCELERATOR_RNG: Final = ("xpu", "cuda")
CONNECTOR_GROUP: Final = "connector"
# Rows a microbatch may reject (ExampleRejected) before the run stops: a stream whose rows
# keep failing (every row over the backend's position budget) is misconfigured.
MAX_REJECTED_ROWS: Final = 64
MATCHED_FIELDS: Final = (
    "regime",
    "seed",
    "windows",
    "accumulation",
    "per_rank_batch",
    "ranks",
    "sample_every",
    "learning_rate",
    "lr_connector",
    "weight_decay",
    "scheduler_type",
    "warmup_steps",
    "grad_clip",
    "save_every",
    "eval_every",
    "decoder_loss_weights",
    "manifest_digest",
)


class WorkflowError(ValueError):
    """The config, data, adapter or checkpoint cannot support a faithful run."""


class BackendTrainError(WorkflowError):
    """The backend, options, examples or topology cannot support a faithful run."""


class CheckpointMismatchError(WorkflowError):
    """A checkpoint does not belong to this arm, config, plan or manifest."""


class NothingToTrainError(WorkflowError):
    """The adapter exposes no trainable parameter, so no optimizer is created."""


class ExampleRejected(WorkflowError):
    """The adapter cannot use one example of a microbatch; the trainer takes another row.

    ``index`` is the example's position in the microbatch and ``reason`` a short tag (for
    example ``over_positions``: the compiled example is over the backend's position budget).
    ``ModelTrainer`` replaces the example with ``provider.replace(record, reason)``, the next
    row of the same data stream for the same planned record, and fails when the provider has
    no ``replace``.
    """

    def __init__(self, message: str, *, index: int, reason: str) -> None:
        super().__init__(message)
        self.index = index
        self.reason = reason


class NonFiniteGradientError(WorkflowError):
    """Too many consecutive windows had a non-finite gradient norm; the run stops."""


class Interrupted(RuntimeError):
    """Raised by a ``stop`` hook to simulate an interruption (tests, preemption drills)."""


def canonical_json(value: Any) -> str:
    """Serialize sorted, compact, ASCII-only JSON with no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest_of(value: Any) -> str:
    """Return the SHA-256 of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkflowConfig:
    """One run's settings. ``MATCHED_FIELDS`` must be equal across the arms of a comparison.

    ``ranks`` is the reference data-parallel topology the plan is built for (six on Aurora);
    ``per_rank_batch`` and ``accumulation`` complete the effective global batch. ``options``
    holds arm-specific settings (for example the Nemotron diffusion coefficient) and never
    enters the matched fields. ``adapter`` and ``provider`` are ``module:callable`` references
    for a real run; a dry run uses the CPU toy arms. ``output_dir`` receives the checkpoints,
    logs and stream traces: ``tools/train_arm.py`` uses it as given (a relative path is relative
    to the working directory), while a ``src/train.py`` run places it under the run's own output
    directory (``src.training.backend_train.workflow_config``).

    ``max_nonfinite_windows`` is how many consecutive windows with a non-finite gradient norm
    stop the run. Such a window is never applied: it takes no optimizer or schedule step and
    its gradients are dropped. The default of 1 stops at the first one, as PRISM's Zone A
    trainer stops at a NaN loss; a larger value skips up to that many minus one in a row. Any
    window without one (also an empty window) ends a streak. It is a safety control, not a
    matched field, and is not part of the digest, so a resume checks it on its own: a checkpoint
    whose saved streak already reaches the limit is refused.
    """

    arm: str
    seed: int = 42
    regime: str = bplan.MAIN_REGIME
    windows: int = 5000
    accumulation: int = 4
    per_rank_batch: int = 1
    ranks: int = 6
    sample_every: str = "microbatch"
    learning_rate: float = 5e-5
    lr_connector: float = 1e-4
    weight_decay: float = 0.01
    scheduler_type: str = "cosine"
    warmup_steps: int = 10
    grad_clip: float = 1.0
    save_every: int = 500
    eval_every: int = 250
    decoder_loss_weights: Mapping[str, float] = field(default_factory=dict)
    manifest_path: str | None = None
    manifest_digest: str | None = None
    plan_digest: str | None = None
    output_dir: str = "arm_run"
    dry_run: bool = False
    objective: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    adapter: str | None = None
    provider: str | None = None
    max_nonfinite_windows: int = 1

    def __post_init__(self) -> None:
        if self.arm not in bplan.ARMS:
            raise WorkflowError(f"arm must be one of {bplan.ARMS}, got {self.arm!r}")
        if self.regime not in bplan.REGIMES:
            raise WorkflowError(f"regime must be one of {bplan.REGIMES}, got {self.regime!r}")
        if self.sample_every not in rt.SAMPLE_EVERY_MODES:
            raise WorkflowError(f"sample_every must be one of {rt.SAMPLE_EVERY_MODES}")
        for name in (
            "seed",
            "windows",
            "accumulation",
            "per_rank_batch",
            "ranks",
            "warmup_steps",
            "save_every",
            "eval_every",
            "max_nonfinite_windows",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name in ("seed", "warmup_steps") else 1):
                raise WorkflowError(f"{name} must be a valid integer, got {value!r}")
        for name in ("learning_rate", "lr_connector", "weight_decay", "grad_clip"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise WorkflowError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0 or (name == "grad_clip" and value == 0):
                raise WorkflowError(f"{name} must be finite and nonnegative, got {value!r}")
        if self.scheduler_type != "cosine":
            raise WorkflowError(
                "only the benchmark's default cosine schedule is implemented, "
                f"got scheduler_type={self.scheduler_type!r}"
            )
        if self.objective is not None and self.arm != bplan.NEMOTRON_ARM:
            raise WorkflowError("an objective override is only defined for the Nemotron arm")
        if self.objective not in (None, "nemotron_joint_sft", bplan.SENSITIVITY_POLICY):
            raise WorkflowError(f"unknown objective {self.objective!r}")
        if not self.dry_run and (self.adapter is None or self.provider is None):
            raise WorkflowError(
                "a real run needs adapter and provider (module:callable); only a dry run uses "
                "the CPU toy arms"
            )
        if not self.dry_run and (self.manifest_path is None or self.manifest_digest is None):
            raise WorkflowError("a real run needs the frozen manifest path and its digest")
        weights = dict(self.decoder_loss_weights)
        object.__setattr__(self, "decoder_loss_weights", weights)
        object.__setattr__(self, "options", dict(self.options))

    # -- views ---------------------------------------------------------------------------

    @property
    def global_examples_per_update(self) -> int:
        """Examples per optimizer update: batch x accumulation x ranks."""
        return self.per_rank_batch * self.accumulation * self.ranks

    @property
    def run_id(self) -> str:
        """Return the benchmark run ID (the sensitivity run carries its objective)."""
        arm = self.arm
        if self.objective == bplan.SENSITIVITY_POLICY:
            arm = f"{self.arm}-{bplan.SENSITIVITY_POLICY}"
        return bplan.run_id(self.regime, arm, self.seed)

    def matched(self) -> dict[str, Any]:
        """Return the fields that must be identical across arms."""
        return {name: getattr(self, name) for name in MATCHED_FIELDS}

    def to_dict(self) -> dict[str, Any]:
        """Return the config as plain JSON data."""
        return {item.name: getattr(self, item.name) for item in dataclasses.fields(self)}

    @property
    def digest(self) -> str:
        """Return the digest of the matched fields and the arm-specific settings."""
        return digest_of(
            {
                "matched": self.matched(),
                "arm": self.arm,
                "objective": self.objective,
                "options": self.options,
            }
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> WorkflowConfig:
        """Build a config from plain data, refusing unknown keys."""
        known = {item.name for item in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise WorkflowError(f"unknown config keys: {unknown}")
        return cls(**dict(data))

    @classmethod
    def from_budget(
        cls, arm: str, seed: int, budget: bplan.TrainingBudget, **overrides: Any
    ) -> WorkflowConfig:
        """Build the matched config of one arm from the benchmark's resolved budget."""
        values: dict[str, Any] = {
            "arm": arm,
            "seed": seed,
            "windows": budget.max_steps,
            "accumulation": budget.gradient_accumulation_steps,
            "per_rank_batch": budget.batch_size,
            "ranks": budget.data_parallel_ranks,
            "sample_every": budget.sample_every,
            "learning_rate": budget.learning_rate,
            "lr_connector": budget.lr_connector,
            "weight_decay": budget.weight_decay,
            "scheduler_type": budget.scheduler_type,
            "warmup_steps": budget.warmup_steps,
            "grad_clip": budget.trainer.clip_max_norms[0],
            "save_every": budget.save_every_n_steps,
            "eval_every": budget.eval_every_n_steps,
            "decoder_loss_weights": {
                key: value for key, value in budget.decoder_loss_weights.items() if value != 1.0
            },
        }
        values.update(overrides)
        return cls(**values)


def read_config_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return the keys a JSON or YAML config file sets, with no default filled in."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        import yaml  # type: ignore[import-untyped,unused-ignore]

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise WorkflowError("the config file must hold a mapping")
    return data


def load_config(path: str | os.PathLike[str], **overrides: Any) -> WorkflowConfig:
    """Read a JSON or YAML config file and apply keyword overrides (None values are ignored)."""
    data = read_config_file(path)
    data.update({key: value for key, value in overrides.items() if value is not None})
    return WorkflowConfig.from_mapping(data)


def check_matched(configs: Sequence[WorkflowConfig]) -> None:
    """Refuse a set of arms whose matched fields differ (arm-specific tuning is not allowed)."""
    if len(configs) < 2:
        return
    first = configs[0].matched()
    for config in configs[1:]:
        other = config.matched()
        differing = sorted(name for name in MATCHED_FIELDS if first[name] != other[name])
        if differing:
            raise WorkflowError(
                f"{config.arm} differs from {configs[0].arm} in matched fields {differing}"
            )


# --------------------------------------------------------------------------------------------
# The split manifest and the schedule plan
# --------------------------------------------------------------------------------------------


def build_streams(manifest: sm.SplitManifest, regime: rt.RegimeSpec) -> dict[str, list[list[str]]]:
    """Return per stream key, per reference rank, the ordered training IDs.

    Only ``train`` partitions of the corrected view are used, so held-out IDs cannot enter the
    schedule. A key ``task/bucket`` selects the manifest bucket of that name. Ranks take
    strided shares of the sorted IDs. A stream with fewer IDs than ranks is refused.
    """
    streams: dict[str, list[list[str]]] = {}
    for key, weight in regime.weights:
        if weight <= 0:
            continue
        task, bucket = rt.split_source_key(key)
        try:
            records = manifest.records_for(task, "train")
        except sm.SplitManifestError as exc:
            raise WorkflowError(f"stream {key!r}: {exc}") from exc
        ids = sorted(
            record.example_id for record in records if bucket is None or record.bucket == bucket
        )
        if len(ids) < regime.reference_ranks:
            raise WorkflowError(
                f"stream {key!r} has {len(ids)} training IDs for {regime.reference_ranks} ranks"
            )
        streams[key] = [
            ids[rank :: regime.reference_ranks] for rank in range(regime.reference_ranks)
        ]
    return streams


def build_plan(
    config: WorkflowConfig,
    manifest: sm.SplitManifest,
    *,
    mixture: Mapping[str, Any] | None = None,
) -> rt.SchedulePlan:
    """Generate the schedule plan from the manifest and the PR #21 mixture sampler.

    The sampler draws ``config.regime`` of ``mixture``, by default the arm mixture
    (:func:`load_arm_mixture`).

    Raises:
        WorkflowError: the manifest overlaps itself, its digest is not the configured one, or
            the plan's digest differs from ``config.plan_digest``.
    """
    if config.manifest_digest is not None and manifest.digest != config.manifest_digest:
        raise WorkflowError(
            f"the manifest digest {manifest.digest[:16]} is not the configured "
            f"{config.manifest_digest[:16]}"
        )
    try:
        sm.assert_disjoint(manifest)
    except sm.SplitManifestError as exc:
        raise WorkflowError(f"the split manifest is not disjoint: {exc}") from exc
    mixture_config = dict(mixture) if mixture is not None else load_arm_mixture()
    regime = rt.regime_from_preset(
        mixture_config,
        config.regime,
        seed=config.seed,
        windows=config.windows,
        accumulation=config.accumulation,
        reference_ranks=config.ranks,
        per_rank_batch=config.per_rank_batch,
        sample_every=config.sample_every,
    )
    plan = rt.build_schedule(regime, build_streams(manifest, regime))
    if config.plan_digest is not None and plan.digest != config.plan_digest:
        raise WorkflowError(
            f"the plan digest {plan.digest[:16]} is not the configured {config.plan_digest[:16]}"
        )
    return plan


def load_manifest(config: WorkflowConfig) -> sm.SplitManifest:
    """Load the frozen manifest (dry run: a synthetic one) and check its digest."""
    if config.manifest_path is None:
        if not config.dry_run:
            raise WorkflowError("a real run needs a manifest path")
        from src.training.arm_toy import synthetic_manifest

        manifest = synthetic_manifest()
        if config.manifest_digest not in (None, manifest.digest):
            raise WorkflowError("the configured digest is not the synthetic manifest's")
        return manifest
    return sm.load_manifest(config.manifest_path, expected_digest=config.manifest_digest)


# --------------------------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------------------------


@dataclass
class Prepared:
    """One collated microbatch: the IDs it carries, its supervision counts and its tensors."""

    carried_ids: tuple[str, ...]
    counts: Mapping[str, float]
    payload: Any = None


class ModelAdapter(Protocol):
    """What the workflow needs from one arm (a real backend wrapper or a toy)."""

    arm: str
    components: tuple[str, ...]

    def identity(self) -> dict[str, str]:
        """Return the arm, backend, objective and implementation identity."""

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return trainable parameters by group; ``connector`` takes the connector rate."""

    def component_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return the parameters each loss component reaches."""

    def objective_weights(self) -> dict[str, float]:
        """Return the objective's own coefficients per component (default 1.0)."""

    def prepare(
        self, records: Sequence[rt.ScheduleRecord], examples: Sequence[Mapping[str, Any]]
    ) -> Prepared:
        """Collate one homogeneous microbatch, fix its corruption plan and count targets."""

    def forward_terms(self, prepared: Prepared) -> list[red.ComponentTerm]:
        """Run the model and return the microbatch's component terms."""

    def trainable_state(self) -> dict[str, Tensor]:
        """Return a copy of the trainable tensors."""

    def load_trainable_state(self, state: Mapping[str, Tensor]) -> None:
        """Assign trainable tensors after validating every key and shape."""


class ExampleProvider(Protocol):
    """Loads the example a plan record points to.

    Optional methods, used when present: ``begin(start_window, plan)``, called by
    :meth:`ModelTrainer.train` before the first load (``start_window`` is 0 for a fresh run and
    the resume window otherwise; a resume from a checkpoint that saved stream cursors also
    passes them, ``begin(start_window, plan, cursors=...)``), ``stream_cursors(rank)``, the
    cursors of a rank's data streams that each checkpoint saves (a mapping, or None when the
    provider keeps none), and ``replace(record, reason)``, which returns another example for a
    record whose example the adapter rejected (:class:`ExampleRejected`).
    """

    def load(self, record: rt.ScheduleRecord) -> Mapping[str, Any]:
        """Return the example for ``record`` (it must carry its own ``example_id``)."""


def _resolve(reference: str) -> Callable[..., Any]:
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise WorkflowError(f"{reference!r} must look like 'package.module:callable'")
    return getattr(importlib.import_module(module_name), attribute)  # type: ignore[no-any-return]


def build_adapter(config: WorkflowConfig) -> ModelAdapter:
    """Build the arm's adapter: the toy for a dry run, the configured factory otherwise."""
    if config.dry_run and config.adapter is None:
        from src.training.arm_toy import toy_adapter

        return toy_adapter(config)
    assert config.adapter is not None
    return _resolve(config.adapter)(config)  # type: ignore[no-any-return]


def build_provider(config: WorkflowConfig) -> ExampleProvider:
    """Build the example provider: synthetic for a dry run, the configured factory otherwise."""
    if config.dry_run and config.provider is None:
        from src.training.arm_toy import toy_provider

        return toy_provider(config)
    assert config.provider is not None
    return _resolve(config.provider)(config)  # type: ignore[no-any-return]


# --------------------------------------------------------------------------------------------
# Data parallelism over the trainable parameters
# --------------------------------------------------------------------------------------------


@contextmanager
def accelerator_runtime(*, enabled: bool, cpu: bool = False) -> Iterator[Accelerator | None]:
    """Own the optional runtime for a CLI run, including setup and checkpoint failures."""
    if not enabled:
        yield None
        return
    from accelerate import Accelerator

    accelerator = Accelerator(
        cpu=cpu, device_placement=False, mixed_precision="no", gradient_accumulation_steps=1
    )
    try:
        yield accelerator
    finally:
        accelerator.end_training()


def _accelerator_all_reduce(tensor: Tensor) -> None:
    """Stage CPU count and logging vectors on the device required by the process group."""
    if tensor.device.type == "cpu" and dist.get_backend() not in ("gloo", "mpi"):
        for name in ("xpu", "cuda"):
            module = getattr(torch, name, None)
            if module is not None and module.is_available():
                staged = tensor.to(f"{name}:{module.current_device()}")
                dist.all_reduce(staged)
                tensor.copy_(staged.cpu())
                return
    dist.all_reduce(tensor)


class GradientSync:
    """Average trainable gradients once per window without wrapping the frozen backbone.

    A rank that did not use a parameter contributes zero. If no rank used it,
    keep its gradient unset so AdamW skips its weight decay and momentum update.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        *,
        world_size: int,
        all_reduce: Callable[[Tensor], Any] | None = None,
        broadcast: Callable[[Tensor, int], Any] | None = None,
    ) -> None:
        if type(world_size) is not int or world_size < 1:
            raise BackendTrainError("world_size must be a positive integer")
        self.params = [p for p in params if p.requires_grad]
        if not self.params:
            raise BackendTrainError("no trainable parameter to synchronize")
        self.world_size = world_size
        self._all_reduce = all_reduce or dist.all_reduce
        self._broadcast = broadcast or dist.broadcast
        dtype = torch.float32
        for parameter in self.params:
            dtype = torch.promote_types(dtype, parameter.dtype)
        self.dtype = dtype
        self.device = self.params[0].device
        self.sizes = [p.numel() for p in self.params]

    @torch.no_grad()
    def broadcast_initial(self) -> None:
        """Make every rank start from rank 0's trainable values."""
        for parameter in self.params:
            self._broadcast(parameter, 0)

    def __call__(self) -> None:
        """Sum gradients and presence flags together, even on ranks without data."""
        total = sum(self.sizes)
        buffer = torch.zeros(total + len(self.params), dtype=self.dtype, device=self.device)
        gradients = buffer[:total].split(self.sizes)
        present = buffer[total:]
        for index, (parameter, gradient) in enumerate(zip(self.params, gradients, strict=True)):
            if parameter.grad is not None:
                gradient.copy_(parameter.grad.detach().reshape(-1))
                present[index] = 1.0
        self._all_reduce(buffer)
        buffer[:total].div_(self.world_size)
        for parameter, gradient, used in zip(self.params, gradients, present.tolist(), strict=True):
            parameter.grad = gradient.view_as(parameter).to(parameter.dtype) if used else None


# --------------------------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------------------------


def cosine_schedule(optimizer: torch.optim.Optimizer, warmup: int, total: int) -> Any:
    """Return the trainer's default schedule: linear warm-up, then cosine decay to zero."""

    def factor(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * 2.0 * 0.5 * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _identity_all_reduce(_buffer: Tensor) -> None:
    """Sum nothing: the simulated ranks' counts are already in one vector."""


# ``torch.nn.utils.clip_grad_norm_`` multiplies the gradients by
# ``min(1, max_norm / (total_norm + 1e-6))``.
CLIP_EPS: Final = 1e-6


def clip_stats(grad_norm: float | None, max_norm: float) -> dict[str, Any]:
    """Return what clipping did to one window's gradient, given its pre-clip total norm.

    ``clip_coef`` is the factor the gradients were multiplied by (the clip function's formula),
    ``grad_norm_post_clip`` the total norm the optimizer received and ``clipped`` whether the
    factor was below one. All three are None for a window without an optimizer step.
    """
    if grad_norm is None:
        return {"clip_coef": None, "grad_norm_post_clip": None, "clipped": None}
    coef = min(1.0, max_norm / (grad_norm + CLIP_EPS))
    return {"clip_coef": coef, "grad_norm_post_clip": grad_norm * coef, "clipped": coef < 1.0}


def trace_fingerprint(trace: rt.TraceCheckpoint) -> str:
    """Return a digest of what was consumed where, independent of the arm's name."""
    rows = sorted(event.as_row()[1:] for event in trace.events)
    return digest_of([trace.plan_digest, trace.next_window, rows])


@dataclass
class RunResult:
    """What a (possibly partial) run produced."""

    run_id: str
    arm: str
    next_window: int
    stepped_windows: int
    log: list[dict[str, Any]]
    trace: rt.TraceCheckpoint
    plan_digest: str
    config_digest: str
    manifest_digest: str
    checkpoints: list[str]

    def summary_json(self) -> str:
        """The rank-zero summary shared by the training entry points."""
        return canonical_json(
            {
                "run_id": self.run_id,
                "next_window": self.next_window,
                "stepped_windows": self.stepped_windows,
                "plan_digest": self.plan_digest,
                "checkpoints": self.checkpoints,
            }
        )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------
# Random state and logs across a resume
# --------------------------------------------------------------------------------------------


def rng_state(device: torch.device | None = None) -> dict[str, Tensor]:
    """Return this process's CPU random state, plus ``device``'s when it is an XPU or CUDA one.

    A frozen module that still runs dropout in training mode (the Intern-S2 time-series
    encoder) draws from these generators, so a resume restores them to continue as the
    uninterrupted run would.
    """
    state = {"cpu": torch.get_rng_state()}
    if device is not None and device.type in ACCELERATOR_RNG:
        state[device.type] = getattr(torch, device.type).get_rng_state(device)
    return state


def restore_rng_state(state: Mapping[str, Tensor], device: torch.device | None = None) -> list[str]:
    """Restore what :func:`rng_state` returned; return what could not be restored, as text."""
    torch.set_rng_state(state["cpu"])
    wanted = device.type if device is not None and device.type in ACCELERATOR_RNG else None
    unrestored = []
    for kind in ACCELERATOR_RNG:
        saved = state.get(kind)
        if kind == wanted and saved is None:
            unrestored.append(f"the checkpoint holds no {kind} random state for {device}")
        elif kind == wanted:
            getattr(torch, kind).set_rng_state(saved, device)
        elif saved is not None:
            unrestored.append(f"the checkpoint's {kind} random state has no {kind} device here")
    return unrestored


def _replace_text(path: Path, text: str) -> None:
    """Replace ``path`` by ``text`` in one step: a crash leaves the old file or the new one."""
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


def rolled_back_path(path: Path) -> Path:
    """Return the file that keeps the entries a run start moved out of the log ``path``."""
    return path.with_name(path.name.removesuffix(".jsonl") + ROLLED_BACK_SUFFIX)


def roll_back_log(
    path: Path, start: int, window_of: Callable[[Mapping[str, Any]], int | None]
) -> int:
    """Move the entries of windows ``start`` and later from a JSONL log to its rollback file.

    ``window_of`` returns an entry's window, or None for an entry that stays whatever it holds.
    A last line cut short by a crash (no newline, not JSON) moves too: the next entry would be
    appended to it. The rollback file (:func:`rolled_back_path`) gets a header line, then the
    moved lines as they were; the log is then rewritten in one step. Returns how many lines
    moved (0 when the log is missing or keeps everything).
    """
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept: list[str] = []
    moved: list[str] = []
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        whole = line if line.endswith("\n") else line + "\n"
        if entry is None and number == len(lines) and whole != line:
            moved.append(whole)
            continue
        window = window_of(entry) if isinstance(entry, dict) else None
        (moved if window is not None and window >= start else kept).append(whole)
    if not moved:
        if lines and not lines[-1].endswith("\n"):
            _replace_text(path, "".join(kept))
        return 0
    header = {
        "event": "rolled_back",
        "log": path.name,
        "start_window": start,
        "entries": len(moved),
        "wall_time": time.time(),
    }
    with rolled_back_path(path).open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(header) + "\n")
        handle.writelines(moved)
        handle.flush()
        os.fsync(handle.fileno())
    _replace_text(path, "".join(kept))
    return len(moved)


def _logged_window(entry: Mapping[str, Any]) -> int | None:
    """The window of a ``train_log.jsonl`` entry."""
    window = entry.get("window")
    return window if type(window) is int else None


class ModelTrainer:
    """Train one model over the benchmark plan with globally weighted objectives.

    One process simulates every reference rank unless ``distributed`` selects a native
    process group or a multi-process ``accelerator`` is supplied. Both distributed paths
    use the same trainable-only gradient mean. The adapter controls device placement and
    model precision; the plan controls sharding and accumulation. Do not wrap the model
    or feed a second time with ``accelerator.prepare``.

    A caller providing its own collectives can instead pass ``local_ranks``, ``all_reduce``,
    ``grad_sync``, ``writes_state`` and ``barrier``. Every rank writes its own trace snapshot;
    only the writer saves shared state and metrics.
    """

    def __init__(
        self,
        config: WorkflowConfig,
        adapter: ModelAdapter,
        provider: ExampleProvider,
        plan: rt.SchedulePlan,
        *,
        manifest_digest: str,
        local_ranks: Sequence[int] | None = None,
        all_reduce: red.AllReduce | None = None,
        reshard: rt.Resharder = rt.contiguous_reshard,
        grad_sync: Callable[[], None] | None = None,
        writes_state: bool = True,
        barrier: Callable[[], None] | None = None,
        distributed: bool = False,
        accelerator: Accelerator | None = None,
    ) -> None:
        regime = plan.regime
        mismatches = [
            name
            for name, planned, wanted in (
                ("seed", regime.seed, config.seed),
                ("windows", regime.windows, config.windows),
                ("accumulation", regime.accumulation, config.accumulation),
                ("ranks", regime.reference_ranks, config.ranks),
                ("per_rank_batch", regime.per_rank_batch, config.per_rank_batch),
                ("sample_every", regime.sample_every, config.sample_every),
                ("regime", regime.name, config.regime),
            )
            if planned != wanted
        ]
        if mismatches:
            raise WorkflowError(f"the plan does not match the config in {mismatches}")
        self.config = config
        self.adapter = adapter
        self.provider = provider
        self.plan = plan
        self.manifest_digest = manifest_digest
        self.world = config.ranks
        self.accelerator = accelerator
        if accelerator is not None:
            if accelerator.gradient_accumulation_steps != 1:
                raise WorkflowError(
                    "the schedule owns accumulation; use gradient_accumulation_steps=1"
                )
            if accelerator.mixed_precision != "no" or accelerator.distributed_type not in (
                "NO",
                "MULTI_CPU",
                "MULTI_GPU",
                "MULTI_XPU",
            ):
                raise WorkflowError("use unsharded Accelerate with adapter-managed precision")
            distributed = distributed or accelerator.num_processes > 1

        self.groups = adapter.trainable_groups()
        self.params = [p for params in self.groups.values() for p in params]
        if not any(p.requires_grad for p in self.params):
            raise NothingToTrainError(f"{config.arm} exposes no trainable parameter")
        if distributed:
            if any(x is not None for x in (local_ranks, all_reduce, grad_sync, barrier)):
                raise WorkflowError("choose distributed training or custom collectives, not both")
            if not dist.is_available() or not dist.is_initialized():
                raise WorkflowError("distributed training requires an initialized process group")
            if dist.get_world_size() != self.world:
                raise WorkflowError("the process group size must match the plan's reference ranks")
            rank = dist.get_rank()
            local_ranks = [rank]
            sync = GradientSync(self.params, world_size=self.world)
            sync.broadcast_initial()
            grad_sync = sync
            all_reduce = _accelerator_all_reduce
            writes_state = rank == 0
            barrier = accelerator.wait_for_everyone if accelerator is not None else dist.barrier

        self.local_ranks = tuple(range(self.world)) if local_ranks is None else tuple(local_ranks)
        if not self.local_ranks or any(r < 0 or r >= self.world for r in self.local_ranks):
            raise WorkflowError(f"local ranks {self.local_ranks} are outside the topology")
        self.simulated = all_reduce is None
        self.grad_sync = grad_sync
        self.writes_state = writes_state
        self.barrier = barrier
        if self.simulated and set(self.local_ranks) != set(range(self.world)):
            raise WorkflowError("without an all_reduce every reference rank must be local")
        self.all_reduce: red.AllReduce = all_reduce or _identity_all_reduce
        self.feed = rt.PlanFeed(plan, ranks=self.world, reshard=reshard)
        self.weights = self._component_weights()
        self.optimizer = self._optimizer()
        self.scheduler = cosine_schedule(self.optimizer, config.warmup_steps, config.windows)
        self.recorder = rt.TraceRecorder(plan.digest, config.arm)
        self.next_window = 0
        self.stepped = 0
        # Consecutive windows whose gradient norm was not finite (any other window resets it).
        self.nonfinite_streak = 0
        self.log: list[dict[str, Any]] = []
        self.saved: list[str] = []
        self.out = Path(config.output_dir)
        # The accelerator whose random state a checkpoint saves (the trainable tensors' device).
        self.rng_device = next(
            (p.device for p in self.params if p.device.type in ACCELERATOR_RNG), None
        )
        # Set by ``resume``: the checkpoint's stream cursors (with its window) for the provider's
        # ``begin``, and this process's random state, restored just before the first window.
        self._resume_cursors: tuple[int, dict[str, Any]] | None = None
        self._resume_rng: dict[str, Tensor] | None = None

    # -- construction --------------------------------------------------------------------

    def _component_weights(self) -> dict[str, float]:
        components = tuple(self.adapter.components)
        decoder_of: dict[str, str] = {}
        for name in components:
            route = bplan.TASK_ROUTES.get(name)
            decoder_of[name] = route[0] if route and name in bplan.SCIENTIFIC_TASKS else "text"
        decoders = sorted(set(decoder_of.values()))
        try:
            base = red.component_weights(
                self.config.decoder_loss_weights,
                components,
                decoder_of=decoder_of,
                decoders=decoders,
            )
        except red.ObjectiveReductionError as exc:
            raise WorkflowError(str(exc)) from exc
        own = self.adapter.objective_weights()
        unknown = sorted(set(own) - set(components))
        if unknown:
            raise WorkflowError(f"objective weights name unknown components {unknown}")
        return {name: base[name] * float(own.get(name, 1.0)) for name in components}

    def _optimizer(self) -> torch.optim.Optimizer:
        own = self._group_rates()
        groups = []
        for name, params in self.groups.items():
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                rate = (
                    self.config.lr_connector
                    if name == CONNECTOR_GROUP
                    else self.config.learning_rate
                )
                rate = own.get(name, rate)
                groups.append({"params": trainable, "lr": rate, "name": name})
        return torch.optim.AdamW(groups, weight_decay=self.config.weight_decay)

    def _group_rates(self) -> dict[str, float]:
        """Return the rates of groups that the adapter gives a rate of their own.

        An adapter may define ``group_learning_rates()`` (for example the ``backbone_lora``
        group of the opt-in U2 backbone adapters); without it every group takes its usual rate.
        The ``connector`` group keeps ``lr_connector``, a matched field.
        """
        method = getattr(self.adapter, "group_learning_rates", None)
        if not callable(method):
            return {}
        rates = dict(method())
        unknown = sorted(set(rates) - set(self.groups))
        if unknown:
            raise WorkflowError(f"learning rates given for unknown trainable groups {unknown}")
        if CONNECTOR_GROUP in rates:
            raise WorkflowError(
                "the connector group takes lr_connector, a matched field; it has no other rate"
            )
        for name, rate in rates.items():
            if (
                isinstance(rate, bool)
                or not isinstance(rate, int | float)
                or not math.isfinite(rate)
                or rate < 0
            ):
                raise WorkflowError(f"the learning rate of group {name!r} is invalid: {rate!r}")
        return {name: float(rate) for name, rate in rates.items()}

    def describe(self) -> dict[str, Any]:
        """Return the run manifest: trainable groups, components, budget and digests."""
        return {
            "schema": RUN_SCHEMA,
            "run_id": self.config.run_id,
            "arm": self.config.arm,
            "identity": self.adapter.identity(),
            "dry_run": self.config.dry_run,
            "config": self.config.to_dict(),
            "config_digest": self.config.digest,
            "matched": self.config.matched(),
            "plan_digest": self.plan.digest,
            "manifest_digest": self.manifest_digest,
            "global_examples_per_update": self.config.global_examples_per_update,
            "realized_counts": self.plan.realized_counts(),
            "components": dict(self.weights),
            "policy": red.POLICY,
            "trainable_groups": [
                {
                    "name": group["name"],
                    "parameters": sum(p.numel() for p in group["params"]),
                    "lr": group["lr"],
                }
                for group in self.optimizer.param_groups
            ],
            "topology": {
                "reference_ranks": self.world,
                "local_ranks": list(self.local_ranks),
                "simulated": self.simulated,
            },
        }

    # -- one window ----------------------------------------------------------------------

    def _anchor(self) -> Tensor:
        total = torch.zeros((), dtype=self.params[0].dtype)
        for parameter in self.params:
            if parameter.requires_grad:
                total = total + parameter.sum() * 0.0
        return total

    def _prepare(
        self, view: rt.RankView, records: tuple[rt.ScheduleRecord, ...]
    ) -> Prepared | None:
        if not records:
            return None
        keys = {(record.source, record.bucket) for record in records}
        if len(keys) != 1:
            raise WorkflowError(
                f"window {view.window} microbatch {view.microbatch} mixes streams {sorted(map(str, keys))}"
            )
        examples = [self.provider.load(record) for record in records]
        rejected = 0
        while True:
            try:
                return self.adapter.prepare(records, examples)
            except ExampleRejected as exc:
                index = exc.index
                where = f"window {view.window} microbatch {view.microbatch}"
                replace = getattr(self.provider, "replace", None)
                if type(index) is not int or not 0 <= index < len(records):
                    raise WorkflowError(
                        f"{where}: the adapter rejected example {index!r} of {len(records)}"
                    ) from exc
                if not callable(replace):
                    raise WorkflowError(
                        f"{where}: {exc} ({exc.reason}); the example provider has no replace"
                    ) from exc
                rejected += 1
                if rejected >= MAX_REJECTED_ROWS:
                    raise WorkflowError(
                        f"{where}: {rejected} rows were rejected in one microbatch, the last "
                        f"for {exc.reason} ({exc}); the stream's caps let through rows the "
                        "backend cannot take"
                    ) from exc
                # The next row of the same stream takes the slot; the plan record is unchanged.
                examples[index] = replace(records[index], exc.reason)

    def _record_trace(
        self, view: rt.RankView, records: tuple[rt.ScheduleRecord, ...], prepared: Prepared | None
    ) -> None:
        carried = list(prepared.carried_ids) if prepared is not None else []
        for index, record in enumerate(records):
            if index >= len(carried):
                self.recorder.skip(
                    view.window,
                    view.microbatch,
                    record,
                    "the collated batch carries no example in this slot",
                    rank=view.rank,
                )
                continue
            self.recorder.record(
                view.window,
                view.microbatch,
                dataclasses.replace(record, example_id=carried[index]),
                rank=view.rank,
            )
        for extra in carried[len(records) :]:
            raise WorkflowError(f"the collated batch carries an unplanned example {extra!r}")

    def _window(
        self, window: int, batches: list[list[tuple[rt.RankView, Prepared | None]]]
    ) -> dict[str, Any]:
        entries = [item for batch in batches for item in batch]
        counts = [dict(prepared.counts) if prepared else {} for _, prepared in entries]
        scales = red.window_scales(
            counts, weights=self.weights, world_size=self.world, all_reduce=self.all_reduce
        )
        divisor = float(self.world) if self.simulated else 1.0
        numerators: dict[str, float] = dict.fromkeys(self.weights, 0.0)
        for view, prepared in entries:
            if prepared is None:
                continue
            terms = self.adapter.forward_terms(prepared)
            self._check_counts(view, prepared, terms)
            loss = red.microbatch_loss(terms, scales, anchor=self._anchor()) / divisor
            if self.accelerator is None:
                loss.backward()
            else:
                self.accelerator.backward(loss)
            for term in terms:
                numerators[term.component] += float(term.numerator.detach())
        if self.grad_sync is not None:
            self.grad_sync()
        cleared = red.clear_inactive_grads(self.adapter.component_parameters(), scales)
        grad_norm = None
        if scales.should_step:
            # The gradient is already the cross-rank mean of the window objective's gradient,
            # so the norm (and the clip) is the same on every rank.
            grads = [p for p in self.params if p.grad is not None]
            clip = (
                nn.utils.clip_grad_norm_
                if self.accelerator is None
                else self.accelerator.clip_grad_norm_
            )
            grad_norm = float(clip(grads, self.config.grad_clip))
        nonfinite = grad_norm is not None and not math.isfinite(grad_norm)
        examples = sum(len(p.carried_ids) for _, p in entries if p is not None)
        # Counts the adapter keeps for this window (this process's; none for most adapters).
        own = self._adapter_counts()
        if not self.simulated:
            # A mean of rank-local loss values is wrong when supervised weights differ. The
            # non-finite flag rides along, so every rank skips the same windows, and so do the
            # adapter's counts, summed like the supervision counts.
            vector = torch.tensor(
                [
                    *(numerators[name] for name in scales.components),
                    *own.values(),
                    examples,
                    float(nonfinite),
                ],
                dtype=torch.float64,
            )
            totals = red.global_sums(vector, self.world, self.all_reduce).tolist()
            width = len(scales.components)
            numerators = dict(zip(scales.components, totals[:width], strict=True))
            own = {key: int(value) for key, value in zip(own, totals[width:-2], strict=True)}
            examples = int(totals[-2])
            nonfinite = totals[-1] > 0.0
        # The rate this window's update uses: the schedule only moves on after the step.
        lr = [group["lr"] for group in self.optimizer.param_groups]
        if nonfinite:
            # Never apply a non-finite gradient: no optimizer and no schedule step, as for an
            # empty window, and the gradients are dropped below.
            stepped = False
        else:
            stepped = red.step_if_active(scales, self.optimizer, self.scheduler)
        self.optimizer.zero_grad(set_to_none=True)
        objective = math.fsum(
            self.weights[name] * numerators[name] / scales.global_counts[name]
            for name in scales.active
        )
        kept_norm = None if nonfinite else grad_norm
        record = {
            "window": window,
            "stepped": stepped,
            "active": list(scales.active),
            "global_counts": dict(scales.global_counts),
            "numerators": numerators,
            "objective": objective,
            "grad_norm": kept_norm,
            **clip_stats(kept_norm, self.config.grad_clip),
            # The pre-clip norm as text ("nan", "inf") when it is not finite, else None.
            "nonfinite_grad": str(grad_norm) if nonfinite else None,
            "cleared_grads": cleared,
            "lr": lr,
            "examples": examples,
        }
        # What the adapter reports for the window: its counts (over all ranks) and values read
        # after the update. Absent when it reports nothing, as for a frozen backbone.
        stats = {**own, **self._adapter_metrics(own)}
        if stats:
            record["adapter"] = stats
        return record

    def _adapter_counts(self) -> dict[str, int]:
        """Return the counts the adapter kept for the window just run, on this process.

        An adapter may define ``window_counts()`` (for example the changed ``F.linear`` calls of
        the opt-in U2 backbone adapters): nonnegative integers since its previous call, which
        the trainer sums over the ranks and logs under ``adapter``. Without it, nothing.
        """
        method = getattr(self.adapter, "window_counts", None)
        if not callable(method):
            return {}
        counts = dict(method())
        for key, value in counts.items():
            if not isinstance(key, str) or type(value) is not int or value < 0:
                raise WorkflowError(
                    f"the adapter's window count {key!r} must be a nonnegative integer, got "
                    f"{value!r}"
                )
        return counts

    def _adapter_metrics(self, counts: Mapping[str, int]) -> dict[str, Any]:
        """Return the values the adapter reads after the window's update (same on every rank).

        An adapter may define ``window_metrics()`` (for example the ``lora_b`` norm of the opt-in
        U2 backbone adapters): text, booleans, integers, finite numbers or None, logged with its
        counts under ``adapter``. Without it, nothing.
        """
        method = getattr(self.adapter, "window_metrics", None)
        if not callable(method):
            return {}
        metrics = dict(method())
        clash = sorted(set(metrics) & set(counts))
        if clash:
            raise WorkflowError(f"the adapter reports {clash} both as window counts and metrics")
        for key, value in metrics.items():
            scalar = isinstance(value, str | int | float | None)
            if isinstance(value, float) and not math.isfinite(value):
                scalar = False
            if not isinstance(key, str) or not scalar:
                raise WorkflowError(
                    f"the adapter's window metric {key!r} must be text, a boolean, an integer, a "
                    f"finite number or None, got {value!r}"
                )
        return metrics

    @staticmethod
    def _check_counts(
        view: rt.RankView, prepared: Prepared, terms: Sequence[red.ComponentTerm]
    ) -> None:
        seen: dict[str, float] = {}
        for term in terms:
            seen[term.component] = seen.get(term.component, 0.0) + float(term.count)
        planned = dict(prepared.counts)
        for name in set(seen) | set(planned):
            # On an accelerator the two passes sum the same float32 loss weights in a
            # different order, so they can differ by float32 rounding (~1e-7 relative).
            # A real miscount is a whole weight, far above this tolerance.
            if not math.isclose(
                seen.get(name, 0.0), planned.get(name, 0.0), rel_tol=2e-6, abs_tol=1e-6
            ):
                raise WorkflowError(
                    f"window {view.window} microbatch {view.microbatch}: component {name!r} "
                    f"counted {seen.get(name, 0.0)} in the forward pass but {planned.get(name, 0.0)} "
                    "in the counts pass"
                )

    # -- the loop ------------------------------------------------------------------------

    def train(
        self,
        *,
        stop: Callable[[int, int], bool] | None = None,
        until_window: int | None = None,
    ) -> RunResult:
        """Train from ``next_window`` to ``until_window`` (default: all windows).

        ``stop(window, microbatch)`` is called before each microbatch's data is consumed;
        returning True raises :class:`Interrupted`, leaving the run at its last saved
        checkpoint (a partially consumed window is replayed whole after a resume). A provider
        with ``begin`` learns the start window first, so its data streams start fresh at
        window 0 and resume from their traces otherwise, whichever window a task first
        appears in; see :meth:`_begin` for how the ranks agree on that start. Then
        :meth:`_start_segment` sets the logs and the random state to the start window.
        """
        end = self.config.windows if until_window is None else until_window
        self.out.mkdir(parents=True, exist_ok=True)
        if self.writes_state:
            _write_json(self.out / RUN_FILE, self.describe())
            _write_json(self.out / PLAN_FILE, json.loads(self.plan.to_json()))
        self.adapter_train_mode()
        begin = getattr(self.provider, "begin", None)
        if callable(begin):
            self._begin(begin)
        self._start_segment()
        order = []
        for batch in self.feed.logical_batches(start_window=self.next_window):
            if batch.window >= end:
                break
            views = self.feed.views(batch)
            order.append((batch, views))
        current = self.next_window
        pending: list[list[tuple[rt.RankView, Prepared | None]]] = []
        for batch, views in order:
            if batch.window != current:
                self._finish_window(current, pending)
                pending, current = [], batch.window
            if stop is not None and stop(batch.window, batch.microbatch):
                raise Interrupted(f"stopped at window {batch.window} microbatch {batch.microbatch}")
            row = []
            for rank in self.local_ranks:
                view = views[rank]
                prepared = self._prepare(view, view.records)
                self._record_trace(view, view.records, prepared)
                row.append((view, prepared))
            pending.append(row)
        if pending:
            self._finish_window(current, pending)
        return self.result()

    run = train

    def adapter_train_mode(self) -> None:
        """Put the adapter's model in training mode when it exposes one."""
        model = getattr(self.adapter, "model", None)
        if isinstance(model, nn.Module):
            model.train()

    def _begin(self, begin: Callable[[int, rt.SchedulePlan], Any]) -> None:
        """Call the provider's ``begin`` on every rank; if it fails on any rank, stop every rank.

        ``begin`` checks the data streams' traces for a resume. With more than one process,
        every rank then reports in one sum all-reduce whether its ``begin`` failed, before it
        raises and before any rank reads a row. So a refusal on one rank stops all of them
        instead of leaving the others waiting in the first window's collective, and no rank
        rewrites a trace file while another one is still checking it. A rank whose own
        ``begin`` passed raises a ``WorkflowError`` that counts the ranks that failed.

        On a resume from a checkpoint that saved stream cursors, ``begin`` also gets every
        rank's cursors (``cursors=``), so each process checks every rank's stream files against
        them and all processes reach the same verdict.
        """
        cursors = None
        if self._resume_cursors is not None and self._resume_cursors[0] == self.next_window:
            cursors = self._resume_cursors[1]
        failure: Exception | None = None
        try:
            if cursors is None:
                begin(self.next_window, self.plan)
            else:
                begin(self.next_window, self.plan, cursors=cursors)
        except Exception as exc:  # raised below, once every rank knows
            failure = exc
        if not self.simulated:
            flag = torch.tensor([0.0 if failure is None else 1.0], dtype=torch.float64)
            failed = int(red.global_sums(flag, self.world, self.all_reduce)[0])
            if failure is None and failed:
                raise WorkflowError(
                    f"the data streams of {failed} other rank(s) refused to start at window "
                    f"{self.next_window}; their own error says why"
                )
        if failure is not None:
            raise failure
        self._resume_cursors = None

    def _start_segment(self) -> None:
        """Set the logs and the random state to the start window, before the first window runs.

        The writer moves the log entries of windows from ``next_window`` on, which a run that
        stopped after its last checkpoint wrote (up to the window that failed), from
        ``train_log.jsonl`` and ``perf.jsonl`` to their ``*.rolled_back.jsonl`` files, so each
        log keeps one entry per window. After a resume, this process's random state is restored
        to the checkpoint's, so the windows replay as the uninterrupted run drew them.
        """
        start = self.next_window
        if self.writes_state:
            run_id = self.config.run_id

            def perf_window(entry: Mapping[str, Any]) -> int | None:
                step = entry.get("step")
                ours = (entry.get("event"), entry.get("site"), entry.get("run_id")) == (
                    "train_window",
                    PERF_SITE,
                    run_id,
                )
                return step - 1 if ours and type(step) is int else None

            for name, window_of in ((LOG_FILE, _logged_window), (PERF_FILE, perf_window)):
                moved = roll_back_log(self.out / name, start, window_of)
                if moved:
                    _LOG.warning(
                        "moved %d entries of windows %d and later from %s to %s: a run that "
                        "stopped after its last checkpoint wrote them, and this run writes "
                        "those windows again",
                        moved,
                        start,
                        name,
                        rolled_back_path(self.out / name).name,
                    )
        if self._resume_rng is not None:
            for problem in restore_rng_state(self._resume_rng, self.rng_device):
                _LOG.warning("random state not fully restored at window %d: %s", start, problem)
            self._resume_rng = None

    def _finish_window(
        self, window: int, pending: list[list[tuple[rt.RankView, Prepared | None]]]
    ) -> None:
        record = self._window(window, pending)
        if record["nonfinite_grad"] is not None:
            self.nonfinite_streak += 1
        else:
            # Any window without a non-finite gradient ends the streak, an empty one too: the
            # limit counts consecutive non-finite windows.
            self.nonfinite_streak = 0
        record["nonfinite_streak"] = self.nonfinite_streak
        self.log.append(record)
        self.next_window = window + 1
        self.stepped += int(record["stepped"])
        if self.writes_state:
            self._log_window(record)
        limit = self.config.max_nonfinite_windows
        if record["nonfinite_grad"] is not None and self.nonfinite_streak >= limit:
            # Every rank reaches this at the same window (the flag is reduced across ranks).
            raise NonFiniteGradientError(
                f"window {window}: the gradient norm is {record['nonfinite_grad']}; "
                f"{self.nonfinite_streak} consecutive non-finite window(s) reach "
                f"max_nonfinite_windows={limit}. No update of these windows was applied and "
                "no checkpoint was written after the last saved one"
            )
        if (
            self.next_window % self.config.save_every == 0
            or self.next_window == self.config.windows
        ):
            self.save_checkpoint()

    def _log_window(self, record: Mapping[str, Any]) -> None:
        """Write the replay log and share the same global metrics with Zone A's log sinks."""
        with (self.out / LOG_FILE).open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(record) + "\n")
        metrics = {
            "loss": record["objective"],
            "lr": record["lr"][0],
            "global_batch_size": record["examples"],
            "stepped": record["stepped"],
            "nonfinite_streak": record["nonfinite_streak"],
        }
        if record["grad_norm"] is not None:
            # Pre-clip norm, what the optimizer received, and whether the clip acted.
            for key in ("grad_norm", "grad_norm_post_clip", "clip_coef", "clipped"):
                metrics[key] = record[key]
        for name in record["active"]:
            metrics[f"loss/{name}"] = record["numerators"][name] / record["global_counts"][name]
        extra: dict[str, Any] = {}
        if record["nonfinite_grad"] is not None:
            extra["nonfinite_grad"] = record["nonfinite_grad"]
        # The adapter's window values (see _window), as adapter/<key>; text goes to perf only.
        for key, value in record.get("adapter", {}).items():
            numeric = isinstance(value, int | float) and not isinstance(value, bool)
            (metrics if numeric else extra)[f"adapter/{key}"] = value
        log_perf_record(
            self.out,
            {
                "event": "train_window",
                "site": PERF_SITE,
                "run_id": self.config.run_id,
                "arm": self.config.arm,
                "step": self.next_window,
                "world_size": 1 if self.simulated else self.world,
                **metrics,
                **extra,
            },
        )
        if self.accelerator is not None:
            self.accelerator.log(metrics, step=self.next_window)

    def result(self) -> RunResult:
        """Return the run's state as a result."""
        return RunResult(
            run_id=self.config.run_id,
            arm=self.config.arm,
            next_window=self.next_window,
            stepped_windows=self.stepped,
            log=list(self.log),
            trace=self.recorder.checkpoint(self.next_window),
            plan_digest=self.plan.digest,
            config_digest=self.config.digest,
            manifest_digest=self.manifest_digest,
            checkpoints=list(self.saved),
        )

    # -- checkpoints ---------------------------------------------------------------------

    def meta(self) -> dict[str, Any]:
        """Return what a checkpoint must match to be loaded by this trainer."""
        return {
            "schema": CHECKPOINT_SCHEMA,
            "arm": self.config.arm,
            "identity": self.adapter.identity(),
            "config_digest": self.config.digest,
            "plan_digest": self.plan.digest,
            "manifest_digest": self.manifest_digest,
            "ranks": self.world,
        }

    def save_checkpoint(self) -> Path:
        """Save the model state and the trace snapshots for the windows completed so far.

        ``next_window`` is the number of completed windows, so a resume continues at the first
        window not yet run (the legacy trainer's save-before-increment off-by-one is not
        reproduced). Every local rank also writes ``state_rank<r>.pt``: this process's random
        state (CPU, and the XPU or CUDA device of the trainable tensors) and the cursors of the
        rank's data streams when the provider keeps them (``stream_cursors``).
        """
        step = self.next_window
        target = self.out / "checkpoints" / f"step-{step:06d}"
        target.mkdir(parents=True, exist_ok=True)
        snapshot = self.recorder.checkpoint(step)
        random_state = rng_state(self.rng_device)
        cursors_of = getattr(self.provider, "stream_cursors", None)
        for rank in self.local_ranks:
            own = dataclasses.replace(
                snapshot, events=tuple(event for event in snapshot.events if event.rank == rank)
            )
            (target / f"trace_rank{rank}.json").write_text(own.to_json(), encoding="utf-8")
            cursors = cursors_of(rank) if callable(cursors_of) else None
            torch.save(
                {
                    "schema": RANK_STATE_SCHEMA,
                    "rank": rank,
                    "next_window": step,
                    "rng": random_state,
                    "stream_cursors": None if cursors is None else dict(cursors),
                },
                target / RANK_STATE_FILE.format(rank=rank),
            )
        state = {
            **self.meta(),
            "next_window": step,
            "stepped_windows": self.stepped,
            "nonfinite_streak": self.nonfinite_streak,
            "trainable": self.adapter.trainable_state(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        if self.writes_state:
            torch.save(state, target / STATE_FILE)
            _write_json(
                target / META_FILE,
                {**self.meta(), "next_window": step, "trace_digest": snapshot.digest},
            )
        if self.barrier is not None:
            self.barrier()
        self.saved.append(str(target))
        return target

    def resume(self, checkpoint_dir: str | os.PathLike[str]) -> int:
        """Restore a checkpoint after verifying it, and return the window the run resumes at.

        Everything is checked before any parameter, optimizer or schedule state changes: the arm
        and backend identity, the config digest, the plan and manifest digests, the saved
        non-finite streak against this run's ``max_nonfinite_windows``, the trainable tensor keys
        and shapes, the trace against the plan (``resume_point``) and every rank's
        ``state_rank<r>.pt``. A failure after assignment restores the previous trainable state.
        The random state of this process and the stream cursors of every rank are applied when
        :meth:`train` starts (:meth:`_start_segment`, :meth:`_begin`). A checkpoint written
        before the per-rank state existed resumes as before, with a log line.
        """
        directory = Path(checkpoint_dir)
        state = torch.load(directory / STATE_FILE, map_location="cpu", weights_only=True)
        expected = self.meta()
        for key, wanted in expected.items():
            if state.get(key) != wanted:
                raise CheckpointMismatchError(
                    f"checkpoint {key} is {state.get(key)!r}, this run needs {wanted!r}"
                )
        next_window = state["next_window"]
        if type(next_window) is not int or not 0 <= next_window <= self.config.windows:
            raise CheckpointMismatchError(f"checkpoint next_window {next_window!r} is out of range")
        # Checkpoints written before the non-finite guard carry no streak.
        streak = state.get("nonfinite_streak", 0)
        if type(streak) is not int or streak < 0:
            raise CheckpointMismatchError(f"checkpoint nonfinite_streak {streak!r} is invalid")
        limit = self.config.max_nonfinite_windows
        if streak >= limit:
            # The limit is not part of the digest, so it is checked here: the run that saved this
            # checkpoint had a higher one, and under this one it would already have stopped.
            raise CheckpointMismatchError(
                f"checkpoint {directory.name} was saved after {streak} consecutive non-finite "
                f"window(s), which already reaches this run's max_nonfinite_windows={limit}; "
                f"resume with max_nonfinite_windows above {streak}, as the run that saved it had, "
                "or from an earlier checkpoint"
            )
        rank_states = self._rank_states(directory, next_window)
        cursors = None if rank_states is None else self._merged_cursors(rank_states)
        snapshots = []
        for rank in self.local_ranks if self.simulated else range(self.world):
            path = directory / f"trace_rank{rank}.json"
            if not path.exists():
                raise CheckpointMismatchError(f"checkpoint has no trace for rank {rank}")
            snapshots.append(rt.TraceCheckpoint.from_json(path.read_text(encoding="utf-8")))
        trace = rt.merge_checkpoints(snapshots)
        if trace.arm != self.config.arm or trace.next_window != next_window:
            raise CheckpointMismatchError("the trace snapshot does not match the model checkpoint")
        if rt.resume_point(self.plan, trace) != next_window:
            raise CheckpointMismatchError("the trace resume point differs from the checkpoint step")
        previous = self.adapter.trainable_state()
        try:
            self.adapter.load_trainable_state(state["trainable"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
        except Exception:
            self.adapter.load_trainable_state(previous)
            raise
        self.recorder = rt.TraceRecorder.resume(trace)
        self.next_window = next_window
        self.stepped = int(state["stepped_windows"])
        self.nonfinite_streak = streak
        self._resume_cursors = None if cursors is None else (next_window, cursors)
        if rank_states is None:
            self._resume_rng = None
            _LOG.warning(
                "checkpoint %s has no %s files, as checkpoints saved before they were added: "
                "it resumes as before, without restoring the random state and without checking "
                "the data streams against saved cursors",
                directory,
                RANK_STATE_FILE.format(rank="<r>"),
            )
        else:
            self._resume_rng = dict(rank_states[self.local_ranks[0]]["rng"])
        return next_window

    def _rank_states(self, directory: Path, next_window: int) -> dict[int, dict[str, Any]] | None:
        """Return every rank's ``state_rank<r>.pt`` of a checkpoint, checked.

        Every process reads the files of all ranks (the stream cursors are checked for every rank
        on every process). None for a checkpoint that has none of them (saved before they
        existed); a checkpoint that has some but not all is refused.
        """
        paths = {rank: directory / RANK_STATE_FILE.format(rank=rank) for rank in range(self.world)}
        present = [rank for rank, path in paths.items() if path.exists()]
        if not present:
            return None
        if len(present) != len(paths):
            missing = sorted(set(paths) - set(present))
            raise CheckpointMismatchError(f"checkpoint has no per-rank state for ranks {missing}")
        states = {}
        for rank, path in paths.items():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            where = f"checkpoint {path.name}"
            if not isinstance(saved, dict) or saved.get("schema") != RANK_STATE_SCHEMA:
                raise CheckpointMismatchError(f"{where} is not a per-rank state")
            if saved.get("rank") != rank or saved.get("next_window") != next_window:
                raise CheckpointMismatchError(
                    f"{where} is for rank {saved.get('rank')!r} at window "
                    f"{saved.get('next_window')!r}, not rank {rank} at window {next_window}"
                )
            generators = saved.get("rng")
            if not (
                isinstance(generators, dict)
                and isinstance(generators.get("cpu"), Tensor)
                and all(isinstance(value, Tensor) for value in generators.values())
            ):
                raise CheckpointMismatchError(f"{where} holds no valid random state")
            cursors = saved.get("stream_cursors")
            if cursors is not None and not isinstance(cursors, dict):
                raise CheckpointMismatchError(f"{where} holds invalid stream cursors")
            states[rank] = saved
        return states

    @staticmethod
    def _merged_cursors(states: Mapping[int, Mapping[str, Any]]) -> dict[str, Any] | None:
        """Merge the ranks' stream cursors into one mapping (None: the provider kept none)."""
        saved = [state["stream_cursors"] for state in states.values()]
        if all(cursors is None for cursors in saved):
            return None
        if any(cursors is None for cursors in saved):
            raise CheckpointMismatchError("only some ranks of the checkpoint saved stream cursors")
        merged: dict[str, Any] = {}
        for cursors in saved:
            for key, cursor in cursors.items():
                if key in merged:
                    raise CheckpointMismatchError(f"two ranks saved a stream cursor for {key}")
                merged[key] = cursor
        return merged


# --------------------------------------------------------------------------------------------
# Verification and comparison across arms
# --------------------------------------------------------------------------------------------


def verify_trace_dir(
    checkpoint_dir: str | os.PathLike[str], plan: rt.SchedulePlan
) -> rt.TraceComparison:
    """Merge every per-rank trace snapshot of a checkpoint and compare it with the plan."""
    files = sorted(Path(checkpoint_dir).glob("trace_rank*.json"))
    if not files:
        raise WorkflowError("the checkpoint holds no trace snapshots")
    merged = rt.merge_checkpoints(
        [rt.TraceCheckpoint.from_json(path.read_text(encoding="utf-8")) for path in files]
    )
    return rt.compare_trace(plan, merged)


def check_same_data(results: Sequence[RunResult]) -> None:
    """Refuse arms whose plans or consumed data differ (same order and seeds are required)."""
    if len(results) < 2:
        return
    first = results[0]
    for other in results[1:]:
        if other.plan_digest != first.plan_digest:
            raise WorkflowError(f"{other.arm} trained on a different plan than {first.arm}")
        if other.next_window != first.next_window:
            raise WorkflowError(f"{other.arm} completed a different number of windows")
        if trace_fingerprint(other.trace) != trace_fingerprint(first.trace):
            raise WorkflowError(f"{other.arm} consumed different data than {first.arm}")


# --------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------


def train(
    config: WorkflowConfig,
    *,
    resume: str | os.PathLike[str] | None = None,
    stop: Callable[[int, int], bool] | None = None,
    until_window: int | None = None,
    manifest: sm.SplitManifest | None = None,
    plan: rt.SchedulePlan | None = None,
    mixture: Mapping[str, Any] | None = None,
    accelerator: Accelerator | None = None,
) -> RunResult:
    """Build the arm, the manifest and the plan from ``config`` and run (or resume) training."""
    frozen = manifest if manifest is not None else load_manifest(config)
    schedule = plan if plan is not None else build_plan(config, frozen, mixture=mixture)
    adapter_config = config
    if accelerator is not None and "device" in config.options:
        # Resolve rank-local placement before loading a pinned backbone. Keep the
        # original config for the checkpoint digest shared by all ranks.
        device = accelerator.device
        adapter_config = dataclasses.replace(
            config,
            options={**config.options, "device": "cpu" if device.type == "cpu" else str(device)},
        )
    trainer = ModelTrainer(
        config,
        build_adapter(adapter_config),
        build_provider(config),
        schedule,
        manifest_digest=frozen.digest,
        accelerator=accelerator,
    )
    if resume is not None:
        trainer.resume(resume)
    return trainer.train(stop=stop, until_window=until_window)


def copy_config(config: WorkflowConfig, **changes: Any) -> WorkflowConfig:
    """Return a copy of ``config`` with fields replaced (used to derive the matched arms)."""
    return dataclasses.replace(copy.copy(config), **changes)


def iter_arm_configs(
    base: WorkflowConfig, arms: Iterable[str] = bplan.ARMS
) -> list[WorkflowConfig]:
    """Return one config per arm sharing every matched field with ``base``."""
    return [
        dataclasses.replace(
            base, arm=arm, objective=None, options={}, output_dir=f"{base.output_dir}/{arm}"
        )
        for arm in arms
    ]


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------


def _config_from_args(args: Any) -> WorkflowConfig:
    overrides = {
        key: getattr(args, key)
        for key in ("arm", "seed", "windows", "accumulation", "per_rank_batch", "ranks")
        if getattr(args, key, None) is not None
    }
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.dry_run:
        overrides["dry_run"] = True
    if args.config:
        return load_config(args.config, **overrides)
    if "arm" not in overrides:
        raise WorkflowError("give --arm or --config")
    if args.dry_run:
        overrides.setdefault("save_every", max(1, overrides.get("windows", 4) // 2))
        return WorkflowConfig(**overrides)
    budget = bplan.TrainingBudget(**_budget_fields())
    return WorkflowConfig.from_budget(
        overrides.pop("arm"), overrides.pop("seed", 42), budget, **overrides
    )


def _budget_fields() -> dict[str, Any]:
    raise WorkflowError(
        "a real run needs --config (the catalog budget is read by the benchmark plan)"
    )


def excluded_tasks(config: WorkflowConfig) -> tuple[str, ...]:
    """Return ``options.exclude_tasks``: the tasks a text-route plan leaves out.

    Only tasks outside the scored set may be listed, today ``text_lm`` (Tulu 3, the
    language-only task): the scored tasks are what the arms are compared on. A missing or empty
    value excludes nothing.
    """
    value = dict(config.options).get("exclude_tasks")
    if value is None:
        return ()
    if (
        isinstance(value, str)
        or not isinstance(value, Sequence)
        or not all(isinstance(task, str) for task in value)
    ):
        raise WorkflowError(
            f"options.exclude_tasks must be a list of task IDs, such as [text_lm], got {value!r}"
        )
    tasks = tuple(value)
    if len(set(tasks)) != len(tasks):
        raise WorkflowError(f"options.exclude_tasks lists a task twice: {list(tasks)}")
    scored = sorted(set(tasks) - set(bplan.UNSCORED_ROUTES))
    if scored:
        raise WorkflowError(
            f"options.exclude_tasks may list only {list(bplan.UNSCORED_ROUTES)}, not {scored}: "
            "the scored tasks are what the arms are compared on"
        )
    return tasks


def _text_route_mixture(config: WorkflowConfig) -> dict[str, Any] | None:
    """Return the text-route-only mixture when ``options.text_route_only`` is true.

    ``options.exclude_tasks`` (:func:`excluded_tasks`) also leaves its tasks out of that
    mixture, and the remaining weights are renormalized the same way. It needs
    ``text_route_only``: the full mixture of a regime is never changed. The option is part of
    the config digest and of ``run_manifest.json``, so a run records what it left out.
    """
    flag = dict(config.options).get("text_route_only", False)
    if type(flag) is not bool:
        raise WorkflowError("options.text_route_only must be true or false")
    excluded = excluded_tasks(config)
    if not flag:
        if excluded:
            raise WorkflowError(
                f"options.exclude_tasks {list(excluded)} needs options.text_route_only true: "
                "tasks are excluded from the text-route mixture only"
            )
        return None
    from src.training.u2_example_store import text_route_mixture

    return text_route_mixture(load_arm_mixture(), config.regime, exclude=excluded)


def load_arm_mixture() -> dict[str, Any]:
    """Load the mixture every plan of this loop samples, for every arm (``ARM_MIXTURE_PATH``).

    That includes the loop's ``olmo_pr21_ar`` arm. Arm code reads the mixture here, never
    through ``bplan.load_mixture()`` without a path, which reads PR #21's current, ALM Core
    bucketed file (what PR #21's launcher and the benchmark's OLMo reference run train on).
    """
    return bplan.load_mixture(Path(__file__).resolve().parents[2] / ARM_MIXTURE_PATH)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``run``, ``plan`` or ``verify-trace``; return the process exit code."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "plan"):
        child = sub.add_parser(name)
        child.add_argument("--config")
        child.add_argument("--arm", choices=bplan.ARMS)
        child.add_argument("--seed", type=int)
        child.add_argument("--windows", type=int)
        child.add_argument("--accumulation", type=int)
        child.add_argument("--per-rank-batch", dest="per_rank_batch", type=int)
        child.add_argument("--ranks", type=int)
        child.add_argument("--output-dir", dest="output_dir")
        child.add_argument("--dry-run", action="store_true")
        if name == "run":
            child.add_argument("--resume")
            child.add_argument("--accelerate", action="store_true")
    verify = sub.add_parser("verify-trace")
    verify.add_argument("--plan", required=True)
    verify.add_argument("--checkpoint", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-trace":
            plan = rt.SchedulePlan.from_json(Path(args.plan).read_text(encoding="utf-8"))
            comparison = verify_trace_dir(args.checkpoint, plan)
            comparison.raise_for_mismatch()
            print(f"PASS trace matches plan {plan.digest[:16]}")
            return 0
        config = _config_from_args(args)
        mixture = _text_route_mixture(config)
        if args.command == "plan":
            manifest = load_manifest(config)
            plan = build_plan(config, manifest, mixture=mixture)
            out = Path(config.output_dir)
            _write_json(out / PLAN_FILE, json.loads(plan.to_json()))
            print(canonical_json({"plan_digest": plan.digest, "manifest_digest": manifest.digest}))
            return 0
        with accelerator_runtime(
            enabled=args.accelerate, cpu=config.adapter is None
        ) as accelerator:
            result = train(config, resume=args.resume, mixture=mixture, accelerator=accelerator)
            if accelerator is not None and not accelerator.is_main_process:
                return 0
        print(result.summary_json(), flush=True)
        return 0
    except (WorkflowError, rt.ReplayTraceError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
