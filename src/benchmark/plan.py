"""The predeclared PR #21 three-arm benchmark plan (spec "PR 16 benchmark").

The plan fixes, before any run, the arms, regimes, seeds, scored tasks, the
training budget and the replay trace each run must realize. It is metadata:
building it composes Hydra configs and replays the mixture sampler, and never
imports torch, transformers or a backend adapter.

* Arms: ``olmo_pr21_ar`` (reference, shifted CE), ``u2_native`` (masked
  objective) and ``nemotron_diffusion_14b`` (``nemotron_joint_sft``). The
  ``nemotron_masked_alignment`` policy is a separate, unscored sensitivity run.
* Main regime ``joint_6task_tulu3``; the secondary regimes are compared only at
  their stated task exposures. Seeds 42, 43 and 44; fewer seeds are labeled
  preliminary.
* Six scored tasks; ``text_lm`` (Tulu 3 replay) is trained on and never scored.
* The budget is read from the resolved OLMo reference and checked against the
  catalog and the arm pin. Precision, clipping and the schedule are trainer
  constants, verified from the trainer source.

``bind_reference_admission`` binds an executable OLMo admission into the run
record: the verified snapshot, the selector manifest and the snapshot the
production loader derives from the executable config must agree, and each
rank later re-verifies its own view (``verify_rank_view``). Everything fails
closed with ``BenchmarkPlanError``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from src.benchmark import olmo_reference as ref

PLAN_SCHEMA: Final = "prism.pr21_benchmark_plan.v1"
RUN_RECORD_SCHEMA: Final = "prism.pr21_benchmark_run_record.v1"
RANK_VIEW_SCHEMA: Final = "prism.pr21_rank_snapshot_view.v1"
TRACE_DIGEST_RULE: Final = (
    "sha256 of the newline-joined source key of every microbatch draw, in order"
)

# The PR #21 head every pinned scorer and reference config is read from.
PR21_REFERENCE_COMMIT: Final = "5dd4ee92452f80dd633a69b32314a0d71b30c411"

REFERENCE_ARM: Final = "olmo_pr21_ar"
U2_ARM: Final = "u2_native"
NEMOTRON_ARM: Final = "nemotron_diffusion_14b"
ARMS: Final = (REFERENCE_ARM, U2_ARM, NEMOTRON_ARM)
CANDIDATE_ARMS: Final = (U2_ARM, NEMOTRON_ARM)
SENSITIVITY_POLICY: Final = "nemotron_masked_alignment"

SCIENTIFIC_TASKS: Final = (
    "alm_core",
    "alm_edit",
    "scits_qa",
    "scits_forecast",
    "kegg_qa",
    "dream_expr",
)
UNSCORED_ROUTES: Final = ("text_lm",)
# Decoder routes per task; must equal UnifiedTransformer.TASK_DECODER_ROUTES.
TASK_ROUTES: Final = MappingProxyType(
    {
        "alm_core": ("text",),
        "alm_edit": ("crystal",),
        "scits_qa": ("text",),
        "scits_forecast": ("time_series",),
        "kegg_qa": ("text",),
        "dream_expr": ("dna_expression",),
        "text_lm": ("text",),
    }
)
SEEDS: Final = (42, 43, 44)
MAIN_REGIME: Final = "joint_6task_tulu3"
SECONDARY_REGIMES: Final = (
    "joint_6task_uniform",
    *(f"single_{task}" for task in SCIENTIFIC_TASKS),
    "pair_crystal",
    "pair_time_series",
    "pair_dna",
)
REGIMES: Final = (MAIN_REGIME, *SECONDARY_REGIMES)

# Spec: 10% Tulu 3, 30% per modality (15% per task), five ALM Core buckets and
# seven ALM Edit buckets.
MAIN_REPLAY_WEIGHT: Final = 0.10
MAIN_TASK_WEIGHT: Final = 0.15
ALM_CORE_BUCKETS: Final = MappingProxyType(
    {
        "describe": 0.40,
        "property_apps": 0.40,
        "arxiv": 0.14,
        "camel": 0.04,
        "mascqa": 0.02,
    }
)
ALM_EDIT_BUCKETS: Final = MappingProxyType(
    {
        "describe": 0.08,
        "csp": 0.15,
        "ood": 0.08,
        "app": 0.04,
        "atomtxt": 0.40,
        "polymorph": 0.15,
        "doping": 0.10,
    }
)

# The engineering smoke keeps the benchmark's frozen flags and changes only these.
SMOKE_TRAINING: Final = MappingProxyType(
    {"max_steps": 20, "eval_every_n_steps": 10, "save_every_n_steps": 20}
)
SMOKE_EVAL_STEPS: Final = (10, 20)

NATIVE_TRAINER_PATH: Final = "src/training/trainer_native.py"
TRAIN_ENTRY_PATH: Final = "src/train.py"
MODEL_PATH: Final = "src/model.py"
NATIVE_DDP_ENV: Final = "USE_NATIVE_DDP"

PLANNED: Final = "PLANNED"
BLOCKED: Final = "BLOCKED"

_INT_BUDGET_KEYS: Final = (
    "batch_size",
    "gradient_accumulation_steps",
    "max_steps",
    "eval_every_n_steps",
    "save_every_n_steps",
)
_FLOAT_BUDGET_KEYS: Final = ("learning_rate", "lr_connector", "weight_decay")
_FLAG_BUDGET_KEYS: Final = ("freeze_llm", "freeze_vit", "freeze_connector", "lora_enabled")
_SCHEDULE_KEYS: Final = ("scheduler_type", "warmup_steps", "min_lr_ratio")
_DROPPED_FOR_DIFFUSION: Final = ("model", "model.backbone_id", "model.backbone_revision")
_ENV_NAME: Final = re.compile(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)[,}]")
_PLAIN_OVERRIDE: Final = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)=(?P<value>.*)"
)


class BenchmarkPlanError(ValueError):
    """The plan, a binding or a rank view differs from the predeclared benchmark."""


@dataclass(frozen=True)
class ArmSpec:
    """One arm: backend, preset, objective, generation and its fixed overrides."""

    name: str
    backend: str
    model_preset: str
    objective: str
    generation: str
    role: str
    environment: str
    policy_overrides: tuple[str, ...]
    required_capabilities: tuple[str, ...]

    def record(self) -> dict[str, Any]:
        """Return the arm as plain JSON data."""
        return {
            "name": self.name,
            "backend": self.backend,
            "model_preset": self.model_preset,
            "objective": self.objective,
            "generation": self.generation,
            "role": self.role,
            "environment": self.environment,
            "policy_overrides": list(self.policy_overrides),
            "required_capabilities": list(self.required_capabilities),
            "asset_env": list(arm_asset_env(self)),
        }


ARM_SPECS: Final = (
    ArmSpec(
        name=REFERENCE_ARM,
        backend="hf_ar",
        model_preset="prism_olmo_1b_omnimodal",
        objective="shifted_ce",
        generation="autoregressive_greedy",
        role="reference",
        environment="pr21 (transformers 4)",
        policy_overrides=(),
        required_capabilities=tuple(ref.AR_CAPABILITIES),
    ),
    ArmSpec(
        name=U2_ARM,
        backend="u2_native",
        model_preset="u2_native",
        objective="masked_diffusion",
        generation="block_diffusion",
        role="contrast",
        environment="pr21 (transformers 4)",
        policy_overrides=(
            "model.backend_options.objective_policy=prism_global_weighted_masked_ce_v1",
        ),
        required_capabilities=("masked_diffusion_loss", "block_diffusion_generate"),
    ),
    ArmSpec(
        name=NEMOTRON_ARM,
        backend="nemotron_diffusion",
        model_preset="nemotron_diffusion_14b",
        objective="nemotron_joint_sft",
        generation="block_diffusion",
        role="contrast",
        environment="nemotron (transformers 5)",
        policy_overrides=("model.backend_options.policy=nemotron_joint_sft",),
        required_capabilities=("joint_causal_diffusion_loss", "block_diffusion_generate"),
    ),
)
SENSITIVITY_SPEC: Final = ArmSpec(
    name=f"{NEMOTRON_ARM}-{SENSITIVITY_POLICY}",
    backend="nemotron_diffusion",
    model_preset="nemotron_diffusion_14b",
    objective=SENSITIVITY_POLICY,
    generation="block_diffusion",
    role="sensitivity",
    environment="nemotron (transformers 5)",
    policy_overrides=(f"model.backend_options.policy={SENSITIVITY_POLICY}",),
    required_capabilities=("block_diffusion_generate",),
)


def arm_asset_env(arm: ArmSpec) -> tuple[str, ...]:
    """Return the environment variables naming the arm's model assets (names only)."""
    if arm.backend == "hf_ar":
        return (ref.SNAPSHOT_ENV,)
    preset = ref.REPO_ROOT / ref.CONF_DIR / "model" / f"{arm.model_preset}.yaml"
    return tuple(sorted(set(_ENV_NAME.findall(preset.read_text(encoding="utf-8")))))


@dataclass(frozen=True)
class TrainerFacts:
    """Constants read from the native trainer's source; they are not config keys."""

    path: str
    sha256: str
    autocast_dtypes: tuple[str, ...]
    clip_max_norms: tuple[float, ...]
    named_schedulers: tuple[str, ...]
    default_scheduler: str

    def record(self) -> dict[str, Any]:
        """Return the facts as plain JSON data."""
        return {
            "path": self.path,
            "sha256": self.sha256,
            "autocast_dtypes": list(self.autocast_dtypes),
            "clip_max_norms": list(self.clip_max_norms),
            "named_schedulers": list(self.named_schedulers),
            "default_scheduler": self.default_scheduler,
        }


def trainer_facts(path: str | os.PathLike[str] | None = None) -> TrainerFacts:
    """Read precision, clipping and the scheduler branches from the trainer source.

    The benchmark trains through ``train_native_ddp`` (``USE_NATIVE_DDP=1``).
    Its autocast dtype and its clipping norm are literals, so they are read
    from the syntax tree and pinned to the file's digest.

    Raises:
        BenchmarkPlanError: the trainer uses another dtype, norm or schedule call.
    """
    source_path = Path(path) if path is not None else ref.REPO_ROOT / NATIVE_TRAINER_PATH
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    dtypes: set[str] = set()
    norms: set[float] = set()
    named: set[str] = set()
    default_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name == "autocast":
                dtypes.update(ast.unparse(kw.value) for kw in node.keywords if kw.arg == "dtype")
            elif name == "clip_grad_norm_":
                norm = _clip_norm(node)
                if norm is None:
                    raise BenchmarkPlanError("a clip_grad_norm_ call has a non-literal max norm")
                norms.add(norm)
            elif name == "get_cosine_schedule_with_warmup":
                keywords = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
                if keywords.get("num_warmup_steps") == "config.warmup_steps" and keywords.get(
                    "num_training_steps"
                ) == ("max_steps"):
                    default_calls += 1
        elif isinstance(node, ast.Compare) and _is_scheduler_test(node):
            named.update(
                str(comp.value)
                for comp in node.comparators
                if isinstance(comp, ast.Constant) and isinstance(comp.value, str)
            )
    facts = TrainerFacts(
        path=NATIVE_TRAINER_PATH,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        autocast_dtypes=tuple(sorted(dtypes)),
        clip_max_norms=tuple(sorted(norms)),
        named_schedulers=tuple(sorted(named)),
        default_scheduler="get_cosine_schedule_with_warmup" if default_calls == 1 else "",
    )
    if facts.autocast_dtypes != ("torch.bfloat16",):
        raise BenchmarkPlanError(f"trainer autocast dtypes are {facts.autocast_dtypes}")
    if facts.clip_max_norms != (1.0,):
        raise BenchmarkPlanError(f"trainer clipping norms are {facts.clip_max_norms}")
    if not facts.default_scheduler:
        raise BenchmarkPlanError("the trainer's default cosine schedule call was not found")
    return facts


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _clip_norm(node: ast.Call) -> float | None:
    candidates = [kw.value for kw in node.keywords if kw.arg == "max_norm"]
    if not candidates and node.args:
        candidates = [node.args[-1]]
    if len(candidates) != 1 or not isinstance(candidates[0], ast.Constant):
        return None
    value = candidates[0].value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _is_scheduler_test(node: ast.Compare) -> bool:
    return (
        isinstance(node.left, ast.Name)
        and node.left.id == "scheduler_type"
        and all(isinstance(op, ast.Eq) for op in node.ops)
    )


def task_decoder_routes(path: str | os.PathLike[str] | None = None) -> dict[str, tuple[str, ...]]:
    """Read ``UnifiedTransformer.TASK_DECODER_ROUTES`` from the model source.

    The model module imports torch, so its literal table is read from the
    syntax tree instead of importing it.

    Raises:
        BenchmarkPlanError: the table is missing or not a literal.
    """
    source_path = Path(path) if path is not None else ref.REPO_ROOT / MODEL_PATH
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedTransformer":
            for item in node.body:
                target: ast.expr | None = None
                value: ast.expr | None = None
                if isinstance(item, ast.AnnAssign):
                    target, value = item.target, item.value
                elif isinstance(item, ast.Assign) and len(item.targets) == 1:
                    target, value = item.targets[0], item.value
                if isinstance(target, ast.Name) and target.id == "TASK_DECODER_ROUTES":
                    if value is None:
                        break
                    try:
                        table = ast.literal_eval(value)
                    except ValueError as exc:
                        raise BenchmarkPlanError("TASK_DECODER_ROUTES is not a literal") from exc
                    return {str(key): tuple(routes) for key, routes in table.items()}
    raise BenchmarkPlanError("UnifiedTransformer.TASK_DECODER_ROUTES was not found")


def training_entry_refusal(backend: str) -> str | None:
    """Return why ``src/train.py`` cannot train ``backend``, or None if it can.

    ``src/train.py`` refuses every adapter-built backend before setup
    (``_require_ar_training_backend``). The check reads the entry point's
    syntax tree and the backend registry; it imports neither the trainer nor
    the adapter.
    """
    from src.backends import has_execution_factory

    if not has_execution_factory(backend):
        return None
    tree = ast.parse((ref.REPO_ROOT / TRAIN_ENTRY_PATH).read_text(encoding="utf-8"))
    called = any(
        isinstance(node, ast.Call) and _call_name(node.func) == "_require_ar_training_backend"
        for node in ast.walk(tree)
    )
    if not called:
        return None
    return (
        f"BLOCKED: {TRAIN_ENTRY_PATH} refuses adapter-built backend {backend!r} "
        "(_require_ar_training_backend); the production entry point has no diffusion "
        "training workflow yet"
    )


@dataclass(frozen=True)
class TrainingBudget:
    """The matched training budget every arm runs with."""

    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    lr_connector: float
    weight_decay: float
    eval_every_n_steps: int
    save_every_n_steps: int
    freeze_llm: bool
    freeze_vit: bool
    freeze_connector: bool
    lora_enabled: bool
    scheduler_type: str
    warmup_steps: int
    min_lr_ratio: float
    data_parallel_ranks: int
    walltime: str
    sample_every: str
    distribution_strategy: str
    decoder_loss_weights: Mapping[str, float]
    trainer: TrainerFacts
    notes: tuple[str, ...]

    @property
    def global_examples_per_update(self) -> int:
        """Examples per optimizer update: batch x accumulation x data-parallel ranks."""
        return self.batch_size * self.gradient_accumulation_steps * self.data_parallel_ranks

    @property
    def microbatch_draws(self) -> int:
        """Mixture draws per run: one per microbatch, shared by every rank."""
        return self.max_steps * self.gradient_accumulation_steps

    @property
    def examples_per_draw(self) -> int:
        """Examples one draw yields across the ranks (all ranks draw the same source)."""
        return self.batch_size * self.data_parallel_ranks

    def record(self) -> dict[str, Any]:
        """Return the budget as plain JSON data."""
        return {
            **{key: getattr(self, key) for key in _INT_BUDGET_KEYS},
            **{key: getattr(self, key) for key in _FLOAT_BUDGET_KEYS},
            **{key: getattr(self, key) for key in _FLAG_BUDGET_KEYS},
            **{key: getattr(self, key) for key in _SCHEDULE_KEYS},
            "data_parallel_ranks": self.data_parallel_ranks,
            "walltime": self.walltime,
            "sample_every": self.sample_every,
            "distribution_strategy": self.distribution_strategy,
            "decoder_loss_weights": dict(self.decoder_loss_weights),
            "global_examples_per_update": self.global_examples_per_update,
            "microbatch_draws": self.microbatch_draws,
            "precision": "bf16 autocast (trainer constant)",
            "grad_clip_norm": self.trainer.clip_max_norms[0],
            "trainer": self.trainer.record(),
            "trainer_env": {NATIVE_DDP_ENV: "1"},
            "notes": list(self.notes),
        }


def catalog_budget(catalog_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Read the benchmark budget from the catalog, independently of Hydra.

    Uses the experiment's common overrides plus the pinned frozen variant.
    YAML reads ``5e-5`` as a string, so the rates are converted explicitly.

    Raises:
        BenchmarkPlanError: the experiment, variant or a budget key is missing.
    """
    import yaml  # type: ignore[import-untyped,unused-ignore]

    path = Path(catalog_path) if catalog_path is not None else ref.REPO_ROOT / ref.CATALOG_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    experiments = [
        item
        for item in data.get("experiments", [])
        if item.get("id") == ref.OLMO_PR21_ARM.experiment
    ]
    if len(experiments) != 1:
        raise BenchmarkPlanError(f"the catalog must hold one {ref.OLMO_PR21_ARM.experiment!r}")
    experiment = experiments[0]
    variants = [
        item
        for item in experiment.get("variants", [])
        if item.get("id") == ref.OLMO_PR21_ARM.variant
    ]
    if len(variants) != 1:
        raise BenchmarkPlanError(f"the catalog must hold one {ref.OLMO_PR21_ARM.variant!r}")
    merged = {**experiment["common_overrides"], **variants[0]["overrides"]}
    budget: dict[str, Any] = {}
    for key in (*_INT_BUDGET_KEYS, *_FLOAT_BUDGET_KEYS, *_FLAG_BUDGET_KEYS):
        name = f"training.{key}"
        if name not in merged:
            raise BenchmarkPlanError(f"the catalog does not set {name}")
        budget[key] = _budget_value(key, merged[name])
    budget["seed"] = _budget_value("seed", merged.get("system.seed"))
    resources = experiment.get("resources", {})
    budget["data_parallel_ranks"] = _budget_value("ngpus", resources.get("ngpus"))
    budget["walltime"] = str(resources.get("walltime"))
    return budget


def _budget_value(key: str, value: Any) -> Any:
    if key in _FLAG_BUDGET_KEYS:
        if not isinstance(value, bool):
            raise BenchmarkPlanError(f"catalog {key} must be a boolean, got {value!r}")
        return value
    if key in _FLOAT_BUDGET_KEYS:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise BenchmarkPlanError(f"catalog {key} must be a number, got {value!r}")
        try:
            number = float(value)
        except ValueError as exc:
            raise BenchmarkPlanError(f"catalog {key} must be a number, got {value!r}") from exc
        if not math.isfinite(number):
            raise BenchmarkPlanError(f"catalog {key} must be finite")
        return number
    if type(value) is not int or value < 1:
        raise BenchmarkPlanError(f"catalog {key} must be a positive integer, got {value!r}")
    return value


def check_budget(
    resolutions: Mapping[int, ref.OlmoPr21Resolution],
    *,
    catalog: Mapping[str, Any] | None = None,
    facts: TrainerFacts | None = None,
) -> TrainingBudget:
    """Check the resolved reference against the catalog and the arm pin.

    Every seed's composed config must hold the catalog budget, the pinned arm
    training values, and differ from the others in ``system.seed`` alone.

    Raises:
        BenchmarkPlanError: a budget value differs, or seeds differ elsewhere.
    """
    if not resolutions:
        raise BenchmarkPlanError("the budget needs at least one resolved seed")
    expected = dict(catalog) if catalog is not None else catalog_budget()
    trainer = facts if facts is not None else trainer_facts()
    problems: list[str] = []
    configs: dict[int, dict[str, Any]] = {}
    for seed, resolution in sorted(resolutions.items()):
        config = json.loads(resolution.composed_config_json)
        configs[seed] = config
        training = config["training"]
        for key in (*_INT_BUDGET_KEYS, *_FLOAT_BUDGET_KEYS, *_FLAG_BUDGET_KEYS):
            if not _same_value(training.get(key), expected[key]):
                problems.append(
                    f"seed {seed}: training.{key}={training.get(key)!r}, catalog {expected[key]!r}"
                )
        for key, value in ref.OLMO_PR21_ARM.training.items():
            if not _same_value(training.get(key), value):
                problems.append(f"seed {seed}: training.{key}={training.get(key)!r}, pin {value!r}")
        if config["system"].get("seed") != seed or resolution.seed != seed:
            problems.append(
                f"seed {seed}: the composed system.seed is {config['system'].get('seed')!r}"
            )
    base_seed = min(configs)
    base = _without_seed(configs[base_seed])
    for seed, config in configs.items():
        if _without_seed(config) != base:
            problems.append(f"seed {seed} differs from seed {base_seed} beyond system.seed")
    if problems:
        raise BenchmarkPlanError("the resolved budget differs: " + "; ".join(problems))
    config = configs[base_seed]
    training = config["training"]
    model = config["model"]
    weights = dict(model.get("decoder_loss_weights") or {})
    loss_weights = {name: float(weights.get(name, 1.0)) for name in model["output_decoders"]}
    notes = [
        "precision and clipping are trainer constants (bf16 autocast, clip_grad_norm_ 1.0), "
        "verified from the trainer source digest",
        "exclusions are the freeze flags: frozen language and vision weights, trainable "
        "connector, no LoRA",
        "loss weights: model.decoder_loss_weights is unset, so every output decoder has 1.0",
    ]
    if str(training["scheduler_type"]) not in trainer.named_schedulers:
        notes.append(
            f"scheduler_type {training['scheduler_type']!r} takes the trainer's default branch "
            "(get_cosine_schedule_with_warmup, decaying to zero); min_lr_ratio "
            f"{training['min_lr_ratio']!r} is not used by that branch"
        )
    return TrainingBudget(
        batch_size=int(training["batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        max_steps=int(training["max_steps"]),
        learning_rate=float(training["learning_rate"]),
        lr_connector=float(training["lr_connector"]),
        weight_decay=float(training["weight_decay"]),
        eval_every_n_steps=int(training["eval_every_n_steps"]),
        save_every_n_steps=int(training["save_every_n_steps"]),
        freeze_llm=bool(training["freeze_llm"]),
        freeze_vit=bool(training["freeze_vit"]),
        freeze_connector=bool(training["freeze_connector"]),
        lora_enabled=bool(training["lora_enabled"]),
        scheduler_type=str(training["scheduler_type"]),
        warmup_steps=int(training["warmup_steps"]),
        min_lr_ratio=float(training["min_lr_ratio"]),
        data_parallel_ranks=int(expected["data_parallel_ranks"]),
        walltime=str(expected["walltime"]),
        sample_every=str(config["data"].get("sample_every") or "microbatch"),
        distribution_strategy=str(training.get("distribution_strategy")),
        decoder_loss_weights=MappingProxyType(loss_weights),
        trainer=trainer,
        notes=tuple(notes),
    )


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, float) or isinstance(actual, float):
        return isinstance(actual, (int, float)) and float(actual) == float(expected)
    return type(actual) is type(expected) and actual == expected


def _without_seed(config: Mapping[str, Any]) -> dict[str, Any]:
    copy = json.loads(json.dumps(config))
    copy["system"].pop("seed", None)
    return copy


@dataclass(frozen=True)
class RegimePlan:
    """The mixture a regime trains on, as resolved by the PR #21 resolver."""

    regime: str
    member_tasks: tuple[str, ...]
    task_weights: Mapping[str, float]
    source_weights: Mapping[str, float]
    replay_weight: float
    bucket_weights: Mapping[str, float]

    def record(self) -> dict[str, Any]:
        """Return the regime as plain JSON data."""
        return {
            "regime": self.regime,
            "member_tasks": list(self.member_tasks),
            "task_weights": dict(self.task_weights),
            "source_weights": dict(self.source_weights),
            "replay_weight": self.replay_weight,
            "bucket_weights": dict(self.bucket_weights),
        }


def load_mixture(mixture_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load the PR #21 mixture config the joint loader reads."""
    import yaml  # type: ignore[import-untyped,unused-ignore]

    path = Path(mixture_path) if mixture_path is not None else ref.REPO_ROOT / ref.MIXTURE_PATH
    mixture = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(mixture, dict):
        raise BenchmarkPlanError("the mixture config is not a mapping")
    return mixture


def regime_plan(regime: str, mixture: Mapping[str, Any] | None = None) -> RegimePlan:
    """Resolve a regime's task, source and bucket weights.

    Raises:
        BenchmarkPlanError: an unknown regime or source, or the main regime's
            weights differ from the spec (10% replay, 15% per task, the ALM Core and
            ALM Edit buckets).
    """
    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    if regime not in REGIMES:
        raise BenchmarkPlanError(f"regime {regime!r} is not a PR #21 benchmark regime: {REGIMES}")
    config = dict(mixture) if mixture is not None else load_mixture()
    try:
        tasks = resolve_hierarchical_preset(config, regime)
        sources = resolve_hierarchical_preset(config, regime, expand_buckets=True)
    except ValueError as exc:
        raise BenchmarkPlanError(f"regime {regime!r}: {exc}") from exc
    unknown = set(tasks) - set(SCIENTIFIC_TASKS) - set(UNSCORED_ROUTES)
    if unknown:
        raise BenchmarkPlanError(f"regime {regime!r} draws unknown sources {sorted(unknown)}")
    members = tuple(task for task in SCIENTIFIC_TASKS if tasks.get(task, 0.0) > 0.0)
    if not members:
        raise BenchmarkPlanError(f"regime {regime!r} has no scored task")
    if "alm_core" in members:
        core = config["sources"]["alm_core"].get("buckets") or {}
        core_buckets = {str(k): float(v) for k, v in core.items()}
        if core_buckets != dict(ALM_CORE_BUCKETS):
            raise BenchmarkPlanError(f"ALM Core buckets {core_buckets} differ from the spec")
    buckets: dict[str, float] = {}
    if "alm_edit" in members:
        buckets = {str(k): float(v) for k, v in config["sources"]["alm_edit"]["buckets"].items()}
    plan = RegimePlan(
        regime=regime,
        member_tasks=members,
        task_weights=MappingProxyType({k: float(v) for k, v in tasks.items()}),
        source_weights=MappingProxyType({k: float(v) for k, v in sources.items()}),
        replay_weight=float(tasks.get(UNSCORED_ROUTES[0], 0.0)),
        bucket_weights=MappingProxyType(buckets),
    )
    _check_regime(plan)
    return plan


def _check_regime(plan: RegimePlan) -> None:
    if plan.bucket_weights and dict(plan.bucket_weights) != dict(ALM_EDIT_BUCKETS):
        raise BenchmarkPlanError(
            f"ALM Edit buckets {dict(plan.bucket_weights)} differ from the spec"
        )
    if plan.regime == MAIN_REGIME:
        if plan.member_tasks != SCIENTIFIC_TASKS:
            raise BenchmarkPlanError("the main regime must train all six scientific tasks")
        if not math.isclose(plan.replay_weight, MAIN_REPLAY_WEIGHT, rel_tol=0, abs_tol=1e-12):
            raise BenchmarkPlanError(f"the main regime's replay weight is {plan.replay_weight}")
        for task in SCIENTIFIC_TASKS:
            weight = plan.task_weights[task]
            if not math.isclose(weight, MAIN_TASK_WEIGHT, rel_tol=0, abs_tol=1e-12):
                raise BenchmarkPlanError(f"the main regime gives {task} weight {weight}")
    elif plan.replay_weight != 0.0:
        raise BenchmarkPlanError(f"secondary regime {plan.regime!r} must not draw text replay")


@dataclass(frozen=True)
class ReplayTrace:
    """The source sequence a run must draw, replayed from the PR #21 sampler."""

    regime: str
    seed: int
    draws: int
    sha256: str
    source_counts: Mapping[str, int]
    task_counts: Mapping[str, int]
    examples_per_draw: int

    @property
    def expected_examples(self) -> dict[str, int]:
        """Examples per task the run must see: draws x batch x ranks."""
        return {task: count * self.examples_per_draw for task, count in self.task_counts.items()}

    def record(self) -> dict[str, Any]:
        """Return the trace as plain JSON data (counts and digest only)."""
        return {
            "regime": self.regime,
            "seed": self.seed,
            "draws": self.draws,
            "sha256": self.sha256,
            "digest_rule": TRACE_DIGEST_RULE,
            "source_counts": dict(self.source_counts),
            "task_counts": dict(self.task_counts),
            "examples_per_draw": self.examples_per_draw,
            "expected_examples": self.expected_examples,
        }


def trace_digest(draws: Iterable[str]) -> str:
    """Return the trace digest of a source sequence (see ``TRACE_DIGEST_RULE``)."""
    return hashlib.sha256("\n".join(draws).encode("utf-8")).hexdigest()


def replay_draws(plan: RegimePlan, seed: int, draws: int) -> list[str]:
    """Replay ``draws`` source draws exactly as the joint loader samples them."""
    from src.data.hierarchical_mixture import HierarchicalStepSampler

    sampler = HierarchicalStepSampler(plan.source_weights, seed=seed)
    return [sampler.sample_step() for _ in range(draws)]


def replay_trace(plan: RegimePlan, seed: int, budget: TrainingBudget) -> ReplayTrace:
    """Return the expected trace of one run (one draw per microbatch)."""
    draws = replay_draws(plan, seed, budget.microbatch_draws)
    sources = Counter(draws)
    tasks = Counter(source.split("/", 1)[0] for source in draws)
    return ReplayTrace(
        regime=plan.regime,
        seed=seed,
        draws=len(draws),
        sha256=trace_digest(draws),
        source_counts=MappingProxyType(dict(sorted(sources.items()))),
        task_counts=MappingProxyType(dict(sorted(tasks.items()))),
        examples_per_draw=budget.examples_per_draw,
    )


def run_id(regime: str, arm: str, seed: int) -> str:
    """Return the stable run ID."""
    return f"{regime}__{arm}__seed{seed}"


def cell_id(regime: str, arm: str, seed: int, task: str) -> str:
    """Return the stable cell ID (one task of one run)."""
    return f"{run_id(regime, arm, seed)}__{task}"


def contrast_id(regime: str, arm: str, seed: int, task: str) -> str:
    """Return the stable ID of a candidate-minus-reference contrast."""
    return f"{regime}__{arm}_vs_{REFERENCE_ARM}__seed{seed}__{task}"


@dataclass(frozen=True)
class PlannedRun:
    """One training run of the plan."""

    run_id: str
    regime: str
    arm: str
    seed: int
    role: str
    status: str
    reasons: tuple[str, ...]
    tasks: tuple[str, ...]
    public_cli: tuple[str, ...]
    composed_config_sha256: str
    trace_sha256: str
    unmatched_overrides: tuple[str, ...] = ()
    private_cli: tuple[str, ...] = field(default=(), repr=False, compare=False)

    def record(self) -> dict[str, Any]:
        """Return the run as public JSON data (the private CLI is left out)."""
        return {
            "run_id": self.run_id,
            "regime": self.regime,
            "arm": self.arm,
            "seed": self.seed,
            "role": self.role,
            "status": self.status,
            "reasons": list(self.reasons),
            "tasks": list(self.tasks),
            "public_cli": list(self.public_cli),
            "composed_config_sha256": self.composed_config_sha256,
            "trace_sha256": self.trace_sha256,
            "unmatched_overrides": list(self.unmatched_overrides),
        }


@dataclass(frozen=True)
class PlannedCell:
    """One scored cell: a task of one run."""

    cell_id: str
    run_id: str
    regime: str
    arm: str
    seed: int
    task: str
    routes: tuple[str, ...]


@dataclass(frozen=True)
class PlannedContrast:
    """One candidate-minus-OLMo contrast on a task and seed."""

    contrast_id: str
    regime: str
    seed: int
    task: str
    arm: str
    candidate_cell: str
    reference_cell: str


@dataclass(frozen=True)
class BenchmarkPlan:
    """The predeclared benchmark for one regime."""

    regime: str
    seeds: tuple[int, ...]
    arms: tuple[ArmSpec, ...]
    budget: TrainingBudget
    regime_plan: RegimePlan
    traces: Mapping[int, ReplayTrace]
    runs: tuple[PlannedRun, ...]
    cells: tuple[PlannedCell, ...]
    contrasts: tuple[PlannedContrast, ...]
    sensitivity_runs: tuple[PlannedRun, ...]
    launch_env: tuple[str, ...]
    olmo: Mapping[int, ref.OlmoPr21Resolution] = field(repr=False, compare=False)

    @property
    def preliminary(self) -> bool:
        """True below three seeds: one seed carries no across-seed uncertainty."""
        return len(self.seeds) < len(SEEDS)

    def run(self, identifier: str) -> PlannedRun:
        """Return the planned run (scored or sensitivity) with this ID."""
        for planned in (*self.runs, *self.sensitivity_runs):
            if planned.run_id == identifier:
                return planned
        raise BenchmarkPlanError(f"run {identifier!r} is not in the plan")

    def manifest(self) -> dict[str, Any]:
        """Return the deterministic public manifest, gated for publication."""
        record: dict[str, Any] = {
            "schema": PLAN_SCHEMA,
            "selector": ref.PR21_THREE_ARM,
            "reference_commit": PR21_REFERENCE_COMMIT,
            "regime": self.regime,
            "main_regime": self.regime == MAIN_REGIME,
            "seeds": list(self.seeds),
            "preliminary": self.preliminary,
            "seed_note": (
                "seed 42 replicates the reference; 43 and 44 are matched repeats with frozen "
                "split membership and one replay trace per seed; scores use the fixed final step"
            ),
            "arms": [arm.record() for arm in self.arms],
            "sensitivity": [run.record() for run in self.sensitivity_runs],
            "tasks": list(SCIENTIFIC_TASKS),
            "member_tasks": list(self.regime_plan.member_tasks),
            "task_routes": {
                task: list(TASK_ROUTES[task]) for task in self.regime_plan.member_tasks
            },
            "unscored_routes": list(UNSCORED_ROUTES),
            "budget": self.budget.record(),
            "regime_plan": self.regime_plan.record(),
            "traces": {str(seed): trace.record() for seed, trace in sorted(self.traces.items())},
            "runs": [run.record() for run in self.runs],
            "cells": [_cell_record(cell) for cell in self.cells],
            "contrasts": [_contrast_record(item) for item in self.contrasts],
            "counts": {
                "runs": len(self.runs),
                "cells": len(self.cells),
                "contrasts": len(self.contrasts),
                "cells_per_seed": len(self.cells) // max(len(self.seeds), 1),
            },
            "launch_env": list(self.launch_env),
            "tranches": _tranches(self),
            "compute_estimate": _compute_estimate(self),
        }
        ref.check_publishable(record)
        return record

    def manifest_json(self) -> str:
        """Return the canonical manifest JSON."""
        return canonical_json(self.manifest())

    def manifest_sha256(self) -> str:
        """Return the sha256 of the canonical manifest JSON."""
        return hashlib.sha256(self.manifest_json().encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """Serialize sorted, compact, ASCII-only JSON with no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _cell_record(cell: PlannedCell) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "run_id": cell.run_id,
        "regime": cell.regime,
        "arm": cell.arm,
        "seed": cell.seed,
        "task": cell.task,
        "routes": list(cell.routes),
    }


def _contrast_record(item: PlannedContrast) -> dict[str, Any]:
    return {
        "contrast_id": item.contrast_id,
        "regime": item.regime,
        "seed": item.seed,
        "task": item.task,
        "arm": item.arm,
        "candidate_cell": item.candidate_cell,
        "reference_cell": item.reference_cell,
    }


def _tranches(plan: BenchmarkPlan) -> list[dict[str, Any]]:
    first = [run.run_id for run in plan.runs if run.seed == min(plan.seeds)]
    rest = [run.run_id for run in plan.runs if run.seed != min(plan.seeds)]
    tranches: list[dict[str, Any]] = [
        {
            "id": "S",
            "kind": "engineering smoke",
            "runs": [
                run_id(plan.regime, arm.name, min(plan.seeds)) + "__smoke" for arm in plan.arms
            ],
            "training": dict(SMOKE_TRAINING),
            "eval_steps": list(SMOKE_EVAL_STEPS),
        },
        {"id": "1", "kind": "benchmark", "runs": first},
    ]
    if rest:
        tranches.append({"id": "2", "kind": "benchmark", "runs": rest})
    tranches.append({"id": "E", "kind": "evaluation and report", "runs": []})
    for tranche in tranches:
        tranche["approval"] = "each tranche needs its own explicit approval"
    return tranches


def _compute_estimate(plan: BenchmarkPlan) -> dict[str, Any]:
    hours, minutes, seconds = (int(part) for part in plan.budget.walltime.split(":"))
    walltime_h = hours + minutes / 60 + seconds / 3600
    return {
        "kind": "requested-walltime bound, not a measurement",
        "nodes_per_run": 1,
        "walltime_hours": walltime_h,
        "primary_runs_node_hours": walltime_h * len(plan.runs),
        "rule": "measured cost comes from the allocation ledger, never from this bound",
    }


Resolver = Callable[..., ref.OlmoPr21Resolution]
Composer = Callable[[Sequence[str]], dict[str, Any]]


def compose_config(overrides: Sequence[str]) -> dict[str, Any]:
    """Compose the run config (interpolations unresolved) without starting an app.

    Raises:
        BenchmarkPlanError: Hydra is already initialized, or composition fails.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    if GlobalHydra.instance().is_initialized():
        raise BenchmarkPlanError("Hydra is already initialized; build the plan before the app")
    try:
        with initialize_config_dir(
            version_base="1.2", config_dir=str(ref.REPO_ROOT / ref.CONF_DIR)
        ):
            cfg = compose(config_name="config", overrides=list(overrides))
    except Exception as exc:
        raise BenchmarkPlanError(f"Hydra composition failed: {_first_line(exc)}") from exc
    container = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(container, dict):
        raise BenchmarkPlanError("Hydra composition did not produce a mapping")
    return {str(key): value for key, value in container.items()}


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0] if text else type(exc).__name__


def check_arm_overrides(arm: str, overrides: Sequence[str]) -> tuple[str, ...]:
    """Admit per-arm overrides that cannot tune an arm.

    Only plain ``wandb.*`` settings and ``hydra.run.dir`` may differ between
    arms; anything touching training, data, the seed, the backend or a policy
    would be arm-specific tuning.

    Raises:
        BenchmarkPlanError: an override is not plain run plumbing.
    """
    if isinstance(overrides, str):
        raise BenchmarkPlanError("arm overrides must be a sequence of strings")
    admitted = []
    for text in overrides:
        match = _PLAIN_OVERRIDE.fullmatch(text) if isinstance(text, str) else None
        if match is None or "${" in match["value"]:
            raise BenchmarkPlanError(
                f"arm {arm!r} override {text!r} must be a plain key=value with no group, "
                "prefix or interpolation"
            )
        key = match["key"]
        if not (key.startswith("wandb.") or key == "hydra.run.dir"):
            raise BenchmarkPlanError(
                f"arm {arm!r} override {text!r} would tune one arm; only wandb.* and "
                "hydra.run.dir may differ between arms"
            )
        admitted.append(text)
    return tuple(admitted)


def _public_override(text: str) -> str:
    key, _, value = text.partition("=")
    if "/" in value or value.startswith("~"):
        return f"{key}={ref.PRIVATE_PATH}"
    return text


def diffusion_cli(
    arm: ArmSpec, launcher_cli: Sequence[str], extras: Sequence[str] = ()
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return a diffusion arm's CLI and the catalog overrides it cannot carry.

    The arm reuses the reference launch (data, training budget, seed) and swaps
    only the model preset, backend and objective policy. The catalog's
    ``model.decoder_configs.*`` overrides address PR #21 decoders the diffusion
    presets do not have; they are returned as unmatched instead of dropped
    silently.
    """
    kept: list[str] = []
    unmatched: list[str] = []
    for item in launcher_cli:
        key = item.split("=", 1)[0]
        if key in _DROPPED_FOR_DIFFUSION:
            continue
        if key.startswith("model.decoder_configs."):
            unmatched.append(item)
            continue
        kept.append(item)
    labels = (f"exp.id={arm.name}",)
    cli = (
        *kept,
        f"model={arm.model_preset}",
        f"model.backend={arm.backend}",
        *arm.policy_overrides,
        *labels,
        *extras,
    )
    return cli, tuple(unmatched)


def build_plan(
    regime: str = MAIN_REGIME,
    seeds: Sequence[int] = SEEDS,
    *,
    arm_overrides: Mapping[str, Sequence[str]] | None = None,
    resolver: Resolver | None = None,
    composer: Composer | None = None,
    catalog_path: str | os.PathLike[str] | None = None,
    mixture_path: str | os.PathLike[str] | None = None,
) -> BenchmarkPlan:
    """Build the predeclared plan for one regime.

    The OLMo arm is resolved per seed through ``resolve_olmo_pr21_ar``; each
    diffusion arm reuses that launch with its own preset, backend and policy.
    Composed training, data and seed settings must be identical across arms.
    A diffusion run that the production entry point cannot execute yet is
    planned as BLOCKED with its reasons, never dropped.

    Raises:
        BenchmarkPlanError: a seed, regime, override, budget, route or arm
            differs from the predeclared benchmark.
    """
    seed_tuple = _check_seeds(seeds)
    overrides = {
        arm: check_arm_overrides(arm, items) for arm, items in (arm_overrides or {}).items()
    }
    unknown = set(overrides) - set(ARMS) - {SENSITIVITY_SPEC.name}
    if unknown:
        raise BenchmarkPlanError(f"overrides name unknown arms {sorted(unknown)}")
    _check_arms()
    _check_routes()
    resolve = resolver if resolver is not None else ref.resolve_olmo_pr21_ar
    compose_fn = composer if composer is not None else compose_config
    mixture = load_mixture(mixture_path)
    regime_info = regime_plan(regime, mixture)
    olmo: dict[int, ref.OlmoPr21Resolution] = {}
    for seed in seed_tuple:
        try:
            olmo[seed] = resolve(
                preset=regime, seed=seed, extra_overrides=overrides.get(REFERENCE_ARM, ())
            )
        except ref.OlmoPr21PinError as exc:
            raise BenchmarkPlanError(f"OLMo seed {seed}: {exc}") from exc
    for seed, resolution in olmo.items():
        data = json.loads(resolution.composed_config_json)["data"]
        if data.get("mixture_preset") != regime or data.get("mixture_config") != ref.MIXTURE_PATH:
            raise BenchmarkPlanError(
                f"OLMo seed {seed} trains on mixture {data.get('mixture_config')!r} preset "
                f"{data.get('mixture_preset')!r}, not the plan's {ref.MIXTURE_PATH!r} {regime!r}"
            )
    catalog = catalog_budget(catalog_path)
    budget = check_budget(olmo, catalog=catalog)
    traces = {seed: replay_trace(regime_info, seed, budget) for seed in seed_tuple}
    for seed, trace in traces.items():
        if set(trace.task_counts) - set(UNSCORED_ROUTES) != set(regime_info.member_tasks):
            raise BenchmarkPlanError(f"seed {seed}'s trace never draws some member task")

    runs: list[PlannedRun] = []
    sensitivity: list[PlannedRun] = []
    for seed in seed_tuple:
        resolution = olmo[seed]
        public = resolution.public_record()
        runs.append(_olmo_run(regime_info, resolution, public, traces[seed]))
        reference_config = json.loads(resolution.composed_config_json)
        for arm in ARM_SPECS[1:]:
            runs.append(
                _diffusion_run(
                    arm,
                    regime_info,
                    resolution,
                    public,
                    reference_config,
                    traces[seed],
                    overrides.get(arm.name, ()),
                    compose_fn,
                )
            )
        if regime == MAIN_REGIME and seed == ref.REFERENCE_SEED:
            sensitivity.append(
                _diffusion_run(
                    SENSITIVITY_SPEC,
                    regime_info,
                    resolution,
                    public,
                    reference_config,
                    traces[seed],
                    overrides.get(SENSITIVITY_SPEC.name, ()),
                    compose_fn,
                )
            )
    ordered = sorted(runs, key=lambda item: (ARMS.index(item.arm), item.seed))
    cells = tuple(
        PlannedCell(
            cell_id=cell_id(regime, run.arm, run.seed, task),
            run_id=run.run_id,
            regime=regime,
            arm=run.arm,
            seed=run.seed,
            task=task,
            routes=TASK_ROUTES[task],
        )
        for run in ordered
        for task in regime_info.member_tasks
    )
    contrasts = tuple(
        PlannedContrast(
            contrast_id=contrast_id(regime, cell.arm, cell.seed, cell.task),
            regime=regime,
            seed=cell.seed,
            task=cell.task,
            arm=cell.arm,
            candidate_cell=cell.cell_id,
            reference_cell=cell_id(regime, REFERENCE_ARM, cell.seed, cell.task),
        )
        for cell in cells
        if cell.arm != REFERENCE_ARM
    )
    launch_env = sorted(
        {name for item in olmo[seed_tuple[0]].launcher_cli for name in _ENV_NAME.findall(item)}
    )
    plan = BenchmarkPlan(
        regime=regime,
        seeds=seed_tuple,
        arms=ARM_SPECS,
        budget=budget,
        regime_plan=regime_info,
        traces=MappingProxyType(traces),
        runs=tuple(ordered),
        cells=cells,
        contrasts=contrasts,
        sensitivity_runs=tuple(sensitivity),
        launch_env=tuple(launch_env),
        olmo=MappingProxyType(olmo),
    )
    plan.manifest()
    return plan


def _check_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    if isinstance(seeds, (str, bytes)):
        raise BenchmarkPlanError("seeds must be a sequence of integers")
    seed_tuple = tuple(seeds)
    if not seed_tuple:
        raise BenchmarkPlanError("the plan needs at least one seed")
    if any(type(seed) is not int or seed not in SEEDS for seed in seed_tuple):
        raise BenchmarkPlanError(f"seeds must come from {SEEDS}, got {seed_tuple}")
    if len(set(seed_tuple)) != len(seed_tuple):
        raise BenchmarkPlanError(f"seeds repeat: {seed_tuple}")
    return tuple(sorted(seed_tuple))


def _check_arms() -> None:
    pinned = {arm.name: arm for arm in ref.PR21_ARMS}
    if tuple(pinned) != ARMS:
        raise BenchmarkPlanError(f"the reference arms are {tuple(pinned)}, the plan's {ARMS}")
    for spec in ARM_SPECS:
        arm = pinned[spec.name]
        actual = (arm.backend, arm.objective, arm.generation, tuple(arm.required_capabilities))
        wanted = (spec.backend, spec.objective, spec.generation, spec.required_capabilities)
        if actual != wanted:
            raise BenchmarkPlanError(
                f"arm {spec.name!r} is {actual} in the reference, {wanted} here"
            )
    if ref.SENSITIVITY_RUNS != ((NEMOTRON_ARM, SENSITIVITY_POLICY),):
        raise BenchmarkPlanError(f"the reference sensitivity runs are {ref.SENSITIVITY_RUNS}")
    if tuple(ref.PR21_TASKS) != SCIENTIFIC_TASKS or ref.TEXT_REPLAY_ROUTE != UNSCORED_ROUTES[0]:
        raise BenchmarkPlanError("the reference tasks differ from the plan's")
    if tuple(ref.PR21_SEEDS) != SEEDS or tuple(ref.PR21_PRESETS) != REGIMES:
        raise BenchmarkPlanError("the reference seeds or presets differ from the plan's")


def _check_routes() -> None:
    routes = task_decoder_routes()
    wanted = {task: TASK_ROUTES[task] for task in (*SCIENTIFIC_TASKS, *UNSCORED_ROUTES)}
    if routes != wanted:
        raise BenchmarkPlanError(f"TASK_DECODER_ROUTES is {routes}, the plan expects {wanted}")


def _olmo_run(
    regime: RegimePlan,
    resolution: ref.OlmoPr21Resolution,
    public: Mapping[str, Any],
    trace: ReplayTrace,
) -> PlannedRun:
    return PlannedRun(
        run_id=run_id(regime.regime, REFERENCE_ARM, resolution.seed),
        regime=regime.regime,
        arm=REFERENCE_ARM,
        seed=resolution.seed,
        role="reference",
        status=PLANNED,
        reasons=(
            "admission required before launch: admit_olmo_pr21_ar hashes the snapshot and "
            "binds every backbone load to it",
        ),
        tasks=regime.member_tasks,
        public_cli=tuple(public["hydra_cli"]),
        composed_config_sha256=resolution.composed_config_sha256,
        trace_sha256=trace.sha256,
        private_cli=tuple(resolution.hydra_cli),
    )


def _diffusion_run(
    arm: ArmSpec,
    regime: RegimePlan,
    resolution: ref.OlmoPr21Resolution,
    public: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    trace: ReplayTrace,
    extras: Sequence[str],
    compose_fn: Composer,
) -> PlannedRun:
    cli, unmatched = diffusion_cli(arm, resolution.launcher_cli, extras)
    public_cli, public_unmatched = diffusion_cli(
        arm, public["launcher_cli"], tuple(_public_override(item) for item in extras)
    )
    reasons: list[str] = []
    refusal = training_entry_refusal(arm.backend)
    if refusal:
        reasons.append(refusal)
    if unmatched:
        try:
            compose_fn((*cli, *unmatched))
        except BenchmarkPlanError as exc:
            keys = sorted({item.split("=", 1)[0] for item in unmatched})
            reasons.append(
                f"BLOCKED: preset {arm.model_preset!r} has no PR #21 decoders; the catalog "
                f"overrides {keys} do not compose ({exc})"
            )
    config = compose_fn(cli)
    for node in ("training", "data", "system"):
        if config.get(node) != reference_config.get(node):
            raise BenchmarkPlanError(
                f"arm {arm.name!r} seed {resolution.seed}: the composed {node} settings differ "
                "from the reference arm (arm-specific tuning is not allowed)"
            )
    model = config.get("model", {})
    reference_model = reference_config["model"]
    for key in ("modalities", "output_decoders"):
        if model.get(key) != reference_model.get(key):
            reasons.append(
                f"BLOCKED: preset {arm.model_preset!r} has model.{key}={model.get(key)!r}; "
                f"the PR #21 tasks need {reference_model.get(key)!r}"
            )
    return PlannedRun(
        run_id=run_id(regime.regime, arm.name, resolution.seed),
        regime=regime.regime,
        arm=arm.name,
        seed=resolution.seed,
        role=arm.role,
        status=BLOCKED if reasons else PLANNED,
        reasons=tuple(reasons),
        tasks=regime.member_tasks if arm.role != "sensitivity" else (),
        public_cli=public_cli,
        composed_config_sha256=hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest(),
        trace_sha256=trace.sha256,
        unmatched_overrides=public_unmatched,
        private_cli=cli,
    )


def smoke_cli(cli: Sequence[str]) -> tuple[str, ...]:
    """Return the engineering-smoke CLI: 20 steps, evaluated at steps 10 and 20.

    Only ``max_steps``, ``eval_every_n_steps`` and ``save_every_n_steps``
    change; the frozen flags and everything else stay as in the benchmark
    run. The catalog's own smoke variant drops the freeze flags, so it is not
    used. A smoke run is an engineering check and never fills a cell.

    Raises:
        BenchmarkPlanError: a smoke key is missing or repeated in the CLI.
    """
    result = list(cli)
    for key, value in SMOKE_TRAINING.items():
        name = f"training.{key}="
        positions = [index for index, item in enumerate(result) if item.startswith(name)]
        if len(positions) != 1:
            raise BenchmarkPlanError(f"the CLI must set {name[:-1]} exactly once")
        result[positions[0]] = f"{name}{value}"
    return tuple(result)


# --- binding the executable OLMo admission (review carry-over) -----------------

LoadKwargs = Callable[[Mapping[str, Any]], Mapping[str, str]]


def production_load_kwargs(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the backbone ``from_pretrained`` arguments the production loader derives.

    Builds the model config exactly as ``src/train.py`` does and asks
    ``src.model._backbone_snapshot_load_kwargs`` for the bound cache and
    revision. This imports the trainer stack, so call it only on a launch path.
    """
    from omegaconf import OmegaConf

    from src.model import _backbone_snapshot_load_kwargs
    from src.train import build_model_config

    model_config = build_model_config(OmegaConf.create(dict(config)))
    return dict(_backbone_snapshot_load_kwargs(model_config, str(model_config.backend)))


def loader_snapshot(
    config: Mapping[str, Any],
    *,
    load_kwargs: LoadKwargs | None = None,
    model_id: str = ref.OLMO_CHECKPOINT_PIN.model_id,
) -> str:
    """Return the snapshot directory the production loader would read.

    Raises:
        BenchmarkPlanError: the load is unbound, or names another model.
    """
    derive = load_kwargs if load_kwargs is not None else production_load_kwargs
    try:
        kwargs = dict(derive(config))
    except (ValueError, TypeError) as exc:
        raise BenchmarkPlanError(f"the production loader refuses the binding: {exc}") from exc
    if set(kwargs) != {"revision", "cache_dir"}:
        raise BenchmarkPlanError(
            f"the production loader is not bound to a snapshot (load arguments {sorted(kwargs)})"
        )
    backbone = config.get("model", {}).get("backbone_id")
    if backbone != model_id:
        raise BenchmarkPlanError(f"the run loads backbone {backbone!r}, not {model_id!r}")
    repo_dir = "models--" + model_id.replace("/", "--")
    return os.path.normpath(
        os.path.join(kwargs["cache_dir"], repo_dir, "snapshots", kwargs["revision"])
    )


def snapshot_view_digest(record: ref.CheckpointRecord) -> str:
    """Return the digest of what a verified snapshot holds (revision and file pins)."""
    payload = {
        "revision": record.revision,
        "refs_main": record.refs_main,
        "files": {name: dict(entry) for name, entry in sorted(record.files.items())},
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunBinding:
    """An admitted OLMo run bound into its run record.

    ``public`` is gated for publication; ``private`` holds the snapshot path
    and the executable CLI and must stay with the run.
    """

    run_id: str
    public: Mapping[str, Any]
    private: Mapping[str, Any] = field(repr=False)
    snapshot_view_sha256: str
    executable_cli: tuple[str, ...] = field(repr=False)


def bind_reference_admission(
    plan: BenchmarkPlan,
    admission: ref.OlmoPr21Admission,
    *,
    load_kwargs: LoadKwargs | None = None,
    plan_sha256: str | None = None,
) -> RunBinding:
    """Bind an executable OLMo admission into the plan's run record.

    The admission must be the planned composition with the planned selector
    labels; its binding must be exactly ``+model.backbone_snapshot=<snapshot>``
    on top of the planned CLI; every pinned file, weight shards included, must
    have been hashed; and the snapshot the production loader derives from the
    executable config must be that same snapshot.

    Raises:
        BenchmarkPlanError: any of these differs.
    """
    resolution = admission.resolution
    problems: list[str] = []
    if admission.status != ref.ADMITTED_STATUS:
        problems.append(f"admission status is {admission.status!r}")
    identifier = run_id(plan.regime, REFERENCE_ARM, resolution.seed)
    planned = plan.olmo.get(resolution.seed)
    if planned is None or resolution.preset != plan.regime:
        raise BenchmarkPlanError(f"run {identifier!r} is not planned")
    if resolution.selector != REFERENCE_ARM:
        problems.append(f"selector is {resolution.selector!r}")
    if tuple(resolution.selector_overrides) != tuple(planned.selector_overrides):
        problems.append("the selector labels differ from the plan's")
    missing = [item for item in planned.selector_overrides if item not in admission.executable_cli]
    if missing:
        problems.append(f"the executable CLI lacks selector labels {missing}")
    if resolution.composed_config_sha256 != planned.composed_config_sha256:
        problems.append("the admitted composition differs from the planned one")
    if tuple(resolution.hydra_cli) != tuple(planned.hydra_cli):
        problems.append("the admitted CLI differs from the planned one")
    binding = (f"+{ref.BINDING_KEY}={admission.snapshot}",)
    if tuple(admission.binding_overrides) != binding:
        problems.append("the binding overrides are not exactly the snapshot binding")
    if tuple(admission.executable_cli) != (*resolution.hydra_cli, *binding):
        problems.append("the executable CLI is not the planned CLI plus the binding")
    checkpoint = resolution.checkpoint
    if (
        checkpoint is None
        or not checkpoint.weights_hashed
        or resolution.checkpoint_status != ref.VERIFIED_STATUS
    ):
        problems.append("the snapshot was not verified with every weight shard hashed")
    elif checkpoint.revision != ref.OLMO_CHECKPOINT_PIN.revision:
        problems.append(f"the snapshot revision is {checkpoint.revision!r}")
    if problems:
        raise BenchmarkPlanError(f"run {identifier!r} cannot be bound: " + "; ".join(problems))
    assert checkpoint is not None
    config = json.loads(admission.executable_config_json)
    view = loader_snapshot(config, load_kwargs=load_kwargs)
    if view != os.path.normpath(admission.snapshot):
        raise BenchmarkPlanError(
            f"run {identifier!r}: the production loader would read another snapshot than the "
            "admitted one"
        )
    digest = snapshot_view_digest(checkpoint)
    public: dict[str, Any] = {
        "schema": RUN_RECORD_SCHEMA,
        "run_id": identifier,
        "plan_sha256": plan_sha256,
        "arm": REFERENCE_ARM,
        "regime": plan.regime,
        "seed": resolution.seed,
        "selector_manifest": {
            "selector": resolution.selector,
            "selector_overrides": list(resolution.selector_overrides),
            "extra_overrides": [_public_override(item) for item in resolution.extra_overrides],
            "binding_key": ref.BINDING_KEY,
            "binding": ref.SNAPSHOT_PLACEHOLDER,
        },
        "checkpoint": {
            "model_id": ref.OLMO_CHECKPOINT_PIN.model_id,
            "revision": checkpoint.revision,
            "status": resolution.checkpoint_status,
            "weights_hashed": checkpoint.weights_hashed,
            "view_sha256": digest,
        },
        "loader_view": {
            "snapshot": ref.SNAPSHOT_PLACEHOLDER,
            "revision": checkpoint.revision,
            "matches_admission": True,
        },
        "composed_config_sha256": resolution.composed_config_sha256,
        "executable_config_sha256": admission.executable_config_sha256,
        "trace_sha256": plan.traces[resolution.seed].sha256,
        "admission": admission.public_record(),
    }
    ref.check_publishable(public, private_roots=(admission.snapshot,))
    private = {
        "run_id": identifier,
        "snapshot": admission.snapshot,
        "executable_cli": list(admission.executable_cli),
        "executable_config_json": admission.executable_config_json,
        "snapshot_view_sha256": digest,
    }
    return RunBinding(
        run_id=identifier,
        public=MappingProxyType(public),
        private=MappingProxyType(private),
        snapshot_view_sha256=digest,
        executable_cli=tuple(admission.executable_cli),
    )


@dataclass(frozen=True)
class RankView:
    """One rank's verified view of the bound snapshot."""

    rank: int
    world_size: int
    phase: str
    revision: str
    view_sha256: str

    def record(self) -> dict[str, Any]:
        """Return the view as public JSON data (no host or path)."""
        return {
            "schema": RANK_VIEW_SCHEMA,
            "rank": self.rank,
            "world_size": self.world_size,
            "phase": self.phase,
            "snapshot": ref.SNAPSHOT_PLACEHOLDER,
            "revision": self.revision,
            "view_sha256": self.view_sha256,
        }


RANK_PHASES: Final = ("pre", "post")


def verify_rank_view(
    config: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
    phase: str,
    pin: ref.CheckpointPin = ref.OLMO_CHECKPOINT_PIN,
    load_kwargs: LoadKwargs | None = None,
    verify: Callable[..., ref.CheckpointRecord] | None = None,
) -> RankView:
    """Re-derive this rank's loader snapshot and hash every pinned file in it.

    Raises:
        BenchmarkPlanError: the rank cannot verify the snapshot it would load.
    """
    if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
        raise BenchmarkPlanError(f"rank {rank!r} is outside world size {world_size!r}")
    if phase not in RANK_PHASES:
        raise BenchmarkPlanError(f"phase must be one of {RANK_PHASES}")
    path = loader_snapshot(config, load_kwargs=load_kwargs, model_id=pin.model_id)
    check = verify if verify is not None else ref.verify_checkpoint_snapshot
    try:
        record = check(path, pin=pin, hash_weights=True)
    except ref.OlmoPr21PinError as exc:
        raise BenchmarkPlanError(f"rank {rank}: the snapshot does not verify: {exc}") from exc
    if not record.weights_hashed or record.revision != pin.revision:
        raise BenchmarkPlanError(f"rank {rank}: the snapshot view is not fully hashed at the pin")
    return RankView(rank, world_size, phase, record.revision, snapshot_view_digest(record))


def check_rank_views(
    views: Iterable[Mapping[str, Any]],
    *,
    world_size: int,
    expected_sha256: str,
    phase: str,
) -> None:
    """Require one matching view from every rank ``0..world_size-1``.

    Raises:
        BenchmarkPlanError: a rank is missing, repeated or sees another snapshot.
    """
    problems: list[str] = []
    seen: Counter[int] = Counter()
    for view in views:
        rank = view.get("rank")
        if view.get("schema") != RANK_VIEW_SCHEMA or type(rank) is not int:
            problems.append(f"malformed rank view {dict(view)!r}")
            continue
        seen[rank] += 1
        if view.get("world_size") != world_size or view.get("phase") != phase:
            problems.append(f"rank {rank} reports world size {view.get('world_size')!r}")
        if view.get("view_sha256") != expected_sha256:
            problems.append(f"rank {rank} sees another snapshot")
        if view.get("revision") != ref.OLMO_CHECKPOINT_PIN.revision:
            problems.append(f"rank {rank} reports revision {view.get('revision')!r}")
    missing = sorted(set(range(world_size)) - set(seen))
    repeated = sorted(rank for rank, count in seen.items() if count > 1)
    extra = sorted(set(seen) - set(range(world_size)))
    if missing:
        problems.append(f"ranks {missing} reported no view")
    if repeated:
        problems.append(f"ranks {repeated} reported more than once")
    if extra:
        problems.append(f"ranks {extra} are outside the world")
    if problems:
        raise BenchmarkPlanError(f"{phase} rank views fail: " + "; ".join(problems))
