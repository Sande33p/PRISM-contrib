"""The predeclared PR #21 benchmark plan (spec "PR 16 benchmark", plan and runner).

Oracles are written out by hand from the spec (arms, seeds, tasks, budget,
mixture weights) or replayed through the production loader with fake
sources; the plan module never computes its own expected values here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest import mock

import pytest
from src.benchmark import olmo_reference as ref
from src.benchmark import plan as P

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
ARMS = ("olmo_pr21_ar", "u2_native", "nemotron_diffusion_14b")
SEEDS = (42, 43, 44)
TASKS = ("alm_core", "alm_edit", "scits_qa", "scits_forecast", "kegg_qa", "dream_expr")
MAIN = "joint_6task_tulu3"
SNAPSHOT_ENV = "PRISM_OLMO_SNAPSHOT"
REVISION = "d7cbab742d80589e714b1a2d7f838dcd21cbe143"
REPO_DIR = "models--allenai--OLMo-1B-0724-hf"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
SMALL_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")
CORE_BUCKETS = {
    "describe": 0.40,
    "property_apps": 0.40,
    "arxiv": 0.14,
    "camel": 0.04,
    "mascqa": 0.02,
}
BUCKETS = {
    "describe": 0.08,
    "csp": 0.15,
    "ood": 0.08,
    "app": 0.04,
    "atomtxt": 0.40,
    "polymorph": 0.15,
    "doping": 0.10,
}
# Spec budget: 5000 steps, batch 1, accumulation 4, lr 5e-5, connector 1e-4,
# weight decay 0.01, eval every 250, save every 500, on one 6-device node.
BUDGET = {
    "max_steps": 5000,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "learning_rate": 5e-5,
    "lr_connector": 1e-4,
    "weight_decay": 0.01,
    "eval_every_n_steps": 250,
    "save_every_n_steps": 500,
    "freeze_llm": True,
    "freeze_vit": True,
    "freeze_connector": False,
    "lora_enabled": False,
    "scheduler_type": "cosine",
    "warmup_steps": 10,
    "min_lr_ratio": 0.1,
    "data_parallel_ranks": 6,
    "walltime": "06:00:00",
}
# Site roots are assembled from pieces so this file never holds one.
SITE_ROOTS = ("/" + "flare/", "/" + "lus/", "/" + "home/", "/" + "Users/")


def _clear_hydra() -> None:
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()


@pytest.fixture(autouse=True)
def _no_leaked_hydra():
    _clear_hydra()
    yield
    _clear_hydra()


def _build(**kwargs):
    """Build offline: no snapshot from the environment and a clean Hydra."""
    _clear_hydra()
    with mock.patch.dict(os.environ):
        os.environ.pop(SNAPSHOT_ENV, None)
        return P.build_plan(**kwargs)


@pytest.fixture(scope="module")
def plan():
    return _build()


@pytest.fixture(scope="module")
def plan42():
    return _build(seeds=(42,))


# ------------------------------------------------------------------ shape


def test_the_plan_has_nine_runs_54_cells_and_36_contrasts(plan):
    runs = set(itertools.product(ARMS, SEEDS))
    cells = {(arm, seed, task) for arm, seed in runs for task in TASKS}
    contrasts = {cell for cell in cells if cell[0] != "olmo_pr21_ar"}
    assert (len(runs), len(cells), len(contrasts)) == (9, 54, 36)
    assert {(run.arm, run.seed) for run in plan.runs} == runs
    assert {(c.arm, c.seed, c.task) for c in plan.cells} == cells
    assert {(c.arm, c.seed, c.task) for c in plan.contrasts} == contrasts
    for seed in SEEDS:
        assert sum(cell.seed == seed for cell in plan.cells) == 18
    counts = plan.manifest()["counts"]
    assert counts == {"runs": 9, "cells": 54, "contrasts": 36, "cells_per_seed": 18}
    assert plan.preliminary is False


def test_the_plan_agrees_with_the_reference_three_arm_plan(plan):
    _clear_hydra()
    three = ref.resolve_pr21_three_arm()
    assert tuple((c.arm, c.seed, c.task) for c in plan.cells) == three.cells
    assert tuple((c.arm, c.seed, c.task) for c in plan.contrasts) == three.contrasts
    assert tuple((r.arm, r.seed) for r in plan.runs) == three.runs
    for seed in SEEDS:
        assert plan.olmo[seed].composed_config_sha256 == three.olmo[seed].composed_config_sha256


def test_every_scored_task_is_a_route_of_the_model():
    from src.model import UnifiedTransformer

    table = UnifiedTransformer.TASK_DECODER_ROUTES
    assert set(TASKS) <= set(table)
    assert "text_lm" in table and "text_lm" not in P.SCIENTIFIC_TASKS
    assert {task: tuple(table[task]) for task in TASKS} == {
        task: P.TASK_ROUTES[task] for task in TASKS
    }
    # The plan reads the table from source (the model imports torch); both agree.
    assert P.task_decoder_routes() == {k: tuple(v) for k, v in table.items()}


def test_cell_routes_come_from_the_model_table(plan):
    from src.model import UnifiedTransformer

    for cell in plan.cells:
        assert cell.routes == tuple(UnifiedTransformer.TASK_DECODER_ROUTES[cell.task])


def test_ids_are_stable_and_the_manifest_is_deterministic(plan):
    again = _build()
    assert again.manifest_json() == plan.manifest_json()
    assert again.manifest_sha256() == plan.manifest_sha256()
    text = plan.manifest_json()
    assert plan.manifest_sha256() == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert json.loads(text) == plan.manifest()
    assert [run.run_id for run in plan.runs] == [
        f"{MAIN}__{arm}__seed{seed}" for arm in ARMS for seed in SEEDS
    ]
    assert plan.cells[0].cell_id == "joint_6task_tulu3__olmo_pr21_ar__seed42__alm_core"
    first = plan.contrasts[0]
    assert first.contrast_id == "joint_6task_tulu3__u2_native_vs_olmo_pr21_ar__seed42__alm_core"
    assert first.reference_cell == "joint_6task_tulu3__olmo_pr21_ar__seed42__alm_core"
    assert first.candidate_cell == "joint_6task_tulu3__u2_native__seed42__alm_core"
    ids = [c.cell_id for c in plan.cells]
    assert len(set(ids)) == len(ids)


def test_the_manifest_is_publishable_and_keeps_private_clis_out(plan):
    text = plan.manifest_json()
    for root in SITE_ROOTS:
        assert root not in text
    for run in plan.runs:
        assert "private_cli" not in run.record()
        assert run.private_cli
    ref.check_publishable(plan.manifest())
    manifest = plan.manifest()
    assert manifest["reference_commit"] == "5dd4ee92452f80dd633a69b32314a0d71b30c411"
    assert manifest["selector"] == "pr21_three_arm"
    assert manifest["compute_estimate"]["primary_runs_node_hours"] == 54.0
    assert [t["id"] for t in manifest["tranches"]] == ["S", "1", "2", "E"]
    assert all("approval" in t["approval"] for t in manifest["tranches"])


# ------------------------------------------------------------------ budget


def test_the_budget_is_the_spec_budget(plan):
    budget = plan.budget
    for key, value in BUDGET.items():
        assert getattr(budget, key) == value, key
        assert type(getattr(budget, key)) is type(value), key
    assert budget.global_examples_per_update == 6 * 1 * 4 == 24
    assert budget.microbatch_draws == 5000 * 4 == 20000
    assert budget.examples_per_draw == 6
    assert dict(budget.decoder_loss_weights) == {
        "text": 1.0,
        "time_series": 1.0,
        "dna_expression": 1.0,
        "crystal": 1.0,
    }
    assert budget.sample_every == "microbatch"
    assert budget.distribution_strategy == "ddp"
    record = budget.record()
    assert record["grad_clip_norm"] == 1.0
    assert record["trainer_env"] == {"USE_NATIVE_DDP": "1"}
    assert any("min_lr_ratio 0.1 is not used" in note for note in record["notes"])


def test_the_catalog_budget_is_read_independently():
    budget = P.catalog_budget()
    for key in (
        "max_steps",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "lr_connector",
        "weight_decay",
        "eval_every_n_steps",
        "save_every_n_steps",
        "freeze_llm",
        "freeze_vit",
        "freeze_connector",
        "lora_enabled",
        "data_parallel_ranks",
        "walltime",
    ):
        assert budget[key] == BUDGET[key], key
    assert budget["seed"] == 42


def test_a_budget_that_differs_from_the_catalog_is_refused(plan):
    catalog = P.catalog_budget()
    for key, value in (("learning_rate", 1e-4), ("gradient_accumulation_steps", 8)):
        with pytest.raises(P.BenchmarkPlanError, match=f"training.{key}"):
            P.check_budget(plan.olmo, catalog={**catalog, key: value})


def test_a_catalog_with_a_malformed_rate_is_refused(tmp_path):
    text = (REPO / ref.CATALOG_PATH).read_text(encoding="utf-8")
    assert text.count("training.learning_rate: 5e-5") == 1
    bad = tmp_path / "catalog.yaml"
    bad.write_text(text.replace("training.learning_rate: 5e-5", "training.learning_rate: fast"))
    with pytest.raises(P.BenchmarkPlanError, match="learning_rate must be a number"):
        P.catalog_budget(bad)


def test_seeds_must_differ_only_in_the_seed(plan):
    config = json.loads(plan.olmo[43].composed_config_json)
    config["training"]["warmup_steps"] = 20
    drifted = dataclasses.replace(plan.olmo[43], composed_config_json=json.dumps(config))
    with pytest.raises(P.BenchmarkPlanError, match="beyond system.seed"):
        P.check_budget({42: plan.olmo[42], 43: drifted})


def test_precision_clipping_and_schedule_are_read_from_the_trainer(tmp_path):
    facts = P.trainer_facts()
    source = (REPO / P.NATIVE_TRAINER_PATH).read_text(encoding="utf-8")
    assert facts.sha256 == hashlib.sha256(source.encode("utf-8")).hexdigest()
    assert facts.autocast_dtypes == ("torch.bfloat16",)
    assert facts.clip_max_norms == (1.0,)
    assert "cosine" not in facts.named_schedulers
    for old, new, message in (
        ("dtype=torch.bfloat16", "dtype=torch.float16", "autocast dtypes"),
        (
            "clip_grad_norm_(trainable_params, 1.0)",
            "clip_grad_norm_(trainable_params, 0.5)",
            "clipping",
        ),
        ("num_warmup_steps=config.warmup_steps", "num_warmup_steps=0", "default cosine"),
    ):
        assert old in source
        changed = tmp_path / f"trainer_{len(message)}.py"
        changed.write_text(source.replace(old, new), encoding="utf-8")
        with pytest.raises(P.BenchmarkPlanError, match=message):
            P.trainer_facts(changed)


# ------------------------------------------------------------------ mixture and trace


def test_the_main_regime_mixture_is_the_spec_mixture(plan):
    regime = plan.regime_plan
    assert regime.member_tasks == TASKS
    assert regime.replay_weight == pytest.approx(0.10, abs=1e-12)
    for task in TASKS:
        assert regime.task_weights[task] == pytest.approx(0.15, abs=1e-12)
    assert dict(regime.bucket_weights) == BUCKETS
    # Hand-expanded source weights: 15% per task, ALM Core and ALM Edit split by bucket.
    bucketed = ("alm_core", "alm_edit")
    expected = {"text_lm": 0.10, **{task: 0.15 for task in TASKS if task not in bucketed}}
    expected.update({f"alm_core/{b}": 0.15 * w for b, w in CORE_BUCKETS.items()})
    expected.update({f"alm_edit/{b}": 0.15 * w for b, w in BUCKETS.items()})
    assert set(regime.source_weights) == set(expected)
    for key, value in expected.items():
        assert math.isclose(regime.source_weights[key], value, rel_tol=1e-12), key


def test_other_alm_core_buckets_are_refused():
    mixture = P.load_mixture()
    core = mixture["sources"]["alm_core"]
    assert core["buckets"] == CORE_BUCKETS
    core["buckets"] = {**CORE_BUCKETS, "describe": 0.30, "property_apps": 0.50}
    with pytest.raises(P.BenchmarkPlanError, match="ALM Core buckets"):
        P.regime_plan(MAIN, mixture)
    del core["buckets"]
    with pytest.raises(P.BenchmarkPlanError, match="ALM Core buckets"):
        P.regime_plan("single_alm_core", mixture)


def test_the_trace_is_what_the_production_loader_draws(plan):
    """Replay the joint loader itself with fake one-batch sources."""
    import yaml
    from src.data.hierarchical_mixture import resolve_hierarchical_preset
    from src.data.joint_omnimodal import HomogeneousJointLoader

    mixture = yaml.safe_load((REPO / ref.MIXTURE_PATH).read_text(encoding="utf-8"))
    weights = resolve_hierarchical_preset(mixture, MAIN, expand_buckets=True)
    for seed in SEEDS:
        loader = HomogeneousJointLoader(
            {source: [{"x": 0}] for source in weights},
            weights,
            seed=seed,
            grad_accum_steps=4,
            max_steps=5000,
            sample_every="microbatch",
        )
        drawn = [batch["_source_id"] for batch in loader]
        tasks = Counter(batch.split("/", 1)[0] for batch in drawn)
        trace = plan.traces[seed]
        assert len(drawn) == trace.draws == 20000
        assert trace.sha256 == hashlib.sha256("\n".join(drawn).encode("utf-8")).hexdigest()
        assert dict(trace.task_counts) == dict(tasks)
        assert dict(trace.source_counts) == dict(Counter(drawn))
        assert trace.expected_examples == {task: n * 6 for task, n in tasks.items()}
    assert len({plan.traces[seed].sha256 for seed in SEEDS}) == 3


def test_a_trace_from_a_naive_replay_matches():
    import random

    weights = P.regime_plan(MAIN).source_weights
    rng = random.Random(44)
    keys, values = list(weights), list(weights.values())
    draws = [rng.choices(keys, weights=values, k=1)[0] for _ in range(80)]
    assert P.replay_draws(P.regime_plan(MAIN), 44, 80) == draws


@pytest.mark.parametrize(
    ("regime", "tasks"),
    [
        ("single_alm_edit", ("alm_edit",)),
        ("pair_dna", ("kegg_qa", "dream_expr")),
        ("joint_6task_uniform", TASKS),
    ],
)
def test_secondary_regimes_score_only_their_member_tasks(regime, tasks):
    secondary = _build(regime=regime, seeds=(42,))
    assert secondary.regime_plan.member_tasks == tasks
    assert secondary.regime_plan.replay_weight == 0.0
    assert {c.task for c in secondary.cells} == set(tasks)
    assert len(secondary.cells) == 3 * len(tasks)
    assert secondary.preliminary is True
    assert secondary.sensitivity_runs == ()


def test_one_seed_is_preliminary(plan42):
    assert plan42.preliminary is True
    assert plan42.manifest()["preliminary"] is True
    assert len(plan42.runs) == 3 and len(plan42.cells) == 18 and len(plan42.contrasts) == 12
    assert [t["id"] for t in plan42.manifest()["tranches"]] == ["S", "1", "E"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seeds": (41,)}, "seeds must come from"),
        ({"seeds": (42, 42)}, "seeds repeat"),
        ({"seeds": ()}, "at least one seed"),
        ({"seeds": "42"}, "sequence of integers"),
        ({"regime": "joint_6task_tulu3_5pct"}, "not a PR #21 benchmark regime"),
    ],
)
def test_an_unplanned_seed_or_regime_is_refused(kwargs, message):
    with pytest.raises(P.BenchmarkPlanError, match=message):
        _build(**kwargs)


# ------------------------------------------------------------------ arms


@pytest.mark.parametrize(
    "override",
    [
        "training.learning_rate=1e-4",
        "system.seed=7",
        "data.mixture_preset=single_alm_edit",
        "model.backend_options.policy=nemotron_masked_alignment",
        "+wandb.extra=1",
        "wandb.name=${oc.env:HOME}",
        "hydra.job.chdir=true",
    ],
)
def test_arm_specific_tuning_is_refused(override):
    with pytest.raises(P.BenchmarkPlanError, match="u2_native"):
        _build(seeds=(42,), arm_overrides={"u2_native": [override]})


def test_overrides_for_an_unknown_arm_are_refused():
    with pytest.raises(P.BenchmarkPlanError, match="unknown arms"):
        _build(seeds=(42,), arm_overrides={"gpt": ["wandb.name=x"]})


def test_run_plumbing_may_differ_between_arms():
    plumbed = _build(
        seeds=(42,),
        arm_overrides={
            "olmo_pr21_ar": ["wandb.project=olmo-run"],
            "u2_native": ["wandb.project=u2-run", "wandb.mode=offline"],
        },
    )
    olmo, u2 = (
        plumbed.run(f"{MAIN}__olmo_pr21_ar__seed42"),
        plumbed.run(f"{MAIN}__u2_native__seed42"),
    )
    assert "wandb.project=olmo-run" in olmo.private_cli
    assert "wandb.project=u2-run" in u2.private_cli and "wandb.project=u2-run" in u2.public_cli
    assert "wandb.project=u2-run" not in olmo.private_cli
    # Plumbing changes neither the arm's status nor its shared training settings.
    reference = _build(seeds=(42,))
    assert reference.run(u2.run_id).reasons == u2.reasons
    assert plumbed.budget.record() == reference.budget.record()


def test_diffusion_runs_are_blocked_with_named_reasons(plan):
    for run in plan.runs:
        if run.arm == "olmo_pr21_ar":
            assert run.status == "PLANNED"
            continue
        assert run.status == "BLOCKED"
        text = " ".join(run.reasons)
        assert "_require_ar_training_backend" in text
        assert "model.modalities" in text and "model.output_decoders" in text
        assert "do not compose" in text
        keys = sorted(item.split("=", 1)[0] for item in run.unmatched_overrides)
        assert keys == [
            "model.decoder_configs.crystal.checkpoint_dir",
            "model.decoder_configs.crystal.ipa_c_scale",
            "model.decoder_configs.crystal.ipa_init_mode",
        ]
        for root in SITE_ROOTS:
            assert root not in json.dumps(run.record())


def test_diffusion_arms_share_the_reference_training_data_and_seed(plan42):
    reference = json.loads(plan42.olmo[42].composed_config_json)
    for arm, backend, policy in (
        ("u2_native", "u2_native", ("objective_policy", "prism_global_weighted_masked_ce_v1")),
        ("nemotron_diffusion_14b", "nemotron_diffusion", ("policy", "nemotron_joint_sft")),
    ):
        run = plan42.run(f"{MAIN}__{arm}__seed42")
        _clear_hydra()
        config = P.compose_config(run.private_cli)
        for node in ("training", "data", "system"):
            assert config[node] == reference[node], (arm, node)
        assert config["model"]["backend"] == backend
        assert config["model"]["backend_options"][policy[0]] == policy[1]
        assert config["exp"]["id"] == arm


def test_a_composition_that_tunes_a_diffusion_arm_is_refused():
    def tuned(overrides):
        config = P.compose_config(overrides)
        if config["model"].get("backend") == "u2_native":
            config["training"]["learning_rate"] = 1e-4
        return config

    with pytest.raises(P.BenchmarkPlanError, match="arm-specific tuning"):
        _build(seeds=(42,), composer=tuned)


def test_the_sensitivity_run_is_separate_and_unscored(plan):
    (run,) = plan.sensitivity_runs
    assert run.seed == 42 and run.role == "sensitivity" and run.tasks == ()
    assert "model.backend_options.policy=nemotron_masked_alignment" in run.private_cli
    assert run.run_id not in {r.run_id for r in plan.runs}
    assert all(cell.run_id != run.run_id for cell in plan.cells)
    assert plan.run(run.run_id) is run


def test_the_smoke_changes_only_steps_eval_and_save(plan42):
    cli = plan42.run(f"{MAIN}__olmo_pr21_ar__seed42").private_cli
    smoke = P.smoke_cli(cli)
    changed = {(a, b) for a, b in zip(cli, smoke, strict=True) if a != b}
    assert changed == {
        ("training.max_steps=5000", "training.max_steps=20"),
        ("training.eval_every_n_steps=250", "training.eval_every_n_steps=10"),
        ("training.save_every_n_steps=500", "training.save_every_n_steps=20"),
    }
    assert "training.freeze_llm=true" in smoke or "training.freeze_llm=True" in smoke
    with pytest.raises(P.BenchmarkPlanError, match="exactly once"):
        P.smoke_cli([item for item in cli if not item.startswith("training.max_steps=")])
    with pytest.raises(P.BenchmarkPlanError, match="exactly once"):
        P.smoke_cli([*cli, "training.max_steps=5000"])


def test_the_entry_point_refusal_is_named():
    assert P.training_entry_refusal("hf_ar") is None
    for backend in ("u2_native", "nemotron_diffusion"):
        assert "_require_ar_training_backend" in (P.training_entry_refusal(backend) or "")


def test_importing_and_building_the_plan_stays_light():
    code = (
        "import sys\n"
        "from src.benchmark import plan\n"
        "heavy = ('torch', 'transformers', 'src.model', 'src.train')\n"
        "assert not [m for m in sys.modules if m.split('.')[0] in heavy or m in heavy]\n"
        "plan.build_plan(seeds=(42,))\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] in heavy[:2] or m in heavy[2:]]\n"
        "assert not loaded, loaded\n"
        "assert not [m for m in sys.modules if m.startswith('src.backends.u2_') or 'nemotron_' in m]\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop(SNAPSHOT_ENV, None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]


# ------------------------------------------------------------------ binding (PRI-137, PRI-152)


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _fake_snapshot(root: Path, *, fill: float | None = None) -> Path:
    """Write a Hub cache snapshot with the pinned layout and tiny tables."""
    import numpy as np
    from safetensors.numpy import save_file

    snapshot = root / "hub" / REPO_DIR / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (root / "hub" / REPO_DIR / "refs").mkdir()
    (root / "hub" / REPO_DIR / "refs" / "main").write_text(REVISION, encoding="utf-8")
    config = {
        "architectures": ["OlmoForCausalLM"],
        "model_type": "olmo",
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_attention_heads": 16,
        "num_hidden_layers": 16,
        "num_key_value_heads": 16,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "vocab_size": 50304,
    }
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")
    generation = {"eos_token_id": 50279, "pad_token_id": 1}
    (snapshot / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8")
    index = {
        "metadata": {"total_size": 2 * 4 * 2048 * 4},
        "weight_map": {"model.embed_tokens.weight": SHARDS[0], "lm_head.weight": SHARDS[1]},
    }
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    for shard, name in zip(SHARDS, ("model.embed_tokens.weight", "lm_head.weight"), strict=True):
        if fill is None:
            table = np.arange(4 * 2048, dtype=np.float32).reshape(4, 2048)
        else:
            table = np.full((4, 2048), fill, dtype=np.float32)
        save_file({name: table}, str(snapshot / shard))
    return snapshot


def _arm_for(snapshot: Path):
    files = {
        name: ref.PinnedFile(
            size=(snapshot / name).stat().st_size,
            git_blob_sha1=_git_blob_sha1((snapshot / name).read_bytes()),
        )
        for name in SMALL_FILES
    }
    for shard in SHARDS:
        data = (snapshot / shard).read_bytes()
        files[shard] = ref.PinnedFile(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    pin = dataclasses.replace(ref.OLMO_CHECKPOINT_PIN, files=files)
    return dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=pin)


def _admit(**kwargs):
    _clear_hydra()
    with mock.patch.dict(os.environ):
        os.environ.pop(SNAPSHOT_ENV, None)
        return ref.admit_olmo_pr21_ar(**kwargs)


@pytest.fixture(scope="module")
def admitted(tmp_path_factory):
    snapshot = _fake_snapshot(tmp_path_factory.mktemp("bound"))
    arm = _arm_for(snapshot)
    return snapshot, arm, _admit(snapshot_dir=snapshot, pin=arm)


def test_an_admission_binds_through_the_production_loader(plan42, admitted):
    snapshot, arm, admission = admitted
    binding = P.bind_reference_admission(plan42, admission, plan_sha256=plan42.manifest_sha256())
    assert binding.run_id == f"{MAIN}__olmo_pr21_ar__seed42"
    public = dict(binding.public)
    assert public["selector_manifest"] == {
        "selector": "olmo_pr21_ar",
        "selector_overrides": ["exp=olmo_pr21_ar", "model.backend=hf_ar"],
        "extra_overrides": [],
        "binding_key": "model.backbone_snapshot",
        "binding": "<PRISM_OLMO_SNAPSHOT>",
    }
    assert public["checkpoint"]["revision"] == REVISION
    assert public["checkpoint"]["weights_hashed"] is True
    assert public["plan_sha256"] == plan42.manifest_sha256()
    assert public["trace_sha256"] == plan42.traces[42].sha256
    text = json.dumps(public, default=str)
    assert str(snapshot) not in text and str(snapshot.parents[3]) not in text
    assert binding.private["snapshot"] == str(snapshot)
    assert binding.executable_cli[-1] == f"+model.backbone_snapshot={snapshot}"
    # Every rank re-derives the loader's snapshot and hashes it to the same view.
    config = json.loads(admission.executable_config_json)
    views = [
        P.verify_rank_view(config, rank=r, world_size=6, phase="pre", pin=arm.checkpoint).record()
        for r in range(6)
    ]
    P.check_rank_views(
        views, world_size=6, expected_sha256=binding.snapshot_view_sha256, phase="pre"
    )
    assert all(view["snapshot"] == "<PRISM_OLMO_SNAPSHOT>" for view in views)


def test_a_loader_that_reads_another_snapshot_is_refused(plan42, admitted, tmp_path):
    _, _, admission = admitted
    elsewhere = str(tmp_path / "other-cache")
    for kwargs, message in (
        ({"revision": REVISION, "cache_dir": elsewhere}, "another snapshot"),
        ({}, "not bound to a snapshot"),
    ):
        with pytest.raises(P.BenchmarkPlanError, match=message):
            P.bind_reference_admission(plan42, admission, load_kwargs=lambda _c, kw=kwargs: kw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda a: {"status": "planned"}, "admission status"),
        (
            lambda a: {
                "executable_cli": tuple(x for x in a.executable_cli if x != "exp=olmo_pr21_ar")
            },
            "lacks selector labels",
        ),
        (
            lambda a: {"binding_overrides": (*a.binding_overrides, "+model.x=1")},
            "binding overrides",
        ),
        (
            lambda a: {
                "resolution": dataclasses.replace(
                    a.resolution,
                    checkpoint=dataclasses.replace(a.resolution.checkpoint, weights_hashed=False),
                )
            },
            "every weight shard hashed",
        ),
        (
            lambda a: {
                "resolution": dataclasses.replace(a.resolution, composed_config_sha256="0" * 64)
            },
            "composition differs",
        ),
    ],
)
def test_an_admission_that_differs_from_the_plan_is_refused(plan42, admitted, change, message):
    _, _, admission = admitted
    changed = dataclasses.replace(admission, **change(admission))
    with pytest.raises(P.BenchmarkPlanError, match=message):
        P.bind_reference_admission(plan42, changed)


def test_an_admission_for_an_unplanned_run_is_refused(admitted):
    _, _, admission = admitted
    other = _build(seeds=(43,))
    with pytest.raises(P.BenchmarkPlanError, match="is not planned"):
        P.bind_reference_admission(other, admission)


def test_rank_views_must_cover_every_rank_with_one_view(plan42, admitted, tmp_path):
    _, arm, admission = admitted
    config = json.loads(admission.executable_config_json)
    good = [
        P.verify_rank_view(config, rank=r, world_size=3, phase="post", pin=arm.checkpoint).record()
        for r in range(3)
    ]
    expected = good[0]["view_sha256"]
    P.check_rank_views(good, world_size=3, expected_sha256=expected, phase="post")
    other = _fake_snapshot(tmp_path, fill=1.0)
    other_arm = _arm_for(other)
    other_view = P.verify_rank_view(
        config,
        rank=2,
        world_size=3,
        phase="post",
        pin=other_arm.checkpoint,
        load_kwargs=lambda _c: {"revision": REVISION, "cache_dir": str(tmp_path / "hub")},
    ).record()
    assert other_view["view_sha256"] != expected
    for views, message in (
        (good[:2], r"ranks \[2\] reported no view"),
        ([*good, good[0]], r"ranks \[0\] reported more than once"),
        ([*good[:2], other_view], "rank 2 sees another snapshot"),
        ([*good[:2], {**good[2], "world_size": 4}], "world size"),
        ([*good[:2], {**good[2], "phase": "pre"}], "world size"),
    ):
        with pytest.raises(P.BenchmarkPlanError, match=message):
            P.check_rank_views(views, world_size=3, expected_sha256=expected, phase="post")
    with pytest.raises(P.BenchmarkPlanError, match="outside world size"):
        P.verify_rank_view(config, rank=3, world_size=3, phase="post", pin=arm.checkpoint)


def test_a_rank_whose_snapshot_changed_fails_closed(admitted, tmp_path):
    _, arm, admission = admitted
    copy = _fake_snapshot(tmp_path)
    shard = copy / SHARDS[0]
    data = bytearray(shard.read_bytes())
    data[8 + int.from_bytes(data[:8], "little")] ^= 0xFF
    shard.write_bytes(bytes(data))
    config = json.loads(admission.executable_config_json)
    with pytest.raises(P.BenchmarkPlanError, match="does not verify"):
        P.verify_rank_view(
            config,
            rank=0,
            world_size=1,
            phase="pre",
            pin=arm.checkpoint,
            load_kwargs=lambda _c: {"revision": REVISION, "cache_dir": str(tmp_path / "hub")},
        )
