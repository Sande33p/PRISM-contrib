"""Tests for the pinned PR #21 OLMo autoregressive arm (selector ``olmo_pr21_ar``).

Covers the pinned catalog and checkpoint, the reference dry run, the row freeze
masks and the offline AR-path probes. Expected values are written out by hand
from the spec, the tokenizer README and the Hub metadata of the pinned revision,
or recomputed here with independent tools (``hashlib``, ``git hash-object``, the
``safetensors`` library, Hydra itself, a float64 reference loop). None is read
back from ``src.benchmark.olmo_reference``.

The matched six-route probes need the pinned checkpoint and real assets; the
reference runner raises BLOCKED for those outputs, and the tests below check that
it never synthesizes them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from itertools import product
from pathlib import Path
from unittest import mock

import pytest
import yaml
from src.backends import describe_backend, resolve_backend
from src.benchmark import olmo_reference as ref

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
CONF = REPO / "src" / "conf"
PROBE = REPO / "tests" / "olmo_pr21_freeze_probe.py"
LAUNCHER = "applications/omnimodal/launch_part1.py"
CATALOG = "experiments/omnimodal_part1.yaml"
REPORT_MODULE = "src.benchmark.olmo_reference"
SNAPSHOT_ENV = "PRISM_OLMO_SNAPSHOT"
BASELINE_ENV = "PRISM_OLMO_BASELINE_DIR"

SELECTOR = "olmo_pr21_ar"
THREE_ARM_SELECTOR = "pr21_three_arm"
MODEL_ID = "allenai/OLMo-1B-0724-hf"
REVISION = "d7cbab742d80589e714b1a2d7f838dcd21cbe143"
TOKENIZER_DIR = "tokenizers/prism-olmo-1b-omnimodal"
EXPERIMENT = "PRISM-OMNIMODAL-1B"
VARIANT = "PRISM-OMNIMODAL-1B-FROZEN"
MODEL_PRESET = "prism_olmo_1b_omnimodal"
PRESET = "joint_6task_tulu3"
MIXTURE = "src/conf/data/omnimodal_part1.yaml"
WIDTH = 2048
SELECTOR_OVERRIDES = ("exp=olmo_pr21_ar", "model.backend=hf_ar")
AR_CAPABILITIES = {"causal_forward", "autoregressive_generate"}

# tokenizers/prism-olmo-1b-omnimodal/README.md
VOCAB_SIZE = 50308
VOCAB_SHA256 = "5cda663263a6ce1a07828ca34633b33b972722ffe3739336b0dbad4f1aaf270d"
TOKENIZER_FILES = {
    "tokenizer.json": "3557b87c25173714d4422a0d738831656e98430d25d923f8aa1b419957e86c98",
    "tokenizer_config.json": "a26f0440a3ceccb4b52543d5bf49c743f7cfa56129cb7dbada52cd7559f1cb79",
    "special_tokens_map.json": "185bca266ad2ac8d6353782004bee2270066cb789a328e63034281c4d58e4fc7",
}
# The README's table, plus the IDs the omnimodal tokenizer keeps from the
# interleaved one (padding, end of text, time-series and DNA markers).
PINNED_TOKEN_IDS = {
    "<|padding|>": 1,
    "<|endoftext|>": 50279,
    "<ts>": 50280,
    "<ts/>": 50281,
    "<dna_ref_start>": 50292,
    "<dna_ref_end>": 50293,
    "<dna_var_start>": 50294,
    "<dna_var_end>": 50295,
    "<crystal_start>": 50296,
    "<crystal_end>": 50297,
    "[atoms_0]": 50298,
    "[atoms_1]": 50299,
    "[atoms_2]": 50300,
    "[atoms_3]": 50301,
    "[atoms_4]": 50302,
    "[atoms_5]": 50303,
    "[atoms_6]": 50304,
    "[atoms_7]": 50305,
    "<|im_start|>": 50306,
    "<|im_end|>": 50307,
}
# src/conf/model/prism_olmo_1b_omnimodal.yaml, in its order.
TRAINABLE_TOKENS = (
    "<crystal_start>",
    "<crystal_end>",
    "[atoms_0]",
    "[atoms_1]",
    "[atoms_2]",
    "[atoms_3]",
    "[atoms_4]",
    "[atoms_5]",
    "[atoms_6]",
    "[atoms_7]",
    "<|im_start|>",
    "<|im_end|>",
    "<dna_ref_start>",
    "<dna_ref_end>",
    "<dna_var_start>",
    "<dna_var_end>",
)
TRAINABLE_TOKEN_IDS = (
    50296,
    50297,
    50298,
    50299,
    50300,
    50301,
    50302,
    50303,
    50304,
    50305,
    50306,
    50307,
    50292,
    50293,
    50294,
    50295,
)
# Spec, PR 16 budget, and the FROZEN variant of the reviewed catalog.
TRAINING = {
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_steps": 5000,
    "learning_rate": 5e-05,
    "lr_connector": 1e-04,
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
}
# The reviewed launcher's overrides for the FROZEN variant, except the seven
# site-specific roots below, whose defaults are site paths and are not written here.
LAUNCHER_ITEMS = (
    "data.mixture_config=src/conf/data/omnimodal_part1.yaml",
    "data.mixture_preset=joint_6task_tulu3",
    "model=prism_olmo_1b_omnimodal",
    "model.backbone_id=allenai/OLMo-1B-0724-hf",
    "model.backbone_revision=d7cbab742d80589e714b1a2d7f838dcd21cbe143",
    "model.decoder_configs.crystal.ipa_c_scale=0.001",
    "model.decoder_configs.crystal.ipa_init_mode=C",
    "model.freeze_backbone=true",
    "model.freeze_encoders=true",
    "system.seed=42",
    "training.batch_size=1",
    "training.device=xpu",
    "training.eval_every_n_steps=250",
    "training.freeze_connector=false",
    "training.freeze_llm=true",
    "training.freeze_vit=true",
    "training.gradient_accumulation_steps=4",
    "training.learning_rate=5e-5",
    "training.lora_enabled=false",
    "training.lr_connector=1e-4",
    "training.max_steps=5000",
    "training.save_every_n_steps=500",
    "training.verbosity=INFO",
    "training.weight_decay=0.01",
)
SITE_ROOT_ITEMS = {
    "data.alm_orb_cache": "PRISM_ALM_ORB_CACHE",
    "data.alm_root": "PRISM_ALM_ROOT",
    "data.dream_root": "PRISM_DREAM_ROOT",
    "data.kegg_root": "PRISM_KEGG_ROOT",
    "data.scits_root": "PRISM_SCITS_ROOT",
    "data.tulu3_root": "PRISM_TULU3_ROOT",
    "model.decoder_configs.crystal.checkpoint_dir": "PRISM_CSP_DIR",
}
DRY_RUN_HEADER = "variant=PRISM-OMNIMODAL-1B-FROZEN preset=joint_6task_tulu3 preflight_ok=True"
SOURCE_FILES = (
    "applications/omnimodal/launch_part1.py",
    "tools/_launch_common.py",
    "experiments/omnimodal_part1.yaml",
    "src/conf/config.yaml",
    "src/conf/model/prism_olmo_1b_omnimodal.yaml",
    "src/conf/training/zone_a.yaml",
    "src/conf/exp/olmo_pr21_ar.yaml",
    "src/conf/data/omnimodal_part1.yaml",
    "src/data/chatml.py",
    "src/data/hierarchical_mixture.py",
    "src/training/freeze_policy.py",
    "src/training/trainer_zone_a.py",
    "src/decoders/lm_head.py",
    "src/model.py",
)
# Spec, PR 16: arms, tasks and seeds of the benchmark.
ARMS = ("olmo_pr21_ar", "u2_native", "nemotron_diffusion_14b")
TASKS = ("alm_core", "alm_edit", "scits_qa", "scits_forecast", "kegg_qa", "dream_expr")
SEEDS = (42, 43, 44)
PRESETS = (
    "joint_6task_tulu3",
    "joint_6task_uniform",
    "single_alm_core",
    "single_alm_edit",
    "single_scits_qa",
    "single_scits_forecast",
    "single_kegg_qa",
    "single_dream_expr",
    "pair_crystal",
    "pair_time_series",
    "pair_dna",
)
REFERENCE_OUTPUTS = (
    "launcher_dry_run",
    "resolved_config",
    "tokenizer_and_template",
    "example_trace",
    "trainable_rows",
    "learning_rates",
    "token_masks",
    "shifted_ce",
    "structured_losses",
    "representative_predictions",
    "gradients",
    "first_update",
)
OFFLINE_OUTPUTS = {
    "launcher_dry_run",
    "resolved_config",
    "tokenizer_and_template",
    "trainable_rows",
    "learning_rates",
}

# Probe boundary. The probe swaps the checkpoint for a tiny seeded OLMo model
# 16 wide (see tests/olmo_pr21_freeze_probe.py). The crystal decoder needs the
# MatterGen checkpoint from PRISM_CSP_DIR, which is not available offline, and
# the time-series decoder's identity bridge must match the backbone width, which
# the real arm pins to 2048.
TINY_WIDTH = 16
TINY_LAYERS = 2
TINY_INTERMEDIATE = 32
PROBE_BOUNDARY = (
    "model.output_decoders=[text,time_series,dna_expression]",
    f"model.decoder_configs.time_series.bridge.output_dim={TINY_WIDTH}",
)
INPUT_TABLE = "backbone.model.embed_tokens.weight"
OUTPUT_TABLE = "backbone.lm_head.weight"
TEXT_CONVERSATION_TEXT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nName a noble gas.<|im_end|>\n"
    "<|im_start|>assistant\nArgon is a noble gas.<|im_end|>\n"
)
TEXT_PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nName a noble gas.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
TEXT_SUPERVISED = "Argon is a noble gas.<|im_end|>"


# --------------------------------------------------------------------------- helpers


def _clear_hydra() -> None:
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()


@pytest.fixture(autouse=True)
def _no_leaked_hydra():
    _clear_hydra()
    yield
    _clear_hydra()


def _resolve(**kwargs):
    """Resolve offline: no snapshot from the environment and a clean Hydra."""
    _clear_hydra()
    with mock.patch.dict(os.environ):
        os.environ.pop(SNAPSHOT_ENV, None)
        return ref.resolve_olmo_pr21_ar(**kwargs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _offline_env(scratch: Path) -> dict[str, str]:
    """Child environment: offline, CPU only, and an empty Hugging Face cache."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "HUGGINGFACE_", "TRANSFORMERS_"))
        and key not in {SNAPSHOT_ENV, "SHARED_HF_HOME"}
    }
    hf_home = scratch / "hf_home"
    (hf_home / "hub").mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HOME": str(hf_home),
            "HF_HUB_CACHE": str(hf_home / "hub"),
            "WANDB_MODE": "disabled",
            "ACCELERATE_USE_CPU": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def _run(cmd: list[str], *, cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=_offline_env(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_dry_run(stdout: str) -> tuple[str, list[str]]:
    lines = stdout.splitlines()
    assert lines, "the launcher printed nothing"
    items = lines[1:]
    assert all(line.startswith("  ") for line in items), "unindented override line"
    return lines[0], [line[2:] for line in items]


def _git_hash_object(path: Path) -> str:
    result = subprocess.run(
        ["git", "hash-object", "--no-filters", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.fixture(scope="module")
def resolution():
    return _resolve()


@pytest.fixture(scope="module")
def three_arm():
    _clear_hydra()
    with mock.patch.dict(os.environ):
        os.environ.pop(SNAPSHOT_ENV, None)
        return ref.resolve_pr21_three_arm()


# ---------------------------------------------------------------- pins and labels


def test_pins_match_the_spec_and_the_tokenizer_readme():
    readme = (REPO / TOKENIZER_DIR / "README.md").read_text(encoding="utf-8")
    assert f"Vocabulary size: {VOCAB_SIZE}." in readme
    assert VOCAB_SHA256 in readme
    for name, digest in TOKENIZER_FILES.items():
        assert f"`{name}`: `{digest}`" in readme
    assert "| 50296, 50297 |" in readme
    assert "| 50298 through 50305 |" in readme
    assert "| 50306, 50307 |" in readme

    arm = ref.OLMO_PR21_ARM
    assert arm.selector == SELECTOR
    assert arm.backend == "hf_ar"
    assert arm.catalog == CATALOG
    assert arm.experiment == EXPERIMENT
    assert arm.variant == VARIANT
    assert arm.regime == "maximal_frozen"
    assert arm.scale == "1b"
    assert arm.model_preset == MODEL_PRESET
    assert arm.trainable_tokens == TRAINABLE_TOKENS
    assert arm.embedding_width == WIDTH
    checkpoint = arm.checkpoint
    assert (checkpoint.model_id, checkpoint.revision) == (MODEL_ID, REVISION)
    assert (checkpoint.model_type, checkpoint.hidden_size) == ("olmo", WIDTH)
    tokenizer = arm.tokenizer
    assert tokenizer.path == TOKENIZER_DIR
    assert (tokenizer.vocab_size, tokenizer.vocab_sha256) == (VOCAB_SIZE, VOCAB_SHA256)
    assert dict(tokenizer.files) == TOKENIZER_FILES
    assert dict(tokenizer.token_ids) == PINNED_TOKEN_IDS


def test_checkpoint_pins_are_the_hub_metadata_of_the_pinned_revision():
    # Hub metadata of allenai/OLMo-1B-0724-hf at the pinned revision: git blob IDs
    # for the small files, LFS sha256 for the shards. The second shard holds only
    # the untied lm_head, 50304 x 2048 FP32 plus a 128-byte header.
    files = {
        name: dataclasses.asdict(entry) for name, entry in ref.OLMO_CHECKPOINT_PIN.files.items()
    }
    assert files == {
        "config.json": {
            "size": 609,
            "git_blob_sha1": "44a9d711d25bb69161bce576b89cbb3ec3ef4d6c",
            "sha256": None,
        },
        "generation_config.json": {
            "size": 115,
            "git_blob_sha1": "87396a6e474a274ae6434e8872ca35ba516d90af",
            "sha256": None,
        },
        "model.safetensors.index.json": {
            "size": 9252,
            "git_blob_sha1": "84cbda948fad36753c1aa2f138e3fb50c92c82aa",
            "sha256": None,
        },
        "model-00001-of-00002.safetensors": {
            "size": 4707070632,
            "git_blob_sha1": None,
            "sha256": "0c3e846f50db22b38cd06e3628b0bfe10f814e01217a5ac837dd2aa39ae18121",
        },
        "model-00002-of-00002.safetensors": {
            "size": 412090496,
            "git_blob_sha1": None,
            "sha256": "0b45bdac8c7291f3b566d201ba39560d7d1696bbe43a6a0b50666c052c5b42a1",
        },
    }
    assert 50304 * 2048 * 4 + 128 == files["model-00002-of-00002.safetensors"]["size"]


def test_exp_config_only_relabels_the_run():
    labels = yaml.safe_load((CONF / "exp" / "olmo_pr21_ar.yaml").read_text(encoding="utf-8"))
    defaults = yaml.safe_load((CONF / "exp" / "defaults.yaml").read_text(encoding="utf-8"))
    assert labels == {
        "id": SELECTOR,
        "variant": VARIANT,
        "campaign": "prism-diffusion-benchmark",
        "pathway": "pr21_ar",
        "sweep_id": None,
        "preset": None,
    }
    assert set(labels) == set(defaults)


# ------------------------------------------------------------------- resolution


def test_selector_resolves_the_pinned_arm(resolution):
    assert resolution.selector == SELECTOR
    assert resolution.backend == "hf_ar"
    assert set(resolution.backend_capabilities) == AR_CAPABILITIES
    assert resolution.catalog == CATALOG
    assert resolution.experiment == EXPERIMENT
    assert resolution.variant == VARIANT
    assert resolution.regime == "maximal_frozen"
    assert resolution.scale == "1b"
    assert resolution.model_preset == MODEL_PRESET
    assert resolution.preset == PRESET
    assert resolution.seed == 42
    assert resolution.checkpoint_id == MODEL_ID
    assert resolution.checkpoint_revision == REVISION
    assert resolution.tokenizer_id == TOKENIZER_DIR
    assert resolution.embedding_width == WIDTH
    assert resolution.trainable_tokens == TRAINABLE_TOKENS
    assert resolution.trainable_token_ids == TRAINABLE_TOKEN_IDS
    assert dict(resolution.training) == TRAINING
    assert dict(resolution.choices) == {
        "model": MODEL_PRESET,
        "training": "zone_a",
        "exp": SELECTOR,
    }
    assert resolution.selector_overrides == SELECTOR_OVERRIDES
    assert resolution.extra_overrides == ()
    assert resolution.hydra_cli == (*resolution.launcher_cli, *SELECTOR_OVERRIDES)


def test_launcher_overrides_are_the_reviewed_frozen_variant(resolution):
    cli = resolution.launcher_cli
    assert len(cli) == len(LAUNCHER_ITEMS) + len(SITE_ROOT_ITEMS) == 31
    assert set(LAUNCHER_ITEMS) <= set(cli)
    keys = [item.split("=", 1)[0] for item in cli]
    assert len(set(keys)) == len(keys)
    site_items = [item for item in cli if item not in LAUNCHER_ITEMS]
    assert {item.split("=", 1)[0] for item in site_items} == set(SITE_ROOT_ITEMS)
    for item in site_items:
        key, value = item.split("=", 1)
        assert value.startswith(f"${{oc.env:{SITE_ROOT_ITEMS[key]},")
    # The launcher never selects a backend or an exp group; the selector adds both.
    assert not any(key.startswith(("model.backend", "exp")) for key in keys)


def test_tokenizer_record_matches_the_readme(resolution):
    record = resolution.tokenizer
    assert record.path == TOKENIZER_DIR
    assert dict(record.file_sha256) == TOKENIZER_FILES
    assert (record.vocab_size, record.vocab_sha256) == (VOCAB_SIZE, VOCAB_SHA256)
    assert dict(record.token_ids) == PINNED_TOKEN_IDS


def test_source_digests_cover_the_files_that_define_the_arm(resolution):
    assert tuple(resolution.source_digests) == SOURCE_FILES
    for path, digest in resolution.source_digests.items():
        assert digest == _sha256(REPO / path), path


def test_checkpoint_is_blocked_without_a_snapshot(resolution):
    assert resolution.checkpoint is None
    assert resolution.checkpoint_status.startswith("BLOCKED:")
    assert SNAPSHOT_ENV in resolution.checkpoint_status


def test_resolution_record_is_plain_data_without_local_paths(resolution):
    record = resolution.to_record()
    text = json.dumps(record, sort_keys=True)
    assert json.loads(text) == record
    assert str(REPO) not in text
    assert record["selector"] == SELECTOR
    assert record["hydra_cli"] == list(resolution.hydra_cli)
    assert (
        record["composed_config_sha256"]
        == hashlib.sha256(resolution.composed_config_json.encode("utf-8")).hexdigest()
    )


def _compose(overrides) -> dict:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    _clear_hydra()
    with initialize_config_dir(version_base="1.2", config_dir=str(CONF)):
        cfg = compose(config_name="config", overrides=list(overrides))
    container = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(container, dict)
    return container


def test_hydra_composes_the_selector_cli_to_the_pinned_arm(resolution):
    config = _compose(resolution.hydra_cli)
    model, training = config["model"], config["training"]
    assert model["backend"] == "hf_ar"
    assert model["backend_contract_version"] == 1
    assert model["backbone_id"] == MODEL_ID
    assert model["backbone_revision"] == REVISION
    assert model["tokenizer_id"] == TOKENIZER_DIR
    assert model["d_text"] == WIDTH
    assert model["decoder_configs"]["time_series"]["bridge"]["output_dim"] == WIDTH
    assert model["trainable_token_ids"] == list(TRAINABLE_TOKENS)
    assert model["freeze_backbone"] is True and model["freeze_encoders"] is True
    assert model["modalities"] == ["text", "dna", "time_series", "crystal"]
    assert model["output_decoders"] == ["text", "time_series", "dna_expression", "crystal"]
    assert {key: training[key] for key in TRAINING} == TRAINING
    assert config["data"]["mixture_config"] == MIXTURE
    assert config["data"]["mixture_preset"] == PRESET
    assert config["system"]["seed"] == 42
    assert (config["exp"]["id"], config["exp"]["variant"]) == (SELECTOR, VARIANT)

    descriptor = resolve_backend(
        backend=model["backend"],
        llm_backbone_id=model["backbone_id"],
        contract_version=model["backend_contract_version"],
        required_capabilities=tuple(AR_CAPABILITIES),
    )
    assert descriptor.name == "hf_ar"
    # The recorded config and its digest are exactly this composition.
    dumped = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    assert resolution.composed_config_json == dumped
    assert resolution.composed_config_sha256 == hashlib.sha256(dumped.encode()).hexdigest()


def test_the_launcher_cli_alone_is_the_same_run_on_the_default_backend(resolution):
    selector = _compose(resolution.hydra_cli)
    launcher = _compose(resolution.launcher_cli)
    # Generic defaults stay in place: no backend and the default exp labels.
    assert launcher["model"]["backend"] is None
    assert launcher["exp"]["id"] == "UNKNOWN"
    default = resolve_backend(
        backend=launcher["model"]["backend"], llm_backbone_id=launcher["model"]["backbone_id"]
    )
    assert default.name == "hf_ar"
    # The selector changes only the labels and makes the backend explicit.
    selector["model"]["backend"] = None
    del selector["exp"], launcher["exp"]
    assert selector == launcher


def test_generic_backend_controls_stay_intact():
    assert resolve_backend().name == "local_ar"
    with pytest.raises(ValueError):
        resolve_backend(backend="hf_ar")
    assert AR_CAPABILITIES <= describe_backend("hf_ar").capabilities
    assert _compose(())["exp"]["id"] == "UNKNOWN"


def test_launcher_dry_run_in_a_subprocess_matches_the_resolution(resolution, tmp_path):
    result = _run([sys.executable, "-I", "-B", str(REPO / LAUNCHER), "--dry-run"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-4000:]
    header, items = _parse_dry_run(result.stdout)
    assert header == DRY_RUN_HEADER
    assert tuple(items) == resolution.launcher_cli

    in_process = ref.launcher_dry_run()
    assert in_process.variant == VARIANT
    assert in_process.preset == PRESET
    assert in_process.preflight_ok is True
    assert in_process.cli == resolution.launcher_cli


def test_the_reviewed_launcher_accepts_only_scale_1b(tmp_path):
    cmd = [sys.executable, "-I", "-B", str(REPO / LAUNCHER), "--dry-run", "--scale", "7b"]
    result = _run(cmd, cwd=tmp_path)
    assert result.returncode != 0
    assert "only '1b' is enabled" in result.stderr
    with pytest.raises(ref.OlmoPr21PinError, match="only '1b' is enabled"):
        _resolve(scale="7b")
    with pytest.raises(ref.OlmoPr21PinError, match="rejected the dry run"):
        ref.launcher_dry_run(scale="7b")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "has no 'variant=... preset=...' header"),
        ("variant=X preset=Y\n  a=1", "has no 'variant=... preset=...' header"),
        (f"{DRY_RUN_HEADER}\nmodel=x", "unindented override line"),
    ],
)
def test_dry_run_parser_rejects_malformed_output(text, message):
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        ref.parse_launcher_dry_run(text)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_benchmark_preset_resolves_to_the_same_arm(preset):
    resolved = _resolve(preset=preset)
    assert resolved.preset == preset
    assert f"data.mixture_preset={preset}" in resolved.launcher_cli
    assert (resolved.variant, resolved.backend) == (VARIANT, "hf_ar")
    assert resolved.checkpoint_revision == REVISION


def test_allowed_extra_overrides_are_run_plumbing_only():
    extras = ("wandb.project=prism-bench", "hydra.run.dir=outputs/olmo")
    resolved = _resolve(extra_overrides=extras)
    assert resolved.extra_overrides == extras
    assert resolved.hydra_cli[-2:] == extras
    assert json.loads(resolved.composed_config_json)["wandb"]["project"] == "prism-bench"


DIFFUSION_MESSAGE = "selects a diffusion model; PRISM-OMNIMODAL-1B-FROZEN is the 1B OLMo"
ARM_CHANGE_MESSAGE = "would change the pinned arm"


@pytest.mark.parametrize(
    ("extras", "message"),
    [
        (["model.backend=u2_native"], DIFFUSION_MESSAGE),
        (["model.backend=nemotron_diffusion"], DIFFUSION_MESSAGE),
        (["++model.backend=nemotron_diffusion"], DIFFUSION_MESSAGE),
        # Refused either way, whatever capabilities the planned backend gains.
        (["model.backend=u2_reference"], f"{DIFFUSION_MESSAGE}|already pins model.backend=hf_ar"),
        (["model.backend=hf_ar"], "already pins model.backend=hf_ar"),
        (["model.backend=local_ar"], "already pins model.backend=hf_ar"),
        (["model.backend=null"], "already pins model.backend=hf_ar"),
        # A name the registry does not know gets the pin error, not the registry's ValueError.
        (["model.backend=no_such_backend"], "already pins model.backend=hf_ar"),
        (["model.backbone_revision=main"], ARM_CHANGE_MESSAGE),
        (["model.backbone_id=allenai/OLMo-1B-hf"], ARM_CHANGE_MESSAGE),
        (["model.tokenizer_id=tokenizers/prism-olmo-1b-interleaved"], ARM_CHANGE_MESSAGE),
        (["+model.backend_options={}"], ARM_CHANGE_MESSAGE),
        (["exp=defaults"], ARM_CHANGE_MESSAGE),
        (["~training.lora_enabled"], ARM_CHANGE_MESSAGE),
        (["training.max_steps=10"], ARM_CHANGE_MESSAGE),
        (["system.seed=43"], ARM_CHANGE_MESSAGE),
        (["+wandb.extra=1"], ARM_CHANGE_MESSAGE),
        (["wandb.project=a,b"], ARM_CHANGE_MESSAGE),
        (["hydra=foo"], ARM_CHANGE_MESSAGE),
        ("wandb.project=x", "not one string"),
        ([1], "must be strings"),
        (["wandb.project=[unclosed"], "could not parse extra overrides"),
    ],
)
def test_extra_overrides_cannot_change_the_arm(extras, message):
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        _resolve(extra_overrides=extras)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"regime": "lora"}, "is a LoRA run; it cannot fill the OLMo reference cells"),
        ({"regime": "smoke"}, "is an engineering check"),
        ({"regime": "full"}, "unsupported regime"),
        ({"preset": "joint_7task"}, "is not a PR #21 benchmark preset"),
        ({"preset": "joint_6task_tulu3_5pct"}, "is not a PR #21 benchmark preset"),
        ({"seed": 41}, "is not a PR #21 benchmark seed"),
        ({"seed": True}, "is not a PR #21 benchmark seed"),
        ({"seed": "42"}, "is not a PR #21 benchmark seed"),
        ({"seed": 42.0}, "is not a PR #21 benchmark seed"),
    ],
)
def test_unsupported_requests_are_refused(kwargs, message):
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        _resolve(**kwargs)


def test_resolver_refuses_to_compose_inside_a_running_hydra_app():
    from hydra import initialize_config_dir

    with initialize_config_dir(version_base="1.2", config_dir=str(CONF)):
        with pytest.raises(ref.OlmoPr21PinError, match="Hydra is already initialized"):
            ref.resolve_olmo_pr21_ar()


def _catalog_copy(tmp_path: Path, edit) -> Path:
    data = yaml.safe_load((REPO / CATALOG).read_text(encoding="utf-8"))
    (experiment,) = [entry for entry in data["experiments"] if entry["id"] == EXPERIMENT]
    edit(experiment)
    path = tmp_path / "omnimodal_part1.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _frozen(experiment) -> dict:
    (variant,) = [entry for entry in experiment["variants"] if entry["id"] == VARIANT]
    return variant["overrides"]


def test_an_unchanged_catalog_copy_resolves_identically(resolution, tmp_path):
    path = _catalog_copy(tmp_path, lambda experiment: None)
    resolved = _resolve(catalog_path=path)
    assert resolved.catalog == "<external>/omnimodal_part1.yaml"
    assert resolved.hydra_cli == resolution.hydra_cli
    assert resolved.composed_config_sha256 == resolution.composed_config_sha256
    assert resolved.source_digests["<external>/omnimodal_part1.yaml"] == _sha256(path)
    runner = ref.OlmoPr21ReferenceRunner(ref.ReferenceRunInputs(resolution=resolved))
    with pytest.raises(ref.OlmoPr21PinError, match="reads only the reviewed catalog"):
        runner.launcher_dry_run()


def _set_common(key, value):
    return lambda experiment: experiment["common_overrides"].__setitem__(key, value)


def _set_frozen(key, value):
    return lambda experiment: _frozen(experiment).__setitem__(key, value)


def _drop_frozen(experiment) -> None:
    experiment["variants"] = [entry for entry in experiment["variants"] if entry["id"] != VARIANT]


def _rename_experiment(experiment) -> None:
    experiment["id"] = "PRISM-OMNIMODAL-7B"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set_common("model.backbone_revision", "0" * 40), r"model\.backbone_revision is '0{40}'"),
        (_set_common("model.backbone_id", "allenai/OLMo-1B-hf"), r"model\.backbone_id is"),
        (
            _set_common("model.tokenizer_id", "tokenizers/prism-olmo-1b-interleaved"),
            r"model\.tokenizer_id is",
        ),
        # No other preset has the arm's keys, so composition itself fails.
        (_set_common("model", "prism_olmo_1b"), "Hydra composition failed: Could not override"),
        (_set_common("training.max_steps", 4000), r"training\.max_steps is 4000"),
        (_set_frozen("training.lora_enabled", True), r"training\.lora_enabled is True"),
        (_set_frozen("model.d_text", 4096), r"model\.d_text is 4096"),
        (
            _set_frozen("model.decoder_configs.time_series.bridge.output_dim", 4096),
            r"bridge\.output_dim is 4096",
        ),
        (
            _set_frozen("model.backend", "nemotron_diffusion"),
            "a diffusion model must never be labeled as the 1B OLMo launch",
        ),
        (_set_frozen("model.backend", "hf_ar"), "the reviewed PR #21 catalog does not"),
        (_set_frozen("model.backend_options", {"x": 1}), "the reviewed PR #21 catalog does not"),
        (_drop_frozen, "has no variant for regime 'maximal_frozen'"),
        (_rename_experiment, "belongs to 'PRISM-OMNIMODAL-7B'"),
    ],
)
def test_a_changed_catalog_is_refused(tmp_path, edit, message):
    path = _catalog_copy(tmp_path, edit)
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        _resolve(catalog_path=path)


def test_a_missing_catalog_is_refused(tmp_path):
    with pytest.raises(ref.OlmoPr21PinError, match="does not exist"):
        _resolve(catalog_path=tmp_path / "missing.yaml")


def test_a_catalog_preset_other_than_the_pin_is_refused():
    pin = dataclasses.replace(ref.OLMO_PR21_ARM, model_preset="prism_olmo_1b")
    with pytest.raises(
        ref.OlmoPr21PinError,
        match="the catalog selects model preset 'prism_olmo_1b_omnimodal'; "
        "the OLMo arm is 'prism_olmo_1b'",
    ):
        _resolve(pin=pin)


# -------------------------------------------------------------------- tokenizer


def test_the_tokenizer_on_disk_matches_the_readme_through_transformers():
    from transformers import AutoTokenizer

    root = REPO / TOKENIZER_DIR
    assert {name: _sha256(root / name) for name in TOKENIZER_FILES} == TOKENIZER_FILES
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    vocab = tokenizer.get_vocab()
    # README: UTF-8 JSON of the whole token-to-ID map, sorted, no whitespace or escaping.
    encoded = json.dumps(vocab, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(encoded.encode("utf-8")).hexdigest() == VOCAB_SHA256
    assert len(vocab) == len(tokenizer) == VOCAB_SIZE
    tokens = list(PINNED_TOKEN_IDS)
    assert tokenizer.convert_tokens_to_ids(tokens) == [PINNED_TOKEN_IDS[t] for t in tokens]
    assert tokenizer.convert_tokens_to_ids(list(TRAINABLE_TOKENS)) == list(TRAINABLE_TOKEN_IDS)


def _tokenizer_copy(tmp_path: Path) -> Path:
    copy = tmp_path / "tokenizer"
    copy.mkdir()
    for name in TOKENIZER_FILES:
        (copy / name).write_bytes((REPO / TOKENIZER_DIR / name).read_bytes())
    return copy


def test_a_byte_identical_tokenizer_copy_verifies(tmp_path):
    record = ref.verify_tokenizer(_tokenizer_copy(tmp_path))
    assert record.path == "<external>/tokenizer"
    assert dict(record.file_sha256) == TOKENIZER_FILES
    assert (record.vocab_size, record.vocab_sha256) == (VOCAB_SIZE, VOCAB_SHA256)


def test_a_changed_or_incomplete_tokenizer_is_refused(tmp_path):
    copy = _tokenizer_copy(tmp_path)
    config = copy / "tokenizer_config.json"
    original = config.read_bytes()
    config.write_bytes(original + b" ")
    with pytest.raises(ref.OlmoPr21PinError, match="tokenizer_config.json has sha256"):
        ref.verify_tokenizer(copy)
    config.write_bytes(original)
    (copy / "special_tokens_map.json").unlink()
    with pytest.raises(ref.OlmoPr21PinError, match="special_tokens_map.json is missing"):
        ref.verify_tokenizer(copy)
    with pytest.raises(ref.OlmoPr21PinError, match="does not exist"):
        ref.verify_tokenizer(tmp_path / "absent")
    with pytest.raises(ref.OlmoPr21PinError, match="tokenizer.json has sha256"):
        ref.verify_tokenizer(REPO / "tokenizers" / "prism-olmo-1b-interleaved")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"vocab_size": 50304}, "vocabulary has 50308 tokens; the pin needs 50304"),
        ({"vocab_sha256": "0" * 64}, f"vocabulary sha256 is {VOCAB_SHA256}"),
        (
            {"token_ids": {**PINNED_TOKEN_IDS, "<|im_start|>": 50305}},
            r"pinned token IDs differ in the tokenizer: \{'<\|im_start\|>': 50306\}",
        ),
        ({"token_ids": {"<absent_token>": 3}}, "pinned token IDs differ"),
    ],
)
def test_the_vocabulary_must_match_every_pin(change, message):
    pin = dataclasses.replace(ref.OLMO_TOKENIZER_PIN, **change)
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        ref.verify_tokenizer(REPO / TOKENIZER_DIR, pin=pin)


# ------------------------------------------------------------------- checkpoint

SHARD_1 = "model-00001-of-00002.safetensors"
SHARD_2 = "model-00002-of-00002.safetensors"
SMALL_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")
REPO_DIR = "models--allenai--OLMo-1B-0724-hf"
TABLE_ROWS = 4
CHECKPOINT_CONFIG = {
    "architectures": ["OlmoForCausalLM"],
    "model_type": "olmo",
    "hidden_size": WIDTH,
    "intermediate_size": 8192,
    "num_attention_heads": 16,
    "num_hidden_layers": 16,
    "num_key_value_heads": 16,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
    "vocab_size": 50304,
}


def _write_table(path: Path, name: str, width: int) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    table = np.arange(TABLE_ROWS * width, dtype=np.float32).reshape(TABLE_ROWS, width)
    save_file({name: table}, str(path))


def _fake_snapshot(
    root: Path,
    *,
    width: int = WIDTH,
    config: dict | None = None,
    revision: str = REVISION,
    refs_main: str | None = REVISION,
    repo_dir: str = REPO_DIR,
) -> Path:
    """Write a Hub cache snapshot with the pinned layout and tiny tables."""
    snapshot = root / "hub" / repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    if refs_main is not None:
        (root / "hub" / repo_dir / "refs").mkdir()
        (root / "hub" / repo_dir / "refs" / "main").write_text(refs_main, encoding="utf-8")
    config_data = CHECKPOINT_CONFIG if config is None else config
    (snapshot / "config.json").write_text(json.dumps(config_data), encoding="utf-8")
    generation = {"eos_token_id": 50279, "pad_token_id": 1}
    (snapshot / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8")
    index = {
        "metadata": {"total_size": 2 * TABLE_ROWS * width * 4},
        "weight_map": {"model.embed_tokens.weight": SHARD_1, "lm_head.weight": SHARD_2},
    }
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_table(snapshot / SHARD_1, "model.embed_tokens.weight", width)
    _write_table(snapshot / SHARD_2, "lm_head.weight", width)
    return snapshot


def _pin_for(snapshot: Path):
    """Pin the snapshot as written, from stat, git hash-object and hashlib."""
    files = {
        name: ref.PinnedFile(
            size=(snapshot / name).stat().st_size, git_blob_sha1=_git_hash_object(snapshot / name)
        )
        for name in SMALL_FILES
    }
    for shard in (SHARD_1, SHARD_2):
        path = snapshot / shard
        files[shard] = ref.PinnedFile(size=path.stat().st_size, sha256=_sha256(path))
    return dataclasses.replace(ref.OLMO_CHECKPOINT_PIN, files=files)


def _write_index(snapshot: Path, weight_map: dict) -> None:
    index = {"metadata": {}, "weight_map": weight_map}
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def test_snapshot_comes_only_from_the_environment_variable():
    assert ref.checkpoint_snapshot_from_env({}) is None
    assert ref.checkpoint_snapshot_from_env({SNAPSHOT_ENV: "  "}) is None
    assert ref.checkpoint_snapshot_from_env({SNAPSHOT_ENV: " snap "}) == Path("snap")
    assert ref.checkpoint_snapshot_from_env({"HF_HOME": "x"}) is None


def test_a_snapshot_with_the_pinned_layout_verifies(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    pin = _pin_for(snapshot)
    record = ref.verify_checkpoint_snapshot(snapshot, pin=pin)
    assert record.snapshot == f"<{SNAPSHOT_ENV}>"
    assert (record.revision, record.refs_main) == (REVISION, REVISION)
    assert record.weights_hashed is False
    expected_files = {
        name: {"size": pin.files[name].size, "git_blob_sha1": pin.files[name].git_blob_sha1}
        for name in SMALL_FILES
    }
    expected_files.update({shard: {"size": pin.files[shard].size} for shard in (SHARD_1, SHARD_2)})
    assert {name: dict(entry) for name, entry in record.files.items()} == expected_files
    assert dict(record.config) == {
        key: CHECKPOINT_CONFIG[key]
        for key in (
            "model_type",
            "hidden_size",
            "tie_word_embeddings",
            "architectures",
            "vocab_size",
            "num_hidden_layers",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "torch_dtype",
        )
    }
    assert {name: dict(entry) for name, entry in record.embeddings.items()} == {
        "model.embed_tokens.weight": {"shard": SHARD_1, "dtype": "F32", "shape": [4, WIDTH]},
        "lm_head.weight": {"shard": SHARD_2, "dtype": "F32", "shape": [4, WIDTH]},
    }

    hashed = ref.verify_checkpoint_snapshot(snapshot, pin=pin, hash_weights=True)
    assert hashed.weights_hashed is True
    for shard in (SHARD_1, SHARD_2):
        assert dict(hashed.files[shard]) == {
            "size": (snapshot / shard).stat().st_size,
            "sha256": _sha256(snapshot / shard),
        }


def test_the_resolver_records_a_verified_snapshot_from_the_environment(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=_pin_for(snapshot))
    _clear_hydra()
    with mock.patch.dict(os.environ, {SNAPSHOT_ENV: str(snapshot)}):
        resolved = ref.resolve_olmo_pr21_ar(pin=arm)
    assert resolved.checkpoint_status == "verified (weight shards not hashed)"
    assert resolved.checkpoint is not None
    assert resolved.checkpoint.snapshot == f"<{SNAPSHOT_ENV}>"
    _clear_hydra()
    hashed = ref.resolve_olmo_pr21_ar(pin=arm, snapshot_dir=snapshot, hash_weights=True)
    assert hashed.checkpoint_status == "verified"
    text = json.dumps(hashed.to_record())
    assert str(tmp_path) not in text and str(snapshot) not in text


def test_a_tied_checkpoint_checks_only_the_input_table(tmp_path):
    config = {**CHECKPOINT_CONFIG, "tie_word_embeddings": True}
    snapshot = _fake_snapshot(tmp_path, config=config)
    _write_index(snapshot, {"model.embed_tokens.weight": SHARD_1, "lm_head.weight": "x.bin"})
    record = ref.verify_checkpoint_snapshot(snapshot, pin=_pin_for(snapshot))
    assert list(record.embeddings) == ["model.embed_tokens.weight"]
    assert record.config["tie_word_embeddings"] is True


def _inconsistent_shard(path: Path) -> None:
    # Hand-written safetensors file: the header claims a 4 x 2048 F32 table but
    # its data offsets cover 16 bytes.
    header = json.dumps(
        {"lm_head.weight": {"dtype": "F32", "shape": [4, WIDTH], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))


@pytest.mark.parametrize(
    ("build", "mutate", "message"),
    [
        ({"width": 4096}, None, "model.embed_tokens.weight is 4096 wide; the OLMo arm needs 2048"),
        (
            {"config": {**CHECKPOINT_CONFIG, "hidden_size": 4096}},
            None,
            "hidden_size is 4096; the OLMo arm needs 2048-wide embeddings",
        ),
        (
            {"config": {**CHECKPOINT_CONFIG, "hidden_size": 2048.0}},
            None,
            "hidden_size is 2048.0",
        ),
        ({"config": {**CHECKPOINT_CONFIG, "model_type": "llama"}}, None, "model_type is 'llama'"),
        ({"refs_main": "0" * 40}, None, "refs/main points at 0{40}, not the pinned revision"),
        ({"refs_main": None}, None, "refs/main is missing"),
        ({"repo_dir": "models--allenai--OLMo-1B-hf"}, None, "is not a Hugging Face cache snapshot"),
        ({"revision": "0" * 40}, None, "checkpoint snapshot is revision 0{40}"),
        (
            {},
            lambda snap: _write_index(snap, {"model.embed_tokens.weight": "x.safetensors"}),
            "maps model.embed_tokens.weight to 'x.safetensors', not a pinned shard",
        ),
        (
            {},
            lambda snap: _write_index(snap, {"model.embed_tokens.weight": SHARD_1}),
            "maps lm_head.weight to None",
        ),
        # A shard entry that is not a string gets the pin error, not a TypeError.
        (
            {},
            lambda snap: _write_index(
                snap, {"model.embed_tokens.weight": [SHARD_1], "lm_head.weight": SHARD_2}
            ),
            r"maps model.embed_tokens.weight to \['model-00001-of-00002.safetensors'\], not a",
        ),
        (
            {},
            lambda snap: _inconsistent_shard(snap / SHARD_2),
            "lm_head.weight has inconsistent dtype or data offsets",
        ),
    ],
)
def test_a_snapshot_that_differs_from_the_pin_is_refused(tmp_path, build, mutate, message):
    snapshot = _fake_snapshot(tmp_path, **build)
    if mutate is not None:
        mutate(snapshot)
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        ref.verify_checkpoint_snapshot(snapshot, pin=_pin_for(snapshot))


def test_snapshot_files_must_match_their_pinned_size_and_digests(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    pin = _pin_for(snapshot)

    def changed(name, **fields):
        files = dict(pin.files)
        files[name] = dataclasses.replace(files[name], **fields)
        return dataclasses.replace(pin, files=files)

    size = pin.files["config.json"].size
    with pytest.raises(ref.OlmoPr21PinError, match=f"config.json has {size} bytes"):
        ref.verify_checkpoint_snapshot(snapshot, pin=changed("config.json", size=size + 1))
    with pytest.raises(ref.OlmoPr21PinError, match="generation_config.json has git blob"):
        ref.verify_checkpoint_snapshot(
            snapshot, pin=changed("generation_config.json", git_blob_sha1="0" * 40)
        )
    wrong_sha = changed(SHARD_1, sha256="0" * 64)
    assert ref.verify_checkpoint_snapshot(snapshot, pin=wrong_sha).weights_hashed is False
    with pytest.raises(ref.OlmoPr21PinError, match=f"{SHARD_1} has sha256"):
        ref.verify_checkpoint_snapshot(snapshot, pin=wrong_sha, hash_weights=True)
    (snapshot / "generation_config.json").unlink()
    with pytest.raises(ref.OlmoPr21PinError, match="generation_config.json is missing"):
        ref.verify_checkpoint_snapshot(snapshot, pin=pin)
    with pytest.raises(ref.OlmoPr21PinError, match="is not a directory"):
        ref.verify_checkpoint_snapshot(tmp_path / "absent", pin=pin)


def test_git_blob_ids_match_git_hash_object(tmp_path):
    path = tmp_path / "blob.json"
    path.write_bytes(b'{"a": 1}\n')
    assert ref.git_blob_sha1(path) == _git_hash_object(path)


def test_the_staged_checkpoint_matches_the_pins():
    """Run where the pinned snapshot is staged (Aurora project storage)."""
    value = os.environ.get(SNAPSHOT_ENV, "").strip()
    if not value:
        pytest.skip(
            f"BLOCKED: {SNAPSHOT_ENV} is not set; the pinned OLMo snapshot is staged only on "
            "the cluster, never on a laptop"
        )
    from safetensors import safe_open

    snapshot = Path(value)
    assert snapshot.name == REVISION
    assert snapshot.parent.parent.name == REPO_DIR
    refs_main = snapshot.parent.parent / "refs" / "main"
    assert refs_main.read_text(encoding="utf-8").strip() == REVISION
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    assert (config["model_type"], config["hidden_size"]) == ("olmo", WIDTH)
    assert _git_hash_object(snapshot / "config.json") == "44a9d711d25bb69161bce576b89cbb3ec3ef4d6c"
    assert (
        _git_hash_object(snapshot / "generation_config.json")
        == "87396a6e474a274ae6434e8872ca35ba516d90af"
    )
    assert (
        _git_hash_object(snapshot / "model.safetensors.index.json")
        == "84cbda948fad36753c1aa2f138e3fb50c92c82aa"
    )
    assert (snapshot / SHARD_1).stat().st_size == 4707070632
    assert (snapshot / SHARD_2).stat().st_size == 412090496
    with safe_open(str(snapshot / SHARD_1), framework="np") as shard:
        assert shard.get_slice("model.embed_tokens.weight").get_shape() == [50304, WIDTH]
    with safe_open(str(snapshot / SHARD_2), framework="np") as shard:
        assert shard.get_slice("lm_head.weight").get_shape() == [50304, WIDTH]

    record = ref.verify_checkpoint_snapshot(snapshot)
    assert record.embeddings["model.embed_tokens.weight"]["shape"] == [50304, WIDTH]
    assert record.embeddings["lm_head.weight"]["shape"] == [50304, WIDTH]
    _clear_hydra()
    resolved = ref.resolve_olmo_pr21_ar(snapshot_dir=snapshot)
    assert resolved.checkpoint_status == "verified (weight shards not hashed)"


# ---------------------------------------------------------- three-model harness


def test_the_three_arm_plan_matches_the_spec_oracle(three_arm):
    # Spec, PR 16, verbatim.
    arms = ("olmo_pr21_ar", "u2_native", "nemotron_diffusion_14b")
    tasks = ("alm_core", "alm_edit", "scits_qa", "scits_forecast", "kegg_qa", "dream_expr")
    seeds = (42, 43, 44)
    runs = set(product(arms, seeds))
    cells = {(arm, seed, task) for arm, seed in runs for task in tasks}
    contrasts = {(arm, seed, task) for arm, seed, task in cells if arm != arms[0]}
    assert len(runs) == 9 and len(cells) == 54 and len(contrasts) == 36
    assert all(sum(s == seed for _, s, _ in cells) == 18 for seed in seeds)

    plan = three_arm
    assert plan.selector == THREE_ARM_SELECTOR != SELECTOR
    assert plan.preset == PRESET
    assert tuple(arm.name for arm in plan.arms) == arms == ARMS
    assert (plan.seeds, plan.tasks) == (seeds, tasks)
    assert set(plan.runs) == runs and len(plan.runs) == len(runs)
    assert set(plan.cells) == cells and len(plan.cells) == len(cells)
    assert set(plan.contrasts) == contrasts and len(plan.contrasts) == len(contrasts)


def test_only_the_olmo_arm_carries_the_1b_launch_labels(three_arm):
    rows = {
        arm.name: (
            arm.backend,
            arm.objective,
            arm.generation,
            arm.launch_scale,
            arm.catalog_variant,
            arm.role,
        )
        for arm in three_arm.arms
    }
    assert rows == {
        "olmo_pr21_ar": (
            "hf_ar",
            "shifted_ce",
            "autoregressive_greedy",
            "1b",
            VARIANT,
            "reference",
        ),
        "u2_native": ("u2_native", "masked_diffusion", "block_diffusion", None, None, "contrast"),
        "nemotron_diffusion_14b": (
            "nemotron_diffusion",
            "nemotron_joint_sft",
            "block_diffusion",
            None,
            None,
            "contrast",
        ),
    }
    needs = {arm.name: set(arm.required_capabilities) for arm in three_arm.arms}
    assert needs == {
        "olmo_pr21_ar": AR_CAPABILITIES,
        "u2_native": {"masked_diffusion_loss", "block_diffusion_generate"},
        "nemotron_diffusion_14b": {"joint_causal_diffusion_loss", "block_diffusion_generate"},
    }
    for arm in three_arm.arms:
        assert needs[arm.name] <= describe_backend(arm.backend).capabilities
    assert three_arm.sensitivity_runs == (("nemotron_diffusion_14b", "nemotron_masked_alignment"),)


def test_the_plan_uses_the_six_scientific_tasks_and_their_weights(three_arm):
    assert dict(three_arm.task_objectives) == {
        "alm_core": "chatml_assistant_sft",
        "alm_edit": "csp_diffusion",
        "scits_qa": "qa_sft",
        "scits_forecast": "quantile_pinball",
        "kegg_qa": "qa_sft",
        "dream_expr": "expression_mse",
    }
    # Spec, PR 16: 10% Tulu 3 text replay and 15% per task.
    weights = dict(three_arm.task_weights)
    assert set(weights) == {"text_lm", *TASKS}
    assert weights["text_lm"] == pytest.approx(0.10, rel=1e-9, abs=1e-12)
    for task in TASKS:
        assert weights[task] == pytest.approx(0.15, rel=1e-9, abs=1e-12)
    assert sum(weights.values()) == pytest.approx(1.0, rel=1e-9, abs=1e-12)
    assert "text_lm" not in three_arm.tasks
    assert not any("siglip" in task for task in three_arm.tasks)


def test_the_plan_resolves_the_olmo_arm_once_per_seed(three_arm, resolution):
    assert sorted(three_arm.olmo) == list(SEEDS)

    def without_seed(cli):
        return [item for item in cli if not item.startswith("system.seed=")]

    for seed, resolved in three_arm.olmo.items():
        assert resolved.seed == seed
        assert f"system.seed={seed}" in resolved.launcher_cli
        assert resolved.hydra_cli[-2:] == SELECTOR_OVERRIDES
        assert (resolved.variant, resolved.backend) == (VARIANT, "hf_ar")
        assert resolved.checkpoint_revision == REVISION
        assert without_seed(resolved.launcher_cli) == without_seed(resolution.launcher_cli)
    assert three_arm.olmo[42].composed_config_sha256 == resolution.composed_config_sha256


def _arms(**changes):
    index = changes.pop("index")
    arms = list(ref.PR21_ARMS)
    arms[index] = dataclasses.replace(arms[index], **changes)
    return tuple(arms)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seeds": (42,)}, r"uses seeds \(42, 43, 44\), not \(42,\)"),
        ({"seeds": (44, 43, 42)}, "uses seeds"),
        ({"arms": tuple(reversed(ref.PR21_ARMS))}, "needs exactly the PR #21 arms, in order"),
        ({"arms": ref.PR21_ARMS[:2]}, "needs exactly the PR #21 arms, in order"),
        (
            {"arms": _arms(index=1, launch_scale="1b")},
            "a diffusion model is never a 1B launch",
        ),
        (
            {"arms": _arms(index=2, catalog_variant=VARIANT)},
            "a diffusion model is never a 1B launch",
        ),
        (
            {"arms": _arms(index=0, backend="u2_native", required_capabilities=())},
            "the reference arm 'olmo_pr21_ar' must be the hf_ar OLMo arm",
        ),
        (
            {"arms": _arms(index=0, backend="local_ar", required_capabilities=())},
            "the reference arm 'olmo_pr21_ar' must be the hf_ar OLMo arm",
        ),
        (
            {"arms": _arms(index=1, backend="hf_ar", required_capabilities=())},
            "contrast arm 'u2_native' is not a diffusion backend",
        ),
        (
            {"arms": _arms(index=2, required_capabilities=("teleport",))},
            r"lacks capabilities \['teleport'\]",
        ),
        ({"preset": "joint_7task"}, "is not a PR #21 benchmark preset"),
    ],
)
def test_the_three_arm_harness_refuses_a_different_plan(kwargs, message):
    _clear_hydra()
    with pytest.raises(ref.OlmoPr21PinError, match=message):
        ref.resolve_pr21_three_arm(**kwargs)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("hf_ar", False), ("local_ar", False), ("u2_native", True), ("nemotron_diffusion", True)],
)
def test_diffusion_backends_are_told_apart_by_registry_capabilities(name, expected):
    assert ref.is_diffusion_backend(name) is expected


def test_an_unknown_backend_is_not_classified():
    with pytest.raises(ValueError, match="Unknown backend 'no_such_backend'"):
        ref.is_diffusion_backend("no_such_backend")


# ------------------------------------------------------------------ import cost


def test_resolving_and_planning_import_no_model_or_adapter_code(tmp_path):
    code = textwrap.dedent(
        f"""
        import json
        import sys

        sys.path.insert(0, {str(REPO)!r})
        from src.benchmark import olmo_reference as ref

        ref.resolve_olmo_pr21_ar()
        ref.resolve_pr21_three_arm()
        ref.launcher_dry_run()
        print(json.dumps(sorted(sys.modules)))
        """
    )
    result = _run([sys.executable, "-I", "-B", "-c", code], cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-4000:]
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    heavy = {"torch", "transformers", "accelerate", "safetensors", "tokenizers", "huggingface_hub"}
    assert not heavy & {name.split(".")[0] for name in modules}
    banned = (
        "src.model",
        "src.train",
        "src.training",
        "src.encoders",
        "src.modules",
        "src.decoders",
        "src.sampling",
    )
    loaded = [
        name
        for name in modules
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in banned)
    ]
    assert not loaded
    assert not [
        name
        for name in modules
        if any(part in name for part in ("u2_native", "nemotron", "block_diffusion"))
    ]
    assert {"src.benchmark.olmo_reference", "src.backends"} <= modules


# --------------------------------------------------------------- AR-path probes


def _probe(tmp_path_factory, name, overrides, *, repo=REPO, report=True, missing=False):
    """Run the freeze probe in a scratch directory and load what it wrote."""
    scratch = tmp_path_factory.mktemp(name)
    out = scratch / "out"
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(PROBE),
        "--repo",
        str(repo),
        "--out",
        str(out),
        "--overrides-json",
        json.dumps(list(overrides)),
    ]
    if report:
        cmd += ["--report-module", REPORT_MODULE]
    if missing:
        cmd.append("--missing-checkpoint")
    result = _run(cmd, cwd=scratch)
    assert result.returncode == 0, result.stderr[-4000:]
    summary = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    if missing:
        return summary, None
    import torch

    return summary, torch.load(out / "tensors.pt", weights_only=True)


@pytest.fixture(scope="module")
def selector_probe(tmp_path_factory, resolution):
    return _probe(tmp_path_factory, "selector", (*resolution.hydra_cli, *PROBE_BOUNDARY))


@pytest.fixture(scope="module")
def launcher_probe(tmp_path_factory, resolution):
    return _probe(tmp_path_factory, "launcher", (*resolution.launcher_cli, *PROBE_BOUNDARY))


@pytest.fixture(scope="module")
def missing_probe(tmp_path_factory, resolution):
    overrides = (*resolution.hydra_cli, *PROBE_BOUNDARY)
    summary, _ = _probe(tmp_path_factory, "missing", overrides, report=False, missing=True)
    return summary


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(REPO / TOKENIZER_DIR), local_files_only=True)


def _expected_backbone_call() -> dict:
    import torch

    # src/model.py asks for bf16 on a CUDA device with bf16 or on an XPU, else fp16.
    # The fake loader ignores the dtype and returns FP32 weights.
    bf16 = (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) or (
        hasattr(torch, "xpu") and torch.xpu.is_available()
    )
    return {
        "args": [MODEL_ID],
        "kwargs": {
            "attn_implementation": "sdpa",
            "local_files_only": True,
            "low_cpu_mem_usage": True,
            "torch_dtype": "torch.bfloat16" if bf16 else "torch.float16",
            "trust_remote_code": True,
        },
    }


def _names(summary: dict, prefix: str) -> list[str]:
    return sorted(name for name in summary["requires_grad"] if name.startswith(prefix))


def test_the_backbone_and_tokenizer_load_once_from_local_files(selector_probe):
    summary, _ = selector_probe
    # No revision reaches the loader: a launch loads whatever snapshot refs/main names
    # in the local cache. This difference from the pin stays visible here, and it is
    # why verify_checkpoint_snapshot requires refs/main to name the pinned revision.
    assert summary["backbone_calls"] == [_expected_backbone_call()]
    assert summary["tokenizer_calls"] == [
        {"args": [TOKENIZER_DIR], "kwargs": {"local_files_only": True, "trust_remote_code": True}}
    ]


def test_the_probe_builds_the_pinned_arm(selector_probe):
    summary, _ = selector_probe
    assert summary["model_config"] == {
        "backend": "hf_ar",
        "backend_contract_version": 1,
        "llm_backbone_id": MODEL_ID,
        "trainable_token_ids": list(TRAINABLE_TOKENS),
        "attn_implementation": "sdpa",
        "freeze_backbone": True,
        "freeze_encoders": True,
        "is_interleaved_qa": True,
    }
    assert summary["tables"] == {"input": INPUT_TABLE, "output": OUTPUT_TABLE, "rows": VOCAB_SIZE}
    assert summary["trainable_token_ids"] == list(TRAINABLE_TOKEN_IDS)
    assert summary["encoders"] == summary["projectors"] == ["crystal", "dna", "time_series"]
    assert summary["decoders"] == ["dna_expression", "text", "time_series"]
    # The training micro-batches run under the trainer's bf16 autocast, here on the
    # CPU; the text forward and the generation run in FP32 without autocast.
    assert summary["accelerator"] == {
        "device": "cpu",
        "mixed_precision": "bf16",
        "num_processes": 1,
    }


def test_the_text_route_is_the_chatml_conversation(selector_probe, tokenizer):
    summary, tensors = selector_probe
    assert tensors["text_ids"].shape == tensors["text_labels"].shape
    assert tensors["text_ids"].shape[0] == 1
    ids, labels = tensors["text_ids"][0].tolist(), tensors["text_labels"][0].tolist()

    def decode(tokens):
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    assert decode(ids) == TEXT_CONVERSATION_TEXT
    start = summary["generation"]["prompt_length"]
    assert decode(ids[:start]) == TEXT_PROMPT
    supervised = [index for index, label in enumerate(labels) if label != -100]
    end = start + len(supervised)
    assert supervised == list(range(start, end))
    assert decode(ids[start:end]) == TEXT_SUPERVISED
    assert decode(ids[end:]) == "\n"
    assert labels[start:end] == ids[start:end]


def test_text_loss_is_shifted_cross_entropy_over_the_assistant_span(selector_probe):
    import torch

    summary, tensors = selector_probe
    logits = tensors["text_logits"]
    assert logits.dtype == torch.float32
    assert tuple(logits.shape) == (*tensors["text_ids"].shape, VOCAB_SIZE)
    torch.testing.assert_close(logits, tensors["text_reference_logits"], rtol=1e-5, atol=1e-6)
    rows = logits[0].double()
    labels = tensors["text_labels"][0].tolist()
    # Position t - 1 predicts token t; only supervised targets count.
    terms = [
        float(torch.logsumexp(rows[t - 1], dim=0) - rows[t - 1, label])
        for t, label in enumerate(labels)
        if t > 0 and label != -100
    ]
    assert len(terms) == sum(label != -100 for label in labels)
    expected = sum(terms) / len(terms)
    assert summary["text_loss"] == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_bounded_greedy_generation_matches_a_naive_loop(selector_probe):
    generation = selector_probe[0]["generation"]
    end_of_text = PINNED_TOKEN_IDS["<|endoftext|>"]
    assert generation["eos_token_id"] == end_of_text
    assert len(generation["generated"]) == 4
    assert generation["generated"] == generation["naive"]
    assert end_of_text not in generation["generated"]
    # A near tie would make greedy decoding fragile; the smallest measured top-2
    # margin is 1.3e-4.
    assert min(generation["naive_margins"]) > 1e-5


def test_optimizer_groups_follow_the_freeze_policy(selector_probe):
    summary, _ = selector_probe
    assert [group["name"] for group in summary["groups"]] == [
        "connector",
        "decoders",
        "new_token_embeddings",
    ]
    groups = {group["name"]: group for group in summary["groups"]}
    projectors, decoders = _names(summary, "projectors."), _names(summary, "decoders.")
    assert (len(projectors), len(decoders)) == (19, 6)
    assert sorted(groups["connector"]["params"]) == projectors
    assert sorted(groups["decoders"]["params"]) == decoders
    assert groups["new_token_embeddings"]["params"] == [INPUT_TABLE, OUTPUT_TABLE]
    decay = {"connector": 0.01, "decoders": 0.01, "new_token_embeddings": 0.0}
    for name, group in groups.items():
        # Every group runs at training.lr_connector; the scheduler's linear warmup
        # starts the first step at 0.
        assert (group["initial_lr"], group["lr_at_construction"]) == (1e-4, 0.0)
        assert group["weight_decay"] == decay[name]
        assert (group["betas"], group["eps"]) == ([0.9, 0.999], 1e-8)
        assert group["amsgrad"] is False and group["maximize"] is False
    in_groups = [name for group in summary["groups"] for name in group["params"]]
    assert len(in_groups) == len(set(in_groups))
    trainable = {name for name, flag in summary["requires_grad"].items() if flag}
    assert set(in_groups) == trainable == {*projectors, *decoders, INPUT_TABLE, OUTPUT_TABLE}


def _frozen_rows():
    import torch

    mask = torch.ones(VOCAB_SIZE, dtype=torch.bool)
    mask[list(TRAINABLE_TOKEN_IDS)] = False
    return mask


def test_frozen_parameters_and_rows_stay_fixed(selector_probe):
    import torch

    summary, tensors = selector_probe
    before, grads, after = tensors["before"], tensors["grads"], tensors["after"]
    assert set(before) == set(grads) == set(after) == set(summary["requires_grad"])
    for name, flag in summary["requires_grad"].items():
        assert before[name].dtype == after[name].dtype == torch.float32, name
        if not flag:
            assert grads[name] is None, name
            assert torch.equal(before[name], after[name]), name
    frozen = _frozen_rows()
    for table in (INPUT_TABLE, OUTPUT_TABLE):
        assert tuple(before[table].shape) == (VOCAB_SIZE, TINY_WIDTH)
        assert int(torch.count_nonzero(grads[table][frozen])) == 0
        assert torch.equal(before[table][frozen], after[table][frozen])
        # Zero decay on these rows is visible: a decay of 0.01 at lr 1e-4 scales a
        # row by 1 - 1e-6, about 8 FP32 ulps, which moves nearly every entry.
        rows = before[table][frozen]
        moved = (rows * (1 - 1e-4 * 0.01) != rows).double().mean()
        assert float(moved) > 0.999


def test_only_trainable_rows_with_gradients_change(selector_probe):
    import torch

    summary, tensors = selector_probe
    before, grads, after = tensors["before"], tensors["grads"], tensors["after"]

    def rows(mask):
        return set(torch.nonzero(mask.any(dim=1)).flatten().tolist())

    present = set().union(*map(set, summary["micro_batch_token_ids"]))
    assert present & set(TRAINABLE_TOKEN_IDS) == {50296, 50297, 50306, 50307}
    # The interleaving merge in src/model.py drops the marker tokens' own input
    # embeddings: the <crystal_start> slot carries the projected crystal features
    # and <crystal_end> takes no slot. Only the ChatML markers' input rows train
    # here. Every unmasked output row gets a gradient through the softmax.
    expected = {INPUT_TABLE: {50306, 50307}, OUTPUT_TABLE: set(TRAINABLE_TOKEN_IDS)}
    for table, changed in expected.items():
        assert rows(grads[table] != 0) == changed
        assert rows(after[table] != before[table]) == changed


def test_the_first_update_is_one_adamw_step_at_the_configured_rates(selector_probe):
    import torch

    summary, tensors = selector_probe
    before, grads, after = tensors["before"], tensors["grads"], tensors["after"]
    decay = {"connector": 0.01, "decoders": 0.01, "new_token_embeddings": 0.0}
    lr, beta1, beta2, eps = 1e-4, 0.9, 0.999, 1e-8
    stepped = set()
    for group in summary["groups"]:
        for name in group["params"]:
            if grads[name] is None:
                assert torch.equal(before[name], after[name]), name
                continue
            stepped.add(name)
            p0, g = before[name].double(), grads[name].double()
            # One AdamW step from zero moments, with bias correction, in float64.
            m_hat = (1 - beta1) * g / (1 - beta1)
            v_hat = (1 - beta2) * g * g / (1 - beta2)
            expected = p0 * (1 - lr * decay[group["name"]]) - lr * m_hat / (v_hat.sqrt() + eps)
            # Measured max deviation: 3.0e-8, FP32 rounding of values near 1.0.
            actual = after[name].double()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=name)
            delta = (after[name] - before[name]).double()
            torch.testing.assert_close(delta, expected - p0, rtol=1e-5, atol=1e-6, msg=name)
    # Only the text and crystal-describe routes run: the time-series and DNA
    # projectors and decoders get no gradient, so AdamW leaves them untouched.
    assert stepped == {INPUT_TABLE, OUTPUT_TABLE, *_names(summary, "projectors.crystal.")}


def test_the_parameter_report_counts_each_module(selector_probe):
    summary, tensors = selector_probe
    before, flags = tensors["before"], summary["requires_grad"]
    report = summary["report"]
    names = [row["module"] for row in report]
    assert len(names) == len(set(names)) and names[-1] == "<all>"
    rows = {row["module"]: row for row in report}
    assert set(rows) == {
        "backbone",
        *(f"encoders.{name}" for name in ("crystal", "dna", "time_series")),
        *(f"projectors.{name}" for name in ("crystal", "dna", "time_series")),
        *(f"decoders.{name}" for name in ("dna_expression", "text", "time_series")),
        "<all>",
    }
    # Tiny OLMo: two untied 50308 x 16 tables; per layer q, k, v, o (16 x 16) and
    # gate, up, down (16 x 32); the layer norms have no parameters.
    table = VOCAB_SIZE * TINY_WIDTH
    layer = 4 * TINY_WIDTH * TINY_WIDTH + 3 * TINY_WIDTH * TINY_INTERMEDIATE
    backbone = 2 * table + TINY_LAYERS * layer
    assert backbone == 1_614_976
    assert sum(before[name].numel() for name in _names(summary, "backbone.")) == backbone
    masked_rows = 2 * len(TRAINABLE_TOKEN_IDS) * TINY_WIDTH
    assert rows["backbone"] == {
        "module": "backbone",
        "total": backbone,
        "requires_grad": 2 * table,
        "trainable": masked_rows,
        "active_per_forward": backbone,
    }
    for module in set(rows) - {"backbone", "<all>"}:
        params = _names(summary, f"{module}.")
        total = sum(before[name].numel() for name in params)
        grad = sum(before[name].numel() for name in params if flags[name])
        assert rows[module] == {
            "module": module,
            "total": total,
            "requires_grad": grad,
            "trainable": grad,
            "active_per_forward": 0 if total == 0 else "unavailable",
        }, module
    total = sum(tensor.numel() for tensor in before.values())
    grad = sum(before[name].numel() for name in before if flags[name])
    assert rows["<all>"] == {
        "module": "<all>",
        "total": total,
        "requires_grad": grad,
        "trainable": grad - 2 * table + masked_rows,
        "active_per_forward": "unavailable",
    }


def _assert_same_tensors(left, right, path="tensors"):
    import torch

    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor), path
        assert (left.dtype, left.shape) == (right.dtype, right.shape), path
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert isinstance(right, dict) and set(left) == set(right), path
        for key in left:
            _assert_same_tensors(left[key], right[key], f"{path}.{key}")
    else:
        assert left is None and right is None, path


def _copy(summary: dict) -> dict:
    return json.loads(json.dumps(summary))


def test_the_selector_and_the_launcher_cli_give_the_same_run(selector_probe, launcher_probe):
    selector, selector_tensors = selector_probe
    launcher, launcher_tensors = launcher_probe
    _assert_same_tensors(selector_tensors, launcher_tensors)
    assert selector["model_config"]["backend"] == "hf_ar"
    assert launcher["model_config"]["backend"] is None
    selector, launcher = _copy(selector), _copy(launcher)
    del selector["model_config"]["backend"], launcher["model_config"]["backend"]
    assert selector == launcher


def test_a_missing_checkpoint_fails_construction_without_a_fallback(missing_probe):
    failure = missing_probe["missing_checkpoint"]
    assert (failure["error"], failure["cause"]) == ("RuntimeError", "OSError")
    assert failure["message"].startswith(
        f"Could not load HF backbone '{MODEL_ID}' with local_files_only=True."
    )
    assert "Stage the model cache before launching" in failure["message"]
    # One attempt with the pinned ID, then a hard failure: no second loader, no
    # other backend and no tokenizer load.
    assert missing_probe["backbone_calls"] == [_expected_backbone_call()]
    assert missing_probe["tokenizer_calls"] == []
    assert missing_probe["model_config"]["backend"] == "hf_ar"


# ------------------------------------------------- the original PR #21 checkout

# Files that define the OLMo arm and that this branch must not change.
BASELINE_SAME_FILES = (
    "src/data/chatml.py",
    "src/decoders/lm_head.py",
    "src/data/alm_tasks.py",
    "src/data/collate.py",
    "src/training/freeze_policy.py",
    "src/training/trainer_zone_a.py",
    "src/data/hierarchical_mixture.py",
    "tools/_launch_common.py",
    LAUNCHER,
    CATALOG,
    "src/conf/model/prism_olmo_1b_omnimodal.yaml",
    MIXTURE,
    "src/conf/training/zone_a.yaml",
    *(f"{TOKENIZER_DIR}/{name}" for name in TOKENIZER_FILES),
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return result.stdout


@pytest.fixture(scope="module")
def baseline() -> Path:
    value = os.environ.get(BASELINE_ENV, "").strip()
    if not value:
        pytest.skip(
            f"BLOCKED: {BASELINE_ENV} is not set; it names a clean checkout of the PR #21 "
            "OLMo baseline"
        )
    path = Path(value)
    assert (path / LAUNCHER).is_file(), f"{BASELINE_ENV} does not name a PRISM checkout"
    return path


def test_the_original_pr21_checkout_gives_the_same_run(
    baseline, resolution, launcher_probe, tmp_path_factory
):
    state = ("status", "--porcelain", "--ignored=matching", "--untracked-files=all")
    before = (_git(baseline, "rev-parse", "HEAD"), _git(baseline, *state))
    assert _git(baseline, "status", "--porcelain", "--untracked-files=no") == ""

    for path in BASELINE_SAME_FILES:
        assert _sha256(baseline / path) == _sha256(REPO / path), path
    scratch = tmp_path_factory.mktemp("baseline_dry_run")
    result = _run([sys.executable, "-I", "-B", str(baseline / LAUNCHER), "--dry-run"], cwd=scratch)
    assert result.returncode == 0, result.stderr[-4000:]
    header, items = _parse_dry_run(result.stdout)
    assert (header, tuple(items)) == (DRY_RUN_HEADER, resolution.launcher_cli)
    overrides = (*resolution.launcher_cli, *PROBE_BOUNDARY)
    summary, tensors = _probe(tmp_path_factory, "baseline", overrides, repo=baseline, report=False)

    # Nothing was written into the baseline checkout, not even ignored files.
    assert (_git(baseline, "rev-parse", "HEAD"), _git(baseline, *state)) == before
    launcher, launcher_tensors = launcher_probe
    _assert_same_tensors(tensors, launcher_tensors)
    # The baseline predates the backend fields and the report; all else is equal.
    expected = _copy(launcher)
    expected["model_config"].update(backend="<absent>", backend_contract_version="<absent>")
    expected["report"] = None
    assert summary == expected


# ---------------------------------------------------------------- reference runner


@pytest.fixture(scope="module")
def runner(resolution):
    return ref.OlmoPr21ReferenceRunner(ref.ReferenceRunInputs(resolution=resolution))


def test_the_runner_marks_every_model_backed_output_blocked(runner):
    assert ref.PHASE0_OLMO_ROUTES == (*TASKS, "text_lm")
    status = runner.output_status()
    assert tuple(status) == REFERENCE_OUTPUTS
    for name, value in status.items():
        if name in OFFLINE_OUTPUTS:
            assert value == "offline", name
        else:
            assert value.startswith("BLOCKED:"), name
            assert "Phase 0 six-route OLMo probe" in value, name


def test_the_runner_offline_outputs(runner, resolution):
    run = runner.launcher_dry_run()
    assert (run.variant, run.preset, run.preflight_ok) == (VARIANT, PRESET, True)
    assert run.cli == resolution.launcher_cli
    composed = json.loads(json.dumps(_compose(resolution.hydra_cli), default=str))
    config = runner.resolved_config()
    assert config == composed
    assert (config["model"]["backend"], config["model"]["backbone_revision"]) == ("hf_ar", REVISION)
    assert config["exp"]["id"] == SELECTOR
    record = runner.tokenizer_and_template()
    assert record["template"] == {
        "path": "src/data/chatml.py",
        "sha256": _sha256(REPO / "src/data/chatml.py"),
    }
    assert record["tokenizer"]["path"] == TOKENIZER_DIR
    assert record["tokenizer"]["file_sha256"] == TOKENIZER_FILES
    assert record["tokenizer"]["vocab_sha256"] == VOCAB_SHA256
    assert runner.trainable_rows() == dict(zip(TRAINABLE_TOKENS, TRAINABLE_TOKEN_IDS, strict=True))
    assert runner.learning_rates() == {
        "learning_rate": 5e-5,
        "lr_connector": 1e-4,
        "weight_decay": 0.01,
        "groups": {
            "connector": {"lr": 1e-4, "weight_decay": 0.01},
            "decoders": {"lr": 1e-4, "weight_decay": 0.01},
            "new_token_embeddings": {"lr": 1e-4, "weight_decay": 0.0},
        },
        "source": "configured; the optimizer's groups are recorded by the reference run",
    }


def test_the_configured_rates_are_the_optimizer_groups(runner, selector_probe):
    recorded = {
        group["name"]: {"lr": group["initial_lr"], "weight_decay": group["weight_decay"]}
        for group in selector_probe[0]["groups"]
    }
    assert recorded == runner.learning_rates()["groups"]


@pytest.mark.parametrize("output", sorted(set(REFERENCE_OUTPUTS) - OFFLINE_OUTPUTS))
def test_model_backed_outputs_are_blocked_not_synthesized(runner, output):
    assert len(set(REFERENCE_OUTPUTS) - OFFLINE_OUTPUTS) == 7
    with pytest.raises(NotImplementedError, match=r"^BLOCKED: .*Phase 0 six-route OLMo probe"):
        getattr(runner, output)()


@pytest.mark.parametrize(
    "routes",
    [TASKS, ("text_lm", *TASKS), (*TASKS, "text_lm", "siglip2"), (*TASKS[:5], "text_lm")],
)
def test_the_runner_needs_the_six_routes_and_the_text_replay(resolution, routes):
    with pytest.raises(ref.OlmoPr21PinError, match="the OLMo reference routes are"):
        ref.OlmoPr21ReferenceRunner(ref.ReferenceRunInputs(resolution=resolution, routes=routes))
