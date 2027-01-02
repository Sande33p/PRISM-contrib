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
import re
import shutil
import subprocess
import sys
import textwrap
import types
import unicodedata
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
LAUNCHER = "applications/omnimodal/launch_omnimodal.py"
CATALOG = "experiments/omnimodal_training.yaml"
REPORT_MODULE = "src.benchmark.olmo_reference"
SNAPSHOT_ENV = "PRISM_OLMO_SNAPSHOT"
BASELINE_ENV = "PRISM_OLMO_BASELINE_DIR"
# The PR #21 commit the OLMo baseline checkout must be at.
BASELINE_REVISION = "5dd4ee92452f80dd633a69b32314a0d71b30c411"
BINDING_KEY = "model.backbone_snapshot"
# Checkpoint statuses. A check that skips the shard digests is planning
# evidence only; only an admission (every file hashed, the load bound) runs.
PLANNING_ONLY = (
    "PLANNING ONLY: sizes, git blob IDs and safetensors headers match the pins, but the "
    "weight shards were not hashed; this is incomplete evidence and admits no reference run"
)
VERIFIED = "verified: every pinned file, weight shards included, matches its digest"
ADMITTED = "admitted: every pinned file hashed; every backbone load bound to it"
SNAPSHOT_PLACEHOLDER = f"<{SNAPSHOT_ENV}>"

SELECTOR = "olmo_pr21_ar"
THREE_ARM_SELECTOR = "pr21_three_arm"
MODEL_ID = "allenai/OLMo-1B-0724-hf"
REVISION = "d7cbab742d80589e714b1a2d7f838dcd21cbe143"
REPO_DIR = "models--allenai--OLMo-1B-0724-hf"
TOKENIZER_DIR = "tokenizers/prism-olmo-1b-omnimodal"
EXPERIMENT = "PRISM-OMNIMODAL-1B"
VARIANT = "PRISM-OMNIMODAL-1B-FROZEN"
MODEL_PRESET = "prism_olmo_1b_omnimodal"
PRESET = "joint_6task_tulu3"
MIXTURE = "src/conf/data/omnimodal_mixture.yaml"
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
)
TRAINABLE_TOKEN_IDS = (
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
)
# mask_modality_output_logits: the input-only modality markers of the preset, whose
# output logits are -inf; none of them is a trainable row any more.
MASKED_MARKER_IDS = tuple(
    PINNED_TOKEN_IDS[name]
    for name in (
        "<ts>",
        "<ts/>",
        "<dna_ref_start>",
        "<dna_ref_end>",
        "<dna_var_start>",
        "<dna_var_end>",
        "<crystal_start>",
        "<crystal_end>",
    )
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
    "data.mixture_config=src/conf/data/omnimodal_mixture.yaml",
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
    "applications/omnimodal/launch_omnimodal.py",
    "tools/_launch_common.py",
    "experiments/omnimodal_training.yaml",
    "src/conf/config.yaml",
    "src/conf/model/prism_olmo_1b_omnimodal.yaml",
    "src/conf/training/zone_a.yaml",
    "src/conf/exp/olmo_pr21_ar.yaml",
    "src/conf/data/omnimodal_mixture.yaml",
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


def _sha256_stream(path: Path) -> str:
    """sha256 of a large file, read in 16 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def test_the_private_record_is_the_exact_resolution(resolution):
    record = resolution.private_record()
    text = json.dumps(record, sort_keys=True)
    assert json.loads(text) == record
    assert str(REPO) not in text
    assert record["selector"] == SELECTOR
    # Exact: the executable CLI and config as composed, site defaults included.
    assert record["launcher_cli"] == list(resolution.launcher_cli)
    assert record["hydra_cli"] == list(resolution.hydra_cli)
    assert record["composed_config_json"] == resolution.composed_config_json
    assert (
        record["composed_config_sha256"]
        == hashlib.sha256(resolution.composed_config_json.encode("utf-8")).hexdigest()
    )


# A path start, as the test sees it: '/' or '~/' at the start or after a separator,
# not part of '//' (a URL).
LOOKS_ABSOLUTE = re.compile(r"(?:^|[\s=,:;'\"(\[{])~?/(?!/)")


def _site_defaults(cli) -> dict[str, str]:
    """The absolute ``${oc.env:VAR,<default>}`` defaults of the launcher's site items."""
    defaults = {}
    for item in cli:
        key, value = item.split("=", 1)
        if key in SITE_ROOT_ITEMS:
            prefix = f"${{oc.env:{SITE_ROOT_ITEMS[key]},"
            assert value.startswith(prefix) and value.endswith("}"), item
            defaults[key] = value[len(prefix) : -1]
    return defaults


def _dig(config: dict, dotted: str):
    node = config
    for part in dotted.split("."):
        node = node[part]
    return node


def _leaves(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, (*path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _leaves(value, (*path, index))
    else:
        yield path, node


def test_the_public_record_redacts_every_site_path(tmp_path):
    run_dir = tmp_path / "run"
    extras = ("wandb.project=prism-bench", f"hydra.run.dir={run_dir}")
    resolved = _resolve(extra_overrides=extras)
    private = resolved.private_record()
    public = resolved.public_record()

    defaults = _site_defaults(resolved.launcher_cli)
    assert set(defaults) == set(SITE_ROOT_ITEMS)
    assert all(LOOKS_ABSOLUTE.match(value) for value in defaults.values())

    def published(item: str) -> str:
        key = item.split("=", 1)[0]
        if key in SITE_ROOT_ITEMS:
            return f"{key}=${{oc.env:{SITE_ROOT_ITEMS[key]},<site-default>}}"
        if key == "hydra.run.dir":
            return "hydra.run.dir=<private-path>"
        return item

    assert public["launcher_cli"] == [published(item) for item in resolved.launcher_cli]
    assert public["hydra_cli"] == [published(item) for item in resolved.hydra_cli]
    assert public["extra_overrides"] == [
        "wandb.project=prism-bench",
        "hydra.run.dir=<private-path>",
    ]
    # The exact config is not published; its redacted copy and both digests are.
    assert set(private) - set(public) == {"composed_config_json", "composed_config_sha256"}
    assert set(public) - set(private) == {
        "public_config_json",
        "public_config_sha256",
        "private_config_sha256",
    }
    shown = public["public_config_json"]
    assert public["public_config_sha256"] == hashlib.sha256(shown.encode("utf-8")).hexdigest()
    assert (
        public["private_config_sha256"]
        == hashlib.sha256(resolved.composed_config_json.encode("utf-8")).hexdigest()
    )
    assert public["public_config_sha256"] != public["private_config_sha256"]

    exact, redacted = json.loads(resolved.composed_config_json), json.loads(shown)
    for key, env in SITE_ROOT_ITEMS.items():
        assert _dig(exact, key) == f"${{oc.env:{env},{defaults[key]}}}"
        assert _dig(redacted, key) == f"${{oc.env:{env},<site-default>}}"
    exact_leaves, redacted_leaves = dict(_leaves(exact)), dict(_leaves(redacted))
    assert set(exact_leaves) == set(redacted_leaves)
    for path, value in redacted_leaves.items():
        if value != exact_leaves[path]:
            assert isinstance(value, str), path
            assert "<site-default>" in value or "<private-path>" in value, path
        assert not (isinstance(value, str) and LOOKS_ABSOLUTE.search(value)), path

    text = json.dumps(public)
    for secret in (*defaults.values(), str(run_dir), str(tmp_path), str(REPO), str(Path.home())):
        assert secret not in text
    # Redaction is for the export only: the exact record is unchanged.
    assert f"hydra.run.dir={run_dir}" in private["hydra_cli"]
    assert resolved.private_record() == private


def test_json_held_in_a_config_string_is_redacted_leaf_by_leaf(resolution):
    # Parsed, redacted and serialized again, so the published string is still
    # JSON. Text substitution would also eat the escaped quote that ends the
    # path in the JSON inside it.
    inner = json.dumps({"dir": "/site/inner"})
    note = {"dir": "/site/run", "env": ["${oc.env:PRISM_X,/site/x}"], "inner": inner, "n": 1}
    exact = json.dumps({**json.loads(resolution.composed_config_json), "note": json.dumps(note)})
    held = dataclasses.replace(
        resolution,
        composed_config_json=exact,
        composed_config_sha256=hashlib.sha256(exact.encode("utf-8")).hexdigest(),
    )
    published = json.loads(json.loads(held.public_record()["public_config_json"])["note"])
    assert json.loads(published.pop("inner")) == {"dir": "<private-path>"}
    assert published == {
        "dir": "<private-path>",
        "env": ["${oc.env:PRISM_X,<site-default>}"],
        "n": 1,
    }
    assert held.private_record()["composed_config_json"] == exact


@pytest.mark.parametrize(
    ("record", "where"),
    [
        ({"config": json.dumps({"a": {"b": "/site/x"}})}, r"\$\.config<json>\.a\.b"),
        ({"extra_overrides": ["hydra.run.dir=/site/run"]}, r"\$\.extra_overrides\[0\]"),
        ({"cli": ["data.alm_root=${oc.env:PRISM_ALM_ROOT,/site/alm}"]}, r"\$\.cli\[0\]"),
        ({"note": "see ~/runs"}, r"\$\.note"),
        ({"/site/key": 1}, r"\$\.<key 0>"),
        ({"a": [{"b": "x=/site/y"}]}, r"\$\.a\[0\]\.b"),
    ],
)
def test_the_publication_gate_finds_a_private_path_anywhere(record, where):
    with pytest.raises(ref.OlmoPr21PublicationError, match=where) as caught:
        ref.check_publishable(record)
    assert "/site" not in str(caught.value) and "~/" not in str(caught.value)


def test_the_publication_gate_finds_private_roots_inside_tokens():
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.a"):
        ref.check_publishable({"a": "abc/site/data/x"}, private_roots={"/site/data"})
    ref.check_publishable({"a": "abc/site/data/x"})
    for root in (REPO, Path.home()):
        with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.a"):
            ref.check_publishable({"a": f"x{root}"})


def test_the_publication_gate_passes_public_values():
    ref.check_publishable(
        {
            "relative": ["outputs/olmo", "src/conf/data/omnimodal_mixture.yaml"],
            "site": "${oc.env:HF_HOME,<site-default>}/intern-s2-preview-397b-timeseries",
            "url": "https://huggingface.co/allenai/OLMo-1B-0724-hf",
            "placeholders": ["<private-path>", SNAPSHOT_PLACEHOLDER],
            "plain": [1, 2.5, None, True],
        }
    )


def test_an_unredacted_record_is_not_published(monkeypatch, resolution):
    monkeypatch.setattr(ref, "_redact_text", lambda text, named: text)
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.launcher_cli\["):
        resolution.public_record()


# Site locations with more than one leading slash or a URI scheme (PRI-152), and
# their redaction, written by hand: a scheme other than http or https stays as a
# label and the location after it becomes <private-path>. s3: and gs: name
# storage a run reads or writes, so they are site locations too, not public URLs.
SITE_LOCATIONS = (
    ("//site/private/run", "<private-path>"),
    ("///site/private/run", "<private-path>"),
    ("file:///site/private/run", "file:<private-path>"),
    ("file:/site/private/run", "file:<private-path>"),
    ("file://localhost/site/private/run", "file:<private-path>"),
    ("s3://bucket/private/run", "s3:<private-path>"),
    ("gs://bucket/private/run", "gs:<private-path>"),
)
LOCATIONS = tuple(location for location, _ in SITE_LOCATIONS)


def _in_every_context(location: str) -> tuple[str, ...]:
    """Run-plumbing extras that hold ``location`` in each place a path can be."""
    return (
        f"hydra.run.dir={location}",
        f"hydra.sweep.dir='{location}'",
        f"hydra.sweep.subdir='a,{location}'",
        f"wandb.project=${{oc.env:PRISM_RUN_ROOT,{location}}}",
        f'wandb.entity="dir={location}"',
        f'wandb.mode=\'{{"dir": "{location}"}}\'',
    )


@pytest.mark.parametrize(("location", "redacted"), SITE_LOCATIONS)
def test_the_public_record_redacts_every_spelling_of_a_site_location(location, redacted):
    extras = _in_every_context(location)
    resolved = _resolve(extra_overrides=extras)
    public = resolved.public_record()
    shown = [
        f"hydra.run.dir={redacted}",
        f"hydra.sweep.dir='{redacted}'",
        f"hydra.sweep.subdir='a,{redacted}'",
        "wandb.project=${oc.env:PRISM_RUN_ROOT,<site-default>}",
        f'wandb.entity="dir={redacted}"',
        f'wandb.mode=\'{{"dir": "{redacted}"}}\'',
    ]
    assert public["extra_overrides"] == shown
    assert public["hydra_cli"][-len(shown) :] == shown
    wandb = json.loads(public["public_config_json"])["wandb"]
    assert wandb["project"] == "${oc.env:PRISM_RUN_ROOT,<site-default>}"
    assert wandb["entity"] == f"dir={redacted}"
    assert json.loads(wandb["mode"]) == {"dir": redacted}
    ref.check_publishable(public)
    assert "private/run" not in json.dumps(public)
    # The exact record keeps every value as it was given.
    private = resolved.private_record()
    assert private["extra_overrides"] == list(extras)
    assert private["hydra_cli"][-len(extras) :] == list(extras)
    exact = json.loads(private["composed_config_json"])["wandb"]
    assert (exact["project"], exact["entity"], exact["mode"]) == (
        f"${{oc.env:PRISM_RUN_ROOT,{location}}}",
        f"dir={location}",
        f'{{"dir": "{location}"}}',
    )


@pytest.mark.parametrize(("location", "redacted"), SITE_LOCATIONS)
def test_a_config_leaf_holding_a_site_location_is_redacted(resolution, location, redacted):
    note = {
        "whole": location,
        "quoted": f"'{location}'",
        "after": [f"dir={location}", f"a,{location}"],
        "env": f"${{oc.env:PRISM_X,{location}}}",
        "json": json.dumps({"inner": {"dir": location}}),
    }
    exact = json.dumps({**json.loads(resolution.composed_config_json), "note": note})
    held = dataclasses.replace(
        resolution,
        composed_config_json=exact,
        composed_config_sha256=hashlib.sha256(exact.encode("utf-8")).hexdigest(),
    )
    public = held.public_record()
    published = json.loads(public["public_config_json"])["note"]
    assert json.loads(published.pop("json")) == {"inner": {"dir": redacted}}
    assert published == {
        "whole": redacted,
        "quoted": f"'{redacted}'",
        "after": [f"dir={redacted}", f"a,{redacted}"],
        "env": "${oc.env:PRISM_X,<site-default>}",
    }
    ref.check_publishable(public)
    assert held.private_record()["composed_config_json"] == exact


def test_public_urls_and_placeholders_pass_the_public_record_unchanged():
    extras = (
        "hydra.run.dir=https://huggingface.co/allenai/OLMo-1B-0724-hf",
        "hydra.sweep.dir='http://localhost:8080/v1/models?limit=2&sort=name#top'",
        "hydra.sweep.subdir='<private-path>'",
        "hydra.job.name='<PRISM_OLMO_SNAPSHOT>'",
        "hydra.output_subdir='<site-default>'",
        "wandb.project=${oc.env:PRISM_RUN_URL,https://example.org:8443/a/b}",
        "wandb.entity=\"${oc.env:PRISM_RUN_URL,'https://example.org/a?x=1&y=two'}\"",
        "wandb.mode=${oc.env:PRISM_WANDB_MODE,'<site-default>'}",
    )
    resolved = _resolve(extra_overrides=extras)
    public = resolved.public_record()
    assert public["extra_overrides"] == list(extras)
    assert public["hydra_cli"][-len(extras) :] == list(extras)
    wandb = json.loads(public["public_config_json"])["wandb"]
    assert (wandb["project"], wandb["entity"], wandb["mode"]) == (
        "${oc.env:PRISM_RUN_URL,https://example.org:8443/a/b}",
        "${oc.env:PRISM_RUN_URL,'https://example.org/a?x=1&y=two'}",
        "${oc.env:PRISM_WANDB_MODE,'<site-default>'}",
    )
    ref.check_publishable(public)

    # The redacted forms themselves, which Hydra cannot compose, held in the config.
    note = {
        "placeholders": [
            "<private-path>",
            "<site-default>",
            SNAPSHOT_PLACEHOLDER,
            "${oc.env:PRISM_RUN_ROOT,<site-default>}",
            "file:<private-path>",
        ],
        "urls": ["HTTPS://Example.org:443/A/b?c=d", "see <http://example.org/a>, then"],
    }
    exact = json.dumps({**json.loads(resolved.composed_config_json), "note": note})
    held = dataclasses.replace(
        resolved,
        composed_config_json=exact,
        composed_config_sha256=hashlib.sha256(exact.encode("utf-8")).hexdigest(),
    )
    shown = held.public_record()
    assert json.loads(shown["public_config_json"])["note"] == note
    ref.check_publishable(shown)


@pytest.mark.parametrize(
    "value",
    [
        "https://huggingface.co/allenai/OLMo-1B-0724-hf",
        "HTTPS://Example.org:443/A/b?c=d",
        "http://localhost:8080/v1/models?limit=2&sort=name#top",
        "see <https://example.org/a>, then http://example.org:80/b",
        "${oc.env:PRISM_RUN_URL,https://example.org:8443/a/b}",
        "${oc.env:PRISM_RUN_ROOT,<site-default>}",
        "<private-path>",
        "<site-default>",
        SNAPSHOT_PLACEHOLDER,
        "file:<private-path>",
        json.dumps({"url": "https://example.org/a?b=c", "dir": "<private-path>"}),
    ],
)
def test_the_publication_gate_passes_public_urls_and_placeholders(value):
    ref.check_publishable({"value": value, "after": [f"x={value}", f"a,{value}"]})


def _unsanitized_records(location: str) -> list[tuple[dict, str]]:
    """Records that hold ``location`` unredacted, each with where it is."""
    return [
        ({"value": location}, r"\$\.value"),
        ({"extra_overrides": [f"hydra.run.dir={location}"]}, r"\$\.extra_overrides\[0\]"),
        ({"cli": [f"data.alm_root=${{oc.env:PRISM_ALM_ROOT,{location}}}"]}, r"\$\.cli\[0\]"),
        ({"a": [{"b": f"x=a,{location}"}]}, r"\$\.a\[0\]\.b"),
        ({"note": f"see '{location}'"}, r"\$\.note"),
        ({"note": f'see "{location}"'}, r"\$\.note"),
        ({"config": json.dumps({"a": {"b": location}})}, r"\$\.config<json>\.a\.b"),
        ({location: 1}, r"\$\.<key 0>"),
    ]


@pytest.mark.parametrize("location", LOCATIONS)
def test_the_publication_gate_refuses_every_spelling_of_a_site_location(location):
    for record, where in _unsanitized_records(location):
        with pytest.raises(ref.OlmoPr21PublicationError, match=where) as caught:
            ref.check_publishable(record)
        assert "private/run" not in str(caught.value), record


@pytest.mark.parametrize(
    "value",
    [
        "run//site/private/run",
        "${oc.env:PRISM_RUN_ROOT}//site/private/run",
        "xhttps://site/private/run",
        "https:///site/private/run",
    ],
)
def test_the_publication_gate_fails_closed_on_any_other_doubled_slash(value):
    # No path starts in the first two; the last two are not http or https URLs.
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.a") as caught:
        ref.check_publishable({"a": value})
    assert "private/run" not in str(caught.value)


def test_a_doubled_slash_the_sanitizer_leaves_is_not_published():
    extras = ("hydra.run.dir=${oc.env:PRISM_RUN_ROOT}//site/private/run",)
    resolved = _resolve(extra_overrides=extras)
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.extra_overrides\[0\]") as caught:
        resolved.public_record()
    assert "private/run" not in str(caught.value)
    assert resolved.private_record()["extra_overrides"] == list(extras)


@pytest.mark.parametrize("location", LOCATIONS)
def test_a_site_location_the_sanitizer_misses_is_not_published(monkeypatch, resolution, location):
    redact = ref._redact_text
    monkeypatch.setattr(
        ref, "_redact_text", lambda text, named: text if location in text else redact(text, named)
    )
    held = dataclasses.replace(resolution, extra_overrides=(f"hydra.run.dir={location}",))
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.extra_overrides\[0\]") as caught:
        held.public_record()
    # Only the missed value is refused: every other site path was redacted.
    assert "launcher_cli" not in str(caught.value) and "private/run" not in str(caught.value)


def _holding(resolution, note):
    """``resolution`` with ``note`` added to its exact composed config."""
    exact = json.dumps({**json.loads(resolution.composed_config_json), "note": note})
    return dataclasses.replace(
        resolution,
        composed_config_json=exact,
        composed_config_sha256=hashlib.sha256(exact.encode("utf-8")).hexdigest(),
    )


def _refused_everywhere(value: str) -> None:
    for record, where in _unsanitized_records(value):
        with pytest.raises(ref.OlmoPr21PublicationError, match=where) as caught:
            ref.check_publishable(record)
        assert "private/run" not in str(caught.value), record


@pytest.mark.parametrize(
    ("value", "redacted"),
    [
        # The values PRI-158 shows passing the gate and the export unredacted.
        ("https://example.org/a?//site/private/run", "https://example.org/a?<private-path>"),
        ("https://example.org/a#///site/private/run", "https://example.org/a#<private-path>"),
        (
            "https://example.org/a?ok=1&/site/private/run",
            "https://example.org/a?ok=1&<private-path>",
        ),
    ],
)
def test_a_site_path_in_a_public_urls_query_or_fragment_is_not_published(value, redacted):
    # Only an http or https URL's scheme, authority and path are public.
    extras = (f"wandb.entity='{value}'",)
    resolved = _resolve(extra_overrides=extras)
    public = resolved.public_record()
    assert public["extra_overrides"] == [f"wandb.entity='{redacted}'"]
    assert public["hydra_cli"][-1] == f"wandb.entity='{redacted}'"
    assert json.loads(public["public_config_json"])["wandb"]["entity"] == redacted
    ref.check_publishable(public)
    assert "private/run" not in json.dumps(public)
    _refused_everywhere(value)
    private = resolved.private_record()
    assert private["extra_overrides"] == list(extras)
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == value


# A location after a URL's ?, # or &, written by hand: each URL keeps its
# scheme, authority and path, and the location becomes <private-path>.
QUERY_SITE_PATHS = tuple(
    (f"{url}{after}{lead}site/private/run", f"{url}{after}<private-path>")
    for url in ("https://example.org/a", "HTTP://example.org", "https://[2001:db8::1]:8443/a")
    for after in ("?", "#", "?&", "?ok=1&", "#a=b&")
    for lead in ("/", "//", "///", "~/")
)


@pytest.mark.parametrize(("value", "redacted"), QUERY_SITE_PATHS)
def test_a_location_after_a_urls_query_or_fragment_is_redacted_and_refused(
    resolution, value, redacted
):
    note = {
        "whole": value,
        "quoted": f"'{value}'",
        "after": [f"dir={value}", f"a,{value}"],
        "env": f"${{oc.env:PRISM_X,{value}}}",
        "json": json.dumps({"inner": {"url": value}}),
    }
    held = _holding(resolution, note)
    public = held.public_record()
    published = json.loads(public["public_config_json"])["note"]
    assert json.loads(published.pop("json")) == {"inner": {"url": redacted}}
    assert published == {
        "whole": redacted,
        "quoted": f"'{redacted}'",
        "after": [f"dir={redacted}", f"a,{redacted}"],
        "env": f"${{oc.env:PRISM_X,{redacted}}}",
    }
    ref.check_publishable(public)
    assert "private/run" not in json.dumps(public)
    _refused_everywhere(value)
    assert json.loads(held.private_record()["composed_config_json"])["note"] == note


@pytest.mark.parametrize(
    "url",
    [
        # Bracketed IPv6 hosts (PRI-158), with a port, user info, an IPv4 tail,
        # an RFC 6874 zone ID and upper case.
        "https://[2001:db8::1]:8443/a",
        "http://[::1]/",
        "https://[::1]:8080/v1/models?limit=2&sort=name#top",
        "https://user@[2001:db8::1]:8443/a/b?x=1#top",
        "https://[::ffff:192.0.2.1]/a",
        "https://[fe80::1%25eth0]:8443/a",
        "HTTPS://[2001:DB8::1]/A",
        # Ordinary queries and fragments.
        "https://example.org/a?x=1&y=2#top",
        "https://example.org/search?q=a/b&lang=en#part-2",
        "https://example.org?x=1",
        "http://example.org#top",
    ],
)
def test_a_public_url_with_a_query_or_an_ipv6_host_is_published_unchanged(resolution, url):
    extras = (
        f"hydra.run.dir='{url}'",
        f"wandb.project=\"${{oc.env:PRISM_RUN_URL,'{url}'}}\"",
        f'wandb.entity="dir={url}"',
    )
    resolved = _resolve(extra_overrides=extras)
    public = resolved.public_record()
    assert public["extra_overrides"] == list(extras)
    assert public["hydra_cli"][-len(extras) :] == list(extras)
    wandb = json.loads(public["public_config_json"])["wandb"]
    assert (wandb["project"], wandb["entity"]) == (
        f"${{oc.env:PRISM_RUN_URL,'{url}'}}",
        f"dir={url}",
    )
    ref.check_publishable(public)
    note = {"whole": url, "after": [f"x={url}", f"a,{url}", f"see <{url}>, then"]}
    shown = _holding(resolution, note).public_record()
    assert json.loads(shown["public_config_json"])["note"] == note
    ref.check_publishable(shown)
    ref.check_publishable({"value": url, **note})


@pytest.mark.parametrize(
    ("value", "redacted"),
    [
        # A bracketed host outside an http or https URL is no exemption.
        ("xhttps://[2001:db8::1]/site/private/run", "xhttps:<private-path>"),
        ("file://[2001:db8::1]/site/private/run", "file:<private-path>"),
        ("s3://[2001:db8::1]/private/run", "s3:<private-path>"),
        ("//[2001:db8::1]/site/private/run", "<private-path>"),
        # Not an IPv6 address: too few groups, IPvFuture, IPv4, a zone ID
        # without its %25.
        ("https://[1:2]/site/private/run", "https:<private-path>"),
        ("https://[v1.x]/site/private/run", "https:<private-path>"),
        ("https://[192.0.2.1]/site/private/run", "https:<private-path>"),
        ("https://[fe80::1%eth0]/site/private/run", "https:<private-path>"),
    ],
)
def test_a_bracketed_host_outside_a_public_url_is_a_site_location(resolution, value, redacted):
    note = {"whole": value, "quoted": f"'{value}'", "after": [f"dir={value}", f"a,{value}"]}
    held = _holding(resolution, note)
    public = held.public_record()
    assert json.loads(public["public_config_json"])["note"] == {
        "whole": redacted,
        "quoted": f"'{redacted}'",
        "after": [f"dir={redacted}", f"a,{redacted}"],
    }
    ref.check_publishable(public)
    assert "private/run" not in json.dumps(public)
    _refused_everywhere(value)
    assert json.loads(held.private_record()["composed_config_json"])["note"] == note


# PRI-160 (round q). The privacy matrix's sentinel path: 'zq7' is in each of its
# segments and in no placeholder, so a public record holding 'zq7' holds part
# of it ('<private-path>' holds the word 'private', so that word cannot tell).
SENTINEL = "/zq7site/zq7private/zq7run"
# Authorities that are not public: user info before a bracketed host that is
# not an IPv6 address (SF-160-1), with its bracket closed or not, and a host
# name that runs into '=~' or '&~' (SF-160-2).
NOT_PUBLIC_AUTHORITIES = (
    "user@[1:2]",
    "user:pass@[192.0.2.1]",
    "user@[v1.x]",
    "user@[fe80::1%eth0]",
    "[1:2]",
    "[192.0.2.1]",
    "[v1.x]",
    "[fe80::1%eth0]",
    "user@[1:2",
    "user:pass@[2001:db8::1",
    "[v1.x",
    "example.org=~",
    "example.org&~",
    "user@example.org=~",
    "user:pass@example.org:8443&~",
)
# Each authority under each scheme, and under none: only the scheme is left,
# and the rest of the token is a site path as a whole, so as an
# ${oc.env:VAR,default} default it is <site-default>.
AUTHORITY_LEAKS = tuple(
    (f"{scheme}//{authority}{SENTINEL}", f"{scheme}<private-path>", "<site-default>")
    for authority in NOT_PUBLIC_AUTHORITIES
    for scheme in ("http:", "https:", "HTTPS:", "file:", "s3:", "")
)
# The operator's other leaks and round p's query and fragment cases, with the
# export and the ${oc.env:VAR,default} default's export written out.
OTHER_LEAKS = (
    # A bracket inside a location does not end it; one at its end that it did
    # not open is given back.
    ("x=/zq7site/a]/zq7private/zq7run", "x=<private-path>", "x=<private-path>"),
    ("x=/zq7site/a)/zq7private/zq7run", "x=<private-path>", "x=<private-path>"),
    ("x=/zq7site/a}/zq7private/zq7run", "x=<private-path>", "x=<private-path>"),
    ("x=/(zq7site)/zq7private/zq7run", "x=<private-path>", "x=<private-path>"),
    (
        "[/zq7site/a,/zq7site/b]",
        "[<private-path>,<private-path>]",
        "[<private-path>,<private-path>]",
    ),
    ("f(/zq7site/zq7private/zq7run)", "f(<private-path>)", "f(<private-path>)"),
    ("{k: /zq7site/zq7private/zq7run}", "{k: <private-path>}", "{k: <private-path>}"),
    (
        "https://example.org/a=/zq7site/a]/zq7private/zq7run",
        "https://example.org/a=<private-path>",
        "https://example.org/a=<private-path>",
    ),
    (
        "https://example.org/a?x=[/zq7site/a]/zq7private/zq7run]",
        "https://example.org/a?x=[<private-path>]",
        "https://example.org/a?x=[<private-path>]",
    ),
    # A valid IPv6 host is public only after http or https.
    ("file://user@[::1]/zq7site/zq7private/zq7run", "file:<private-path>", "<site-default>"),
    ("s3://user@[2001:db8::1]:8443" + SENTINEL, "s3:<private-path>", "<site-default>"),
    ("//user@[::1]/zq7site/zq7private/zq7run", "<private-path>", "<site-default>"),
    # A URL in a public URL's path, its authority not public.
    (
        "https://example.org/web/https://user@[1:2]" + SENTINEL,
        "https://example.org/web/https:<private-path>",
        "https://example.org/web/https:<private-path>",
    ),
    # A JSON escape in a host name must be a letter or digit ('\u003d' is '=').
    ("https://example.org\\u003d~" + SENTINEL, "https:<private-path>", "<site-default>"),
)
# Round p's locations in a public URL's path, query and fragment.
EXAMPLE_URL = "https://example.org/a"
URL_LEAKS = tuple(
    (f"{EXAMPLE_URL}{after}{lead}{SENTINEL[1:]}", f"{EXAMPLE_URL}{after}<private-path>")
    for after, leads in (("=", ("/", "~/")), ("?", ("/", "//")), ("#", ("///", "~/")))
    for lead in leads
) + tuple(
    (f"{EXAMPLE_URL}{after}{SENTINEL}", f"{EXAMPLE_URL}{after}<private-path>")
    for after in ("?ok=1&", "#a=b&", "?&")
)
PRIVACY_MATRIX = (
    AUTHORITY_LEAKS + OTHER_LEAKS + tuple((value, out, out) for value, out in URL_LEAKS)
)


def _published_as(value: str, shown: str, env_default: str) -> dict:
    """Check that ``value`` is published as ``shown`` in every context; return the record.

    The contexts: a ``wandb.entity`` override (the extras, the CLI and the
    config), a config leaf, a nested config leaf, JSON held in a config string
    and an ``${oc.env:VAR,default}`` default, which is published with
    ``env_default``. The private record keeps them all exactly.
    """
    note = {
        "whole": value,
        "nested": {"a": [{"b": f"dir={value}"}]},
        "json": json.dumps({"inner": {"url": value}}),
        "env": f"${{oc.env:PRISM_X,{value}}}",
    }
    held = _holding(_resolve(extra_overrides=(f"wandb.entity='{value}'",)), note)
    public = held.public_record()
    ref.check_publishable(public)
    assert public["extra_overrides"] == [f"wandb.entity='{shown}'"]
    assert public["hydra_cli"][-1] == f"wandb.entity='{shown}'"
    config = json.loads(public["public_config_json"])
    assert config["wandb"]["entity"] == shown
    published = config["note"]
    assert json.loads(published.pop("json")) == {"inner": {"url": shown}}
    assert published == {
        "whole": shown,
        "nested": {"a": [{"b": f"dir={shown}"}]},
        "env": f"${{oc.env:PRISM_X,{env_default}}}",
    }
    private = held.private_record()
    assert private["extra_overrides"] == [f"wandb.entity='{value}'"]
    assert private["hydra_cli"][-1] == f"wandb.entity='{value}'"
    exact = json.loads(private["composed_config_json"])
    assert (exact["wandb"]["entity"], exact["note"]) == (value, note)
    return public


def _refused_raw(value: str) -> None:
    """The publication gate refuses ``value`` unredacted wherever it is, never naming it."""
    for record, where in _unsanitized_records(value):
        with pytest.raises(ref.OlmoPr21PublicationError, match=where) as caught:
            ref.check_publishable(record)
        assert "zq7" not in str(caught.value), record


@pytest.mark.parametrize(("value", "shown", "env_default"), PRIVACY_MATRIX)
def test_no_part_of_a_site_location_reaches_the_public_record(value, shown, env_default):
    # SF-160-1 and SF-160-2: a location runs to the end of its token, and an
    # authority that is not public leaves only the scheme. The rest of PRI-160's
    # and the operator's leaks and round p's query and fragment cases are here too.
    assert "zq7" in value
    public = _published_as(value, shown, env_default)
    assert "zq7" not in json.dumps(public)
    _refused_raw(value)


# PRI-160 (round q): values the gate passes raw and that are published unchanged
# in every context. '&' and '~' are ordinary characters in a public URL's path
# (SF-160-3), and so is a doubled slash; the placeholders are public.
PUBLIC_VALUES = (
    "https://example.org/a&/b",
    "https://example.org/a&//b",
    "https://example.org/a&~/b",
    "https://example.org/a//b",
    "https://example.org/~user/x",
    "https://example.org:8443/a?x=1&y=2#top",
    "https://user:pass@example.org:8443/a",
    "https://user:pa%3Ass@example.org:8443/a",
    "HTTPS://Example.ORG/A",
    "https://example.org./path",
    "https://bücher.example/a",
    "http://192.0.2.1:8080/a",
    "https://[2001:db8::1]:8443/a",
    "https://[fe80::1%25eth0]:8443/a",
    "HTTPS://user:pass@[FE80::1%25ETH0]:8443/A",
    "https://user:pass@[::ffff:192.0.2.1]:8443/a//b?x=1#top",
    "https://example.org/web/https://example.org/a",
    "(https://example.org)",
    "<https://example.org>",
    "<private-path>",
    "https:<private-path>",
    "file:<private-path>",
    "[<private-path>,<private-path>]",
    "<site-default>",
    SNAPSHOT_PLACEHOLDER,
)


@pytest.mark.parametrize("value", PUBLIC_VALUES)
def test_a_public_value_is_published_unchanged_in_every_context(value):
    ref.check_publishable({"value": value, "after": [f"x={value}", f"a,{value}", f"see {value}"]})
    _published_as(value, value, value)


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        # SF-160-3: '&' is ordinary in a public URL's path and starts a location
        # in its query or fragment; '=' and ':' start one in either.
        (f"{EXAMPLE_URL}&/b?ok=1&{SENTINEL}", f"{EXAMPLE_URL}&/b?ok=1&<private-path>"),
        (f"{EXAMPLE_URL}&//b#a=b&~{SENTINEL}", f"{EXAMPLE_URL}&//b#a=b&<private-path>"),
        (f"{EXAMPLE_URL}&~/b?c={SENTINEL}", f"{EXAMPLE_URL}&~/b?c=<private-path>"),
        (f"{EXAMPLE_URL}//b/c={SENTINEL}", f"{EXAMPLE_URL}//b/c=<private-path>"),
        (f"{EXAMPLE_URL}/~user/x:{SENTINEL}", f"{EXAMPLE_URL}/~user/x:<private-path>"),
    ],
)
def test_a_separator_starts_a_location_only_where_its_url_component_allows(value, shown):
    public = _published_as(value, shown, shown)
    assert "zq7" not in json.dumps(public)
    _refused_raw(value)


# PRI-166 and PRI-168 (round s): a JSON '\uXXXX' escape in a host name is read
# as a whole character, a surrogate pair as one, so a host has the same verdict
# raw and as json.dumps writes it. Each character with its Unicode category,
# written by hand, and whether a host name may hold it (a letter or digit).
HOST_CHARACTERS = (
    (chr(0x00FC), "Ll", True),  # LATIN SMALL LETTER U WITH DIAERESIS
    (chr(0x4E2D), "Lo", True),  # a CJK ideograph
    (chr(0x20000), "Lo", True),  # a supplementary CJK ideograph, '\ud840\udc00'
    (chr(0x1D400), "Lu", True),  # MATHEMATICAL BOLD CAPITAL A
    (chr(0x1D7CE), "Nd", True),  # MATHEMATICAL BOLD DIGIT ZERO
    (chr(0x1F600), "So", False),  # GRINNING FACE, '\ud83d\ude00'
    (chr(0x2022), "Po", False),  # BULLET
    (chr(0x0301), "Mn", False),  # COMBINING ACUTE ACCENT
)


def _passes_the_gate(value: str) -> bool:
    try:
        ref.check_publishable({"value": value})
    except ref.OlmoPr21PublicationError:
        return False
    return True


@pytest.mark.parametrize(
    ("char", "category", "public"),
    HOST_CHARACTERS,
    ids=[f"U+{ord(char):04X}" for char, _, _ in HOST_CHARACTERS],
)
def test_a_host_character_has_the_same_verdict_raw_and_in_json(char, category, public):
    assert unicodedata.category(char) == category
    value = f"https://ex{char}mple.org/a"
    serialized = json.dumps({"url": value})
    nested = json.dumps({"note": serialized})
    # json.dumps writes the character as escapes, a supplementary one as a
    # surrogate pair, with their backslashes doubled in the nested JSON.
    assert char not in serialized and char not in nested
    assert [_passes_the_gate(text) for text in (value, serialized, nested)] == [public] * 3
    if public:
        _published_as(value, value, value)
    else:
        _refused_raw(value)
        _published_as(value, "https:<private-path>", "<site-default>")


def test_a_supplementary_letter_host_is_public_raw_in_json_and_in_the_public_record():
    # SF-166-1's reproduction: json.dumps writes U+20000 as the surrogate pair
    # '\ud840\udc00', one letter, not two lone surrogates.
    value = "https://" + chr(0x20000) + ".example/a"
    serialized = json.dumps({"url": value})
    assert "\\ud840\\udc00" in serialized
    ref.check_publishable({"value": value})
    ref.check_publishable({"value": serialized})
    ref.check_publishable({"value": json.dumps({"note": serialized})})
    _published_as(value, value, value)


# Surrogate escapes in a host name that are no letter or digit: a lone high or
# low surrogate, a reversed pair, a high surrogate before a letter escape or a
# raw letter and then a low one, a pair whose halves are at different levels of
# JSON, and a valid pair that is an emoji (U+1F600). The backslashes are in the
# value.
NOT_PUBLIC_SURROGATES = (
    "\\ud840",
    "\\udc00",
    "\\udc00\\ud840",
    "\\ud840\\u0061",
    "\\ud840a\\udc00",
    "\\ud840\\\\udc00",
    "\\ud83d\\ude00",
)


@pytest.mark.parametrize("escape", NOT_PUBLIC_SURROGATES)
def test_a_surrogate_escape_that_is_no_letter_or_digit_makes_the_host_not_public(escape):
    value = f"https://ex{escape}mple.org{SENTINEL}"
    public = _published_as(value, "https:<private-path>", "<site-default>")
    assert "zq7" not in json.dumps(public)
    _refused_raw(value)


# SF-168-1: an escaped separator in a host name, with nothing else wrong in the
# authority: '/', '=', '.', ':', '@', '\' and '%'. The backslash is in the value.
ESCAPED_SEPARATORS = ("\\u002f", "\\u003d", "\\u002e", "\\u003a", "\\u0040", "\\u005c", "\\u0025")


@pytest.mark.parametrize("escape", ESCAPED_SEPARATORS)
def test_an_escaped_separator_makes_the_host_not_public(escape):
    value = f"https://ex{escape}mple.org{SENTINEL}"
    # With a letter escape in its place the URL is public, its path included.
    ref.check_publishable({"value": value.replace(escape, "\\u0061")})
    public = _published_as(value, "https:<private-path>", "<site-default>")
    assert "zq7" not in json.dumps(public)
    _refused_raw(value)


@pytest.mark.parametrize(
    "value",
    [
        "https://ex\\u0061mple.org/a",
        "https://ex\\u0031mple.org/a",
        # A surrogate pair in upper case, U+20000.
        "https://ex\\uD840\\uDC00mple.org/a",
    ],
)
def test_a_letter_or_digit_escape_in_a_host_is_public(value):
    ref.check_publishable({"value": value})
    _published_as(value, value, value)


@pytest.mark.parametrize("value", ["https://example.org!", "https://example.org!/a"])
def test_punctuation_right_after_a_host_makes_the_url_not_public(value):
    # N-168-1: the strict authority fails closed on prose such as
    # 'see https://example.org!', an accepted cost; only the scheme is published.
    _refused_raw(value)
    _published_as(value, "https:<private-path>", "<site-default>")


# PRI-169, PRI-170 and PRI-171 (round t): one level of JSON doubles every
# backslash, so a '\uXXXX' escape at level d of JSON has 2**(d-1) backslashes
# before its 'u'. Any other run holds a literal backslash at some level (k of
# them before a character give (2k+1)*2**(d-1): 3, 6, 12 for one, 5, 10, 20 for
# two), and a backslash is no host name character. The pure runs to 17, written
# out by hand.
PURE_RUNS = (1, 2, 4, 8, 16)
# The run-length matrix's host names, a run of backslashes before each escape:
# a BMP letter, an ASCII letter (written by hand, since json.dumps never
# escapes one) and U+20000 as a surrogate pair.
RUN_HOSTS = {
    "bmp": "ex{run}u00fcmple.org",
    "ascii": "ex{run}u0061mple.org",
    "pair": "ex{run}ud840{run}udc00mple.org",
}
# Run plumbing keys an extra override may set, so that up to eight values share
# one resolution: the wandb settings are in the composed config, the hydra ones
# only in the extras and the CLI.
PLUMBING_KEYS = (
    "wandb.entity",
    "wandb.project",
    "wandb.mode",
    "hydra.job.name",
    "hydra.sweep.dir",
    "hydra.sweep.subdir",
    "hydra.output_subdir",
    "hydra.run.dir",
)


def _escape_runs(text: str) -> list[int]:
    """The length of each run of backslashes before a 'u' and four hex digits, in order."""
    return [len(run) for run in re.findall(r"(\\+)u[0-9A-Fa-f]{4}", text)]


def _forms(value: str) -> tuple[str, ...]:
    """``value`` raw, json.dumps's string and object of it, a bare JSON string and prose."""
    return (value, json.dumps(value), json.dumps({"u": value}), f'"{value}"', f"see {value} now")


def _no_sentinel(public: dict) -> None:
    """No part of the sentinel is in the override, the CLI, the config or anywhere else."""
    for field in (
        public["extra_overrides"][0],
        public["hydra_cli"][-1],
        public["public_config_json"],
    ):
        assert "zq7" not in field
    assert "zq7" not in json.dumps(public)


def _exported(texts: tuple[str, ...], *, public: bool) -> None:
    """Export each of ``texts`` as one ``PLUMBING_KEYS`` override, up to eight at once.

    The private record keeps each exactly. The public record passes the gate
    and holds each unchanged if ``public``; otherwise each keeps only its URL's
    scheme and no part of the sentinel.
    """
    keys = PLUMBING_KEYS[: len(texts)]
    overrides = [f"{key}='{text}'" for key, text in zip(keys, texts, strict=True)]
    config = {
        key.removeprefix("wandb."): text
        for key, text in zip(keys, texts, strict=True)
        if key.startswith("wandb.")
    }
    resolved = _resolve(extra_overrides=tuple(overrides))
    private = resolved.private_record()
    assert private["extra_overrides"] == private["hydra_cli"][-len(texts) :] == overrides
    exact = json.loads(private["composed_config_json"])["wandb"]
    assert {key: exact[key] for key in config} == config
    record = resolved.public_record()
    ref.check_publishable(record)
    published = json.loads(record["public_config_json"])["wandb"]
    if public:
        assert record["extra_overrides"] == record["hydra_cli"][-len(texts) :] == overrides
        assert {key: published[key] for key in config} == config
        return
    shown = (*record["extra_overrides"], *record["hydra_cli"][-len(texts) :])
    for item in (*shown, *(published[key] for key in config)):
        assert "zq7" not in item and "https:<private-path>" in item
    assert "zq7" not in record["public_config_json"]
    assert "zq7" not in json.dumps(record)


@pytest.mark.parametrize("run", range(1, 18))
@pytest.mark.parametrize("kind", RUN_HOSTS)
def test_a_host_escape_is_public_only_when_its_backslash_run_is_a_power_of_two(kind, run):
    # SF-169-1 and SF-170-1: json.dumps doubles a run, which keeps it a power
    # of two or not, so each form of one value has the same verdict.
    pure = run in PURE_RUNS
    value = "https://" + RUN_HOSTS[kind].format(run="\\" * run) + ("/a" if pure else SENTINEL)
    assert _escape_runs(value) == [run] * (2 if kind == "pair" else 1)
    assert [_passes_the_gate(text) for text in _forms(value)] == [pure] * 5
    if pure:
        _published_as(value, value, value)
    else:
        _refused_raw(value)
        _no_sentinel(_published_as(value, "https:<private-path>", "<site-default>"))


# The host characters of the encoder cases: a BMP letter, a CJK ideograph and a
# supplementary letter and digit, which json.dumps writes as surrogate pairs
# (U+1D7CE is MATHEMATICAL BOLD DIGIT ZERO).
ENCODED_CHARACTERS = (chr(0x00FC), chr(0x4E2D), chr(0x20000), chr(0x1D7CE))
# The runs json.dumps writes before a character's escape at levels 1 to 4 of
# JSON when k literal backslashes are right before it, written out by hand. A
# surrogate pair's low half has none before it, so its runs are those of k = 0.
ENCODED_RUNS = {0: (1, 2, 4, 8), 1: (3, 6, 12, 24), 2: (5, 10, 20, 40)}


@pytest.mark.parametrize("backslashes", sorted(ENCODED_RUNS))
@pytest.mark.parametrize(
    "char", ENCODED_CHARACTERS, ids=[f"U+{ord(char):04X}" for char in ENCODED_CHARACTERS]
)
def test_an_encoded_host_has_the_verdict_of_its_decoded_url_at_every_level(char, backslashes):
    # json.dumps's own text, an object or a bare string at each level, has the
    # verdict of the URL it decodes to: public exactly when no literal
    # backslash is before the character. Exported, each is published unchanged
    # or keeps no part of the sentinel.
    public = backslashes == 0
    url = "https://ex" + "\\" * backslashes + char + "mple.org" + ("/a" if public else SENTINEL)
    assert _passes_the_gate(url) is public
    as_object = as_string = url
    texts = []
    for level, run in enumerate(ENCODED_RUNS[backslashes]):
        as_object, as_string = json.dumps({"u": as_object}), json.dumps(as_string)
        runs = [run, ENCODED_RUNS[0][level]] if ord(char) > 0xFFFF else [run]
        for text in (as_object, as_string):
            assert char not in text and _escape_runs(text) == runs
            assert [_passes_the_gate(item) for item in (text, f"see {text} now")] == [public] * 2
            texts.append(text)
    for _ in ENCODED_RUNS[backslashes]:
        as_object, as_string = json.loads(as_object)["u"], json.loads(as_string)
    assert as_object == as_string == url
    _exported(tuple(texts), public=public)


# PRI-169's and PRI-170's values: a literal backslash right before a host's
# letter escape, a run of three, each with the URL json.loads reads from it,
# which holds that backslash. The BMP one is json.dumps's own text for that
# URL; json.dumps never escapes an ASCII letter, so that one is written by
# hand; the surrogate pair has a backslash before each half, so the halves are
# not adjacent once decoded and are no U+20000.
THREE_RUNS = {
    "bmp": (
        "https://ex" + "\\" * 3 + "u00fcmple.org" + SENTINEL,
        "https://ex\\" + chr(0xFC) + "mple.org" + SENTINEL,
    ),
    "ascii": (
        "https://ex" + "\\" * 3 + "u0061mple.org" + SENTINEL,
        "https://ex\\ample.org" + SENTINEL,
    ),
    "pair": (
        "https://ex" + "\\" * 3 + "ud840" + "\\" * 3 + "udc00mple.org" + SENTINEL,
        "https://ex\\" + chr(0xD840) + "\\" + chr(0xDC00) + "mple.org" + SENTINEL,
    ),
}
# The forms the reviewers named, each with how to read the URL back out of it:
# raw text, a whole JSON object, one nested in another, a bare JSON string (it
# starts with '"', so it is never read as nested JSON) and prose.
THREE_RUN_FORMS = {
    "raw": (lambda url: url, lambda text: text),
    "object": (lambda url: '{"u":"' + url + '"}', lambda text: json.loads(text)["u"]),
    "nested": (
        lambda url: json.dumps({"note": '{"u":"' + url + '"}'}),
        lambda text: json.loads(json.loads(text)["note"])["u"],
    ),
    "string": (lambda url: f'"{url}"', json.loads),
    "prose": (
        lambda url: f"see {url} now",
        lambda text: text.removeprefix("see ").removesuffix(" now"),
    ),
}


@pytest.mark.parametrize("form", THREE_RUN_FORMS)
@pytest.mark.parametrize("kind", THREE_RUNS)
def test_a_literal_backslash_before_a_host_escape_is_redacted_in_every_form(kind, form):
    # SF-169-1 and SF-170-1: the host is not public raw, decoded or in any
    # form, and as a wandb.entity override only the URL's scheme is published,
    # in the extras and the CLI as in the config.
    value, decoded = THREE_RUNS[kind]
    write, read = THREE_RUN_FORMS[form]
    text = write(value)
    assert json.loads(f'"{value}"') == decoded and _escape_runs(value)[0] == 3
    assert [_passes_the_gate(item) for item in (value, decoded, text)] == [False] * 3
    extra = f"wandb.entity='{text}'"
    resolved = _resolve(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == text
    public = resolved.public_record()
    ref.check_publishable(public)
    _no_sentinel(public)
    assert read(json.loads(public["public_config_json"])["wandb"]["entity"]) == (
        "https:<private-path>"
    )
    for item in (public["extra_overrides"][0], public["hydra_cli"][-1]):
        assert item.startswith("wandb.entity='") and item.endswith("'")
        # In the nested object the location also takes the backslash before
        # the inner closing quote, so that override is no JSON once redacted.
        if form != "nested":
            assert read(item[len("wandb.entity='") : -1]) == "https:<private-path>"


# PRI-169's reproduction, json.dumps's own object for the BMP URL, and the same
# object with the ASCII letter escape, written by hand.
PRI169_OBJECTS = {
    "bmp": json.dumps({"u": THREE_RUNS["bmp"][1]}),
    "ascii": '{"u": "' + THREE_RUNS["ascii"][0] + '"}',
}


@pytest.mark.parametrize("kind", PRI169_OBJECTS)
def test_pri169s_object_override_is_redacted_in_the_extras_and_the_cli(kind):
    value = PRI169_OBJECTS[kind]
    assert value == '{"u": "' + THREE_RUNS[kind][0] + '"}'
    with pytest.raises(ref.OlmoPr21PublicationError):
        ref.check_publishable({"value": value})
    extra = "wandb.entity='" + value + "'"
    resolved = _resolve(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == value
    public = resolved.public_record()
    entity = json.loads(public["public_config_json"])["wandb"]["entity"]
    assert json.loads(entity) == {"u": "https:<private-path>"}
    shown = """wandb.entity='{"u": "https:<private-path>"}'"""
    assert public["extra_overrides"] == [shown] and public["hydra_cli"][-1] == shown
    ref.check_publishable(public)
    _no_sentinel(public)


@pytest.mark.parametrize("kind", THREE_RUNS)
def test_pri170s_override_is_redacted_when_resolved_directly(monkeypatch, kind):
    # PRI-170's spelling, resolve_olmo_pr21_ar itself with no snapshot set; its
    # value is the pair. The gate refuses each value raw and decoded once.
    value, decoded = THREE_RUNS[kind]
    for text in (value, decoded):
        with pytest.raises(ref.OlmoPr21PublicationError):
            ref.check_publishable({"value": text})
    monkeypatch.delenv(SNAPSHOT_ENV, raising=False)
    _clear_hydra()
    extra = f"wandb.entity='{value}'"
    resolved = ref.resolve_olmo_pr21_ar(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == value
    public = resolved.public_record()
    ref.check_publishable(public)
    shown = "wandb.entity='https:<private-path>'"
    assert public["extra_overrides"] == [shown] and public["hydra_cli"][-1] == shown
    assert json.loads(public["public_config_json"])["wandb"]["entity"] == "https:<private-path>"
    _no_sentinel(public)


# SF-171-1 (PRI-171): a high and a low surrogate escape are one character only
# when both have the same run and it is a power of two. Equal runs that hold a
# literal backslash (the run-length matrix has each to 17) and unequal runs,
# pure or not, leave a lone surrogate or a backslash, which no host holds.
UNPAIRED_SURROGATE_RUNS = (
    (3, 3),
    (5, 5),
    (6, 6),
    (7, 7),
    (1, 2),
    (2, 1),
    (2, 4),
    (4, 2),
    (3, 1),
    (6, 2),
)


@pytest.mark.parametrize(
    ("high", "low"),
    UNPAIRED_SURROGATE_RUNS,
    ids=[f"{high}-{low}" for high, low in UNPAIRED_SURROGATE_RUNS],
)
def test_surrogate_escapes_are_one_character_only_at_one_pure_run(high, low):
    value = "https://ex" + "\\" * high + "ud840" + "\\" * low + "udc00mple.org" + SENTINEL
    assert _escape_runs(value) == [high, low]
    assert [_passes_the_gate(text) for text in _forms(value)] == [False] * 5
    _refused_raw(value)
    _no_sentinel(_published_as(value, "https:<private-path>", "<site-default>"))
    _exported(_forms(value), public=False)


@pytest.mark.parametrize(
    ("text", "decoded", "runs", "public"),
    [
        # Round t's point 2: '"exü\u00fcmple"' is valid JSON for 'exüümple', so
        # one more level of json.dumps writes the raw letter as a run of one and
        # the escape as a run of two in one host, which is public at each level.
        (
            '"https://exü\\u00fcmple.org/a"',
            "https://exüümple.org/a",
            ([1, 2], [2, 4], [4, 8]),
            True,
        ),
        (
            '"https://ex\\u00fcümple.org/a"',
            "https://exüümple.org/a",
            ([2, 1], [4, 2], [8, 4]),
            True,
        ),
        (
            '"https://ex' + chr(0x20000) + '\\ud840\\udc00mple.org/a"',
            "https://ex" + chr(0x20000) * 2 + "mple.org/a",
            ([1, 1, 2, 2], [2, 2, 4, 4], [4, 4, 8, 8]),
            True,
        ),
        # A raw letter, then an escaped backslash before one: runs of one and five.
        (
            '"https://exü\\\\ümple.org' + SENTINEL + '"',
            "https://exü\\ümple.org" + SENTINEL,
            ([1, 5], [2, 10], [4, 20]),
            False,
        ),
    ],
    ids=["1-2", "2-1", "pair", "1-5"],
)
def test_each_escape_in_a_host_is_judged_on_its_own_run(text, decoded, runs, public):
    assert json.loads(text) == decoded
    assert [_passes_the_gate(item) for item in (text, decoded)] == [public] * 2
    as_object = as_string = text
    texts = [text]
    for level in runs:
        as_object, as_string = json.dumps({"u": as_object}), json.dumps(as_string)
        for item in (as_object, as_string):
            assert _escape_runs(item) == level
            assert [_passes_the_gate(form) for form in (item, f"see {item} now")] == [public] * 2
            texts.append(item)
    if public:
        _published_as(text, text, text)
    else:
        _refused_raw(text)
    _exported(tuple(texts), public=public)


# PRI-177, PRI-178 and PRI-179 (round v): the sentinel with every slash written
# as a JSON escape, so no location starts at a literal slash: '\/' puts a
# backslash before it and '\u002f' or '\u002F' holds none.
ESCAPED_SLASHES = {"solidus": "\\/", "lower": "\\u002f", "upper": "\\u002F"}


def _escaped_forms(text: str) -> dict[str, str]:
    """``text`` in a bare JSON string, an object, that object held as a JSON string
    in another one, and json.dumps of the string and of the object at levels 1 to 3."""
    forms = {"string": f'"{text}"', "object": '{"u": "' + text + '"}'}
    forms["nested"] = json.dumps({"note": forms["object"]})
    as_string, as_object = forms["string"], forms["object"]
    for level in (1, 2, 3):
        as_string, as_object = json.dumps(as_string), json.dumps({"u": as_object})
        forms[f"string-{level}"], forms[f"object-{level}"] = as_string, as_object
    return forms


ESCAPED_FORMS = tuple(_escaped_forms(SENTINEL))


def _decodings(text: str) -> list[str]:
    """``text`` and each value json.loads reads from it in turn, an object's one value."""
    values = [text]
    while True:
        try:
            value = json.loads(values[-1])
        except ValueError:
            return values
        if isinstance(value, dict):
            (value,) = value.values()
        values.append(value)


@pytest.mark.parametrize("form", ESCAPED_FORMS)
@pytest.mark.parametrize("spelling", ESCAPED_SLASHES)
def test_an_escaped_sentinel_reaches_no_public_field_in_any_form(spelling, form):
    # SF-177-1, SF-178-1 and SF-179-1: the text, each value json.loads reads
    # from it and prose around it are refused alike, the private roots hold the
    # decoded path, and as a wandb.entity override no part of the sentinel is
    # in the extras, the CLI or the config, each of which still reads back to
    # the placeholder. The private record keeps the override exactly.
    text = _escaped_forms(SENTINEL.replace("/", ESCAPED_SLASHES[spelling]))[form]
    decodings = _decodings(text)
    assert SENTINEL not in text and decodings[-1] == SENTINEL
    checked = (*decodings, f"see {text} now")
    assert [_passes_the_gate(item) for item in checked] == [False] * len(checked)
    extra = f"wandb.entity='{text}'"
    resolved = _resolve(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == text
    assert SENTINEL in ref._private_roots(private)
    public = resolved.public_record()
    ref.check_publishable(public)
    _no_sentinel(public)
    for item in (public["extra_overrides"][0], public["hydra_cli"][-1]):
        assert item.startswith("wandb.entity='") and item.endswith("'")
        assert _decodings(item[len("wandb.entity='") : -1])[-1] == "<private-path>"
    entity = json.loads(public["public_config_json"])["wandb"]["entity"]
    assert _decodings(entity)[-1] == "<private-path>"


@pytest.mark.parametrize("spelling", ESCAPED_SLASHES)
def test_an_unquoted_escaped_override_is_redacted(spelling):
    # The unquoted key=value form, which Hydra composes as it is written.
    encoded = SENTINEL.replace("/", ESCAPED_SLASHES[spelling])
    decoded = json.loads(f'"{encoded}"')
    assert decoded == SENTINEL
    assert [_passes_the_gate(item) for item in (encoded, decoded)] == [False] * 2
    extra = f"wandb.entity={encoded}"
    resolved = _resolve(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    assert json.loads(private["composed_config_json"])["wandb"]["entity"] == encoded
    public = resolved.public_record()
    shown = "wandb.entity=<private-path>"
    assert public["extra_overrides"] == [shown] and public["hydra_cli"][-1] == shown
    assert json.loads(public["public_config_json"])["wandb"]["entity"] == "<private-path>"
    ref.check_publishable(public)
    _no_sentinel(public)


@pytest.mark.parametrize("form", ["string", "object", "string-2"])
@pytest.mark.parametrize("spelling", ESCAPED_SLASHES)
def test_an_escaped_location_the_sanitizer_misses_is_not_published(
    monkeypatch, resolution, spelling, form
):
    # An override the redactor leaves as it is fails the public record, and
    # only that override is named: the gate reads its escapes, and the private
    # roots hold the sentinel both decoded and as it is spelled there.
    text = _escaped_forms(SENTINEL.replace("/", ESCAPED_SLASHES[spelling]))[form]
    redact = ref._redact_text
    monkeypatch.setattr(
        ref, "_redact_text", lambda value, named: value if text in value else redact(value, named)
    )
    held = dataclasses.replace(resolution, extra_overrides=(f"wandb.entity='{text}'",))
    with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.extra_overrides\[0\]") as caught:
        held.public_record()
    assert "launcher_cli" not in str(caught.value) and "zq7" not in str(caught.value)


@pytest.mark.parametrize("spelling", ESCAPED_SLASHES)
def test_a_private_root_is_refused_in_its_escaped_spelling(spelling):
    # No location starts in 'run\/zq7site...', raw or decoded (its first slash
    # follows a letter), so the private root alone refuses it, as it is
    # decoded, in each form.
    escaped = "run" + SENTINEL.replace("/", ESCAPED_SLASHES[spelling])
    decoded = json.loads(f'"{escaped}"')
    assert decoded == "run" + SENTINEL
    for text in (escaped, decoded, json.dumps({"u": escaped}), f"see {escaped} now"):
        with pytest.raises(ref.OlmoPr21PublicationError, match=r"\$\.value") as caught:
            ref.check_publishable({"value": text}, private_roots=[SENTINEL])
        assert "zq7" not in str(caught.value)


# Controls: public URLs whose slashes are JSON escapes, with a host escape or
# not. Decoded or not, in every form, each is public and published unchanged.
ESCAPED_PUBLIC_URLS = (
    "https:\\/\\/example.org\\/a",
    "https:\\u002f\\u002fexample.org\\u002fa",
    "https:\\u002F\\u002Fexample.org\\u002Fa",
    "https://ex\\u00fcmple.org/a\\/a",
    "https:\\/\\/ex\\u00fcmple.org\\u002fa",
)


@pytest.mark.parametrize("value", ESCAPED_PUBLIC_URLS)
def test_a_public_url_with_escaped_slashes_stays_public(value):
    decoded = json.loads(f'"{value}"')
    assert decoded in ("https://example.org/a", "https://exümple.org/a", "https://exümple.org/a/a")
    texts = (*_forms(value), decoded, *_escaped_forms(value).values())
    assert [_passes_the_gate(text) for text in texts] == [True] * len(texts)
    _published_as(value, value, value)
    _exported(_forms(value), public=True)


@pytest.mark.parametrize("past", [False, True], ids=["within", "past"])
def test_escapes_past_the_decoding_limit_are_refused_not_published(past):
    # Each level of '\u005cu005c...' decodes one escape to a backslash that
    # starts the next, so the slash after n of them starts a location only at
    # level n + 1. Within the limit it is redacted; past it the gate cannot
    # read it, so it refuses it raw and the public record is refused.
    count = ref._MAX_JSON_LEVELS - (0 if past else 1)
    text = "\\u005c" + "u005c" * (count - 1) + SENTINEL
    value = text
    for _ in range(count + 1):
        value = json.loads(f'"{value}"')
    assert value == SENTINEL
    assert not _passes_the_gate(text)
    extra = f"wandb.entity='{text}'"
    resolved = _resolve(extra_overrides=(extra,))
    private = resolved.private_record()
    assert private["extra_overrides"] == [extra] and private["hydra_cli"][-1] == extra
    if past:
        where = r"\$\.extra_overrides\[0\]"
        with pytest.raises(ref.OlmoPr21PublicationError, match=where) as caught:
            resolved.public_record()
        assert "zq7" not in str(caught.value)
        return
    public = resolved.public_record()
    shown = "wandb.entity='<private-path>'"
    assert public["extra_overrides"] == [shown] and public["hydra_cli"][-1] == shown
    ref.check_publishable(public)
    _no_sentinel(public)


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
        # Only admit_olmo_pr21_ar binds the backbone, after hashing the snapshot.
        ([f"+{BINDING_KEY}=/x/hub/{REPO_DIR}/snapshots/{REVISION}"], ARM_CHANGE_MESSAGE),
        ([f"{BINDING_KEY}=snap"], ARM_CHANGE_MESSAGE),
        ([f"++{BINDING_KEY}=snap"], ARM_CHANGE_MESSAGE),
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


def test_a_planned_config_never_binds_the_backbone(monkeypatch):
    # Defense in depth: with the extras check out of the way, the composed
    # planning config still refuses the binding key.
    monkeypatch.setattr(ref, "_check_extra_overrides", lambda extras: tuple(extras))
    snapshot = f"/x/hub/{REPO_DIR}/snapshots/{REVISION}"
    with pytest.raises(ref.OlmoPr21PinError, match="only admit_olmo_pr21_ar binds the backbone"):
        _resolve(extra_overrides=[f"+{BINDING_KEY}={snapshot}"])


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
    path = tmp_path / "omnimodal_training.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _frozen(experiment) -> dict:
    (variant,) = [entry for entry in experiment["variants"] if entry["id"] == VARIANT]
    return variant["overrides"]


def test_an_unchanged_catalog_copy_resolves_identically(resolution, tmp_path):
    path = _catalog_copy(tmp_path, lambda experiment: None)
    resolved = _resolve(catalog_path=path)
    assert resolved.catalog == "<external>/omnimodal_training.yaml"
    assert resolved.hydra_cli == resolution.hydra_cli
    assert resolved.composed_config_sha256 == resolution.composed_config_sha256
    assert resolved.source_digests["<external>/omnimodal_training.yaml"] == _sha256(path)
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
        (_set_frozen(BINDING_KEY, "snap"), "the reviewed PR #21 catalog does not"),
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


def _write_table(
    path: Path, name: str, width: int, *, rows: int = TABLE_ROWS, fill: float | None = None
) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    if fill is None:
        table = np.arange(rows * width, dtype=np.float32).reshape(rows, width)
    else:
        table = np.full((rows, width), fill, dtype=np.float32)
    save_file({name: table}, str(path))


def _fake_snapshot(
    root: Path,
    *,
    width: int = WIDTH,
    config: dict | None = None,
    revision: str = REVISION,
    refs_main: str | None = REVISION,
    repo_dir: str = REPO_DIR,
    rows: int = TABLE_ROWS,
    fill: float | None = None,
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
        "metadata": {"total_size": 2 * rows * width * 4},
        "weight_map": {"model.embed_tokens.weight": SHARD_1, "lm_head.weight": SHARD_2},
    }
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_table(snapshot / SHARD_1, "model.embed_tokens.weight", width, rows=rows, fill=fill)
    _write_table(snapshot / SHARD_2, "lm_head.weight", width, rows=rows, fill=fill)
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
    # Without the shard digests the check is labelled planning evidence.
    assert resolved.checkpoint_status == PLANNING_ONLY
    assert resolved.checkpoint is not None
    assert resolved.checkpoint.weights_hashed is False
    assert resolved.checkpoint.snapshot == f"<{SNAPSHOT_ENV}>"
    _clear_hydra()
    hashed = ref.resolve_olmo_pr21_ar(pin=arm, snapshot_dir=snapshot, hash_weights=True)
    assert hashed.checkpoint_status == VERIFIED
    for record in (hashed.private_record(), hashed.public_record()):
        text = json.dumps(record)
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


def _plant(name: str):
    return lambda snap: (snap / name).write_bytes(b"{}")


def _plant_revision_ref(snap: Path) -> None:
    # refs/<revision> would send a load of that revision to the snapshot it names.
    (snap.parent.parent / "refs" / REVISION).write_text("0" * 40, encoding="utf-8")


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
        # Files from_pretrained would read instead of, or on top of, the pinned shards.
        ({}, _plant("model.safetensors"), r"unpinned weight or adapter files \['model\.safet"),
        ({}, _plant("adapter_config.json"), r"unpinned weight or adapter files \['adapter_con"),
        ({}, _plant("pytorch_model.bin"), r"unpinned weight or adapter files \['pytorch_mod"),
        ({}, _plant_revision_ref, f"refs/{REVISION} exists; it would redirect a load"),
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


def test_files_from_pretrained_never_reads_may_sit_in_the_snapshot(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    for name in ("README.md", ".gitattributes", "tokenizer.json", "special_tokens_map.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")
    record = ref.verify_checkpoint_snapshot(snapshot, pin=_pin_for(snapshot), hash_weights=True)
    assert record.weights_hashed is True


def test_a_full_check_needs_a_digest_for_every_pinned_file(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    pin = _pin_for(snapshot)
    files = dict(pin.files)
    files[SHARD_2] = ref.PinnedFile(size=files[SHARD_2].size)
    undigested = dataclasses.replace(pin, files=files)
    assert ref.verify_checkpoint_snapshot(snapshot, pin=undigested).weights_hashed is False
    with pytest.raises(ref.OlmoPr21PinError, match=f"the pin gives checkpoint file {SHARD_2} no"):
        ref.verify_checkpoint_snapshot(snapshot, pin=undigested, hash_weights=True)


def _admit(**kwargs):
    """Admit offline: no snapshot from the environment and a clean Hydra."""
    _clear_hydra()
    with mock.patch.dict(os.environ):
        os.environ.pop(SNAPSHOT_ENV, None)
        return ref.admit_olmo_pr21_ar(**kwargs)


def _change_shard_data(path: Path) -> None:
    """Flip one data byte after the safetensors header: same size, same header."""
    data = bytearray(path.read_bytes())
    start = 8 + int.from_bytes(data[:8], "little")  # u64 header length, header, data
    assert start < len(data)
    data[start] ^= 0xFF
    path.write_bytes(bytes(data))


def test_a_same_size_change_in_shard_data_is_caught_only_by_hashing(tmp_path):
    snapshot = _fake_snapshot(tmp_path)
    pin = _pin_for(snapshot)
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=pin)
    _change_shard_data(snapshot / SHARD_1)
    assert (snapshot / SHARD_1).stat().st_size == pin.files[SHARD_1].size
    # Sizes, blob IDs and headers all match: the planning check cannot see it
    # and says so.
    assert ref.verify_checkpoint_snapshot(snapshot, pin=pin).weights_hashed is False
    assert _resolve(pin=arm, snapshot_dir=snapshot).checkpoint_status == PLANNING_ONLY
    with pytest.raises(ref.OlmoPr21PinError, match=f"checkpoint file {SHARD_1} has sha256"):
        ref.verify_checkpoint_snapshot(snapshot, pin=pin, hash_weights=True)
    with pytest.raises(ref.OlmoPr21PinError, match=f"checkpoint file {SHARD_1} has sha256"):
        _admit(snapshot_dir=snapshot, pin=arm)


@pytest.fixture(scope="module")
def admitted(tmp_path_factory):
    snapshot = _fake_snapshot(tmp_path_factory.mktemp("admitted"))
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=_pin_for(snapshot))
    return snapshot, arm, _admit(snapshot_dir=snapshot, pin=arm)


def test_an_admission_hashes_the_snapshot_and_binds_the_backbone(admitted, resolution):
    snapshot, _, admission = admitted
    binding = f"+{BINDING_KEY}={snapshot}"
    assert admission.status == ADMITTED
    assert admission.snapshot == str(snapshot)
    assert admission.binding_overrides == (binding,)
    assert admission.executable_cli == (*resolution.hydra_cli, binding)
    planned = admission.resolution
    assert planned.hydra_cli == resolution.hydra_cli
    assert planned.checkpoint_status == VERIFIED
    assert planned.checkpoint is not None and planned.checkpoint.weights_hashed is True
    for shard in (SHARD_1, SHARD_2):
        assert planned.checkpoint.files[shard]["sha256"] == _sha256(snapshot / shard)
    # The executable config is Hydra's composition of the executable CLI, and it
    # differs from the planned config in the binding alone.
    executable = _compose(admission.executable_cli)
    assert json.loads(admission.executable_config_json) == json.loads(
        json.dumps(executable, default=str)
    )
    assert (
        admission.executable_config_sha256
        == hashlib.sha256(admission.executable_config_json.encode("utf-8")).hexdigest()
    )
    assert executable["model"].pop("backbone_snapshot") == str(snapshot)
    assert executable == _compose(resolution.hydra_cli)


def test_an_admission_needs_a_snapshot():
    with pytest.raises(ref.OlmoPr21PinError, match=f"^BLOCKED: {SNAPSHOT_ENV} is not set"):
        _admit()


def test_an_admission_binds_the_absolute_snapshot_path(admitted, monkeypatch):
    snapshot, arm, _ = admitted
    root = snapshot.parents[3]
    monkeypatch.chdir(root)
    admission = _admit(snapshot_dir=Path(os.path.relpath(snapshot, root)), pin=arm)
    assert admission.snapshot == str(snapshot)
    assert admission.binding_overrides == (f"+{BINDING_KEY}={snapshot}",)


@pytest.mark.parametrize("parent", ["two words", "x${oc.env:HOME}", "a,b", "q'uote"])
def test_an_admission_refuses_a_path_hydra_would_parse_differently(tmp_path, parent):
    snapshot = _fake_snapshot(tmp_path / parent)
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=_pin_for(snapshot))
    with pytest.raises(ref.OlmoPr21PinError, match="may hold only letters, digits and"):
        _admit(snapshot_dir=snapshot, pin=arm)


CHDIR_MESSAGE = (
    "could make Hydra change the working directory before train.main runs; the verified "
    f"tokenizer '{TOKENIZER_DIR}' is a path relative to the repository root"
)
PLUMBING = ("wandb.project=prism-bench", "hydra.run.dir=outputs/olmo")


@pytest.mark.parametrize(
    "override",
    [
        # Hydra 1.3.2 composes each of these to true: the run would change directory.
        *(
            f"hydra.job.chdir={value}"
            for value in ("true", "True", "TRUE", "yes", "on", "y", "1", "2", "-1", "01")
        ),
        *(
            f"hydra.job.chdir={value}"
            for value in ("'true'", '"true"', "'yes'", "'1'", "bool(1)", "str(true)")
        ),
        # An environment variable decides at launch, whatever the default says.
        "hydra.job.chdir=${oc.env:PRISM_CHDIR,true}",
        "hydra.job.chdir=${oc.env:PRISM_CHDIR,false}",
        # False or unset in Hydra, but not the plain false an admission accepts.
        *(f"hydra.job.chdir={value}" for value in ("null", "0", "no", "off", "'false'", "bool(0)")),
        # hydra.job set as a whole can carry chdir.
        "hydra.job={chdir:true}",
        "hydra.job={chdir:false}",
        "hydra.job={name:foo}",
    ],
)
def test_an_admission_refuses_an_override_that_could_change_the_working_directory(
    admitted, override
):
    snapshot, arm, _ = admitted
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(CHDIR_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(*PLUMBING, override))
    assert f"extra override {override!r} could make" in str(caught.value)


@pytest.mark.parametrize(
    "extras",
    [
        ("hydra.job.chdir=false", "hydra.job.chdir=true"),
        ("hydra.job.chdir=true", "hydra.job.chdir=false"),
    ],
    ids=["false-then-true", "true-then-false"],
)
def test_every_chdir_override_is_checked_not_only_the_last(admitted, extras):
    snapshot, arm, _ = admitted
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(CHDIR_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=extras)
    assert "extra override 'hydra.job.chdir=true' could make" in str(caught.value)


@pytest.mark.parametrize("false", ["false", "False", "FALSE"])
def test_an_admission_keeps_run_plumbing_and_a_plain_false_chdir(admitted, false):
    snapshot, arm, _ = admitted
    extras = (*PLUMBING, f"hydra.job.chdir={false}")
    admission = _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=extras)
    assert admission.status == ADMITTED
    assert admission.resolution.extra_overrides == extras
    assert admission.executable_cli[-4:] == (*extras, f"+{BINDING_KEY}={snapshot}")
    assert json.loads(admission.executable_config_json)["wandb"]["project"] == "prism-bench"


@pytest.mark.parametrize(
    ("override", "composed"),
    [
        ("hydra.job={chdir:true}", "True"),
        ("hydra.job.chdir=yes", "True"),
        ("hydra.job.chdir=${oc.env:PRISM_CHDIR,false}", "'${oc.env:PRISM_CHDIR,false}'"),
    ],
)
def test_the_composed_run_must_keep_the_working_directory(
    admitted, monkeypatch, override, composed
):
    # Defense in depth: with the extras check out of the way, the composed run's
    # own setting is refused.
    snapshot, arm, _ = admitted
    monkeypatch.setattr(ref, "_refuse_working_directory_change", lambda extras, pin: None)
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(CHDIR_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(override,))
    assert f"the composed run's hydra.job.chdir={composed} could make" in str(caught.value)


def test_planning_keeps_its_extras_policy_for_the_working_directory():
    # A planning record executes nothing; only an admission refuses (PRI-151).
    extras = ("hydra.job.chdir=true",)
    assert _resolve(extra_overrides=extras).hydra_cli[-1:] == extras


HOOK_MESSAGE = (
    "would let Hydra act before train.main runs: its own settings (callbacks, launcher, "
    "sweeper, logging, job environment, search path, mode) can run code, set the environment "
    f"or change the working directory. The verified tokenizer '{TOKENIZER_DIR}' is a path "
    "relative to the repository root, so an admission keeps Hydra's own hooks out of the run"
)


def _never(*args, **kwargs):
    raise AssertionError("the arm was resolved or composed")


def test_an_admission_refuses_a_lazy_hydra_callback_before_resolving_the_arm(
    admitted, monkeypatch, tmp_path
):
    # PRI-157: Hydra would instantiate this callback when the run starts, and
    # os.chdir would move the run before train.main; chdir false does not help.
    snapshot, arm, _ = admitted
    callback = (
        f"hydra.callbacks='${{oc.create:{{move: {{_target_: os.chdir, path: {tmp_path}}}}}}}'"
    )
    monkeypatch.setattr(ref, "resolve_olmo_pr21_ar", _never)
    monkeypatch.setattr(ref, "_compose_with_hydra", _never)
    where = os.getcwd()
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(HOOK_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(callback, "hydra.job.chdir=false"))
    assert f"extra override {callback!r} would let Hydra act" in str(caught.value)
    assert os.getcwd() == where


@pytest.mark.parametrize(
    "override",
    [
        # Hydra's own hooks, each set as a plain override.
        "hydra.callbacks.save._target_=os.getcwd",
        "hydra.callbacks={}",
        "hydra.launcher._target_=os.getcwd",
        "hydra.sweeper._target_=os.getcwd",
        "hydra.job_logging.root.level=INFO",
        "hydra.hydra_logging.root.level=INFO",
        "hydra.job.env_set={PRISM_X: y}",
        "hydra.job.env_copy=[PRISM_X]",
        "hydra.searchpath=[pkg://prism_extra]",
        "hydra.mode=MULTIRUN",
        "hydra.output_subdir=null",
        "hydra.verbose=true",
        # Other settings: not on the run-plumbing list.
        "hydra.job.name=olmo",
        "hydra.sweep.dir=outputs/olmo",
        "hydra.run={dir: outputs/olmo}",
        # The run directory, but not a plain value.
        "hydra.run.dir=${oc.env:PRISM_RUN_DIR,outputs/olmo}",
        "hydra.run.dir='outputs/${now:%H-%M-%S}'",
        "hydra.run.dir=outputs/${hydra:job.name}",
        "hydra.run.dir=str(outputs)",
        "hydra.run.dir=1",
        "hydra.run.dir=null",
        "hydra.run.dir=[outputs]",
    ],
)
def test_an_admission_refuses_every_hydra_setting_but_plain_run_plumbing(
    admitted, monkeypatch, override
):
    snapshot, arm, _ = admitted
    monkeypatch.setattr(ref, "resolve_olmo_pr21_ar", _never)
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(HOOK_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(*PLUMBING, override))
    assert f"extra override {override!r} would let Hydra act" in str(caught.value)


@pytest.mark.parametrize(
    "override",
    [
        "+hydra.callbacks.save._target_=os.getcwd",
        "++hydra.callbacks.save._target_=os.getcwd",
        "~hydra.callbacks",
        "hydra.callbacks@_global_=x",
        "save@hydra.callbacks=x",
        "hydra/launcher=basic",
        "hydra/job_logging=disabled",
        "+hydra/callbacks=save",
        "~hydra/sweeper",
        "+hydra.job.env_set.PRISM_X=y",
        "+hydra.run.dir=outputs/olmo",
        "~hydra.run.dir",
        "hydra.run.dir@_global_=outputs/olmo",
        "hydra.run.dir=outputs/a,outputs/b",
        "+hydra.job.chdir=false",
    ],
)
def test_an_admission_refuses_a_hydra_setting_in_any_spelling(admitted, monkeypatch, override):
    snapshot, arm, _ = admitted
    monkeypatch.setattr(ref, "resolve_olmo_pr21_ar", _never)
    with pytest.raises(ref.OlmoPr21PinError, match=ARM_CHANGE_MESSAGE):
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(*PLUMBING, override))
    # Refused for itself too, with the extras policy out of the way.
    monkeypatch.setattr(ref, "_check_extra_overrides", lambda extras: tuple(extras))
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(HOOK_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=(*PLUMBING, override))
    assert f"extra override {override!r} would let Hydra act" in str(caught.value)


@pytest.mark.parametrize(
    "run_dir",
    [
        "hydra.run.dir=outputs/olmo-1b",
        "hydra.run.dir='outputs/olmo 1b'",
        'hydra.run.dir="outputs/olmo"',
        "hydra.run.dir= outputs/olmo ",
    ],
)
def test_an_admission_keeps_plain_run_plumbing_however_it_is_quoted(admitted, run_dir):
    # wandb settings are not Hydra's hooks, so an interpolation in one stays.
    snapshot, arm, _ = admitted
    extras = ("wandb.entity=${oc.env:PRISM_WANDB_ENTITY,prism}", run_dir, "hydra.job.chdir=false")
    admission = _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=extras)
    assert admission.status == ADMITTED
    assert admission.executable_cli[-4:] == (*extras, f"+{BINDING_KEY}={snapshot}")


LAZY_CALLBACK = "${oc.create:{move: {_target_: os.chdir, path: outputs}}}"


@pytest.mark.parametrize(
    ("extras", "composed"),
    [
        (
            (f"hydra.callbacks='{LAZY_CALLBACK}'", "hydra.job.chdir=false"),
            f"hydra.callbacks='{LAZY_CALLBACK}'",
        ),
        (("+hydra.job.env_set.PRISM_X=y",), "hydra.job.env_set={'PRISM_X': 'y'}"),
    ],
    ids=["callback", "env_set"],
)
def test_the_composed_run_must_leave_hydras_own_hooks_empty(
    admitted, monkeypatch, extras, composed
):
    # Defense in depth: with the extras checks out of the way, the composed
    # run's own hooks are refused.
    snapshot, arm, _ = admitted
    monkeypatch.setattr(ref, "_refuse_working_directory_change", lambda extras, pin: None)
    monkeypatch.setattr(ref, "_check_extra_overrides", lambda extras: tuple(extras))
    with pytest.raises(ref.OlmoPr21PinError, match=re.escape(HOOK_MESSAGE)) as caught:
        _admit(snapshot_dir=snapshot, pin=arm, extra_overrides=extras)
    assert f"the composed run's {composed} would let Hydra act" in str(caught.value)


def test_the_admission_public_record_names_the_snapshot_by_its_variable(admitted):
    snapshot, _, admission = admitted
    binding = f"+{BINDING_KEY}={SNAPSHOT_PLACEHOLDER}"
    public = admission.public_record()
    assert public["snapshot"] == SNAPSHOT_PLACEHOLDER
    assert public["binding_overrides"] == [binding]
    assert public["executable_cli"][-1] == binding
    config = json.loads(public["public_config_json"])
    assert config["model"]["backbone_snapshot"] == SNAPSHOT_PLACEHOLDER
    assert public["private_config_sha256"] == admission.executable_config_sha256
    assert public["resolution"] == admission.resolution.public_record()
    assert not any(key.startswith("executable_config_") for key in public)
    text = json.dumps(public)
    assert str(snapshot) not in text and str(snapshot.parents[3]) not in text
    private = admission.private_record()
    assert private["snapshot"] == str(snapshot)
    assert private["executable_cli"] == list(admission.executable_cli)
    assert private["executable_config_json"] == admission.executable_config_json


def test_the_runner_executes_only_an_admitted_run(admitted, resolution):
    _, _, admission = admitted
    unadmitted = ref.OlmoPr21ReferenceRunner(ref.ReferenceRunInputs(resolution=resolution))
    with pytest.raises(ref.OlmoPr21PinError, match="^BLOCKED: the reference run has no exec"):
        unadmitted.executable_cli()
    runner = ref.OlmoPr21ReferenceRunner(
        ref.ReferenceRunInputs(resolution=admission.resolution, admission=admission)
    )
    assert runner.executable_cli() == admission.executable_cli
    with pytest.raises(ref.OlmoPr21PinError, match="the admission belongs to another resolution"):
        ref.OlmoPr21ReferenceRunner(
            ref.ReferenceRunInputs(resolution=resolution, admission=admission)
        )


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

    # The shards' bytes, hashed here with hashlib against the Hub's LFS sha256
    # (the literals of test_checkpoint_pins_are_the_hub_metadata_of_the_pinned_revision).
    hub_sha256 = {
        SHARD_1: "0c3e846f50db22b38cd06e3628b0bfe10f814e01217a5ac837dd2aa39ae18121",
        SHARD_2: "0b45bdac8c7291f3b566d201ba39560d7d1696bbe43a6a0b50666c052c5b42a1",
    }
    for shard, digest in hub_sha256.items():
        assert _sha256_stream(snapshot / shard) == digest, shard

    # Planning evidence: the cheap check, labelled incomplete.
    record = ref.verify_checkpoint_snapshot(snapshot)
    assert record.weights_hashed is False
    assert record.embeddings["model.embed_tokens.weight"]["shape"] == [50304, WIDTH]
    assert record.embeddings["lm_head.weight"]["shape"] == [50304, WIDTH]
    assert _resolve(snapshot_dir=snapshot).checkpoint_status == PLANNING_ONLY
    # Acceptance: the admission hashes every pinned file and binds the load.
    admission = _admit(snapshot_dir=snapshot)
    assert admission.status == ADMITTED
    checkpoint = admission.resolution.checkpoint
    assert checkpoint is not None and checkpoint.weights_hashed is True
    assert admission.resolution.checkpoint_status == VERIFIED
    assert {shard: checkpoint.files[shard]["sha256"] for shard in hub_sha256} == hub_sha256
    assert admission.snapshot == os.path.abspath(snapshot)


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
    # Unbound, as in PR #21, no revision reaches the loader: the planning CLI loads
    # whatever snapshot refs/main names in the default cache. Only an admitted CLI
    # binds the load (see the loader-call tests below).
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
    # The marker columns are -inf at every position; every other logit is the backbone's.
    masked = torch.isneginf(logits).all(dim=1).all(dim=0)
    assert torch.nonzero(masked).flatten().tolist() == sorted(MASKED_MARKER_IDS)
    reference = tensors["text_reference_logits"].clone()
    reference[..., list(MASKED_MARKER_IDS)] = -torch.inf
    torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-6)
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
    # The crystal markers are in the batches but are not trainable rows: their output
    # logits are masked. Only the ChatML markers' input rows train here. Every
    # unmasked output row gets a gradient through the softmax.
    assert {50296, 50297} <= present
    assert present & set(TRAINABLE_TOKEN_IDS) == {50306, 50307}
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


# ---------------------------------------------------------- backbone load binding


def _loader_probe(scratch: Path, cases, *, repo=REPO, real=False) -> dict:
    """Run the probe's loader-call mode in ``scratch`` and return its cases.

    ``scratch`` is the child's working directory, and ``<scratch>/hf_home/hub``
    its default Hugging Face cache.
    """
    out = scratch / "out"
    cases_json = json.dumps({name: list(overrides) for name, overrides in cases.items()})
    cmd = [sys.executable, "-I", "-B", str(PROBE), "--repo", str(repo), "--out", str(out)]
    cmd += ["--loader-calls", cases_json] + (["--real-loader"] if real else [])
    result = _run(cmd, cwd=scratch)
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads((out / "probe.json").read_text(encoding="utf-8"))["cases"]


def _expected_paths(call: dict, **outcome) -> dict:
    """The three backbone load paths of PR #21's UnifiedTransformer, every load failing.

    Read from the PR #21 source: one process loads once, and the loader's error
    surfaces wrapped in a RuntimeError. In an initialized process group local
    rank 0 loads before the first barrier and every other rank after it; both
    barriers run, and the failed load becomes a RuntimeError, wrapped again.
    """

    def path(barriers_before: int, barriers: int, cause: str) -> dict:
        return {
            "calls": [{**call, **outcome, "barriers_before": barriers_before}],
            "barriers": barriers,
            "error": "RuntimeError",
            "cause": cause,
        }

    return {
        "single": path(0, 0, "OSError"),
        "rank0": path(0, 2, "RuntimeError"),
        "rank1": path(1, 2, "RuntimeError"),
    }


def _bound_call(snapshot: Path, revision: str = REVISION) -> dict:
    """PR #21's backbone call plus the binding: that revision, from that snapshot's cache."""
    call = _expected_backbone_call()
    call["kwargs"].update(revision=revision, cache_dir=str(snapshot.parents[2]))
    return call


def _loaded(*, rows: int, row0: list[float], eos: int) -> dict:
    return {
        "shape": [rows, WIDTH],
        "dtype": _expected_backbone_call()["kwargs"]["torch_dtype"],
        "row0": row0,
        "config_vocab_size": rows,
        "generation_eos_token_id": eos,
    }


@pytest.fixture(scope="module")
def unbound_loads(tmp_path_factory, resolution):
    cases = {"selector": resolution.hydra_cli, "launcher": resolution.launcher_cli}
    return _loader_probe(tmp_path_factory.mktemp("unbound_loads"), cases)


def test_an_unbound_run_calls_the_loader_exactly_as_pr21_does(unbound_loads):
    # Every path gets PR #21's arguments and nothing else: no revision and no
    # cache_dir, not even as None.
    expected = _expected_paths(_expected_backbone_call())
    for name in ("selector", "launcher"):
        assert unbound_loads[name]["model_config"]["llm_backbone_snapshot"] is None, name
        assert unbound_loads[name]["paths"] == expected, name


OTHER_REVISION = "1" * 40
# Loadable with the pinned layout: no decoder layers, and an input table and an
# untied head of TABLE_ROWS x 2048 in the two pinned shards.
LOADABLE_CONFIG = {
    **CHECKPOINT_CONFIG,
    "num_hidden_layers": 0,
    "intermediate_size": 8,
    "vocab_size": TABLE_ROWS,
    "pad_token_id": 1,
    "bos_token_id": None,
    "eos_token_id": 3,
}
VERIFIED_LOAD = {"rows": TABLE_ROWS, "row0": [0.0, 1.0, 2.0, 3.0], "eos": 50279}
OTHER_LOAD = {"rows": TABLE_ROWS + 1, "row0": [7.0] * 4, "eos": 2}


def _other_default_checkpoint(scratch: Path) -> None:
    """Another checkpoint in the child's default cache, which its refs/main names."""
    rows = OTHER_LOAD["rows"]
    snapshot = _fake_snapshot(
        scratch / "hf_home",
        config={**LOADABLE_CONFIG, "vocab_size": rows},
        revision=OTHER_REVISION,
        refs_main=OTHER_REVISION,
        rows=rows,
        fill=OTHER_LOAD["row0"][0],
    )
    generation = {"eos_token_id": OTHER_LOAD["eos"], "pad_token_id": 1}
    (snapshot / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8")


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha256(path) if path.is_file() else "<dir>"
        for path in sorted(root.rglob("*"))
    }


@pytest.fixture(scope="module")
def split_cache_loads(tmp_path_factory):
    """Snapshot A, verified and admitted, and a default cache B with another checkpoint."""
    scratch = tmp_path_factory.mktemp("split_cache")
    verified = _fake_snapshot(scratch / "verified", config=LOADABLE_CONFIG)
    _other_default_checkpoint(scratch)
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=_pin_for(verified))
    admission = _admit(snapshot_dir=verified, pin=arm)
    planning = admission.resolution.hydra_cli
    cases = {
        "admitted": admission.executable_cli,
        "planning": planning,
        # Bound to a revision only the default cache holds.
        "absent": (*planning, f"+{BINDING_KEY}={verified.parent / OTHER_REVISION}"),
    }
    before = _tree(scratch / "verified")
    loads = _loader_probe(scratch, cases, real=True)
    # The loads read the verified cache and wrote nothing into it.
    assert _tree(scratch / "verified") == before
    return verified, loads


def test_an_admitted_run_loads_the_verified_snapshot_not_the_default_cache(split_cache_loads):
    verified, loads = split_cache_loads
    assert loads["admitted"]["model_config"]["llm_backbone_snapshot"] == str(verified)
    expected = _expected_paths(_bound_call(verified), loaded=_loaded(**VERIFIED_LOAD))
    assert loads["admitted"]["paths"] == expected


def test_an_unbound_load_reads_whatever_the_default_cache_names(split_cache_loads):
    # The hazard the binding removes: the planning CLI loads by id, and the
    # default cache's refs/main names another checkpoint.
    _, loads = split_cache_loads
    expected = _expected_paths(_expected_backbone_call(), loaded=_loaded(**OTHER_LOAD))
    assert loads["planning"]["paths"] == expected


def test_a_bound_revision_missing_from_its_cache_never_falls_back(split_cache_loads):
    verified, loads = split_cache_loads
    call = _bound_call(verified, OTHER_REVISION)
    assert loads["absent"]["paths"] == _expected_paths(call, load_error="OSError")


def test_a_verified_snapshot_in_the_default_cache_loads_bound_or_not(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("matching_cache")
    verified = _fake_snapshot(scratch / "hf_home", config=LOADABLE_CONFIG)
    arm = dataclasses.replace(ref.OLMO_PR21_ARM, checkpoint=_pin_for(verified))
    admission = _admit(snapshot_dir=verified, pin=arm)
    cases = {"admitted": admission.executable_cli, "planning": admission.resolution.hydra_cli}
    loads = _loader_probe(scratch, cases, real=True)
    loaded = _loaded(**VERIFIED_LOAD)
    assert loads["admitted"]["paths"] == _expected_paths(_bound_call(verified), loaded=loaded)
    assert loads["planning"]["paths"] == _expected_paths(_expected_backbone_call(), loaded=loaded)


BOUND_SNAPSHOT = f"/x/hub/{REPO_DIR}/snapshots/{REVISION}"
NOT_A_SNAPSHOT = "llm_backbone_snapshot must be the absolute, normalized path"


def _binding_config(**fields) -> types.SimpleNamespace:
    values = {
        "llm_backbone_snapshot": BOUND_SNAPSHOT,
        "llm_backbone_id": MODEL_ID,
        "llm_tokenizer_id": TOKENIZER_DIR,
    }
    return types.SimpleNamespace(**{**values, **fields})


def test_the_binding_arguments_name_the_revision_and_its_cache(tmp_path, monkeypatch):
    from src.model import _backbone_snapshot_load_kwargs as load_kwargs

    monkeypatch.chdir(tmp_path)
    for backend in ("hf_ar", "local_ar", "u2_native", "nemotron_diffusion"):
        assert load_kwargs(_binding_config(llm_backbone_snapshot=None), backend) == {}
    assert load_kwargs(_binding_config(), "hf_ar") == {"revision": REVISION, "cache_dir": "/x/hub"}
    # An id that names a directory here would be loaded from it instead.
    (tmp_path / MODEL_ID).mkdir(parents=True)
    with pytest.raises(ValueError, match="names a local directory"):
        load_kwargs(_binding_config(), "hf_ar")


@pytest.mark.parametrize(
    ("fields", "backend", "message"),
    [
        ({}, "u2_native", "backend 'u2_native' takes none"),
        ({}, "local_ar", "backend 'local_ar' takes none"),
        ({"llm_backbone_snapshot": BOUND_SNAPSHOT[1:]}, "hf_ar", NOT_A_SNAPSHOT),
        ({"llm_backbone_snapshot": f"{BOUND_SNAPSHOT}/"}, "hf_ar", NOT_A_SNAPSHOT),
        (
            {"llm_backbone_snapshot": f"/x/hub/../hub/{REPO_DIR}/snapshots/{REVISION}"},
            "hf_ar",
            NOT_A_SNAPSHOT,
        ),
        (
            {"llm_backbone_snapshot": f"/x/hub/models--allenai--OLMo-1B-hf/snapshots/{REVISION}"},
            "hf_ar",
            NOT_A_SNAPSHOT,
        ),
        (
            {"llm_backbone_snapshot": f"/x/hub/{REPO_DIR}/snapshot/{REVISION}"},
            "hf_ar",
            NOT_A_SNAPSHOT,
        ),
        (
            {"llm_backbone_snapshot": f"/x/hub/{REPO_DIR}/snapshots/{REVISION.upper()}"},
            "hf_ar",
            NOT_A_SNAPSHOT,
        ),
        (
            {"llm_backbone_snapshot": f"/x/hub/{REPO_DIR}/snapshots/{REVISION[:39]}"},
            "hf_ar",
            NOT_A_SNAPSHOT,
        ),
        ({"llm_backbone_snapshot": f"/x/hub/{REPO_DIR}/snapshots/main"}, "hf_ar", NOT_A_SNAPSHOT),
        ({"llm_backbone_snapshot": Path(BOUND_SNAPSHOT)}, "hf_ar", NOT_A_SNAPSHOT),
        # The tokenizer would load by id from the default cache.
        ({"llm_tokenizer_id": MODEL_ID}, "hf_ar", "needs its own llm_tokenizer_id"),
        ({"llm_tokenizer_id": None}, "hf_ar", "needs its own llm_tokenizer_id"),
        ({"llm_tokenizer_id": ""}, "hf_ar", "needs its own llm_tokenizer_id"),
    ],
)
def test_a_binding_that_could_load_something_else_is_refused(fields, backend, message):
    from src.model import _backbone_snapshot_load_kwargs as load_kwargs

    with pytest.raises(ValueError, match=message):
        load_kwargs(_binding_config(**fields), backend)


def test_no_config_or_catalog_binds_the_backbone():
    paths = [*sorted(CONF.rglob("*.yaml")), REPO / CATALOG]
    assert [
        str(path.relative_to(REPO))
        for path in paths
        if "backbone_snapshot" in path.read_text(encoding="utf-8")
    ] == []


# ------------------------------------------- a local backbone directory on one rank

# The reason a rank refuses when the bound backbone id names a directory in its
# working directory, as src/model.py words it.
LOCAL_DIRECTORY = (
    f"llm_backbone_id '{MODEL_ID}' names a local directory, which from_pretrained would load "
    "instead of the bound snapshot"
)
LOAD_PATH_NAMES = ("single", "rank0", "rank1")
# Case -> (bound to BOUND_SNAPSHOT, the load paths whose working directory holds
# a directory named MODEL_ID).
GROUP_CASES = {
    "rank0_sees_it": (True, ["rank0"]),
    "rank1_sees_it": (True, ["rank1"]),
    "both_ranks_see_it": (True, ["rank0", "rank1"]),
    "one_process_sees_it": (True, ["single"]),
    "no_path_sees_it": (True, []),
    "unbound": (False, []),
    "unbound_every_path_sees_it": (False, list(LOAD_PATH_NAMES)),
}
GLOO_PAIR_TIMEOUT = 120  # seconds per rank process; the group itself waits at most 30 s


def _peer_refusal(accepted: int) -> str:
    """What an accepting rank of the two says when the other refused."""
    return (
        "another rank refused the bound snapshot, so this rank stops before loading too: "
        f"only {accepted} of 2 ranks accepted it. A rank refuses when llm_backbone_id "
        f"'{MODEL_ID}' names a local directory in its working directory, which "
        "from_pretrained would load instead of the bound snapshot"
    )


def _agreement(sent: int, received: int) -> dict:
    """A bound rank's one all-reduce: its acceptance as one int64, summed over the group.

    The probe's group is gloo, which reduces CPU tensors. The rank sends it
    before any barrier and any backbone load.
    """
    return {
        "op": "SUM",
        "options": ["op"],
        "dtype": "torch.int64",
        "shape": [1],
        "device": "cpu",
        "sent": [sent],
        "received": [received],
        "barriers_before": 0,
        "loads_before": 0,
    }


def _refused(message: str, collectives: list) -> dict:
    """A load path that raised the binding's ValueError before any load or barrier."""
    return {
        "calls": [],
        "barriers": 0,
        "error": "ValueError",
        "cause": None,
        "message": message,
        "collectives": collectives,
    }


def _plain(paths: dict) -> dict:
    """The load paths without their all-reduces and messages, as the other probes record."""
    return {
        name: {key: value for key, value in record.items() if key not in {"message", "collectives"}}
        for name, record in paths.items()
    }


@pytest.fixture(scope="module")
def group_loads(tmp_path_factory, resolution):
    """Each case on the three load paths, each path in its own working directory."""
    bound = (*resolution.hydra_cli, f"+{BINDING_KEY}={BOUND_SNAPSHOT}")
    cases = {
        name: list(bound if is_bound else resolution.hydra_cli)
        for name, (is_bound, _) in GROUP_CASES.items()
    }
    local_dirs = {name: on for name, (_, on) in GROUP_CASES.items()}
    scratch = tmp_path_factory.mktemp("group_loads")
    out = scratch / "out"
    cmd = [sys.executable, "-I", "-B", str(PROBE), "--repo", str(REPO), "--out", str(out)]
    cmd += ["--loader-calls", json.dumps(cases), "--local-dirs", json.dumps(local_dirs)]
    result = _run(cmd, cwd=scratch)
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads((out / "probe.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize(
    ("case", "refusing"),
    [
        ("rank0_sees_it", {"rank0"}),
        ("rank1_sees_it", {"rank1"}),
        ("both_ranks_see_it", {"rank0", "rank1"}),
    ],
)
def test_a_local_directory_on_one_rank_stops_both_before_any_barrier(group_loads, case, refusing):
    paths = group_loads[case]["paths"]
    accepted = 2 - len(refusing)
    # Both ranks send to the same all-reduce and get the same count back. Then
    # each raises before any barrier and any load: a refusing rank with the
    # reason, the other saying another rank refused.
    for name in ("rank0", "rank1"):
        refused = name in refusing
        message = LOCAL_DIRECTORY if refused else _peer_refusal(accepted)
        assert paths[name] == _refused(message, [_agreement(0 if refused else 1, accepted)]), name
    # One process sees no directory and loads as before, with no all-reduce.
    assert _plain(paths)["single"] == _expected_paths(_bound_call(Path(BOUND_SNAPSHOT)))["single"]
    assert paths["single"]["collectives"] == []


def test_one_process_refuses_a_local_directory_at_once(group_loads):
    paths = group_loads["one_process_sees_it"]["paths"]
    assert paths["single"] == _refused(LOCAL_DIRECTORY, [])
    # The ranks see none, so they agree and load as before.
    expected = _expected_paths(_bound_call(Path(BOUND_SNAPSHOT)))
    for name in ("rank0", "rank1"):
        assert _plain(paths)[name] == expected[name], name
        assert paths[name]["collectives"] == [_agreement(1, 2)], name


def test_bound_ranks_that_both_accept_agree_once_then_load(group_loads):
    paths = group_loads["no_path_sees_it"]["paths"]
    assert _plain(paths) == _expected_paths(_bound_call(Path(BOUND_SNAPSHOT)))
    assert {name: record["collectives"] for name, record in paths.items()} == {
        "single": [],
        "rank0": [_agreement(1, 2)],
        "rank1": [_agreement(1, 2)],
    }


@pytest.mark.parametrize("case", ["unbound", "unbound_every_path_sees_it"])
def test_an_unbound_run_adds_no_all_reduce(group_loads, unbound_loads, case):
    assert group_loads[case]["model_config"]["llm_backbone_snapshot"] is None
    paths = group_loads[case]["paths"]
    # PR #21's calls and barriers on every path, even beside a directory named
    # like the backbone id, and no all-reduce.
    assert _plain(paths) == unbound_loads["selector"]["paths"]
    assert [paths[name]["collectives"] for name in LOAD_PATH_NAMES] == [[], [], []]


@pytest.mark.parametrize(
    ("backend", "device"),
    [("gloo", "cpu"), ("xccl", "xpu"), ("nccl", "cuda"), ("mpi", None), ("ccl", None)],
)
def test_the_agreement_count_is_made_where_its_backend_reduces(
    tmp_path, monkeypatch, backend, device
):
    import torch
    import torch.distributed as dist
    from src.model import _backbone_snapshot_load_kwargs as load_kwargs

    monkeypatch.chdir(tmp_path)
    made, reduced = [], []
    make_tensor = torch.tensor

    def tensor(data, *, dtype=None, device=None):
        made.append((data, dtype, device))
        # Made on the CPU instead: this test runs without an accelerator.
        return make_tensor(data, dtype=dtype)

    def all_reduce(count, op=None):
        reduced.append((count.tolist(), op))
        count.mul_(2)  # the other rank accepted too

    def accelerator_call(*_args, **_kwargs):
        raise AssertionError("the agreement called an accelerator API")

    for module in (torch.cuda, torch.xpu):
        for name in ("is_available", "current_device", "device_count", "set_device"):
            monkeypatch.setattr(module, name, accelerator_call)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda *_args: backend)
    monkeypatch.setattr(dist, "get_world_size", lambda *_args: 2)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(torch, "tensor", tensor)
    if device is None:
        # Every rank of the group shares its backend, so every rank raises here.
        with pytest.raises(ValueError, match=f"this group's backend is '{backend}'"):
            load_kwargs(_binding_config(), "hf_ar")
        assert (made, reduced) == ([], [])
    else:
        kwargs = load_kwargs(_binding_config(), "hf_ar")
        assert kwargs == {"revision": REVISION, "cache_dir": "/x/hub"}
        assert made == [([1], torch.int64, device)]
        assert reduced == [([1], dist.ReduceOp.SUM)]


def _gloo_pair(scratch: Path, overrides, local_dir_on: list[str]) -> dict:
    """Run one case as ranks 0 and 1 of one real two-process gloo group on the CPU.

    The ranks meet through a file in ``scratch``, so no fixed port is needed.
    Each builds only its own rank path, with the real loader, barriers and
    all-reduce. Returns both rank records. A rank that started is killed and
    waited for whatever fails after it, starting the other rank included.
    """
    scratch.mkdir(parents=True)
    init = (scratch / "rendezvous").as_uri()
    ranks = []
    try:
        for rank in (0, 1):
            out, log = scratch / f"rank{rank}", scratch / f"rank{rank}.log"
            cmd = [sys.executable, "-I", "-B", str(PROBE), "--repo", str(REPO), "--out", str(out)]
            cmd += ["--loader-calls", json.dumps({"case": list(overrides)}), "--real-loader"]
            cmd += ["--local-dirs", json.dumps({"case": local_dir_on})]
            cmd += ["--group-rank", str(rank), "--group-init", init]
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(
                    cmd,
                    cwd=scratch,
                    env=_offline_env(scratch),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                ranks.append((out, log, process))
        for rank, (_, _, process) in enumerate(ranks):
            try:
                process.wait(timeout=GLOO_PAIR_TIMEOUT)
            except subprocess.TimeoutExpired:
                pytest.fail(f"gloo rank {rank} did not finish within {GLOO_PAIR_TIMEOUT} s")
    finally:
        for _, _, process in ranks:
            if process.poll() is None:
                process.kill()
                process.wait()
    paths = {}
    for out, log, process in ranks:
        assert process.returncode == 0, log.read_text(encoding="utf-8")[-4000:]
        case = json.loads((out / "probe.json").read_text(encoding="utf-8"))["cases"]["case"]
        paths.update(case["paths"])
    return paths


@pytest.fixture(scope="module")
def gloo_loads(tmp_path_factory, resolution):
    """A verified snapshot, and two real gloo pairs bound to it: one with a local directory."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("BLOCKED: torch.distributed with the gloo backend is not available")
    scratch = tmp_path_factory.mktemp("gloo_loads")
    verified = _fake_snapshot(scratch / "verified", config=LOADABLE_CONFIG)
    bound = (*resolution.hydra_cli, f"+{BINDING_KEY}={verified}")
    return verified, {
        "rank0_sees_it": _gloo_pair(scratch / "refusal", bound, ["rank0"]),
        "no_rank_sees_it": _gloo_pair(scratch / "control", bound, []),
    }


def test_two_gloo_ranks_both_stop_when_only_one_sees_a_local_directory(gloo_loads):
    _, loads = gloo_loads
    # Both ranks reach the one real all-reduce, then both raise; neither loads
    # or waits at a barrier.
    assert loads["rank0_sees_it"] == {
        "rank0": _refused(LOCAL_DIRECTORY, [_agreement(0, 1)]),
        "rank1": _refused(_peer_refusal(1), [_agreement(1, 1)]),
    }


def test_two_gloo_ranks_that_both_accept_load_the_bound_snapshot(gloo_loads):
    verified, loads = gloo_loads
    paths = loads["no_rank_sees_it"]
    expected = _expected_paths(_bound_call(verified), loaded=_loaded(**VERIFIED_LOAD))
    assert _plain(paths) == {name: expected[name] for name in ("rank0", "rank1")}
    assert [paths[name]["collectives"] for name in ("rank0", "rank1")] == [[_agreement(1, 2)]] * 2


class _StartedRank:
    """A fake rank process that is still running and records what is done to it."""

    def __init__(self) -> None:
        self.events: list = []

    def poll(self):
        self.events.append("poll")
        return None

    def kill(self) -> None:
        self.events.append("kill")

    def wait(self, timeout=None):
        self.events.append(("wait", timeout))
        return -9


def test_a_gloo_pair_stops_rank_0_when_rank_1_cannot_start(tmp_path, monkeypatch):
    # PRI-159, with fake processes only: spawning rank 1 fails after rank 0 started.
    calls, started = [], []

    def popen(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 2:
            raise OSError("synthetic second spawn failure")
        started.append(_StartedRank())
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(OSError, match="synthetic second spawn failure"):
        _gloo_pair(tmp_path / "pair", ("x=1",), [])
    assert [cmd[cmd.index("--group-rank") + 1] for cmd in calls] == ["0", "1"]
    assert len(started) == 1
    assert started[0].events == ["poll", "kill", ("wait", None)]


def test_a_gloo_pair_stops_rank_0_when_rank_1s_log_cannot_be_opened(tmp_path, monkeypatch):
    # Fake processes only. Starting rank 0 leaves a directory where rank 1's
    # log goes, so opening that log fails before rank 1 is spawned.
    started = []

    def popen(cmd, *, cwd, **kwargs):
        (Path(cwd) / "rank1.log").mkdir()
        started.append(_StartedRank())
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(OSError) as caught:
        _gloo_pair(tmp_path / "pair", ("x=1",), [])
    assert Path(caught.value.filename) == tmp_path / "pair" / "rank1.log"
    assert len(started) == 1
    assert started[0].events == ["poll", "kill", ("wait", None)]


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


def _git_env() -> dict[str, str]:
    # No GIT_DIR, GIT_WORK_TREE or GIT_INDEX_FILE from the caller can redirect a check.
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=_git_env(),
    )
    return result.stdout


def _baseline_problem(path: Path, *, revision: str = BASELINE_REVISION) -> str | None:
    """Why ``path`` is not a clean, unaugmented checkout at ``revision``; None if it is."""
    if not path.is_dir():
        return f"{BASELINE_ENV} does not name a directory"
    try:
        top = _git(path, "rev-parse", "--show-toplevel").strip()
        head = _git(path, "rev-parse", "--verify", "HEAD").strip()
    except subprocess.CalledProcessError:
        return f"{BASELINE_ENV} does not name a git checkout"
    if Path(top).resolve() != path.resolve():
        return f"{BASELINE_ENV} names a directory inside a checkout, not its top level"
    if head != revision:
        return f"{BASELINE_ENV} is at {head}; the PR #21 baseline is {revision}"
    if _git(path, "status", "--porcelain", "--untracked-files=no"):
        return f"{BASELINE_ENV} has tracked changes"
    # Lowercase tags are assume-unchanged files and S skip-worktree ones: git
    # status does not report changes to either.
    hidden = [line for line in _git(path, "ls-files", "-v").splitlines() if line[:2] != "H "]
    if hidden:
        return (
            f"{BASELINE_ENV} hides {len(hidden)} tracked files from git status "
            "(assume-unchanged or skip-worktree)"
        )
    # Without --exclude-standard, ignored files are listed too.
    others = [name for name in _git(path, "ls-files", "--others", "-z").split("\0") if name]
    if others:
        return (
            f"{BASELINE_ENV} holds {len(others)} untracked or ignored files, which the probe "
            f"could import, such as {others[0]}"
        )
    if not (path / LAUNCHER).is_file():
        return f"{BASELINE_ENV} has no {LAUNCHER}"
    return None


def _baseline_checkout(environ, *, revision: str = BASELINE_REVISION) -> Path:
    value = environ.get(BASELINE_ENV, "").strip()
    if not value:
        pytest.skip(
            f"BLOCKED: {BASELINE_ENV} is not set; it names a clean checkout of the PR #21 "
            f"OLMo baseline at {revision}"
        )
    path = Path(value)
    problem = _baseline_problem(path, revision=revision)
    if problem is not None:
        pytest.fail(problem, pytrace=False)
    return path


@pytest.fixture(scope="module")
def baseline() -> Path:
    # Checked before anything imports from or runs in the checkout.
    return _baseline_checkout(os.environ)


def _git_write(repo: Path, *args: str) -> None:
    """Run git in a throwaway repository, with no system or global configuration."""
    env = {**_git_env(), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    identity = ("-c", "user.name=probe", "-c", "user.email=probe@localhost")
    subprocess.run(
        ["git", "-C", str(repo), "-c", "init.defaultBranch=main", *identity, *args],
        capture_output=True,
        check=True,
        env=env,
    )


def _throwaway_checkout(root: Path) -> tuple[Path, str]:
    """A clean checkout of the files the baseline shares with this branch, and its HEAD."""
    for name in BASELINE_SAME_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, target)
    (root / ".gitignore").write_text("*.log\n__pycache__/\n", encoding="utf-8")
    _git_write(root, "init", "-q")
    _git_write(root, "add", "-A")
    _git_write(root, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "probe")
    return root, _git(root, "rev-parse", "HEAD").strip()


def test_the_baseline_check_accepts_a_clean_checkout_at_its_revision(tmp_path):
    checkout, head = _throwaway_checkout(tmp_path / "checkout")
    assert _baseline_problem(checkout, revision=head) is None
    assert _baseline_checkout({BASELINE_ENV: str(checkout)}, revision=head) == checkout
    with pytest.raises(pytest.skip.Exception, match=f"^BLOCKED: {BASELINE_ENV} is not set"):
        _baseline_checkout({BASELINE_ENV: " "})


def test_a_clean_baseline_at_another_revision_fails_first(tmp_path):
    checkout, head = _throwaway_checkout(tmp_path / "checkout")
    assert head != BASELINE_REVISION
    with pytest.raises(pytest.fail.Exception) as failed:
        _baseline_checkout({BASELINE_ENV: str(checkout)})
    assert (
        str(failed.value)
        == f"{BASELINE_ENV} is at {head}; the PR #21 baseline is {BASELINE_REVISION}"
    )


def _add(relative: str, text: str = "x = 1\n"):
    def overlay(repo: Path) -> None:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    return overlay


def _edit_hidden(flag: str | None):
    def overlay(repo: Path) -> None:
        if flag is not None:
            _git_write(repo, "update-index", flag, "src/data/chatml.py")
        with (repo / "src/data/chatml.py").open("a", encoding="utf-8") as handle:
            handle.write("CHANGED = True\n")

    return overlay


UNTRACKED = "holds 1 untracked or ignored files, which the probe could import"


@pytest.mark.parametrize(
    ("overlay", "message"),
    [
        (_add("src/extra.py"), f"{UNTRACKED}, such as src/extra.py"),
        (_add("torch.py"), f"{UNTRACKED}, such as torch.py"),
        (_add("src/data/sitecustomize.py"), UNTRACKED),
        (_add("src/conf/exp/extra.yaml", "id: extra\n"), UNTRACKED),
        (_add("tokenizers/prism-olmo-1b-omnimodal/added_tokens.json", "{}\n"), UNTRACKED),
        # Ignored files count too.
        (_add("run.log", "log\n"), f"{UNTRACKED}, such as run.log"),
        (_add("src/data/__pycache__/chatml.cpython-312.pyc", "pyc\n"), UNTRACKED),
        (_edit_hidden(None), "has tracked changes"),
        (_edit_hidden("--assume-unchanged"), "hides 1 tracked files from git status"),
        (_edit_hidden("--skip-worktree"), "hides 1 tracked files from git status"),
    ],
)
def test_a_baseline_with_anything_the_probe_could_import_is_refused(tmp_path, overlay, message):
    checkout, head = _throwaway_checkout(tmp_path / "checkout")
    overlay(checkout)
    problem = _baseline_problem(checkout, revision=head)
    assert problem is not None and problem.startswith(BASELINE_ENV)
    assert message in problem


def test_the_baseline_must_be_the_top_of_a_checkout(tmp_path):
    checkout, head = _throwaway_checkout(tmp_path / "checkout")
    assert "inside a checkout" in _baseline_problem(checkout / "src", revision=head)
    (tmp_path / "plain").mkdir()
    assert _baseline_problem(tmp_path / "plain", revision=head) is not None
    assert "does not name a directory" in _baseline_problem(tmp_path / "absent", revision=head)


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


def test_the_original_pr21_checkout_calls_the_loader_the_same_way(
    baseline, resolution, unbound_loads, tmp_path_factory
):
    state = ("status", "--porcelain", "--ignored=matching", "--untracked-files=all")
    before = (_git(baseline, "rev-parse", "HEAD"), _git(baseline, *state))
    # PR #21 has no selector preset; its run is the launcher CLI.
    scratch = tmp_path_factory.mktemp("baseline_loads")
    loads = _loader_probe(scratch, {"launcher": resolution.launcher_cli}, repo=baseline)
    assert (_git(baseline, "rev-parse", "HEAD"), _git(baseline, *state)) == before

    original = loads["launcher"]
    assert original["paths"] == unbound_loads["launcher"]["paths"]
    assert original["paths"] == unbound_loads["selector"]["paths"]
    # The baseline predates the backend fields and the binding; all else is equal.
    expected = _copy(unbound_loads["launcher"]["model_config"])
    fields = ("backend", "backend_contract_version", "llm_backbone_snapshot")
    expected.update(dict.fromkeys(fields, "<absent>"))
    assert original["model_config"] == expected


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
