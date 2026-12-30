"""The KEGG-only U2 smoke run: the config parses and the launcher dry run accepts it."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests"))

import yaml  # noqa: E402

from test_launch_u2 import DESIGNS, _asset_env, _run, _u2_args  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "u2_kegg_smoke.yaml"
DESIGN = "PRISM-U2-PRODUCTION-KEGG-SMOKE"


def test_config_parses_as_a_workflow_config():
    from src.data import kegg_u2_stream as kegg
    from src.training import arm_workflow as aw
    from src.training import backend_train as bt

    config, _ = bt.workflow_config(
        {"config": str(CONFIG)}, arm="u2_native", seed=42, world_size=6, output_dir="out"
    )
    assert config.regime == "single_kegg_qa"
    assert config.ranks == 6 and config.windows <= 20
    streams = config.options["native_streams"]
    assert list(streams) == ["kegg_qa"]
    kegg_options = streams["kegg_qa"]
    assert set(kegg_options) <= kegg.OPTION_KEYS | {"root"} | {"trace_dir"}
    assert kegg_options["answer_style"] == "reasoning_answer"
    assert 2 * kegg_options["max_dna_length"] < kegg.U2_POSITIONS
    assert aw.WorkflowConfig.from_mapping(config.to_dict()) == config


def test_config_holds_no_path():
    text = CONFIG.read_text()
    data = yaml.safe_load(text)
    kegg_options = data["options"]["native_streams"]["kegg_qa"]
    assert kegg_options["root"].startswith("${PRISM_") and kegg_options["dna_tokenizer"].startswith(
        "${PRISM_"
    )
    assert all(not line.split(":")[-1].strip().startswith("/") for line in text.splitlines())


def test_stream_expands_environment_placeholders(tmp_path, monkeypatch):
    from src.data import kegg_u2_stream as kegg

    (tmp_path / "tok").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("PRISM_KEGG_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("PRISM_KEGG_DNA_TOKENIZER", str(tmp_path / "tok"))
    options = yaml.safe_load(CONFIG.read_text())["options"]["native_streams"]["kegg_qa"]
    factories = kegg.factories_from_options(options, ranks=6)
    assert sorted(factories) == list(range(6))


def test_design_entry_shape():
    doc = yaml.safe_load(DESIGNS.read_text())
    entry = next(d for d in doc["experiments"] if d["id"] == "PRISM-U2-PRODUCTION")
    variant = next(v for v in entry["variants"] if v["id"] == DESIGN)
    assert variant["resources"]["ngpus"] == 6
    assert variant["resources"]["walltime"] == "00:30:00"
    assert variant["overrides"]["+u2_train.config"] == "configs/u2_kegg_smoke.yaml"
    assert variant["overrides"]["+training.max_dna_length"] == 128


def test_launcher_dry_run_accepts_the_design(tmp_path: Path):
    env = _asset_env(tmp_path)
    env["PRISM_KEGG_ROOT"] = "/data/kegg"
    env["PRISM_KEGG_DNA_TOKENIZER"] = "/data/nt_tokenizer"
    args = _u2_args("--design", DESIGN, "--output-dir", str(tmp_path / "run-out"))
    res = _run("launch_aurora_unified.py", tmp_path, args, env)
    assert res.returncode == 0, res.stderr + res.stdout
    text = res.stdout
    assert 'export PRISM_KEGG_DNA_TOKENIZER="/data/nt_tokenizer"' in text
    assert "export HF_HUB_OFFLINE=1" in text
    train = text.splitlines()[-1]
    assert "+u2_train.config=configs/u2_kegg_smoke.yaml" in train
    assert "+training.max_dna_length=128" in train
    assert "data.kegg_root=/data/kegg" in train
