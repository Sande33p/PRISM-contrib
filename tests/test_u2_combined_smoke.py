"""The combined U2 smoke run: the config parses and the launcher dry run accepts it."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests"))

import yaml  # noqa: E402

from test_launch_u2 import DESIGNS, _asset_env, _run, _u2_args  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "u2_combined_smoke.yaml"
DESIGN = "PRISM-U2-PRODUCTION-COMBINED-SMOKE"
TASKS = ["alm_core", "scits_qa", "kegg_qa"]


def test_config_parses_as_a_workflow_config():
    from src.data import kegg_u2_stream as kegg
    from src.training import arm_workflow as aw
    from src.training import backend_train as bt

    config, _ = bt.workflow_config(
        {"config": str(CONFIG)}, arm="u2_native", seed=42, world_size=6, output_dir="out"
    )
    assert config.ranks == 6 and config.windows <= 20
    assert config.options["text_route_only"] is True
    # Tulu 3 is left out of the plan, and no Tulu 3 stream is configured.
    assert config.options["exclude_tasks"] == ["text_lm"] and "text_stream" not in config.options
    assert bt.plan_tasks(config) == tuple(TASKS)
    streams = config.options["native_streams"]
    assert list(streams) == TASKS
    assert streams["scits_qa"]["pooling"] == "mean"
    assert 2 * streams["kegg_qa"]["max_dna_length"] < kegg.U2_POSITIONS
    assert aw.WorkflowConfig.from_mapping(config.to_dict()) == config


def test_more_than_one_lane_per_rank_is_refused_before_the_model_loads():
    import pytest
    from src.training import backend_train as bt

    with pytest.raises(bt.BackendTrainError, match="per_rank_batch is 2, but the U2 data streams"):
        bt.workflow_config(
            {"config": str(CONFIG), "per_rank_batch": 2},
            arm="u2_native",
            seed=42,
            world_size=6,
            output_dir="out",
        )


def test_kegg_rows_fit_the_text_cap_with_answer_only():
    """With the reasoning every KEGG row read on Aurora was over max_chars, so all were skipped.

    The combined smoke uses answer_only for KEGG, like the KEGG-only smoke.
    """
    from src.data import kegg_u2_stream as kegg

    def kegg_options(name):
        data = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
        return data["options"]["native_streams"]["kegg_qa"]

    combined, kegg_only = kegg_options("u2_combined_smoke"), kegg_options("u2_kegg_smoke")
    assert "answer_only" in kegg.ANSWER_STYLES
    assert combined["answer_style"] == kegg_only["answer_style"] == "answer_only"
    assert combined["max_chars"] == 1200


def test_stream_option_keys_are_known():
    from src.data import alm_u2_stream, kegg_u2_stream, scits_u2_stream

    options = yaml.safe_load(CONFIG.read_text())["options"]["native_streams"]
    assert set(options["alm_core"]) <= alm_u2_stream.OPTION_KEYS
    assert set(options["scits_qa"]) <= scits_u2_stream.OPTION_KEYS
    assert set(options["kegg_qa"]) <= kegg_u2_stream.OPTION_KEYS | {"root"}


def test_config_holds_no_path():
    text = CONFIG.read_text()
    data = yaml.safe_load(text)
    streams = data["options"]["native_streams"]
    for key in ("alm_root", "orb_cache"):
        assert streams["alm_core"][key].startswith("${PRISM_")
    assert streams["scits_qa"]["root"].startswith("${PRISM_")
    assert streams["kegg_qa"]["root"].startswith("${PRISM_")
    assert all(not line.split(":")[-1].strip().startswith("/") for line in text.splitlines())


def test_preset_covers_the_three_modality_tasks():
    mixture = yaml.safe_load((REPO_ROOT / "src/conf/data/omnimodal_u2.yaml").read_text())
    preset = mixture["presets"]["u2_text_route_no_tulu3"]
    tasks = {t for group in preset["within_modality"].values() for t in group}
    assert tasks == set(TASKS)
    assert set(preset["modality_weights"]) == {"crystal", "time_series", "dna"}


def test_design_entry_shape():
    doc = yaml.safe_load(DESIGNS.read_text())
    entry = next(d for d in doc["experiments"] if d["id"] == "PRISM-U2-PRODUCTION")
    variant = next(v for v in entry["variants"] if v["id"] == DESIGN)
    assert variant["resources"]["ngpus"] == 6
    # The first combined smoke on Aurora needed 22 to 27 minutes (about 19 before the first
    # window); one hour leaves margin for a slower start.
    assert variant["resources"]["walltime"] == "01:00:00"
    overrides = variant["overrides"]
    assert overrides["+u2_train.config"] == "configs/u2_combined_smoke.yaml"
    assert overrides["data.mixture_preset"] == "u2_text_route_no_tulu3"
    assert overrides["training.max_steps"] == 10
    assert overrides["training.save_every_n_steps"] == 5
    assert overrides["training.eval_every_n_steps"] == 10


def test_streams_expand_environment_placeholders(tmp_path, monkeypatch):
    import pytest
    from src.data import alm_u2_stream, scits_u2_stream

    options = yaml.safe_load(CONFIG.read_text())["options"]["native_streams"]
    monkeypatch.setenv("PRISM_SCITS_ROOT", str(tmp_path / "scits"))
    with pytest.raises(FileNotFoundError) as exc:
        scits_u2_stream.factories_from_options(options["scits_qa"], ranks=6)
    assert str(tmp_path / "scits") in str(exc.value)
    monkeypatch.setenv("PRISM_ALM_ROOT", str(tmp_path / "alm"))
    monkeypatch.setenv("PRISM_ALM_ORB_CACHE", str(tmp_path / "orb"))
    with pytest.raises(Exception) as exc2:
        alm_u2_stream.factories_from_options(options["alm_core"], ranks=6)
    assert "${" not in str(exc2.value)


def test_launcher_dry_run_accepts_the_design(tmp_path: Path):
    env = _asset_env(tmp_path)
    env["PRISM_KEGG_ROOT"] = "/data/kegg"
    env["PRISM_KEGG_DNA_TOKENIZER"] = "/data/nt_tokenizer"
    env["PRISM_SCITS_ROOT"] = "/data/scits"
    env["PRISM_ALM_ORB_CACHE"] = "/data/orb"
    # No PRISM_TULU3_ROOT: the smoke reads no Tulu 3 data.
    args = _u2_args("--design", DESIGN, "--output-dir", str(tmp_path / "run-out"))
    res = _run("launch_aurora_unified.py", tmp_path, args, env)
    assert res.returncode == 0, res.stderr + res.stdout
    train = res.stdout.splitlines()[-1]
    assert "+u2_train.config=configs/u2_combined_smoke.yaml" in train
    assert train.count("+u2_train.config=") == 1
    assert "data.mixture_preset=u2_text_route_no_tulu3" in train
    assert "tulu3_root" not in train
    assert "+training.max_dna_length=128" in train
    assert "data.kegg_root=/data/kegg" in train
