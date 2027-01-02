"""Tests for the U2 production launch path: dry-run plan, config and readiness tool."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
DESIGNS = REPO_ROOT / "experiments" / "prism_designs.yaml"
_spec = importlib.util.spec_from_file_location("_u2_opts", REPO_ROOT / "src/backends/u2_options.py")
_opts = importlib.util.module_from_spec(_spec)
sys.modules["_u2_opts"] = _opts
_spec.loader.exec_module(_opts)
ASSET_VARS = tuple(v for k, v in _opts.ASSET_ENV.items() if k != "tokenizer_digest")


def _run(launcher: str, tmp_path: Path, extra: list[str], env_extra: dict[str, str] | None = None):
    wds = tmp_path / "wds"
    (wds / "shards").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hf").mkdir(exist_ok=True)
    (wds / "manifest.json").write_text('{"num_shards":1,"total_written":1}')
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VENV_PATH": "/venvs/pr21",
        **(env_extra or {}),
    }
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(TOOLS / launcher),
        "--nodes",
        "4",
        "--id",
        "T-u2",
        "--batch",
        "--dry-run",
        "--prism-dir",
        str(REPO_ROOT),
        "--shared-hf-home",
        str(tmp_path / "hf"),
        "--webdataset-dir",
        str(wds),
        *extra,
    ]
    return subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


def _u2_args(*more: str) -> list[str]:
    return [
        "--storage",
        "u2",
        "--file",
        str(DESIGNS),
        "--use-shared-venv",
        "--cpus-per-task",
        "8",
        "--print-script",
        *more,
    ]


def _asset_env(tmp_path: Path) -> dict[str, str]:
    env = {var: str(tmp_path / var.lower()) for var in ASSET_VARS}
    for var in ASSET_VARS:
        if var.endswith("SHA256"):
            env[var] = "sha256:" + "a" * 64
    env["PRISM_ALM_ROOT"] = "/data/alm"
    return env


def test_u2_dry_run_prints_plan(tmp_path: Path):
    out = tmp_path / "run-out"
    res = _run(
        "launch_aurora_unified.py",
        tmp_path,
        _u2_args("--output-dir", str(out), "--resume-from-checkpoint", "/ckpt/step_500"),
        _asset_env(tmp_path),
    )
    assert res.returncode == 0, res.stderr + res.stdout
    text = res.stdout
    assert "U2 run:" in text
    assert text.index("--- Job script ---") < text.index("--- mpiexec line ---")
    assert text.index("--- mpiexec line ---") < text.index("--- train command")
    assert "-n 24 -ppn 6 --cpu-bind depth --depth 8" in text
    assert 'export DIST_STRATEGY="ddp"' in text
    assert "export ZE_AFFINITY_MASK=$LOCAL_RANK" in text
    assert 'export PRISM_U2_CHECKPOINT_ROOT="' in text
    assert "export HF_HUB_OFFLINE=1" in text
    assert "export TRANSFORMERS_OFFLINE=1" in text
    assert 'export PRISM_ALM_ROOT="/data/alm"' in text
    train = text.splitlines()[-1]
    assert train.startswith("python src/train.py model=u2_native_omnimodal training=u2_production")
    assert "data.alm_root=/data/alm" in train
    assert "training.u2.text_route_only=True" in train
    assert f"hydra.run.dir={out}" in train
    assert "training.resume_from_checkpoint=/ckpt/step_500" in train
    assert "WARNING: U2 asset" not in text
    assert not list((tmp_path / "jobs").glob("*")) == []  # the script was written


def test_u2_tile_stride_expression(tmp_path: Path):
    res = _run(
        "launch_aurora_unified.py", tmp_path, _u2_args("--tile-stride", "2"), _asset_env(tmp_path)
    )
    assert res.returncode == 0, res.stderr
    assert "export ZE_AFFINITY_MASK=$((LOCAL_RANK * 2))" in res.stdout


def test_u2_missing_assets_warn_on_dry_run_and_fail_otherwise(tmp_path: Path):
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), {})
    assert res.returncode == 0
    assert "WARNING: U2 asset variables not set" in res.stdout + res.stderr


def test_u2_requires_shared_venv_and_ddp(tmp_path: Path):
    args = ["--storage", "u2", "--file", str(DESIGNS), "--cpus-per-task", "8"]
    res = _run("launch_aurora_unified.py", tmp_path, args, _asset_env(tmp_path))
    assert res.returncode != 0
    assert "use-shared-venv" in res.stdout + res.stderr
    res = _run(
        "launch_aurora_unified.py",
        tmp_path,
        _u2_args("--use-accelerate"),
        _asset_env(tmp_path),
    )
    assert res.returncode != 0


def test_unified_u2_alias_injects_default_design(tmp_path: Path):
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), _asset_env(tmp_path))
    assert res.returncode == 0
    jobs = list((tmp_path / "jobs").glob("*"))
    assert jobs and all("PRISM-U2-PRODUCTION-TEXT-ROUTE" in p.read_text() for p in jobs[:1])


def test_non_u2_design_output_has_no_u2_block(tmp_path: Path):
    res = _run(
        "launch_aurora_web.py",
        tmp_path,
        ["--file", str(DESIGNS), "--design", "PRISM-IMAGE-ONLY-2N"],
    )
    assert res.returncode == 0, res.stderr
    script = next((tmp_path / "jobs").glob("*")).read_text()
    assert "PRISM_U2_" not in script
    assert "export ZE_AFFINITY_MASK=$LOCAL_RANK" in script


def test_design_variants_are_complete():
    doc = yaml.safe_load(DESIGNS.read_text())
    entry = next(d for d in doc["experiments"] if d["id"] == "PRISM-U2-PRODUCTION")
    ids = {v["id"] for v in entry["variants"]}
    assert "PRISM-U2-PRODUCTION-TEXT-ROUTE" in ids
    for variant in entry["variants"]:
        assert variant["resources"]["ngpus"] == 6


def test_u2_backend_selected_follows_defaults():
    from tools._launch_common import load_model_group_config
    from tools._launch_u2 import u2_backend_selected

    group = load_model_group_config(REPO_ROOT, "u2_native_omnimodal")
    assert u2_backend_selected(group, {}, [], REPO_ROOT) is True
    other = load_model_group_config(REPO_ROOT, "prism_olmo_1b_omnimodal")
    assert u2_backend_selected(other, {}, [], REPO_ROOT) is False


def test_hydra_compose_u2_production():
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(REPO_ROOT / "src" / "conf"), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=["model=u2_native_omnimodal", "training=u2_production"],
        )
    assert cfg.model.backend == "u2_native"
    assert cfg.training.max_steps == 5000
    assert cfg.training.u2.grad_clip == 1.0


def test_text_route_preset_matches_restriction():
    pytest.importorskip("torch")
    from src.training.u2_example_store import text_route_mixture

    mixture = yaml.safe_load((REPO_ROOT / "src/conf/data/omnimodal_u2.yaml").read_text())
    expected = text_route_mixture(mixture, "joint_6task_tulu3")["presets"]["joint_6task_tulu3"]
    ours = mixture["presets"]["u2_text_route_tulu3"]
    assert json.dumps(ours, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_the_designs_preset_is_the_text_route_mixture_without_tulu():
    """u2_text_route_no_tulu3 is the restriction with text_lm excluded: a third per modality."""
    pytest.importorskip("torch")
    import math

    from src.data.hierarchical_mixture import resolve_hierarchical_preset
    from src.training.u2_example_store import text_route_mixture

    mixture = yaml.safe_load((REPO_ROOT / "src/conf/data/omnimodal_u2.yaml").read_text())
    derived = text_route_mixture(mixture, "joint_6task_tulu3", exclude=["text_lm"])
    want = resolve_hierarchical_preset(derived, "joint_6task_tulu3", expand_buckets=True)
    got = resolve_hierarchical_preset(mixture, "u2_text_route_no_tulu3", expand_buckets=True)
    assert set(got) == set(want) == {"alm_core", "scits_qa", "kegg_qa"}
    # The tolerance backend_train.check_mixture compares a design's preset with.
    assert all(math.isclose(got[key], want[key], rel_tol=1e-9, abs_tol=1e-12) for key in want)
    assert all(math.isclose(value, 1 / 3, rel_tol=1e-9) for value in got.values())
    ours = mixture["presets"]["u2_text_route_no_tulu3"]
    assert ours["within_modality"] == derived["presets"]["joint_6task_tulu3"]["within_modality"]


# --------------------------------------------------------------------------- opt-in rank settings

OPT_IN = {"PRISM_U2_HF_HUB_CACHE": "/caches/u2-hub", "PRISM_U2_PYTHONPATH": "/overlay/a:/overlay/b"}


OVERLAY_LINE = (
    'case "${PYTHONPATH:-}" in "$PRISM_U2_PYTHONPATH"|"$PRISM_U2_PYTHONPATH":*) ;; '
    '*) export PYTHONPATH="$PRISM_U2_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" ;; esac'
)


def test_u2_rank_env_block_is_empty_unless_opted_in():
    from tools._launch_u2 import U2_PYTHONPATH_LINE, u2_rank_env_block

    assert u2_rank_env_block([]) == ""
    assert u2_rank_env_block([("PRISM_U2_CHECKPOINT_ROOT", "/ckpt")]) == ""
    block = u2_rank_env_block(sorted(OPT_IN.items()))
    assert "'" not in block  # the rank block is one single-quoted string
    assert U2_PYTHONPATH_LINE == OVERLAY_LINE
    assert block.splitlines()[1:] == [
        "# --- U2 opt-in settings (PRISM_U2_HF_HUB_CACHE, PRISM_U2_PYTHONPATH) ---",
        'export HF_HUB_CACHE="$PRISM_U2_HF_HUB_CACHE"',
        'export TRANSFORMERS_CACHE="$PRISM_U2_HF_HUB_CACHE"',
        OVERLAY_LINE,
    ]
    only_path = u2_rank_env_block([("PRISM_U2_PYTHONPATH", "/overlay")])
    assert "PYTHONPATH" in only_path and "CACHE" not in only_path


def _rank_block(script: str) -> str:
    start = script.index("bash -lc '") + len("bash -lc '")
    return script[start : script.index("\n'\n", start)]


def _check_opt_in_order(rank: str) -> None:
    shared = rank.index('export TRANSFORMERS_CACHE="')
    mine = rank.index('export TRANSFORMERS_CACHE="$PRISM_U2_HF_HUB_CACHE"')
    assert shared < mine < rank.index("python src/train.py")
    assert rank.index("bin/activate") < rank.index('export PYTHONPATH="$PRISM_U2_PYTHONPATH')


def test_u2_opt_in_settings_follow_the_shared_hf_exports_in_each_rank(tmp_path: Path):
    env = {**_asset_env(tmp_path), **OPT_IN}
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), env)
    assert res.returncode == 0, res.stderr + res.stdout
    script = next((tmp_path / "jobs").glob("*")).read_text()
    for key, value in OPT_IN.items():
        assert f'export {key}="{value}"' in script  # forwarded to the job like any PRISM_U2_*
    rank = _rank_block(script)
    _check_opt_in_order(rank)
    # Run the last cache exports and the opt-in lines the way a rank does: the opt-in values win.
    # Start at the HF_HOME export right before them; earlier ones sit above the shard wait loops.
    start = rank.rindex('export HF_HOME="', 0, rank.index("# --- U2 opt-in"))
    lines = rank[start : rank.index("# CRITICAL: Force offline")]
    assert "while " not in lines
    shell = subprocess.run(
        ["/bin/bash", "-c", lines + '\necho "$TRANSFORMERS_CACHE|$HF_HUB_CACHE|$PYTHONPATH"'],
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "/site", **OPT_IN},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert shell.stdout.strip() == "/caches/u2-hub|/caches/u2-hub|/overlay/a:/overlay/b:/site"


def test_u2_run_without_opt_in_keeps_the_shared_hf_exports(tmp_path: Path):
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    script = next((tmp_path / "jobs").glob("*")).read_text()
    assert "U2 opt-in" not in script and "PRISM_U2_HF_HUB_CACHE" not in script
    assert f'export TRANSFORMERS_CACHE="{tmp_path / "hf"}"' in _rank_block(script)


def test_daos_launcher_applies_the_u2_opt_in_settings_too(tmp_path: Path):
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USER": "tester",
        "VENV_PATH": "/venvs/pr21",
        **_asset_env(tmp_path),
        **OPT_IN,
    }
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(TOOLS / "launch_aurora_daos.py"),
        *("--nodes", "1", "--id", "T-u2", "--batch", "--dry-run"),
        *("--prism-dir", str(REPO_ROOT), "--file", str(DESIGNS)),
        *("--design", "PRISM-U2-PRODUCTION-KEGG-SMOKE", "--use-shared-venv"),
        *("--cpus-per-task", "8", "--output-dir", str(tmp_path / "out")),
    ]
    res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr + res.stdout
    _check_opt_in_order(_rank_block(next((tmp_path / "jobs").glob("*")).read_text()))


# ------------------------------------------------- webdataset: overlay first, never pip-installed


def _fake_python(tmp_path: Path) -> Path:
    """A ``python`` that imports webdataset only when ``/overlay/b`` is on PYTHONPATH."""
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    fake = bin_dir / "python"
    fake.write_text('#!/bin/sh\ncase ":$PYTHONPATH:" in *:/overlay/b:*) exit 0 ;; esac\nexit 1\n')
    fake.chmod(0o755)
    return bin_dir


def _bash(lines: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    script = lines + '\necho "PYTHONPATH=$PYTHONPATH"'
    return subprocess.run(
        ["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=30
    )


def test_u2_web_job_puts_the_overlay_before_the_webdataset_check_and_never_pip_installs(
    tmp_path: Path,
):
    env = {**_asset_env(tmp_path), **OPT_IN}
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), env)
    assert res.returncode == 0, res.stderr + res.stdout
    script = next((tmp_path / "jobs").glob("*")).read_text()
    assert "pip install" not in script
    rank = _rank_block(script)
    job = script[: script.index("bash -lc '")]
    assert OVERLAY_LINE in job  # job level, before mpiexec starts the ranks
    check = rank.index('python -c "import webdataset"')
    assert rank.index("bin/activate") < rank.index(OVERLAY_LINE) < check
    start = rank.index("# --- U2: webdataset must be importable")
    block = rank[start : rank.index("\n}", check) + 2]
    assert "'" not in block and "exit 1" in block
    # Job level, then the rank check, then the opt-in settings: the overlay is first, once,
    # and the check finds the webdataset that only the overlay holds.
    after = rank[rank.index("# --- U2 opt-in") : rank.index("# CRITICAL: Force offline")]
    path = f"{_fake_python(tmp_path)}:/usr/bin:/bin"
    run_env = {"PATH": path, "PYTHONPATH": "/site", "RANK": "3", **OPT_IN}
    ok = _bash("\n".join([OVERLAY_LINE, block, after]), run_env)
    assert ok.returncode == 0, ok.stderr + ok.stdout
    assert ok.stdout.splitlines()[-1] == "PYTHONPATH=/overlay/a:/overlay/b:/site"
    # The overlay is applied before the check even when the rank lost the job-level export.
    alone = _bash(block, run_env)
    assert alone.returncode == 0 and alone.stdout.splitlines()[-1].startswith("PYTHONPATH=/ov")
    # Without webdataset in the venv or the overlay every rank stops; nothing is installed.
    missing = _bash(block, {**run_env, "PRISM_U2_PYTHONPATH": "/overlay/a"})
    assert missing.returncode == 1
    assert "rank 3 cannot import webdataset" in missing.stdout
    assert "does not pip-install into the shared venv" in missing.stdout


def test_u2_web_job_without_the_overlay_still_refuses_to_install(tmp_path: Path):
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(), _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    script = next((tmp_path / "jobs").glob("*")).read_text()
    assert "pip install" not in script and "case " not in script  # no overlay line either
    assert 'python -c "import webdataset" >/dev/null 2>&1 || {' in _rank_block(script)


# The non-U2 job script of the web launcher before the U2 webdataset rules (normalized: the
# temporary directory and the repository path replaced). Update only for a deliberate change
# to non-U2 scripts.
NON_U2_SCRIPT_SHA256 = "686ded7a9baad81505f09c3d4eed5e673743028776a2566eaffca35754890fcc"


def _non_u2_script(tmp_path: Path, env: dict[str, str] | None = None) -> str:
    args = ["--file", str(DESIGNS), "--design", "PRISM-IMAGE-ONLY-2N"]
    res = _run(
        "launch_aurora_web.py", tmp_path, [*args, "--output-dir", str(tmp_path / "out")], env
    )
    assert res.returncode == 0, res.stderr + res.stdout
    (path,) = (tmp_path / "jobs").glob("*")
    text = path.read_text()
    path.unlink()
    return text.replace(str(tmp_path), "<tmp>").replace(str(REPO_ROOT), "<repo>")


def test_non_u2_web_scripts_are_byte_identical(tmp_path: Path):
    script = _non_u2_script(tmp_path)
    assert "pip install --quiet webdataset" in script and "U2: webdataset" not in script
    assert hashlib.sha256(script.encode()).hexdigest() == NON_U2_SCRIPT_SHA256
    # U2 variables in the submitting shell change nothing for a non-U2 design.
    assert _non_u2_script(tmp_path, {**OPT_IN, "PRISM_ALM_ROOT": "/data/alm"}) == script


def test_daos_u2_job_checks_webdataset_after_the_overlay_and_never_pip_installs(tmp_path: Path):
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USER": "tester",
        "VENV_PATH": "/venvs/pr21",
        **_asset_env(tmp_path),
        **OPT_IN,
    }
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(TOOLS / "launch_aurora_daos.py"),
        *("--nodes", "1", "--id", "T-u2", "--batch", "--dry-run"),
        *("--prism-dir", str(REPO_ROOT), "--file", str(DESIGNS)),
        *("--design", "PRISM-U2-PRODUCTION-KEGG-SMOKE", "--use-shared-venv"),
        *("--cpus-per-task", "8", "--output-dir", str(tmp_path / "out")),
    ]
    res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr + res.stdout
    script = next((tmp_path / "jobs").glob("*")).read_text()
    assert "pip install" not in script
    assert OVERLAY_LINE in script[: script.index("bash -lc '")]
    rank = _rank_block(script)
    assert rank.index(OVERLAY_LINE) < rank.index("import webdataset")


# --------------------------------------------------------------------------- readiness tool


def _load_check():
    spec = importlib.util.spec_from_file_location(
        "u2_data_readiness", TOOLS / "u2_data_readiness.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["u2_data_readiness"] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, data: bytes | str = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def _fixture(tmp_path: Path) -> dict[str, str]:
    tulu = tmp_path / "tulu"
    _write(tulu / "data" / "train-0.parquet")
    alm = tmp_path / "alm"
    _write(
        alm / "understanding" / "describe" / "manifest.json",
        json.dumps(
            {
                "format": "alm-x-records-v1",
                "complete": True,
                "splits": {"train": {"samples": 1, "shards": [{"name": "a.tar", "samples": 1}]}},
            }
        ),
    )
    _write(alm / "understanding" / "describe" / "train" / "a.tar")
    resolvers = _load_check()._load("_probe_res", "src/data/split_resolvers.py")
    cache = tmp_path / "cache"
    _write(
        cache / "understanding" / "describe" / "train" / "a" / "manifest.json",
        json.dumps({"complete": True, "checkpoint_sha256": resolvers.ORB_CHECKPOINT_SHA256}),
    )
    _write(cache / "understanding" / "describe" / "train" / "a" / "features.tar")
    scits = tmp_path / "scits"
    entry = {"name": "s.tar", "samples": 1}
    _write(scits / "text" / "manifest.json", json.dumps({"shards": [entry], "val_shards": [entry]}))
    _write(scits / "text" / "shards" / "s.tar")
    _write(scits / "text" / "val_shards" / "s.tar")
    data_root = tmp_path / "data"
    for split, rel in resolvers.KEGG_SPLIT_DIRS.items():
        d = data_root / rel
        _write(d / "data-0.arrow")
        _write(
            d / "state.json",
            json.dumps({"_split": split, "_data_files": [{"filename": "data-0.arrow"}]}),
        )
    manifest = _write(tmp_path / "m.json", "pin")
    env = {
        "PRISM_TULU3_ROOT": str(tulu),
        "PRISM_ALM_ROOT": str(alm),
        "PRISM_ALM_ORB_CACHE": str(cache),
        "PRISM_SCITS_ROOT": str(scits),
        "PRISM_DATA_ROOT": str(data_root),
        "PRISM_KEGG_ROOT": str(data_root / resolvers.KEGG_SPLIT_DIRS["train"]),
    }
    digest = hashlib.sha256(b"pin").hexdigest()
    for var in ASSET_VARS:
        if var.endswith("SHA256"):
            env[var] = "sha256:" + digest
        else:
            env[var] = str(manifest if "MANIFEST" in var else tmp_path)
    return env


def test_readiness_ready_on_complete_fixture(tmp_path: Path):
    check = _load_check()
    report = check.run_checks(_fixture(tmp_path), "text-route")
    assert not report.failed, report.checks


def test_readiness_flags_missing_and_off_pin(tmp_path: Path):
    check = _load_check()
    env = _fixture(tmp_path)
    (Path(env["PRISM_TULU3_ROOT"]) / "data" / "train-0.parquet").unlink()
    env["PRISM_U2_ASSET_MANIFEST_SHA256"] = "sha256:" + "0" * 64
    report = check.run_checks(env, "text-route")
    failed = {c["check"] for c in report.checks if c["status"] == "FAIL"}
    assert "tulu3:parquet" in failed or "root:PRISM_TULU3_ROOT" in failed
    assert "u2:PRISM_U2_ASSET_MANIFEST_SHA256" in failed


def test_readiness_six_task_needs_more_roots(tmp_path: Path):
    check = _load_check()
    report = check.run_checks(_fixture(tmp_path), "six-task")
    failed = {c["check"] for c in report.checks if c["status"] == "FAIL"}
    assert "root:PRISM_DREAM_ROOT" in failed


def test_readiness_cli_exit_codes(tmp_path: Path):
    res = subprocess.run(
        [sys.executable, "-B", str(TOOLS / "u2_data_readiness.py"), "--json"],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert json.loads(res.stdout)["ready"] is False


# The arm mixture's own presets; PR #21's mixture at 392444b holds every other one.
U2_PRESETS = ("u2_text_route_tulu3", "u2_text_route_no_tulu3")


def _arm_mixture() -> dict:
    return yaml.safe_load((REPO_ROOT / "src/conf/data/omnimodal_u2.yaml").read_text())


def test_the_arm_mixture_is_pr21_at_392444b():
    """The arm mixture is PR #21's mixture at 392444b, ALM Core unbucketed, key order included.

    Every plan of the arm loop samples this file (``trainer_zone_a_new.ARM_MIXTURE_PATH``). The
    sampler draws by the order of its keys (modalities, tasks, buckets), so reordering them
    with the same weights changes the plans. The digest covers the task definitions and every
    preset PR #21 held at 392444b, in file order. It equals that of PR #21's
    omnimodal_part1.yaml at 392444b, which the arm plans sampled before the 5dd4ee9 sync and
    which the OLMo reference test then compared byte for byte. Change the file only together
    with a deliberate new pin here.
    """
    u2 = _arm_mixture()
    shared = {name: preset for name, preset in u2["presets"].items() if name not in U2_PRESETS}
    canon = json.dumps(
        {"sources": u2["sources"], "presets": shared}, separators=(",", ":"), ensure_ascii=False
    )
    assert hashlib.sha256(canon.encode()).hexdigest() == (
        "a84c2781bea5cd79b126b371206e1c02eae09e269a9822193d8489e199a2340e"
    )


def test_pr21s_current_mixture_gives_the_shared_presets_the_same_weights():
    """Drift check: PR #21's current mixture still holds the arm mixture's presets as they are.

    Since 5dd4ee9 that file splits ALM Core into five buckets, so the task definitions differ
    already; the presets both files hold still agree. If a sync changes one of them, do not
    copy it into the arm mixture: that changes the arm plans and breaks the pin above. Decide
    whether the arms adopt it; until they do, leave it out of this check with a note that the
    arms differ there.
    """
    u2 = _arm_mixture()
    current = yaml.safe_load((REPO_ROOT / "src/conf/data/omnimodal_mixture.yaml").read_text())
    shared = set(u2["presets"]) - set(U2_PRESETS)
    assert shared <= set(current["presets"])
    for name in sorted(shared):
        assert u2["presets"][name] == current["presets"][name], name


def _production_design_ids() -> list[str]:
    doc = yaml.safe_load(DESIGNS.read_text())
    entry = next(d for d in doc["experiments"] if d["id"] == "PRISM-U2-PRODUCTION")
    return [entry["id"], *[v["id"] for v in entry["variants"]]]


@pytest.mark.parametrize("design", _production_design_ids())
def test_every_production_design_passes_the_run_config(
    tmp_path: Path, design: str, monkeypatch: pytest.MonkeyPatch
):
    env = _asset_env(tmp_path)
    args = _u2_args("--design", design, "--output-dir", str(tmp_path / "out"))
    res = _run("launch_aurora_unified.py", tmp_path, args, env)
    assert res.returncode == 0, res.stderr + res.stdout
    train = res.stdout.splitlines()[-1]
    run_config = RUN_CONFIGS.get(design, "u2_production_train")
    assert f"+u2_train.config=configs/{run_config}.yaml" in train
    assert train.count("+u2_train.config=") == 1
    # The train command builds its run config the way src/train.py does on six ranks.
    pytest.importorskip("torch")
    from src.training import arm_workflow as aw
    from src.training import backend_train as bt

    if design == "PRISM-U2-PRODUCTION-SIX-TASK":
        with pytest.raises(bt.BackendTrainError, match="training.u2.text_route_only is False"):
            _run_config(train, tmp_path / "out", monkeypatch)
        return
    cfg, config, controls = _run_config(train, tmp_path / "out", monkeypatch)
    windows, save_every, eval_every, fields = EXPECTED_RUNS[design]
    assert (config.windows, config.save_every, config.eval_every) == (
        windows,
        save_every,
        eval_every,
    )
    assert {name: getattr(config, name) for name in fields} == fields
    assert config.seed == 42 and config.sample_every == "microbatch" and "resume" not in controls
    kegg = config.options.get("native_streams", {}).get("kegg_qa")
    if kegg is not None:
        assert kegg["answer_style"] == "answer_only"
        assert cfg.training.max_dna_length == kegg["max_dna_length"]  # the DNA encoder's slot
    scits = config.options.get("native_streams", {}).get("scits_qa")
    if scits is not None:
        # The linear encoder reads model.ts_variates channels; Intern-S2 takes the stored ones.
        intern = cfg.model.ts_projector == "intern_s2_397b"
        assert scits["ts_variates"] == (None if intern else cfg.model.ts_variates)
    # Every design but the KEGG smoke plans the three modality tasks and no Tulu 3 row, and
    # opens no Tulu 3 stream.
    assert bt.plan_tasks(config) == PLANNED_TASKS.get(design, ("alm_core", "scits_qa", "kegg_qa"))
    assert "text_stream" not in config.options
    assert config.manifest_digest == "REPLACE_WITH_MANIFEST_SHA256"
    with pytest.raises(OSError):
        aw.load_manifest(config)  # the placeholder refuses to start


PLANNED_TASKS = {"PRISM-U2-PRODUCTION-KEGG-SMOKE": ("kegg_qa",)}

# The run config each design passes when it is not configs/u2_production_train.yaml.
RUN_CONFIGS = {
    "PRISM-U2-PRODUCTION-TEXT-ROUTE-INTERN-S2": "u2_production_train_intern_s2",
    "PRISM-U2-PRODUCTION-KEGG-SMOKE": "u2_kegg_smoke",
    "PRISM-U2-PRODUCTION-COMBINED-SMOKE": "u2_combined_smoke",
}

# The matched budget (catalog) and, for the smokes, the values their designs and run configs set.
_MATCHED = {
    "accumulation": 4,
    "per_rank_batch": 1,
    "ranks": 6,
    "learning_rate": 5e-5,
    "lr_connector": 1e-4,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup_steps": 10,
    "scheduler_type": "cosine",
}
_SMOKE = {**_MATCHED, "accumulation": 2, "warmup_steps": 2}
EXPECTED_RUNS = {
    "PRISM-U2-PRODUCTION": (5000, 500, 250, _MATCHED),
    "PRISM-U2-PRODUCTION-TEXT-ROUTE": (5000, 500, 250, _MATCHED),
    "PRISM-U2-PRODUCTION-TEXT-ROUTE-INTERN-S2": (5000, 500, 250, _MATCHED),
    "PRISM-U2-PRODUCTION-SMOKE": (20, 10, 10, _MATCHED),
    "PRISM-U2-PRODUCTION-KEGG-SMOKE": (10, 5, 10, _SMOKE),
    "PRISM-U2-PRODUCTION-COMBINED-SMOKE": (10, 5, 10, _SMOKE),
}


def _run_config(train: str, out: Path, monkeypatch: pytest.MonkeyPatch, *more: str):
    """Compose a dry-run train command's Hydra config and build its U2 run config (6 ranks)."""
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from src.training import backend_train as bt

    overrides = [item for item in shlex.split(train)[2:] if not item.startswith("hydra.")]
    with initialize_config_dir(config_dir=str(REPO_ROOT / "src" / "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=[*overrides, *more])
    monkeypatch.chdir(REPO_ROOT)  # the job runs src/train.py from the repository root
    config, controls = bt.workflow_config(
        cfg.get("u2_train"),
        arm="u2_native",
        seed=int(cfg.system.seed),
        world_size=6,
        output_dir=str(out),
        cfg=cfg,
    )
    return cfg, config, controls


def test_the_benchmark_seeds_and_steps_come_from_the_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("torch")
    from src.training import backend_train as bt

    out = tmp_path / "out"
    args = _u2_args("--output-dir", str(out), "--max-steps", "50", "system.seed=44")
    res = _run("launch_aurora_unified.py", tmp_path, args, _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    train = res.stdout.splitlines()[-1]
    assert "system.seed=44" in train and "training.max_steps=50" in train
    _, config, _ = _run_config(train, out, monkeypatch)
    assert (config.seed, config.windows) == (44, 50)
    # A run config that pins another value is refused instead of silently winning.
    with pytest.raises(bt.BackendTrainError, match="windows is 40 but training.max_steps is 50"):
        _run_config(train, out, monkeypatch, "+u2_train.windows=40")
    with pytest.raises(bt.BackendTrainError, match="seed 42 is not system.seed 44"):
        _run_config(train, out, monkeypatch, "+u2_train.seed=42")


def test_the_resume_flag_reaches_the_u2_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("torch")
    from src.training import backend_train as bt

    out = tmp_path / "out"
    args = _u2_args("--output-dir", str(out), "--resume-from-checkpoint", "/ckpt/step-000500")
    res = _run("launch_aurora_unified.py", tmp_path, args, _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    train = res.stdout.splitlines()[-1]
    _, _, controls = _run_config(train, out, monkeypatch)
    assert controls["resume"] == "/ckpt/step-000500"
    args = _u2_args("--output-dir", str(out), "--resume-weights-only", "/ckpt/step-000500")
    res = _run("launch_aurora_unified.py", tmp_path, args, _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    with pytest.raises(bt.BackendTrainError, match="resume_weights_only"):
        _run_config(res.stdout.splitlines()[-1], out, monkeypatch)


def test_the_production_run_config_uses_the_combined_smoke_streams():
    def load(name: str) -> dict:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())

    production, smoke = load("u2_production_train"), load("u2_combined_smoke")
    assert production["options"] == smoke["options"], (
        "configs/u2_production_train.yaml uses the stream options the combined smoke exercises; "
        "change both together"
    )
    # Both files leave Tulu 3 out (no text_lm in the plan, no stream for it).
    assert production["options"]["exclude_tasks"] == ["text_lm"]
    assert "text_stream" not in production["options"]
    # Both files state the SciTS settings the smoke relies on instead of leaving them to the
    # stream's defaults: replayable shards, the model group's channel count, rows that fit, and
    # pooled rows over PR #21's history cap.
    scits = production["options"]["native_streams"]["scits_qa"]
    group = yaml.safe_load((REPO_ROOT / "src/conf/model/u2_native_omnimodal.yaml").read_text())
    assert scits["resampled"] is False and scits["ts_variates"] == group["ts_variates"]
    assert scits["max_steps"] <= group["max_ts_length"]
    assert scits["pooling"] == "mean" and scits["max_history"] == 300_000
    # The seed and the run length come from system.seed and training.*; nothing else is open.
    assert not {"seed", "windows", "save_every", "eval_every", "output_dir"} & set(production)
    assert production["manifest_digest"] == "REPLACE_WITH_MANIFEST_SHA256"
    text = (REPO_ROOT / "configs" / "u2_production_train.yaml").read_text()
    assert all(not line.split(":")[-1].strip().startswith("/") for line in text.splitlines())


def test_the_intern_s2_run_config_changes_only_the_scits_input():
    """The Intern-S2 variant's run config is the production one but for what its encoder reads."""
    pytest.importorskip("torch")
    from src.encoders.time_series import TimeSeriesEncoder

    def load(name: str) -> dict:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())

    production, intern = load("u2_production_train"), load("u2_production_train_intern_s2")
    scits = intern["options"]["native_streams"]["scits_qa"]
    # As PR #21 feeds that encoder: the stored channels and its whole history cap, not pooled
    # by the stream (the encoder pools). The production file's stream pools that same history.
    assert scits["ts_variates"] is None
    assert scits["max_steps"] == TimeSeriesEncoder.INTERN_S2_397B_MAX_HISTORY
    assert "pooling" not in scits and "max_history" not in scits
    pooled = production["options"]["native_streams"]["scits_qa"]
    assert pooled["max_steps"] < scits["max_steps"] == pooled["max_history"]
    assert pooled["pooling"] == "mean"
    # Everything else is the production file's: the matched budget, the mixture (no Tulu 3),
    # the other streams, the pin.
    for config in (production, intern):
        for key in ("ts_variates", "max_steps", "pooling", "max_history"):
            config["options"]["native_streams"]["scits_qa"].pop(key, None)
    assert intern == production
    assert intern["options"]["exclude_tasks"] == ["text_lm"]
    text = (REPO_ROOT / "configs" / "u2_production_train_intern_s2.yaml").read_text()
    assert all(not line.split(":")[-1].strip().startswith("/") for line in text.splitlines())


# --------------------------------------------------------------------------- production walltime


def _walltime_warning(tmp_path: Path, *more: str) -> str:
    res = _run("launch_aurora_unified.py", tmp_path, _u2_args(*more), _asset_env(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    return "\n".join(
        line for line in res.stderr.splitlines() if line.startswith("WARNING: U2 walltime")
    )


def test_a_production_launch_whose_walltime_cannot_cover_its_windows_warns(tmp_path: Path):
    """5,000 windows at about 25 s need about 35 h: the design's 06:00:00 is far too short."""
    full = _walltime_warning(tmp_path)
    assert full.startswith(
        "WARNING: U2 walltime 06:00:00 cannot cover the 5000 windows 0 to 5000 of "
        "PRISM-U2-PRODUCTION-TEXT-ROUTE"
    )
    assert "J1 with +u2_train.until_window=500 --queue capacity --walltime 06:00:00" in full
    assert "--resume-from-checkpoint <run>/checkpoints/step-000500 --walltime 52:00:00" in full
    # The chain the project runs passes: J1 stops at window 500, J2 resumes there.
    j1 = ("+u2_train.until_window=500", "--queue", "capacity", "--walltime", "06:00:00")
    assert _walltime_warning(tmp_path, *j1) == ""
    j2 = ("--resume-from-checkpoint", "/runs/u2-prod/checkpoints/step-000500")
    assert _walltime_warning(tmp_path, *j2, "--walltime", "52:00:00") == ""
    assert "the 4500 windows 500 to 5000" in _walltime_warning(tmp_path, *j2)
    # A segment that still does not fit gets its own advice; the smoke designs fit.
    assert "lower +u2_train.until_window" in _walltime_warning(
        tmp_path, "+u2_train.until_window=2000"
    )
    for design in ("PRISM-U2-PRODUCTION-SMOKE", "PRISM-U2-PRODUCTION-COMBINED-SMOKE"):
        assert _walltime_warning(tmp_path, "--design", design) == ""
    # The DAOS launcher warns the same way.
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "USER": "tester"}
    env.update(VENV_PATH="/venvs/pr21", **_asset_env(tmp_path))
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(TOOLS / "launch_aurora_daos.py"),
        *("--nodes", "1", "--id", "T-u2", "--batch", "--dry-run"),
        *("--prism-dir", str(REPO_ROOT), "--file", str(DESIGNS)),
        *("--design", "PRISM-U2-PRODUCTION-TEXT-ROUTE", "--use-shared-venv"),
        *("--cpus-per-task", "8", "--output-dir", str(tmp_path / "out")),
    ]
    res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "WARNING: U2 walltime 06:00:00 cannot cover the 5000 windows" in res.stderr


def test_the_walltime_check_reads_the_windows_a_job_runs():
    from tools._launch_u2 import u2_walltime_warning, walltime_seconds

    assert (walltime_seconds("52:00:00"), walltime_seconds("30:00"), walltime_seconds("90")) == (
        187_200,
        1_800,
        90,
    )
    assert walltime_seconds("1:2:3:4") is None and walltime_seconds("six hours") is None
    design = {"training.max_steps": 5000}

    def check(design_id="PRISM-U2-PRODUCTION", args=(), **kwargs):
        kwargs.setdefault("walltime", "06:00:00")
        return u2_walltime_warning(design_id, design, list(args), **kwargs)

    assert check() is not None
    assert check("PRISM-IMAGE-ONLY-2N") is None and check(walltime="soon") is None
    # --max-steps, then a command-line override, set the last window.
    assert check(max_steps=500) is None
    assert check(args=["training.max_steps=500"]) is None
    assert check(args=["training.max_steps=5000"], max_steps=500) is not None
    # The checkpoint a job resumes from sets its first window, however it is given.
    assert check(resume="/runs/x/checkpoints/step-004500/") is None
    assert check(args=["training.resume_from_checkpoint=/runs/x/checkpoints/step-004500"]) is None
    assert check(args=["+u2_train.resume=/runs/x/checkpoints/step-004500"]) is None
    assert check(resume="/runs/x/latest") is not None  # no window in the name: from 0
    assert check(args=["++u2_train.until_window=100"]) is None
