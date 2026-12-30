"""Tests for the PR #21 benchmark runner and the coverage matrix (M16).

Everything here is offline: tiny synthetic snapshots, synthetic predictions
and ledgers, and fake executors. Nothing launches a job or loads a model.
"""

import dataclasses
import functools
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from src.benchmark import olmo_reference as ref
from src.benchmark import plan as P
from tests import test_benchmark_plan as plan_tests
from tests import test_pr21_six_task_report as six
from tools import benchmark_pr21 as runner
from tools import coverage_matrix as cm

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "benchmark_pr21.py"
MAIN = "joint_6task_tulu3"
OLMO_RUN = f"{MAIN}__olmo_pr21_ar__seed42"
U2_RUN = f"{MAIN}__u2_native__seed42"
SITE_ROOTS = ("/" + "flare/", "/" + "lus/", "/" + "home/", "/" + "Users/")
HEAVY = ("torch", "transformers", "numpy", "safetensors", "src.model", "src.training")
STEP_NAMES = [
    "verify-rank pre",
    "check-ranks pre",
    "train",
    "verify-rank post",
    "check-ranks post",
]
WORLD = 6  # the PR #21 catalog's data-parallel ranks on one node
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
DATA_ENV = (
    "PRISM_ALM_ORB_CACHE",
    "PRISM_ALM_ROOT",
    "PRISM_CSP_DIR",
    "PRISM_DREAM_ROOT",
    "PRISM_KEGG_ROOT",
    "PRISM_SCITS_ROOT",
    "PRISM_TULU3_ROOT",
)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for name, value in OFFLINE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(ref.SNAPSHOT_ENV, raising=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frozen(run_dir: Path, seeds=(42,)) -> str:
    code = runner.main(["plan", "--run-dir", str(run_dir), "--seeds", ",".join(map(str, seeds))])
    assert code == 0
    return (run_dir / "plan.sha256").read_text(encoding="utf-8").strip()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = tmp_path_factory.mktemp("bound")
    path = plan_tests._fake_snapshot(root)
    return path, plan_tests._arm_for(path)


@pytest.fixture
def bound(tmp_path, snapshot, capsys):
    """A frozen one-seed plan with the OLMo run admitted and bound."""
    path, arm = snapshot
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    capsys.readouterr()
    admit = functools.partial(ref.admit_olmo_pr21_ar, snapshot_dir=path, pin=arm)
    public = runner.verify_run(run_dir, 42, admit=admit)
    return run_dir, path, arm, public


# --- plan and dry run -----------------------------------------------------------------------


def test_the_dry_run_touches_no_data_model_or_file(tmp_path):
    missing = tmp_path / "no-snapshot-here"
    probe = (
        "import runpy, sys\n"
        f"sys.argv = [{str(TOOL)!r}, 'dry-run', '--seeds', '42']\n"
        "try:\n"
        f"    runpy.run_path({str(TOOL)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        f"heavy = sorted(m for m in {HEAVY!r} if m in sys.modules)\n"
        "print('RESULT', code, heavy)\n"
    )
    env = {**os.environ, ref.SNAPSHOT_ENV: str(missing), "PYTHONDONTWRITEBYTECODE": "1"}
    for name in DATA_ENV:
        env.pop(name, None)
    work = tmp_path / "cwd"
    work.mkdir()
    done = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    body, _, result = done.stdout.rpartition("RESULT ")
    assert result.strip() == "0 []", done.stderr
    summary = json.loads(body)
    assert summary["dry_run"] is True
    assert summary["counts"] == {"runs": 3, "cells": 18, "contrasts": 12, "cells_per_seed": 18}
    status = {run["run_id"]: run["status"] for run in summary["runs"]}
    assert status == {
        OLMO_RUN: "PLANNED",
        U2_RUN: "BLOCKED",
        f"{MAIN}__nemotron_diffusion_14b__seed42": "BLOCKED",
    }
    assert any("_require_ar_training_backend" in why for why in summary["runs"][1]["reasons"])
    assert summary["launch_settings"]["WEBDATASET_RESAMPLED"] == "0"
    assert list(work.iterdir()) == [] and not missing.exists()


def test_the_plan_is_frozen_once_and_another_plan_is_refused(tmp_path, capsys):
    run_dir = tmp_path / "run"
    digest = _frozen(run_dir, seeds=(42, 43, 44))
    summary = json.loads(capsys.readouterr().out)
    text = (run_dir / "plan.json").read_text(encoding="utf-8")
    assert digest == _sha(text.rstrip("\n")) == summary["plan_sha256"]
    manifest = json.loads(text)
    assert (len(manifest["runs"]), len(manifest["cells"]), len(manifest["contrasts"])) == (
        9,
        54,
        36,
    )
    assert _frozen(run_dir, seeds=(42, 43, 44)) == digest
    code = runner.main(["plan", "--run-dir", str(run_dir), "--seeds", "42"])
    assert code == runner.EXIT_FAILED_CLOSED
    assert "already holds another plan" in capsys.readouterr().err
    assert (run_dir / "plan.json").read_text(encoding="utf-8") == text


def test_an_edited_or_drifted_plan_fails_closed(tmp_path):
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    path = run_dir / "plan.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["seed_note"] = "edited"
    path.write_text(P.canonical_json(manifest) + "\n", encoding="utf-8")
    with pytest.raises(runner.RunnerError, match="the frozen plan was edited"):
        runner.load_manifest(run_dir)
    (run_dir / "plan.sha256").write_text(_sha(P.canonical_json(manifest)) + "\n")
    assert runner.load_manifest(run_dir)[0]["seed_note"] == "edited"
    with pytest.raises(runner.RunnerError, match="differs from the frozen plan"):
        runner.frozen_plan(run_dir)


# --- verify: admission and binding ----------------------------------------------------------


def test_verify_binds_the_snapshot_and_the_selector_manifest(bound):
    run_dir, path, _, public = bound
    digest = (run_dir / "plan.sha256").read_text(encoding="utf-8").strip()
    text = (run_dir / "records" / f"{OLMO_RUN}.json").read_text(encoding="utf-8")
    assert json.loads(text) == public
    assert public["plan_sha256"] == digest
    assert public["selector_manifest"]["selector_overrides"] == [
        "exp=olmo_pr21_ar",
        "model.backend=hf_ar",
    ]
    assert public["checkpoint"]["revision"] == plan_tests.REVISION
    assert public["checkpoint"]["weights_hashed"] is True
    assert str(path) not in text and not any(root in text for root in SITE_ROOTS)
    private_file = run_dir / "private" / f"{OLMO_RUN}.json"
    assert stat.S_IMODE(private_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(private_file.parent.stat().st_mode) == 0o700
    private = json.loads(private_file.read_text(encoding="utf-8"))
    assert private["executable_cli"][-1] == f"+model.backbone_snapshot={path}"
    assert private["snapshot_view_sha256"] == public["checkpoint"]["view_sha256"]


def test_verify_without_a_snapshot_is_blocked_and_writes_nothing(tmp_path, capsys):
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    capsys.readouterr()
    code = runner.main(["verify", "--run-dir", str(run_dir), "--seed", "42"])
    err = capsys.readouterr().err
    assert code == runner.EXIT_BLOCKED
    assert err.startswith("BLOCKED: the OLMo run cannot be admitted")
    assert not (run_dir / "records").exists() and not (run_dir / "private").exists()


def test_verify_fails_closed_when_the_loader_would_read_another_cache(tmp_path, snapshot):
    path, arm = snapshot
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    admit = functools.partial(ref.admit_olmo_pr21_ar, snapshot_dir=path, pin=arm)
    other = {"revision": plan_tests.REVISION, "cache_dir": str(tmp_path / "other-cache")}
    with pytest.raises(runner.RunnerError, match="another snapshot than the admitted one"):
        runner.verify_run(run_dir, 42, admit=admit, load_kwargs=lambda _c: other)
    with pytest.raises(runner.RunnerError, match="seed 43 is not in the frozen plan"):
        runner.verify_run(run_dir, 43, admit=admit)
    assert not (run_dir / "records").exists() and not (run_dir / "private").exists()


def test_every_rank_hashes_the_snapshot_its_loader_reads(bound, tmp_path):
    run_dir, _, arm, public = bound
    for rank in range(WORLD):
        environ = {"PMI_RANK": str(rank), "PMI_SIZE": str(WORLD)}
        view = runner.verify_rank(
            run_dir, OLMO_RUN, phase="pre", pin=arm.checkpoint, environ=environ
        )
        assert view["view_sha256"] == public["checkpoint"]["view_sha256"]
        assert view["snapshot"] == ref.SNAPSHOT_PLACEHOLDER
    checked = runner.check_ranks(run_dir, OLMO_RUN, phase="pre", world_size=WORLD)
    assert checked["view_sha256"] == public["checkpoint"]["view_sha256"]
    assert (run_dir / "views" / OLMO_RUN / "pre" / "checked.json").exists()
    # A rank whose loader resolves another cache sees another snapshot.
    other = plan_tests._fake_snapshot(tmp_path / "elsewhere", fill=1.0)
    kwargs = {"revision": plan_tests.REVISION, "cache_dir": str(other.parents[2])}
    with pytest.raises(runner.RunnerError, match="rank 2 sees another snapshot"):
        runner.verify_rank(
            run_dir,
            OLMO_RUN,
            phase="pre",
            rank=2,
            world_size=WORLD,
            pin=plan_tests._arm_for(other).checkpoint,
            load_kwargs=lambda _c: kwargs,
        )
    with pytest.raises(runner.RunnerError, match="rank 2 sees another snapshot"):
        runner.check_ranks(run_dir, OLMO_RUN, phase="pre", world_size=WORLD)
    assert not (run_dir / "views" / OLMO_RUN / "pre" / "checked.json").exists()


def test_a_missing_rank_view_fails_the_check(bound):
    run_dir, _, arm, _ = bound
    for rank in range(WORLD - 1):
        runner.verify_rank(
            run_dir, OLMO_RUN, phase="post", rank=rank, world_size=WORLD, pin=arm.checkpoint
        )
    with pytest.raises(runner.RunnerError, match=r"ranks \[5\] reported no view"):
        runner.check_ranks(run_dir, OLMO_RUN, phase="post", world_size=WORLD)
    with pytest.raises(runner.RunnerError, match="no rank or world size"):
        runner.verify_rank(run_dir, OLMO_RUN, phase="post", pin=arm.checkpoint, environ={})


# --- run, resume and train-rank -------------------------------------------------------------


def test_a_diffusion_run_is_blocked_by_the_production_entry_point(tmp_path, capsys):
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    capsys.readouterr()
    code = runner.main(["run", "--run-dir", str(run_dir), "--run-id", U2_RUN, "--execute"])
    err = capsys.readouterr().err
    assert code == runner.EXIT_BLOCKED
    assert err.startswith("BLOCKED: src/train.py refuses adapter-built backend 'u2_native'")
    with pytest.raises(runner.RunnerError, match="_require_ar_training_backend"):
        runner.train_rank(run_dir, U2_RUN, exec_fn=lambda *a: pytest.fail("executed"))
    with pytest.raises(runner.RunnerError, match="is not in the frozen plan"):
        runner.run_benchmark(run_dir, f"{MAIN}__olmo_pr21_ar__seed43", execute=False)


def test_the_launch_steps_run_in_order_and_need_a_bound_record(tmp_path):
    run_dir = tmp_path / "run"
    _frozen(run_dir)
    shown = runner.run_benchmark(run_dir, OLMO_RUN, execute=False, mpiexec="mpiexec")
    assert [step["step"] for step in shown["steps"]] == STEP_NAMES
    assert shown["steps"][2]["argv"][:5] == ["mpiexec", "-n", "6", "--ppn", "6"]
    environ = {name: "<set>" for name in DATA_ENV}
    with pytest.raises(runner.RunnerError, match=f"missing input records/{OLMO_RUN}.json"):
        runner.run_benchmark(run_dir, OLMO_RUN, execute=True, environ=environ)


def _fake_mpi(run_dir: Path, arm, calls: list, train_exit: int = 0):
    def execute(argv, env):
        calls.append((list(argv), dict(env)))
        command = argv[argv.index(runner.RUNNER) + 1]
        if command == "verify-rank":
            phase = argv[argv.index("--phase") + 1]
            for rank in range(WORLD):
                runner.verify_rank(
                    run_dir, OLMO_RUN, phase=phase, rank=rank, world_size=WORLD, pin=arm.checkpoint
                )
            return 0
        return train_exit

    return execute


def test_an_executed_launch_checks_ranks_around_training(bound):
    run_dir, _, arm, public = bound
    environ = {**{name: "<set>" for name in DATA_ENV}, "WEBDATASET_RESAMPLED": "1"}
    with pytest.raises(runner.RunnerError, match="the launch needs"):
        runner.run_benchmark(run_dir, OLMO_RUN, execute=True, environ={})
    calls: list = []
    result = runner.run_benchmark(
        run_dir, OLMO_RUN, execute=True, environ=environ, executor=_fake_mpi(run_dir, arm, calls)
    )
    assert [item["step"] for item in result["outcomes"]] == STEP_NAMES
    assert [argv[argv.index(runner.RUNNER) + 1] for argv, _ in calls] == [
        "verify-rank",
        "train-rank",
        "verify-rank",
    ]
    for _, env in calls:
        assert env["WEBDATASET_RESAMPLED"] == "0" and env["USE_NATIVE_DDP"] == "1"
        assert all(env[name] == "1" for name in OFFLINE)
    for phase in ("pre", "post"):
        checked = json.loads((run_dir / "views" / OLMO_RUN / phase / "checked.json").read_text())
        assert checked["view_sha256"] == public["checkpoint"]["view_sha256"]
    log = [json.loads(line) for line in (run_dir / "launches" / f"{OLMO_RUN}.jsonl").open()]
    assert log[0]["resumed"] is False and log[0]["settings"]["WEBDATASET_RESAMPLED"] == "0"


def test_a_failed_training_step_stops_the_launch_and_a_resume_is_recorded(bound):
    run_dir, _, arm, _ = bound
    environ = {name: "<set>" for name in DATA_ENV}
    calls: list = []
    with pytest.raises(runner.RunnerError, match="step 'train' failed"):
        runner.run_benchmark(
            run_dir,
            OLMO_RUN,
            execute=True,
            environ=environ,
            executor=_fake_mpi(run_dir, arm, calls, train_exit=1),
        )
    assert len(calls) == 2
    checkpoint = str(Path("<run-output>") / "checkpoints" / "step_500")
    calls.clear()
    runner.run_benchmark(
        run_dir,
        OLMO_RUN,
        execute=True,
        resume=checkpoint,
        environ=environ,
        executor=_fake_mpi(run_dir, arm, calls),
    )
    train = calls[1][0]
    assert train[-2:] == ["--resume", checkpoint]
    log = [json.loads(line) for line in (run_dir / "launches" / f"{OLMO_RUN}.jsonl").open()]
    assert [entry["outcomes"][-1] for entry in log] == [
        {"step": "train", "exit": 1},
        {"step": "check-ranks post", "exit": 0},
    ]
    assert log[1]["resumed"] is True and log[1]["resume_checkpoint"] == "step_500"


def test_train_rank_runs_the_bound_cli_only_after_the_pre_check(bound):
    run_dir, _, arm, public = bound
    environ = {**{name: "<set>" for name in DATA_ENV}, "WEBDATASET_RESAMPLED": "1"}
    seen: list = []

    def exec_fn(path, argv, env):
        seen.append((path, list(argv), dict(env)))
        return "exec"

    with pytest.raises(runner.RunnerError, match="no pre rank check passed"):
        runner.train_rank(run_dir, OLMO_RUN, exec_fn=exec_fn, environ=environ)
    for rank in range(WORLD):
        runner.verify_rank(
            run_dir, OLMO_RUN, phase="pre", rank=rank, world_size=WORLD, pin=arm.checkpoint
        )
    runner.check_ranks(run_dir, OLMO_RUN, phase="pre", world_size=WORLD)
    private = json.loads((run_dir / "private" / f"{OLMO_RUN}.json").read_text())
    assert runner.train_rank(run_dir, OLMO_RUN, exec_fn=exec_fn, environ=environ) == "exec"
    path, argv, env = seen[-1]
    assert path == sys.executable
    assert argv == [sys.executable, "src/train.py", *private["executable_cli"]]
    assert env["WEBDATASET_RESAMPLED"] == "0" and env["USE_NATIVE_DDP"] == "1"
    config = json.loads(private["executable_config_json"])
    prefix = "" if "resume_from_checkpoint" in config["training"] else "+"
    runner.train_rank(run_dir, OLMO_RUN, resume="<ckpt>", exec_fn=exec_fn, environ=environ)
    assert seen[-1][1][-1] == f"{prefix}training.resume_from_checkpoint=<ckpt>"
    checked = run_dir / "views" / OLMO_RUN / "pre" / "checked.json"
    record = json.loads(checked.read_text())
    checked.write_text(json.dumps({**record, "view_sha256": "0" * 64}))
    with pytest.raises(runner.RunnerError, match="is for another snapshot"):
        runner.train_rank(run_dir, OLMO_RUN, exec_fn=exec_fn, environ=environ)
    assert public["checkpoint"]["view_sha256"] == record["view_sha256"]


def test_the_launch_template_holds_no_site_path(bound, capsys):
    run_dir, path, _, _ = bound
    assert runner.main(["launch-template", "--run-dir", str(run_dir), "--run-id", OLMO_RUN]) == 0
    text = capsys.readouterr().out
    assert str(path) not in text and str(run_dir) not in text
    assert not any(root in text for root in SITE_ROOTS)
    lines = text.splitlines()
    assert "export WEBDATASET_RESAMPLED=0" in lines and "export USE_NATIVE_DDP=1" in lines
    assert ': "${PRISM_KEGG_ROOT:?set PRISM_KEGG_ROOT}"' in lines
    commands = [
        line.split(runner.RUNNER + " ")[1].split()[0] for line in lines if runner.RUNNER in line
    ]
    assert commands == [
        "verify",
        "verify-rank",
        "check-ranks",
        "train-rank",
        "verify-rank",
        "check-ranks",
    ]
    assert runner.main(["launch-template", "--run-dir", str(run_dir), "--run-id", U2_RUN]) == 3


# --- evaluate, costs and report through the run folder --------------------------------------


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _folder(run_dir: Path) -> Path:
    """Write the offline 18-cell fixture of the report tests as a run folder."""
    inputs = six._inputs()
    manifest = inputs["plan"]
    run_dir.mkdir(parents=True)
    (run_dir / "plan.json").write_text(P.canonical_json(manifest) + "\n", encoding="utf-8")
    (run_dir / "plan.sha256").write_text(_sha(P.canonical_json(manifest)) + "\n")
    declared = {
        "split_sha256": six.SPLIT_SHA,
        "cache_rows": six.CACHE,
        "projector_lock": six.LOCK,
        "olmo_revision": six.OLMO_REVISION,
        "split": six.SPLIT,
        "budgets": list(six.BUDGETS),
        "rate": dataclasses.asdict(six.RATE),
    }
    (run_dir / "declared.json").write_text(json.dumps(declared), encoding="utf-8")
    for task, items in inputs["items"].items():
        _write_jsonl(run_dir / "items" / f"{task}.jsonl", map(dataclasses.asdict, items))
    for cell, records in inputs["predictions"].items():
        _write_jsonl(run_dir / "predictions" / f"{cell}.jsonl", map(dataclasses.asdict, records))
    for arm in six.ARMS:
        run = six._run(arm, 42)
        path = run_dir / "evidence" / f"{run}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(inputs["evidence"][run].record()), encoding="utf-8")
        cost = inputs["costs"][run]
        record = {
            "schema": runner.COSTS_SCHEMA,
            "run_id": run,
            "segments": [six._segment(arm, 42).record()],
            "scheduler_node_hours": cost.scheduler_node_hours,
            "peak_memory": dict(cost.peak_memory),
            "ooms": cost.ooms,
            "checkpoints": {
                task: [dataclasses.asdict(point) for point in points]
                for task, points in cost.checkpoints.items()
            },
        }
        path = run_dir / "costs" / f"{run}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        for task in six.TASKS:
            telemetry = {
                "attempted": 4,
                "successes": 3 if arm == six.NEMO else 4,
                "latencies": [v * six.LATENCY_SCALE[arm] for v in (0.1, 0.2, 0.3, 0.4)],
                "eval_node_hours": six.EVAL_HOURS[arm],
                "wall_s": six.WALL_S[arm],
            }
            path = run_dir / "inference" / f"{six._cell(arm, 42, task)}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(telemetry), encoding="utf-8")
    return run_dir


def test_the_folder_report_equals_the_in_memory_report(tmp_path, capsys):
    run_dir = _folder(tmp_path / "run")
    built = runner.assemble_report(run_dir, draws=20, bootstrap_seed=six.BOOTSTRAP_SEED)
    expected = six._report(six._inputs(), draws=20)
    assert built.data == expected.data
    assert built.status["overall"] == "PASS"
    argv = ["report", "--run-dir", str(run_dir), "--strict", "--draws", "20"]
    assert runner.main([*argv, "--bootstrap-seed", str(six.BOOTSTRAP_SEED)]) == 0
    capsys.readouterr()
    assert json.loads((run_dir / "report.json").read_text()) == json.loads(expected.json())
    assert (run_dir / "report.md").read_text() == expected.markdown()


def test_strict_reporting_refuses_fixture_evidence_and_a_missing_cell(tmp_path, capsys):
    run_dir = _folder(tmp_path / "run")
    path = run_dir / "evidence" / f"{six._run(six.U2, 42)}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "evidence": "fixture"}))
    argv = ["report", "--run-dir", str(run_dir), "--strict", "--draws", "20"]
    assert runner.main(argv) == runner.EXIT_REFUSED
    assert "fixture substitution" in capsys.readouterr().err
    cell = six._cell(six.NEMO, 42, "dream_expr")
    (run_dir / "predictions" / f"{cell}.jsonl").unlink()
    built = runner.assemble_report(run_dir, draws=20)
    assert built.data["cells"][cell]["status"] == "BLOCKED"
    assert built.data["coverage"]["missing_cells"] == [cell]
    assert built.data["coverage"]["planned_cells"] == 18


@pytest.mark.parametrize(
    ("folder", "name", "change", "message"),
    [
        ("costs", f"{six._run(six.OLMO, 42)}.json", {"extra": 1}, "unknown fields ['extra']"),
        ("costs", f"{six._run(six.OLMO, 42)}.json", {"schema": "x"}, "has schema 'x'"),
        ("evidence", f"{six._run(six.OLMO, 42)}.json", {"extra": 1}, "unknown fields"),
        ("inference", f"{six._cell(six.OLMO, 42, 'kegg_qa')}.json", {"x": 1}, "unknown fields"),
    ],
    ids=["cost_field", "cost_schema", "evidence_field", "inference_field"],
)
def test_malformed_inputs_fail_closed(tmp_path, capsys, folder, name, change, message):
    run_dir = _folder(tmp_path / "run")
    path = run_dir / folder / name
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    assert runner.main(["report", "--run-dir", str(run_dir), "--draws", "20"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("FAIL: ") and message in err
    assert not any(root in err for root in SITE_ROOTS)


def test_evaluate_and_costs_write_their_tables(tmp_path, capsys):
    run_dir = _folder(tmp_path / "run")
    assert runner.main(["evaluate", "--run-dir", str(run_dir)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert len(summary) == 18 and {item["status"] for item in summary.values()} == {"PASS"}
    nemo = json.loads(
        (run_dir / "scores" / f"{six._cell(six.NEMO, 42, 'kegg_qa')}.json").read_text()
    )
    # The timed-out sample stays in the denominator: 1 right of 4 (not 1 of 3).
    assert six.CORRECT[six.NEMO][42] == {1}
    assert (nemo["coverage"]["expected"], nemo["support"]["failed_samples"]) == (4, 1)
    assert nemo["metrics"]["accuracy"] == 1 / 4 and nemo["metrics"]["failure_rate"] == 1 / 4
    assert runner.main(["costs", "--run-dir", str(run_dir)]) == 0
    ledgers = json.loads(capsys.readouterr().out)
    for arm, hours in six.HOURS.items():
        totals = ledgers[six._run(arm, 42)]["totals"]
        assert totals["node_hours"] == pytest.approx(hours, rel=1e-12)
        assert totals["accelerator_hours"] == pytest.approx(6 * hours, rel=1e-12)


# --- coverage matrix ------------------------------------------------------------------------

JUNIT = """<?xml version="1.0"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_alpha" name="test_one"/>
<testcase classname="tests.test_alpha" name="test_two"/>
<testcase classname="tests.test_beta" name="test_one"><failure message="assert 1 == 2"/></testcase>
<testcase classname="tests.test_beta" name="test_two"/>
<testcase classname="tests.test_gamma" name="test_one"><skipped message="BLOCKED: no weights"/></testcase>
<testcase classname="tests.test_delta" name="test_one"><skipped message="flaky"/></testcase>
<testcase classname="tests.test_eps" name="test_one"><error message="fixture crashed"/></testcase>
</testsuite></testsuites>
"""


def test_junit_modules_roll_up_to_one_row_each():
    rows = {row.name: row for row in cm.collected_from_junit(JUNIT, tier="fixture")}
    assert {name: row.status for name, row in rows.items()} == {
        "test_alpha": "PASS",
        "test_beta": "FAIL",
        "test_gamma": "BLOCKED",
        "test_delta": "FAIL",
        "test_eps": "FAIL",
    }
    assert rows["test_alpha"].reasons == ("2 passed, 0 skipped",)
    assert rows["test_beta"].reasons == ("test_one: assert 1 == 2",)
    assert rows["test_gamma"].reasons == ("BLOCKED: no weights",)
    assert rows["test_delta"].reasons == ("skipped without a BLOCKED: reason",)


def _row(name, tier, status, **kw):
    return cm.Collected("matrix", name, tier, status, tuple(kw.pop("reasons", ())), **kw)


def test_the_reconciliation_rules():
    expected = [
        cm.Expected("matrix", "pair_real", "real", backend="u2_native"),
        cm.Expected("matrix", "pair_fixture", "fixture", backend="u2_native"),
        cm.Expected("matrix", "required_na", "fixture"),
        cm.Expected("matrix", "optional_na", "fixture", required=False),
        cm.Expected("matrix", "optional_missing", "fixture", required=False),
        cm.Expected("matrix", "needs_dep", "real", dependencies=("absent_pkg",)),
        cm.Expected("matrix", "has_dep", "real", dependencies=("present_pkg",)),
        cm.Expected("matrix", "conflicted", "fixture"),
    ]
    collected = [
        _row("pair_real", "fixture", "PASS", backend="u2_native"),
        _row("pair_fixture", "fixture", "PASS", backend="u2_native", shard="s1"),
        _row("pair_fixture", "fixture", "PASS", backend="u2_native", shard="s2"),
        _row("required_na", "fixture", "NOT_APPLICABLE", reasons=["text only"]),
        _row("optional_na", "fixture", "NOT_APPLICABLE", reasons=["text only"]),
        _row("conflicted", "fixture", "PASS"),
        _row("conflicted", "fixture", "FAIL", reasons=["boom"]),
        _row("stray", "fixture", "PASS"),
    ]
    probed: list = []

    def probe(module):
        probed.append(module)
        return module == "present_pkg"

    matrix = cm.reconcile(expected, collected, probe=probe)
    resolved = {row.name: (row.status, row.reasons) for row in matrix.rows}
    assert resolved == {
        "pair_real": (
            "BLOCKED",
            ("only fixture evidence was collected; a fixture pass cannot satisfy a real row",),
        ),
        "pair_fixture": ("PASS", ()),
        "required_na": ("FAIL", ("a required row cannot be NOT_APPLICABLE", "text only")),
        "optional_na": ("NOT_APPLICABLE", ("text only",)),
        "optional_missing": ("BLOCKED", ("not collected (optional row)",)),
        "needs_dep": ("BLOCKED", ("BLOCKED: missing external dependency ['absent_pkg']",)),
        "has_dep": ("FAIL", ("missing: no shard reported this row",)),
        "conflicted": ("FAIL", ("the shards report this row with different results",)),
    }
    assert sorted(probed) == ["absent_pkg", "present_pkg"]
    assert matrix.rows[1].shards == ("s1", "s2")
    assert matrix.unexpected == ("matrix/stray/any/any/fixture",)
    assert matrix.conflicts == ("matrix/conflicted/any/any/fixture",)
    # Five required rows fail or block, plus the stray row and the conflict.
    assert len(matrix.strict_problems()) == 5 + 1 + 1
    counts = matrix.counts()
    assert counts["matrix/any/real"] == {
        "rows": 2,
        "required": 2,
        "collected": 0,
        "PASS": 0,
        "FAIL": 1,
        "BLOCKED": 1,
        "NOT_APPLICABLE": 0,
    }
    assert counts["matrix/u2_native/real"]["BLOCKED"] == 1


def test_benchmark_cells_reconcile_by_regime_and_run_id(tmp_path):
    run_dir = _folder(tmp_path / "run")
    manifest = json.loads((run_dir / "plan.json").read_text())
    expected = cm.build_manifest(groups=(), plan=manifest)
    assert len(expected) == 18 and {row.tier for row in expected} == {"real"}
    report = six._report(six._inputs(), draws=20).data
    rows = cm.collected_from_report(report, manifest)
    assert cm.reconcile(expected, rows).strict_problems() == []
    inputs = six._inputs()
    inputs["evidence"][six._run(six.U2, 42)] = six._evidence(six.U2, 42, evidence="fixture")
    fixture = six._report(inputs, draws=20).data
    cell = six._cell(six.NEMO, 42, "alm_core")
    del fixture["cells"][cell]
    matrix = cm.reconcile(expected, cm.collected_from_report(fixture, manifest))
    status = {row.name: row.status for row in matrix.rows}
    assert [name for name, value in status.items() if value == "BLOCKED"] == [
        six._cell(six.U2, 42, task) for task in six.TASKS
    ]
    assert status[cell] == "FAIL"
    assert sum(value == "PASS" for value in status.values()) == 11
    assert matrix.rows[0].details["run_id"] == six._run(six.OLMO, 42)


def test_the_manifest_is_built_before_probing_and_shards_union_to_it(tmp_path, capsys):
    extra = tmp_path / "extra.jsonl"
    _write_jsonl(
        extra,
        [
            {"section": "matrix", "name": f"pair{i}", "tier": "real", "dependencies": ["absent"]}
            for i in range(10)
        ],
    )
    args = ["--expected", str(extra), "--list"]
    assert cm.main(args, probe=lambda _m: pytest.fail("probed while listing")) == 0
    full = capsys.readouterr().out.split()
    assert len(full) == 15
    parts = []
    for index in range(3):
        assert cm.main([*args, "--shard", f"{index}/3"]) == 0
        parts.append(capsys.readouterr().out.split())
    assert sorted(key for part in parts for key in part) == sorted(full)
    assert sum(map(len, parts)) == len(full)
    assert cm.main(["--shard", "0/3"]) == 2
    with pytest.raises(cm.MatrixError, match="lists matrix/pair0/any/any/real twice"):
        cm.build_manifest(extra=[{"section": "matrix", "name": "pair0", "tier": "real"}] * 2)


def test_the_strict_cli_exits_nonzero_until_every_required_row_passes(tmp_path, capsys):
    junit = tmp_path / "junit.xml"
    cases = "".join(
        f'<testcase classname="tests.{group}" name="test_x"/>' for group in cm.BENCHMARK_GROUPS
    )
    junit.write_text(f"<testsuite>{cases}</testsuite>", encoding="utf-8")
    assert cm.main(["--junit", str(junit), "--strict"]) == 0
    capsys.readouterr()
    assert cm.main(["--junit", str(junit), "--junit-evidence", "real", "--strict"]) == 1
    assert "missing: no shard reported this row" in capsys.readouterr().err
    out = tmp_path / "matrix.csv"
    assert cm.main(["--junit", str(junit), "--format", "csv", "--output", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(cm.CSV_COLUMNS) and len(lines) == 1 + len(cm.BENCHMARK_GROUPS)
    assert cm.main(["--junit", str(junit), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == cm.SCHEMA and data["strict_problems"] == []
