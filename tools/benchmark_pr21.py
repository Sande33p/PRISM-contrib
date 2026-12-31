#!/usr/bin/env python3
"""Single runner for the PR #21 three-arm benchmark (M16).

One run folder holds the whole benchmark::

    plan.json, plan.sha256            the frozen, predeclared plan
    declared.json                     split digest, cache rows, projector lock, report settings
    records/<run_id>.json             public run record (selector manifest, bound snapshot view)
    private/<run_id>.json             private binding (snapshot path, executable CLI); never publish
    views/<run_id>/<phase>/rank<r>.json, checked.json
    launches/<run_id>.jsonl           one line per executed launch or resume
    evidence/<run_id>.json            what each executed run recorded about its inputs
    items/<task>.jsonl                expected held-out examples
    predictions/<cell_id>.jsonl       scored samples from the PR #21 evaluators
    costs/<run_id>.json               allocation segments, phase intervals, memory, checkpoints
    inference/<cell_id>.json          dedicated evaluation-interval telemetry
    scores/, cost_ledgers.json, report.json, report.md   outputs

Subcommands, in order: ``plan``, ``dry-run``, ``verify`` (admits and binds the
OLMo run; fails closed), ``verify-rank`` and ``check-ranks`` (every rank
re-derives and hashes the snapshot its loader would read), ``launch-template``,
``run`` / ``resume`` (opt-in ``--execute``; the diffusion arms are BLOCKED by
the production entry point), ``train-rank`` (one rank's ``src/train.py``),
``evaluate``, ``costs`` and ``report`` (``--strict`` refuses missing evidence).

``plan`` and ``dry-run`` touch no data and no model: the snapshot variable is
ignored and nothing outside the run folder is written. Exit codes: 0 pass,
1 strict refusal or failed check, 2 an input or binding fails closed,
3 the run is BLOCKED.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXIT_OK = 0
EXIT_REFUSED = 1
EXIT_FAILED_CLOSED = 2
EXIT_BLOCKED = 3

COSTS_SCHEMA = "prism.pr21_run_costs.v1"
LAUNCH_SCHEMA = "prism.pr21_launch.v1"
CHECKED_SCHEMA = "prism.pr21_rank_check.v1"
RUN_DIR_PLACEHOLDER = "<PRISM_BENCH_RUN_DIR>"
MPIEXEC_ENV = "PRISM_MPIEXEC"
TRAIN_ENTRY = "src/train.py"
RUNNER = "tools/benchmark_pr21.py"
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
# WEBDATASET_RESAMPLED defaults to 1 in src/train.py and the native trainer:
# a resampled stream restarts its draws on resume, so the replay trace drifts.
LAUNCH_ENV = {**OFFLINE_ENV, "USE_NATIVE_DDP": "1", "WEBDATASET_RESAMPLED": "0"}
RANK_ENV = ("RANK", "PMI_RANK", "PMIX_RANK", "PALS_RANKID", "OMPI_COMM_WORLD_RANK")
SIZE_ENV = ("WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "PALS_SIZE", "OMPI_COMM_WORLD_SIZE")
RESUME_KEY = "training.resume_from_checkpoint"

Executor = Callable[[Sequence[str], Mapping[str, str]], int]
Exec = Callable[[str, Sequence[str], Mapping[str, str]], Any]


class RunnerError(Exception):
    """A runner step that fails closed; ``code`` is the exit code."""

    def __init__(self, message: str, code: int = EXIT_FAILED_CLOSED) -> None:
        super().__init__(message)
        self.code = code


# --- folder helpers -------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RunnerError(f"missing input {_rel(path)}") from exc
    except json.JSONDecodeError as exc:
        raise RunnerError(f"{_rel(path)} is not valid JSON: {exc}") from exc


def _read_jsonl(path: Path) -> list[Any]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RunnerError(f"{_rel(path)} line {number} is not valid JSON") from exc
    return rows


def _write(path: Path, text: str, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        path.parent.chmod(0o700)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if private:
        tmp.chmod(0o600)
    tmp.replace(path)


def _rel(path: Path) -> str:
    """Name a file by its place in the run folder, never by its absolute path."""
    parts = path.parts
    for anchor in (
        "records",
        "private",
        "views",
        "evidence",
        "items",
        "predictions",
        "costs",
        "inference",
    ):
        if anchor in parts:
            return "/".join(parts[parts.index(anchor) :])
    return path.name


def _pretty(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# --- plan ------------------------------------------------------------------------------------


def _seeds(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"seeds must be integers: {text!r}") from exc


def build_offline_plan(
    regime: str, seeds: Sequence[int], *, builder: Callable[..., Any] | None = None
):
    """Build the plan without reading any snapshot: planning never hashes a model."""
    from src.benchmark import olmo_reference as ref
    from src.benchmark import plan as P

    saved = os.environ.pop(ref.SNAPSHOT_ENV, None)
    try:
        return (builder or P.build_plan)(regime, tuple(seeds))
    except P.BenchmarkPlanError as exc:
        raise RunnerError(f"the plan cannot be built: {exc}") from exc
    finally:
        if saved is not None:
            os.environ[ref.SNAPSHOT_ENV] = saved
        _clear_hydra()


def _clear_hydra() -> None:
    if "hydra" in sys.modules:
        from hydra.core.global_hydra import GlobalHydra

        GlobalHydra.instance().clear()


def write_plan(run_dir: Path, plan: Any) -> str:
    """Freeze the plan in the run folder; a different plan already there is refused."""
    text = plan.manifest_json()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    existing = run_dir / "plan.sha256"
    if existing.exists() and existing.read_text(encoding="utf-8").strip() != digest:
        raise RunnerError("the run folder already holds another plan; use a new folder")
    _write(run_dir / "plan.json", text + "\n")
    _write(existing, digest + "\n")
    return digest


def load_manifest(run_dir: Path) -> tuple[dict[str, Any], str]:
    """Return the frozen manifest and its digest, refusing an edited plan."""
    plan_file, digest_file = run_dir / "plan.json", run_dir / "plan.sha256"
    if not plan_file.exists() or not digest_file.exists():
        raise RunnerError("missing input plan.json or plan.sha256; run the plan step first")
    text = plan_file.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.rstrip("\n").encode("utf-8")).hexdigest()
    if digest_file.read_text(encoding="utf-8").strip() != digest:
        raise RunnerError("plan.json does not match plan.sha256: the frozen plan was edited")
    return json.loads(text), digest


def frozen_plan(run_dir: Path, *, builder: Callable[..., Any] | None = None):
    """Rebuild the plan from the frozen manifest and require the same digest."""
    manifest, digest = load_manifest(run_dir)
    plan = build_offline_plan(manifest["regime"], manifest["seeds"], builder=builder)
    if plan.manifest_sha256() != digest:
        raise RunnerError(
            "the plan rebuilt from this checkout differs from the frozen plan "
            "(catalog, mixture, configs or code changed)"
        )
    return plan, digest


def plan_summary(plan: Any, digest: str) -> dict[str, Any]:
    manifest = plan.manifest()
    return {
        "plan_sha256": digest,
        "regime": plan.regime,
        "seeds": list(plan.seeds),
        "preliminary": plan.preliminary,
        "counts": manifest["counts"],
        "runs": [
            {"run_id": run.run_id, "status": run.status, "reasons": list(run.reasons)}
            for run in plan.runs
        ],
        "sensitivity_runs": [run.run_id for run in plan.sensitivity_runs],
        "launch_env": list(plan.launch_env),
        "tranches": manifest["tranches"],
        "compute_estimate": manifest["compute_estimate"],
    }


def cmd_plan(args: argparse.Namespace) -> int:
    plan = build_offline_plan(args.regime, args.seeds)
    digest = write_plan(Path(args.run_dir), plan)
    print(_pretty(plan_summary(plan, digest)), end="")
    return EXIT_OK


DRY_RUN_STEPS = (
    "plan: freeze plan.json and plan.sha256",
    "verify: admit_olmo_pr21_ar hashes the snapshot; bind it and the selector manifest",
    "verify-rank pre / check-ranks pre: every rank hashes the snapshot its loader reads",
    "run: train the OLMo arm through src/train.py with the bound CLI",
    "verify-rank post / check-ranks post",
    "evaluate: score every planned cell with the shared PR #21 scorers",
    "costs: build the allocation ledgers",
    "report --strict: integrity, quality and cost",
)


def cmd_dry_run(args: argparse.Namespace) -> int:
    plan = build_offline_plan(args.regime, args.seeds)
    summary = plan_summary(plan, plan.manifest_sha256())
    summary["dry_run"] = True
    summary["steps"] = list(DRY_RUN_STEPS)
    summary["launch_settings"] = dict(LAUNCH_ENV)
    print(_pretty(summary), end="")
    return EXIT_OK


# --- verify: bind the admitted OLMo run (fails closed) -------------------------------------


def verify_run(
    run_dir: Path,
    seed: int,
    *,
    admit: Callable[..., Any] | None = None,
    load_kwargs: Callable[..., Any] | None = None,
    builder: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Admit the OLMo run of one seed, bind it into its run record, and write both records.

    The admission comes from ``olmo_reference.admit_olmo_pr21_ar`` (read-only:
    it hashes the snapshot named by ``PRISM_OLMO_SNAPSHOT``). Nothing is
    written unless every check holds.
    """
    from src.benchmark import olmo_reference as ref
    from src.benchmark import plan as P

    plan, digest = frozen_plan(run_dir, builder=builder)
    if seed not in plan.seeds:
        raise RunnerError(f"seed {seed} is not in the frozen plan")
    admit_fn = admit if admit is not None else ref.admit_olmo_pr21_ar
    try:
        admission = admit_fn(preset=plan.regime, seed=seed)
    except ref.OlmoPr21PinError as exc:
        code = EXIT_BLOCKED if "BLOCKED" in str(exc) else EXIT_FAILED_CLOSED
        raise RunnerError(f"the OLMo run cannot be admitted: {exc}", code) from exc
    finally:
        _clear_hydra()
    try:
        binding = P.bind_reference_admission(
            plan, admission, load_kwargs=load_kwargs, plan_sha256=digest
        )
    except (P.BenchmarkPlanError, ref.OlmoPr21PinError) as exc:
        raise RunnerError(f"the admission cannot be bound: {exc}") from exc
    public = json.loads(json.dumps(dict(binding.public), default=_plain))
    ref.check_publishable(public, private_roots=(admission.snapshot,))
    private = dict(binding.private)
    _write(run_dir / "private" / f"{binding.run_id}.json", _pretty(private), private=True)
    _write(run_dir / "records" / f"{binding.run_id}.json", _pretty(public))
    return public


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def cmd_verify(args: argparse.Namespace) -> int:
    public = verify_run(Path(args.run_dir), args.seed)
    print(_pretty({"run_id": public["run_id"], "checkpoint": public["checkpoint"]}), end="")
    return EXIT_OK


def _records(run_dir: Path, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    public = _read_json(run_dir / "records" / f"{run_id}.json")
    private = _read_json(run_dir / "private" / f"{run_id}.json")
    if public.get("run_id") != run_id or private.get("run_id") != run_id:
        raise RunnerError(f"the records of {run_id!r} name another run")
    if private.get("snapshot_view_sha256") != public["checkpoint"]["view_sha256"]:
        raise RunnerError(f"the public and private records of {run_id!r} disagree")
    _, digest = load_manifest(run_dir)
    if public.get("plan_sha256") != digest:
        raise RunnerError(f"the record of {run_id!r} was bound to another plan")
    return public, private


def _rank_from_env(names: Sequence[str], environ: Mapping[str, str]) -> int | None:
    for name in names:
        value = environ.get(name, "").strip()
        if value:
            try:
                return int(value)
            except ValueError as exc:
                raise RunnerError(f"{name}={value!r} is not an integer") from exc
    return None


def verify_rank(
    run_dir: Path,
    run_id: str,
    *,
    phase: str,
    rank: int | None = None,
    world_size: int | None = None,
    pin: Any = None,
    load_kwargs: Callable[..., Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Hash, on this rank, the snapshot this rank's loader would read; write its view."""
    from src.benchmark import olmo_reference as ref
    from src.benchmark import plan as P

    env = os.environ if environ is None else environ
    rank = rank if rank is not None else _rank_from_env(RANK_ENV, env)
    world_size = world_size if world_size is not None else _rank_from_env(SIZE_ENV, env)
    if rank is None or world_size is None:
        raise RunnerError("this process has no rank or world size (set RANK and WORLD_SIZE)")
    public, private = _records(run_dir, run_id)
    config = json.loads(private["executable_config_json"])
    try:
        view = P.verify_rank_view(
            config,
            rank=rank,
            world_size=world_size,
            phase=phase,
            pin=pin if pin is not None else ref.OLMO_CHECKPOINT_PIN,
            load_kwargs=load_kwargs,
        ).record()
    except P.BenchmarkPlanError as exc:
        raise RunnerError(f"rank {rank}: {exc}") from exc
    _write(run_dir / "views" / run_id / phase / f"rank{rank}.json", _pretty(view))
    if view["view_sha256"] != public["checkpoint"]["view_sha256"]:
        raise RunnerError(f"rank {rank} sees another snapshot than the bound one")
    return view


def check_ranks(run_dir: Path, run_id: str, *, phase: str, world_size: int) -> dict[str, Any]:
    """Require one matching view per rank; write ``checked.json`` for the phase."""
    from src.benchmark import plan as P

    public, _ = _records(run_dir, run_id)
    folder = run_dir / "views" / run_id / phase
    views = [_read_json(path) for path in sorted(folder.glob("rank*.json"))]
    expected = public["checkpoint"]["view_sha256"]
    checked = folder / "checked.json"
    if checked.exists():
        checked.unlink()
    try:
        P.check_rank_views(views, world_size=world_size, expected_sha256=expected, phase=phase)
    except P.BenchmarkPlanError as exc:
        raise RunnerError(str(exc), EXIT_REFUSED) from exc
    record = {
        "schema": CHECKED_SCHEMA,
        "run_id": run_id,
        "phase": phase,
        "world_size": world_size,
        "view_sha256": expected,
    }
    _write(checked, _pretty(record))
    return record


def _require_checked(run_dir: Path, run_id: str, phase: str, expected: str) -> None:
    path = run_dir / "views" / run_id / phase / "checked.json"
    if not path.exists():
        raise RunnerError(f"no {phase} rank check passed for {run_id!r}; run check-ranks first")
    record = _read_json(path)
    if record.get("view_sha256") != expected or record.get("run_id") != run_id:
        raise RunnerError(f"the {phase} rank check of {run_id!r} is for another snapshot")


def cmd_verify_rank(args: argparse.Namespace) -> int:
    verify_rank(
        Path(args.run_dir),
        args.run_id,
        phase=args.phase,
        rank=args.rank,
        world_size=args.world_size,
    )
    return EXIT_OK


def cmd_check_ranks(args: argparse.Namespace) -> int:
    manifest, _ = load_manifest(Path(args.run_dir))
    size = args.world_size or _world_size(manifest)
    record = check_ranks(Path(args.run_dir), args.run_id, phase=args.phase, world_size=size)
    print(_pretty(record), end="")
    return EXIT_OK


# --- run / resume ---------------------------------------------------------------------------


def _world_size(manifest: Mapping[str, Any]) -> int:
    value = manifest["budget"].get("data_parallel_ranks")
    if type(value) is not int or value < 1:
        raise RunnerError("the plan's budget has no data_parallel_ranks")
    return value


def _planned_run(manifest: Mapping[str, Any], run_id: str) -> Mapping[str, Any]:
    for run in manifest["runs"]:
        if run["run_id"] == run_id:
            return run
    for run in manifest.get("sensitivity", []):
        if run["run_id"] == run_id:
            return run
    raise RunnerError(f"run {run_id!r} is not in the frozen plan")


def _blocked(run: Mapping[str, Any]) -> str | None:
    from src.benchmark import plan as P

    if run["arm"] == P.REFERENCE_ARM and run["status"] == P.PLANNED:
        return None
    reasons = [why for why in run["reasons"] if why.startswith("BLOCKED")]
    return "; ".join(reasons or [f"run {run['run_id']!r} is {run['status']} in the plan"])


def launch_steps(
    run_dir: str,
    run_id: str,
    *,
    world_size: int,
    mpiexec: str = "mpiexec",
    python: str = "python",
    resume: str | None = None,
) -> list[dict[str, Any]]:
    """Return the launch steps of one bound run, in order."""
    mpi = [mpiexec, "-n", str(world_size), "--ppn", str(world_size)]
    common = ["--run-dir", run_dir, "--run-id", run_id]
    train = [*mpi, python, RUNNER, "train-rank", *common]
    if resume is not None:
        train += ["--resume", resume]
    steps: list[dict[str, Any]] = []
    for phase, body in (("pre", None), ("train", train), ("post", None)):
        if body is not None:
            steps.append({"step": "train", "argv": body})
            continue
        steps.append(
            {
                "step": f"verify-rank {phase}",
                "argv": [*mpi, python, RUNNER, "verify-rank", *common, "--phase", phase],
            }
        )
        steps.append(
            {
                "step": f"check-ranks {phase}",
                "argv": [python, RUNNER, "check-ranks", *common, "--phase", phase],
            }
        )
    return steps


def _launch_env(manifest: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, str]:
    missing = [name for name in manifest["launch_env"] if not environ.get(name, "").strip()]
    if missing:
        raise RunnerError(f"the launch needs {missing} set; the site defaults are not assumed")
    return {**environ, **LAUNCH_ENV}


def run_benchmark(
    run_dir: Path,
    run_id: str,
    *,
    execute: bool,
    resume: str | None = None,
    executor: Executor | None = None,
    environ: Mapping[str, str] | None = None,
    mpiexec: str | None = None,
) -> dict[str, Any]:
    """Launch or resume one planned run through the production entry point.

    Without ``execute`` only the steps are returned. A run the plan blocks is
    refused with its reasons. Each step must succeed before the next starts.
    """
    manifest, _ = load_manifest(run_dir)
    run = _planned_run(manifest, run_id)
    blocked = _blocked(run)
    if blocked is not None:
        raise RunnerError(
            blocked if blocked.startswith("BLOCKED") else f"BLOCKED: {blocked}", EXIT_BLOCKED
        )
    env = dict(os.environ if environ is None else environ)
    size = _world_size(manifest)
    mpi = mpiexec or env.get(MPIEXEC_ENV, "mpiexec")
    steps = launch_steps(
        str(run_dir), run_id, world_size=size, mpiexec=mpi, python=sys.executable, resume=resume
    )
    result: dict[str, Any] = {"run_id": run_id, "execute": execute, "steps": steps}
    if not execute:
        return result
    public, _ = _records(run_dir, run_id)
    launch_env = _launch_env(manifest, env)
    run_exec = executor if executor is not None else _subprocess_executor
    outcomes = []
    for step in steps:
        if step["step"].startswith("check-ranks"):
            phase = step["step"].split()[-1]
            check_ranks(run_dir, run_id, phase=phase, world_size=size)
            code = 0
        else:
            code = run_exec(step["argv"], launch_env)
        outcomes.append({"step": step["step"], "exit": code})
        if code != 0:
            break
    entry = {
        "schema": LAUNCH_SCHEMA,
        "run_id": run_id,
        "resumed": resume is not None,
        "resume_checkpoint": Path(resume).name if resume is not None else None,
        "view_sha256": public["checkpoint"]["view_sha256"],
        "settings": dict(LAUNCH_ENV),
        "outcomes": outcomes,
    }
    log = run_dir / "launches" / f"{run_id}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    result["outcomes"] = outcomes
    if outcomes[-1]["exit"] != 0 or len(outcomes) != len(steps):
        raise RunnerError(f"step {outcomes[-1]['step']!r} failed", EXIT_REFUSED)
    return result


def _subprocess_executor(argv: Sequence[str], env: Mapping[str, str]) -> int:
    return subprocess.run(list(argv), env=dict(env), cwd=REPO_ROOT, check=False).returncode


def train_argv(private: Mapping[str, Any], resume: str | None = None) -> list[str]:
    """Return one rank's training command: the bound executable CLI, plus a resume override."""
    cli = list(private["executable_cli"])
    if resume is not None:
        config = json.loads(private["executable_config_json"])
        present = "resume_from_checkpoint" in config.get("training", {})
        cli.append(f"{'' if present else '+'}{RESUME_KEY}={resume}")
    return [sys.executable, TRAIN_ENTRY, *cli]


def train_rank(
    run_dir: Path,
    run_id: str,
    *,
    resume: str | None = None,
    exec_fn: Exec | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Replace this rank's process with ``src/train.py`` on the bound CLI.

    Refused unless the pre-launch rank check of this exact snapshot passed and
    the launch settings (offline, native DDP, finite WebDataset) are in force.
    """
    manifest, _ = load_manifest(run_dir)
    blocked = _blocked(_planned_run(manifest, run_id))
    if blocked is not None:
        raise RunnerError(blocked, EXIT_BLOCKED)
    public, private = _records(run_dir, run_id)
    _require_checked(run_dir, run_id, "pre", public["checkpoint"]["view_sha256"])
    env = _launch_env(manifest, dict(os.environ if environ is None else environ))
    argv = train_argv(private, resume)
    if exec_fn is not None:
        return exec_fn(argv[0], argv, env)
    os.chdir(REPO_ROOT)  # the admitted tokenizer path is relative to the repository root
    return os.execve(argv[0], argv, env)


def cmd_run(args: argparse.Namespace) -> int:
    resume = getattr(args, "checkpoint", None)
    result = run_benchmark(Path(args.run_dir), args.run_id, execute=args.execute, resume=resume)
    print(_pretty(result), end="")
    return EXIT_OK


def cmd_train_rank(args: argparse.Namespace) -> int:
    train_rank(Path(args.run_dir), args.run_id, resume=args.resume)
    return EXIT_OK


def launch_template(run_dir: Path, run_id: str) -> str:
    """Return a reviewable launch script; paths stay environment variables."""
    manifest, _ = load_manifest(run_dir)
    run = _planned_run(manifest, run_id)
    blocked = _blocked(run)
    if blocked is not None:
        raise RunnerError(blocked, EXIT_BLOCKED)
    lines = [
        "#!/bin/bash",
        f"# PR #21 benchmark launch for {run_id}; review before submitting.",
        "# One node; each step must pass before the next one runs.",
        f"# Walltime bound per run: {manifest['budget']['walltime']} (requested, not measured);",
        "# memory is measured into the cost ledger (peak_memory), not estimated here.",
        "set -euo pipefail",
        ': "${PRISM_BENCH_RUN_DIR:?set the run folder}"',
        ': "${PRISM_OLMO_SNAPSHOT:?set the verified snapshot}"',
    ]
    lines += [f': "${{{name}:?set {name}}}"' for name in manifest["launch_env"]]
    lines += [f"export {name}={value}" for name, value in sorted(LAUNCH_ENV.items())]
    lines.append(f'export {MPIEXEC_ENV}="${{{MPIEXEC_ENV}:-mpiexec}}"')
    lines.append(f'python {RUNNER} verify --run-dir "$PRISM_BENCH_RUN_DIR" --seed {run["seed"]}')
    steps = launch_steps(
        RUN_DIR_PLACEHOLDER, run_id, world_size=_world_size(manifest), mpiexec=f"${MPIEXEC_ENV}"
    )
    for step in steps:
        text = " ".join(step["argv"]).replace(RUN_DIR_PLACEHOLDER, '"$PRISM_BENCH_RUN_DIR"')
        lines.append(text.replace(f"${MPIEXEC_ENV}", f'"${MPIEXEC_ENV}"'))
    return "\n".join(lines) + "\n"


def cmd_launch_template(args: argparse.Namespace) -> int:
    print(launch_template(Path(args.run_dir), args.run_id), end="")
    return EXIT_OK


# --- evaluate, costs, report ----------------------------------------------------------------


def _checked_record(cls: type, data: Mapping[str, Any], what: str) -> Any:
    names = {item.name for item in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise RunnerError(f"{what} has unknown fields {unknown}")
    try:
        return cls(**dict(data))
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"{what} is malformed: {exc}") from exc


def load_declared(run_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Return the declared inputs and the report settings (split, budgets, rate)."""
    from src.benchmark import costs as C
    from src.benchmark import report as R

    data = dict(_read_json(run_dir / "declared.json"))
    settings = {key: data.pop(key, None) for key in ("split", "budgets", "rate")}
    if not isinstance(settings["split"], str) or not settings["split"]:
        raise RunnerError("declared.json must name the scored split")
    try:
        declared = R.DeclaredInputs(**data)
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"declared.json is malformed: {exc}") from exc
    settings["budgets"] = tuple(settings["budgets"] or ())
    if settings["rate"] is not None:
        settings["rate"] = _checked_record(C.Rate, settings["rate"], "the rate")
    return declared, settings


def load_items(run_dir: Path, tasks: Sequence[str]) -> dict[str, list[Any]]:
    from src.benchmark import scoring as S

    items = {}
    for task in tasks:
        path = run_dir / "items" / f"{task}.jsonl"
        if not path.exists():
            raise RunnerError(f"missing input {_rel(path)}")
        items[task] = [
            _checked_record(S.ExpectedItem, row, f"{_rel(path)} row {n}")
            for n, row in enumerate(_read_jsonl(path), start=1)
        ]
    return items


def load_predictions(run_dir: Path, cells: Sequence[str]) -> dict[str, list[Any]]:
    """Load the prediction files that exist; a missing file blocks its cell."""
    from src.benchmark import scoring as S

    out = {}
    for cell in cells:
        path = run_dir / "predictions" / f"{cell}.jsonl"
        if path.exists():
            try:
                out[cell] = [S.PredictionRecord.from_record(row) for row in _read_jsonl(path)]
            except (TypeError, ValueError) as exc:
                raise RunnerError(f"{_rel(path)} is malformed: {exc}") from exc
    return out


def load_evidence(run_dir: Path, runs: Sequence[str]) -> dict[str, Any]:
    from src.benchmark import report as R

    out = {}
    for run in runs:
        path = run_dir / "evidence" / f"{run}.json"
        if path.exists():
            try:
                out[run] = R.RunEvidence.from_record(_read_json(path))
            except (TypeError, ValueError) as exc:
                raise RunnerError(f"{_rel(path)} is malformed: {exc}") from exc
    return out


def load_costs(run_dir: Path, runs: Sequence[str]) -> dict[str, Any]:
    """Build each run's cost evidence from its measured segments and intervals."""
    from src.benchmark import costs as C
    from src.benchmark import report as R

    known = {
        "schema",
        "run_id",
        "segments",
        "intervals",
        "scheduler_node_hours",
        "peak_memory",
        "ooms",
        "checkpoints",
    }
    out = {}
    for run in runs:
        path = run_dir / "costs" / f"{run}.json"
        if not path.exists():
            continue
        data = _read_json(path)
        where = _rel(path)
        if data.get("schema") != COSTS_SCHEMA:
            raise RunnerError(f"{where} has schema {data.get('schema')!r}, not {COSTS_SCHEMA!r}")
        unknown = sorted(set(data) - known)
        if unknown:
            raise RunnerError(f"{where} has unknown fields {unknown}")
        try:
            ledger = None
            if data.get("segments") is not None:
                ledger = C.build_run_ledger(
                    data["run_id"],
                    [C.AllocationSegment.from_record(item) for item in data["segments"]],
                    [
                        _checked_record(C.PhaseInterval, item, f"{where} interval")
                        for item in data.get("intervals") or ()
                    ],
                )
            checkpoints = {
                task: tuple(
                    _checked_record(C.CheckpointPoint, point, f"{where} checkpoint")
                    for point in points
                )
                for task, points in (data.get("checkpoints") or {}).items()
            }
            out[run] = R.RunCosts(
                run_id=data["run_id"],
                ledger=ledger,
                scheduler_node_hours=data.get("scheduler_node_hours"),
                peak_memory=data.get("peak_memory"),
                ooms=data.get("ooms"),
                checkpoints=checkpoints,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError(f"{where} is malformed: {exc}") from exc
    return out


INFERENCE_FIELDS = ("attempted", "successes", "latencies", "eval_node_hours", "wall_s", "warmup")


def load_inference(run_dir: Path, cells: Sequence[str]) -> dict[str, Any]:
    """Summarize each cell's dedicated evaluation interval from its raw telemetry."""
    from src.benchmark import costs as C

    out = {}
    for cell in cells:
        path = run_dir / "inference" / f"{cell}.json"
        if not path.exists():
            continue
        data = _read_json(path)
        unknown = sorted(set(data) - set(INFERENCE_FIELDS))
        if unknown:
            raise RunnerError(f"{_rel(path)} has unknown fields {unknown}")
        try:
            out[cell] = C.inference_summary(
                attempted=data["attempted"],
                successes=data["successes"],
                latencies=data.get("latencies"),
                eval_node_hours=data.get("eval_node_hours"),
                wall_s=data.get("wall_s"),
                warmup=data.get("warmup", 0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError(f"{_rel(path)} is malformed: {exc}") from exc
    return out


def _all_tasks(manifest: Mapping[str, Any]) -> list[str]:
    return sorted({cell["task"] for cell in manifest["cells"]})


def cmd_evaluate(args: argparse.Namespace) -> int:
    from src.benchmark import scoring as S

    run_dir = Path(args.run_dir)
    manifest, _ = load_manifest(run_dir)
    _, settings = load_declared(run_dir)
    items = load_items(run_dir, _all_tasks(manifest))
    cells = [cell["cell_id"] for cell in manifest["cells"]]
    predictions = load_predictions(run_dir, cells)
    scorers = S.pr21_scorers()
    summary = {}
    for cell in manifest["cells"]:
        key = cell["cell_id"]
        if key not in predictions:
            summary[key] = {"status": S.BLOCKED, "reasons": ["no predictions were recorded"]}
            continue
        score = S.score_cell(
            cell["task"],
            items[cell["task"]],
            predictions[key],
            split=settings["split"],
            arm=cell["arm"],
            seed=cell["seed"],
            scorers=scorers,
        )
        record = score.record()
        _write(run_dir / "scores" / f"{key}.json", _pretty(record))
        summary[key] = {"status": record["status"], "reasons": record["reasons"]}
    print(_pretty(summary), end="")
    return EXIT_OK


def cmd_costs(args: argparse.Namespace) -> int:
    from src.benchmark import costs as C

    run_dir = Path(args.run_dir)
    manifest, _ = load_manifest(run_dir)
    runs = [run["run_id"] for run in manifest["runs"]]
    costs = load_costs(run_dir, runs)
    out: dict[str, Any] = {}
    for run in runs:
        item = costs.get(run)
        if item is None or item.ledger is None:
            out[run] = {"status": C.BLOCKED, "reasons": ["no allocation ledger was recorded"]}
            continue
        ledger = item.ledger
        status, reason = (
            C.reconcile_scheduler(ledger.totals, item.scheduler_node_hours)
            if (ledger.totals is not None)
            else (C.BLOCKED, "the ledger has no totals")
        )
        out[run] = {
            "status": ledger.status,
            "reasons": list(ledger.reasons),
            "totals": ledger.totals.as_dict() if ledger.totals is not None else None,
            "scheduler": {"status": status, "reason": reason},
        }
    _write(run_dir / "cost_ledgers.json", _pretty(out))
    print(_pretty(out), end="")
    return EXIT_OK


def assemble_report(run_dir: Path, *, draws: int | None = None, bootstrap_seed: int | None = None):
    """Load every input of the run folder and build the report."""
    from src.benchmark import report as R
    from src.benchmark import scoring as S

    manifest, _ = load_manifest(run_dir)
    declared, settings = load_declared(run_dir)
    runs = [run["run_id"] for run in manifest["runs"]]
    cells = [cell["cell_id"] for cell in manifest["cells"]]
    try:
        return R.build_report(
            manifest,
            declared=declared,
            split=settings["split"],
            items=load_items(run_dir, _all_tasks(manifest)),
            predictions=load_predictions(run_dir, cells),
            evidence=load_evidence(run_dir, runs),
            costs=load_costs(run_dir, runs),
            inference=load_inference(run_dir, cells),
            budgets=settings["budgets"],
            rate=settings["rate"],
            draws=draws if draws is not None else S.BOOTSTRAP_DRAWS,
            bootstrap_seed=bootstrap_seed if bootstrap_seed is not None else S.BOOTSTRAP_SEED,
        )
    except R.ReportError as exc:
        raise RunnerError(f"the report cannot be built: {exc}") from exc


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    report = assemble_report(run_dir, draws=args.draws, bootstrap_seed=args.bootstrap_seed)
    _write(run_dir / "report.json", report.json() + "\n")
    _write(run_dir / "report.md", report.markdown())
    print(_pretty({"status": report.status}), end="")
    if args.strict:
        problems = report.strict_problems()
        if problems:
            for problem in problems:
                print(f"STRICT: {problem}", file=sys.stderr)
            return EXIT_REFUSED
    return EXIT_OK


# --- command line ---------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog=RUNNER, description=__doc__.split("\n\n")[0])
    sub = top.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Callable[[argparse.Namespace], int], help_text: str):
        item = sub.add_parser(name, help=help_text)
        item.set_defaults(handler=handler)
        return item

    def planning(item: argparse.ArgumentParser) -> None:
        item.add_argument("--regime", default="joint_6task_tulu3")
        item.add_argument("--seeds", type=_seeds, default=(42, 43, 44))

    def folder(item: argparse.ArgumentParser, run_id: bool = False) -> None:
        item.add_argument("--run-dir", required=True)
        if run_id:
            item.add_argument("--run-id", required=True)

    item = add("plan", cmd_plan, "freeze the predeclared plan in the run folder")
    planning(item)
    folder(item)
    planning(add("dry-run", cmd_dry_run, "show the plan and steps; touch no data or model"))
    item = add("verify", cmd_verify, "admit and bind the OLMo run of one seed")
    folder(item)
    item.add_argument("--seed", type=int, required=True)
    item = add("verify-rank", cmd_verify_rank, "hash this rank's loader snapshot")
    folder(item, run_id=True)
    item.add_argument("--phase", choices=("pre", "post"), required=True)
    item.add_argument("--rank", type=int)
    item.add_argument("--world-size", type=int)
    item = add("check-ranks", cmd_check_ranks, "require one matching view from every rank")
    folder(item, run_id=True)
    item.add_argument("--phase", choices=("pre", "post"), required=True)
    item.add_argument("--world-size", type=int)
    item = add("launch-template", cmd_launch_template, "print a reviewable launch script")
    folder(item, run_id=True)
    for name, help_text in (("run", "launch one run"), ("resume", "resume one run")):
        item = add(name, cmd_run, help_text)
        folder(item, run_id=True)
        item.add_argument("--execute", action="store_true", help="really launch (default: show)")
        if name == "resume":
            item.add_argument("--checkpoint", required=True)
    item = add("train-rank", cmd_train_rank, "one rank of src/train.py on the bound CLI")
    folder(item, run_id=True)
    item.add_argument("--resume")
    folder(add("evaluate", cmd_evaluate, "score every planned cell"))
    folder(add("costs", cmd_costs, "build the allocation ledgers"))
    item = add("report", cmd_report, "write report.json and report.md")
    folder(item)
    item.add_argument("--strict", action="store_true")
    item.add_argument("--draws", type=int)
    item.add_argument("--bootstrap-seed", type=int)
    return top


def main(argv: Sequence[str] | None = None) -> int:
    for name, value in OFFLINE_ENV.items():
        os.environ.setdefault(name, value)
    args = parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except RunnerError as exc:
        message = str(exc)
        if not message.startswith("BLOCKED"):
            message = f"{'BLOCKED' if exc.code == EXIT_BLOCKED else 'FAIL'}: {message}"
        print(message, file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    raise SystemExit(main())
