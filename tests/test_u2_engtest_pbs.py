"""Part 2 of the U2 engineering-test PBS script on a synthetic site.

The script runs under bash with a ``module`` shell function that records its calls
(Lmod defines ``module`` the same way) beside a synthetic part-1 job; nothing is
scheduled, loaded or launched.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "u2_engtest" / "pbs" / "engtest_debug.pbs"
BASH = shutil.which("bash")
GIT = shutil.which("git")

pytestmark = pytest.mark.skipif(BASH is None or GIT is None, reason="needs bash and git")

# Every name the script requires of the site env file.
REQUIRED = (
    "ENGTEST_REPO",
    "ENGTEST_OUTPUT_ROOT",
    "ENGTEST_DATASET_ROOT",
    "ENGTEST_AION_MODULES",
    "ENGTEST_AION_PYTHON",
    "ENGTEST_AION_CACHE_DIR",
    "ENGTEST_AION_REVISION",
    "ENGTEST_PARITY_MODULES",
    "ENGTEST_PARITY_PYTHON",
    "ENGTEST_U2_SOURCE_ROOT",
    "ENGTEST_U2_SOURCE_MANIFEST",
    "ENGTEST_U2_SOURCE_MANIFEST_SHA256",
    "ENGTEST_U2_IMPORTED_SOURCE_MANIFEST",
    "ENGTEST_U2_IMPORTED_SOURCE_MANIFEST_SHA256",
    "ENGTEST_U2_CHECKPOINT_ROOT",
    "ENGTEST_U2_ASSET_MANIFEST",
    "ENGTEST_U2_ASSET_MANIFEST_SHA256",
)
FIRST_JOB, JOB = "101", "102"
# Part 2 hashes the features manifest before its first step.
needs_sha256sum = pytest.mark.skipif(shutil.which("sha256sum") is None, reason="needs sha256sum")


@pytest.fixture
def site(tmp_path: Path) -> SimpleNamespace:
    """Return a clean one-commit checkout, its site env file and a finished part-1 job."""
    root = tmp_path.resolve()
    (root / "home").mkdir()
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(root / "home"),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    repo = root / "repo"
    repo.mkdir()
    (repo / "tracked.txt").write_text("tracked\n")
    author = {
        f"GIT_{role}_{field}": "engtest-fixture"
        for role in ("AUTHOR", "COMMITTER")
        for field in ("NAME", "EMAIL")
    }
    for args in (("init", "-q"), ("add", "tracked.txt"), ("commit", "-q", "-m", "fixture")):
        git(repo, *args, env={**env, **author})
    output = root / "output"
    output.mkdir()
    values = dict.fromkeys(REQUIRED, "unused")
    values.update(
        ENGTEST_REPO=str(repo),
        ENGTEST_OUTPUT_ROOT=str(output),
        ENGTEST_PARITY_MODULES="parity-modules",
    )
    env_file = root / "site.env"
    env_file.write_text("".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items()))
    first = output / f"u2-engtest-{FIRST_JOB}"
    part_1 = {
        "run/checkpoints/latest.json": "{}\n",
        "reference/run-reference.json": "{}\n",
        "features/manifest.json": "{}\n",
        "inputs/part.txt": "1\n",
        "inputs/deterministic.txt": "0\n",
        "inputs/repo-head.txt": git(repo, "rev-parse", "HEAD", env=env),
        "inputs/repo-status.txt": "",
        "inputs/engtest.env": env_file.read_text(),
        "steps.tsv": "step\texit\tstart_unix\tend_unix\njob\t0\t1\t2\n",
    }
    for name, text in part_1.items():
        path = first / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return SimpleNamespace(
        root=root,
        env=env,
        repo=repo,
        env_file=env_file,
        first=first,
        out=output / f"u2-engtest-{JOB}",
        calls=root / "module-calls",
    )


def git(repo: Path, *args: str, env: dict[str, str]) -> str:
    """Run git in ``repo`` and return its output."""
    done = subprocess.run(
        [GIT, "-C", str(repo), *args], env=env, capture_output=True, text=True, check=True
    )
    return done.stdout


def run_part_2(site: SimpleNamespace, *, failing: str = "purge") -> subprocess.CompletedProcess:
    """Run part 2 with a ``module`` function that records every call and fails ``failing``."""
    startup = site.root / "shell-init"
    startup.write_text(
        "module() {\n"
        f"    printf '%s\\n' \"$*\" >> {shlex.quote(str(site.calls))}\n"
        # Like the site's Lmod modulefiles, read a variable that is unset.
        '    : "$ENGTEST_FIXTURE_UNSET_IN_MODULEFILE"\n'
        f'    [[ "$1" != {failing} ]]\n'
        "}\n"
    )
    env = {
        **site.env,
        "BASH_ENV": str(startup),
        "PBS_JOBID": f"{JOB}.fixture",
        "ENGTEST_ENV": str(site.env_file),
        "ENGTEST_PART": "2",
        "ENGTEST_RESUME_JOB": FIRST_JOB,
    }
    return subprocess.run(
        [BASH, str(SCRIPT)],
        cwd=site.root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def steps(site: SimpleNamespace) -> list[tuple[str, ...]]:
    """Return the (step, exit) pairs part 2 recorded, the job's own line last."""
    header, *lines = (site.out / "steps.tsv").read_text().splitlines()
    assert header == "step\texit\tstart_unix\tend_unix"
    return [tuple(line.split("\t")[:2]) for line in lines]


def module_calls(site: SimpleNamespace) -> list[str]:
    """Return the ``module`` commands part 2 ran, in order."""
    return site.calls.read_text().splitlines() if site.calls.exists() else []


@needs_sha256sum
@pytest.mark.parametrize(
    ("failing", "calls"),
    [("purge", ["purge"]), ("load", ["purge", "load parity-modules"])],
)
def test_a_failed_module_command_stops_the_step_with_status_4(site, failing, calls):
    # Found in review (PR 12): a failed `module purge` went on to load the step's
    # modules over whatever the job had inherited, and then launched.
    result = run_part_2(site, failing=failing)
    assert result.returncode == 4, result.stderr
    assert steps(site) == [("part-b", "4"), ("job", "4")]
    assert module_calls(site) == calls


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("part-1-changed", f"job {FIRST_JOB} ran with tracked changes or without a git status"),
        ("part-1-without-git", f"job {FIRST_JOB} ran with tracked changes or without a git status"),
        ("part-1-unrecorded", "the part-1 job has no inputs/repo-status.txt"),
        ("this-job-changed", "this job has tracked changes or no git status"),
    ],
)
def test_part_2_refuses_unless_both_jobs_ran_a_clean_tree(site, case, message):
    # Found in review (PR 12): part 2 compared only the commits, so either job could
    # have run code that its commit does not name.
    status = site.first / "inputs" / "repo-status.txt"
    if case == "part-1-changed":
        status.write_text(" M tracked.txt\n")
    elif case == "part-1-without-git":
        status.write_text("git status unavailable\n")
    elif case == "part-1-unrecorded":
        status.unlink()
    else:
        (site.repo / "tracked.txt").write_text("changed in this job\n")
    result = run_part_2(site)
    assert result.returncode == 2
    assert result.stderr.splitlines() == [f"part 2 refused: {message}"]
    assert steps(site) == [("job", "2")]
    assert module_calls(site) == []
    assert not (site.out / "run").exists()


@needs_sha256sum
def test_part_2_does_not_refuse_untracked_files(site):
    (site.repo / "notes.txt").write_text("untracked\n")
    result = run_part_2(site)
    assert result.returncode == 4, result.stderr
    assert steps(site) == [("part-b", "4"), ("job", "4")]
    assert module_calls(site) == ["purge"]
