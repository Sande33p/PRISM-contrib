"""The transformers-5 environment lock and launch page of ``nemotron_diffusion``."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import re
from pathlib import Path

import pytest
from src.backends import nemotron_code
from src.backends.nemotron_options import NemotronOptions

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements" / "nemotron-tf5.lock.txt"
CI_REQUIREMENTS = ROOT / "requirements" / "ci.txt"
PRESET = ROOT / "src" / "conf" / "model" / "nemotron_diffusion_14b.yaml"
PAGE = ROOT / "docs" / "models" / "nemotron-diffusion.md"

# The transformers release the Nemotron tests were run with.
TESTED_TRANSFORMERS = "5.0.0"
# Distributions the backend, its preset and its tests import.
BACKEND_STACK = (
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "jinja2",
    "hydra-core",
    "omegaconf",
    "pytest",
)
_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.+!_-]*)")
_GIT_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*) @ git\+https://[^\s@]+@[0-9a-f]{40}")
_REPO_PATH = re.compile(r"\b(?:src|tests|docs|requirements)/[A-Za-z0-9_./-]*\.(?:py|md|txt|yaml)\b")


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(path: Path) -> dict[str, str | None]:
    """Return normalized name -> pinned version (None for a commit-pinned Git URL)."""
    pins: dict[str, str | None] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        exact = _PIN.fullmatch(line)
        git = _GIT_PIN.fullmatch(line)
        assert exact or git, f"{path.name}:{number} is not an exact pin: {line!r}"
        name = _normalized((exact or git).group(1))
        assert name not in pins, f"{path.name}:{number} pins {name} twice"
        pins[name] = exact.group(2) if exact else None
    return pins


def _exact_pins_in(path: Path) -> dict[str, str]:
    """Return normalized name -> version for the ``name==version`` lines of a manifest."""
    found = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        exact = _PIN.fullmatch(raw.split("#", 1)[0].strip())
        if exact:
            found[_normalized(exact.group(1))] = exact.group(2)
    return found


def test_lock_pins_the_tested_transformers_release():
    pins = _pins(LOCK)
    assert pins["transformers"] == TESTED_TRANSFORMERS
    major, minor = (int(part) for part in TESTED_TRANSFORMERS.split(".")[:2])
    assert (major, minor) in nemotron_code.SUPPORTED_TRANSFORMERS


def test_lock_pins_every_line_and_the_whole_backend_stack():
    pins = _pins(LOCK)
    missing = [name for name in BACKEND_STACK if pins.get(name) is None]
    assert not missing, f"the lock does not pin {missing}"
    assert len(pins) > len(BACKEND_STACK)


def test_lock_names_no_local_paths_or_package_indexes():
    text = LOCK.read_text(encoding="utf-8")
    assert "file:" not in text
    assert not re.search(r"(?:^|[\s=(\"'])~?/[A-Za-z]", text, re.MULTILINE)
    options = [line for line in text.splitlines() if line.strip().startswith("-")]
    assert options == []


def test_the_default_ci_stack_keeps_transformers_4():
    version = _exact_pins_in(CI_REQUIREMENTS)["transformers"]
    assert version.split(".")[0] == "4", f"requirements/ci.txt pins transformers {version}"


def test_installed_stack_matches_the_lock():
    found = nemotron_code.transformers_version()
    if found not in nemotron_code.SUPPORTED_TRANSFORMERS:
        shown = ".".join(map(str, found)) if found else "none"
        pytest.skip(
            "BLOCKED: runs only in the transformers-5 environment the lock describes "
            f"(found transformers {shown})"
        )
    pins = _pins(LOCK)
    installed = {name: importlib.metadata.version(name) for name in BACKEND_STACK}
    assert installed == {name: pins[name] for name in BACKEND_STACK}


def test_named_repository_files_exist():
    named = {
        path.name: set(_REPO_PATH.findall(path.read_text(encoding="utf-8")))
        for path in (LOCK, PRESET, PAGE)
    }
    assert {"docs/models/nemotron-diffusion.md", "requirements/nemotron-tf5.lock.txt"} <= named[
        PRESET.name
    ]
    assert "requirements/nemotron-tf5.lock.txt" in named[PAGE.name]
    assert "src/backends/nemotron_code.py" in named[LOCK.name]
    missing = sorted(
        f"{source}: {target}"
        for source, targets in named.items()
        for target in targets
        if not (ROOT / target).is_file()
    )
    assert not missing


def test_page_matches_the_pinned_revision_and_options():
    page = PAGE.read_text(encoding="utf-8")
    revisions = set(re.findall(r"\b[0-9a-f]{40}\b", page))
    assert revisions == {nemotron_code.NEMOTRON_REVISION}
    assert f"hf download {nemotron_code.NEMOTRON_REPO_ID}" in page
    for field in dataclasses.fields(NemotronOptions):
        assert f"`{field.name}`" in page or f"`{field.name}.*`" in page, field.name
    for variable in ("PRISM_NEMOTRON_CODE_DIR", "PRISM_NEMOTRON_WEIGHTS_DIR"):
        assert f"export {variable}=" in page
    assert '"model=nemotron_diffusion_14b"' in page
