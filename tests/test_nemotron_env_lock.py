"""The transformers-5 overlay and launch page of ``nemotron_diffusion``.

The backend's environment is a complete PRISM environment (on Aurora, the
frameworks module) plus a ``--no-deps`` overlay of three coupled packages.
Only the overlay is checked here; everything else comes from that environment.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import re
from pathlib import Path

import pytest
from src.backends import nemotron_code
from src.backends.nemotron_options import NemotronOptions
from tests.nemotron_tiny import blocked, expect_blocked

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "requirements" / "nemotron-tf5.nodeps.txt"
CI_REQUIREMENTS = ROOT / "requirements" / "ci.txt"
PRESET = ROOT / "src" / "conf" / "model" / "nemotron_diffusion_14b.yaml"
PAGE = ROOT / "docs" / "models" / "nemotron-diffusion.md"

# The transformers release the Nemotron tests were run with.
TESTED_TRANSFORMERS = "5.0.0"
# The overlay's coupled distributions (normalized names): transformers 5.0
# needs huggingface-hub 1.x, which needs hf_xet's newer download API.
OVERLAY_PACKAGES = frozenset({"transformers", "huggingface-hub", "hf-xet"})
_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.+!_-]*)")
_REPO_PATH = re.compile(r"\b(?:src|tests|docs|requirements)/[A-Za-z0-9_./-]*\.(?:py|md|txt|yaml)\b")


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(path: Path) -> dict[str, str]:
    """Return normalized name -> version; every non-comment line must be an exact pin."""
    pins: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        exact = _PIN.fullmatch(line)
        assert exact, f"{path.name}:{number} is not an exact pin: {line!r}"
        name = _normalized(exact.group(1))
        assert name not in pins, f"{path.name}:{number} pins {name} twice"
        pins[name] = exact.group(2)
    return pins


def _exact_pins_in(path: Path) -> dict[str, str]:
    """Return normalized name -> version for the ``name==version`` lines of a manifest."""
    found = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        exact = _PIN.fullmatch(raw.split("#", 1)[0].strip())
        if exact:
            found[_normalized(exact.group(1))] = exact.group(2)
    return found


def test_overlay_pins_the_tested_transformers_release_and_nothing_else():
    pins = _pins(OVERLAY)
    assert set(pins) == OVERLAY_PACKAGES
    assert pins["transformers"] == TESTED_TRANSFORMERS
    major, minor = (int(part) for part in TESTED_TRANSFORMERS.split(".")[:2])
    assert (major, minor) in nemotron_code.SUPPORTED_TRANSFORMERS


def test_overlay_names_no_local_paths_or_package_indexes():
    text = OVERLAY.read_text(encoding="utf-8")
    assert "file:" not in text
    assert not re.search(r"(?:^|[\s=(\"'])~?/[A-Za-z]", text, re.MULTILINE)
    options = [line for line in text.splitlines() if line.strip().startswith("-")]
    assert options == []


def test_the_default_ci_stack_keeps_transformers_4():
    version = _exact_pins_in(CI_REQUIREMENTS)["transformers"]
    assert version.split(".")[0] == "4", f"requirements/ci.txt pins transformers {version}"


def _overlay_environment_or_blocked() -> None:
    """Return in the overlay's environment; otherwise BLOCKED (fails in the native lane)."""
    found = nemotron_code.transformers_version()
    if found not in nemotron_code.SUPPORTED_TRANSFORMERS:
        shown = ".".join(map(str, found)) if found else "none"
        blocked(
            "runs only in the transformers-5 environment the overlay describes "
            f"(found transformers {shown})"
        )


def test_installed_overlay_packages_match_the_overlay():
    _overlay_environment_or_blocked()
    pins = _pins(OVERLAY)
    installed = {name: importlib.metadata.version(name) for name in pins}
    assert installed == pins


@pytest.mark.parametrize(("found", "shown"), [((4, 57), "4.57"), (None, "none")])
def test_outside_the_overlay_environment_the_check_is_blocked(monkeypatch, found, shown):
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: found)
    expect_blocked(
        monkeypatch,
        test_installed_overlay_packages_match_the_overlay,
        "runs only in the transformers-5 environment the overlay describes "
        f"(found transformers {shown})",
    )


def test_named_repository_files_exist():
    named = {
        path.name: set(_REPO_PATH.findall(path.read_text(encoding="utf-8")))
        for path in (OVERLAY, PRESET, PAGE)
    }
    overlay = "requirements/nemotron-tf5.nodeps.txt"
    assert {"docs/models/nemotron-diffusion.md", overlay} <= named[PRESET.name]
    assert overlay in named[PAGE.name]
    assert "src/backends/nemotron_code.py" in named[OVERLAY.name]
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
