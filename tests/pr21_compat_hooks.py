"""Pytest hooks for tests that PR #21 (AI-ModCon/PRISM) brings in.

The test files listed below come from PR #21 and stay byte-identical to it, so the
next sync merges them without conflicts. What they need from CI is arranged here
instead of inside them; drop an entry once PR #21 handles it in the test itself.

The repository-level conftest.py registers this module (``pytest_plugins``), so the
hooks apply to every test path. They live here, under tests/, so that the lint gate
reads them.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]

# Optional packages a PR #21 test needs, keyed by file path when the test module imports
# them at module scope and by node ID when one test imports them at run time. If any is
# not importable, the module or test is reported as skipped instead of failing. CI
# installs ase (requirements/ci.txt) but not pymatgen, whose pinned core requires Python
# 3.12, nor torchtune, which requirements/ci.txt leaves out on purpose.
OPTIONAL_PACKAGES: dict[str, tuple[str, ...]] = {
    "tests/test_alm_bench.py": ("ase", "pymatgen"),
    "tests/test_eval_alm_edit.py": ("ase",),
    "tests/test_eval_alm_property.py::test_released_core_adapter_emits_target_free_prompt": (
        "ase",
    ),
    "tests/test_eval_alm_property.py::test_released_edit_tokenizer_preserves_upstream_list_contract": (
        "ase",
    ),
    "tests/test_eval_alm_property.py::test_cli_checks_manifest_counts_and_writes_complete_results[True]": (
        "ase",
    ),
    "tests/test_eval_scits_joint.py::test_joint_checkpoint_restores_lora_and_checks_metadata": (
        "torchtune",
    ),
}

# Tests whose assertions hold only for some random initialisations, each with a seed
# that passes. The DNA expression test checks that gradient reaches the DNA span
# through a fresh Linear-ReLU-Linear head; for about one initialisation in sixteen every
# ReLU is off for the first sample and that gradient is zero. An earlier test in the
# same file calls torch.manual_seed(2), so a whole-file run (CI's `unit` and
# `coverage_gate` jobs) always reaches it in the same failing state. The seed applies
# to that test alone: the generator state is restored afterwards.
SEEDED_TESTS: dict[str, int] = {
    "tests/test_output_decoders.py::test_dna_expression_decoder_pools_dna_span_and_standardizes": 0,
}


def _missing(key: str) -> tuple[str, ...]:
    needed = OPTIONAL_PACKAGES.get(key, ())
    return tuple(package for package in needed if importlib.util.find_spec(package) is None)


class _MissingPackagesModule(pytest.Module):
    """A test module reported as skipped instead of imported."""

    missing: tuple[str, ...] = ()

    def collect(self) -> list[Any]:
        """Skip the whole module, naming the packages it lacks."""
        raise pytest.skip.Exception(
            f"{self.path.name} needs {', '.join(self.missing)}, not installed",
            allow_module_level=True,
        )


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> Any:
    """Replace a listed test module whose module-scope imports would fail."""
    try:
        key = module_path.resolve().relative_to(_ROOT).as_posix()
    except ValueError:
        return None
    missing = _missing(key)
    if not missing:
        return None
    module = _MissingPackagesModule.from_parent(parent, path=module_path)
    module.missing = missing
    return module


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip listed tests whose run-time imports would fail."""
    for item in items:
        missing = _missing(item.nodeid)
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs {', '.join(missing)}, not installed"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, Any]:
    """Run a listed test from its fixed seed, then restore the generator state."""
    seed = SEEDED_TESTS.get(item.nodeid)
    if seed is None:
        return (yield)
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return (yield)
