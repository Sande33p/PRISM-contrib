"""Shared helpers for tests that run the released Nemotron code on a tiny model.

The released files are never stored in this repository. Point
``PRISM_NEMOTRON_CODE_DIR`` at a folder holding the pinned revision's code and
configuration files (no weights), and run the tests from an environment with
the supported transformers version. Otherwise these tests are reported as
skipped with the blocker named, never as passed.

A native acceptance lane sets ``PRISM_REQUIRE_NEMOTRON_NATIVE=1`` as well:
then a missing folder or an unsupported runtime fails the test instead of
skipping it, so the lane cannot pass by skipping.
"""

from __future__ import annotations

import importlib.util
import os
import re
from collections.abc import Callable
from typing import Any, NoReturn

import pytest
from src.backends import nemotron_code

CODE_DIR_ENV = "PRISM_NEMOTRON_CODE_DIR"
REQUIRE_NATIVE_ENV = "PRISM_REQUIRE_NEMOTRON_NATIVE"


def native_required() -> bool:
    """Return whether ``PRISM_REQUIRE_NEMOTRON_NATIVE`` is ``1`` (unset or ``0`` is off)."""
    value = os.environ.get(REQUIRE_NATIVE_ENV, "")
    if value not in ("", "0", "1"):
        pytest.fail(f"{REQUIRE_NATIVE_ENV} must be 0 or 1, not {value!r}")
    return value == "1"


def _blocked(reason: str) -> NoReturn:
    """Skip with ``BLOCKED: <reason>``, or fail when the native lane is required."""
    if native_required():
        pytest.fail(f"BLOCKED: {reason} ({REQUIRE_NATIVE_ENV}=1 does not allow skipping)")
    pytest.skip(f"BLOCKED: {reason}")


def blocked(reason: str) -> NoReturn:
    """Report a missing prerequisite of a native check; never skip a check directly.

    Skips with ``BLOCKED: <reason>``, or fails when
    ``PRISM_REQUIRE_NEMOTRON_NATIVE=1``, so the native lane cannot pass by
    skipping.
    """
    _blocked(reason)


def expect_blocked(
    monkeypatch: pytest.MonkeyPatch, check: Callable[[], object], reason: str
) -> None:
    """Assert that ``check()`` skips as BLOCKED by default and fails in the native lane."""
    message = re.escape(f"BLOCKED: {reason}")
    for value in (None, "0"):
        if value is None:
            monkeypatch.delenv(REQUIRE_NATIVE_ENV, raising=False)
        else:
            monkeypatch.setenv(REQUIRE_NATIVE_ENV, value)
        with pytest.raises(pytest.skip.Exception, match=f"^{message}$"):
            check()
    monkeypatch.setenv(REQUIRE_NATIVE_ENV, "1")
    required = re.escape(f" ({REQUIRE_NATIVE_ENV}=1 does not allow skipping)")
    with pytest.raises(pytest.fail.Exception, match=f"^{message}{required}$"):
        check()


def installed_transformers() -> tuple[int, int] | None:
    """Return the importable transformers package's major and minor version.

    This reads ``transformers.__version__``, not the package metadata that
    :func:`nemotron_code.transformers_version` reads, so each checks the other.
    """
    if importlib.util.find_spec("transformers") is None:
        return None
    import transformers

    major, minor = transformers.__version__.split(".")[:2]
    return int(major), int(minor)


def code_dir_or_skip(*, require_runtime: bool = True) -> str:
    """Return the pinned code folder, or skip with the blocker named.

    ``require_runtime=False`` is for checks that only read the files. With
    ``PRISM_REQUIRE_NEMOTRON_NATIVE=1`` every blocker fails instead of
    skipping. A runtime detector that disagrees with the installed package
    always fails, so a detector bug cannot turn into a BLOCKED skip.
    """
    folder = os.environ.get(CODE_DIR_ENV)
    if not folder:
        _blocked(f"set {CODE_DIR_ENV} to the pinned Nemotron code folder")
    if not require_runtime:
        return folder
    installed = installed_transformers()
    detected = nemotron_code.transformers_version()
    if detected != installed:
        pytest.fail(f"the transformers detector found {detected}, but {installed} is installed")
    if installed not in nemotron_code.SUPPORTED_TRANSFORMERS:
        _blocked(f"transformers {installed} cannot run the released Nemotron code")
    return folder


def released_code_or_skip() -> nemotron_code.ReleasedNemotronCode:
    """Load the verified released modules, or skip with the blocker named.

    With ``PRISM_REQUIRE_NEMOTRON_NATIVE=1`` it fails instead of skipping.
    """
    return nemotron_code.load_released_code(code_dir_or_skip())


def tiny_config(code: nemotron_code.ReleasedNemotronCode, **overrides: Any) -> Any:
    """Return a tiny random configuration with the released architecture.

    Rope settings come from the pinned ``config.json`` (YaRN with the Llama-4
    attention scale), with the original context shrunk to fit tiny tests.
    """
    pinned = nemotron_code.read_pinned_json(code_dir_or_skip(), nemotron_code.CONFIG_FILE)
    rope = dict(pinned["rope_parameters"])
    rope["original_max_position_embeddings"] = 64
    settings: dict[str, Any] = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 1024,
        "rope_parameters": rope,
        "mask_token_id": 100,
        "eos_token_id": 11,
        "bos_token_id": 1,
        "dlm_paradigm": pinned["dlm_paradigm"],
        "block_size": 4,
        "attn_implementation": "sdpa",
    }
    settings.update(overrides)
    return code.config_class(**settings)


def tiny_model(code: nemotron_code.ReleasedNemotronCode, *, seed: int = 0, **overrides: Any) -> Any:
    """Return a seeded tiny FP32 model in eval mode."""
    import torch

    config = tiny_config(code, **overrides)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = code.model_class(config)
    return model.float().eval()
