"""Shared helpers for tests that run the released Nemotron code on a tiny model.

The released files are never stored in this repository. Point
``PRISM_NEMOTRON_CODE_DIR`` at a folder holding the pinned revision's code and
configuration files (no weights), and run the tests from an environment with
the supported transformers version. Otherwise these tests are reported as
skipped with the blocker named, never as passed.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from src.backends import nemotron_code

CODE_DIR_ENV = "PRISM_NEMOTRON_CODE_DIR"


def code_dir_or_skip(*, require_runtime: bool = True) -> str:
    """Return the pinned code folder, or skip with the blocker named.

    ``require_runtime=False`` is for checks that only read the files.
    """
    folder = os.environ.get(CODE_DIR_ENV)
    if not folder:
        pytest.skip(f"BLOCKED: set {CODE_DIR_ENV} to the pinned Nemotron code folder")
    if not require_runtime:
        return folder
    found = nemotron_code.transformers_version()
    if found not in nemotron_code.SUPPORTED_TRANSFORMERS:
        pytest.skip(f"BLOCKED: transformers {found} cannot run the released Nemotron code")
    return folder


def released_code_or_skip() -> nemotron_code.ReleasedNemotronCode:
    """Load the verified released modules, or skip with the blocker named."""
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
