"""Tests for the pinned loader of the released Nemotron modeling code."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
import shutil
import sys

import pytest
import torch
from src.backends import nemotron_code
from tests import nemotron_tiny
from tests.nemotron_tiny import (
    CODE_DIR_ENV,
    REQUIRE_NATIVE_ENV,
    code_dir_or_skip,
    installed_transformers,
    released_code_or_skip,
    tiny_model,
)

_STAND_IN_PACKAGE = "_prism_nemotron_loader_test"


def _copy_pinned(tmp_path):
    source = code_dir_or_skip(require_runtime=False)
    for name in (*nemotron_code.PINNED_CODE_SHA256, *nemotron_code.PINNED_CONFIG_SHA256):
        shutil.copyfile(f"{source}/{name}", tmp_path / name)
    return tmp_path


def test_pins_cover_the_released_files():
    assert set(nemotron_code.PINNED_CODE_SHA256) == {
        "configuration_nemotron_labs_diffusion.py",
        "modeling_ministral.py",
        "modeling_nemotron_labs_diffusion.py",
    }
    assert len(nemotron_code.NEMOTRON_REVISION) == 40
    for digest in (
        *nemotron_code.PINNED_CODE_SHA256.values(),
        *nemotron_code.PINNED_CONFIG_SHA256.values(),
    ):
        assert len(digest) == 64 and int(digest, 16) >= 0


def test_unsupported_transformers_fails_precisely(monkeypatch):
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: (4, 57))
    with pytest.raises(ImportError, match=r"needs transformers 5\.0\.x \(found 4\.57\)"):
        nemotron_code.require_transformers()
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: (5, 2))
    with pytest.raises(ImportError, match=r"found 5\.2"):
        nemotron_code.require_transformers()
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: None)
    with pytest.raises(ImportError, match=r"found none"):
        nemotron_code.require_transformers()


def _installed_metadata(monkeypatch, text):
    """Make the package metadata report ``text`` as the transformers version."""
    real = importlib.metadata.version

    def version(name):
        return text if name == "transformers" else real(name)

    monkeypatch.setattr(importlib.metadata, "version", version)


@pytest.mark.parametrize(
    "text, parsed, supported",
    [
        ("5.0.0", (5, 0), True),
        ("5.0.0rc1", (5, 0), True),
        ("5.0.2.dev0", (5, 0), True),
        ("4.57.3", (4, 57), False),
        ("5.2.0", (5, 2), False),
        ("50.0.0", (50, 0), False),
    ],
)
def test_transformers_version_detection(monkeypatch, text, parsed, supported):
    # The real detector reads patched metadata; nothing patches the detector itself.
    _installed_metadata(monkeypatch, text)
    assert nemotron_code.transformers_version() == parsed
    if supported:
        nemotron_code.require_transformers()
    else:
        with pytest.raises(ImportError, match=re.escape(f"(found {parsed[0]}.{parsed[1]})")):
            nemotron_code.require_transformers()


@pytest.mark.parametrize("text", ["", "five", "v5.0.0", "5", "5.x"])
def test_malformed_transformers_versions_fail(monkeypatch, text):
    _installed_metadata(monkeypatch, text)
    with pytest.raises(ImportError, match="cannot parse the installed transformers version"):
        nemotron_code.transformers_version()


def test_missing_transformers_is_detected(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert nemotron_code.transformers_version() is None
    with pytest.raises(ImportError, match=r"found none"):
        nemotron_code.require_transformers()


def test_the_detector_agrees_with_the_installed_package():
    # installed_transformers() reads transformers.__version__, not the metadata.
    assert nemotron_code.transformers_version() == installed_transformers()


def test_the_native_lane_detects_a_supported_runtime():
    code_dir_or_skip()  # the native lane only; it fails there instead of skipping
    assert nemotron_code.transformers_version() in nemotron_code.SUPPORTED_TRANSFORMERS
    assert installed_transformers() in nemotron_code.SUPPORTED_TRANSFORMERS
    nemotron_code.require_transformers()


def test_the_skip_gate(monkeypatch, tmp_path):
    skipped, failed = pytest.skip.Exception, pytest.fail.Exception
    monkeypatch.delenv(CODE_DIR_ENV, raising=False)
    monkeypatch.delenv(REQUIRE_NATIVE_ENV, raising=False)
    with pytest.raises(skipped, match=f"BLOCKED: set {CODE_DIR_ENV}"):
        code_dir_or_skip(require_runtime=False)
    monkeypatch.setenv(REQUIRE_NATIVE_ENV, "1")
    with pytest.raises(failed, match=f"BLOCKED: set {CODE_DIR_ENV}.*{REQUIRE_NATIVE_ENV}=1"):
        released_code_or_skip()
    monkeypatch.setenv(REQUIRE_NATIVE_ENV, "yes")
    with pytest.raises(failed, match="must be 0 or 1"):
        code_dir_or_skip()

    monkeypatch.setenv(CODE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(nemotron_tiny, "installed_transformers", lambda: (4, 57))
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: (4, 57))
    for required, outcome in (("0", skipped), ("1", failed)):
        monkeypatch.setenv(REQUIRE_NATIVE_ENV, required)
        with pytest.raises(outcome, match=r"BLOCKED: transformers \(4, 57\) cannot run"):
            code_dir_or_skip()
        assert code_dir_or_skip(require_runtime=False) == str(tmp_path)
    # A detector that misses a supported runtime fails, even when skips are allowed.
    monkeypatch.setenv(REQUIRE_NATIVE_ENV, "0")
    monkeypatch.setattr(nemotron_tiny, "installed_transformers", lambda: (5, 0))
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: None)
    with pytest.raises(failed, match=r"detector found None, but \(5, 0\) is installed"):
        code_dir_or_skip()
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: (5, 0))
    assert code_dir_or_skip() == str(tmp_path)


def test_missing_folder_and_files_fail(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        nemotron_code.verify_code_folder(tmp_path / "absent")
    with pytest.raises(
        FileNotFoundError, match="configuration_nemotron_labs_diffusion.py is missing"
    ):
        nemotron_code.verify_code_folder(tmp_path)


def test_changed_byte_is_rejected_before_execution(tmp_path):
    folder = _copy_pinned(tmp_path)
    target = folder / nemotron_code.MINISTRAL_FILE
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="modeling_ministral.py does not match Nemotron revision"):
        nemotron_code.verify_code_folder(folder)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Stand-in code files under their own pins, with the loader in a fresh state.

    Each file appends its module name to ``<file stem>.ran`` when it runs, so a
    test sees exactly which files executed. The released files are not needed.
    """
    pins = {}
    for name in nemotron_code.PINNED_CODE_SHA256:
        data = (
            f"# stand-in for {name}\n"
            "from pathlib import Path\n\n"
            "with Path(__file__).with_suffix('.ran').open('a') as ran:\n"
            "    ran.write(__name__ + '\\n')\n"
        ).encode()
        (tmp_path / name).write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()  # pinned here, by the test
    monkeypatch.setattr(nemotron_code, "PINNED_CODE_SHA256", pins)
    monkeypatch.setattr(nemotron_code, "_PACKAGE", _STAND_IN_PACKAGE)
    monkeypatch.setattr(nemotron_code, "_LOADED", None)
    supported = nemotron_code.SUPPORTED_TRANSFORMERS[0]
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: supported)
    yield tmp_path
    for module in [name for name in sys.modules if name.split(".")[0] == _STAND_IN_PACKAGE]:
        del sys.modules[module]


def _ran(folder):
    return {path.stem: path.read_text() for path in folder.glob("*.ran")}


def _stand_in_modules():
    return sorted(name for name in sys.modules if name.split(".")[0] == _STAND_IN_PACKAGE)


def test_the_loader_runs_stand_in_files_once(stand_in):
    code = nemotron_code.load_released_code(stand_in)
    assert nemotron_code.load_released_code(stand_in) is code
    assert code.package == _STAND_IN_PACKAGE
    assert _ran(stand_in) == {
        stem: f"{_STAND_IN_PACKAGE}.{stem}\n"
        for stem in (
            "configuration_nemotron_labs_diffusion",
            "modeling_ministral",
            "modeling_nemotron_labs_diffusion",
        )
    }


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_the_first_load_rejects_a_bad_file_before_running_any(stand_in, damage):
    last = stand_in / nemotron_code.MODELING_FILE  # executed last, after two good files
    if damage == "changed":
        last.write_bytes(last.read_bytes() + b"\n# changed\n")
        expected = pytest.raises(
            ValueError, match="modeling_nemotron_labs_diffusion.py does not match Nemotron"
        )
    else:
        last.unlink()
        expected = pytest.raises(
            FileNotFoundError, match="modeling_nemotron_labs_diffusion.py is missing"
        )
    with expected:
        nemotron_code.load_released_code(stand_in)
    assert _ran(stand_in) == {}  # no file ran, not even the two that match their pins
    assert nemotron_code._LOADED is None
    assert _stand_in_modules() == []


def test_the_first_load_rejects_a_changed_released_file(tmp_path, monkeypatch):
    folder = _copy_pinned(tmp_path)
    target = folder / nemotron_code.MINISTRAL_FILE
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(nemotron_code, "_PACKAGE", _STAND_IN_PACKAGE)
    monkeypatch.setattr(nemotron_code, "_LOADED", None)
    supported = nemotron_code.SUPPORTED_TRANSFORMERS[0]
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: supported)
    with pytest.raises(ValueError, match="modeling_ministral.py does not match Nemotron revision"):
        nemotron_code.load_released_code(folder)
    assert nemotron_code._LOADED is None
    assert _stand_in_modules() == []


def test_only_pinned_json_is_read(tmp_path):
    folder = _copy_pinned(tmp_path)
    config = nemotron_code.read_pinned_json(folder, nemotron_code.CONFIG_FILE)
    assert config["mask_token_id"] == 100 and config["dlm_paradigm"] == "bidirectional"
    with pytest.raises(ValueError, match="not a pinned Nemotron configuration file"):
        nemotron_code.read_pinned_json(folder, "tokenizer_config.json")
    (folder / nemotron_code.CONFIG_FILE).write_text('{"mask_token_id": 0}')
    with pytest.raises(ValueError, match="config.json does not match"):
        nemotron_code.read_pinned_json(folder, nemotron_code.CONFIG_FILE)


def test_released_code_loads_once_under_a_private_package():
    code = released_code_or_skip()
    again = nemotron_code.load_released_code(code_dir_or_skip())
    assert again is code
    assert code.package.startswith("_prism_nemotron_released_")
    assert code.model_class.__module__ == f"{code.package}.modeling_nemotron_labs_diffusion"
    assert code.revision == nemotron_code.NEMOTRON_REVISION


def test_causal_prefill_is_causal_and_bidirectional_mode_is_not():
    code = released_code_or_skip()
    model = tiny_model(code, seed=3)
    ids = torch.randint(12, 99, (2, 10), generator=torch.Generator().manual_seed(4))
    embeds = model.encoder.embed_tokens(ids)
    positions = torch.arange(10).unsqueeze(0).expand(2, -1)

    def encode(length, diffusion_lm, causal):
        for layer in model.encoder.layers:
            layer.self_attn.diffusion_lm = diffusion_lm
        kwargs = {"use_causal_mask": True} if causal else {}
        with torch.no_grad():
            return model.encoder(
                inputs_embeds=embeds[:, :length],
                position_ids=positions[:, :length],
                use_cache=False,
                **kwargs,
            ).last_hidden_state

    full = encode(10, False, True)
    prefix = encode(5, False, True)
    # P0.1. Measured on CPU: the largest |full - prefix| is 7.2e-7 at this seed.
    torch.testing.assert_close(full[:, :5], prefix, rtol=1e-5, atol=1e-6)
    bi_full = encode(10, True, False)
    bi_prefix = encode(5, True, False)
    assert (bi_full[:, :5] - bi_prefix).abs().max() > 1e-3
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = True
