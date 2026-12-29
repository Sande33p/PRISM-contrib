"""Tests for the pinned loader of the released Nemotron modeling code."""

from __future__ import annotations

import shutil

import pytest
import torch
from src.backends import nemotron_code
from tests.nemotron_tiny import code_dir_or_skip, released_code_or_skip, tiny_model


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
    torch.testing.assert_close(full[:, :5], prefix, rtol=1e-5, atol=1e-5)
    bi_full = encode(10, True, False)
    bi_prefix = encode(5, True, False)
    assert (bi_full[:, :5] - bi_prefix).abs().max() > 1e-3
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = True
