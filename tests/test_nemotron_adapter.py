"""Loading, identity and tokenizer checks of the ``nemotron_diffusion`` backend.

Expected IDs, digests, hashes and messages are written out here or recomputed
from the files, never taken from the adapter. Model-backed tests need the
pinned code folder and transformers 5.0 and skip with a ``BLOCKED:`` reason
otherwise. Nothing is downloaded: tiny models are built from configurations in
code and saved locally.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import textwrap
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
from src.backends import factory, nemotron_adapter, nemotron_code
from src.backends.execution import BackendCapabilities, BackendIdentity, LanguageBackend
from src.backends.nemotron_adapter import (
    NemotronDiffusionBackend,
    _create_backend_from_model,
    codec_from_files,
    create_backend,
    load_local_codec,
    load_local_model,
    verify_codec,
    verify_released_config,
    verify_released_tokenizer_files,
)
from src.backends.nemotron_options import parse_options
from tests.nemotron_text_fixture import (
    CHATML_TEMPLATE,
    PLAIN_TOKENS,
    PRESET,
    SPECIAL_TOKENS,
    SPECIAL_TOKENS_MAP,
    TOKENIZER_CONFIG,
    expected_ids,
    fixture_codec,
    pristine_model,
    tiny_backend,
    write_tokenizer_files,
)
from tests.nemotron_tiny import (
    blocked,
    code_dir_or_skip,
    expect_blocked,
    released_code_or_skip,
    tiny_config,
    tiny_model,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
REPO_ID = "nvidia/Nemotron-Labs-Diffusion-14B"
REVISION = "f8c3e2c078e193599b8882d965b1001c456ba738"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)
# Git blob IDs of the two settings files in the pinned revision's file listing.
RELEASED_SETTINGS_BLOBS = {
    "tokenizer_config.json": "9e03f6cd3a58fc6f1bac97a8640ba4105f5f0098",
    "special_tokens_map.json": "0d5c2c9dba131d5da20e58336dd09b022142ea50",
}
# SHA-256 pins of the released code and configuration (nemotron_code's pins).
RELEASED_CODE = {
    "configuration_nemotron_labs_diffusion.py": (
        "2b18216e1b4e0d89b728c1c871744088a28004564f99009809294b39ec677b57"
    ),
    "modeling_ministral.py": "021afd8a72e23c5bf3a309f9dc5f0a7771db2424c148be5ce2a2737bf4cb7d65",
    "modeling_nemotron_labs_diffusion.py": (
        "29d73c5709e90e3be3c7e537edb61a84fbb3dc1c286b1eaed42d899a3a4e4760"
    ),
}
RELEASED_CONFIG = {
    "config.json": "909d21d435993d75685cf2c70149d5f014ce55ffc69783be4faf5a912e3aea9f",
    "generation_config.json": "c400f11f0da87584559a2d375c997b79bddfcde336b4085c626c1921ae7dfb6e",
}
PRISM_SOURCES = (
    "nemotron_adapter.py",
    "nemotron_code.py",
    "nemotron_generation.py",
    "nemotron_joint_sft.py",
    "nemotron_modes.py",
    "nemotron_options.py",
)
CAPABILITIES = frozenset(
    {
        "masked_diffusion_loss",
        "joint_causal_diffusion_loss",
        "block_diffusion_generate",
        "causal_diagnostic_generate",
        "clean_context_states",
    }
)
VERSION_GATE = (
    r"^backend 'nemotron_diffusion' needs transformers 5\.0\.x \(found {shown}\); "
    r"run it from the separate transformers-5 environment, never by changing the default "
    r"AR stack$"
)
MISSING = object()


def _hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _combined_digest(folder: Path) -> str:
    """The documented tokenizer digest, recomputed from the files present."""
    present = {
        name: _hex((folder / name).read_bytes())
        for name in TOKENIZER_FILES
        if (folder / name).is_file()
    }
    payload = json.dumps(present, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + _hex(payload)


def _git_hash_object(data: bytes, cwd: Path) -> str:
    """Git's own blob ID of ``data`` (an oracle independent of the adapter)."""
    git = shutil.which("git")
    if git is None:
        blocked("git is not installed")
    result = subprocess.run(
        [git, "hash-object", "--stdin"], input=data, capture_output=True, check=True, cwd=cwd
    )
    return result.stdout.decode("ascii").strip()


def _pin_fixture_tokenizer(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """Point the tokenizer pins at the fixture files (the released ones are not staged)."""
    shas = {
        name: _hex((folder / name).read_bytes())
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    }
    blob = _git_hash_object((folder / "chat_template.jinja").read_bytes(), folder)
    monkeypatch.setattr(nemotron_adapter, "RELEASED_TOKENIZER_SHA256", MappingProxyType(shas))
    monkeypatch.setattr(nemotron_adapter, "RELEASED_CHAT_TEMPLATE_GIT_BLOB", blob)


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the backend tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _save_state(model, folder: Path, *, drop=(), extra=None) -> Path:
    from safetensors.torch import save_file

    state = {
        name: tensor.detach().clone().contiguous()
        for name, tensor in model.state_dict().items()
        if name not in drop
    }
    state.update(extra or {})
    folder.mkdir(parents=True, exist_ok=True)
    save_file(state, str(folder / "model.safetensors"))
    return folder


def _without(token: str) -> dict[str, int]:
    return {name: index for name, index in SPECIAL_TOKENS.items() if name != token}


# ----------------------------------------------------------- version and folders


@pytest.mark.parametrize(("found", "shown"), [((4, 57), "4.57"), (None, "none"), ((5, 2), "5.2")])
def test_an_unsupported_transformers_fails_before_any_file_is_read(
    monkeypatch, tmp_path, found, shown
):
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: found)
    # The folders do not exist: the version check must come first.
    absent = str(tmp_path / "absent")
    raw = {"code_dir": absent, "weights_dir": absent}
    message = VERSION_GATE.format(shown=re.escape(shown))
    with pytest.raises(ImportError, match=message):
        create_backend(parse_options(raw), preset=PRESET)
    with pytest.raises(ImportError, match=message):
        factory.create_language_backend("nemotron_diffusion", raw, preset=PRESET)
    with pytest.raises(ImportError, match=message):
        _create_backend_from_model(
            parse_options(raw), preset=PRESET, model=torch.nn.Linear(2, 2), codec=None
        )


def test_arguments_and_folders_are_checked_before_the_code_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(nemotron_code, "transformers_version", lambda: (5, 0))
    with pytest.raises(TypeError, match="^options must be NemotronOptions; got dict$"):
        create_backend({"precision": "float32"}, preset=PRESET)
    with pytest.raises(ValueError, match="^preset must be a nonempty string$"):
        create_backend(parse_options({}), preset="")
    contradiction = r"^dtype torch\.float32 contradicts backend_options\.precision 'bfloat16'$"
    with pytest.raises(ValueError, match=contradiction):
        create_backend(parse_options({}), preset=PRESET, dtype=torch.float32)
    with pytest.raises(ValueError, match=contradiction):
        factory.create_language_backend(
            "nemotron_diffusion", {}, preset=PRESET, dtype=torch.float32
        )
    with pytest.raises(
        ValueError,
        match=r"^nemotron_diffusion needs backend_options\.code_dir; set PRISM_NEMOTRON_CODE_DIR "
        r"to the local folder \(nothing is downloaded\)$",
    ):
        create_backend(parse_options({}), preset=PRESET)
    with pytest.raises(
        FileNotFoundError,
        match=r"^nemotron_diffusion backend_options\.code_dir is not a folder "
        r"\(PRISM_NEMOTRON_CODE_DIR\)$",
    ):
        create_backend(parse_options({"code_dir": str(tmp_path / "absent")}), preset=PRESET)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(
        FileNotFoundError,
        match=r"^pinned Nemotron file configuration_nemotron_labs_diffusion\.py is missing "
        "from the code folder$",
    ):
        create_backend(parse_options({"code_dir": str(empty)}), preset=PRESET)


def test_the_weights_folder_must_hold_the_pinned_tokenizer_files(tmp_path):
    code_dir = code_dir_or_skip()
    base = {"code_dir": code_dir, "precision": "float32"}
    with pytest.raises(
        ValueError,
        match=r"^nemotron_diffusion needs backend_options\.weights_dir; "
        r"set PRISM_NEMOTRON_WEIGHTS_DIR to the local folder \(nothing is downloaded\)$",
    ):
        create_backend(parse_options(base), preset=PRESET)
    with pytest.raises(
        FileNotFoundError,
        match=r"^nemotron_diffusion backend_options\.weights_dir is not a folder "
        r"\(PRISM_NEMOTRON_WEIGHTS_DIR\)$",
    ):
        create_backend(
            parse_options({**base, "weights_dir": str(tmp_path / "absent")}), preset=PRESET
        )
    weights = tmp_path / "weights"
    weights.mkdir()
    options = parse_options({**base, "weights_dir": str(weights)})
    staged = f"stage the files of {REPO_ID}@{REVISION} there first (nothing is downloaded)"
    with pytest.raises(
        FileNotFoundError,
        match=r"^nemotron_diffusion tokenizer file tokenizer\.json is missing from the weights "
        f"folder; {re.escape(staged)}$",
    ):
        create_backend(options, preset=PRESET)
    write_tokenizer_files(weights)
    with pytest.raises(
        ValueError,
        match=f"^nemotron_diffusion tokenizer files differ from revision {REVISION}: "
        r"tokenizer\.json, tokenizer_config\.json, special_tokens_map\.json, "
        r"chat_template\.jinja$",
    ):
        create_backend(options, preset=PRESET)


def _released_settings_folder() -> Path:
    """The pinned code folder holding the revision's two settings files."""
    folder = Path(code_dir_or_skip(require_runtime=False))
    for name in RELEASED_SETTINGS_BLOBS:
        if not (folder / name).is_file():
            blocked(f"the pinned revision's {name} is not in PRISM_NEMOTRON_CODE_DIR")
    return folder


def test_the_released_settings_files_match_their_pins(tmp_path):
    folder = _released_settings_folder()
    for name, blob in RELEASED_SETTINGS_BLOBS.items():
        data = (folder / name).read_bytes()
        assert _git_hash_object(data, tmp_path) == blob
        assert nemotron_adapter.RELEASED_TOKENIZER_SHA256[name] == _hex(data)
    # The released settings pass the loader's consistency checks; the
    # released tokenizer.json and chat template are not staged here.
    weights = write_tokenizer_files(tmp_path / "weights")
    for name in RELEASED_SETTINGS_BLOBS:
        shutil.copyfile(folder / name, weights / name)
    codec = load_local_codec(weights)
    rendered = codec.render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert rendered == "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    with pytest.raises(
        ValueError, match=r"differ from revision \w+: tokenizer\.json, chat_template\.jinja$"
    ):
        verify_released_tokenizer_files(weights)


def test_every_tokenizer_file_is_pinned(monkeypatch, tmp_path):
    weights = write_tokenizer_files(tmp_path / "weights")
    _pin_fixture_tokenizer(monkeypatch, weights)
    verify_released_tokenizer_files(weights)
    for name, change in (
        ("tokenizer.json", b" "),
        ("tokenizer_config.json", b" "),
        ("special_tokens_map.json", b" "),
        ("chat_template.jinja", b"\n"),
    ):
        changed = tmp_path / f"changed-{name}"
        shutil.copytree(weights, changed)
        (changed / name).write_bytes((weights / name).read_bytes() + change)
        with pytest.raises(
            ValueError, match=f"differ from revision {REVISION}: {re.escape(name)}$"
        ):
            verify_released_tokenizer_files(changed)
        (changed / name).unlink()
        with pytest.raises(
            FileNotFoundError, match=f"^nemotron_diffusion tokenizer file {re.escape(name)} is "
        ):
            verify_released_tokenizer_files(changed)


def test_the_checked_bytes_build_the_codec_without_the_folder(monkeypatch, tmp_path):
    weights = write_tokenizer_files(tmp_path / "weights")
    _pin_fixture_tokenizer(monkeypatch, weights)
    digest = _combined_digest(weights)
    files = verify_released_tokenizer_files(weights)
    assert set(files) == set(TOKENIZER_FILES)
    assert all(files[name] == (weights / name).read_bytes() for name in TOKENIZER_FILES)
    with pytest.raises(TypeError):
        files["tokenizer.json"] = b""  # read-only
    loaded = load_local_codec(weights)
    shutil.rmtree(weights)
    codec = codec_from_files(files, expected_digest=digest)
    assert codec.digest == loaded.digest == digest
    prompt = [{"role": "user", "content": "hi"}]
    assert codec.render(prompt, add_generation_prompt=True) == loaded.render(
        prompt, add_generation_prompt=True
    )
    assert codec.encode("hi<|im_end|>") == loaded.encode("hi<|im_end|>")
    with pytest.raises(ValueError, match=r"^not nemotron_diffusion tokenizer files: config\.json$"):
        codec_from_files({**files, "config.json": b"{}"})
    with pytest.raises(
        TypeError,
        match=r"^nemotron_diffusion tokenizer file tokenizer\.json must be given as bytes$",
    ):
        codec_from_files({**files, "tokenizer.json": bytearray(files["tokenizer.json"])})
    without = {name: data for name, data in files.items() if name != "tokenizer_config.json"}
    with pytest.raises(
        FileNotFoundError, match=r"^nemotron_diffusion tokenizer file tokenizer_config\.json is "
    ):
        codec_from_files(without)


def test_a_file_replaced_after_the_check_is_never_used(monkeypatch, tmp_path):
    # create_backend reads each tokenizer file once; the pin check, the
    # optional digest pin and the codec all use those bytes. A file swapped
    # on disk right after the check changes nothing the backend uses.
    weights = write_tokenizer_files(tmp_path / "weights")
    _pin_fixture_tokenizer(monkeypatch, weights)
    checked = _combined_digest(weights)
    template = weights / "chat_template.jinja"
    swapped = CHATML_TEMPLATE.replace("assistant", "helper")
    check = nemotron_adapter.verify_released_tokenizer_files
    state = {"swap": False, "checks": 0}
    reads: dict[str, int] = {}
    read_bytes = Path.read_bytes

    def counted(path):
        if path.parent == weights:
            reads[path.name] = reads.get(path.name, 0) + 1
        return read_bytes(path)

    def check_then_swap(folder):
        files = check(folder)
        state["checks"] += 1
        if state["swap"]:
            template.write_text(swapped, encoding="utf-8")
        return files

    def build(*, swap, pin=None):
        template.write_text(CHATML_TEMPLATE, encoding="utf-8")
        state["swap"] = swap
        reads.clear()
        raw = {"weights_dir": str(weights)}
        if pin is not None:
            raw["tokenizer_digest"] = pin
        return create_backend(parse_options(raw), preset=PRESET)["codec"]

    monkeypatch.setattr(nemotron_adapter, "_build", lambda *a, **k: (None, {}, torch.float32))
    monkeypatch.setattr(nemotron_adapter, "load_local_model", lambda *a, **k: None)
    monkeypatch.setattr(nemotron_adapter, "NemotronDiffusionBackend", lambda **parts: parts)
    monkeypatch.setattr(nemotron_adapter, "verify_released_tokenizer_files", check_then_swap)
    monkeypatch.setattr(Path, "read_bytes", counted)
    prompt = [{"role": "user", "content": "hi"}]
    native = "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    # Unchanged files load, each read once.
    assert build(swap=False, pin=checked).render(prompt, add_generation_prompt=True) == native
    assert reads == dict.fromkeys(TOKENIZER_FILES, 1)
    # The swap lands after the check; the codec still has the checked bytes.
    codec = build(swap=True)
    assert template.read_text(encoding="utf-8") == swapped
    assert reads == dict.fromkeys(TOKENIZER_FILES, 1)
    assert codec.digest == checked
    assert codec.render(prompt, add_generation_prompt=True) == native
    # A fresh read sees the swap: the pins reject it and its digest differs.
    with pytest.raises(
        ValueError, match=f"differ from revision {REVISION}: chat_template\\.jinja$"
    ):
        check(weights)
    replaced = _combined_digest(weights)
    assert replaced != checked
    # The digest pin is checked against the same bytes as the pins.
    assert build(swap=True, pin=checked).digest == checked
    with pytest.raises(
        ValueError,
        match=f"^nemotron_diffusion tokenizer files hash to {checked}, not the expected {replaced}$",
    ):
        build(swap=True, pin=replaced)
    assert state["checks"] == 4


def test_the_git_blob_id_matches_git(tmp_path):
    for data in (b"", b"{{ bos_token }}", CHATML_TEMPLATE.encode("utf-8"), bytes(range(256))):
        assert nemotron_adapter._git_blob_id(data) == _git_hash_object(data, tmp_path)


def test_missing_released_settings_files_block_the_pin_comparison(monkeypatch, tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("PRISM_NEMOTRON_CODE_DIR", str(code))
    for name in RELEASED_SETTINGS_BLOBS:
        expect_blocked(
            monkeypatch,
            lambda: test_the_released_settings_files_match_their_pins(tmp_path / "run"),
            f"the pinned revision's {name} is not in PRISM_NEMOTRON_CODE_DIR",
        )
        (code / name).write_text("{}", encoding="utf-8")


def test_a_missing_git_blocks_the_blob_id_oracle(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name, *args, **kwargs: None)
    expect_blocked(
        monkeypatch, lambda: test_the_git_blob_id_matches_git(tmp_path), "git is not installed"
    )


def test_create_backend_reads_only_local_pinned_files(monkeypatch, tmp_path):
    code_dir = code_dir_or_skip()
    code = released_code_or_skip()
    weights = write_tokenizer_files(tmp_path / "weights")
    _pin_fixture_tokenizer(monkeypatch, weights)
    _forbid_network(monkeypatch)
    raw = {"code_dir": code_dir, "weights_dir": str(weights), "precision": "float32"}
    options = parse_options(raw)
    wrong = "sha256:" + "0" * 64
    with pytest.raises(
        ValueError,
        match=f"^nemotron_diffusion tokenizer files hash to {_combined_digest(weights)}, "
        f"not the expected {wrong}$",
    ):
        create_backend(parse_options({**raw, "tokenizer_digest": wrong}), preset=PRESET)
    missing = (
        r"^nemotron_diffusion weights file model\.safetensors is missing from the weights "
        f"folder; stage {re.escape(REPO_ID)}@{REVISION} there first "
        r"\(nothing is downloaded\)$"
    )
    with pytest.raises(FileNotFoundError, match=missing):
        create_backend(options, preset=PRESET)
    pinned = parse_options({**raw, "tokenizer_digest": _combined_digest(weights)})
    with pytest.raises(FileNotFoundError, match=missing):
        create_backend(pinned, preset=PRESET)
    (weights / "config.json").write_text(json.dumps({"model_type": "ministral3"}))
    with pytest.raises(
        ValueError, match=r"^the weights folder's config\.json is not the pinned revision's$"
    ):
        create_backend(options, preset=PRESET)
    shutil.copyfile(Path(code_dir) / "config.json", weights / "config.json")
    with pytest.raises(FileNotFoundError, match=missing):
        create_backend(options, preset=PRESET)
    # A checkpoint of another shape never loads into the pinned 14B layout.
    _save_state(tiny_model(code), weights)
    with pytest.raises(RuntimeError) as caught:
        create_backend(options, preset=PRESET)
    message = str(caught.value)
    assert 'Missing key(s) in state_dict: "encoder.layers.2.' in message
    assert "size mismatch for encoder.embed_tokens.weight" in message


# ------------------------------------------------------------ released config


def _pinned_configs() -> tuple[dict, dict]:
    folder = code_dir_or_skip(require_runtime=False)
    return (
        nemotron_code.read_pinned_json(folder, "config.json"),
        nemotron_code.read_pinned_json(folder, "generation_config.json"),
    )


def test_the_pinned_configuration_is_the_released_text_checkpoint():
    config, generation = _pinned_configs()
    verify_released_config(config, generation)
    verify_released_config(config)
    assert config["architectures"] == ["NemotronLabsDiffusionModel"]
    assert config["model_type"] == "nemotron_labs_diffusion"
    assert config["auto_map"]["AutoModel"].endswith(".NemotronLabsDiffusionModel")
    shape = ("num_hidden_layers", "hidden_size", "block_size", "vocab_size")
    assert tuple(config[key] for key in shape) == (40, 5120, 32, 131072)
    tokens = ("mask_token_id", "eos_token_id", "bos_token_id")
    assert tuple(config[key] for key in tokens) == (100, 11, 1)
    assert config["dlm_paradigm"] == "bidirectional"
    assert (generation["eos_token_id"], generation["bos_token_id"]) == (11, 1)


@pytest.mark.parametrize(
    ("key", "value", "problem"),
    [
        pytest.param(
            "architectures",
            ["NemotronLabsDiffusionVLModel"],
            "architectures is ['NemotronLabsDiffusionVLModel'], not ['NemotronLabsDiffusionModel']",
            id="architecture",
        ),
        pytest.param(
            "model_type",
            "ministral3",
            "model_type is 'ministral3', not 'nemotron_labs_diffusion'",
            id="model-type",
        ),
        pytest.param(
            "auto_map",
            {"AutoModel": "modeling_nemotron_labs_diffusion.NemotronLabsDiffusionVLModel"},
            "auto_map.AutoModel is "
            "'modeling_nemotron_labs_diffusion.NemotronLabsDiffusionVLModel', "
            "not the NemotronLabsDiffusionModel class",
            id="auto-map",
        ),
        pytest.param(
            "auto_map",
            MISSING,
            "auto_map.AutoModel is None, not the NemotronLabsDiffusionModel class",
            id="no-auto-map",
        ),
        pytest.param(
            "vision_config",
            {"hidden_size": 1024},
            "vision-language fields present (vision_config)",
            id="vision-config",
        ),
        pytest.param(
            "text_config", {}, "vision-language fields present (text_config)", id="text-config"
        ),
        pytest.param(
            "image_token_id",
            10,
            "vision-language fields present (image_token_id)",
            id="image-token",
        ),
        pytest.param("num_hidden_layers", 2, "num_hidden_layers is 2, not 40", id="layers"),
        pytest.param(
            "num_hidden_layers", 40.0, "num_hidden_layers is 40.0, not 40", id="float-layers"
        ),
        pytest.param("hidden_size", 4096, "hidden_size is 4096, not 5120", id="width"),
        pytest.param("block_size", 16, "block_size is 16, not 32", id="block"),
        pytest.param("vocab_size", 131073, "vocab_size is 131073, not 131072", id="vocab"),
        pytest.param("mask_token_id", 99, "mask_token_id is 99, not 100", id="mask"),
        pytest.param("mask_token_id", MISSING, "mask_token_id is None, not 100", id="no-mask"),
        pytest.param("mask_token_id", True, "mask_token_id is True, not 100", id="bool-mask"),
        pytest.param("eos_token_id", 2, "eos_token_id is 2, not 11", id="eos"),
        pytest.param("bos_token_id", 0, "bos_token_id is 0, not 1", id="bos"),
        pytest.param(
            "dlm_paradigm",
            "autoregressive",
            "dlm_paradigm is 'autoregressive', not 'bidirectional'",
            id="autoregressive",
        ),
        pytest.param(
            "dlm_paradigm", MISSING, "dlm_paradigm is None, not 'bidirectional'", id="no-paradigm"
        ),
    ],
)
def test_any_other_checkpoint_is_rejected(key, value, problem):
    config, generation = _pinned_configs()
    changed = dict(config)
    if value is MISSING:
        changed.pop(key)
    else:
        changed[key] = value
    with pytest.raises(ValueError) as caught:
        verify_released_config(changed, generation)
    assert str(caught.value) == (
        "not the pinned Nemotron-Labs-Diffusion-14B text checkpoint: " + problem
    )


@pytest.mark.parametrize(
    ("key", "value", "problem"),
    [
        ("eos_token_id", 2, "generation eos_token_id is 2, not 11"),
        ("eos_token_id", [11, 2], "generation eos_token_id is [11, 2], not 11"),
        ("eos_token_id", MISSING, "generation eos_token_id is None, not 11"),
        ("bos_token_id", 0, "generation bos_token_id is 0"),
    ],
)
def test_the_generation_config_must_end_turns_with_eos_only(key, value, problem):
    config, generation = _pinned_configs()
    changed = dict(generation)
    if value is MISSING:
        changed.pop(key)
    else:
        changed[key] = value
    with pytest.raises(ValueError) as caught:
        verify_released_config(config, changed)
    assert str(caught.value) == (
        "not the pinned Nemotron-Labs-Diffusion-14B text checkpoint: " + problem
    )
    verify_released_config(config, {**generation, "eos_token_id": [11]})


def test_every_configuration_problem_is_named_at_once():
    config, _ = _pinned_configs()
    changed = {**config, "vision_config": {}, "num_hidden_layers": 2, "mask_token_id": 99}
    with pytest.raises(ValueError) as caught:
        verify_released_config(changed)
    assert str(caught.value) == (
        "not the pinned Nemotron-Labs-Diffusion-14B text checkpoint: "
        "vision-language fields present (vision_config); num_hidden_layers is 2, not 40; "
        "mask_token_id is 99, not 100"
    )


# ------------------------------------------------------------------ tokenizer


def test_the_fixture_tokenizer_round_trips_without_implicit_specials(tmp_path):
    codec = fixture_codec(tmp_path)
    for token, index in {**SPECIAL_TOKENS, **PLAIN_TOKENS}.items():
        assert codec.token_id(token) == index
    assert codec.special_ids == frozenset({0, 1, 2, 10, 11, 100})
    assert codec.encode("hi there") == expected_ids("hi there")
    assert codec.encode("<|im_start|>user\nhi<|im_end|>") == expected_ids(
        "<|im_start|>", "user\nhi", "<|im_end|>"
    )
    assert codec.encode("<think>a</think>") == expected_ids("<think>", "a", "</think>")
    ids = expected_ids("<s>", "hi", "<|im_end|>")
    assert codec.decode(ids, skip_special=True) == "hi"
    assert codec.decode(ids, skip_special=False) == "<s>hi<|im_end|>"
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert codec.render(messages, add_generation_prompt=False) == (
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n"
    )
    assert codec.render(messages[:1], add_generation_prompt=True) == (
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    )
    verify_codec(codec, vocab_size=128)


def test_the_digest_covers_every_tokenizer_file(tmp_path):
    folder = write_tokenizer_files(tmp_path / "base")
    base = load_local_codec(folder).digest
    assert base == _combined_digest(folder)
    assert load_local_codec(folder, expected_digest=base).digest == base
    seen = {base}
    # Appended whitespace changes the bytes but not what the files mean.
    for name in TOKENIZER_FILES:
        changed = tmp_path / f"changed-{name}"
        shutil.copytree(folder, changed)
        (changed / name).write_bytes((folder / name).read_bytes() + b"\n")
        digest = load_local_codec(changed).digest
        assert digest == _combined_digest(changed)
        assert digest not in seen
        seen.add(digest)
        with pytest.raises(
            ValueError,
            match=f"^nemotron_diffusion tokenizer files hash to {digest}, not the expected {base}$",
        ):
            load_local_codec(changed, expected_digest=base)
    no_map = tmp_path / "no-map"
    shutil.copytree(folder, no_map)
    (no_map / "special_tokens_map.json").unlink()
    digest = load_local_codec(no_map).digest
    assert digest == _combined_digest(no_map)
    assert digest not in seen


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer_config.json"])
def test_a_missing_tokenizer_file_is_named(tmp_path, name):
    folder = write_tokenizer_files(tmp_path)
    (folder / name).unlink()
    with pytest.raises(
        FileNotFoundError,
        match=f"^nemotron_diffusion tokenizer file {re.escape(name)} is missing from the "
        r"weights folder; stage the pinned tokenizer files there \(nothing is downloaded\)$",
    ):
        load_local_codec(folder)


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param(
            {"settings": {**TOKENIZER_CONFIG, "add_bos_token": True}},
            "tokenizer_config.json sets add_bos_token; the chat template alone must place "
            "BOS and end-of-turn tokens",
            id="adds-bos",
        ),
        pytest.param(
            {"settings": {**TOKENIZER_CONFIG, "add_eos_token": True}},
            "tokenizer_config.json sets add_eos_token; the chat template alone must place "
            "BOS and end-of-turn tokens",
            id="adds-eos",
        ),
        pytest.param(
            {"settings": {**TOKENIZER_CONFIG, "chat_template": "{{ bos_token }}"}},
            "chat_template.jinja and the chat_template setting disagree; keep one template",
            id="two-templates",
        ),
        pytest.param(
            {"template": None},
            "no chat template: expected chat_template.jinja in the weights folder",
            id="no-template",
        ),
        pytest.param(
            {"template": " \n "},
            "no chat template: expected chat_template.jinja in the weights folder",
            id="blank-template",
        ),
        pytest.param(
            {"special_tokens_map": {**SPECIAL_TOKENS_MAP, "eos_token": {"content": "</s>"}}},
            "eos_token differs between tokenizer_config.json and special_tokens_map.json",
            id="eos-mismatch",
        ),
        pytest.param(
            {"settings": {**TOKENIZER_CONFIG, "bos_token": 5}},
            "tokenizer setting 'bos_token' must be a token string; got 5",
            id="numeric-bos",
        ),
        pytest.param(
            {"special_tokens_map": {"unk_token": {"content": ""}}},
            "tokenizer setting 'unk_token' must be a token string; got ''",
            id="empty-unk",
        ),
    ],
)
def test_inconsistent_tokenizer_files_are_rejected(tmp_path, files, message):
    folder = write_tokenizer_files(tmp_path, **files)
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        load_local_codec(folder)


def test_the_settings_must_be_a_json_object(tmp_path):
    folder = write_tokenizer_files(tmp_path)
    (folder / "tokenizer_config.json").write_text("[]")
    with pytest.raises(ValueError, match=r"^tokenizer_config\.json must hold a JSON object$"):
        load_local_codec(folder)


def test_the_template_and_token_names_may_come_from_either_settings_file(tmp_path):
    expected = "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    messages = [{"role": "user", "content": "hi"}]
    in_settings = {**TOKENIZER_CONFIG, "chat_template": CHATML_TEMPLATE}
    for folder in (
        write_tokenizer_files(tmp_path / "settings-only", template=None, settings=in_settings),
        write_tokenizer_files(tmp_path / "both", settings=in_settings),
        write_tokenizer_files(
            tmp_path / "bos-from-map",
            settings={key: value for key, value in TOKENIZER_CONFIG.items() if key != "bos_token"},
        ),
    ):
        assert load_local_codec(folder).render(messages, add_generation_prompt=True) == expected


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param(
            {"special": {**_without("<|im_start|>"), "<|im_start|>": 9}},
            "tokenizer maps '<|im_start|>' to 9; the released ID is 10",
            id="moved-role",
        ),
        pytest.param(
            {"special": {**_without("<|im_end|>"), "<|im_end|>": 3}},
            "tokenizer maps '<|im_end|>' to 3; the released ID is 11",
            id="moved-eos",
        ),
        pytest.param(
            {"special": _without("<SPECIAL_100>")},
            "tokenizer maps '<SPECIAL_100>' to None; the released ID is 100",
            id="no-mask",
        ),
        pytest.param(
            {"special": _without("<SPECIAL_100>"), "plain": {**PLAIN_TOKENS, "<SPECIAL_100>": 100}},
            "tokenizer does not treat '<SPECIAL_100>' as a special token",
            id="plain-mask",
        ),
        pytest.param(
            {"special": _without("<s>"), "plain": {**PLAIN_TOKENS, "<s>": 1}},
            "tokenizer does not treat '<s>' as a special token",
            id="plain-bos",
        ),
    ],
)
def test_the_codec_must_use_the_released_control_ids(tmp_path, files, message):
    codec = fixture_codec(tmp_path, **files)
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        verify_codec(codec, vocab_size=128)


def test_special_ids_must_fit_the_vocabulary_and_the_digest_must_be_sha256(tmp_path):
    codec = fixture_codec(tmp_path)
    verify_codec(codec, vocab_size=101)
    with pytest.raises(
        ValueError, match=r"^a special token ID is outside the model vocabulary \(100\)$"
    ):
        verify_codec(codec, vocab_size=100)
    for digest in ("md5:0", None):
        stub = SimpleNamespace(
            digest=digest, token_id=codec.token_id, special_ids=codec.special_ids
        )
        with pytest.raises(
            ValueError, match="^the tokenizer digest must be a 'sha256:<hex>' string$"
        ):
            verify_codec(stub, vocab_size=128)


# ---------------------------------------------------------------- local load


def test_local_weights_load_strictly_into_the_released_class(tmp_path):
    code = released_code_or_skip()
    reference = tiny_model(code, seed=3)
    _save_state(reference, tmp_path)
    loaded = load_local_model(code, tiny_config(code).to_dict(), tmp_path, dtype=torch.float32)
    assert type(loaded) is code.model_class
    assert loaded is not reference
    assert not loaded.training
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    expected, found = reference.state_dict(), loaded.state_dict()
    assert found.keys() == expected.keys()
    for name, tensor in expected.items():
        assert found[name].dtype == torch.float32, name
        assert torch.equal(found[name], tensor), name
    buffers = dict(loaded.named_buffers())
    assert buffers.keys() == dict(reference.named_buffers()).keys()
    for name, tensor in reference.named_buffers():
        assert not buffers[name].is_meta, name
        assert torch.equal(buffers[name], tensor), name
    ids = torch.tensor([expected_ids("<s>", "<|im_start|>", "user\nhi there")])
    with torch.no_grad():
        want = reference(input_ids=ids, output_last_hidden_states_only=True).last_hidden_state
        got = loaded(input_ids=ids, output_last_hidden_states_only=True).last_hidden_state
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_bf16_loading_casts_parameters_and_keeps_fp32_rotary_tables(tmp_path):
    code = released_code_or_skip()
    reference = tiny_model(code, seed=4)
    _save_state(reference, tmp_path)
    loaded = load_local_model(code, tiny_config(code).to_dict(), tmp_path, dtype=torch.bfloat16)
    assert {parameter.dtype for parameter in loaded.parameters()} == {torch.bfloat16}
    for name, tensor in reference.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor.to(torch.bfloat16)), name
    inv_freq = loaded.encoder.rotary_emb.inv_freq
    assert inv_freq.dtype == torch.float32
    assert torch.equal(inv_freq, reference.encoder.rotary_emb.inv_freq)


def test_checkpoint_keys_must_match_exactly(tmp_path):
    code = released_code_or_skip()
    config = tiny_config(code).to_dict()
    missing = _save_state(tiny_model(code), tmp_path / "missing", drop=("encoder.norm.weight",))
    with pytest.raises(
        RuntimeError, match=r'Missing key\(s\) in state_dict: "encoder\.norm\.weight"'
    ):
        load_local_model(code, config, missing, dtype=torch.float32)
    extra = _save_state(
        tiny_model(code), tmp_path / "extra", extra={"encoder.extra.weight": torch.zeros(2)}
    )
    with pytest.raises(
        RuntimeError, match=r'Unexpected key\(s\) in state_dict: "encoder\.extra\.weight"'
    ):
        load_local_model(code, config, extra, dtype=torch.float32)


def test_a_local_config_json_must_be_the_pinned_one(tmp_path):
    code_dir = code_dir_or_skip()
    code = released_code_or_skip()
    reference = tiny_model(code, seed=5)
    _save_state(reference, tmp_path)
    config = tiny_config(code).to_dict()
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(
        ValueError, match=r"^the weights folder's config\.json is not the pinned revision's$"
    ):
        load_local_model(code, config, tmp_path, dtype=torch.float32)
    # The pinned bytes pass; the model is still built from the given config.
    shutil.copyfile(Path(code_dir) / "config.json", tmp_path / "config.json")
    loaded = load_local_model(code, config, tmp_path, dtype=torch.float32)
    assert torch.equal(loaded.encoder.embed_tokens.weight, reference.encoder.embed_tokens.weight)


# ---------------------------------------------------------- identity and wiring


def _implementation_digest() -> str:
    record = {
        "revision": REVISION,
        "released_code": RELEASED_CODE,
        "released_config": RELEASED_CONFIG,
        "prism": {
            name: _hex((REPO / "src" / "backends" / name).read_bytes()) for name in PRISM_SOURCES
        },
    }
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + _hex(payload)


def test_the_implementation_digest_covers_the_pins_and_every_source():
    assert nemotron_adapter.implementation_digest() == _implementation_digest()


def test_the_identity_names_the_revision_tokenizer_and_sources(tmp_path):
    code_dir = Path(code_dir_or_skip())
    for name, expected in {**RELEASED_CODE, **RELEASED_CONFIG}.items():
        assert _hex((code_dir / name).read_bytes()) == expected, name
    backend = tiny_backend(tmp_path / "tokenizer")
    assert backend.identity == BackendIdentity(
        backend="nemotron_diffusion",
        preset=PRESET,
        model_id=f"{REPO_ID}:test-model",
        revision=REVISION,
        tokenizer_digest=_combined_digest(tmp_path / "tokenizer"),
        implementation_digest=_implementation_digest(),
        vocab_size=128,
        hidden_size=64,
        mask_token_id=100,
        eos_token_ids=(11,),
        contract_version=1,
    )
    assert backend.capabilities == BackendCapabilities(CAPABILITIES)
    assert isinstance(backend, LanguageBackend)
    assert type(backend.input_width) is int
    assert backend.input_width == 64
    assert not backend.module.training
    assert not any(parameter.requires_grad for parameter in backend.module.parameters())


def test_embed_tokens_uses_the_native_table(tmp_path):
    backend = tiny_backend(tmp_path)
    oracle = pristine_model()
    ids = torch.tensor([[1, 10, 100], [11, 20, 127]])
    rows = backend.embed_tokens(ids)
    assert rows.shape == (2, 3, 64)
    assert torch.equal(rows, oracle.encoder.embed_tokens.weight[ids])
    assert backend.embed_tokens(torch.zeros((0,), dtype=torch.long)).shape == (0, 64)
    with pytest.raises(ValueError, match="^token_ids must be a long tensor$"):
        backend.embed_tokens(ids.int())
    with pytest.raises(ValueError, match="^token_ids must be a long tensor$"):
        backend.embed_tokens([1, 2])
    for bad in (128, -1):
        with pytest.raises(ValueError, match=r"^token_ids must lie in \[0, 128\)$"):
            backend.embed_tokens(torch.tensor([1, bad]))


class _StubBackend:
    """A conforming stand-in returned by a recording ``create_backend``."""

    module = torch.nn.Identity()
    input_width = 64
    capabilities = BackendCapabilities(CAPABILITIES)

    def __init__(self) -> None:
        self.identity = BackendIdentity(
            backend="nemotron_diffusion",
            preset=PRESET,
            model_id="stub",
            revision=REVISION,
            tokenizer_digest="sha256:" + "1" * 64,
            implementation_digest="sha256:" + "2" * 64,
            vocab_size=128,
            hidden_size=64,
            mask_token_id=100,
            eos_token_ids=(11,),
        )

    def embed_tokens(self, token_ids):
        raise AssertionError("not called")

    def compile(self, examples, *, mode, rng):
        raise AssertionError("not called")

    def training_terms(self, batch, *, rng):
        raise AssertionError("not called")

    def generate(self, prompts, options, *, rng):
        raise AssertionError("not called")

    def encode_context(self, context):
        raise AssertionError("not called")


def test_the_factory_builds_through_create_backend_only(monkeypatch):
    built = _StubBackend()
    calls = []

    def recorder(options, **kwargs):
        calls.append((options, kwargs))
        return built

    monkeypatch.setattr(nemotron_adapter, "create_backend", recorder)
    monkeypatch.setattr(
        nemotron_adapter,
        "_create_backend_from_model",
        lambda *args, **kwargs: pytest.fail("the factory reached the test-only hook"),
    )
    raw = {
        "code_dir": "staged/code",
        "weights_dir": "staged/weights",
        "precision": "float32",
        "sampling": {"threshold": 0.5},
    }
    device = torch.device("cpu")
    result = factory.create_language_backend(
        "nemotron_diffusion", raw, preset=PRESET, device=device, dtype=torch.float32
    )
    assert result is built
    assert calls == [
        (parse_options(raw), {"preset": PRESET, "device": device, "dtype": torch.float32})
    ]


def test_only_the_released_text_model_is_wrapped(tmp_path):
    code = released_code_or_skip()
    options = parse_options({"code_dir": code_dir_or_skip(), "precision": "float32"})
    codec = fixture_codec(tmp_path / "tokenizer")
    with pytest.raises(
        TypeError, match="^the model must be the released NemotronLabsDiffusionModel; got Linear$"
    ):
        _create_backend_from_model(options, preset=PRESET, model=torch.nn.Linear(2, 2), codec=codec)
    for overrides, problem in (
        ({"dlm_paradigm": "autoregressive"}, "dlm_paradigm is 'autoregressive'"),
        ({"mask_token_id": 99}, "mask_token_id is 99, not 100"),
        ({"eos_token_id": 2}, "eos_token_id is 2, not 11"),
        ({"bos_token_id": 0}, "bos_token_id is 0, not 1"),
        ({"vocab_size": 96}, "vocab_size 96 does not contain the mask ID"),
    ):
        with pytest.raises(
            ValueError, match="^" + re.escape(f"unsupported Nemotron model: {problem}") + "$"
        ):
            _create_backend_from_model(
                options, preset=PRESET, model=tiny_model(code, **overrides), codec=codec
            )
    with pytest.raises(ValueError) as caught:
        NemotronDiffusionBackend(
            options=options,
            preset=PRESET,
            code=code,
            model=tiny_model(code),
            codec=codec,
            model_id=REPO_ID,
            released_shape=True,
        )
    assert str(caught.value) == (
        "unsupported Nemotron model: num_hidden_layers is 2, not 40; hidden_size is 64, "
        "not 5120; block_size is 4, not 32; vocab_size is 128, not 131072"
    )
    moved = fixture_codec(tmp_path / "moved", special={**_without("<|im_end|>"), "<|im_end|>": 3})
    with pytest.raises(
        ValueError, match="^" + re.escape("tokenizer maps '<|im_end|>' to 3; the released ID is 11")
    ):
        _create_backend_from_model(options, preset=PRESET, model=tiny_model(code), codec=moved)
    with pytest.raises(
        ValueError,
        match=r"^dtype torch\.bfloat16 contradicts backend_options\.precision 'float32'$",
    ):
        _create_backend_from_model(
            options, preset=PRESET, model=tiny_model(code), codec=codec, dtype=torch.bfloat16
        )


def test_a_wrapped_model_is_frozen_in_eval_mode(tmp_path):
    code = released_code_or_skip()
    options = parse_options({"code_dir": code_dir_or_skip(), "precision": "float32"})
    model = tiny_model(code)
    model.train()
    model.requires_grad_(True)
    backend = _create_backend_from_model(
        options, preset=PRESET, model=model, codec=fixture_codec(tmp_path)
    )
    assert backend.module is model
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_selecting_nemotron_imports_no_other_adapter():
    script = textwrap.dedent(
        """
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        from src.backends import factory

        try:
            factory.create_language_backend("nemotron_diffusion", {}, preset="p")
        except (ImportError, ValueError) as error:
            message = str(error)
        else:
            raise SystemExit("built a backend without assets")
        roots = ("transformers", "tokenizers", "safetensors", "huggingface_hub")
        loaded = sorted(
            name
            for name in sys.modules
            if name.startswith("src.backends.") or name.split(".")[0] in roots
        )
        print(json.dumps({"message": message, "loaded": loaded}))
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-I", "-c", script, str(REPO)],
        capture_output=True,
        check=True,
        text=True,
        cwd=REPO,
        timeout=300,
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["message"].startswith(
        (
            "backend 'nemotron_diffusion' needs transformers 5.0.x (found ",
            "nemotron_diffusion needs backend_options.code_dir",
        )
    )
    loaded = set(report["loaded"])
    assert {"src.backends.nemotron_adapter", "src.backends.nemotron_options"} <= loaded
    assert not {name for name in loaded if name.startswith("src.backends.u2")}
    assert "src.backends.nemotron_generation" not in loaded
    assert "src.backends.nemotron_joint_sft" not in loaded
    assert not {name for name in loaded if not name.startswith("src.backends.")}
