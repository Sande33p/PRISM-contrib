"""Run identity of the ``nemotron_diffusion`` backend.

The record links to the backend identity and adds the resolved options, the
preset file's digest and the environment manifest. Expected records and
digests are written out here or recomputed from canonical JSON, never taken
from the adapter. Only the last test needs the released code.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import pytest
from src.backends import nemotron_adapter
from src.backends.execution import BackendIdentity
from src.backends.nemotron_adapter import (
    ENVIRONMENT_PACKAGES,
    RUN_IDENTITY_VERSION,
    NemotronRunIdentity,
    effective_options,
    environment_manifest,
    preset_digest,
    run_identity,
)
from src.backends.nemotron_options import NemotronOptions, SamplingOptions, parse_options
from tests.nemotron_text_fixture import PRESET, tiny_backend

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
PRESET_FILE = REPO / "src" / "conf" / "model" / f"{PRESET}.yaml"
OVERLAY = "requirements/nemotron-tf5.nodeps.txt"
IDENTITY = BackendIdentity(
    backend="nemotron_diffusion",
    preset=PRESET,
    model_id="nvidia/Nemotron-Labs-Diffusion-14B",
    revision="f8c3e2c078e193599b8882d965b1001c456ba738",
    tokenizer_digest="sha256:" + "1" * 64,
    implementation_digest="sha256:" + "2" * 64,
    vocab_size=131072,
    hidden_size=5120,
    mask_token_id=100,
    eos_token_ids=(11,),
)
PACKAGES = {
    "torch": "2.10.0+xpu",
    "transformers": "5.0.0",
    "tokenizers": "0.22.1",
    "safetensors": "0.7.0",
    "huggingface-hub": "1.32.0",
    "jinja2": "3.1.6",
}
ENVIRONMENT = {
    "python": "3.12.8",
    "packages": PACKAGES,
    "overlay": {"path": OVERLAY, "digest": "sha256:" + "3" * 64},
}
# Settings the record leaves out: folders name a machine, and the pin only
# checks the tokenizer digest the backend identity already records.
NOT_RECORDED = {"code_dir", "weights_dir", "tokenizer_digest"}


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _record(raw=None, *, identity=IDENTITY, environment=None):
    return run_identity(
        identity,
        parse_options(raw or {}),
        environment=ENVIRONMENT if environment is None else environment,
    )


def test_the_record_links_the_identity_and_adds_the_run_settings():
    linked = {field.name: getattr(IDENTITY, field.name) for field in dataclasses.fields(IDENTITY)}
    linked["eos_token_ids"] = [11]
    assert linked["contract_version"] == 1
    expected = {
        "run_identity_version": 1,
        "backend_identity": linked,
        "backend_identity_digest": _sha(_canonical(linked).encode("ascii")),
        "options": {
            "policy": "nemotron_masked_alignment",
            "precision": "bfloat16",
            "eps": 0.001,
            "diffusion_coefficient": 0.3,
            "sampling": {
                "block_length": 32,
                "threshold": 0.9,
                "temperature": 0.0,
                "causal_context": True,
                "use_cache": True,
            },
            "max_sequence_rows": 4096,
            "max_new_tokens": 512,
        },
        "preset_digest": _sha(PRESET_FILE.read_bytes()),
        "environment": ENVIRONMENT,
        "environment_digest": _sha(_canonical(ENVIRONMENT).encode("ascii")),
    }
    record = _record()
    assert RUN_IDENTITY_VERSION == 1
    assert record.as_dict() == expected
    assert record.payload == _canonical(expected)
    assert record.digest == _sha(record.payload.encode("ascii"))
    # The defaults of the parsed options are the preset's values.
    assert record == run_identity(IDENTITY, NemotronOptions(), environment=ENVIRONMENT)


def test_equal_settings_give_the_same_record():
    raw = {
        "policy": "nemotron_joint_sft",
        "eps": 0.01,
        "diffusion_coefficient": 1,
        "sampling": {"threshold": 1, "temperature": 0, "block_length": 16},
        "max_new_tokens": 256,
    }
    flipped = dict(reversed(list(raw.items())))
    flipped["sampling"] = dict(reversed(list(raw["sampling"].items())))
    flipped["diffusion_coefficient"] = 1.0
    flipped["sampling"]["threshold"] = 1.0
    environment = dict(reversed(list(ENVIRONMENT.items())))
    environment["packages"] = dict(reversed(list(PACKAGES.items())))
    first = _record(raw)
    second = _record(flipped, environment=environment)
    assert first == second
    assert first.payload == second.payload
    assert first.digest == second.digest
    assert hash(first) == hash(second)
    assert _record(raw) == first
    # Folders and the tokenizer pin are not settings of the run.
    elsewhere = {**raw, "code_dir": "code", "weights_dir": "weights"}
    elsewhere["tokenizer_digest"] = IDENTITY.tokenizer_digest
    assert _record(elsewhere) == first


def test_the_record_covers_every_setting():
    recorded = effective_options(NemotronOptions())
    fields = {field.name for field in dataclasses.fields(NemotronOptions)}
    assert set(recorded) == fields - NOT_RECORDED
    assert set(recorded["sampling"]) == {
        field.name for field in dataclasses.fields(SamplingOptions)
    }
    assert all(
        type(value) is float for value in (recorded["eps"], recorded["diffusion_coefficient"])
    )


@pytest.mark.parametrize(
    ("base", "changed"),
    [
        ({}, {"policy": "nemotron_joint_sft"}),
        (
            {"policy": "nemotron_joint_sft"},
            {"policy": "nemotron_joint_sft", "diffusion_coefficient": 0.5},
        ),
        ({}, {"precision": "float32"}),
        ({}, {"eps": 0.01}),
        ({}, {"sampling": {"threshold": 0.8}}),
        ({}, {"sampling": {"temperature": 0.7}}),
        ({}, {"sampling": {"block_length": 16}}),
        ({}, {"sampling": {"causal_context": False}}),
        ({}, {"sampling": {"use_cache": False}}),
        ({}, {"max_sequence_rows": 2048}),
        ({}, {"max_new_tokens": 256}),
    ],
    ids=[
        "policy",
        "coefficient",
        "precision",
        "eps",
        "threshold",
        "temperature",
        "block_length",
        "causal_context",
        "use_cache",
        "max_sequence_rows",
        "max_new_tokens",
    ],
)
def test_each_resolved_setting_changes_the_record(base, changed):
    before, after = _record(base).as_dict(), _record(changed).as_dict()
    assert before["options"] != after["options"]
    assert _record(base).digest != _record(changed).digest
    for part in ("backend_identity", "preset_digest", "environment", "environment_digest"):
        assert before[part] == after[part], part


def _environments():
    yield "python", {**ENVIRONMENT, "python": "3.12.9"}
    for name in PACKAGES:
        yield name, {**ENVIRONMENT, "packages": {**PACKAGES, name: PACKAGES[name] + ".post1"}}
        yield f"{name}-missing", {**ENVIRONMENT, "packages": {**PACKAGES, name: None}}
    yield "overlay", {**ENVIRONMENT, "overlay": {"path": OVERLAY, "digest": "sha256:" + "4" * 64}}
    yield "no-overlay", {**ENVIRONMENT, "overlay": {"path": OVERLAY, "digest": None}}


@pytest.mark.parametrize(("label", "environment"), list(_environments()))
def test_each_environment_pin_changes_the_record(label, environment):
    before, after = _record().as_dict(), _record(environment=environment).as_dict()
    assert after["environment"] == environment
    assert before["environment_digest"] != after["environment_digest"]
    assert _record().digest != _record(environment=environment).digest
    assert before["options"] == after["options"]


def test_the_manifest_reads_this_process(monkeypatch, tmp_path):
    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    overlay = REPO / OVERLAY
    expected = {
        "python": platform.python_version(),
        "packages": {name: installed(name) for name in PACKAGES},
        "overlay": {"path": OVERLAY, "digest": _sha(overlay.read_bytes())},
    }
    assert tuple(PACKAGES) == ENVIRONMENT_PACKAGES
    assert environment_manifest() == expected
    assert _canonical(environment_manifest()) == _canonical(expected)
    record = run_identity(IDENTITY, NemotronOptions())
    assert record.as_dict()["environment"] == expected
    # A different installed transformers is a different run.
    version = importlib.metadata.version

    def other_transformers(name):
        return "5.0.1" if name == "transformers" else version(name)

    monkeypatch.setattr(importlib.metadata, "version", other_transformers)
    assert environment_manifest()["packages"]["transformers"] == "5.0.1"
    assert run_identity(IDENTITY, NemotronOptions()).digest != record.digest
    monkeypatch.setattr(importlib.metadata, "version", version)
    # So is a different overlay file, or none.
    (tmp_path / "requirements").mkdir()
    monkeypatch.setattr(nemotron_adapter, "_REPOSITORY", tmp_path)
    assert environment_manifest()["overlay"] == {"path": OVERLAY, "digest": None}
    (tmp_path / OVERLAY).write_bytes(overlay.read_bytes() + b"# edited\n")
    changed = environment_manifest()["overlay"]["digest"]
    assert changed == _sha((tmp_path / OVERLAY).read_bytes())
    assert run_identity(IDENTITY, NemotronOptions()).digest != record.digest


def test_the_preset_digest_is_the_preset_file_hash(monkeypatch, tmp_path):
    assert preset_digest(PRESET) == _sha(PRESET_FILE.read_bytes())
    for name in (
        "",
        ".",
        "..",
        ".hidden",
        "missing_preset",
        f"../model/{PRESET}",
        f"model/{PRESET}",
    ):
        assert preset_digest(name) is None, name
    before = _record()
    other = dataclasses.replace(IDENTITY, preset="missing_preset")
    assert _record(identity=other).as_dict()["preset_digest"] is None
    # Editing the preset file changes the record.
    (tmp_path / f"{PRESET}.yaml").write_bytes(PRESET_FILE.read_bytes() + b"# edited\n")
    monkeypatch.setattr(nemotron_adapter, "_PRESET_FOLDER", tmp_path)
    after = _record()
    assert after.as_dict()["preset_digest"] == _sha((tmp_path / f"{PRESET}.yaml").read_bytes())
    assert after.digest != before.digest


def test_the_record_changes_with_the_linked_identity():
    for change in (
        {"tokenizer_digest": "sha256:" + "5" * 64},
        {"implementation_digest": "sha256:" + "6" * 64},
        {"model_id": "nvidia/Nemotron-Labs-Diffusion-14B:test-model"},
    ):
        other = dataclasses.replace(IDENTITY, **change)
        record = _record(identity=other).as_dict()
        assert record["backend_identity"] == {**_record().as_dict()["backend_identity"], **change}
        assert record["backend_identity_digest"] != _record().as_dict()["backend_identity_digest"]


def test_a_payload_must_be_a_canonical_record_of_this_version():
    record = _record()
    data = record.as_dict()
    data["options"]["eps"] = 0.5
    assert record.as_dict()["options"]["eps"] == 0.001  # a copy
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.payload = "{}"
    assert NemotronRunIdentity(record.payload) == record
    for payload, message in (
        ("not json", "must be JSON text"),
        (json.dumps(record.as_dict(), indent=1), "must be one canonical JSON object"),
        ("[1]", "must be one canonical JSON object"),
        (_canonical({**record.as_dict(), "run_identity_version": 2}), "must be version 1"),
        (_canonical({**record.as_dict(), "run_identity_version": True}), "must be version 1"),
    ):
        with pytest.raises(ValueError, match=message):
            NemotronRunIdentity(payload)
    with pytest.raises(ValueError, match="Out of range float values"):
        run_identity(IDENTITY, NemotronOptions(eps=float("nan")), environment=ENVIRONMENT)
    with pytest.raises(TypeError, match="not JSON serializable"):
        run_identity(IDENTITY, NemotronOptions(), environment={"python": object()})


def test_the_backend_records_its_run_identity(tmp_path):
    base = tiny_backend(tmp_path / "base")
    assert base.run_identity == run_identity(base.identity, base.options)
    record = base.run_identity.as_dict()
    assert record["backend_identity_digest"] == _sha(
        _canonical(dataclasses.asdict(base.identity)).encode("ascii")
    )
    assert record["preset_digest"] == _sha(PRESET_FILE.read_bytes())
    assert record["environment"] == environment_manifest()
    assert record["options"]["precision"] == "float32"
    for options in (
        {"policy": "nemotron_joint_sft"},
        {"policy": "nemotron_joint_sft", "diffusion_coefficient": 0.5},
        {"sampling": {"threshold": 0.5, "temperature": 0.7}},
        {"max_new_tokens": 256},
    ):
        other = tiny_backend(tmp_path / "other", **options)
        assert other.identity == base.identity
        assert other.run_identity.digest != base.run_identity.digest, options
