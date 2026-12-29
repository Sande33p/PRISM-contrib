"""Synthetic tests for the U2 engineering-test feature extractor (AION mocked).

A small fake AstroPRISM release, split CSV and Hugging Face AION cache are
built per test; the real AION package is never imported.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from src.backends.u2_native import PROVENANCE_FIELDS
from src.training import u2_projector_engtest as engtest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "u2_engtest" / "extract_aion_spectrum_features.py"
ROSTER, LENGTH, TOKENS = 8, 16, 5
SPLITS = ("fit", "fit", "development", "fit", "validation", "fit", "test", "development")
REVISION = "a" * 40


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("u2_engtest_extract_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@dataclass
class FakeSpectrum:
    flux: torch.Tensor
    ivar: torch.Tensor
    mask: torch.Tensor
    wavelength: torch.Tensor
    token_key = "tok_spectrum_desi"


class FakeCodec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def encode(self, spectrum):
        return (spectrum.flux[:, :TOKENS] > 0).long() + spectrum.mask[:, :TOKENS].long()


class FakeAion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            table = torch.nn.Embedding(3, 768)
        self.encoder_embeddings = torch.nn.ModuleDict({FakeSpectrum.token_key: table})
        self.encoder = torch.nn.Identity()
        self.encoder_norm = torch.nn.Identity()
        self.decoder_proj_context = torch.nn.Identity()

    def encode(self, inputs, *, num_encoder_tokens):
        assert num_encoder_tokens == TOKENS
        return self.encoder_embeddings[FakeSpectrum.token_key](inputs[FakeSpectrum.token_key])


def fake_loader(tool):
    def load(cache_dir, revision, device):
        return tool.AionRuntime(FakeAion(), FakeCodec(), FakeSpectrum, {"polymathic-aion": "0.0.2"})

    return load


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(tool, base: Path, *, mutate=None):
    """Write a fake release, split CSV and AION cache; return (paths, pins)."""
    dataset = base / "release"
    spectra = dataset / "assets" / "raw" / "spectra"
    spectra.mkdir(parents=True)
    (dataset / "data" / "spectrum_caption").mkdir(parents=True)
    (dataset / "metadata").mkdir()
    generator = np.random.default_rng(0)
    arrays = {
        "flux": generator.standard_normal((ROSTER, LENGTH)).astype("<f4"),
        "ivar": generator.uniform(0.1, 2.0, (ROSTER, LENGTH)).astype("<f4"),
        "mask": generator.uniform(size=(ROSTER, LENGTH)) < 0.2,
        "wavelength": np.tile(np.linspace(3600, 9800, LENGTH, dtype="<f4"), (ROSTER, 1)),
    }
    rows = [
        {
            "candidate_index": str(index),
            "provabgs_object_id": str(39600000000000000 + index),
            "legacy_dr10_object_id": f"dr10-{index}",
            "group_id": f"g{index // 2}",
            "original_split_reconstructed": "train"
            if SPLITS[index] in ("fit", "development")
            else SPLITS[index],
            "p3_split_proposed": SPLITS[index],
            "admission": "hold",
        }
        for index in range(ROSTER)
    ]
    captions = []
    for index in range(ROSTER):
        if rows[index]["original_split_reconstructed"] != "train":
            continue
        captions.append(
            {
                "candidate_index": index,
                "paired_targetid": 39600000000000000 + index,
                "caption_object_id": f"dr10-{index}",
                "source_group_id": f"g{index // 2}",
                "split": "train",
                "caption": f"  Synthetic caption number {index}.  ",
                "caption_status": "accepted",
                "review_status": "accepted",
                "reviewed": True,
                "dataset_ready": True,
                "training_allowed": True,
                "role": "alignment_training",
                "raw_array_index": index,
            }
        )
    roster = [
        {
            "candidate_index": index,
            "paired_targetid": 39600000000000000 + index,
            "caption_object_id": f"dr10-{index}",
            "split": rows[index]["original_split_reconstructed"],
            "source_group_id": f"g{index // 2}",
        }
        for index in range(ROSTER)
    ]
    state = {"arrays": arrays, "rows": rows, "captions": captions, "roster": roster}
    if mutate is not None:
        mutate(state)
    for name, relative in tool.SPECTRUM_FILES.items():
        np.save(dataset / relative, state["arrays"][name])
    pq.write_table(pa.Table.from_pylist(state["captions"]), dataset / tool.CAPTIONS_FILE)
    (dataset / tool.CANDIDATES_FILE).write_text(
        "".join(json.dumps(item) + "\n" for item in state["roster"])
    )
    listed = sorted([*tool.SPECTRUM_FILES.values(), tool.CAPTIONS_FILE, tool.CANDIDATES_FILE])
    hashes = {relative: sha((dataset / relative).read_bytes()) for relative in listed}
    (dataset / "SHA256SUMS").write_text(
        "".join(f"{hashes[relative]}  {relative}\n" for relative in listed)
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=tool.SPLIT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(state["rows"])
    split_csv = base / "split.csv"
    split_csv.write_text(buffer.getvalue())
    mapping = "".join(
        f"{row['candidate_index']}\t{row['group_id']}\t{row['original_split_reconstructed']}\n"
        for row in state["rows"]
    )

    cache = base / "hf-cache"
    repository = cache / "models--polymathic-ai--aion-base"
    (repository / "blobs").mkdir(parents=True)
    aion_files = {}
    for number, relative in enumerate(tool.AION_FILES):
        content = f"fake aion file {number}".encode()
        blob = repository / "blobs" / sha(content)
        blob.write_bytes(content)
        link = repository / "snapshots" / REVISION / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
        kind = tool.AION_FILES[relative][0]
        value = sha(content) if kind == "sha256" else tool.git_blob_sha1(blob)
        aion_files[relative] = (kind, value, len(content))
    pins = tool.Pins(
        sums_sha256=sha((dataset / "SHA256SUMS").read_bytes()),
        dataset_files=hashes,
        split_csv_sha256=sha(split_csv.read_bytes()),
        mapping_sha256=sha(mapping.encode()),
        roster_size=ROSTER,
        fit_count=SPLITS.count("fit"),
        development_count=SPLITS.count("development"),
        aion_files=aion_files,
        raw_length=LENGTH,
        tokens=TOKENS,
    )
    return {"dataset": dataset, "split_csv": split_csv, "cache": cache}, pins


def run_extract(tool, paths, pins, out, **changes):
    arguments = {
        "dataset_root": paths["dataset"],
        "split_csv": paths["split_csv"],
        "aion_cache_dir": paths["cache"],
        "aion_revision": REVISION,
        "output_dir": out,
        "device": "cpu",
        "batch_size": 3,
        "purpose": "engineering-test",
        "loader": fake_loader(tool),
        "pins": pins,
    }
    arguments.update(changes)
    return tool.extract(**arguments)


def test_committed_split_csv_matches_the_pri36_pins(tool):
    fit, summary = tool.read_split(TOOL.with_name(tool.SPLIT_CSV_NAME), tool.Pins())
    assert len(fit) == 416 and summary["count"] == 416
    assert summary["groups"] == 340
    assert summary["admission"] == {"hold": 646}
    assert {row["original_split_reconstructed"] for row in fit} == {"train"}


def test_committed_split_csv_has_a_disjoint_development_split(tool):
    csv_path = TOOL.with_name(tool.SPLIT_CSV_NAME)
    fit, _ = tool.read_split(csv_path, tool.Pins())
    development, summary = tool.read_split(csv_path, tool.Pins(), tool.HELDOUT_SPLIT)
    assert len(development) == 100 and summary["selected"] == "development"
    assert summary["count"] == 100 and summary["groups"] == 85
    assert {row["original_split_reconstructed"] for row in development} == {"train"}
    for column in ("candidate_index", "group_id"):
        assert not {row[column] for row in fit} & {row[column] for row in development}


@pytest.mark.parametrize("split", ["test", "validation", "hold", ""])
def test_only_fit_and_development_are_selectable(tool, tmp_path, split):
    paths, pins = build(tool, tmp_path)
    with pytest.raises(tool.ExtractRefused, match="split must be one of"):
        tool.read_split(paths["split_csv"], pins, split)
    with pytest.raises(tool.ExtractRefused, match="split must be one of"):
        tool.check_inputs(
            dataset_root=paths["dataset"],
            split_csv=paths["split_csv"],
            split=split,
            purpose="engineering-test",
            pins=pins,
        )
    out = tmp_path / "features"
    with pytest.raises(tool.ExtractRefused, match="split must be one of"):
        run_extract(tool, paths, pins, out, split=split)
    assert not out.exists()


def test_development_features_are_disjoint_from_fit(tool, tmp_path):
    paths, pins = build(tool, tmp_path)
    fit = run_extract(tool, paths, pins, tmp_path / "fit")
    held = run_extract(tool, paths, pins, tmp_path / "held", split="development")
    assert held["split"]["selected"] == "development" and fit["split"]["selected"] == "fit"
    assert held["counts"]["samples"] == 2 and held["feature_identity"] == fit["feature_identity"]
    digest = engtest.sha256_file(tmp_path / "held" / "manifest.json")
    features = engtest.load_feature_set(tmp_path / "held", expected_manifest_sha256=digest)
    assert [item["candidate_index"] for item in features.samples] == [2, 7]
    assert features.samples[1]["caption"] == "Synthetic caption number 7."


def listing(base: Path) -> list[str]:
    return sorted(str(path.relative_to(base)) for path in base.rglob("*"))


def test_check_inputs_counts_and_writes_nothing(tool, tmp_path):
    paths, pins = build(tool, tmp_path)
    before = listing(tmp_path)
    common = {
        "dataset_root": paths["dataset"],
        "split_csv": paths["split_csv"],
        "purpose": "engineering-test",
        "pins": pins,
    }
    assert tool.check_inputs(**common) == {"split": "fit", "count": 4, "groups": 3, "captions": 4}
    assert tool.check_inputs(**common, split="development") == {
        "split": "development",
        "count": 2,
        "groups": 2,
        "captions": 2,
    }
    assert listing(tmp_path) == before
    with pytest.raises(tool.ExtractRefused, match="purpose"):
        tool.check_inputs(**{**common, "purpose": "science"})


def poison_development_flux(state):
    state["arrays"]["flux"][7, 2] = np.inf


def poison_development_caption(state):
    state["captions"] = [item for item in state["captions"] if item["candidate_index"] != 2]


@pytest.mark.parametrize("mutate", [poison_development_flux, poison_development_caption])
def test_check_inputs_checks_only_the_chosen_split(tool, tmp_path, mutate):
    paths, pins = build(tool, tmp_path, mutate=mutate)
    common = {
        "dataset_root": paths["dataset"],
        "split_csv": paths["split_csv"],
        "purpose": "engineering-test",
        "pins": pins,
    }
    assert tool.check_inputs(**common)["count"] == 4
    with pytest.raises(tool.ExtractRefused):
        tool.check_inputs(**common, split="development")


def test_cli_check_inputs_prints_counts_only(tool, tmp_path, capsys):
    paths, pins = build(tool, tmp_path)
    before = listing(tmp_path)
    common = ["--dataset-root", str(paths["dataset"]), "--split-csv", str(paths["split_csv"])]
    status = tool.main(
        [*common, "--split", "development", "--check-inputs", "--purpose", "engineering-test"],
        pins=pins,
    )
    lines = capsys.readouterr().out.splitlines()
    assert status == 0 and len(lines) == 1
    assert json.loads(lines[0]) == {
        "status": "checked",
        "split": "development",
        "count": 2,
        "groups": 2,
        "captions": 2,
    }
    assert "caption number" not in lines[0] and "dr10-" not in lines[0]
    assert listing(tmp_path) == before
    with pytest.raises(SystemExit) as raised:
        tool.main([*common, "--purpose", "engineering-test"], pins=pins)
    assert raised.value.code == 2
    with pytest.raises(SystemExit) as raised:
        tool.main([*common, "--split", "test", "--check-inputs", "--purpose", "x"], pins=pins)
    assert raised.value.code == 2


def test_extracted_features_load_in_the_trainer(tool, tmp_path):
    paths, pins = build(tool, tmp_path)
    out = tmp_path / "features"
    manifest = run_extract(tool, paths, pins, out)
    assert manifest["counts"]["samples"] == 4 and manifest["scientific_claim"] == "none"
    digest = engtest.sha256_file(out / "manifest.json")
    features = engtest.load_feature_set(out, expected_manifest_sha256=digest)
    assert [item["candidate_index"] for item in features.samples] == [0, 1, 3, 5]
    assert features.samples[0]["caption"] == "Synthetic caption number 0."
    assert features.rows == TOKENS
    prefix = features.prefix(1)
    assert set(prefix.provenance) == set(PROVENANCE_FIELDS)
    assert prefix.provenance["source_revision"] == "AstroPRISM@" + tool.DATASET_REVISION
    assert prefix.provenance["encoder_revision"].startswith("polymathic-ai/aion-base@" + REVISION)
    tokens = np.load(out / "codec_tokens.npy")
    expected = FakeAion().encoder_embeddings[FakeSpectrum.token_key].weight.detach().numpy()
    assert np.array_equal(features.features[2], expected[tokens[2]])
    again = run_extract(tool, paths, pins, tmp_path / "again")
    assert again["feature_identity"] == manifest["feature_identity"]
    for name in ("features.npy", "codec_tokens.npy", "samples.jsonl"):
        assert again["files"][name] == manifest["files"][name]


def poison_nan(state):
    state["arrays"]["flux"][1, 3] = np.nan


def poison_status(state):
    state["captions"][0]["caption_status"] = "rejected"


def poison_roster(state):
    state["roster"][3]["source_group_id"] = "elsewhere"


def poison_wavelength(state):
    state["arrays"]["wavelength"][0, 5] = state["arrays"]["wavelength"][0, 4]


@pytest.mark.parametrize(
    "case",
    [
        "sums_pin",
        "npy_bytes",
        "csv_bytes",
        "mapping",
        "status",
        "roster",
        "nan",
        "wavelength",
        "aion_bytes",
        "aion_escape",
        "purpose",
        "output_exists",
        "revision",
    ],
)
def test_extract_fails_closed(tool, tmp_path, case):
    mutate = {
        "status": poison_status,
        "roster": poison_roster,
        "nan": poison_nan,
        "wavelength": poison_wavelength,
    }.get(case)
    paths, pins = build(tool, tmp_path, mutate=mutate)
    out = tmp_path / "features"
    changes = {}
    if case == "sums_pin":
        pins = replace(pins, sums_sha256="0" * 64)
    elif case == "npy_bytes":
        path = paths["dataset"] / tool.SPECTRUM_FILES["ivar"]
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
    elif case == "csv_bytes":
        paths["split_csv"].write_text(paths["split_csv"].read_text().replace("hold", "open", 1))
    elif case == "mapping":
        pins = replace(pins, mapping_sha256="0" * 64)
    elif case == "aion_bytes":
        blob = next((paths["cache"] / "models--polymathic-ai--aion-base" / "blobs").iterdir())
        blob.write_bytes(b"tampered" + blob.read_bytes()[8:])
    elif case == "aion_escape":
        snapshot = paths["cache"] / "models--polymathic-ai--aion-base" / "snapshots" / REVISION
        link = snapshot / "config.json"
        outside = tmp_path / "outside.json"
        outside.write_bytes(link.resolve().read_bytes())
        link.unlink()
        link.symlink_to(outside)
    elif case == "purpose":
        changes["purpose"] = "science"
    elif case == "output_exists":
        out.mkdir()
    elif case == "revision":
        changes["aion_revision"] = "main"
    with pytest.raises(tool.ExtractRefused):
        run_extract(tool, paths, pins, out, **changes)
    if case != "output_exists":
        assert not (out / "manifest.json").exists()


def test_cli_refuses_with_exit_status_two(tool, tmp_path, capsys):
    paths, _ = build(tool, tmp_path)
    status = tool.main(
        [
            "--dataset-root",
            str(paths["dataset"]),
            "--aion-cache-dir",
            str(paths["cache"]),
            "--output-dir",
            str(tmp_path / "features"),
            "--purpose",
            "engineering-test",
        ]
    )
    assert status == 2
    assert json.loads(capsys.readouterr().out)["status"] == "refused"
    assert not (tmp_path / "features").exists()
