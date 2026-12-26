#!/usr/bin/env python3
"""Step 1 of the U2 engineering test: frozen AION-1 spectrum features for one split.

Runs in the AstroPRISM environment (polymathic-aion installed); it imports no
PRISM ``src`` code. It selects the objects of one PRI-36 split from the
AstroPRISM release: the 416 ``fit`` objects that training uses (the default),
or with ``--split development`` the 100 ``development`` objects that score a
held-out loss. The 65 ``test`` and 65 ``validation`` objects cannot be chosen,
so they stay unseen. It verifies every input byte against pinned SHA256 values,
encodes each spectrum with the frozen AION-1 Base SpectrumCodec and encoder
(the AstroPRISM ``AIONSpectrumEncoder`` path: FP32 codec, ``AION.encode`` with
273 tokens), and writes FP32 ``[N, 273, 768]`` features, codec token IDs,
per-sample caption records and a manifest. The manifest is written last, so a
directory without one is incomplete.

``--check-inputs`` runs every dataset, split, roster and caption check for the
chosen split and prints only counts. It loads no AION file and writes nothing,
so it can run before a job is submitted.

Engineering test only: PRI-36 marks every split row ``hold`` (no training
authorisation for experiments). The user chose this projector-only run to prove
the training machinery; the captions are stand-in targets and nothing here
supports a scientific claim.

Exit status: 0 written (or checked), 2 refused (an input or identity check
failed), 1 other error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURES_SCHEMA = "prism_u2_engtest_features_v1"
PURPOSE = "engineering-test"
SOURCE_DIGEST_VERSION = "prism-u2-engtest-source-v1"

DATASET_NAME = "AstroPRISM"
DATASET_REVISION = "77c577500423771a9fddeb22a37ad86624b7fe86"
SHA256SUMS_SHA256 = "36803855c1cf56d64715ee40e7e8a36091c46049d4148de4e0a2cbf7e9b0f50f"
SPECTRUM_FILES = {
    "flux": "assets/raw/spectra/spectrum_flux.npy",
    "ivar": "assets/raw/spectra/spectrum_ivar.npy",
    "mask": "assets/raw/spectra/spectrum_mask.npy",
    "wavelength": "assets/raw/spectra/spectrum_wavelength.npy",
}
CAPTIONS_FILE = "data/spectrum_caption/train.parquet"
CANDIDATES_FILE = "metadata/candidates.jsonl"
DATASET_FILES = {
    "assets/raw/spectra/spectrum_flux.npy": (
        "d048f0cee34e94ff5836e75ef20dab614073a2d07996498df5a9c40ee1b0a93f"
    ),
    "assets/raw/spectra/spectrum_ivar.npy": (
        "2151e1c53fb11b07586d54c05c3371ecf3e2a315b733170e0c80d41723872156"
    ),
    "assets/raw/spectra/spectrum_mask.npy": (
        "92602b4df745521b02f6166f7b0d46d57c428dc9b1385dc311609b8cef4743d5"
    ),
    "assets/raw/spectra/spectrum_wavelength.npy": (
        "1015e1ff6ca4f911564473fbd3dd106af9bf790d4212f1cebb01beeac69dbc61"
    ),
    CAPTIONS_FILE: "1a14346e7f2144c6787c8827dfad7c8336c81f2ad1766dc6eb86b181dbb38516",
    CANDIDATES_FILE: "941eed8795cd648b788ca6a86e093a146652f7f55c174d7ed95dec80be154e6b",
}

# PRI-36 split manifest, read through authenticated GETs; the CSV beside this
# script is the document's embedded CSV, byte for byte.
SPLIT_DOCUMENT = {
    "issue": "PRI-36",
    "key": "split-manifest",
    "document_id": "c382cb18-9529-4ad4-9c3d-986ecb8d41eb",
    "revision_id": "1355cfed-86c7-4651-86fa-00d0e112974c",
    "revision_number": 2,
    "body_sha256": "e197fa2f755f5c9f5295ab26b31935e03f8fe8d3751668d0c7034f4d7f620c8b",
}
ENCODER_DOCUMENT = {
    "issue": "PRI-36",
    "document_id": "423d3b6c-cc62-4eb9-82f9-9358c7e53575",
    "revision_id": "ab5182cd-8f9f-4594-a92d-a3025e374952",
    "body_sha256": "aa9f9dde22d610478c5904f041b1f1afe1ff0422772d99ea7f011be8f4d41c10",
}
DELIVERY_DOCUMENT = {
    "issue": "PRI-36",
    "document_id": "0b9d6e19-68ae-4aa4-b91c-12f8b986928f",
    "revision_id": "ef42c587-a83e-40a5-8666-7e3e7b979a1f",
    "body_sha256": "af4cc8fc6213806b437e1738865e319c40463e1534b2743ef36389deae412c6d",
}
SPLIT_CSV_NAME = "pri36_p3_split.csv"
SPLIT_CSV_SHA256 = "5310197f47491d68708efe940365a5f3f03797e5ab64f98777c59b77920b7097"
MAPPING_SHA256 = "f8defba6a387a2ae2a675a5ece2098a44ef314490585962c13f3eb37c54ff712"
SPLIT_COLUMNS = (
    "candidate_index",
    "provabgs_object_id",
    "legacy_dr10_object_id",
    "group_id",
    "original_split_reconstructed",
    "p3_split_proposed",
    "admission",
)
ROSTER_SIZE = 646
FIT_SPLIT = "fit"
FIT_COUNT = 416
# The held-out split: development rows come from the original train split, so their
# captions are in the same release table. Test and validation are never selectable.
HELDOUT_SPLIT = "development"
HELDOUT_COUNT = 100
SPLITS = (FIT_SPLIT, HELDOUT_SPLIT)

AION_REPO_ID = "polymathic-ai/aion-base"
AION_REVISION = "40541618104bab0fa85c8af68daeb867a720bb8c"
# (identity type, value, bytes) from the PRI-36 encoder manifest.
AION_FILES = {
    "model.safetensors": (
        "sha256",
        "b89465b7a8f3b593df864f4cb26b2fd0440c8dd7853b60323fe4c768ee8b234b",
        1272679168,
    ),
    "config.json": ("git-blob-sha1", "6f1f456a869ecb0ad46c476d23624cd2f662224f", 1747),
    "codecs/spectrum/model.safetensors": (
        "sha256",
        "3773436104a195fc5759e343fe0b95e848ff049061d2f94e7b41a1e69f173c9b",
        99104616,
    ),
    "codecs/spectrum/config.json": (
        "git-blob-sha1",
        "cf22258761024906a307a93d1627b1f4883ee85d",
        494,
    ),
}
ENCODER_FILES = ("config.json", "model.safetensors")
CODEC_FILES = ("codecs/spectrum/config.json", "codecs/spectrum/model.safetensors")
AION_SPECTRUM_TOKENS = 273
AION_SPECTRUM_WIDTH = 768
AION_RAW_SPECTRUM_LENGTH = 7781
AION_REQUIRED_COMPONENTS = ("encoder_embeddings", "encoder", "encoder_norm", "decoder_proj_context")

CAPTION_COLUMNS = (
    "candidate_index",
    "paired_targetid",
    "caption_object_id",
    "source_group_id",
    "split",
    "caption",
    "caption_status",
    "review_status",
    "reviewed",
    "dataset_ready",
    "training_allowed",
    "role",
    "raw_array_index",
)
# Constants the AstroPRISM prepare tool writes for every caption row.
CAPTION_CONSTANTS = {
    "caption_status": "accepted",
    "review_status": "accepted",
    "reviewed": True,
    "dataset_ready": True,
    "training_allowed": True,
    "role": "alignment_training",
    "split": "train",
}
HOLD_NOTE = (
    "PRI-36 marks every split row 'hold': unavailable for experiments until all data and "
    "plan gates pass, and the split document does not authorise training. This run is the "
    "user-chosen projector-only engineering test; the captions are stand-in targets and it "
    "makes no scientific claim."
)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_SUMS_LINE = re.compile(r"([0-9a-f]{64})  (\S.*)")


class ExtractRefused(ValueError):
    """An input, identity or output check failed; nothing was trained on."""


@dataclass(frozen=True)
class Pins:
    """Every pinned value, overridable only by tests with synthetic data."""

    sums_sha256: str = SHA256SUMS_SHA256
    dataset_files: Mapping[str, str] = field(default_factory=lambda: dict(DATASET_FILES))
    split_csv_sha256: str = SPLIT_CSV_SHA256
    mapping_sha256: str = MAPPING_SHA256
    roster_size: int = ROSTER_SIZE
    fit_count: int = FIT_COUNT
    development_count: int = HELDOUT_COUNT
    aion_files: Mapping[str, tuple[str, str, int]] = field(default_factory=lambda: dict(AION_FILES))
    raw_length: int = AION_RAW_SPECTRUM_LENGTH
    tokens: int = AION_SPECTRUM_TOKENS
    width: int = AION_SPECTRUM_WIDTH

    def count(self, split: str) -> int:
        """Return the pinned row count of a selectable split."""
        if split == FIT_SPLIT:
            return self.fit_count
        if split == HELDOUT_SPLIT:
            return self.development_count
        raise ExtractRefused(f"split must be one of {', '.join(SPLITS)}")


def canonical(value: Any) -> str:
    """Return canonical JSON: sorted keys, compact separators, ASCII and no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def sha256_file(path: Path) -> str:
    """Stream a file and return its SHA256 hex digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Return the git blob identity ``sha1(b"blob <size>\\0" + content)`` of a file."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path, what: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ExtractRefused(f"{what} must be a regular file: {path.name}")
    return path


def parse_sums(path: Path) -> dict[str, str]:
    """Parse a ``<sha256>  <relative path>`` file, refusing duplicates and odd paths."""
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _SUMS_LINE.fullmatch(line)
        if match is None:
            raise ExtractRefused("SHA256SUMS has a malformed line")
        digest, relative = match.groups()
        parts = Path(relative).parts
        if relative.startswith("/") or ".." in parts or relative in entries:
            raise ExtractRefused("SHA256SUMS lists an unsafe or repeated path")
        entries[relative] = digest
    return entries


def verified_dataset_file(root: Path, relative: str, sums: Mapping[str, str], pins: Pins) -> Path:
    """Return a dataset file whose bytes match both SHA256SUMS and the pin."""
    pinned = pins.dataset_files.get(relative)
    if pinned is None or sums.get(relative) != pinned:
        raise ExtractRefused(f"{relative} is not pinned identically in SHA256SUMS")
    path = _regular(root / relative, "dataset file")
    if sha256_file(path) != pinned:
        raise ExtractRefused(f"{relative} SHA256 differs from the pinned release")
    return path


def read_split(
    path: Path, pins: Pins, split: str = FIT_SPLIT
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Return one split's rows of the PRI-36 split CSV after hash, mapping and count checks."""
    expected = pins.count(split)
    raw = _regular(path, "split CSV").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pins.split_csv_sha256:
        raise ExtractRefused("split CSV SHA256 differs from the PRI-36 split manifest")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
        raise ExtractRefused("split CSV columns differ from the PRI-36 schema")
    rows = list(reader)
    indices = [int(row["candidate_index"]) for row in rows]
    if len(rows) != pins.roster_size or sorted(indices) != list(range(pins.roster_size)):
        raise ExtractRefused("split CSV does not cover the roster exactly once")
    mapping = "".join(
        f"{row['candidate_index']}\t{row['group_id']}\t{row['original_split_reconstructed']}\n"
        for row in rows
    )
    if hashlib.sha256(mapping.encode()).hexdigest() != pins.mapping_sha256:
        raise ExtractRefused("split CSV group mapping differs from the pinned mapping")
    selected = [row for row in rows if row["p3_split_proposed"] == split]
    if len(selected) != expected:
        raise ExtractRefused(f"split CSV has {len(selected)} {split} rows, expected {expected}")
    if any(row["original_split_reconstructed"] != "train" for row in selected):
        raise ExtractRefused(f"a {split} row is not from the original train split")
    admissions: dict[str, int] = {}
    for row in rows:
        admissions[row["admission"]] = admissions.get(row["admission"], 0) + 1
    summary = {
        "selected": split,
        "count": len(selected),
        "groups": len({row["group_id"] for row in selected}),
        "admission": dict(sorted(admissions.items())),
    }
    return selected, summary


def _same_id(left: object, right: object) -> bool:
    return left is not None and right is not None and str(left) == str(right)


def check_candidates(path: Path, fit: list[dict[str, str]]) -> None:
    """Cross-check the selected identities against the release roster without echoing text."""
    wanted = {int(row["candidate_index"]): row for row in fit}
    seen: set[int] = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            index = record.get("candidate_index")
            if index not in wanted:
                continue
            row = wanted[index]
            if (
                index in seen
                or not _same_id(record.get("paired_targetid"), row["provabgs_object_id"])
                or not _same_id(record.get("caption_object_id"), row["legacy_dr10_object_id"])
                or not _same_id(record.get("source_group_id"), row["group_id"])
                or record.get("split") != row["original_split_reconstructed"]
            ):
                raise ExtractRefused(f"candidate {index} differs between the split and roster")
            seen.add(index)
    if seen != set(wanted):
        raise ExtractRefused("the release roster lacks some selected candidates")


def read_captions(path: Path, fit: list[dict[str, str]]) -> dict[int, str]:
    """Return stripped captions of the selected objects after the release status checks."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=list(CAPTION_COLUMNS)).to_pylist()
    by_index: dict[int, dict[str, Any]] = {}
    for record in table:
        index = record["candidate_index"]
        if index in by_index:
            raise ExtractRefused("caption table repeats a candidate")
        by_index[int(index)] = record
    captions: dict[int, str] = {}
    for row in fit:
        index = int(row["candidate_index"])
        record = by_index.get(index)
        if record is None:
            raise ExtractRefused(f"caption table lacks selected candidate {index}")
        if any(record[key] != value for key, value in CAPTION_CONSTANTS.items()) or (
            record["raw_array_index"] != index
            or not _same_id(record["paired_targetid"], row["provabgs_object_id"])
            or not _same_id(record["caption_object_id"], row["legacy_dr10_object_id"])
            or not _same_id(record["source_group_id"], row["group_id"])
        ):
            raise ExtractRefused(f"caption row for candidate {index} fails the release checks")
        caption = record["caption"]
        if not isinstance(caption, str) or not caption.strip():
            raise ExtractRefused(f"caption for candidate {index} is empty")
        captions[index] = caption.strip()
    return captions


def load_spectra(root: Path, sums: Mapping[str, str], pins: Pins) -> dict[str, Any]:
    """Memory-map the verified raw spectrum arrays in roster order."""
    import numpy as np

    arrays = {}
    for name, relative in SPECTRUM_FILES.items():
        path = verified_dataset_file(root, relative, sums, pins)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        expected = np.dtype(bool) if name == "mask" else np.dtype("<f4")
        if array.dtype != expected or array.shape != (pins.roster_size, pins.raw_length):
            raise ExtractRefused(f"{relative} must be {expected} [{pins.roster_size}, L]")
        arrays[name] = array
    return arrays


def check_spectrum_rows(rows: Mapping[str, Any]) -> None:
    """Apply the AstroPRISM AION input checks to a batch of raw rows."""
    import numpy as np

    for name in ("flux", "ivar", "wavelength"):
        if not np.isfinite(rows[name]).all():
            raise ExtractRefused(f"spectrum {name} contains non-finite values")
    if (rows["ivar"] < 0).any():
        raise ExtractRefused("spectrum inverse variance must be non-negative")
    if (np.diff(rows["wavelength"], axis=-1) <= 0).any():
        raise ExtractRefused("spectrum wavelength must be strictly increasing")


def source_digest(index: int, rows: Mapping[str, Any], position: int) -> str:
    """Digest of one object's four raw rows, bound to the release revision."""
    digest = hashlib.sha256(f"{SOURCE_DIGEST_VERSION}:{DATASET_REVISION}:{index}\0".encode())
    for name in ("flux", "ivar", "mask", "wavelength"):
        digest.update(name.encode() + b"\0" + rows[name][position].tobytes())
    return "sha256:" + digest.hexdigest()


def verify_aion_snapshot(cache_dir: Path, revision: str, pins: Pins) -> dict[str, Any]:
    """Check every AION file of a local Hugging Face snapshot against the pinned identities."""
    if not _HEX40.fullmatch(revision):
        raise ExtractRefused("AION revision must be a 40-hex snapshot commit")
    repository = (cache_dir / ("models--" + AION_REPO_ID.replace("/", "--"))).resolve(strict=True)
    snapshot = repository / "snapshots" / revision
    if not snapshot.is_dir():
        raise ExtractRefused("AION snapshot directory is missing")
    files = {}
    for relative, (kind, value, size) in pins.aion_files.items():
        try:
            resolved = (snapshot / relative).resolve(strict=True)
        except FileNotFoundError as exc:
            raise ExtractRefused(f"AION file {relative} is missing") from exc
        if not resolved.is_relative_to(repository) or not resolved.is_file():
            raise ExtractRefused(f"AION file {relative} resolves outside its cache repository")
        if resolved.stat().st_size != size:
            raise ExtractRefused(f"AION file {relative} size differs from the encoder manifest")
        actual = sha256_file(resolved) if kind == "sha256" else git_blob_sha1(resolved)
        if actual != value:
            raise ExtractRefused(f"AION file {relative} differs from the encoder manifest")
        files[relative] = {"type": kind, "value": value, "bytes": size}
    return files


@dataclass
class AionRuntime:
    """A loaded, frozen AION encoder and spectrum codec."""

    model: Any
    codec: Any
    modality: type
    versions: Mapping[str, str]


def load_aion(cache_dir: Path, revision: str, device: Any) -> AionRuntime:
    """Load AION-1 Base and its spectrum codec offline, frozen, in evaluation mode."""
    import importlib.metadata

    from aion import AION
    from aion.codecs import SpectrumCodec
    from aion.modalities import DESISpectrum

    common = {"cache_dir": str(cache_dir), "local_files_only": True}
    model = AION.from_pretrained(AION_REPO_ID, revision=revision, **common)
    codec = SpectrumCodec.from_pretrained(
        AION_REPO_ID, modality=DESISpectrum, revision=revision, **common
    )
    versions = {"polymathic-aion": importlib.metadata.version("polymathic-aion")}
    return AionRuntime(model, codec, DESISpectrum, versions)


def prepare_runtime(runtime: AionRuntime, device: Any) -> str:
    """Freeze, check and place the runtime; return the spectrum token key."""
    missing = [name for name in AION_REQUIRED_COMPONENTS if not hasattr(runtime.model, name)]
    key = str(runtime.modality.token_key)
    if missing or key not in runtime.model.encoder_embeddings:
        raise ExtractRefused("loaded AION model lacks the spectrum encoder components")
    runtime.model.to(device)
    runtime.model.eval()
    runtime.codec.to(device)
    runtime.codec.float()
    runtime.codec.eval()
    for module in (runtime.model, runtime.codec):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return key


def encode_batch(runtime: AionRuntime, key: str, rows: Mapping[str, Any], device: Any, pins: Pins):
    """Return codec token IDs ``[B, T]`` (int64) and FP32 features ``[B, T, W]``."""
    import torch

    tensors = {name: torch.from_numpy(rows[name].copy()).to(device) for name in rows}
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        spectrum = runtime.modality(
            flux=tensors["flux"].to(torch.float32).clone(),
            ivar=tensors["ivar"].to(torch.float32).clone(),
            mask=tensors["mask"].clone(),
            wavelength=tensors["wavelength"].to(torch.float32).clone(),
        )
        ids = runtime.codec.encode(spectrum)
    batch = rows["flux"].shape[0]
    if tuple(ids.shape) != (batch, pins.tokens):
        raise ExtractRefused("SpectrumCodec emitted an unexpected token shape")
    with torch.no_grad():
        features = runtime.model.encode({key: ids}, num_encoder_tokens=pins.tokens)
    if tuple(features.shape) != (batch, pins.tokens, pins.width):
        raise ExtractRefused("AION encoder emitted an unexpected feature shape")
    features = features.detach().to("cpu", torch.float32)
    if not bool(torch.isfinite(features).all()):
        raise ExtractRefused("AION features are not finite")
    return ids.detach().to("cpu", torch.int64).numpy(), features.numpy()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(temporary, "x", encoding="utf-8") as handle:
        handle.write(canonical(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _digest_of(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


def verify_inputs(
    dataset_root: Path, split_csv: Path, split: str, pins: Pins
) -> tuple[list[dict[str, str]], dict[str, Any], dict[int, str], dict[str, Any]]:
    """Verify the release, one split, its roster entries, its captions and the raw arrays.

    Returns the selected split rows, the split summary, the captions by candidate
    and the memory-mapped raw spectrum arrays.
    """
    dataset_root = Path(dataset_root)
    sums_path = _regular(dataset_root / "SHA256SUMS", "SHA256SUMS")
    if sha256_file(sums_path) != pins.sums_sha256:
        raise ExtractRefused("SHA256SUMS differs from the pinned release")
    sums = parse_sums(sums_path)
    selected, summary = read_split(Path(split_csv), pins, split)
    check_candidates(verified_dataset_file(dataset_root, CANDIDATES_FILE, sums, pins), selected)
    captions = read_captions(
        verified_dataset_file(dataset_root, CAPTIONS_FILE, sums, pins), selected
    )
    arrays = load_spectra(dataset_root, sums, pins)
    return selected, summary, captions, arrays


def check_inputs(
    *,
    dataset_root: Path,
    split_csv: Path,
    split: str = FIT_SPLIT,
    purpose: str,
    pins: Pins | None = None,
) -> dict[str, Any]:
    """Run every input check of :func:`extract` for one split; load no AION, write nothing.

    Returns counts only, never a caption or an object identifier.
    """
    import numpy as np

    pins = pins or Pins()
    if purpose != PURPOSE:
        raise ExtractRefused(f"purpose must be {PURPOSE!r}")
    selected, summary, captions, arrays = verify_inputs(dataset_root, split_csv, split, pins)
    indices = [int(row["candidate_index"]) for row in selected]
    for start in range(0, len(indices), 64):
        chosen = indices[start : start + 64]
        check_spectrum_rows({name: np.asarray(array[chosen]) for name, array in arrays.items()})
    return {
        "split": summary["selected"],
        "count": summary["count"],
        "groups": summary["groups"],
        "captions": len(captions),
    }


def extract(
    *,
    dataset_root: Path,
    split_csv: Path,
    aion_cache_dir: Path,
    aion_revision: str,
    output_dir: Path,
    device: str,
    batch_size: int,
    purpose: str,
    split: str = FIT_SPLIT,
    loader: Callable[[Path, str, Any], AionRuntime] = load_aion,
    pins: Pins | None = None,
) -> dict[str, Any]:
    """Verify every input, encode one split's spectra and write the feature directory."""
    import numpy as np
    import torch

    pins = pins or Pins()
    started = time.time()
    if purpose != PURPOSE:
        raise ExtractRefused(f"purpose must be {PURPOSE!r}")
    pins.count(split)  # refuses an unselectable split before anything is read
    if type(batch_size) is not int or batch_size < 1:
        raise ExtractRefused("batch size must be a positive integer")
    if output_dir.exists() or output_dir.is_symlink():
        raise ExtractRefused("output directory must not exist yet")
    target = torch.device(device)
    if target.type in ("cuda", "xpu"):
        backend = getattr(torch, target.type, None)
        if target.index is None or backend is None or not backend.is_available():
            raise ExtractRefused(f"device {device} is unavailable or has no index")

    selected, split_summary, captions, arrays = verify_inputs(dataset_root, split_csv, split, pins)
    aion_files = verify_aion_snapshot(Path(aion_cache_dir), aion_revision, pins)

    loaded = time.time()
    runtime = loader(Path(aion_cache_dir), aion_revision, target)
    key = prepare_runtime(runtime, target)
    ready = time.time()

    output_dir.mkdir()
    indices = [int(row["candidate_index"]) for row in selected]
    count = len(indices)
    features = np.lib.format.open_memmap(
        output_dir / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(count, pins.tokens, pins.width),
    )
    tokens = np.zeros((count, pins.tokens), dtype=np.int64)
    digests: list[str] = []
    for start in range(0, count, batch_size):
        chosen = indices[start : start + batch_size]
        rows = {name: np.asarray(array[chosen]) for name, array in arrays.items()}
        check_spectrum_rows(rows)
        ids, values = encode_batch(runtime, key, rows, target, pins)
        features[start : start + len(chosen)] = values
        tokens[start : start + len(chosen)] = ids
        digests.extend(source_digest(index, rows, i) for i, index in enumerate(chosen))
    features.flush()
    del features
    np.save(output_dir / "codec_tokens.npy", tokens)
    encoded = time.time()

    stored = np.load(output_dir / "features.npy", mmap_mode="r", allow_pickle=False)
    with open(output_dir / "samples.jsonl", "x", encoding="utf-8") as handle:
        for position, (row, digest) in enumerate(zip(selected, digests, strict=True)):
            index = int(row["candidate_index"])
            caption = captions[index]
            record = {
                "sample_index": position,
                "candidate_index": index,
                "provabgs_object_id": row["provabgs_object_id"],
                "legacy_dr10_object_id": row["legacy_dr10_object_id"],
                "group_id": row["group_id"],
                "caption": caption,
                "caption_sha256": hashlib.sha256(caption.encode()).hexdigest(),
                "source_digest": digest,
                "feature_sha256": hashlib.sha256(
                    np.ascontiguousarray(stored[position])
                ).hexdigest(),
                "codec_tokens_sha256": hashlib.sha256(tokens[position].tobytes()).hexdigest(),
            }
            handle.write(canonical(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    del stored

    package = runtime.versions.get("polymathic-aion", "unknown")
    encoder_files = {name: aion_files[name] for name in ENCODER_FILES}
    codec_files = {name: aion_files[name] for name in CODEC_FILES}
    files = {
        name: {
            "bytes": (output_dir / name).stat().st_size,
            "sha256": sha256_file(output_dir / name),
        }
        for name in ("codec_tokens.npy", "features.npy", "samples.jsonl")
    }
    manifest = {
        "schema": FEATURES_SCHEMA,
        "purpose": PURPOSE,
        "scientific_claim": "none",
        "feature_identity": {
            "modality": "spectrum",
            "encoder_revision": f"{AION_REPO_ID}@{aion_revision};polymathic-aion=={package}",
            "encoder_digest": _digest_of({"repository": AION_REPO_ID, "files": encoder_files}),
            "codec_revision": (
                f"{AION_REPO_ID}@{aion_revision}/codecs/spectrum;polymathic-aion=={package}"
            ),
            "codec_digest": _digest_of({"repository": AION_REPO_ID, "files": codec_files}),
        },
        "feature_rows": pins.tokens,
        "feature_width": pins.width,
        "feature_dtype": "float32",
        "counts": {"samples": count},
        "files": files,
        "dataset": {
            "name": DATASET_NAME,
            "revision": DATASET_REVISION,
            "source_revision": f"{DATASET_NAME}@{DATASET_REVISION}",
            "sha256sums_sha256": pins.sums_sha256,
            "files": {name: pins.dataset_files[name] for name in sorted(pins.dataset_files)},
            "source_digest_version": SOURCE_DIGEST_VERSION,
            "delivery_document": DELIVERY_DOCUMENT,
        },
        "split": {
            **split_summary,
            "document": SPLIT_DOCUMENT,
            "csv_sha256": pins.split_csv_sha256,
            "mapping_sha256": pins.mapping_sha256,
            "note": HOLD_NOTE,
        },
        "encoder": {
            "repository": AION_REPO_ID,
            "revision": aion_revision,
            "pinned_revision": AION_REVISION,
            "document": ENCODER_DOCUMENT,
            "files": aion_files,
            "path": "AstroPRISM AIONSpectrumEncoder: FP32 SpectrumCodec, AION.encode",
            "tokens": pins.tokens,
        },
        "captions": {
            "file": CAPTIONS_FILE,
            "normalization": "strip",
            "role": "stand-in targets for the engineering test",
        },
        "runtime": {
            "device": str(target),
            "batch_size": batch_size,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            **{key_: str(value) for key_, value in runtime.versions.items()},
        },
        "timing_s": {
            "verify": round(loaded - started, 3),
            "load": round(ready - loaded, 3),
            "encode": round(encoded - ready, 3),
            "total": round(time.time() - started, 3),
        },
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None, *, pins: Pins | None = None) -> int:
    """Command-line entry point; prints a one-line JSON status.

    ``pins`` exists for tests with synthetic data; the command line always uses
    the pinned release.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--split-csv", type=Path, default=Path(__file__).resolve().with_name(SPLIT_CSV_NAME)
    )
    parser.add_argument("--split", choices=SPLITS, default=FIT_SPLIT)
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="check the inputs of the chosen split and print counts; load and write nothing",
    )
    parser.add_argument("--aion-cache-dir", type=Path)
    parser.add_argument("--aion-revision", default=AION_REVISION)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--purpose", required=True)
    args = parser.parse_args(argv)
    if not args.check_inputs and (args.aion_cache_dir is None or args.output_dir is None):
        parser.error("--aion-cache-dir and --output-dir are required unless --check-inputs")
    try:
        if args.check_inputs:
            checked = check_inputs(
                dataset_root=args.dataset_root,
                split_csv=args.split_csv,
                split=args.split,
                purpose=args.purpose,
                pins=pins,
            )
        else:
            options = {key: value for key, value in vars(args).items() if key != "check_inputs"}
            manifest = extract(**options, pins=pins)
    except ExtractRefused as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}))
        return 2
    except Exception as exc:  # noqa: BLE001 - report any failure as one status line
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    if args.check_inputs:
        print(json.dumps({"status": "checked", **checked}, sort_keys=True))
        return 0
    manifest_sha = sha256_file(args.output_dir / "manifest.json")
    print(
        json.dumps(
            {
                "status": "written",
                "split": manifest["split"]["selected"],
                "samples": manifest["counts"]["samples"],
                "manifest_sha256": manifest_sha,
                "timing_s": manifest["timing_s"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
