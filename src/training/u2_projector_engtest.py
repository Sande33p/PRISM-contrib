"""Projector-only U2 engineering test: frozen features, training loop and exact resume.

This module is engineering evidence only. It drives the PR4 native path on one
device: compile a caption, attach frozen AION-1 spectrum features, run
``U2NativeForward.forward``, take ``native_objective``, backpropagate and step
AdamW on ``U2ContinuousProjector`` alone. It also measures step time and device
memory, writes atomic checkpoints and resumes from them. The targets are
existing spectrum captions used as stand-ins, so no loss value produced here
supports a scientific claim. U2 and the feature extractor stay frozen.
``U2NativeAdapter`` and its admission path are deliberately not used.

Determinism contract: the sample order, every compile seed and the initial
projector are pure functions of the seed and the micro-step index. A resumed
run therefore recomputes exactly what an uninterrupted run would. A checkpoint
holds the projector, the optimizer state, the step, the data cursor and every
RNG state. Resume restores all of them and refuses any change of identity,
configuration, data plan or feature set.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.backends.u2_native import (
    FEATURE_IDENTITY_FIELDS,
    ContinuousPrefixV1,
    NativeConfigV1,
    U2NativeForward,
    load_projector_checkpoint,
    native_objective,
    prepare_native_batch,
    projector_manifest,
    save_projector_checkpoint,
)
from src.backends.u2_text_renderer import EXPECTED_SPECIAL_TOKEN_IDS, MAX_PROMPT_TOKENS
from src.data.diffusion_batch import (
    DenoiseSample,
    TextTokenContract,
    TextTurn,
    compile_text_batch,
)
from src.modules.projector import U2_FEATURE_DIM, U2ContinuousProjector, check_u2_projector
from src.objectives.masked_categorical import GLOBAL_POLICY, REFERENCE_POLICY

FEATURES_SCHEMA = "prism_u2_engtest_features_v1"
PLAN_SCHEMA = "prism_u2_engtest_data_plan_v1"
STATE_SCHEMA = "prism_u2_engtest_state_v1"
STEP_SCHEMA = "prism_u2_engtest_step_v1"
RUN_SCHEMA = "prism_u2_engtest_run_v1"
CONTINUITY_SCHEMA = "prism_u2_engtest_continuity_v1"
ORDER_VERSION = "prism-u2-engtest-order-v1"
COMPILE_SEED_VERSION = "prism-u2-engtest-compile-v1"
CAPTION_ENCODING = "hf-input-ids-add-special-tokens-false-v1"
FEATURE_FILES = ("codec_tokens.npy", "features.npy", "samples.jsonl")
MAX_JSON_BYTES = 16 * 1024 * 1024

# The stage1b spectrum prompts of the AstroPRISM implementation, verbatim.
SYSTEM_PROMPT = (
    "You are an astronomy assistant. Give a concise, objective description grounded only "
    "in the supplied observed-frame DESI spectrum. Do not infer image morphology or "
    "unsupported physical causes."
)
USER_PROMPT = "Describe the supplied observed-frame DESI galaxy spectrum."

# Rebuilt from public names; a test pins it to the renderer's private marker list.
INPUT_MARKERS = (*EXPECTED_SPECIAL_TOKEN_IDS, "<think>", "</think>")

_LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_CHECKPOINT = re.compile(r"state-step(\d{6})\.pt")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_HEX = re.compile(r"[0-9a-f]{64}")


class EngtestRefused(ValueError):
    """A fail-closed identity, input, configuration or resume check did not pass."""


class EngtestFailed(RuntimeError):
    """Training started but cannot continue, for example after a non-finite loss."""


def canonical(value: Any) -> str:
    """Return canonical JSON: sorted keys, compact separators, ASCII and no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def sha256_hex(data: bytes) -> str:
    """Return the bare lowercase SHA256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, *, chunk: int = 8 << 20) -> str:
    """Stream a file and return its bare lowercase SHA256 hex digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_bytes_atomic(path: Path, data: bytes, *, replace: bool = False) -> None:
    """Write through a same-directory temporary file, fsync it and rename it into place."""
    path = Path(path)
    if not replace and (path.exists() or path.is_symlink()):
        raise EngtestRefused(f"refusing to overwrite {path.name}")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(temporary, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_dir(path.parent)


def write_json(path: Path, value: Any, *, replace: bool = False) -> None:
    """Atomically write canonical JSON plus a newline."""
    write_bytes_atomic(Path(path), (canonical(value) + "\n").encode(), replace=replace)


def _regular_file(path: Path, what: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise EngtestRefused(f"{what} must be a regular file: {path.name}")
    return path


def read_json(path: Path, what: str, *, limit: int = MAX_JSON_BYTES) -> tuple[Any, bytes]:
    """Read a bounded regular JSON file and return the value and its raw bytes."""
    path = _regular_file(Path(path), what)
    if path.stat().st_size > limit:
        raise EngtestRefused(f"{what} exceeds {limit} bytes")
    raw = path.read_bytes()
    try:
        return json.loads(raw), raw
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EngtestRefused(f"{what} is not valid JSON") from exc


# --------------------------------------------------------------------------------------
# Step-1 feature sets


@dataclass(frozen=True, eq=False)
class FeatureSet:
    """Verified step-1 output: frozen FP32 features, captions and their identities."""

    root: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    features: np.ndarray
    samples: tuple[Mapping[str, Any], ...]
    feature_identity: Mapping[str, str]
    source_revision: str

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def rows(self) -> int:
        """Return the prefix rows per sample (273 for AION-1 spectra)."""
        return int(self.features.shape[1])

    def prefix(self, index: int) -> ContinuousPrefixV1:
        """Return an owned FP32 CPU prefix for one sample with every row valid."""
        sample = self.samples[index]
        features = torch.from_numpy(np.array(self.features[index], dtype=np.float32, copy=True))
        return ContinuousPrefixV1(
            index,
            features,
            torch.ones(features.shape[0], dtype=torch.bool),
            {
                **self.feature_identity,
                "source_revision": self.source_revision,
                "source_digest": sample["source_digest"],
            },
        )


def _short_string(value: object) -> bool:
    return (
        type(value) is str and bool(value.strip()) and value == value.strip() and len(value) <= 256
    )


def load_feature_set(
    root: Path | str, *, expected_manifest_sha256: str | None = None
) -> FeatureSet:
    """Verify a step-1 feature directory byte for byte and return it.

    Every listed file must be a regular file whose size and SHA256 match the
    manifest. The feature identity must carry exactly PR4's feature identity
    fields. Features must be finite FP32 ``[N, P, 768]``.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise EngtestRefused("feature directory must be a real directory")
    manifest, raw = read_json(root / "manifest.json", "feature manifest")
    digest = sha256_hex(raw)
    if expected_manifest_sha256 is not None:
        if not _HEX.fullmatch(str(expected_manifest_sha256)):
            raise EngtestRefused("expected feature manifest SHA256 must be 64 lowercase hex")
        if digest != expected_manifest_sha256:
            raise EngtestRefused("feature manifest SHA256 differs from the expected value")
    if not isinstance(manifest, dict) or manifest.get("schema") != FEATURES_SCHEMA:
        raise EngtestRefused("unsupported feature manifest schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(FEATURE_FILES):
        raise EngtestRefused("feature manifest must list exactly the feature files")
    for name in FEATURE_FILES:
        record = files[name]
        path = _regular_file(root / name, "feature file")
        if not isinstance(record, dict) or path.stat().st_size != record.get("bytes"):
            raise EngtestRefused(f"{name} size differs from the manifest")
        if sha256_file(path) != record.get("sha256"):
            raise EngtestRefused(f"{name} SHA256 differs from the manifest")
    identity = manifest.get("feature_identity")
    if not isinstance(identity, dict) or set(identity) != set(FEATURE_IDENTITY_FIELDS):
        raise EngtestRefused("feature_identity needs exactly the modality/encoder/codec fields")
    if not all(_short_string(value) for value in identity.values()):
        raise EngtestRefused("feature_identity values must be short trimmed strings")
    if identity["modality"] != "spectrum":
        raise EngtestRefused("the engineering test admits spectrum features only")
    dataset = manifest.get("dataset")
    source_revision = dataset.get("source_revision") if isinstance(dataset, dict) else None
    if not _short_string(source_revision):
        raise EngtestRefused("feature manifest lacks dataset.source_revision")
    counts = manifest.get("counts")
    expected_samples = counts.get("samples") if isinstance(counts, dict) else None
    features = np.load(root / "features.npy", mmap_mode="r", allow_pickle=False)
    if (
        features.dtype != np.float32
        or features.ndim != 3
        or features.shape[0] < 1
        or features.shape[0] != expected_samples
        or features.shape[1] != manifest.get("feature_rows")
        or features.shape[2] != U2_FEATURE_DIM
    ):
        raise EngtestRefused("features.npy must be FP32 [N, P, 768] and match the manifest")
    tokens = np.load(root / "codec_tokens.npy", mmap_mode="r", allow_pickle=False)
    if tokens.dtype != np.int64 or tokens.shape != features.shape[:2]:
        raise EngtestRefused("codec_tokens.npy must be int64 [N, P]")
    for start in range(0, features.shape[0], 16):
        if not np.isfinite(features[start : start + 16]).all():
            raise EngtestRefused("features.npy contains non-finite values")
    samples: list[dict[str, Any]] = []
    with open(root / "samples.jsonl", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EngtestRefused("samples.jsonl has an invalid line") from exc
            caption = record.get("caption") if isinstance(record, dict) else None
            if (
                not isinstance(record, dict)
                or record.get("sample_index") != len(samples)
                or type(record.get("candidate_index")) is not int
                or type(caption) is not str
                or not caption.strip()
                or record.get("caption_sha256") != sha256_hex(caption.encode())
                or not _DIGEST.fullmatch(str(record.get("source_digest")))
            ):
                raise EngtestRefused(f"samples.jsonl record {len(samples)} is invalid")
            samples.append(record)
    if len(samples) != features.shape[0]:
        raise EngtestRefused("samples.jsonl and features.npy differ in length")
    if len({record["candidate_index"] for record in samples}) != len(samples):
        raise EngtestRefused("samples.jsonl repeats a candidate")
    return FeatureSet(
        root, manifest, digest, features, tuple(samples), dict(identity), source_revision
    )


# --------------------------------------------------------------------------------------
# Captions and the pre-registered data plan


@dataclass(frozen=True)
class CaptionCodec:
    """Fixed prompt IDs plus a caption encoder; ``identity`` enters every digest."""

    prompt_ids: tuple[int, ...]
    encode: Callable[[str], tuple[int, ...]]
    identity: Mapping[str, str]


def u2_caption_codec(
    bound_tokenizer: Any,
    *,
    prompt_vocab_size: int,
    special_ids: Sequence[int],
    system_prompt: str = SYSTEM_PROMPT,
    user_prompt: str = USER_PROMPT,
) -> CaptionCodec:
    """Build the codec from a strict-loaded ``BoundTextTokenizer``.

    The prompt uses the bound renderer. A caption is encoded as plain text with
    no special tokens; reserved markers, special IDs and IDs outside the prompt
    vocabulary are refused, and the data plan records such captions as excluded.
    """
    rendered = bound_tokenizer.render(system_prompt=system_prompt, user_text=user_prompt)
    forbidden = frozenset(EXPECTED_SPECIAL_TOKEN_IDS.values()) | frozenset(
        int(value) for value in special_ids
    )

    def encode(caption: str) -> tuple[int, ...]:
        if type(caption) is not str or not caption.strip():
            raise EngtestRefused("caption must be a nonempty string")
        if any(marker in caption for marker in INPUT_MARKERS):
            raise EngtestRefused("caption contains a reserved U2 marker")
        encoded = bound_tokenizer.tokenizer(
            caption,
            truncation=False,
            max_length=MAX_PROMPT_TOKENS,
            padding=False,
            add_special_tokens=False,
        )
        bound_tokenizer.verify_binding()
        ids = tuple(encoded.input_ids)
        if not ids or any(
            type(value) is not int or not 0 <= value < prompt_vocab_size or value in forbidden
            for value in ids
        ):
            raise EngtestRefused("caption tokens fall outside the plain-text prompt domain")
        return ids

    identity = {
        "tokenizer_digest": str(rendered.tokenizer_digest),
        "renderer_revision": str(rendered.renderer_revision),
        "prompt_ids_sha256": sha256_hex(canonical(list(rendered.prompt_ids)).encode()),
        "system_prompt_sha256": sha256_hex(system_prompt.encode()),
        "user_prompt_sha256": sha256_hex(user_prompt.encode()),
        "caption_encoding": CAPTION_ENCODING,
        "prompt_vocab_size": str(prompt_vocab_size),
    }
    return CaptionCodec(tuple(rendered.prompt_ids), encode, identity)


def denoise_sample(
    sample_id: int, prompt_ids: Sequence[int], answer_ids: Sequence[int]
) -> DenoiseSample:
    """Return the one-turn denoising sample: fixed prompt context, caption answer."""
    return DenoiseSample(
        sample_id,
        (
            TextTurn(tuple(prompt_ids), kind="context"),
            TextTurn(tuple(answer_ids), kind="answer", add_boa=True),
        ),
    )


@dataclass(frozen=True, eq=False)
class DataPlan:
    """Admitted samples with their caption IDs, plus pre-registered exclusions."""

    prompt_ids: tuple[int, ...]
    admitted: tuple[int, ...]
    answers: Mapping[int, tuple[int, ...]]
    record: Mapping[str, Any]
    digest: str


def build_data_plan(
    features: FeatureSet,
    codec: CaptionCodec,
    contract: TextTokenContract,
    *,
    native_config: NativeConfigV1,
    capacity: int,
    block_size: int,
    min_admitted: int,
) -> DataPlan:
    """Admit every sample whose full native pack fits; exclude the rest with a reason.

    Samples are never truncated. The compiled layout length does not depend on
    the compile seed, so admission at seed 0 holds for every training seed.
    """
    limit = min(native_config.max_positions, int(capacity))
    admitted: list[int] = []
    answers: dict[int, tuple[int, ...]] = {}
    entries: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for index, sample in enumerate(features.samples):
        base = {"sample_index": index, "candidate_index": sample["candidate_index"]}
        try:
            ids = codec.encode(sample["caption"])
        except EngtestRefused as exc:
            excluded.append({**base, "reason": "caption_tokens", "detail": str(exc)})
            continue
        try:
            text = compile_text_batch(
                [denoise_sample(index, codec.prompt_ids, ids)],
                contract=contract,
                seed=0,
                block_size=block_size,
                max_positions=native_config.max_positions,
            )
        except ValueError as exc:
            excluded.append(
                {
                    **base,
                    "reason": "text_exceeds_positions",
                    "caption_tokens": len(ids),
                    "detail": str(exc),
                }
            )
            continue
        text_rows = int(text.input_ids.shape[0])
        native_rows = text_rows + features.rows
        record = {
            **base,
            "caption_tokens": len(ids),
            "text_rows": text_rows,
            "native_rows": native_rows,
        }
        if native_rows > limit:
            excluded.append({**record, "reason": "native_exceeds_positions"})
            continue
        admitted.append(index)
        answers[index] = ids
        entries.append({**record, "caption_ids_sha256": sha256_hex(canonical(list(ids)).encode())})
    plan = {
        "schema": PLAN_SCHEMA,
        "order_version": ORDER_VERSION,
        "compile_seed_version": COMPILE_SEED_VERSION,
        "features_manifest_sha256": features.manifest_sha256,
        "codec_identity": dict(codec.identity),
        "contract": dataclasses.asdict(contract),
        "native_config_digest": native_config.digest(),
        "position_limit": limit,
        "prefix_rows": features.rows,
        "block_size": block_size,
        "admitted": entries,
        "excluded": excluded,
        "counts": {
            "samples": len(features),
            "admitted": len(admitted),
            "excluded": len(excluded),
        },
    }
    plan = json.loads(canonical(plan))
    if len(admitted) < min_admitted:
        raise EngtestRefused(
            f"only {len(admitted)} of {len(features)} samples fit the native position "
            f"limit {limit}; at least {min_admitted} are required"
        )
    return DataPlan(
        codec.prompt_ids,
        tuple(admitted),
        answers,
        plan,
        sha256_hex(canonical(plan).encode()),
    )


def epoch_order(admitted: Sequence[int], *, seed: int, epoch: int) -> tuple[int, ...]:
    """Return a seed- and epoch-keyed permutation that needs no RNG state."""

    def key(index: int) -> bytes:
        return hashlib.sha256(f"{ORDER_VERSION}:{seed}:{epoch}:{index}".encode()).digest()

    return tuple(sorted(admitted, key=key))


def compile_seed(seed: int, micro: int) -> int:
    """Return the corruption seed of one micro-step as a pure function of its index."""
    digest = hashlib.sha256(f"{COMPILE_SEED_VERSION}:{seed}:{micro}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --------------------------------------------------------------------------------------
# Configuration


def _integer(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise EngtestRefused(f"{name} must be an integer >= {minimum}")
    return value


def _real(value: object, name: str, *, low: float, high: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < low:
        raise EngtestRefused(f"{name} must be a finite number >= {low}")
    if high is not None and value >= high:
        raise EngtestRefused(f"{name} must be below {high}")
    return float(value)


@dataclass(frozen=True)
class TrainConfig:
    """Everything that changes the trained numbers; its digest binds checkpoints."""

    steps: int
    grad_accum: int = 4
    lr: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    block_size: int = 32
    seed: int = 0
    objective_policy: str = REFERENCE_POLICY
    min_admitted: int = 1

    def __post_init__(self) -> None:
        _integer(self.steps, "steps", minimum=1)
        _integer(self.grad_accum, "grad_accum", minimum=1)
        _integer(self.block_size, "block_size", minimum=1)
        _integer(self.seed, "seed", minimum=0)
        _integer(self.min_admitted, "min_admitted", minimum=1)
        if _real(self.lr, "lr", low=0.0) == 0.0:
            raise EngtestRefused("lr must be positive")
        _real(self.beta1, "beta1", low=0.0, high=1.0)
        _real(self.beta2, "beta2", low=0.0, high=1.0)
        if _real(self.eps, "eps", low=0.0) == 0.0:
            raise EngtestRefused("eps must be positive")
        _real(self.weight_decay, "weight_decay", low=0.0)
        if _real(self.max_grad_norm, "max_grad_norm", low=0.0) == 0.0:
            raise EngtestRefused("max_grad_norm must be positive")
        if self.objective_policy not in (REFERENCE_POLICY, GLOBAL_POLICY):
            raise EngtestRefused("objective_policy must be a named PR4 policy")

    def record(self) -> dict[str, Any]:
        """Return the JSON record of every field."""
        return dataclasses.asdict(self)

    def digest(self) -> str:
        """Return the SHA256 of the canonical record."""
        return sha256_hex(canonical(self.record()).encode())


@dataclass(frozen=True)
class RunControl:
    """Stopping and checkpoint cadence; it does not change the trained numbers."""

    stop_after_step: int | None = None
    deadline_unix: float | None = None
    deadline_margin_s: float = 120.0
    first_step_estimate_s: float = 120.0
    checkpoint_every: int = 0
    final_full_verify: bool = True

    def __post_init__(self) -> None:
        if self.stop_after_step is not None:
            _integer(self.stop_after_step, "stop_after_step", minimum=0)
        if self.deadline_unix is not None:
            _real(self.deadline_unix, "deadline_unix", low=0.0)
        _real(self.deadline_margin_s, "deadline_margin_s", low=0.0)
        _real(self.first_step_estimate_s, "first_step_estimate_s", low=0.0)
        _integer(self.checkpoint_every, "checkpoint_every", minimum=0)
        if type(self.final_full_verify) is not bool:
            raise EngtestRefused("final_full_verify must be a bool")

    def record(self) -> dict[str, Any]:
        """Return the JSON record of every field."""
        return dataclasses.asdict(self)


def initial_projector(seed: int) -> U2ContinuousProjector:
    """Return the FP32 CPU projector initialised from ``seed`` without touching global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        projector = U2ContinuousProjector()
    check_u2_projector(projector, trainable=True)
    return projector


def make_optimizer(projector: U2ContinuousProjector, config: TrainConfig) -> torch.optim.AdamW:
    """Return AdamW over the projector only, on the plain per-tensor implementation."""
    return torch.optim.AdamW(
        projector.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
        foreach=False,
        fused=False,
    )


# --------------------------------------------------------------------------------------
# Device, RNG and checkpoint state


def _accelerator(device: torch.device) -> Any | None:
    if device.type in ("cuda", "xpu"):
        return getattr(torch, device.type, None)
    return None


def _synchronize(device: torch.device) -> None:
    accelerator = _accelerator(device)
    if accelerator is not None:
        accelerator.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    accelerator = _accelerator(device)
    if accelerator is not None and hasattr(accelerator, "reset_peak_memory_stats"):
        accelerator.reset_peak_memory_stats(device)


def _memory(device: torch.device) -> dict[str, Any]:
    accelerator = _accelerator(device)
    if accelerator is None:
        return {"device": str(device), "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {
        "device": str(device),
        "peak_allocated_bytes": int(accelerator.max_memory_allocated(device)),
        "peak_reserved_bytes": int(accelerator.max_memory_reserved(device)),
    }


def capture_rng(device: torch.device) -> dict[str, Any]:
    """Capture Python, NumPy, torch CPU and accelerator RNG states as tensors and scalars."""
    version, internal, gauss_next = random.getstate()
    name, keys, position, has_gauss, cached = np.random.get_state(legacy=True)
    state: dict[str, Any] = {
        "python": {
            "version": int(version),
            "internal": torch.tensor(internal, dtype=torch.int64),
            "gauss_next": gauss_next,
        },
        "numpy": {
            "name": str(name),
            "keys": torch.from_numpy(np.asarray(keys).astype(np.int64)),
            "pos": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch_cpu": torch.get_rng_state(),
        "device": None,
    }
    accelerator = _accelerator(device)
    if accelerator is not None:
        state["device"] = {"type": device.type, "state": accelerator.get_rng_state(device)}
    return state


def restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    """Restore every RNG captured by :func:`capture_rng`; refuse a device mismatch."""
    python = state["python"]
    random.setstate(
        (
            python["version"],
            tuple(int(value) for value in python["internal"].tolist()),
            python["gauss_next"],
        )
    )
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["name"],
            numpy_state["keys"].numpy().astype(np.uint32),
            numpy_state["pos"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"])
    accelerator = _accelerator(device)
    saved = state["device"]
    if (accelerator is None) != (saved is None) or (
        saved is not None and saved["type"] != device.type
    ):
        raise EngtestRefused("checkpoint accelerator RNG state does not match the device")
    if accelerator is not None:
        accelerator.set_rng_state(saved["state"], device)


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def save_state(run_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically write a never-overwritten checkpoint, its SHA256 sidecar and ``latest.json``."""
    directory = Path(run_dir) / "checkpoints"
    directory.mkdir(exist_ok=True)
    step = payload["step"]
    name = f"state-step{step:06d}.pt"
    final = directory / name
    if final.exists() or final.is_symlink():
        raise EngtestRefused(f"checkpoint {name} already exists")
    temporary = directory / f".{name}.tmp-{os.getpid()}"
    with open(temporary, "xb") as handle:
        torch.save(dict(payload), handle)
        handle.flush()
        os.fsync(handle.fileno())
    info = {
        "schema": STATE_SCHEMA,
        "step": step,
        "file": name,
        "sha256": sha256_file(temporary),
        "bytes": temporary.stat().st_size,
    }
    os.replace(temporary, final)
    _fsync_dir(directory)
    write_json(directory / f"{name}.json", info)
    write_json(directory / "latest.json", info, replace=True)
    return info


def read_state(run_dir: Path, *, step: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a verified checkpoint payload and its record: ``latest.json`` or one step."""
    directory = Path(run_dir) / "checkpoints"
    if step is None:
        info, _ = read_json(directory / "latest.json", "latest checkpoint pointer")
    else:
        info, _ = read_json(directory / f"state-step{step:06d}.pt.json", "checkpoint sidecar")
    match = _CHECKPOINT.fullmatch(str(info.get("file"))) if isinstance(info, dict) else None
    if (
        match is None
        or info.get("schema") != STATE_SCHEMA
        or int(match.group(1)) != info.get("step")
        or (step is not None and info.get("step") != step)
    ):
        raise EngtestRefused("checkpoint record is malformed")
    sidecar, _ = read_json(directory / f"{info['file']}.json", "checkpoint sidecar")
    if sidecar != info:
        raise EngtestRefused("checkpoint pointer differs from its sidecar")
    path = _regular_file(directory / info["file"], "checkpoint")
    if path.stat().st_size != info.get("bytes") or sha256_file(path) != info.get("sha256"):
        raise EngtestRefused("checkpoint bytes differ from the recorded SHA256")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != STATE_SCHEMA
        or payload.get("step") != info["step"]
    ):
        raise EngtestRefused("checkpoint payload is malformed")
    return payload, info


# --------------------------------------------------------------------------------------
# Training


def _check_contract(forward: U2NativeForward, contract: TextTokenContract) -> None:
    identity = forward.identity
    tokens = forward.tokens
    if (
        contract.tokenizer_digest,
        contract.vocab_size,
        contract.mask_token_id,
        contract.eoa_token_id,
        contract.boa_token_id,
    ) != (
        identity.tokenizer_digest,
        identity.vocab_size,
        tokens.mask,
        tokens.eoa,
        tokens.boa,
    ):
        raise EngtestRefused("text contract differs from the bound model")


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "first": None, "median": None, "max": None, "total": 0.0}
    return {
        "count": len(values),
        "first": values[0],
        "median": statistics.median(values),
        "max": max(values),
        "total": sum(values),
    }


def train(
    *,
    forward: U2NativeForward,
    features: FeatureSet,
    codec: CaptionCodec,
    contract: TextTokenContract,
    native_config: NativeConfigV1,
    config: TrainConfig,
    control: RunControl,
    run_dir: Path | str,
    label: str,
    resume: bool,
    clock: Callable[[], float] = time.time,
    identities: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the projector to ``config.steps`` or until a forced or deadline stop.

    A fresh run needs a new ``run_dir``; ``resume`` continues the run in an
    existing one from ``checkpoints/latest.json``. Each invocation writes
    ``steps-{label}.jsonl`` and ``run-{label}.json`` exclusively and leaves a
    checkpoint at its final step. Returns the run record.
    """
    if type(forward) is not U2NativeForward:
        raise EngtestRefused("forward must be a U2NativeForward")
    if type(native_config) is not NativeConfigV1:
        raise EngtestRefused("native_config must be a NativeConfigV1")
    if not _LABEL.fullmatch(label):
        raise EngtestRefused("label must be 1-32 lowercase letters, digits or hyphens")
    _check_contract(forward, contract)
    run_dir = Path(run_dir)
    if resume:
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise EngtestRefused("resume needs the existing run directory")
    else:
        try:
            run_dir.mkdir()
        except FileExistsError as exc:
            raise EngtestRefused("a fresh run needs a new run directory") from exc
    for name in (f"run-{label}.json", f"steps-{label}.jsonl"):
        if (run_dir / name).exists() or (run_dir / name).is_symlink():
            raise EngtestRefused(f"{name} already exists; use a new label")

    plan = build_data_plan(
        features,
        codec,
        contract,
        native_config=native_config,
        capacity=forward.capacity,
        block_size=config.block_size,
        min_admitted=config.min_admitted,
    )
    plan_path = run_dir / "data-plan.json"
    if resume:
        stored, _ = read_json(plan_path, "data plan")
        if sha256_hex(canonical(stored).encode()) != plan.digest:
            raise EngtestRefused("resume refused: the data plan differs from the run's plan")
    else:
        write_json(plan_path, dict(plan.record))

    device = forward.device
    manifest = projector_manifest(
        forward,
        feature_identity=features.feature_identity,
        objective_policy=config.objective_policy,
    )
    context = {
        "train_config_digest": config.digest(),
        "native_config_digest": native_config.digest(),
        "data_plan_digest": plan.digest,
        "features_manifest_sha256": features.manifest_sha256,
        "projector_manifest_sha256": sha256_hex(canonical(manifest).encode()),
        "codec_identity": dict(codec.identity),
        "binding": dict(forward.binding),
    }
    resumed: dict[str, Any] | None = None
    if resume:
        payload, resumed = read_state(run_dir)
        for key, value in context.items():
            if payload.get(key) != value:
                raise EngtestRefused(f"resume refused: {key} differs from the checkpoint")
        step = payload["step"]
        if (
            type(step) is not int
            or not 0 <= step <= config.steps
            or payload.get("cursor") != step * config.grad_accum
        ):
            raise EngtestRefused("resume refused: checkpoint step or data cursor is inconsistent")
        try:
            projector = load_projector_checkpoint(payload["projector"], expected_manifest=manifest)
        except ValueError as exc:
            raise EngtestRefused(f"resume refused: {exc}") from exc
        projector = projector.to(device)
        optimizer = make_optimizer(projector, config)
        optimizer.load_state_dict(payload["optimizer"])
        restore_rng(payload["rng"], device)
        last_saved: int | None = step
    else:
        step = 0
        projector = initial_projector(config.seed).to(device)
        optimizer = make_optimizer(projector, config)
        last_saved = None
    check_u2_projector(projector, trainable=True)
    start_step = step

    def state(at: int) -> dict[str, Any]:
        return {
            "schema": STATE_SCHEMA,
            "step": at,
            "cursor": at * config.grad_accum,
            "label": label,
            "projector": save_projector_checkpoint(projector, manifest),
            "optimizer": _to_cpu(optimizer.state_dict()),
            "rng": capture_rng(device),
            "train_config": config.record(),
            **context,
        }

    orders: dict[int, tuple[int, ...]] = {}

    def sample_at(micro: int) -> int:
        epoch, position = divmod(micro, len(plan.admitted))
        if epoch not in orders:
            orders.clear()
            orders[epoch] = epoch_order(plan.admitted, seed=config.seed, epoch=epoch)
        return orders[epoch][position]

    started = clock()
    step_times: list[float] = []
    losses: list[float] = []
    peaks: list[dict[str, Any]] = []
    status = "completed"
    with open(run_dir / f"steps-{label}.jsonl", "x", encoding="utf-8") as log:
        while step < config.steps:
            if control.stop_after_step is not None and step >= control.stop_after_step:
                status = "forced_stop"
                break
            if control.deadline_unix is not None:
                estimate = max(step_times, default=control.first_step_estimate_s)
                if clock() + estimate + control.deadline_margin_s > control.deadline_unix:
                    status = "deadline_stop"
                    break
            began = clock()
            _reset_peak(device)
            optimizer.zero_grad(set_to_none=True)
            micros = []
            for offset in range(config.grad_accum):
                micro = step * config.grad_accum + offset
                index = sample_at(micro)
                seed = compile_seed(config.seed, micro)
                text = compile_text_batch(
                    [denoise_sample(index, plan.prompt_ids, plan.answers[index])],
                    contract=contract,
                    seed=seed,
                    block_size=config.block_size,
                    max_positions=native_config.max_positions,
                )
                batch = prepare_native_batch(text, {index: features.prefix(index)}, native_config)
                output = forward.forward(batch, projector)
                result = native_objective(output, policy=config.objective_policy)
                loss = float(result.loss.detach())
                if not math.isfinite(loss):
                    raise EngtestFailed(f"non-finite loss at step {step + 1}, micro-step {offset}")
                (result.loss / config.grad_accum).backward()
                micros.append(
                    {
                        "micro": micro,
                        "sample_index": index,
                        "candidate_index": features.samples[index]["candidate_index"],
                        "compile_seed": seed,
                        "batch_digest": batch.digest,
                        "native_rows": batch.length,
                        "supervised_weight": float(result.global_weight),
                        "supervised_skip": bool(result.supervised_skip),
                        "loss": loss,
                    }
                )
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    projector.parameters(), config.max_grad_norm, foreach=False
                )
            )
            if not math.isfinite(grad_norm):
                raise EngtestFailed(f"non-finite gradient norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            forward.verify_frozen()
            _synchronize(device)
            step += 1
            elapsed = clock() - began
            memory = _memory(device)
            step_times.append(elapsed)
            peaks.append(memory)
            losses.append(sum(item["loss"] for item in micros) / len(micros))
            record = {
                "schema": STEP_SCHEMA,
                "label": label,
                "step": step,
                "micros": micros,
                "loss_mean": losses[-1],
                "grad_norm": grad_norm,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "step_time_s": elapsed,
                "memory": memory,
            }
            log.write(canonical(record) + "\n")
            log.flush()
            os.fsync(log.fileno())
            if control.checkpoint_every and step % control.checkpoint_every == 0:
                save_state(run_dir, state(step))
                last_saved = step

    if last_saved != step:
        checkpoint = save_state(run_dir, state(step))
    else:
        checkpoint, _ = read_json(
            run_dir / "checkpoints" / f"state-step{step:06d}.pt.json", "checkpoint sidecar"
        )
    if control.final_full_verify:
        forward.verify_frozen(full=True)
        frozen = "full_rehash_passed"
    else:
        frozen = "flags_checked_each_step"
    allocated = [item["peak_allocated_bytes"] for item in peaks]
    reserved = [item["peak_reserved_bytes"] for item in peaks]
    result_record = {
        "schema": RUN_SCHEMA,
        "purpose": "engineering-test",
        "scientific_claim": "none",
        "label": label,
        "status": status,
        "start_step": start_step,
        "end_step": step,
        "target_steps": config.steps,
        "resumed_from": resumed,
        "checkpoint": checkpoint,
        "train_config": config.record(),
        "control": control.record(),
        **context,
        "data_plan_counts": plan.record["counts"],
        "frozen_check": frozen,
        "loss_mean": {
            "first": losses[0] if losses else None,
            "last": losses[-1] if losses else None,
        },
        "timing": {"wall_s": clock() - started, "step_time_s": _summary(step_times)},
        "memory": {
            "device": str(device),
            "peak_allocated_bytes": max(allocated) if None not in allocated and allocated else None,
            "peak_reserved_bytes": max(reserved) if None not in reserved and reserved else None,
        },
        "identities": dict(identities or {}),
    }
    write_json(run_dir / f"run-{label}.json", result_record)
    return result_record


# --------------------------------------------------------------------------------------
# Continuity check


def _read_steps(path: Path) -> list[dict[str, Any]]:
    _regular_file(path, "step log")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _micro_keys(record: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (item["micro"], item["sample_index"], item["compile_seed"], item["batch_digest"])
        for item in record["micros"]
    ]


def verify_continuity(
    run_dir: Path | str,
    reference_dir: Path | str,
    *,
    first_label: str = "part-a",
    resume_label: str = "part-b",
    reference_label: str = "reference",
    loss_rtol: float = 0.0,
    loss_atol: float = 0.0,
    projector_rtol: float = 0.0,
    update_rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare a forced-stop plus resume run with an uninterrupted reference run.

    The schedule (sample, compile seed and batch digest of every micro-step)
    must match exactly. Losses and the final projector must agree within the
    given tolerances; zero tolerances demand bitwise equality. ``projector_rtol``
    bounds the final-weight distance relative to the reference weights and
    ``update_rtol`` bounds it relative to the reference's movement from its
    seeded initial projector. Bitwise flags are reported either way.
    """
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    failures: list[str] = []
    first, _ = read_json(run_dir / f"run-{first_label}.json", "first run record")
    second, _ = read_json(run_dir / f"run-{resume_label}.json", "resumed run record")
    reference, _ = read_json(reference_dir / f"run-{reference_label}.json", "reference record")
    total = reference.get("end_step")
    if first.get("status") != "forced_stop":
        failures.append("first part did not end in a forced stop")
    if reference.get("status") != "completed" or reference.get("start_step") != 0:
        failures.append("reference run did not complete from step 0")
    if second.get("status") != "completed" or second.get("end_step") != total:
        failures.append("resumed part did not complete at the reference step")
    resumed = second.get("resumed_from") or {}
    if (
        resumed.get("step") != first.get("end_step")
        or resumed.get("sha256") != (first.get("checkpoint") or {}).get("sha256")
        or second.get("start_step") != first.get("end_step")
    ):
        failures.append("resumed part did not start from the first part's final checkpoint")
    for key in (
        "train_config_digest",
        "native_config_digest",
        "data_plan_digest",
        "features_manifest_sha256",
        "projector_manifest_sha256",
        "binding",
    ):
        if not first.get(key) == second.get(key) == reference.get(key):
            failures.append(f"{key} differs between the parts and the reference")
    steps = _read_steps(run_dir / f"steps-{first_label}.jsonl") + _read_steps(
        run_dir / f"steps-{resume_label}.jsonl"
    )
    expected = _read_steps(reference_dir / f"steps-{reference_label}.jsonl")
    if not isinstance(total, int) or total < 1:
        failures.append("reference run has no steps")
        total = 0
    if [item["step"] for item in steps] != list(range(1, total + 1)):
        failures.append("the parts do not cover every step exactly once")
    if [item["step"] for item in expected] != list(range(1, total + 1)):
        failures.append("the reference does not cover every step exactly once")
    schedule_equal = len(steps) == len(expected)
    loss_bitwise = schedule_equal
    max_loss_relative = 0.0
    # Length mismatches are reported above and by the schedule check, so the
    # loss comparison runs over the common prefix.
    for got, want in zip(steps, expected, strict=False):
        if _micro_keys(got) != _micro_keys(want):
            schedule_equal = False
        for a, b in zip(got["micros"], want["micros"], strict=False):
            difference = abs(a["loss"] - b["loss"])
            loss_bitwise = loss_bitwise and difference == 0.0
            max_loss_relative = max(max_loss_relative, difference / max(abs(b["loss"]), 1e-12))
            if difference > loss_atol + loss_rtol * abs(b["loss"]):
                failures.append(f"step {got['step']} micro {a['micro']} loss outside tolerance")
    if not schedule_equal:
        failures.append("micro-step schedule differs from the reference")
    projector = {
        "bitwise": False,
        "relative_l2": None,
        "relative_update_l2": None,
        "optimizer_bitwise": False,
    }
    seed = (reference.get("train_config") or {}).get("seed")
    if total:
        try:
            got_state, _ = read_state(run_dir, step=total)
            want_state, _ = read_state(reference_dir, step=total)
        except (EngtestRefused, OSError) as exc:
            failures.append(f"final checkpoint unreadable: {exc}")
        else:
            a_state = got_state["projector"]["state"]
            b_state = want_state["projector"]["state"]
            numerator = sum(
                float((a_state[k].double() - b_state[k].double()).square().sum()) for k in b_state
            )
            denominator = sum(float(b_state[k].double().square().sum()) for k in b_state)
            relative = math.sqrt(numerator) / max(math.sqrt(denominator), 1e-30)
            # The distance between the runs relative to how far the reference moved from
            # its seeded initial projector: a lost optimizer state or a restart from the
            # initial weights shows up here even when the weights barely moved.
            update = None
            if type(seed) is int and seed >= 0:
                start = initial_projector(seed).state_dict()
                movement = math.sqrt(
                    sum(
                        float((b_state[k].double() - start[k].double()).square().sum())
                        for k in b_state
                    )
                )
                update = math.sqrt(numerator) / movement if movement > 0.0 else None
            projector = {
                "bitwise": all(torch.equal(a_state[k], b_state[k]) for k in b_state),
                "relative_l2": relative,
                "relative_update_l2": update,
                "optimizer_bitwise": _same(got_state["optimizer"], want_state["optimizer"]),
            }
            if relative > projector_rtol:
                failures.append("final projector outside tolerance")
            if update is None or update > update_rtol:
                failures.append("final projector update outside tolerance")
    for record in (first, second, reference):
        if record.get("frozen_check") not in ("full_rehash_passed", "flags_checked_each_step"):
            failures.append(f"{record.get('label')} has no frozen-weight check")
    return {
        "schema": CONTINUITY_SCHEMA,
        "scientific_claim": "none",
        "passed": not failures,
        "failures": failures,
        "steps": total,
        "forced_stop_step": first.get("end_step"),
        "schedule_equal": schedule_equal,
        "loss_bitwise": loss_bitwise,
        "max_loss_relative_difference": max_loss_relative,
        "projector": projector,
        "tolerances": {
            "loss_rtol": loss_rtol,
            "loss_atol": loss_atol,
            "projector_rtol": projector_rtol,
            "update_rtol": update_rtol,
        },
        "frozen_checks": {
            str(record.get("label")): record.get("frozen_check")
            for record in (first, second, reference)
        },
        "memory": {
            str(record.get("label")): record.get("memory") for record in (first, second, reference)
        },
        "step_time_s": {
            str(record.get("label")): (record.get("timing") or {}).get("step_time_s")
            for record in (first, second, reference)
        },
    }


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b
