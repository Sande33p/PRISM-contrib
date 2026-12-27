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

Two diagnostics change no trained number. :func:`deterministic_mode` switches
torch to its deterministic kernels (warn-only) and counts the operations that
have none, because job 9262160 showed that two uninterrupted bf16 runs on one
XPU already differ. :func:`evaluate_projector` scores a held-out feature set,
disjoint from the training set, with one fixed mask per sample, so checkpoints
and runs can be compared on the same masked tokens.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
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
from src.modules.projector import (
    U2_FEATURE_DIM,
    U2_HIDDEN_SIZE,
    U2ContinuousProjector,
    check_u2_projector,
)
from src.objectives.masked_categorical import GLOBAL_POLICY, REFERENCE_POLICY

FEATURES_SCHEMA = "prism_u2_engtest_features_v1"
PLAN_SCHEMA = "prism_u2_engtest_data_plan_v1"
STATE_SCHEMA = "prism_u2_engtest_state_v1"
STEP_SCHEMA = "prism_u2_engtest_step_v1"
RUN_SCHEMA = "prism_u2_engtest_run_v1"
CONTINUITY_SCHEMA = "prism_u2_engtest_continuity_v3"
HELDOUT_SCHEMA = "prism_u2_engtest_heldout_v1"
ORDER_VERSION = "prism-u2-engtest-order-v1"
COMPILE_SEED_VERSION = "prism-u2-engtest-compile-v1"
HELDOUT_SEED_VERSION = "prism-u2-engtest-heldout-v1"
# The text torch's warn-only alerts carry (aten alertNotDeterministic).
ALERT_MARK = "does not have a deterministic implementation"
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

    Accepted encodings are kept per caption, so a second data plan in the same
    process (the reference run) skips the tokenizer and its binding check. In
    job 9260742 each training run spent about 343 s before its first step, most
    likely here: 416 captions, each with a ``verify_binding`` that fingerprints
    the tokenizer and rehashes its files. A cached result is one that passed
    that check; refusals are not cached.
    """
    rendered = bound_tokenizer.render(system_prompt=system_prompt, user_text=user_prompt)
    forbidden = frozenset(EXPECTED_SPECIAL_TOKEN_IDS.values()) | frozenset(
        int(value) for value in special_ids
    )
    accepted: dict[str, tuple[int, ...]] = {}

    def encode(caption: str) -> tuple[int, ...]:
        if type(caption) is not str or not caption.strip():
            raise EngtestRefused("caption must be a nonempty string")
        cached = accepted.get(caption)
        if cached is not None:
            return cached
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
        accepted[caption] = ids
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
        if self.objective_policy == GLOBAL_POLICY and self.grad_accum > 1:
            # Each micro-step normalises by its own weight and the loop divides by
            # grad_accum, so the window would be a mean of means, not one weighted mean.
            raise EngtestRefused(
                f"objective_policy {GLOBAL_POLICY} needs grad_accum 1: accumulation "
                "would average per-micro-step means instead of taking one weighted mean"
            )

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
    """Return the FP32 CPU projector initialised from ``seed`` without touching global RNG.

    Only the CPU generator is seeded, inside a fork that restores it afterwards.
    ``torch.manual_seed`` would also reseed every accelerator generator, which a
    fork over no devices does not restore.
    """
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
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


UNCOMMITTED_DIR = "uncommitted"
_CHECKPOINT_FILE = re.compile(r"state-step(\d{6})\.pt(?:\.json)?")


def set_aside_uncommitted(run_dir: Path, committed: int) -> list[str]:
    """Move checkpoint files of steps after ``committed`` into ``checkpoints/uncommitted/``.

    ``latest.json`` is the commit point and :func:`save_state` writes it last,
    so a checkpoint or sidecar of a later step is what a save interrupted before
    its commit left behind. Left in place, it would stop the resumed run from
    saving that step. Nothing is deleted or overwritten: a name that is already
    set aside gets a numeric suffix. Return the moved names relative to
    ``checkpoints/``.
    """
    directory = Path(run_dir) / "checkpoints"
    names = []
    for entry in sorted(directory.iterdir()):
        match = _CHECKPOINT_FILE.fullmatch(entry.name)
        if match is None or int(match.group(1)) <= committed:
            continue
        if entry.is_symlink() or not entry.is_file():
            raise EngtestRefused(f"resume refused: checkpoints/{entry.name} is not a regular file")
        names.append(entry.name)
    if not names:
        return []
    target = directory / UNCOMMITTED_DIR
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise EngtestRefused(f"resume refused: checkpoints/{UNCOMMITTED_DIR} is not a directory")
    target.mkdir(exist_ok=True)
    moved = []
    for name in names:
        destination, suffix = target / name, 0
        while destination.exists() or destination.is_symlink():
            suffix += 1
            destination = target / f"{name}.{suffix}"
        os.rename(directory / name, destination)  # one job owns the run directory
        moved.append(f"{UNCOMMITTED_DIR}/{destination.name}")
    _fsync_dir(target)
    _fsync_dir(directory)
    return moved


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
    try:
        run_identities = json.loads(canonical(dict(identities or {})))
    except (TypeError, ValueError) as exc:
        raise EngtestRefused("identities must be JSON") from exc
    resumed: dict[str, Any] | None = None
    set_aside: list[str] = []
    if resume:
        payload, resumed = read_state(run_dir)
        for key, value in context.items():
            if payload.get(key) != value:
                raise EngtestRefused(f"resume refused: {key} differs from the checkpoint")
        # The continuity check makes the same comparison between the run records.
        if not isinstance(payload.get("identities"), dict) or _cross_job_identities(
            payload["identities"]
        ) != _cross_job_identities(run_identities):
            raise EngtestRefused(
                "resume refused: identities differ from the checkpoint in more than "
                "the PBS job id and device uuid"
            )
        step = payload["step"]
        if (
            type(step) is not int
            or not 0 <= step <= config.steps
            or payload.get("cursor") != step * config.grad_accum
        ):
            raise EngtestRefused("resume refused: checkpoint step or data cursor is inconsistent")
        problems = _optimizer_problems(payload.get("optimizer"), step)
        problems += _rng_problems(payload.get("rng"))
        if problems:
            raise EngtestRefused("resume refused: the checkpoint " + "; ".join(problems))
        try:
            projector = load_projector_checkpoint(payload["projector"], expected_manifest=manifest)
        except ValueError as exc:
            raise EngtestRefused(f"resume refused: {exc}") from exc
        projector = projector.to(device)
        optimizer = make_optimizer(projector, config)
        optimizer.load_state_dict(payload["optimizer"])
        restore_rng(payload["rng"], device)
        set_aside = set_aside_uncommitted(run_dir, step)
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
            "identities": run_identities,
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
        "set_aside_checkpoints": set_aside,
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
        "identities": run_identities,
    }
    write_json(run_dir / f"run-{label}.json", result_record)
    return result_record


# --------------------------------------------------------------------------------------
# Held-out scoring
#
# A diagnostic only: it trains nothing and changes no checkpoint, so the frozen
# continuity check is unaffected. Every held-out sample is scored with one fixed
# corruption seed derived from its candidate index alone, so any two projectors (two
# checkpoints, two runs, two jobs) are scored on exactly the same masked tokens.


def heldout_seed(candidate_index: int) -> int:
    """Return the fixed corruption seed of one held-out sample."""
    digest = hashlib.sha256(f"{HELDOUT_SEED_VERSION}:{candidate_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _selected_split(features: FeatureSet) -> str | None:
    split = features.manifest.get("split")
    selected = split.get("selected") if isinstance(split, Mapping) else None
    return selected if _short_string(selected) else None


def check_heldout_features(fit: FeatureSet, heldout: FeatureSet) -> dict[str, Any]:
    """Refuse a held-out set that overlaps the training set or comes from other inputs.

    The two sets must share the feature identity, the dataset revision and the
    prefix length, name different splits, and share no candidate, source digest
    or group. Returns a summary without any caption or object identifier.
    """
    if heldout.manifest_sha256 == fit.manifest_sha256:
        raise EngtestRefused("held-out features are the training features")
    if dict(heldout.feature_identity) != dict(fit.feature_identity):
        raise EngtestRefused("held-out features come from another encoder or codec")
    if heldout.source_revision != fit.source_revision:
        raise EngtestRefused("held-out features come from another dataset revision")
    if heldout.rows != fit.rows:
        raise EngtestRefused("held-out features have another prefix length")
    fit_split, heldout_split = _selected_split(fit), _selected_split(heldout)
    if heldout_split is None or heldout_split == fit_split:
        raise EngtestRefused("held-out features must name a split other than the training split")
    for key in ("candidate_index", "source_digest", "group_id"):
        seen = {sample.get(key) for sample in fit.samples} - {None}
        if any(sample.get(key) in seen for sample in heldout.samples):
            raise EngtestRefused(f"held-out features share a {key} with the training features")
    return {
        "training_split": fit_split,
        "heldout_split": heldout_split,
        "samples": len(heldout),
        "features_manifest_sha256": heldout.manifest_sha256,
    }


def load_eval_projector(
    run_dir: Path | str | None,
    step: int,
    *,
    forward: U2NativeForward,
    features: FeatureSet,
    config: TrainConfig,
) -> tuple[U2ContinuousProjector, dict[str, Any]]:
    """Return one projector of a run on the forward's device, and where it came from.

    Step 0 is the seeded initial projector, which every run of ``config`` starts
    from. Any other step is that step's verified checkpoint in ``run_dir``, which
    must bind this configuration, training feature set, projector manifest and
    model binding.
    """
    _integer(step, "step", minimum=0)
    manifest = projector_manifest(
        forward,
        feature_identity=features.feature_identity,
        objective_policy=config.objective_policy,
    )
    if step == 0:
        projector = initial_projector(config.seed)
        source: dict[str, Any] = {"step": 0, "source": "initial_projector", "seed": config.seed}
    else:
        if run_dir is None:
            raise EngtestRefused("a checkpoint step needs a run directory")
        payload, info = read_state(Path(run_dir), step=step)
        expected = {
            "train_config_digest": config.digest(),
            "features_manifest_sha256": features.manifest_sha256,
            "projector_manifest_sha256": sha256_hex(canonical(manifest).encode()),
            "binding": dict(forward.binding),
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise EngtestRefused(f"checkpoint {key} differs from this run")
        try:
            projector = load_projector_checkpoint(payload["projector"], expected_manifest=manifest)
        except ValueError as exc:
            raise EngtestRefused(f"checkpoint projector refused: {exc}") from exc
        source = {"step": step, "source": "checkpoint", "checkpoint": info}
    check_u2_projector(projector, trainable=True)
    return projector.to(forward.device), source


def evaluate_projector(
    *,
    forward: U2NativeForward,
    heldout: FeatureSet,
    plan: DataPlan,
    projector: U2ContinuousProjector,
    contract: TextTokenContract,
    native_config: NativeConfigV1,
    config: TrainConfig,
) -> dict[str, Any]:
    """Score every admitted held-out sample once; no backward pass, no optimizer.

    ``U2NativeForward`` refuses no-grad mode, so each sample runs with autograd
    on and its graph is dropped before the next one. Every RNG state is restored
    afterwards and the projector must be left without gradients. The loss is the
    PR4 objective of ``config.objective_policy``; ``weighted_loss_mean`` weights
    each sample by its supervised (masked answer) token count.
    """
    if type(forward) is not U2NativeForward:
        raise EngtestRefused("forward must be a U2NativeForward")
    _check_contract(forward, contract)
    if plan.record.get("features_manifest_sha256") != heldout.manifest_sha256:
        raise EngtestRefused("the held-out plan was built for other features")
    device = forward.device
    saved = capture_rng(device)
    records: list[dict[str, Any]] = []
    try:
        for index in plan.admitted:
            sample = heldout.samples[index]
            seed = heldout_seed(sample["candidate_index"])
            text = compile_text_batch(
                [denoise_sample(index, plan.prompt_ids, plan.answers[index])],
                contract=contract,
                seed=seed,
                block_size=config.block_size,
                max_positions=native_config.max_positions,
            )
            batch = prepare_native_batch(text, {index: heldout.prefix(index)}, native_config)
            output = forward.forward(batch, projector)
            result = native_objective(output, policy=config.objective_policy)
            loss = float(result.loss.detach())
            weight = float(result.global_weight)
            skip = bool(result.supervised_skip)
            del output, result
            if not math.isfinite(loss):
                raise EngtestFailed(f"non-finite held-out loss for sample {index}")
            records.append(
                {
                    "sample_index": index,
                    "candidate_index": sample["candidate_index"],
                    "compile_seed": seed,
                    "batch_digest": batch.digest,
                    "native_rows": batch.length,
                    "supervised_weight": weight,
                    "supervised_skip": skip,
                    "loss": loss,
                }
            )
    finally:
        restore_rng(saved, device)
    if any(parameter.grad is not None for parameter in projector.parameters()):
        raise EngtestFailed("held-out scoring left a projector gradient")
    forward.verify_frozen()
    scored = [record for record in records if not record["supervised_skip"]]
    weight = sum(record["supervised_weight"] for record in scored)
    return {
        "schema": HELDOUT_SCHEMA,
        "plan_digest": plan.digest,
        "count": len(records),
        "scored": len(scored),
        "supervised_weight": weight,
        "loss_mean": statistics.fmean(r["loss"] for r in scored) if scored else None,
        "weighted_loss_mean": (
            sum(r["loss"] * r["supervised_weight"] for r in scored) / weight if weight else None
        ),
        "batch_digests_sha256": sha256_hex(
            canonical([record["batch_digest"] for record in records]).encode()
        ),
        "samples": records,
    }


# --------------------------------------------------------------------------------------
# Deterministic mode
#
# torch.use_deterministic_algorithms(True) selects deterministic kernels where torch has
# them; on XPU it also turns on oneDNN's deterministic matmul, as does
# torch.backends.mkldnn.deterministic. warn_only=True keeps an operation without a
# deterministic kernel running and only alerts; the alerts are counted per operation so
# a run reports exactly which operations could still differ. It changes kernels, not
# the trained configuration.


def determinism_state() -> dict[str, bool]:
    """Return torch's global determinism switches."""
    import torch.utils.deterministic

    return {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        "mkldnn_deterministic": bool(torch.backends.mkldnn.deterministic),
        "fill_uninitialized_memory": bool(torch.utils.deterministic.fill_uninitialized_memory),
    }


class DeterminismAlerts:
    """Counts of torch's nondeterminism alerts by operation, bounded in size."""

    LIMIT = 64

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.dropped = 0

    def note(self, message: str) -> None:
        """Count one alert under the operation name that starts its message."""
        operation = message.split(ALERT_MARK, 1)[0].strip()[:160] or "unknown"
        if operation in self.counts:
            self.counts[operation] += 1
        elif len(self.counts) < self.LIMIT:
            self.counts[operation] = 1
        else:
            self.dropped += 1

    def record(self) -> dict[str, Any]:
        """Return the JSON record: counts by operation, the overflow and the total."""
        return {
            "operations": dict(sorted(self.counts.items())),
            "dropped": self.dropped,
            "total": sum(self.counts.values()) + self.dropped,
        }


@contextlib.contextmanager
def deterministic_mode(enabled: bool) -> Iterator[DeterminismAlerts]:
    """Optionally select deterministic kernels (warn-only) and count alerts inside.

    Alerts are taken out of the warning stream and counted, each one, whatever
    the warning filters; other warnings pass through unchanged. Every switch is
    restored on exit.
    """
    if type(enabled) is not bool:
        raise EngtestRefused("deterministic mode must be a bool")
    alerts = DeterminismAlerts()
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.mkldnn.deterministic,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("always", message=f".*{re.escape(ALERT_MARK)}")
        shown = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
            if ALERT_MARK in str(message):
                alerts.note(str(message))
            else:
                shown(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        try:
            if enabled:
                torch.use_deterministic_algorithms(True, warn_only=True)
                torch.backends.mkldnn.deterministic = True
            yield alerts
        finally:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
            torch.backends.mkldnn.deterministic = previous[2]


# --------------------------------------------------------------------------------------
# Continuity check
#
# The check reads evidence that a job has already written, so it trusts none of it.
# Every record is parsed strictly (no NaN, Infinity or out-of-range number) and
# validated for schema, fields, types and bindings before any comparison. A problem is
# a listed failure, never an exception or a silent skip, and a pass also needs every
# check to have run on valid evidence.

# The context train() binds into every run record and checkpoint payload.
CONTEXT_FIELDS = (
    "train_config_digest",
    "native_config_digest",
    "data_plan_digest",
    "features_manifest_sha256",
    "projector_manifest_sha256",
    "codec_identity",
    "binding",
)
# The identities tools/u2_engtest/train_projector.py records; a test pins the two.
RUN_IDENTITY_FIELDS = (
    "u2_provenance_sha256",
    "source_manifest_sha256",
    "imported_source_manifest_sha256",
    "asset_manifest_sha256",
    "checkpoint_repository",
    "checkpoint_revision",
    "checkpoint_variant",
    "checkpoint_index_sha256",
    "checkpoint_config_sha256",
    "checkpoint_shard_sha256s",
    "tokenizer_digest",
    "renderer_revision",
    "tokenizer_artifact_sha256s",
    "special_token_ids",
    "runtime",
)
_IDENTITY_TEXT = (
    "checkpoint_repository",
    "checkpoint_revision",
    "tokenizer_digest",
    "renderer_revision",
)
# The runtime identity train_projector.runtime_record() writes, in its order; a test
# pins the two, and determinism_state() to DETERMINISM_SWITCHES.
RUNTIME_PACKAGES = (
    "torch",
    "transformers",
    "safetensors",
    "numpy",
    "intel-extension-for-pytorch",
)
DETERMINISM_SWITCHES = (
    "deterministic_algorithms",
    "deterministic_warn_only",
    "mkldnn_deterministic",
    "fill_uninitialized_memory",
)
RUNTIME_FIELDS = (
    "python_version",
    "platform",
    "package_versions",
    "device",
    "device_identity",
    *DETERMINISM_SWITCHES,
    "pbs_jobid",
)
# The fields train() writes for every micro-step.
MICRO_FIELDS = (
    "micro",
    "sample_index",
    "candidate_index",
    "compile_seed",
    "batch_digest",
    "native_rows",
    "supervised_weight",
    "supervised_skip",
    "loss",
)
FROZEN_CHECKS = ("full_rehash_passed", "flags_checked_each_step")
CONTINUITY_CHECKS = ("records", "step_logs", "checkpoints", "projector")
_MAX_LISTED = 20
# Runtime identity that names one PBS job or one physical device. In the two-job layout
# (docs/experiments/u2_engtest_v1.md) the resumed part runs in a later job, perhaps on
# another node, so only it may differ from the first part in these; the first part and
# the reference share one process and must agree on every identity.
PER_JOB_RUNTIME_FIELDS = ("pbs_jobid",)
_DEVICE_UUID = re.compile(r"uuid=[^,)]*")
_JOB_NUMBER = re.compile(r"[0-9]{1,20}")


class _Invalid(Exception):
    """Unusable evidence; deliberately not a ValueError, so no caller mistakes it for one."""


def _no_constant(name: str) -> Any:
    raise _Invalid(f"holds the non-finite constant {name}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _Invalid("holds an out-of-range number")
    return value


def _strict_json(text: str) -> Any:
    """Parse JSON that holds no NaN, Infinity or out-of-range number."""
    try:
        return json.loads(text, parse_constant=_no_constant, parse_float=_finite_float)
    except (ValueError, RecursionError) as exc:  # malformed, too deep or an over-long integer
        raise _Invalid("is not valid JSON") from exc


def _evidence(path: Path, what: str) -> str:
    """Return the text of one bounded, regular UTF-8 evidence file."""
    try:
        if path.is_symlink() or not path.is_file():
            raise _Invalid(f"{path.name} ({what}) is missing or not a regular file")
        with open(path, "rb") as handle:
            data = handle.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise _Invalid(f"{path.name} ({what}) is unreadable: {type(exc).__name__}") from exc
    if len(data) > MAX_JSON_BYTES:
        raise _Invalid(f"{path.name} ({what}) exceeds {MAX_JSON_BYTES} bytes")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _Invalid(f"{path.name} ({what}) is not UTF-8") from exc


def _read_record(path: Path) -> Any:
    text = _evidence(path, "run record")
    try:
        return _strict_json(text)
    except _Invalid as exc:
        raise _Invalid(f"{path.name} {exc}") from None


def _real_value(value: object) -> float | None:
    """Return a finite int or float as a float; None for anything else, bool included."""
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:  # an integer beyond the float range
        return None
    return number if math.isfinite(number) else None


def _count(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value) or _DIGEST.fullmatch(value))


def _checkpoint_info_ok(info: object, step: object) -> bool:
    """Whether ``info`` is the sidecar record save_state() writes for ``step``."""
    if not _count(step) or not isinstance(info, dict):
        return False
    return (
        set(info) == {"schema", "step", "file", "sha256", "bytes"}
        and info["schema"] == STATE_SCHEMA
        and type(info["step"]) is int
        and info["step"] == step
        and info["file"] == f"state-step{step:06d}.pt"
        and isinstance(info["sha256"], str)
        and _HEX.fullmatch(info["sha256"]) is not None
        and _count(info["bytes"], 1)
    )


def _identity_problems(identities: object) -> list[str]:
    if not isinstance(identities, dict):
        return ["has no identities"]
    problems = []
    missing = [key for key in RUN_IDENTITY_FIELDS if key not in identities]
    if missing:
        problems.append("identities lack " + ", ".join(missing))
    for key in RUN_IDENTITY_FIELDS:
        if key not in identities:
            continue
        value = identities[key]
        if key.endswith("_sha256"):
            valid = _is_digest(value)
        elif key == "checkpoint_variant":
            valid = value is None or (isinstance(value, str) and value != "")
        elif key in _IDENTITY_TEXT:
            valid = isinstance(value, str) and value != ""
        elif key == "runtime":
            if isinstance(value, dict):
                problems.extend(_runtime_problems(value))
                continue
            valid = False
        else:  # the two digest maps and the special token ids
            valid = isinstance(value, dict) and len(value) > 0
        if not valid:
            problems.append(f"identity {key} is empty or malformed")
    return problems


def _runtime_field_ok(key: str, value: object) -> bool:
    if key == "package_versions":
        return (
            isinstance(value, dict)
            and set(value) == set(RUNTIME_PACKAGES)
            and isinstance(value["torch"], str)
            and all(
                item is None or (isinstance(item, str) and item != "") for item in value.values()
            )
        )
    if key in DETERMINISM_SWITCHES:
        return type(value) is bool
    if key == "pbs_jobid":
        return value is None or isinstance(value, str)
    return isinstance(value, str) and value != ""  # versions, platform and device names


def _runtime_problems(runtime: Mapping[str, Any]) -> list[str]:
    """Return what is wrong with a runtime identity; runtime_record() writes every field."""
    problems = []
    missing = [key for key in RUNTIME_FIELDS if key not in runtime]
    if missing:
        problems.append("identity runtime lacks " + ", ".join(missing))
    extra = sorted(str(key) for key in runtime if key not in RUNTIME_FIELDS)
    if extra:
        problems.append("identity runtime has unexpected " + ", ".join(extra[:_MAX_LISTED]))
    malformed = [
        key for key in RUNTIME_FIELDS if key in runtime and not _runtime_field_ok(key, runtime[key])
    ]
    if malformed:
        problems.append("identity runtime has malformed " + ", ".join(malformed))
    return problems


def _cross_job_identities(identities: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``identities`` without the runtime fields that name one job or one device.

    Drops ``PER_JOB_RUNTIME_FIELDS`` and masks the ``uuid=`` of ``device_identity``;
    the device model, driver, packages, platform and every other identity stay.
    """
    result = dict(identities)
    runtime = result.get("runtime")
    if isinstance(runtime, dict):
        kept = {key: value for key, value in runtime.items() if key not in PER_JOB_RUNTIME_FIELDS}
        if isinstance(kept.get("device_identity"), str):
            kept["device_identity"] = _DEVICE_UUID.sub("uuid=*", kept["device_identity"])
        result["runtime"] = kept
    return result


def _job_number(record: Mapping[str, Any] | None) -> str | None:
    """Return the numeric part of a record's PBS job id; the server name is never reported."""
    if record is None:
        return None
    runtime = record["identities"].get("runtime")
    job = runtime.get("pbs_jobid") if isinstance(runtime, dict) else None
    if not isinstance(job, str):
        return None
    number = job.split(".", 1)[0]
    return number if _JOB_NUMBER.fullmatch(number) else None


def _run_record_problems(record: object, label: str) -> list[str]:
    """Return what is wrong with one run record's schema, fields, types and bindings."""
    if not isinstance(record, dict):
        return ["is not a JSON object"]
    problems = []
    if record.get("schema") != RUN_SCHEMA or record.get("label") != label:
        problems.append("has the wrong schema or label")
    for key in ("start_step", "end_step", "target_steps"):
        if not _count(record.get(key)):
            problems.append(f"{key} is not a non-negative integer")
    config = record.get("train_config")
    if not isinstance(config, dict) or record.get("train_config_digest") != sha256_hex(
        canonical(config).encode()
    ):
        problems.append("train_config does not match train_config_digest")
    elif not (
        _count(config.get("steps"), 1)
        and _count(config.get("grad_accum"), 1)
        and _count(config.get("seed"))
    ):
        problems.append("train_config has no integer steps, grad_accum or seed")
    elif record.get("target_steps") != config["steps"]:
        problems.append("target_steps differs from the configured steps")
    for key in CONTEXT_FIELDS[:5]:
        if not _is_digest(record.get(key)):
            problems.append(f"{key} is missing or not a digest")
    for key in CONTEXT_FIELDS[5:]:
        value = record.get(key)
        if not isinstance(value, dict) or not value:
            problems.append(f"{key} is missing or empty")
    problems.extend(_identity_problems(record.get("identities")))
    if not _checkpoint_info_ok(record.get("checkpoint"), record.get("end_step")):
        problems.append("checkpoint record is malformed or not at end_step")
    if record.get("frozen_check") not in FROZEN_CHECKS:
        problems.append("has no frozen-weight check")
    return problems


def _micro_problem(item: object, micro: int) -> str | None:
    if not isinstance(item, dict) or set(item) != set(MICRO_FIELDS):
        return "has missing or extra fields"
    if not _count(item["micro"]) or item["micro"] != micro:
        return f"is not micro-step {micro}"
    if not all(_count(item[key]) for key in ("sample_index", "compile_seed", "native_rows")):
        return "has a malformed sample index, compile seed or row count"
    if type(item["candidate_index"]) is not int:
        return "has a malformed candidate index"
    if not _is_digest(item["batch_digest"]):
        return "has a malformed batch digest"
    if type(item["supervised_skip"]) is not bool or _real_value(item["supervised_weight"]) is None:
        return "has a malformed supervised weight or skip flag"
    if _real_value(item["loss"]) is None:
        return "has a loss that is not a finite number"
    return None


def _step_problem(record: object, label: str, grad_accum: int) -> str | None:
    if not isinstance(record, dict):
        return "is not a JSON object"
    if record.get("schema") != STEP_SCHEMA or record.get("label") != label:
        return "has the wrong schema or label"
    step = record.get("step")
    if not _count(step, 1):
        return "has no positive integer step"
    if any(_real_value(record.get(key)) is None for key in ("loss_mean", "grad_norm", "lr")):
        return f"(step {step}) has a malformed loss mean, gradient norm or learning rate"
    micros = record.get("micros")
    if not isinstance(micros, list) or len(micros) != grad_accum:
        return f"(step {step}) does not hold exactly {grad_accum} micro-step records"
    for offset, item in enumerate(micros):
        problem = _micro_problem(item, (step - 1) * grad_accum + offset)
        if problem is not None:
            return f"(step {step}) micro-step record {offset} {problem}"
    return None


def _read_step_log(
    path: Path, label: str, steps: range, grad_accum: int, failures: list[str]
) -> list[dict[str, Any]] | None:
    """Return one step log's validated records in order, or None after listing its problems."""
    try:
        text = _evidence(path, "step log")
    except _Invalid as exc:
        failures.append(str(exc))
        return None
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()  # the newline that ends the last record
    records: list[dict[str, Any]] = []
    problems: list[str] = []
    for number, line in enumerate(lines, 1):
        try:
            record = _strict_json(line)
        except _Invalid as exc:
            problems.append(f"line {number} {exc}")
            continue
        problem = _step_problem(record, label, grad_accum)
        if problem is None:
            records.append(record)
        else:
            problems.append(f"line {number} {problem}")
    if not problems and [record["step"] for record in records] != list(steps):
        problems.append(
            f"does not hold steps {steps.start} to {steps.stop - 1} once each, in order"
        )
    if len(problems) > _MAX_LISTED:
        problems[_MAX_LISTED:] = [f"and {len(problems) - _MAX_LISTED} more problems"]
    failures.extend(f"{path.name}: {problem}" for problem in problems)
    return None if problems else records


def _micro_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    return (item["micro"], item["sample_index"], item["compile_seed"], item["batch_digest"])


# The projector's tensors in optimizer order, the weight and then the bias.
_PROJECTOR_SHAPES = ((U2_HIDDEN_SIZE, U2_FEATURE_DIM), (U2_HIDDEN_SIZE,))
_ADAM_FIELDS = {"step", "exp_avg", "exp_avg_sq"}


def _dense_cpu(value: object, dtype: torch.dtype, shape: tuple[int, ...] | None) -> bool:
    """Whether ``value`` is a dense CPU tensor of ``dtype``; ``None`` means any 1-D non-empty."""
    return (
        isinstance(value, torch.Tensor)
        and value.layout == torch.strided
        and value.device.type == "cpu"
        and value.dtype == dtype
        and (
            tuple(value.shape) == shape
            if shape is not None
            else value.dim() == 1 and value.numel() > 0
        )
    )


def _words(value: object, length: int) -> bool:
    """Whether ``value`` is the int64 tensor of ``length`` 32-bit words an RNG state holds."""
    return (
        isinstance(value, torch.Tensor)
        and _dense_cpu(value, torch.int64, (length,))
        and bool(((value >= 0) & (value <= 0xFFFFFFFF)).all())
    )


def _finite_float_value(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def _optimizer_problems(optimizer: object, step: int) -> list[str]:
    """Return what is wrong with the AdamW state a checkpoint at ``step`` must hold."""
    if not isinstance(optimizer, dict) or set(optimizer) != {"state", "param_groups"}:
        return ["has no optimizer state"]
    groups, state = optimizer["param_groups"], optimizer["state"]
    if not (
        isinstance(groups, list)
        and len(groups) == 1
        and isinstance(groups[0], dict)
        and groups[0].get("params") == [0, 1]
    ):
        return ["has optimizer parameter groups other than one over the projector"]
    if not isinstance(state, dict):
        return ["has no optimizer state"]
    if step == 0:
        return ["has optimizer state before its first step"] if state else []
    if set(state) != {0, 1}:
        return ["has optimizer state that does not cover exactly the projector's two tensors"]
    problems = []
    for index, shape in enumerate(_PROJECTOR_SHAPES):
        entry = state[index]
        if not isinstance(entry, dict) or set(entry) != _ADAM_FIELDS:
            problems.append(f"has optimizer state {index} with missing or extra fields")
            continue
        count = entry["step"]
        if not (
            isinstance(count, torch.Tensor)
            and count.numel() == 1
            and count.is_floating_point()
            and float(count) == step
        ):
            problems.append(f"has optimizer state {index} whose step count is not {step}")
        moments = (entry["exp_avg"], entry["exp_avg_sq"])
        if not (
            all(_dense_cpu(moment, torch.float32, shape) for moment in moments)
            and all(bool(torch.isfinite(moment).all()) for moment in moments)
            and bool((entry["exp_avg_sq"] >= 0).all())
        ):
            problems.append(f"has optimizer state {index} with malformed or non-finite moments")
    return problems


def _rng_problems(rng: object) -> list[str]:
    """Return what is wrong with the RNG states :func:`capture_rng` saves."""
    if not isinstance(rng, dict) or set(rng) != {"python", "numpy", "torch_cpu", "device"}:
        return ["has no complete RNG state"]
    problems = []
    python = rng["python"]
    if not (
        isinstance(python, dict)
        and set(python) == {"version", "internal", "gauss_next"}
        and type(python["version"]) is int
        and python["version"] == random.Random.VERSION
        and _words(python["internal"], 625)
        and (python["gauss_next"] is None or _finite_float_value(python["gauss_next"]))
    ):
        problems.append("has a malformed Python RNG state")
    legacy = rng["numpy"]
    if not (
        isinstance(legacy, dict)
        and set(legacy) == {"name", "keys", "pos", "has_gauss", "cached_gaussian"}
        and type(legacy["name"]) is str
        and legacy["name"] == "MT19937"
        and _words(legacy["keys"], 624)
        and type(legacy["pos"]) is int
        and 0 <= legacy["pos"] <= 624
        and type(legacy["has_gauss"]) is int
        and legacy["has_gauss"] in (0, 1)
        and _finite_float_value(legacy["cached_gaussian"])
    ):
        problems.append("has a malformed NumPy RNG state")
    if not _dense_cpu(rng["torch_cpu"], torch.uint8, None):
        problems.append("has a malformed torch CPU RNG state")
    device = rng["device"]
    if device is not None and not (
        isinstance(device, dict)
        and set(device) == {"type", "state"}
        and type(device["type"]) is str
        and device["type"] in ("cuda", "xpu")
        and _dense_cpu(device["state"], torch.uint8, None)
    ):
        problems.append("has a malformed accelerator RNG state")
    return problems


def _payload_problems(
    payload: dict[str, Any],
    info: dict[str, Any],
    record: dict[str, Any] | None,
    label: str,
    grad_accum: int,
) -> list[str]:
    """Return what is wrong with one verified checkpoint payload and its bindings."""
    problems = []
    cursor = payload.get("cursor")
    if (
        payload.get("label") != label
        or type(cursor) is not int
        or cursor != info["step"] * grad_accum
    ):
        problems.append("has the wrong label or data cursor")
    if record is not None:  # an invalid record is already a listed failure
        if info != record["checkpoint"]:
            problems.append("differs from the checkpoint its run record names")
        if payload.get("train_config") != record["train_config"] or any(
            payload.get(key) != record[key] for key in CONTEXT_FIELDS
        ):
            problems.append("binds a context that differs from its run record")
    problems.extend(_optimizer_problems(payload.get("optimizer"), info["step"]))
    problems.extend(_rng_problems(payload.get("rng")))
    projector = payload.get("projector")
    text = projector.get("manifest") if isinstance(projector, dict) else None
    try:
        manifest = _strict_json(text) if isinstance(text, str) else None
    except _Invalid:
        manifest = None
    if not isinstance(manifest, dict):
        problems.append("has no readable projector manifest")
        return problems
    if record is not None and (
        sha256_hex(canonical(manifest).encode()) != record["projector_manifest_sha256"]
    ):
        problems.append("holds a projector manifest that differs from its run record")
    try:
        load_projector_checkpoint(projector, expected_manifest=manifest)
    except (ValueError, TypeError, RuntimeError) as exc:
        problems.append(f"holds an invalid projector: {exc}")
    return problems


def _same_layout(*states: Mapping[str, Any]) -> bool:
    """Whether every state holds tensors with one set of names and shapes."""
    layouts = [
        {key: tuple(value.shape) for key, value in state.items()}
        if all(isinstance(value, torch.Tensor) for value in state.values())
        else None
        for state in states
    ]
    return layouts[0] is not None and all(layout == layouts[0] for layout in layouts[1:])


def _squared_distance(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> float:
    return sum(float((a[key].double() - b[key].double()).square().sum()) for key in sorted(b))


def verify_continuity(
    run_dir: Path | str,
    reference_dir: Path | str,
    *,
    expected_steps: int,
    expected_stop_step: int,
    expected_grad_accum: int,
    first_label: str = "part-a",
    resume_label: str = "part-b",
    reference_label: str = "reference",
    loss_rtol: float = 0.0,
    loss_atol: float = 0.0,
    projector_rtol: float = 0.0,
    update_rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare a forced-stop plus resume run with an uninterrupted reference run.

    The protocol is pinned by the caller: ``expected_steps`` optimizer steps of
    ``expected_grad_accum`` micro-steps, with the first part force-stopped after
    ``expected_stop_step``. Every run record, step log and final checkpoint must
    be well formed and finite, and all three runs must bind one configuration,
    context and identity set. Every step must hold a complete micro-step record.
    The schedule (sample, compile seed and batch digest of every micro-step)
    must match exactly. Losses and the final projector must agree within the
    given tolerances; zero tolerances demand bitwise equality.
    ``projector_rtol`` bounds the final-weight distance relative to the
    reference weights and ``update_rtol`` bounds it relative to the reference's
    movement from its seeded initial projector; a zero reference norm or
    movement fails. Bad evidence is a listed failure, not an exception; bad
    arguments raise ``EngtestRefused``. ``passed`` needs no failure and every
    check in ``CONTINUITY_CHECKS`` to have run.
    """
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    for directory in (run_dir, reference_dir):
        if directory.is_symlink() or not directory.is_dir():
            raise EngtestRefused(f"{directory.name} is not a run directory")
    labels = (first_label, resume_label, reference_label)
    if len(set(labels)) != 3 or not all(
        isinstance(label, str) and _LABEL.fullmatch(label) for label in labels
    ):
        raise EngtestRefused("labels must be three distinct 1-32 character run labels")
    steps = _integer(expected_steps, "expected_steps", minimum=2)
    stop = _integer(expected_stop_step, "expected_stop_step", minimum=1)
    accum = _integer(expected_grad_accum, "expected_grad_accum", minimum=1)
    if stop >= steps:
        raise EngtestRefused("expected_stop_step must be below expected_steps")
    tolerances = {
        name: _real(value, name, low=0.0)
        for name, value in (
            ("loss_rtol", loss_rtol),
            ("loss_atol", loss_atol),
            ("projector_rtol", projector_rtol),
            ("update_rtol", update_rtol),
        )
    }
    failures: list[str] = []
    checks = dict.fromkeys(CONTINUITY_CHECKS, False)

    # 1. Run records: each well formed on its own, then the three bound to one protocol.
    paths = {
        first_label: run_dir / f"run-{first_label}.json",
        resume_label: run_dir / f"run-{resume_label}.json",
        reference_label: reference_dir / f"run-{reference_label}.json",
    }
    records: dict[str, dict[str, Any] | None] = {}
    for label, path in paths.items():
        try:
            record = _read_record(path)
        except _Invalid as exc:
            failures.append(str(exc))
            records[label] = None
            continue
        problems = _run_record_problems(record, label)
        failures.extend(f"{path.name}: {problem}" for problem in problems)
        records[label] = None if problems else record
    first, second, reference = (records[label] for label in labels)
    if first is not None and second is not None and reference is not None:
        for key in CONTEXT_FIELDS:
            if not first[key] == second[key] == reference[key]:
                failures.append(f"the parts and the reference differ in {key}")
        # The first part and the reference share one process (two-job layout) or one job
        # (one-job layout): every identity must agree. The resumed part may run in a later
        # job on another node, so it may differ only in its PBS job id and device uuid.
        if first["identities"] != reference["identities"]:
            failures.append(f"{first_label} and {reference_label} differ in identities")
        if _cross_job_identities(second["identities"]) != _cross_job_identities(
            first["identities"]
        ):
            failures.append(
                f"{resume_label} differs from {first_label} in identities other than its "
                "PBS job id and device uuid"
            )
        config = reference["train_config"]
        if (config["steps"], config["grad_accum"]) != (steps, accum):
            failures.append(
                f"train_config does not match the pinned protocol (steps {steps}, "
                f"grad_accum {accum})"
            )
        control = first.get("control")
        stop_after = control.get("stop_after_step") if isinstance(control, dict) else None
        if (
            first.get("status") != "forced_stop"
            or not _count(stop_after)
            or stop_after != stop
            or (first["start_step"], first["end_step"]) != (0, stop)
            or first.get("resumed_from") is not None
        ):
            failures.append(f"{first_label} is not a fresh run force-stopped after step {stop}")
        if second.get("status") != "completed" or (second["start_step"], second["end_step"]) != (
            stop,
            steps,
        ):
            failures.append(f"{resume_label} did not run from step {stop} to step {steps}")
        if second.get("resumed_from") != first["checkpoint"]:
            failures.append(f"{resume_label} did not resume from {first_label}'s final checkpoint")
        if (
            reference.get("status") != "completed"
            or (reference["start_step"], reference["end_step"]) != (0, steps)
            or reference.get("resumed_from") is not None
        ):
            failures.append(f"{reference_label} is not an uninterrupted run of steps 1 to {steps}")
        checks["records"] = True

    # 2. Step logs: a complete micro-step record for every pinned step, then the comparison.
    logs = [
        _read_step_log(
            run_dir / f"steps-{first_label}.jsonl", first_label, range(1, stop + 1), accum, failures
        ),
        _read_step_log(
            run_dir / f"steps-{resume_label}.jsonl",
            resume_label,
            range(stop + 1, steps + 1),
            accum,
            failures,
        ),
        _read_step_log(
            reference_dir / f"steps-{reference_label}.jsonl",
            reference_label,
            range(1, steps + 1),
            accum,
            failures,
        ),
    ]
    schedule_equal = loss_bitwise = False
    max_loss_relative: float | None = None
    if logs[0] is not None and logs[1] is not None and logs[2] is not None:
        schedule_equal = loss_bitwise = True
        max_loss_relative = 0.0
        for got, want in zip(logs[0] + logs[1], logs[2], strict=True):
            for a, b in zip(got["micros"], want["micros"], strict=True):
                if _micro_key(a) != _micro_key(b):
                    schedule_equal = False
                value, target = float(a["loss"]), float(b["loss"])
                difference = abs(value - target)
                relative = difference / max(abs(target), 1e-12)
                where = f"step {got['step']} micro {a['micro']}"
                if not (math.isfinite(difference) and math.isfinite(relative)):
                    loss_bitwise = False
                    failures.append(f"{where} loss difference is not finite")
                    continue
                loss_bitwise = loss_bitwise and difference == 0.0
                max_loss_relative = max(max_loss_relative, relative)
                if difference > tolerances["loss_atol"] + tolerances["loss_rtol"] * abs(target):
                    failures.append(f"{where} loss outside tolerance")
        if not schedule_equal:
            failures.append("micro-step schedule differs from the reference")
        checks["step_logs"] = True

    # 3. Checkpoints: verified bytes, bound to their run records, finite FP32 projectors.
    payloads: dict[str, dict[str, Any] | None] = {}
    for label, directory, step in (
        (first_label, run_dir, stop),
        (resume_label, run_dir, steps),
        (reference_label, reference_dir, steps),
    ):
        where = f"{label} checkpoint at step {step}"
        try:
            payload, info = read_state(directory, step=step)
        except Exception as exc:  # any unreadable checkpoint is a listed failure, never a pass
            # An OSError names the full path; the report keeps to file names.
            detail = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
            failures.append(f"{where} is unreadable: {detail}")
            payloads[label] = None
            continue
        problems = _payload_problems(payload, info, records[label], label, accum)
        failures.extend(f"{where} {problem}" for problem in problems)
        payloads[label] = None if problems else payload
    checks["checkpoints"] = all(payload is not None for payload in payloads.values())

    # 4. Final projector distances: finite, and never against a zero denominator.
    projector: dict[str, Any] = {
        "bitwise": False,
        "relative_l2": None,
        "relative_update_l2": None,
        "optimizer_bitwise": False,
    }
    got_payload, want_payload = payloads[resume_label], payloads[reference_label]
    if got_payload is not None and want_payload is not None and reference is not None:
        a_state = got_payload["projector"]["state"]
        b_state = want_payload["projector"]["state"]
        try:
            start = initial_projector(reference["train_config"]["seed"]).state_dict()
        except (RuntimeError, OverflowError, ValueError):
            start = None
            failures.append("the reference seed does not rebuild an initial projector")
        # Only valid, agreeing records guarantee one layout; never compare without it.
        if start is not None and not _same_layout(a_state, b_state, start):
            start = None
            failures.append("the final projectors and the seeded initial one differ in layout")
        if start is not None:
            numerator = _squared_distance(a_state, b_state)
            denominator = sum(
                float(b_state[key].double().square().sum()) for key in sorted(b_state)
            )
            movement = _squared_distance(b_state, start)
            relative = update = None
            if not all(math.isfinite(value) for value in (numerator, denominator, movement)):
                failures.append("final projector distances are not finite")
            else:
                if denominator > 0.0:
                    relative = math.sqrt(numerator) / math.sqrt(denominator)
                else:
                    failures.append("reference final projector has zero norm")
                # The distance between the runs relative to how far the reference moved from
                # its seeded initial projector: a lost optimizer state or a restart from the
                # initial weights shows up here even when the weights barely moved.
                if movement > 0.0:
                    update = math.sqrt(numerator) / math.sqrt(movement)
                else:
                    failures.append("reference final projector did not move from its initial one")
                if relative is not None and not math.isfinite(relative):
                    relative = None
                    failures.append("final projector relative distance is not finite")
                if update is not None and not math.isfinite(update):
                    update = None
                    failures.append("final projector update distance is not finite")
                if relative is not None and relative > tolerances["projector_rtol"]:
                    failures.append("final projector outside tolerance")
                if update is not None and update > tolerances["update_rtol"]:
                    failures.append("final projector update outside tolerance")
            projector = {
                "bitwise": all(torch.equal(a_state[key], b_state[key]) for key in b_state),
                "relative_l2": relative,
                "relative_update_l2": update,
                # Both optimizer states passed _optimizer_problems, so neither is missing.
                "optimizer_bitwise": _same(got_payload["optimizer"], want_payload["optimizer"]),
            }
            checks["projector"] = relative is not None and update is not None

    passed = not failures and all(checks.values())
    if not passed and not failures:  # defensive: a skipped check is never a silent pass
        failures.append("a required check did not run")
    valid = {label: record for label, record in records.items() if record is not None}
    jobs = {label: _job_number(record) for label, record in records.items()}
    if first is None or second is None or None in (jobs[first_label], jobs[resume_label]):
        layout = None
    else:
        layout = "one-job" if jobs[first_label] == jobs[resume_label] else "two-job"
    return {
        "schema": CONTINUITY_SCHEMA,
        "scientific_claim": "none",
        "passed": passed,
        "failures": failures,
        "checks": checks,
        "protocol": {"steps": steps, "stop_step": stop, "grad_accum": accum},
        "jobs": jobs,
        "layout": layout,
        "steps": steps,
        "forced_stop_step": first["end_step"] if first is not None else None,
        "schedule_equal": schedule_equal,
        "loss_bitwise": loss_bitwise,
        "max_loss_relative_difference": max_loss_relative,
        "projector": projector,
        "tolerances": tolerances,
        "frozen_checks": {label: record["frozen_check"] for label, record in valid.items()},
        "memory": {label: record.get("memory") for label, record in valid.items()},
        "step_time_s": {
            label: record["timing"].get("step_time_s")
            if isinstance(record.get("timing"), dict)
            else None
            for label, record in valid.items()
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
