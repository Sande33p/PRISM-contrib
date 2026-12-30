"""Torch-free ``backend_options`` of the ``u2_native`` backend.

:func:`parse_options` is the factory's strict parser. It checks names, types,
ranges and contradictions only and never touches the filesystem, so Hydra
composition and ``ModelConfig`` work without the assets. Missing or corrupt
assets fail later, in :func:`src.backends.u2_adapter.create_backend`.

The options describe PR #12's v1 text path exactly: the strict-local split
checkpoint in BF16, the same-position masked CE under the global weighted
policy, and greedy block-diffusion decoding with low-confidence remasking.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

BACKEND = "u2_native"

# Literal copies of the policy names in src.objectives.masked_categorical, which
# imports torch; a test pins them to that module.
GLOBAL_POLICY = "prism_global_weighted_masked_ce_v1"
REFERENCE_POLICY = "u2_reference_rank_mean_v1"

# The asset locations and manifest pins the strict loader needs, in load order.
ASSET_OPTIONS = (
    "source_root",
    "source_manifest",
    "source_manifest_sha256",
    "imported_source_manifest",
    "imported_source_manifest_sha256",
    "checkpoint_root",
    "asset_manifest",
    "asset_manifest_sha256",
)
_PINS = frozenset(name for name in ASSET_OPTIONS if name.endswith("_sha256"))

# The environment variables the shipped preset reads, one per asset option plus
# the optional tokenizer pin. Nothing here reads the environment.
ASSET_ENV = MappingProxyType(
    {name: f"PRISM_U2_{name.upper()}" for name in (*ASSET_OPTIONS, "tokenizer_digest")}
)

# Settings of samplers other than v1's greedy block diffusion. Naming one is an
# error, never a silent no-op.
SAMPLER_FLAGS = frozenset(
    {
        "alg",
        "alg_temp",
        "cfg_scale",
        "confidence_threshold",
        "do_sample",
        "guidance_scale",
        "num_beams",
        "remasking",
        "seed",
        "temperature",
        "threshold",
        "top_k",
        "top_p",
    }
)
SAMPLER_MESSAGE = (
    "u2_native's v1 sampler is greedy block diffusion (argmax with low-confidence "
    "remasking, no temperature, guidance or thresholds)"
)

# v1 protocol ceilings: the native compiler and forward admit at most 768
# positions; TextRequest bounds every generation knob to [1, 128].
MAX_POSITIONS = 768
MAX_GENERATION_SETTING = 128

_HEX = re.compile(r"[0-9a-f]{64}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def _location(value: object, name: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value) > 4096
    ):
        raise ValueError(f"u2_native option {name!r} must be null or a trimmed nonempty path")
    return value


def _pin(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(
            f"u2_native option {name!r} must be null or a bare lowercase 64-hex SHA256"
        )
    return value


def _integer(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"u2_native option {name!r} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True, slots=True)
class U2NativeOptions:
    """Checked ``backend_options`` of ``u2_native``.

    Asset fields are local paths or None, and each ``*_sha256`` field is the
    bare hex pin of its manifest. None means "not configured": composition
    still succeeds and ``create_backend`` names every missing asset at once.
    ``tokenizer_digest`` optionally pins the renderer identity that the asset
    manifest yields. The vocabulary and special IDs are the expected v1
    identity; the adapter compares them with the loaded model.
    """

    source_root: str | None = None
    source_manifest: str | None = None
    source_manifest_sha256: str | None = None
    imported_source_manifest: str | None = None
    imported_source_manifest_sha256: str | None = None
    checkpoint_root: str | None = None
    asset_manifest: str | None = None
    asset_manifest_sha256: str | None = None
    tokenizer_digest: str | None = None
    vocab_size: int = 157184
    mask_token_id: int = 156895
    boa_token_id: int = 157165
    eoa_token_id: int = 157166
    dtype: str = "bfloat16"
    objective_policy: str = GLOBAL_POLICY
    train_block_size: int = 32
    max_positions: int = MAX_POSITIONS
    sample_block_size: int = 32
    steps_per_block: int = 32
    max_new_tokens: int = 128
    max_model_calls: int = 128

    def __post_init__(self) -> None:
        for name in ASSET_OPTIONS:
            check = _pin if name in _PINS else _location
            check(getattr(self, name), name)
        if self.tokenizer_digest is not None and (
            not isinstance(self.tokenizer_digest, str)
            or not _DIGEST.fullmatch(self.tokenizer_digest)
        ):
            raise ValueError(
                "u2_native option 'tokenizer_digest' must be null or 'sha256:' plus 64 hex"
            )
        vocab = _integer(self.vocab_size, "vocab_size", 2, 2**31 - 1)
        ids = {}
        for name in ("mask_token_id", "boa_token_id", "eoa_token_id"):
            ids[name] = _integer(getattr(self, name), name, 0, vocab - 1)
        if len(set(ids.values())) != len(ids):
            raise ValueError(
                f"u2_native options mask_token_id, boa_token_id and eoa_token_id must be "
                f"distinct; got {ids}"
            )
        if self.dtype != "bfloat16":
            raise ValueError(
                f"u2_native option 'dtype' must be 'bfloat16': the pinned v1 loader fixes "
                f"BF16 and has no conversion; got {self.dtype!r}"
            )
        if self.objective_policy == REFERENCE_POLICY:
            raise ValueError(
                f"u2_native option 'objective_policy' {REFERENCE_POLICY!r} is not supported: "
                f"its rank-mean reduction cannot be expressed as one LossTerm; use "
                f"{GLOBAL_POLICY!r}"
            )
        if self.objective_policy != GLOBAL_POLICY:
            raise ValueError(
                f"u2_native option 'objective_policy' must be {GLOBAL_POLICY!r}; "
                f"got {self.objective_policy!r}"
            )
        positions = _integer(self.max_positions, "max_positions", 1, MAX_POSITIONS)
        _integer(self.train_block_size, "train_block_size", 1, MAX_POSITIONS)
        if self.train_block_size > positions:
            raise ValueError(
                f"u2_native option 'train_block_size' ({self.train_block_size}) exceeds "
                f"'max_positions' ({positions})"
            )
        for name in ("sample_block_size", "steps_per_block", "max_new_tokens", "max_model_calls"):
            _integer(getattr(self, name), name, 1, MAX_GENERATION_SETTING)

    def missing_assets(self) -> tuple[str, ...]:
        """Return the unset asset options in load order."""
        return tuple(name for name in ASSET_OPTIONS if getattr(self, name) is None)


OPTION_NAMES = tuple(item.name for item in fields(U2NativeOptions))


def parse_options(mapping: Mapping[str, Any]) -> U2NativeOptions:
    """Return checked options; unknown keys and sampler flags raise ValueError."""
    if not isinstance(mapping, Mapping):
        raise ValueError("u2_native backend_options must be a mapping")
    flags = sorted(key for key in mapping if key in SAMPLER_FLAGS)
    if flags:
        raise ValueError(f"{SAMPLER_MESSAGE}; unsupported sampler option(s): {flags}")
    unknown = sorted(str(key) for key in mapping if key not in OPTION_NAMES)
    if unknown:
        raise ValueError(
            f"unknown u2_native option(s): {unknown}; known options: {list(OPTION_NAMES)}"
        )
    return U2NativeOptions(**dict(mapping))


__all__ = (
    "ASSET_ENV",
    "ASSET_OPTIONS",
    "BACKEND",
    "GLOBAL_POLICY",
    "MAX_GENERATION_SETTING",
    "MAX_POSITIONS",
    "OPTION_NAMES",
    "REFERENCE_POLICY",
    "SAMPLER_FLAGS",
    "SAMPLER_MESSAGE",
    "U2NativeOptions",
    "parse_options",
)
