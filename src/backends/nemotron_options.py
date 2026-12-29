"""Torch-free options of the ``nemotron_diffusion`` backend.

:func:`parse_options` turns a preset's ``backend_options`` mapping into a
frozen :class:`NemotronOptions`. It uses the standard library only, never
touches the filesystem, and rejects unknown keys, wrong types and
contradictory settings with an error that names the option.

Asset folders are plain strings or None. Presets fill them from environment
variables (``PRISM_NEMOTRON_CODE_DIR`` and ``PRISM_NEMOTRON_WEIGHTS_DIR``) with
a null default; the adapter checks the folders when it is constructed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

BACKEND = "nemotron_diffusion"
MASKED_ALIGNMENT = "nemotron_masked_alignment"
JOINT_SFT = "nemotron_joint_sft"
POLICIES = (MASKED_ALIGNMENT, JOINT_SFT)
PRECISIONS = ("bfloat16", "float32")
CODE_DIR_ENV = "PRISM_NEMOTRON_CODE_DIR"
WEIGHTS_DIR_ENV = "PRISM_NEMOTRON_WEIGHTS_DIR"

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_SAMPLING_KEYS = ("block_length", "threshold", "temperature", "causal_context", "use_cache")
_TOP_KEYS = (
    "code_dir",
    "weights_dir",
    "tokenizer_digest",
    "precision",
    "policy",
    "eps",
    "diffusion_coefficient",
    "sampling",
    "max_sequence_rows",
    "max_new_tokens",
)


def _fail(key: str, message: str) -> ValueError:
    return ValueError(f"{BACKEND} option {key!r} {message}")


def _integer(value: Any, key: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise _fail(key, f"must be an integer >= {minimum}; got {value!r}")
    return value


def _real(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _fail(key, f"must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise _fail(key, f"must be finite; got {value!r}")
    return number


def _flag(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(key, f"must be true or false; got {value!r}")
    return value


def _folder(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise _fail(key, f"must be a nonempty folder path or null; got {value!r}")
    return value


def _choice(value: Any, key: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise _fail(key, f"must be one of {list(choices)}; got {value!r}")
    return value


def _mapping(value: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(key, f"must be a mapping; got {type(value).__name__}")
    for name in value:
        if not isinstance(name, str) or not name:
            raise _fail(key, f"keys must be nonempty strings; got {name!r}")
    return value


def _unknown(value: Mapping[str, Any], allowed: tuple[str, ...], prefix: str) -> None:
    extra = sorted(name for name in value if name not in allowed)
    if extra:
        raise ValueError(
            f"unknown {BACKEND} option {prefix + extra[0]!r}; "
            f"allowed: {', '.join(prefix + name for name in allowed)}"
        )


@dataclass(frozen=True)
class SamplingOptions:
    """Native block-diffusion sampler settings (published defaults).

    Attributes:
        block_length: Tokens decoded per block.
        threshold: Confidence a masked token needs to be committed, in (0, 1].
        temperature: Sampling temperature; 0 is greedy.
        causal_context: Encode the prompt and committed blocks causally.
        use_cache: Reuse key/value states of committed blocks. ``False``
            recomputes the causal prefix instead, so it needs ``causal_context``.
    """

    block_length: int = 32
    threshold: float = 0.9
    temperature: float = 0.0
    causal_context: bool = True
    use_cache: bool = True


def _sampling(value: Mapping[str, Any], prefix: str, base: SamplingOptions) -> SamplingOptions:
    _unknown(value, _SAMPLING_KEYS, prefix)
    block_length = base.block_length
    threshold = base.threshold
    temperature = base.temperature
    causal_context = base.causal_context
    use_cache = base.use_cache
    if "block_length" in value:
        block_length = _integer(value["block_length"], prefix + "block_length", minimum=1)
    if "threshold" in value:
        threshold = _real(value["threshold"], prefix + "threshold")
        if not 0.0 < threshold <= 1.0:
            raise _fail(prefix + "threshold", f"must be in (0, 1]; got {threshold!r}")
    if "temperature" in value:
        temperature = _real(value["temperature"], prefix + "temperature")
        if temperature < 0.0:
            raise _fail(prefix + "temperature", f"must be >= 0; got {temperature!r}")
    if "causal_context" in value:
        causal_context = _flag(value["causal_context"], prefix + "causal_context")
    if "use_cache" in value:
        use_cache = _flag(value["use_cache"], prefix + "use_cache")
    if not use_cache and not causal_context:
        raise _fail(
            prefix + "use_cache",
            f"false recomputes the causal prefix in every forward, so it needs "
            f"{prefix}causal_context true",
        )
    return SamplingOptions(block_length, threshold, temperature, causal_context, use_cache)


@dataclass(frozen=True)
class NemotronOptions:
    """Validated ``backend_options`` of the ``nemotron_diffusion`` backend.

    Attributes:
        code_dir: Folder with the pinned released code and JSON files, or None.
        weights_dir: Local folder with the pinned checkpoint and tokenizer, or None.
        tokenizer_digest: Expected ``sha256:<hex>`` digest of the tokenizer
            files, or None to record the computed digest unpinned.
        precision: Backbone parameter dtype name.
        policy: Training objective (``nemotron_masked_alignment`` or
            ``nemotron_joint_sft``).
        eps: Corruption floor of the diffusion objectives; each example draws
            one ``t`` and masks with probability ``eps + (1 - eps) * t``.
        diffusion_coefficient: Weight of the block diffusion term under
            ``nemotron_joint_sft``; the causal term has weight 1.
        sampling: Native sampler settings.
        max_sequence_rows: Largest compact sequence (rows) one example or
            prompt plus its new tokens may use.
        max_new_tokens: Largest generation budget a request may ask for.
    """

    code_dir: str | None = None
    weights_dir: str | None = None
    tokenizer_digest: str | None = None
    precision: str = "bfloat16"
    policy: str = MASKED_ALIGNMENT
    eps: float = 1e-3
    diffusion_coefficient: float = 0.3
    sampling: SamplingOptions = field(default_factory=SamplingOptions)
    max_sequence_rows: int = 4096
    max_new_tokens: int = 512

    def sampling_with(self, native: Mapping[str, Any]) -> SamplingOptions:
        """Return the sampler settings with per-request ``native`` overrides.

        Args:
            native: ``GenerationOptions.native`` of one request.

        Returns:
            The merged settings.

        Raises:
            ValueError: If a key is unknown or a value is invalid.
        """
        return _sampling(_mapping(native, "native"), "native.", self.sampling)


def parse_options(options: Mapping[str, Any]) -> NemotronOptions:
    """Validate ``backend_options`` without importing torch or touching files.

    Args:
        options: The preset's ``backend_options`` mapping (may be empty).

    Returns:
        The frozen, validated options.

    Raises:
        ValueError: If a key is unknown, a value has the wrong type or range,
            or two settings contradict each other.
    """
    options = _mapping(options, "backend_options")
    _unknown(options, _TOP_KEYS, "")
    defaults = NemotronOptions()
    policy = _choice(options.get("policy", defaults.policy), "policy", POLICIES)
    eps = _real(options.get("eps", defaults.eps), "eps")
    if not 0.0 < eps < 1.0:
        raise _fail("eps", f"must be in (0, 1); got {eps!r}")
    coefficient = defaults.diffusion_coefficient
    if "diffusion_coefficient" in options:
        if policy != JOINT_SFT:
            raise _fail(
                "diffusion_coefficient",
                f"only applies to policy {JOINT_SFT!r}; policy is {policy!r}",
            )
        coefficient = _real(options["diffusion_coefficient"], "diffusion_coefficient")
        if coefficient < 0.0:
            raise _fail("diffusion_coefficient", f"must be >= 0; got {coefficient!r}")
    digest = options.get("tokenizer_digest")
    if digest is not None and (not isinstance(digest, str) or not _DIGEST.fullmatch(digest)):
        raise _fail(
            "tokenizer_digest", f"must be 'sha256:<64 lowercase hex>' or null; got {digest!r}"
        )
    sampling = defaults.sampling
    if "sampling" in options:
        sampling = _sampling(_mapping(options["sampling"], "sampling"), "sampling.", sampling)
    rows = _integer(
        options.get("max_sequence_rows", defaults.max_sequence_rows), "max_sequence_rows", minimum=2
    )
    new_tokens = _integer(
        options.get("max_new_tokens", defaults.max_new_tokens), "max_new_tokens", minimum=1
    )
    if new_tokens >= rows:
        raise _fail(
            "max_new_tokens",
            f"({new_tokens}) leaves no room for a prompt within max_sequence_rows ({rows})",
        )
    if new_tokens % sampling.block_length:
        raise _fail(
            "max_new_tokens",
            f"({new_tokens}) must be a multiple of sampling.block_length "
            f"({sampling.block_length}); the released sampler decodes whole blocks",
        )
    return NemotronOptions(
        code_dir=_folder(options.get("code_dir"), "code_dir"),
        weights_dir=_folder(options.get("weights_dir"), "weights_dir"),
        tokenizer_digest=digest,
        precision=_choice(options.get("precision", defaults.precision), "precision", PRECISIONS),
        policy=policy,
        eps=eps,
        diffusion_coefficient=coefficient,
        sampling=sampling,
        max_sequence_rows=rows,
        max_new_tokens=new_tokens,
    )


__all__ = (
    "BACKEND",
    "CODE_DIR_ENV",
    "JOINT_SFT",
    "MASKED_ALIGNMENT",
    "POLICIES",
    "PRECISIONS",
    "WEIGHTS_DIR_ENV",
    "NemotronOptions",
    "SamplingOptions",
    "parse_options",
)
