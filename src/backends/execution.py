"""Typed execution contracts for adapter-built language backends.

``src.backends`` stays metadata-only; this module imports torch and is only
imported by adapters, by :mod:`src.backends.factory` once a backend is
constructed, and by model code that already depends on torch.

The contracts fix meaning, not tensor layout. ``BackendBatch.payload`` is
owned by the adapter that compiled it; callers only pass it back. A backend
never receives task labels, current answers or later turns through
:meth:`LanguageBackend.encode_context`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypeGuard, get_args, runtime_checkable

import torch
from torch import Tensor, nn

from .capabilities import known_capabilities
from .contracts import _capability_set
from .text_contracts import FinishReason

CompileMode = Literal["train", "eval"]
Role = Literal["system", "user", "assistant"]

_MODES = frozenset(get_args(CompileMode))
_ROLES = frozenset(get_args(Role))
_FINISH_REASONS = frozenset(get_args(FinishReason))


def _name(value: object, field_name: str, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > maximum:
        raise ValueError(
            f"{field_name} must be a trimmed nonempty string of at most {maximum} chars"
        )
    return value


def _int(value: object, field_name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}")
    return value


def _tensor(
    value: object, field_name: str, *, ndim: int, dtype: torch.dtype | None = None
) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{field_name} must be a torch.Tensor")
    if value.ndim != ndim:
        raise ValueError(
            f"{field_name} must have {ndim} dimensions; got shape {tuple(value.shape)}"
        )
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{field_name} must have dtype {dtype}; got {value.dtype}")
    return value


def _floating(value: object, field_name: str, *, ndim: int) -> Tensor:
    tensor = _tensor(value, field_name, ndim=ndim)
    if not tensor.is_floating_point():
        raise ValueError(f"{field_name} must be floating point; got {tensor.dtype}")
    return tensor


@dataclass(frozen=True, slots=True)
class BackendIdentity:
    """Exact identity of a constructed backend and its assets.

    ``eos_token_ids`` are the IDs that end a committed answer (U2 ``<eoa>``,
    Nemotron EOS). ``mask_token_id`` is the native denoising mask ID.
    """

    backend: str
    preset: str
    model_id: str
    revision: str
    tokenizer_digest: str
    implementation_digest: str
    vocab_size: int
    hidden_size: int
    mask_token_id: int
    eos_token_ids: tuple[int, ...]
    contract_version: int = 1

    def __post_init__(self) -> None:
        for name in ("backend", "preset", "model_id", "revision", "tokenizer_digest"):
            _name(getattr(self, name), name)
        _name(self.implementation_digest, "implementation_digest")
        _int(self.vocab_size, "vocab_size", 1)
        _int(self.hidden_size, "hidden_size", 1)
        _int(self.mask_token_id, "mask_token_id")
        if self.mask_token_id >= self.vocab_size:
            raise ValueError("mask_token_id must be inside the vocabulary")
        if not isinstance(self.eos_token_ids, tuple) or not self.eos_token_ids:
            raise ValueError("eos_token_ids must be a nonempty tuple")
        for token in self.eos_token_ids:
            _int(token, "eos_token_ids")
            if token >= self.vocab_size or token == self.mask_token_id:
                raise ValueError("eos_token_ids must be in the vocabulary and differ from the mask")
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            raise ValueError("eos_token_ids must be distinct")
        if type(self.contract_version) is not int or self.contract_version != 1:
            raise ValueError("contract_version must be integer 1")


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """A backend's explicit capability subset of the known vocabulary."""

    names: frozenset[str]

    def __post_init__(self) -> None:
        names = _capability_set(self.names, field="capabilities")
        unknown = names - known_capabilities()
        if unknown:
            raise ValueError(f"Unknown capabilities: {', '.join(sorted(unknown))}")
        object.__setattr__(self, "names", names)

    def supports(self, name: str) -> bool:
        """Return whether ``name`` is in this backend's subset."""
        return name in self.names

    def require(self, name: str, *, backend: str) -> None:
        """Raise ValueError unless ``name`` is a known, supported capability."""
        if name not in known_capabilities():
            raise ValueError(f"Unknown capability {name!r}")
        if name not in self.names:
            raise ValueError(f"Backend {backend!r} does not support capability {name!r}")


@dataclass(frozen=True, slots=True)
class Turn:
    """One chat turn as plain text; each backend applies its own template.

    ``target`` marks the supervised answer turn and is only legal on assistant
    turns. Templates, BOS, role and end-of-turn tokens are added by the
    backend exactly once and never appear in ``text``.
    """

    role: Role
    text: str
    target: bool = False

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"role must be one of {sorted(_ROLES)}; got {self.role!r}")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if type(self.target) is not bool:
            raise ValueError("target must be a bool")
        if self.target and self.role != "assistant":
            raise ValueError("only assistant turns can be targets")


@dataclass(frozen=True, eq=False)
class Observation:
    """Continuous rows, already projected to the backend input width.

    The rows are placed immediately before the text of ``turns[turn]``.
    """

    turn: int
    rows: Tensor
    source: str

    def __post_init__(self) -> None:
        _int(self.turn, "turn")
        _floating(self.rows, "rows", ndim=2)
        if self.rows.shape[0] < 1:
            raise ValueError("an observation needs at least one row")
        _name(self.source, "source")


def _turns(values: object, field_name: str) -> tuple[Turn, ...]:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{field_name} must be a nonempty tuple of Turn")
    for item in values:
        if not isinstance(item, Turn):
            raise ValueError(f"{field_name} must contain only Turn instances")
    return values


def _observations(values: object, turns: tuple[Turn, ...]) -> tuple[Observation, ...]:
    if not isinstance(values, tuple):
        raise ValueError("observations must be a tuple of Observation")
    for item in values:
        if not isinstance(item, Observation):
            raise ValueError("observations must contain only Observation instances")
        if item.turn >= len(turns):
            raise ValueError("observation turn index is out of range")
    return values


@dataclass(frozen=True, eq=False)
class Example:
    """One training or evaluation example with at most one target turn."""

    example_id: str
    turns: tuple[Turn, ...]
    observations: tuple[Observation, ...] = ()

    def __post_init__(self) -> None:
        _name(self.example_id, "example_id")
        _turns(self.turns, "turns")
        _observations(self.observations, self.turns)
        targets = [i for i, turn in enumerate(self.turns) if turn.target]
        if len(targets) > 1:
            raise ValueError("an example has at most one target turn")
        if targets:
            index = targets[0]
            if index != len(self.turns) - 1:
                raise ValueError("the target turn must be the last turn (no future turns)")
            if any(obs.turn == index for obs in self.observations):
                raise ValueError("observations cannot be placed inside the target answer")

    @property
    def target_index(self) -> int | None:
        """Return the index of the target turn, or None for an unsupervised example."""
        for i, turn in enumerate(self.turns):
            if turn.target:
                return i
        return None


@dataclass(frozen=True, eq=False)
class Prompt:
    """One generation request: prompt turns only, never a target answer."""

    request_id: str
    turns: tuple[Turn, ...]
    observations: tuple[Observation, ...] = ()

    def __post_init__(self) -> None:
        _name(self.request_id, "request_id")
        _turns(self.turns, "turns")
        if any(turn.target for turn in self.turns):
            raise ValueError("a prompt cannot contain a target turn")
        _observations(self.observations, self.turns)


@dataclass(frozen=True, eq=False)
class BackendBatch:
    """A compiled batch; ``payload`` is opaque and owned by ``backend``."""

    backend: str
    mode: CompileMode
    example_ids: tuple[str, ...]
    payload: Any
    target_tokens: int

    def __post_init__(self) -> None:
        _name(self.backend, "backend")
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}; got {self.mode!r}")
        if not isinstance(self.example_ids, tuple) or not self.example_ids:
            raise ValueError("example_ids must be a nonempty tuple")
        for example_id in self.example_ids:
            _name(example_id, "example_ids")
        if len(set(self.example_ids)) != len(self.example_ids):
            raise ValueError("example_ids must be distinct")
        _int(self.target_tokens, "target_tokens")


@dataclass(frozen=True, eq=False)
class LossTerm:
    """One named objective component, kept unreduced across ranks.

    ``loss_sum`` is the differentiable numerator without ``coefficient``.
    ``effective_weight`` is the detached denominator for this term (for
    example the number of selected tokens). ``rows`` maps each supervised row
    to ``(example index, backend row index)``. ``value()`` is
    ``coefficient * loss_sum / effective_weight`` and an exact, still
    differentiable zero when nothing is supervised. It is computed in the
    widest of float32 and the two input dtypes, so a BF16 or FP16 weight never
    rounds the scale and FP64 inputs stay FP64. The weight must already be
    exact: BF16 cannot hold every count above 256, so count in FP32 or wider.
    """

    name: str
    loss_sum: Tensor
    effective_weight: Tensor
    coefficient: float
    rows: Tensor

    def __post_init__(self) -> None:
        _name(self.name, "name", 128)
        _floating(self.loss_sum, "loss_sum", ndim=0)
        _floating(self.effective_weight, "effective_weight", ndim=0)
        if self.effective_weight.requires_grad:
            raise ValueError("effective_weight must be detached")
        if self.loss_sum.device != self.effective_weight.device:
            raise ValueError("loss_sum and effective_weight must share a device")
        if isinstance(self.coefficient, bool) or not isinstance(self.coefficient, int | float):
            raise ValueError("coefficient must be a real number")
        if not math.isfinite(float(self.coefficient)) or self.coefficient < 0:
            raise ValueError("coefficient must be finite and nonnegative")
        object.__setattr__(self, "coefficient", float(self.coefficient))
        rows = _tensor(self.rows, "rows", ndim=2, dtype=torch.long)
        if rows.shape[1] != 2:
            raise ValueError("rows must have shape [K, 2]")
        if bool(self.effective_weight < 0):
            raise ValueError("effective_weight must be nonnegative")
        if rows.shape[0] == 0 and bool(self.effective_weight != 0):
            raise ValueError("a term with no supervised rows must have zero effective_weight")

    @property
    def supervised_rows(self) -> int:
        """Return the number of supervised rows."""
        return int(self.rows.shape[0])

    def value(self) -> Tensor:
        """Return ``coefficient * loss_sum / effective_weight`` (zero when unsupervised)."""
        dtype = torch.promote_types(
            torch.promote_types(self.loss_sum.dtype, self.effective_weight.dtype), torch.float32
        )
        loss_sum = self.loss_sum.to(dtype)
        if bool(self.effective_weight == 0):
            return loss_sum * 0.0
        return loss_sum * (self.coefficient / self.effective_weight.to(dtype))


def combine_terms(terms: Sequence[LossTerm]) -> Tensor:
    """Sum ``value()`` over distinct, named terms (the single-rank objective)."""
    if not terms:
        raise ValueError("at least one loss term is required")
    names = [term.name for term in terms]
    if len(set(names)) != len(names):
        raise ValueError(f"loss term names must be distinct; got {names}")
    total = terms[0].value()
    for term in terms[1:]:
        total = total + term.value()
    return total


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Caller limits plus backend-owned sampler settings.

    ``native`` holds settings for the selected backend only (for example block
    length or confidence threshold). Adapters reject unknown keys precisely.
    """

    max_new_tokens: int
    native: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _int(self.max_new_tokens, "max_new_tokens")
        if not isinstance(self.native, Mapping):
            raise ValueError("native must be a mapping")
        for key in self.native:
            _name(key, "native option name", 64)
        object.__setattr__(self, "native", MappingProxyType(dict(self.native)))


@dataclass(frozen=True, slots=True)
class Completion:
    """Committed answer IDs only: no prompt rows, mask IDs or unfinished blocks."""

    request_id: str
    token_ids: tuple[int, ...]
    text: str
    stop_reason: FinishReason
    diagnostics: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _name(self.request_id, "request_id")
        if not isinstance(self.token_ids, tuple):
            raise ValueError("token_ids must be a tuple")
        for token in self.token_ids:
            _int(token, "token_ids")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.stop_reason not in _FINISH_REASONS:
            raise ValueError(f"stop_reason must be one of {sorted(_FINISH_REASONS)}")
        if self.diagnostics is not None:
            if not isinstance(self.diagnostics, Mapping):
                raise ValueError("diagnostics must be a mapping or None")
            object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    @property
    def length(self) -> int:
        """Return the number of committed answer tokens."""
        return len(self.token_ids)


@dataclass(frozen=True, eq=False)
class CleanContext:
    """Allowed context only: embeddings, validity, positions and visibility.

    ``visibility[b, i, j]`` is True when row ``i`` may attend to row ``j``.
    Invalid rows neither attend nor are attended to.
    """

    embeds: Tensor
    valid: Tensor
    positions: Tensor
    visibility: Tensor

    def __post_init__(self) -> None:
        embeds = _floating(self.embeds, "embeds", ndim=3)
        batch, length, _ = embeds.shape
        valid = _tensor(self.valid, "valid", ndim=2, dtype=torch.bool)
        positions = _tensor(self.positions, "positions", ndim=2, dtype=torch.long)
        visibility = _tensor(self.visibility, "visibility", ndim=3, dtype=torch.bool)
        if tuple(valid.shape) != (batch, length) or tuple(positions.shape) != (batch, length):
            raise ValueError("valid and positions must have shape [B, L]")
        if tuple(visibility.shape) != (batch, length, length):
            raise ValueError("visibility must have shape [B, L, L]")
        if length == 0:
            raise ValueError("context length must be positive")
        if bool((positions[valid] < 0).any()):
            raise ValueError("valid rows need nonnegative positions")
        allowed = visibility & valid[:, :, None] & valid[:, None, :]
        if bool((visibility & ~allowed).any()):
            raise ValueError("visibility must not involve invalid rows")


@dataclass(frozen=True, eq=False)
class ContextStates:
    """Final normalized hidden states aligned with a :class:`CleanContext`.

    ``index_map[b, i]`` is the merged-context row of ``hidden[b, i]`` or -1
    for an invalid row.
    """

    hidden: Tensor
    valid: Tensor
    index_map: Tensor

    def __post_init__(self) -> None:
        hidden = _floating(self.hidden, "hidden", ndim=3)
        batch, length, _ = hidden.shape
        valid = _tensor(self.valid, "valid", ndim=2, dtype=torch.bool)
        index_map = _tensor(self.index_map, "index_map", ndim=2, dtype=torch.long)
        if tuple(valid.shape) != (batch, length) or tuple(index_map.shape) != (batch, length):
            raise ValueError("valid and index_map must have shape [B, L]")
        if bool((index_map[~valid] != -1).any()) or bool((index_map[valid] < 0).any()):
            raise ValueError("index_map must be -1 exactly on invalid rows")


class PositionBudgetError(ValueError):
    """An example does not fit the backend's position budget.

    ``LanguageBackend.compile`` raises it (a ``ValueError`` with the backend's usual message)
    when an example's compiled length, its text and observation rows together, is over the
    positions the backend admits. The example may be valid otherwise, so a training loop can
    skip it and take the next row of its data stream instead of failing the run.
    """


@runtime_checkable
class LanguageBackend(Protocol):
    """Execution interface of an adapter-built language backend.

    ``module`` owns every backend parameter so the caller can register it
    once. Mutable generation and mode state is request-local; an adapter must
    restore any shared flag it touches on return, cancellation or failure.
    """

    identity: BackendIdentity
    input_width: int
    capabilities: BackendCapabilities
    module: nn.Module

    def embed_tokens(self, token_ids: Tensor) -> Tensor:
        """Embed token IDs with the backend's own input embedding table."""
        ...

    def compile(
        self, examples: Sequence[Example], *, mode: CompileMode, rng: torch.Generator
    ) -> BackendBatch:
        """Render, tokenize and lay out examples (drawing corruption from ``rng``).

        An example over the position budget raises :class:`PositionBudgetError`.
        """
        ...

    def training_terms(self, batch: BackendBatch, *, rng: torch.Generator) -> Sequence[LossTerm]:
        """Return the named, unreduced objective terms for a compiled batch."""
        ...

    def generate(
        self, prompts: Sequence[Prompt], options: GenerationOptions, *, rng: torch.Generator
    ) -> Sequence[Completion]:
        """Generate one committed completion per prompt with native decoding."""
        ...

    def encode_context(self, context: CleanContext) -> ContextStates:
        """Return differentiable final normalized states; no vocabulary projection."""
        ...


# The members of LanguageBackend: the attributes an adapter sets, then the methods.
# tests/test_backend_dispatch.py holds this split equal to the protocol's own members.
_BACKEND_ATTRIBUTES = ("identity", "input_width", "capabilities", "module")
_BACKEND_METHODS = ("embed_tokens", "compile", "training_terms", "generate", "encode_context")


def is_language_backend(value: object) -> TypeGuard[LanguageBackend]:
    """Whether ``value`` has every :class:`LanguageBackend` member, by ordinary lookup.

    Every attribute must be present and every method callable (``isinstance``
    asks only that a method is not ``None``). This is the structural test of
    ``isinstance(value, LanguageBackend)`` with plain ``getattr``, on purpose:
    from Python 3.12 ``isinstance`` reads protocol members with
    ``inspect.getattr_static``, which cannot see a member served by
    ``__getattr__``. ``nn.Module`` serves its submodules, parameters and buffers
    that way, so a backend that is itself an ``nn.Module``, with ``module`` a
    registered submodule, would conform on Python 3.10 and not on 3.12.
    """
    return all(hasattr(value, member) for member in _BACKEND_ATTRIBUTES) and all(
        callable(getattr(value, member, None)) for member in _BACKEND_METHODS
    )


__all__ = (
    "BackendBatch",
    "BackendCapabilities",
    "BackendIdentity",
    "CleanContext",
    "CompileMode",
    "Completion",
    "ContextStates",
    "Example",
    "GenerationOptions",
    "LanguageBackend",
    "LossTerm",
    "Observation",
    "PositionBudgetError",
    "Prompt",
    "Role",
    "Turn",
    "combine_terms",
    "is_language_backend",
)
