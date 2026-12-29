"""Nemotron joint SFT objective: clean causal CE plus answer-relative block diffusion.

This module is imported only by the Nemotron adapter and by tests; it imports
torch but never transformers. It works on one compact, unpadded sequence at a
time through the released modules of a loaded model.

Layout. Each sequence runs as one encoder forward over ``[clean rows 0..E-1 |
noisy answer rows]``, where ``E`` is the answer end. Rows after the answer are
dropped: no scored prediction may read them, so "no later evidence" holds by
construction. The noisy stream copies the answer rows and replaces the
corrupted ones with ``embed_tokens(mask_token_id)``. Prompt and projected
observation rows exist only in the clean stream and are never corrupted.

Visibility (``True`` = may attend), built by :func:`joint_visibility`:

* a clean row sees clean rows at or before it, and never a noisy row;
* blocks are answer-relative: noisy answer row ``j`` (0-based inside the
  answer) is in block ``b = j // block_length``; it sees the clean rows before
  ``answer_start + b * block_length`` (prompt, observations and earlier clean
  answer blocks) and the noisy rows of its own block. It never sees its own
  clean counterpart, a later block or any later evidence.

Every row sees at least itself, so no attention row is fully masked.

Attention. The encoder runs in the released causal branch (``diffusion_lm=False``
through :func:`src.backends.nemotron_modes.attention_mode`) with
``use_causal_mask=True`` and an explicit 4-D mask, which the released mask
helper passes through unchanged. SDPA receives a boolean mask and eager a 0 /
``finfo.min`` additive mask; other implementations are rejected. The released
``diffusion_lm=True`` branch drops every mask and the ``block_diff`` attention
splits at half the tensor length, so neither is used, and ``block_diff`` models
are rejected. One forward needs no KV cache, so gradient checkpointing (which
drops caches) cannot change what a row sees.

Gradient checkpointing recomputes each layer during backward, after this call
has left its mode context, and the released layers read the mutable mode flag
at that time; recomputing in the diffusion branch breaks or corrupts the
gradients. With checkpointing on in training mode, the caller must hold
``attention_mode(model, diffusion_lm=False)`` across both the forward and the
backward. A checkpointed call made while any layer is in diffusion mode is
rejected.

Positions. Noisy rows reuse their clean counterparts' positions for RoPE. The
same positions are passed as ``cache_position``, which the released attention
uses for the Llama-4 query scale. The released ``block_diff`` branch leaves the
scale positions at ``0..2n-1``, so its clean half is scaled as if shifted by
``n``; that only matters past ``original_max_position_embeddings``.

Corruption (:func:`sample_corruption`). One ``t ~ U[0, 1)`` per sequence (all
``t`` values are drawn first, in sequence order) and ``p = (1 - eps) * t + eps``,
the released expression. Then, per sequence in order, one uniform draw per
answer row; a row is corrupted when its draw is ``< p``. Draws are float32 from
the given generator, on its device. The released ``forward_process`` draws over
the whole sequence from the global RNG and then clears non-loss rows; PRISM
draws over answer rows only, so the same seed gives different masks.

Reduction. Both terms run for every call, with no special case for zero
corrupted rows, and are normalized separately:

* ``nemotron_causal_ce`` (coefficient 1): the sum of next-token CE over the
  answer targets, predicted from the clean state of the row before each target;
  ``effective_weight`` is the number of answer targets.
* ``nemotron_block_diffusion`` (coefficient ``diffusion_coefficient``,
  default 0.3): the sum over corrupted rows of ``CE / p`` of that sequence;
  ``effective_weight`` is the number of corrupted rows. It is an exact,
  differentiable zero with weight 0 when nothing is corrupted.

``rows`` holds ``(sequence index, row index)`` on the CPU: target rows for the
causal term and corrupted answer rows for the diffusion term. CE is computed in
FP32 (FP64 stays FP64) after gathering only the scored rows into
``diffusion_head``. ``config.dlm_loss_weight`` and ``config.ar_loss_weight``
are not applied; the coefficients are explicit.

These losses are not the released ones. The stock bidirectional forward has no
causal term, and the ``block_diff`` branch returns one pooled
``(diffusion_sum + ar_weight * ar_sum, masked + ar_weight * length)`` pair with
whole-sequence blocks. When the answer starts on a block boundary, every row is
a token and the length is short, the numerators here equal that branch's two
sums; the normalization still differs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .execution import LossTerm
from .nemotron_modes import attention_mode, current_modes

CAUSAL_TERM = "nemotron_causal_ce"
DIFFUSION_TERM = "nemotron_block_diffusion"
DEFAULT_DIFFUSION_COEFFICIENT = 0.3
DEFAULT_EPS = 1e-3
IGNORE_INDEX = -100
SUPPORTED_PARADIGMS = ("bidirectional", "autoregressive")
SUPPORTED_ATTENTION = ("sdpa", "eager")


def _tensor(value: object, name: str, *, ndim: int, dtype: torch.dtype | None = None) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions; got shape {tuple(value.shape)}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}; got {value.dtype}")
    return value


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _check_eps(eps: object) -> float:
    if isinstance(eps, bool) or not isinstance(eps, int | float):
        raise ValueError("eps must be a real number")
    eps = float(eps)
    if not 0.0 < eps <= 1.0:
        raise ValueError(f"eps must lie in (0, 1]; got {eps}")
    return eps


def _check_coefficient(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("diffusion_coefficient must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("diffusion_coefficient must be finite and nonnegative")
    return value


@dataclass(frozen=True, eq=False)
class JointSftSequence:
    """One compact, unpadded joint SFT example.

    Attributes:
        clean_embeds: ``[L, D]`` clean input rows (token embeddings or projected
            observation rows). Kept differentiable; gradients reach the caller.
        target_ids: ``[L]`` long; the token ID at token rows, ``-100`` elsewhere.
        answer: ``[L]`` bool; the eligible answer rows, one contiguous run that
            starts at row 1 or later. Every answer row is a token row.
        positions: ``[L]`` long, nonnegative and strictly increasing RoPE
            positions, or ``None`` for ``arange(L)``.
        answer_start: Derived; the first answer row.
        answer_end: Derived; one past the last answer row.
    """

    clean_embeds: Tensor
    target_ids: Tensor
    answer: Tensor
    positions: Tensor | None = None
    answer_start: int = field(init=False, repr=False)
    answer_end: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        embeds = _tensor(self.clean_embeds, "clean_embeds", ndim=2)
        if not embeds.is_floating_point():
            raise ValueError(f"clean_embeds must be floating point; got {embeds.dtype}")
        length, width = embeds.shape
        if length < 2 or width < 1:
            raise ValueError(
                f"clean_embeds needs at least 2 rows and 1 column; got {tuple(embeds.shape)}"
            )
        named = [("target_ids", self.target_ids, torch.long), ("answer", self.answer, torch.bool)]
        if self.positions is not None:
            named.append(("positions", self.positions, torch.long))
        for name, value, dtype in named:
            _tensor(value, name, ndim=1, dtype=dtype)
            if value.shape[0] != length:
                raise ValueError(f"{name} must have length {length}; got {value.shape[0]}")
            if value.device != embeds.device:
                raise ValueError(f"{name} must be on {embeds.device}; got {value.device}")
        targets = self.target_ids
        if not bool(((targets == IGNORE_INDEX) | (targets >= 0)).all()):
            raise ValueError("target_ids must hold token IDs >= 0 or -100")
        rows = self.answer.nonzero().flatten()
        if rows.numel() == 0:
            raise ValueError("answer must mark at least one row")
        start, end = int(rows[0]), int(rows[-1]) + 1
        if end - start != rows.numel():
            raise ValueError("answer rows must be contiguous")
        if start == 0:
            raise ValueError("answer must start at row 1 or later; row 0 has no causal predictor")
        if bool((targets[start:end] < 0).any()):
            raise ValueError("every answer row must be a token row with a target ID")
        if self.positions is not None:
            if bool((self.positions < 0).any()):
                raise ValueError("positions must be nonnegative")
            if not bool((self.positions[1:] > self.positions[:-1]).all()):
                raise ValueError("positions must be strictly increasing")
        object.__setattr__(self, "answer_start", start)
        object.__setattr__(self, "answer_end", end)

    @property
    def answer_length(self) -> int:
        """Return the number of answer rows."""
        return self.answer_end - self.answer_start

    def row_positions(self) -> Tensor:
        """Return the ``[L]`` positions, defaulting to ``arange(L)``."""
        if self.positions is not None:
            return self.positions
        return torch.arange(self.clean_embeds.shape[0], device=self.clean_embeds.device)


@dataclass(frozen=True, eq=False)
class BlockCorruption:
    """One sequence's corruption draw.

    Attributes:
        t: 0-d floating tensor (or real number) in ``[0, 1]``; the time draw.
            Stored as a 0-d float32 tensor. The corruption probability is
            ``(1 - eps) * t + eps`` with the ``eps`` of the objective call.
        masked: ``[L]`` bool; ``True`` at the answer rows replaced by the mask
            embedding. It must stay inside the sequence's answer.
    """

    t: Tensor
    masked: Tensor

    def __post_init__(self) -> None:
        t = self.t
        if isinstance(t, bool) or not isinstance(t, int | float | Tensor):
            raise ValueError("t must be a real number or a 0-d floating tensor")
        if isinstance(t, Tensor):
            if t.ndim != 0 or not t.is_floating_point():
                raise ValueError("t must be a 0-d floating tensor")
            t = t.detach().to(torch.float32)
        else:
            t = torch.tensor(float(t), dtype=torch.float32)
        if not bool(torch.isfinite(t)) or not 0.0 <= float(t) <= 1.0:
            raise ValueError(f"t must lie in [0, 1]; got {float(t)}")
        _tensor(self.masked, "masked", ndim=1, dtype=torch.bool)
        object.__setattr__(self, "t", t)


def corruption_probability(t: Tensor, eps: float) -> Tensor:
    """Return ``(1 - eps) * t + eps``, the released corruption probability."""
    return (1 - eps) * t + eps


def _check_sequences(sequences: object) -> tuple[JointSftSequence, ...]:
    if isinstance(sequences, JointSftSequence) or not isinstance(sequences, Sequence):
        raise ValueError("sequences must be a sequence of JointSftSequence")
    found = tuple(sequences)
    if not found:
        raise ValueError("at least one sequence is required")
    for index, item in enumerate(found):
        if not isinstance(item, JointSftSequence):
            raise ValueError(f"sequences[{index}] must be a JointSftSequence")
    return found


def sample_corruption(
    sequences: Sequence[JointSftSequence], *, eps: float = DEFAULT_EPS, generator: torch.Generator
) -> tuple[BlockCorruption, ...]:
    """Draw one :class:`BlockCorruption` per sequence (see the module notes)."""
    eps = _check_eps(eps)
    found = _check_sequences(sequences)
    if not isinstance(generator, torch.Generator):
        raise ValueError("generator must be a torch.Generator")
    device = generator.device
    times = torch.rand(len(found), generator=generator, device=device, dtype=torch.float32)
    records = []
    for index, sequence in enumerate(found):
        t = times[index].clone()
        draws = torch.rand(
            sequence.answer_length, generator=generator, device=device, dtype=torch.float32
        )
        chosen = draws < corruption_probability(t, eps)
        masked = torch.zeros_like(sequence.answer)
        masked[sequence.answer_start : sequence.answer_end] = chosen.to(masked.device)
        records.append(BlockCorruption(t=t, masked=masked))
    return tuple(records)


def joint_visibility(
    *,
    answer_start: int,
    answer_end: int,
    block_length: int,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the ``[T, T]`` bool visibility of the combined layout.

    Rows ``0..answer_end-1`` are the clean stream and the last
    ``answer_end - answer_start`` rows the noisy answer copy, so
    ``T = 2 * answer_end - answer_start``. ``True`` means the query row (first
    index) may attend to the key row (second index).
    """
    start = _positive_int(answer_start, "answer_start")
    end = _positive_int(answer_end, "answer_end")
    block = _positive_int(block_length, "block_length")
    if end <= start:
        raise ValueError("answer_end must be greater than answer_start")
    clean = torch.arange(end, device=device)
    blocks = torch.arange(end - start, device=device) // block
    clean_to_clean = clean[None, :] <= clean[:, None]
    clean_to_noisy = torch.zeros(end, end - start, dtype=torch.bool, device=device)
    noisy_to_clean = clean[None, :] < (start + blocks * block)[:, None]
    noisy_to_noisy = blocks[:, None] == blocks[None, :]
    top = torch.cat([clean_to_clean, clean_to_noisy], dim=1)
    bottom = torch.cat([noisy_to_clean, noisy_to_noisy], dim=1)
    return torch.cat([top, bottom], dim=0)


@dataclass(frozen=True, eq=False)
class JointSftStates:
    """Final normalized encoder states of one combined forward.

    Attributes:
        clean_hidden: ``[E, D]`` clean causal states of rows ``0..E-1``, where
            ``E`` is the answer end.
        noisy_hidden: ``[A, D]`` states of the noisy answer rows, in row order.
    """

    clean_hidden: Tensor
    noisy_hidden: Tensor


def _attention_implementation(model: Any) -> str:
    found = {layer.self_attn.config._attn_implementation for layer in model.encoder.layers}
    if len(found) != 1 or next(iter(found)) not in SUPPORTED_ATTENTION:
        raise ValueError(
            f"nemotron joint SFT needs one of {SUPPORTED_ATTENTION} attention; got {sorted(found)}"
        )
    return next(iter(found))


def _check_model(model: Any, sequences: Sequence[JointSftSequence], mask_token_id: object) -> None:
    config = model.config
    paradigm = getattr(config, "dlm_paradigm", None)
    if paradigm not in SUPPORTED_PARADIGMS:
        raise ValueError(
            f"dlm_paradigm {paradigm!r} is not supported; block_diff attention ignores "
            f"explicit masks and splits at half the length (use one of {SUPPORTED_PARADIGMS})"
        )
    if getattr(model.encoder.config, "sliding_window", None) is not None:
        raise ValueError("sliding-window attention is not supported")
    _attention_implementation(model)
    checkpointed = any(
        getattr(layer, "gradient_checkpointing", False) and layer.training
        for layer in model.encoder.layers
    )
    if checkpointed and any(current_modes(model)):
        raise ValueError(
            "gradient checkpointing recomputes attention during backward, after this call; "
            "hold attention_mode(model, diffusion_lm=False) across the forward and the "
            "backward, or disable checkpointing"
        )
    vocab = int(config.vocab_size)
    if type(mask_token_id) is not int or not 0 <= mask_token_id < vocab:
        raise ValueError(f"mask_token_id must be an integer in [0, {vocab})")
    if mask_token_id != config.mask_token_id:
        raise ValueError(
            f"mask_token_id {mask_token_id} differs from the model's {config.mask_token_id}"
        )
    weight = model.encoder.embed_tokens.weight
    limit = int(config.max_position_embeddings)
    for index, sequence in enumerate(sequences):
        embeds = sequence.clean_embeds
        if embeds.shape[1] != config.hidden_size:
            raise ValueError(
                f"sequences[{index}].clean_embeds width {embeds.shape[1]} differs from "
                f"hidden_size {config.hidden_size}"
            )
        if embeds.dtype != weight.dtype or embeds.device != weight.device:
            raise ValueError(
                f"sequences[{index}].clean_embeds must be {weight.dtype} on {weight.device}; "
                f"got {embeds.dtype} on {embeds.device}"
            )
        answer_targets = sequence.target_ids[sequence.answer_start : sequence.answer_end]
        if bool((answer_targets >= vocab).any()):
            raise ValueError(f"sequences[{index}] has answer target IDs outside [0, {vocab})")
        if bool((answer_targets == mask_token_id).any()):
            raise ValueError(f"sequences[{index}] has the mask token as an answer target")
        if int(sequence.row_positions()[-1]) >= limit:
            raise ValueError(f"sequences[{index}] has positions >= max_position_embeddings {limit}")


def _check_corruption(
    corruption: object, sequences: Sequence[JointSftSequence]
) -> tuple[BlockCorruption, ...]:
    if not isinstance(corruption, Sequence):
        raise ValueError("corruption must be a sequence of BlockCorruption")
    found = tuple(corruption)
    if len(found) != len(sequences):
        raise ValueError(f"corruption needs {len(sequences)} records; got {len(found)}")
    for index, (record, sequence) in enumerate(zip(found, sequences, strict=True)):
        if not isinstance(record, BlockCorruption):
            raise ValueError(f"corruption[{index}] must be a BlockCorruption")
        if record.masked.shape != sequence.answer.shape:
            raise ValueError(
                f"corruption[{index}].masked must have shape {tuple(sequence.answer.shape)}"
            )
        if record.masked.device != sequence.answer.device:
            raise ValueError(f"corruption[{index}].masked must be on {sequence.answer.device}")
        if bool((record.masked & ~sequence.answer).any()):
            raise ValueError(f"corruption[{index}] corrupts rows outside the answer")
    return found


def _states(
    model: Any, sequence: JointSftSequence, record: BlockCorruption, block_length: int, mask_id: int
) -> JointSftStates:
    start, end = sequence.answer_start, sequence.answer_end
    clean = sequence.clean_embeds[:end]
    positions = sequence.row_positions()[:end]
    mask_row = model.encoder.embed_tokens(torch.tensor([mask_id], device=clean.device))
    chosen = record.masked[start:end]
    noisy = torch.where(chosen[:, None], mask_row, clean[start:end])
    embeds = torch.cat([clean, noisy], dim=0)[None]
    row_positions = torch.cat([positions, positions[start:end]])
    visible = joint_visibility(
        answer_start=start, answer_end=end, block_length=block_length, device=clean.device
    )
    if _attention_implementation(model) == "sdpa":
        mask = visible[None, None]
    else:
        mask = torch.zeros(visible.shape, dtype=clean.dtype, device=clean.device)
        mask = mask.masked_fill(~visible, torch.finfo(clean.dtype).min)[None, None]
    with attention_mode(model, diffusion_lm=False):
        output = model.encoder(
            inputs_embeds=embeds,
            attention_mask=mask,
            position_ids=row_positions[None],
            cache_position=row_positions,
            past_key_values=None,
            use_cache=False,
            use_causal_mask=True,
        )
    hidden = output.last_hidden_state[0]
    return JointSftStates(clean_hidden=hidden[:end], noisy_hidden=hidden[end:])


def joint_sft_states(
    model: Any,
    sequence: JointSftSequence,
    corruption: BlockCorruption,
    *,
    block_length: int,
    mask_token_id: int,
) -> JointSftStates:
    """Validate the inputs and return the states of one combined forward."""
    if not isinstance(sequence, JointSftSequence):
        raise ValueError("sequence must be a JointSftSequence")
    block_length = _positive_int(block_length, "block_length")
    _check_model(model, (sequence,), mask_token_id)
    (record,) = _check_corruption((corruption,), (sequence,))
    return _states(model, sequence, record, block_length, mask_token_id)


def _token_ce(logits: Tensor, targets: Tensor) -> Tensor:
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return F.cross_entropy(logits.to(dtype), targets, reduction="none")


def _rows(sequence_index: int, row_indices: Tensor) -> Tensor:
    row_indices = row_indices.to(device="cpu", dtype=torch.long)
    return torch.stack([torch.full_like(row_indices, sequence_index), row_indices], dim=1)


def joint_sft_terms(
    model: Any,
    sequences: Sequence[JointSftSequence],
    *,
    block_length: int,
    mask_token_id: int,
    diffusion_coefficient: float = DEFAULT_DIFFUSION_COEFFICIENT,
    eps: float = DEFAULT_EPS,
    generator: torch.Generator | None = None,
    corruption: Sequence[BlockCorruption] | None = None,
) -> tuple[LossTerm, LossTerm]:
    """Return the ``(nemotron_causal_ce, nemotron_block_diffusion)`` loss terms.

    Pass exactly one of ``generator`` (draws with :func:`sample_corruption`)
    or ``corruption`` (one recorded :class:`BlockCorruption` per sequence).
    See the module notes for layout, visibility, sampling and reduction.
    """
    found = _check_sequences(sequences)
    block_length = _positive_int(block_length, "block_length")
    eps = _check_eps(eps)
    coefficient = _check_coefficient(diffusion_coefficient)
    if (generator is None) == (corruption is None):
        raise ValueError("pass exactly one of generator or corruption")
    _check_model(model, found, mask_token_id)
    # Exactly one of the two is set (checked above); testing the generator narrows its type.
    if generator is not None:
        records = sample_corruption(found, eps=eps, generator=generator)
    else:
        records = _check_corruption(corruption, found)
    head = model.diffusion_head
    causal_sums, causal_rows, diffusion_sums, diffusion_rows = [], [], [], []
    for index, (sequence, record) in enumerate(zip(found, records, strict=True)):
        states = _states(model, sequence, record, block_length, mask_token_id)
        start, end = sequence.answer_start, sequence.answer_end
        targets = sequence.target_ids[start:end]
        causal_logits = head(states.clean_hidden[start - 1 : end - 1])
        causal_sums.append(_token_ce(causal_logits, targets).sum())
        causal_rows.append(_rows(index, torch.arange(start, end)))
        chosen = record.masked[start:end]
        noisy_logits = head(states.noisy_hidden[chosen])
        losses = _token_ce(noisy_logits, targets[chosen])
        probability = corruption_probability(record.t, eps).to(losses.device)
        diffusion_sums.append((losses / probability).sum())
        diffusion_rows.append(_rows(index, chosen.nonzero().flatten() + start))
    causal_rows_all = torch.cat(causal_rows)
    diffusion_rows_all = torch.cat(diffusion_rows)
    causal_sum = torch.stack(causal_sums).sum()
    diffusion_sum = torch.stack(diffusion_sums).sum()

    def weight(rows: Tensor, like: Tensor) -> Tensor:
        return torch.tensor(float(rows.shape[0]), dtype=like.dtype, device=like.device)

    causal = LossTerm(
        name=CAUSAL_TERM,
        loss_sum=causal_sum,
        effective_weight=weight(causal_rows_all, causal_sum),
        coefficient=1.0,
        rows=causal_rows_all,
    )
    diffusion = LossTerm(
        name=DIFFUSION_TERM,
        loss_sum=diffusion_sum,
        effective_weight=weight(diffusion_rows_all, diffusion_sum),
        coefficient=coefficient,
        rows=diffusion_rows_all,
    )
    return causal, diffusion
