"""Native diffusion generation for Nemotron-Labs-Diffusion-14B.

:func:`diffusion_generate` re-implements the released
``NemotronLabsDiffusionModel.generate`` sampler (the pinned revision in
:mod:`src.backends.nemotron_code`) for prompts given as embedding rows, so one
loop serves token-only prompts (embedded with ``model.encoder.embed_tokens``)
and projected prefill. :func:`causal_generate_diagnostic` adapts the released
``ar_generate`` loop the same way. It is a labelled text diagnostic and never
counts as a diffusion run. Like ``ar_generate`` it keeps raw token IDs, so it
can return the mask ID; such a trace lists it in ``mask_positions`` and is
never a valid answer (``is_valid_answer``).

Released behaviour that is kept. The prompt is prefilled causally into a KV
cache. Position zero of every block is seeded with the last causal
prediction. Each refinement step runs the block bidirectionally against the
read-only prefix cache, takes the argmax candidate (Gumbel-max when
``temperature > 0``) at every masked position, scores it by its softmax
probability and commits the most confident candidate plus every other one not
below ``threshold`` (or the released fixed schedule when ``threshold`` is
``None``). A block gets at most ``block_length`` steps and stops early once
an EOS has no mask before it. Each finished block is run once more, causally
and with cache update, which extends the cache and yields the next seed.
Confidences and candidates are computed in the logits dtype, the Gumbel noise
in float64, and draws happen in the released order and shapes.

Interpretations of the released behaviour (each is a deliberate choice):

* Examples run one at a time (batch size one). The released batch loop
  couples rows: refinement stops when any row is closed by an EOS and the
  early return waits for every row. Each trace equals the released sampler
  run on that example alone. A generator shared by the examples is drawn
  from in order, as by successive released calls on one RNG.
* ``committed_ids`` exclude the EOS. ``eos_token_id`` names the EOS that ended
  the answer. Several EOS IDs are accepted (the released sampler takes one);
  an empty tuple disables EOS stops. Nothing falls back to the config.
* A block is complete when no mask ID precedes its first EOS. A block still
  incomplete after its steps (possible only when the model ranks the mask ID
  first) stops the example with ``stop_reason="error"`` and
  ``error="unresolved_mask"``. Only earlier complete blocks are committed,
  even when the unresolved position lies beyond the caller's limit. The
  released sampler would carry on and return mask IDs.
* Non-finite logits used for a decision stop the example with
  ``"error"``/``"nonfinite_logits"``. Exceptions raised by the model
  propagate to the caller (after the flags are restored and the cache is
  released), and the call returns no traces.
* Budgets are validated first. A positive budget is then rounded up to a
  multiple of ``block_length``, the rounded budget must fit
  ``max_position_embeddings`` and is decoded exactly as released, and the
  answer is cut to the caller's ``max_new_tokens``. An EOS past that limit
  reports ``"length"``. A zero budget returns at once with no forward.
* The cache-extension forward after the last decoded block (including an EOS
  block) runs as released, so ``nfe`` and the final cache length match. With
  ``temperature > 0`` its next-block seed is drawn and discarded, as released,
  so a generator shared by successive examples or calls advances exactly as
  in successive released calls. Non-finite logits there stop the example with
  ``"error"``/``"nonfinite_logits"`` and every decoded block committed (the
  released draw would raise). A greedy seed draws nothing, so the last one is
  not computed.
* Counting. ``nfe`` follows the released convention: one per refinement
  forward plus one per block extension, prefill excluded.
  ``total_forwards`` counts every encoder forward that ran, prefill included
  (``nfe + 1`` for a finished run). A full-recomputation forward counts as one
  forward.
* ``use_cache=False`` is a numerical cross-check with the same causal prefix.
  Each refinement runs one forward over the prefix and the block under the
  causal flags with an explicit mask (prefix rows token-causal, block rows see
  the prefix and the whole block). Each block extension runs one causal
  forward over the same rows. Only the ``sdpa`` (boolean mask) and ``eager``
  (additive mask) attention implementations are supported. Without
  ``causal_context`` the released sampler has no causal prefix, so that
  combination is rejected.
* ``temperature > 0`` needs an explicit ``torch.Generator``; the global RNG is
  never used. Greedy decoding never draws. The generator state after an
  example stopped by an error or a cancellation has no released counterpart.
* ``cancel`` is checked before each example waits for the model lock, again
  right after the lock is acquired (so a request cancelled while it waited
  runs no forward, not even the prefill), and before every later forward
  except the trailing extension. The block in progress is dropped, earlier
  complete blocks are kept, and the remaining examples report ``"cancelled"``
  with no forward.
* The model must be in eval mode with the ``bidirectional`` paradigm,
  ``mask_token_id`` must equal the model's, and prompts must already have the
  embedding width, dtype and device (nothing is cast).
* Only the last prefill or extension row goes through the diffusion head (the
  released sampler projects every row and keeps the last one).

Every ``diffusion_lm`` flag change goes through
:func:`src.backends.nemotron_modes.attention_mode`, which also serializes
concurrent requests on one model, one example at a time.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Literal

import torch

from src.backends.nemotron_modes import attention_mode
from src.backends.text_contracts import FinishReason

__all__ = [
    "DiffusionSampling",
    "DiffusionStep",
    "GenerationTrace",
    "causal_generate_diagnostic",
    "diffusion_generate",
]

Route = Literal["diffusion", "causal_diagnostic"]
ErrorCode = Literal["unresolved_mask", "nonfinite_logits"]

_STOP_REASONS = ("eoa", "length", "cancelled", "error")
_ROUTES = ("diffusion", "causal_diagnostic")
_ERRORS = ("unresolved_mask", "nonfinite_logits")
_RECOMPUTE_ATTENTION = ("sdpa", "eager")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class DiffusionSampling:
    """Settings of the released native sampler.

    Attributes:
        block_length: Tokens per block, which is also the number of refinement
            steps a block may take, as released.
        threshold: Confidence threshold. Each step commits the most confident
            candidate and every other candidate whose confidence is not below
            the threshold. ``None`` uses the released fixed schedule (the
            masked count spread evenly over ``block_length`` steps).
        temperature: ``0`` is greedy. Above ``0`` seeds are drawn from the
            tempered softmax and candidates by the released Gumbel-max rule,
            both from the caller's generator.
        causal_context: The released default. Prefill and block extension run
            causally and position zero of every block is seeded from the last
            causal prediction. ``False`` runs every forward bidirectionally and
            starts every block fully masked.
        use_cache: ``True`` refines each block against the read-only prefix
            cache. ``False`` recomputes the same causal prefix in every forward
            instead (a cross-check; needs ``causal_context``).
    """

    block_length: int = 32
    threshold: float | None = 0.9
    temperature: float = 0.0
    causal_context: bool = True
    use_cache: bool = True

    def __post_init__(self) -> None:
        if not _is_int(self.block_length) or self.block_length < 1:
            raise ValueError("block_length must be a positive int")
        if self.threshold is not None:
            if not _is_real(self.threshold) or not 0.0 <= self.threshold <= 1.0:
                raise ValueError("threshold must be None or a finite number in [0, 1]")
            object.__setattr__(self, "threshold", float(self.threshold))
        if not _is_real(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be a finite number >= 0")
        object.__setattr__(self, "temperature", float(self.temperature))
        if not isinstance(self.causal_context, bool):
            raise TypeError("causal_context must be a bool")
        if not isinstance(self.use_cache, bool):
            raise TypeError("use_cache must be a bool")
        if not self.use_cache and not self.causal_context:
            raise ValueError(
                "use_cache=False recomputes the causal prefix, so it needs causal_context=True"
            )


@dataclass(frozen=True)
class DiffusionStep:
    """One refinement forward of one block, recorded when ``record_steps`` is set.

    Positions are block-relative; position zero holds the causal seed.

    Attributes:
        block: Block index within the answer.
        step: Refinement step within the block.
        prefix_length: Prefix rows the block attended to: the KV cache length
            the step read, or the recomputed prefix rows with ``use_cache=False``.
        masked: Positions holding the mask ID before the step, ascending.
        candidates: Candidate token at each masked position.
        confidences: Softmax probability of each candidate, in the logits dtype.
        transferred: Positions the step committed, ascending.
    """

    block: int
    step: int
    prefix_length: int
    masked: tuple[int, ...]
    candidates: tuple[int, ...]
    confidences: tuple[float, ...]
    transferred: tuple[int, ...]


@dataclass(frozen=True)
class GenerationTrace:
    """Result of one example.

    Attributes:
        committed_ids: Answer token IDs only. Never prompt rows, tokens of an
            incomplete block, the EOS itself or anything past the first EOS or
            the caller's ``max_new_tokens``. Never a mask ID, with one
            exception: the causal diagnostic keeps raw IDs as the released
            ``ar_generate`` does, so a mask ID it decodes stays here and is
            listed in ``mask_positions``.
        stop_reason: ``"eoa"`` when an EOS ended the answer within the limit,
            ``"length"`` when the limit was reached, ``"cancelled"``, or
            ``"error"`` (see ``error``).
        nfe: Released counting convention. Diffusion: one per refinement
            forward plus one per block extension, prefill excluded. Causal
            diagnostic: one per sampled token, as in ``ar_generate``.
        total_forwards: Every encoder forward that ran for the example,
            prefill included.
        route: ``"diffusion"``, or ``"causal_diagnostic"`` for the labelled
            diagnostic, which is never a diffusion run.
        steps: Per-step records when ``record_steps`` is set.
        block_seeds: Causal seed placed at position zero of each started block.
        eos_token_id: The EOS ID that ended the answer, set only with ``"eoa"``.
        error: ``"unresolved_mask"`` or ``"nonfinite_logits"``, set only with
            ``"error"``.
        prompt_rows: Physical prompt rows (embedding rows) of the example.
        mask_positions: Positions in ``committed_ids`` that hold the model's
            mask ID, ascending. Always empty for a diffusion run. A causal
            diagnostic that lists any is not a valid answer (see
            ``is_valid_answer``).
    """

    committed_ids: tuple[int, ...]
    stop_reason: FinishReason
    nfe: int
    total_forwards: int
    route: Route = "diffusion"
    steps: tuple[DiffusionStep, ...] = ()
    block_seeds: tuple[int, ...] = ()
    eos_token_id: int | None = None
    error: ErrorCode | None = None
    prompt_rows: int = 0
    mask_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not all(_is_int(token) and token >= 0 for token in self.committed_ids):
            raise ValueError("committed_ids must be non-negative ints")
        if self.stop_reason not in _STOP_REASONS:
            raise ValueError(f"stop_reason must be one of {_STOP_REASONS}")
        if self.route not in _ROUTES:
            raise ValueError(f"route must be one of {_ROUTES}")
        if not _is_int(self.nfe) or self.nfe < 0:
            raise ValueError("nfe must be an int >= 0")
        if not _is_int(self.total_forwards) or self.total_forwards < self.nfe:
            raise ValueError("total_forwards must be an int >= nfe")
        if (self.error is not None) != (self.stop_reason == "error"):
            raise ValueError("error is set exactly when stop_reason is 'error'")
        if self.error is not None and self.error not in _ERRORS:
            raise ValueError(f"error must be one of {_ERRORS}")
        if (self.eos_token_id is not None) != (self.stop_reason == "eoa"):
            raise ValueError("eos_token_id is set exactly when stop_reason is 'eoa'")
        if self.route == "causal_diagnostic" and (self.steps or self.block_seeds):
            raise ValueError("the causal diagnostic has no diffusion steps or block seeds")
        self._check_mask_positions()

    def _check_mask_positions(self) -> None:
        positions = self.mask_positions
        if not all(_is_int(position) for position in positions):
            raise ValueError("mask_positions must be ints")
        if list(positions) != sorted(set(positions)):
            raise ValueError("mask_positions must be distinct and ascending")
        if not positions:
            return
        if self.route != "causal_diagnostic":
            raise ValueError("only the causal diagnostic keeps a mask ID in committed_ids")
        if positions[0] < 0 or positions[-1] >= len(self.committed_ids):
            raise ValueError("mask_positions must index committed_ids")
        mask_id = self.committed_ids[positions[0]]
        held = tuple(index for index, token in enumerate(self.committed_ids) if token == mask_id)
        if held != tuple(positions):
            raise ValueError("mask_positions must list every position holding one mask ID")

    @property
    def is_diffusion_run(self) -> bool:
        """Whether this trace may be counted as a diffusion run."""
        return self.route == "diffusion"

    @property
    def is_valid_answer(self) -> bool:
        """Whether ``committed_ids`` may be counted as a valid completed answer.

        Only an ``"eoa"`` or ``"length"`` stop with no mask ID in
        ``committed_ids`` qualifies. A cancelled or error trace holds a partial
        answer, and a causal diagnostic that decoded the mask ID keeps it as a
        raw ID (``mask_positions``); neither is a valid answer.
        """
        return self.stop_reason in ("eoa", "length") and not self.mask_positions


def _cancel_probe(cancel: Any) -> Callable[[], bool]:
    if cancel is None:
        return lambda: False
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        return lambda: bool(is_set())
    if callable(cancel):
        return lambda: bool(cancel())
    raise TypeError("cancel must be None, an object with is_set(), or a zero-argument callable")


def _cancelled_before_any_forward(rows: torch.Tensor, route: Route) -> GenerationTrace:
    return GenerationTrace((), "cancelled", 0, 0, route=route, prompt_rows=int(rows.shape[0]))


def _check_eval(model: Any) -> None:
    if model.training:
        raise ValueError("call model.eval() first: generation runs the released eval path")


def _check_diffusion_model(model: Any, sampling: DiffusionSampling) -> None:
    _check_eval(model)
    paradigm = getattr(model.config, "dlm_paradigm", None)
    if paradigm != "bidirectional":
        raise ValueError(f"native generation needs dlm_paradigm 'bidirectional', got {paradigm!r}")
    if not sampling.use_cache:
        implementation = getattr(model.encoder.config, "_attn_implementation", None)
        if implementation not in _RECOMPUTE_ATTENTION:
            raise ValueError(
                f"use_cache=False supports attention {_RECOMPUTE_ATTENTION}, got {implementation!r}"
            )


def _check_prompts(model: Any, prompt_embeds: Any) -> list[torch.Tensor]:
    if isinstance(prompt_embeds, torch.Tensor) or not isinstance(prompt_embeds, Sequence):
        raise TypeError(
            "prompt_embeds must be a sequence of [rows, hidden] tensors, one per example"
        )
    weight = model.encoder.embed_tokens.weight
    width = int(weight.shape[1])
    prompts = []
    for index, rows in enumerate(prompt_embeds):
        name = f"prompt_embeds[{index}]"
        if not isinstance(rows, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if rows.ndim != 2 or int(rows.shape[1]) != width:
            raise ValueError(f"{name} must have shape [rows, {width}], got {list(rows.shape)}")
        if rows.shape[0] == 0:
            raise ValueError(f"{name} has no rows")
        if rows.dtype != weight.dtype:
            raise ValueError(f"{name} has dtype {rows.dtype}, the embeddings use {weight.dtype}")
        if rows.device != weight.device:
            raise ValueError(f"{name} is on {rows.device}, the model is on {weight.device}")
        if not bool(torch.isfinite(rows).all()):
            raise ValueError(f"{name} has non-finite values")
        prompts.append(rows)
    return prompts


def _check_budget(max_new_tokens: Any) -> int:
    if not _is_int(max_new_tokens) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be an int >= 0")
    return int(max_new_tokens)


def _check_mask(model: Any, mask_token_id: Any) -> int:
    if not _is_int(mask_token_id):
        raise TypeError("mask_token_id must be an int")
    if mask_token_id != model.mask_token_id:
        raise ValueError(
            f"mask_token_id {mask_token_id} does not match the model's {model.mask_token_id}"
        )
    return int(mask_token_id)


def _check_eos(model: Any, eos_token_ids: Any, mask_id: int) -> tuple[int, ...]:
    if isinstance(eos_token_ids, (str, bytes)) or not isinstance(eos_token_ids, Sequence):
        raise TypeError("eos_token_ids must be a sequence of ints")
    ids = tuple(eos_token_ids)
    vocab = int(model.encoder.embed_tokens.num_embeddings)
    for token in ids:
        if not _is_int(token) or not 0 <= token < vocab:
            raise ValueError(f"EOS ID {token!r} is not a token ID below {vocab}")
    if len(set(ids)) != len(ids):
        raise ValueError("eos_token_ids must be distinct")
    if mask_id in ids:
        raise ValueError("an EOS ID equals the mask ID")
    return ids


def _check_capacity(model: Any, prompts: Sequence[torch.Tensor], budget: int) -> None:
    capacity = getattr(model.config, "max_position_embeddings", None)
    if capacity is None:
        return
    for index, rows in enumerate(prompts):
        if int(rows.shape[0]) + budget > capacity:
            raise ValueError(
                f"prompt_embeds[{index}]: {int(rows.shape[0])} prompt rows plus {budget} "
                f"generated positions exceed max_position_embeddings={capacity}"
            )


def _new_cache() -> Any:
    from transformers.cache_utils import DynamicCache

    return DynamicCache()


def _release(cache: Any) -> None:
    layers = getattr(cache, "layers", None)
    if isinstance(layers, list):
        layers.clear()


def _finite(values: torch.Tensor) -> bool:
    return bool(torch.isfinite(values).all())


def _schedule(masked: int, steps: int) -> list[int]:
    """Released ``_get_num_transfer_tokens`` for one row."""
    base, remainder = divmod(masked, steps)
    return [base + (1 if step < remainder else 0) for step in range(steps)]


def _sample_seed(logits: torch.Tensor, temperature: float, generator: Any) -> int:
    """Released seed rule on ``[1, vocab]`` logits."""
    if temperature > 0:
        probs = torch.softmax(logits / temperature, dim=-1)
        draw = torch.multinomial(probs.to(generator.device), num_samples=1, generator=generator)
        return int(draw.item())
    return int(torch.argmax(logits, dim=-1).item())


def _gumbel_scores(logits: torch.Tensor, temperature: float, generator: Any) -> torch.Tensor:
    """Released ``_add_gumbel_noise`` with the caller's generator."""
    values = logits.to(torch.float64)
    noise = torch.rand(
        values.shape, dtype=torch.float64, generator=generator, device=generator.device
    ).to(values.device)
    return values.exp() / (-torch.log(noise)) ** temperature


def _transfer(
    logits: torch.Tensor,
    masked: torch.Tensor,
    block: torch.Tensor,
    *,
    quota: int,
    threshold: float | None,
    temperature: float,
    generator: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Released ``_get_transfer_index`` for one row of ``[length, vocab]`` logits.

    Returns the candidates (unmasked positions keep their token), the
    confidences (``-inf`` off the mask) and the positions to commit.
    """
    scores = _gumbel_scores(logits, temperature, generator) if temperature > 0 else logits
    candidates = torch.argmax(scores, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    chosen = torch.gather(probs, -1, candidates[:, None]).squeeze(-1)
    candidates = torch.where(masked, candidates, block)
    confidence = torch.where(masked, chosen, -math.inf)
    if threshold is not None:
        quota = int(masked.sum())
    order = torch.topk(confidence, k=quota).indices
    keep = torch.ones(quota, dtype=torch.bool, device=confidence.device)
    if threshold is not None and quota > 1:
        # The top candidate always commits (the highest-confidence fallback).
        keep[1:] = ~(confidence[order[1:]] < threshold)
    transfer = torch.zeros_like(masked)
    transfer[order[keep]] = True
    return candidates, confidence, transfer


def _closed_by_eos(block: torch.Tensor, eos: torch.Tensor, mask_id: int) -> bool:
    """Released early stop: the block has an EOS and no mask before it."""
    hits = torch.isin(block, eos)
    if not bool(hits.any()):
        return False
    after = hits.cumsum(0).bool()
    return not bool(((block == mask_id) & ~after).any())


def _first_eos(block: torch.Tensor, eos: torch.Tensor | None) -> int | None:
    if eos is None:
        return None
    hits = torch.nonzero(torch.isin(block, eos)).flatten()
    return int(hits[0]) if hits.numel() else None


def _step_record(
    block_index: int,
    step: int,
    prefix: int,
    masked: torch.Tensor,
    candidates: torch.Tensor,
    confidence: torch.Tensor,
    transfer: torch.Tensor,
) -> DiffusionStep:
    positions = torch.nonzero(masked).flatten()
    return DiffusionStep(
        block=block_index,
        step=step,
        prefix_length=prefix,
        masked=tuple(positions.tolist()),
        candidates=tuple(candidates[positions].tolist()),
        confidences=tuple(float(value) for value in confidence[positions].tolist()),
        transferred=tuple(torch.nonzero(transfer).flatten().tolist()),
    )


class _Forwards:
    """Encoder forwards of one example, against a KV cache or recomputed in full."""

    def __init__(self, model: Any, rows: torch.Tensor, sampling: DiffusionSampling) -> None:
        self.model = model
        self.causal = sampling.causal_context
        self.context = rows[None]
        self.cache = _new_cache() if sampling.use_cache else None
        self.implementation = getattr(model.encoder.config, "_attn_implementation", None)
        self.count = 0

    def _flags(self, *, causal: bool) -> AbstractContextManager[None]:
        return attention_mode(self.model, diffusion_lm=not causal)

    def prefix_length(self) -> int:
        if self.cache is not None:
            return int(self.cache.get_seq_length())
        return int(self.context.shape[1])

    def _encode(
        self,
        rows: torch.Tensor,
        *,
        start: int,
        update: bool,
        causal: bool,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = torch.arange(start, start + int(rows.shape[1]), device=rows.device)
        extra: dict[str, Any] = {}
        if causal:
            extra["use_causal_mask"] = True
        if mask is not None:
            extra["attention_mask"] = mask
        self.count += 1
        output = self.model.encoder(
            inputs_embeds=rows,
            position_ids=positions[None],
            cache_position=positions,
            past_key_values=self.cache,
            use_cache=update,
            **extra,
        )
        return output.last_hidden_state

    def _last_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.diffusion_head(hidden[:, -1:]).squeeze(1)

    def _block_mask(self, prefix: int, length: int, like: torch.Tensor) -> torch.Tensor:
        total = prefix + length
        allowed = torch.ones(total, total, dtype=torch.bool, device=like.device).tril()
        allowed[prefix:] = True
        if self.implementation == "sdpa":
            return allowed[None, None]
        additive = torch.zeros(total, total, dtype=like.dtype, device=like.device)
        additive.masked_fill_(~allowed, torch.finfo(like.dtype).min)
        return additive[None, None]

    def prefill(self) -> torch.Tensor | None:
        """Run the prompt rows; return the seed logits when the context is causal."""
        # The head runs under the forward's flags, as inside the released forward.
        with self._flags(causal=self.causal):
            hidden = self._encode(
                self.context, start=0, update=self.cache is not None, causal=self.causal
            )
            return self._last_logits(hidden) if self.causal else None

    def refine(self, block: torch.Tensor) -> torch.Tensor:
        """Return ``[length, vocab]`` logits of the block against the prefix."""
        rows = self.model.encoder.embed_tokens(block[None])
        if self.cache is not None:
            # Bidirectional block (the caller holds the diffusion flags), read-only cache.
            hidden = self._encode(rows, start=self.prefix_length(), update=False, causal=False)
            return self.model.diffusion_head(hidden)[0]
        prefix = int(self.context.shape[1])
        sequence = torch.cat([self.context, rows], dim=1)
        mask = self._block_mask(prefix, int(rows.shape[1]), sequence)
        with self._flags(causal=True):
            hidden = self._encode(sequence, start=0, update=False, causal=True, mask=mask)
        # As in the cached path, the head runs under the caller's diffusion flags.
        return self.model.diffusion_head(hidden[:, prefix:])[0]

    def extend(self, block: torch.Tensor, *, need_seed: bool) -> torch.Tensor | None:
        """Append a finished block to the prefix; return the next seed logits if asked."""
        rows = self.model.encoder.embed_tokens(block[None])
        if self.cache is not None:
            with self._flags(causal=self.causal):
                hidden = self._encode(
                    rows, start=self.prefix_length(), update=True, causal=self.causal
                )
                return self._last_logits(hidden) if need_seed else None
        sequence = torch.cat([self.context, rows], dim=1)
        with self._flags(causal=True):
            hidden = self._encode(sequence, start=0, update=False, causal=True)
            self.context = sequence
            return self._last_logits(hidden) if need_seed else None

    def release(self) -> None:
        if self.cache is not None:
            _release(self.cache)
            self.cache = None


def _finish(
    tokens: list[int],
    *,
    limit: int,
    eos: tuple[int, ...],
    stop: FinishReason,
    error: ErrorCode | None,
    nfe: int,
    total_forwards: int,
    route: Route,
    prompt_rows: int,
    mask_id: int,
    steps: Sequence[DiffusionStep] = (),
    seeds: Sequence[int] = (),
) -> GenerationTrace:
    """Normalize decoded tokens to the committed answer and its stop reason.

    A mask ID in a diffusion answer is an internal error. The causal
    diagnostic keeps raw IDs, so its mask IDs are listed in ``mask_positions``.
    """
    end = len(tokens)
    eos_hit: int | None = None
    eos_set = set(eos)
    for position, token in enumerate(tokens):
        if token in eos_set:
            end, eos_hit = position, token
            break
    answer = tokens[:end][:limit]
    if stop in ("cancelled", "error") or len(answer) == limit:
        # An EOS past the caller's limit is never seen; reaching the limit wins.
        eos_hit = None
        if stop not in ("cancelled", "error"):
            stop = "length"
    elif eos_hit is not None:
        stop = "eoa"
    masks = tuple(position for position, token in enumerate(answer) if token == mask_id)
    if masks and route == "diffusion":
        raise RuntimeError("internal error: a mask ID reached the committed answer")
    return GenerationTrace(
        committed_ids=tuple(answer),
        stop_reason=stop,
        nfe=nfe,
        total_forwards=total_forwards,
        route=route,
        steps=tuple(steps),
        block_seeds=tuple(seeds),
        eos_token_id=eos_hit,
        error=error,
        prompt_rows=prompt_rows,
        mask_positions=masks,
    )


def _diffuse(
    model: Any,
    rows: torch.Tensor,
    *,
    blocks: int,
    limit: int,
    sampling: DiffusionSampling,
    mask_id: int,
    eos: tuple[int, ...],
    generator: Any,
    is_cancelled: Callable[[], bool],
    record: bool,
) -> GenerationTrace:
    length = sampling.block_length
    device = rows.device
    eos_ids = torch.tensor(eos, dtype=torch.long, device=device) if eos else None
    tokens: list[int] = []
    steps: list[DiffusionStep] = []
    seeds: list[int] = []
    nfe = 0
    stop: FinishReason = "length"
    error: ErrorCode | None = None
    forwards = _Forwards(model, rows, sampling)
    with attention_mode(model, diffusion_lm=True):
        try:
            if is_cancelled():
                # Cancelled while this request waited for the model lock.
                return _cancelled_before_any_forward(rows, "diffusion")
            seed_logits = forwards.prefill()
            seed: int | None = None
            if seed_logits is not None:
                if not _finite(seed_logits):
                    stop, error = "error", "nonfinite_logits"
                else:
                    seed = _sample_seed(seed_logits, sampling.temperature, generator)
            for index in range(blocks if error is None else 0):
                block = torch.full((length,), mask_id, dtype=torch.long, device=device)
                if seed is not None:
                    block[0] = seed
                    seeds.append(seed)
                start_masked = int((block == mask_id).sum())
                schedule = _schedule(start_masked, length) if sampling.threshold is None else None
                for step in range(length):
                    masked = block == mask_id
                    if not bool(masked.any()):
                        break
                    if is_cancelled():
                        stop = "cancelled"
                        break
                    prefix = forwards.prefix_length()
                    nfe += 1
                    logits = forwards.refine(block)
                    if not _finite(logits):
                        stop, error = "error", "nonfinite_logits"
                        break
                    candidates, confidence, transfer = _transfer(
                        logits,
                        masked,
                        block,
                        quota=schedule[step] if schedule is not None else 0,
                        threshold=sampling.threshold,
                        temperature=sampling.temperature,
                        generator=generator,
                    )
                    if record:
                        steps.append(
                            _step_record(
                                index, step, prefix, masked, candidates, confidence, transfer
                            )
                        )
                    block = torch.where(transfer, candidates, block)
                    if eos_ids is not None and _closed_by_eos(block, eos_ids, mask_id):
                        break
                if stop != "length":
                    break
                end = _first_eos(block, eos_ids)
                if bool((block[: length if end is None else end] == mask_id).any()):
                    stop, error = "error", "unresolved_mask"
                    break
                tokens.extend(int(token) for token in block.tolist())
                last = end is not None or index == blocks - 1
                if not last and is_cancelled():
                    stop = "cancelled"
                    break
                nfe += 1
                # The released sampler draws the next seed after every block, the
                # last one included. A sampled last seed is drawn and discarded so
                # a shared generator advances as in successive released calls; a
                # greedy one draws nothing, so it is not computed.
                need_seed = sampling.causal_context and (not last or sampling.temperature > 0)
                seed_logits = forwards.extend(block, need_seed=need_seed)
                if seed_logits is not None:
                    if not _finite(seed_logits):
                        stop, error = "error", "nonfinite_logits"
                        break
                    seed = _sample_seed(seed_logits, sampling.temperature, generator)
                if last:
                    break
        finally:
            forwards.release()
    return _finish(
        tokens,
        limit=limit,
        eos=eos,
        stop=stop,
        error=error,
        nfe=nfe,
        total_forwards=forwards.count,
        route="diffusion",
        prompt_rows=int(rows.shape[0]),
        mask_id=mask_id,
        steps=steps,
        seeds=seeds,
    )


def diffusion_generate(
    model: Any,
    prompt_embeds: Sequence[torch.Tensor],
    *,
    max_new_tokens: int,
    sampling: DiffusionSampling,
    mask_token_id: int,
    eos_token_ids: Sequence[int],
    generator: torch.Generator | None = None,
    cancel: Any = None,
    record_steps: bool = False,
) -> list[GenerationTrace]:
    """Run the released native diffusion sampler on each prompt.

    Args:
        model: A released ``NemotronLabsDiffusionModel`` in eval mode.
        prompt_embeds: One ``[rows, hidden]`` tensor per example, in the
            embedding dtype and on the model's device. Token-only callers embed
            their IDs with ``model.encoder.embed_tokens``. Examples run one at
            a time, never padded into a batch.
        max_new_tokens: Exact answer-token limit per example; ``0`` returns at
            once without any forward.
        sampling: Native sampler settings.
        mask_token_id: Must equal the model's mask token.
        eos_token_ids: IDs that end an answer; empty disables EOS stops.
        generator: Source of every draw when ``sampling.temperature > 0``
            (required then); unused for greedy decoding. The examples draw from
            it in order, each including its discarded last seed, as successive
            released calls draw from one RNG.
        cancel: ``None``, an object with ``is_set()`` (such as
            ``threading.Event``) or a zero-argument callable. It is checked
            before each example waits for the model lock, again once the lock
            is held (before the prefill), and before every later forward
            except the trailing block extension.
        record_steps: Keep a :class:`DiffusionStep` per refinement forward.

    Returns:
        One :class:`GenerationTrace` per prompt, in order.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument or the model fails validation.
        Exception: Whatever the model raises; flags are restored and the cache
            released first, and no trace is returned.
    """
    if not isinstance(sampling, DiffusionSampling):
        raise TypeError("sampling must be a DiffusionSampling")
    _check_diffusion_model(model, sampling)
    prompts = _check_prompts(model, prompt_embeds)
    limit = _check_budget(max_new_tokens)
    mask_id = _check_mask(model, mask_token_id)
    eos = _check_eos(model, eos_token_ids, mask_id)
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")
    if sampling.temperature > 0 and generator is None:
        raise ValueError("temperature > 0 needs an explicit torch.Generator")
    if not isinstance(record_steps, bool):
        raise TypeError("record_steps must be a bool")
    is_cancelled = _cancel_probe(cancel)
    length = sampling.block_length
    blocks = -(-limit // length)
    _check_capacity(model, prompts, blocks * length)
    if limit == 0:
        return [
            GenerationTrace((), "length", 0, 0, prompt_rows=int(rows.shape[0])) for rows in prompts
        ]
    traces = []
    with torch.no_grad():
        for rows in prompts:
            if is_cancelled():
                traces.append(_cancelled_before_any_forward(rows, "diffusion"))
                continue
            traces.append(
                _diffuse(
                    model,
                    rows,
                    blocks=blocks,
                    limit=limit,
                    sampling=sampling,
                    mask_id=mask_id,
                    eos=eos,
                    generator=generator,
                    is_cancelled=is_cancelled,
                    record=record_steps,
                )
            )
    return traces


def _causal_one(
    model: Any,
    rows: torch.Tensor,
    *,
    limit: int,
    eos: tuple[int, ...],
    mask_id: int,
    is_cancelled: Callable[[], bool],
) -> GenerationTrace:
    device = rows.device
    prompt_rows = int(rows.shape[0])
    eos_set = set(eos)
    tokens: list[int] = []
    nfe = 0
    forwards = 0
    stop: FinishReason = "length"
    error: ErrorCode | None = None
    cache = _new_cache()
    with attention_mode(model, diffusion_lm=False):
        try:
            if is_cancelled():
                # Cancelled while this request waited for the model lock.
                return _cancelled_before_any_forward(rows, "causal_diagnostic")
            positions = torch.arange(prompt_rows, device=device)
            forwards += 1
            hidden = model.encoder(
                inputs_embeds=rows[None],
                position_ids=positions[None],
                cache_position=positions,
                past_key_values=cache,
                use_cache=True,
                use_causal_mask=True,
            ).last_hidden_state
            logits = model.diffusion_head(hidden[:, -1:]).squeeze(1)
            for step in range(limit):
                if not _finite(logits):
                    stop, error = "error", "nonfinite_logits"
                    break
                nfe += 1
                token = int(torch.argmax(logits, dim=-1).item())
                tokens.append(token)
                if token in eos_set or step == limit - 1:
                    break
                if is_cancelled():
                    stop = "cancelled"
                    break
                position = torch.tensor([prompt_rows + step], device=device)
                ids = torch.tensor([[token]], dtype=torch.long, device=device)
                forwards += 1
                hidden = model.encoder(
                    inputs_embeds=model.encoder.embed_tokens(ids),
                    position_ids=position[None],
                    cache_position=position,
                    past_key_values=cache,
                    use_cache=True,
                    use_causal_mask=True,
                ).last_hidden_state
                logits = model.diffusion_head(hidden[:, -1:]).squeeze(1)
        finally:
            _release(cache)
    return _finish(
        tokens,
        limit=limit,
        eos=eos,
        stop=stop,
        error=error,
        nfe=nfe,
        total_forwards=forwards,
        route="causal_diagnostic",
        prompt_rows=prompt_rows,
        mask_id=mask_id,
    )


def causal_generate_diagnostic(
    model: Any,
    prompt_embeds: Sequence[torch.Tensor],
    *,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
    cancel: Any = None,
) -> list[GenerationTrace]:
    """Greedy causal decoding of each prompt: a labelled diagnostic only.

    This adapts the released ``ar_generate`` loop to embedding-row prefill so
    projected prompts can be compared with token prompts. Every trace has
    ``route="causal_diagnostic"`` and must never be counted, reported or
    benchmarked as a diffusion run. Differences from ``ar_generate``: the
    causal flags are set through
    :func:`~src.backends.nemotron_modes.attention_mode` and restored afterwards
    (the released loop leaves every layer causal); the prefill asks for the
    causal mask explicitly (identical under ``sdpa``, which the released call
    relies on); decoding is greedy; the first of several EOS IDs stops and is
    excluded; ``0`` tokens returns at once (the released loop fails on it).
    ``nfe`` counts sampled tokens as released, and ``total_forwards`` counts
    the prefill and every decode forward.

    Raw IDs are kept, as in ``ar_generate``: a decoded mask ID is fed back like
    any token and stays in ``committed_ids``. This is the one exception to the
    mask-free answer contract. Such a trace lists those positions in
    ``mask_positions`` and has ``is_valid_answer`` false, so it must never be
    counted as a completed answer.

    Args:
        model: A released ``NemotronLabsDiffusionModel`` in eval mode.
        prompt_embeds: One ``[rows, hidden]`` tensor per example, as for
            :func:`diffusion_generate`.
        max_new_tokens: Exact answer-token limit per example.
        eos_token_ids: IDs that end an answer; empty disables EOS stops.
        cancel: As for :func:`diffusion_generate`: checked before each example
            waits for the model lock, again once the lock is held (before the
            prefill), and before every decode forward.

    Returns:
        One :class:`GenerationTrace` per prompt, in order.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument or the model fails validation.
        Exception: Whatever the model raises, after the flags are restored.
    """
    _check_eval(model)
    prompts = _check_prompts(model, prompt_embeds)
    limit = _check_budget(max_new_tokens)
    mask_id = int(model.mask_token_id)
    eos = _check_eos(model, eos_token_ids, mask_id)
    is_cancelled = _cancel_probe(cancel)
    _check_capacity(model, prompts, limit)
    route: Route = "causal_diagnostic"
    if limit == 0:
        return [
            GenerationTrace((), "length", 0, 0, route=route, prompt_rows=int(rows.shape[0]))
            for rows in prompts
        ]
    traces = []
    with torch.no_grad():
        for rows in prompts:
            if is_cancelled():
                traces.append(_cancelled_before_any_forward(rows, route))
                continue
            traces.append(
                _causal_one(
                    model, rows, limit=limit, eos=eos, mask_id=mask_id, is_cancelled=is_cancelled
                )
            )
    return traces
