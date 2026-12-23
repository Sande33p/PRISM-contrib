"""Greedy U2 block diffusion with an optional continuous observation prefix.

Adapted from InternLM/InternLumina-U2 (Apache-2.0), revision
70f21c1df8fa26e514df26ba31bc061be8d3d018:
generators/text_understanding_generator.py::generate_text_bd and
utils/generation_utils.py::get_num_transfer_tokens (temperature zero, cfg 0,
low-confidence remasking). With no prefix this is the admitted loop of
``src/backends/u2_text_runtime.py`` (lines 214-300) step for step: the same
metadata, mask, quotas, confidence ranking and block commits. A prefix only
prepends observation rows: they read each other, every text row reads them,
and they never read text. No KV cache, guidance, retry or partial commit.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from ..backends.text_contracts import TextRequest
from ..backends.u2_reference import ExecutionControl
from ..backends.u2_text_runtime import _text_attention_mask

NUM_CODEBOOKS = 8


@dataclass(frozen=True)
class SamplerTokens:
    """Token identity the loop needs; the native adapter pins it to U2's IDs."""

    boa: int
    eoa: int
    mask: int
    vocab_size: int
    prompt_vocab_size: int

    def __post_init__(self) -> None:
        values = (self.boa, self.eoa, self.mask, self.vocab_size, self.prompt_vocab_size)
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("sampler token IDs and sizes must be nonnegative integers")
        if len({self.boa, self.eoa, self.mask}) != 3:
            raise ValueError("BOA, EOA and mask IDs must be distinct")
        if max(self.boa, self.eoa, self.mask) >= self.vocab_size or not (
            0 < self.prompt_vocab_size <= self.vocab_size
        ):
            raise ValueError("sampler token IDs must fit the vocabulary")


@dataclass(frozen=True)
class StepInputs:
    """Inputs of one scheduled forward; prefix rows precede all text rows.

    ``text_ids`` holds only text rows (eight identical channels). Metadata
    covers prefix and text rows. Prefix rows are tagged type 1 and clean for
    the source topology only; they are never looked up in an embedding table.
    The step must return logits for exactly ``block_rows`` rows: every noisy
    type-3 row of the current block, revealed or not.
    """

    text_ids: Tensor
    type_ids: Tensor
    is_clean: Tensor
    position_ids: Tensor
    attention_mask: Tensor
    prefix_rows: int
    block_rows: int


StepFunction = Callable[[StepInputs], Tensor]


def transfer_quota(block_rows: int, steps: int, step: int) -> int:
    """Tokens revealed at ``step``; earlier steps take the remainder."""
    return block_rows // steps + int(step < block_rows % steps)


def prefix_attention(text_mask: Tensor, prefix_rows: int) -> Tensor:
    """Extend an additive text mask with observation-only prefix edges."""
    if prefix_rows == 0:
        return text_mask
    text_rows = text_mask.shape[-1]
    size = prefix_rows + text_rows
    allowed = torch.zeros((size, size), dtype=torch.bool, device=text_mask.device)
    allowed[prefix_rows:, prefix_rows:] = text_mask[0, 0] == 0
    allowed[:, :prefix_rows] = True
    mask = torch.zeros((1, 1, size, size), device=text_mask.device, dtype=text_mask.dtype)
    return mask.masked_fill_(~allowed[None, None], torch.finfo(text_mask.dtype).min)


def _logits(
    value: object, rows: int, vocab: int, dtype: torch.dtype, device: torch.device
) -> Tensor:
    if (
        not isinstance(value, Tensor)
        or value.layout != torch.strided
        or value.shape != (rows, vocab)
        or value.dtype != dtype
        or value.device != device
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("invalid current-block model logits")
    return value


def generate_blocks(
    request: TextRequest,
    control: ExecutionControl,
    step: StepFunction,
    *,
    tokens: SamplerTokens,
    prefix_rows: int,
    capacity: int,
    dtype: torch.dtype,
    device: torch.device,
) -> str:
    """Run every scheduled forward through ``control``; commit only whole blocks.

    Admission reserves prefix + prompt + BOA + all requested positions against
    ``capacity`` before any call. Each call's processed positions include the
    prefix rows. Invalid logits fail after their call has been counted.
    """
    if type(prefix_rows) is not int or prefix_rows < 0:
        raise ValueError("prefix_rows must be a nonnegative integer")
    if any(token >= tokens.prompt_vocab_size for token in request.prompt_ids):
        raise ValueError("request does not match the bound tokenizer")
    if {tokens.boa, tokens.eoa, tokens.mask} & set(request.prompt_ids):
        raise ValueError("prompt must precede BOA and contain no answer or mask IDs")
    prompt_length = len(request.prompt_ids)
    if prefix_rows + prompt_length + 1 + request.max_new_tokens > capacity:
        raise ValueError("requested sequence exceeds the admitted context capacity")
    block_size, steps = request.block_size, request.steps_per_block
    decoded: list[int] = []
    with torch.inference_mode():
        for offset in range(0, request.max_new_tokens, block_size):
            control.check_can_continue()
            n = min(block_size, request.max_new_tokens - offset)
            code_start = prompt_length + 1 + offset
            sequence = [*request.prompt_ids, tokens.boa, *decoded, *([tokens.mask] * n)]
            length = len(sequence)
            x = torch.tensor(sequence, dtype=torch.long, device=device)[None, :, None].repeat(
                1, 1, NUM_CODEBOOKS
            )
            types = torch.tensor(
                [1] * (prompt_length + 1) + [3] * (offset + n), dtype=torch.long, device=device
            )
            turns = torch.tensor(
                [0] * prompt_length + [1] * (1 + offset + n), dtype=torch.long, device=device
            )
            blocks = torch.tensor(
                [-1] * prompt_length + [0] + [j // block_size for j in range(offset + n)],
                dtype=torch.long,
                device=device,
            )
            clean = torch.tensor(
                [1] * prompt_length + [0] + [1] * offset + [0] * n,
                dtype=torch.long,
                device=device,
            )
            text_mask = _text_attention_mask(types, turns, clean, blocks, dtype)
            ones = torch.ones(prefix_rows, dtype=torch.long, device=device)
            inputs = StepInputs(
                text_ids=x,
                type_ids=torch.cat([ones, types])[None, :],
                is_clean=torch.cat([ones, clean])[None, :],
                position_ids=torch.arange(prefix_rows + length, dtype=torch.long, device=device)[
                    None, :
                ],
                attention_mask=prefix_attention(text_mask, prefix_rows),
                prefix_rows=prefix_rows,
                block_rows=n,
            )
            for index in range(steps):
                # Exactly one forward per scheduled step, including quota zero.
                result = control.run_model_call(prefix_rows + length, partial(step, inputs))
                logits = _logits(result, n, tokens.vocab_size, dtype, device)
                quota = transfer_quota(n, steps, index)
                if quota == 0:
                    continue
                candidates = logits.argmax(dim=-1)
                probabilities = torch.softmax(logits.to(torch.float64), dim=-1)
                confidence = probabilities.gather(1, candidates[:, None]).squeeze(1)
                current = x[0, code_start:, 0]
                confidence = torch.where(current == tokens.mask, confidence, -torch.inf)
                selected = torch.topk(confidence, k=quota).indices
                # Already revealed tokens are stable, even if later logits differ.
                predictions = torch.where(current == tokens.mask, candidates, current)
                x[0, code_start + selected, :] = predictions[selected, None].expand(
                    -1, NUM_CODEBOOKS
                )
            block: list[int] = x[0, code_start:, 0].tolist()
            if tokens.mask in block:
                raise ValueError("completed block contains unresolved mask IDs")
            if tokens.eoa in block:
                control.commit(block[: block.index(tokens.eoa) + 1])
                return "eoa"
            control.commit(block)
            decoded.extend(block)
    return "length"
