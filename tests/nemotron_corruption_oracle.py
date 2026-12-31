"""Independent oracle of the Nemotron backend's documented corruption rule.

``compile`` draws one batch seed from the caller's generator,
``torch.randint(0, 2**63 - 1, ())``. Each answer then gets its own CPU
generator, seeded from the first eight bytes (big-endian, top bit cleared) of
``sha256("prism.layout.nemotron.corruption.keyed.v1:{seed}:{turn}:{key}")``,
where ``key`` is the example ID and ``turn`` the target turn's index. From it
come one ``t ~ U[0, 1)``, ``p = (1 - eps) * t + eps`` and one uniform per
answer row (answer text and the end-of-turn token); a row is masked when its
uniform is below ``p``.

The rule is written out here from that description, with ``hashlib`` and
``torch`` only, and never calls the backend or ``src.layout``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

LABEL = "prism.layout.nemotron.corruption.keyed.v1"
SEED_BOUND = (1 << 63) - 1


@dataclass(frozen=True)
class AnswerDraw:
    t: torch.Tensor
    p: torch.Tensor
    uniforms: torch.Tensor
    chosen: torch.Tensor


def batch_seed(rng_seed: int) -> tuple[int, torch.Generator]:
    """Return the batch seed ``compile`` draws and the generator after that draw."""
    generator = torch.Generator().manual_seed(rng_seed)
    seed = int(torch.randint(0, SEED_BOUND, (), generator=generator))
    return seed, generator


def answer_seed(seed: int, key: str, turn: int) -> int:
    digest = hashlib.sha256(f"{LABEL}:{seed}:{turn}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & SEED_BOUND


def answer_draw(seed: int, key: str, turn: int, length: int, eps: float) -> AnswerDraw:
    generator = torch.Generator().manual_seed(answer_seed(seed, key, turn))
    t = torch.rand((), generator=generator, dtype=torch.float32)
    p = (1 - eps) * t + eps
    uniforms = torch.rand(length, generator=generator, dtype=torch.float32)
    return AnswerDraw(t, p, uniforms, uniforms < p)


def sequence_mask(answer: list[bool], draw: AnswerDraw) -> torch.Tensor:
    """Scatter an answer's draw over a sequence whose answer rows are ``answer``."""
    mask = torch.zeros(len(answer), dtype=torch.bool)
    index = torch.tensor([i for i, flag in enumerate(answer) if flag], dtype=torch.long)
    assert index.numel() == draw.chosen.numel()
    mask[index] = draw.chosen
    return mask
