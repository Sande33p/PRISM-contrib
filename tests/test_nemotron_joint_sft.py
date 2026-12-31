"""Tests for the Nemotron joint SFT objective (clean causal CE plus block diffusion).

Oracles never call the code under test. The causal oracle is a plain causal
forward (the released causal branch with SDPA's own ``is_causal``) with CE by
hand. The block oracle runs one isolated computation per answer block, as the
released sampler does: a causal prefill of exactly the clean rows the block may
read, then a bidirectional pass of the block's noisy rows over that read-only
cache. Further checks use the released ``block_diff`` branch, a dense
visibility oracle restated with plain loops from the documented rules (also run
as an eager flex-attention mask through the released layers), and perturbation
and gradient-flow tests with negative controls.
"""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import pytest
import torch
from src.backends import nemotron_joint_sft as jsft
from src.backends.execution import combine_terms
from src.backends.nemotron_modes import attention_mode
from tests.nemotron_tiny import released_code_or_skip, tiny_model

MASK_ID = 100
BLOCK = 4
EPS = 1e-3
TOL = {"rtol": 1e-5, "atol": 1e-6}
TOL64 = {"rtol": 1e-10, "atol": 1e-12}
EXACT = {"rtol": 0.0, "atol": 0.0}


@pytest.fixture(scope="module")
def code():
    """Return the verified released code, or skip with the blocker named."""
    return released_code_or_skip()


@pytest.fixture
def model(code):
    """Return a fresh seeded tiny model."""
    return tiny_model(code, seed=0)


@dataclasses.dataclass
class Case:
    """One layout with the test's own copy of every value the oracles read."""

    embeds: torch.Tensor
    targets: torch.Tensor
    start: int
    end: int
    positions: torch.Tensor
    masked: torch.Tensor
    t: float
    explicit_positions: bool

    def sequence(self, embeds: torch.Tensor | None = None) -> jsft.JointSftSequence:
        answer = torch.zeros(self.targets.shape[0], dtype=torch.bool)
        answer[self.start : self.end] = True
        return jsft.JointSftSequence(
            clean_embeds=self.embeds if embeds is None else embeds,
            target_ids=self.targets,
            answer=answer,
            positions=self.positions if self.explicit_positions else None,
        )

    def record(self, masked: torch.Tensor | None = None) -> jsft.BlockCorruption:
        return jsft.BlockCorruption(t=self.t, masked=self.masked if masked is None else masked)


def make_case(
    model, *, length, start, end, masked_rows, t, observations=(), positions=None, seed=0
):
    """Build token rows, with random projected rows (target -100) at ``observations``."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 90, (length,), generator=generator)
    with torch.no_grad():
        embeds = model.encoder.embed_tokens(ids).clone()
        for row in observations:
            embeds[row] = torch.randn(embeds.shape[1], generator=generator)
    targets = ids.clone()
    targets[list(observations)] = -100
    masked = torch.zeros(length, dtype=torch.bool)
    masked[list(masked_rows)] = True
    explicit = positions is not None
    positions = positions if explicit else torch.arange(length)
    return Case(embeds.requires_grad_(True), targets, start, end, positions, masked, t, explicit)


def main_case(model, seed=0):
    """Observation rows 2 and 4, answer 5..14 (blocks 4, 4, 2), trailing row 15.

    Positions cross 64 and 128, so the Llama-4 query scale varies by row.
    """
    return make_case(
        model,
        length=16,
        start=5,
        end=15,
        masked_rows=(5, 6, 8, 9, 11, 13),
        t=0.6,
        observations=(2, 4),
        positions=40 + 7 * torch.arange(16),
        seed=seed,
    )


def short_case(model, seed=1):
    """An answer shorter than one block, ending the sequence, unit positions."""
    return make_case(model, length=7, start=4, end=7, masked_rows=(4, 6), t=0.3, seed=seed)


def aligned_case(model, seed=2):
    """Prompt of one full block, answer 4..13 (blocks 4, 4, 2), tokens only."""
    return make_case(
        model, length=14, start=4, end=14, masked_rows=(4, 5, 7, 9, 10, 11, 13), t=0.45, seed=seed
    )


CASES = {"main": main_case, "short": short_case, "aligned": aligned_case}


def ce(logits_row: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross entropy of one row, by hand."""
    return -torch.log_softmax(logits_row.float(), dim=-1)[target]


def causal_oracle(model, case: Case):
    """Plain causal forward over every clean row, then shifted CE by hand."""
    with attention_mode(model, diffusion_lm=False):
        hidden = model.encoder(
            inputs_embeds=case.embeds[None],
            position_ids=case.positions[None],
            cache_position=case.positions,
            use_cache=False,
        ).last_hidden_state[0]
    logits = model.diffusion_head(hidden)
    losses = [ce(logits[row - 1], case.targets[row]) for row in range(case.start, case.end)]
    return torch.stack(losses).sum(), len(losses)


def block_oracle(model, case: Case, block: int = BLOCK):
    """One isolated prefill plus bidirectional block pass per answer block."""
    from transformers.cache_utils import DynamicCache

    probability = (1 - EPS) * torch.tensor(case.t, dtype=torch.float32) + EPS
    mask_row = model.encoder.embed_tokens.weight[MASK_ID]
    losses, logits_by_row = [], {}
    for first in range(case.start, case.end, block):
        last = min(first + block, case.end)
        cache = DynamicCache()
        with attention_mode(model, diffusion_lm=False):
            model.encoder(
                inputs_embeds=case.embeds[None, :first],
                position_ids=case.positions[None, :first],
                cache_position=case.positions[:first],
                past_key_values=cache,
                use_cache=True,
            )
        rows = list(range(first, last))
        noisy = torch.stack([mask_row if case.masked[row] else case.embeds[row] for row in rows])
        with attention_mode(model, diffusion_lm=True):
            hidden = model.encoder(
                inputs_embeds=noisy[None],
                position_ids=case.positions[None, first:last],
                cache_position=case.positions[first:last],
                past_key_values=cache,
                use_cache=False,
            ).last_hidden_state[0]
        logits = model.diffusion_head(hidden)
        for offset, row in enumerate(rows):
            logits_by_row[row] = logits[offset]
            if case.masked[row]:
                losses.append(ce(logits[offset], case.targets[row]) / probability)
    total = torch.stack(losses).sum() if losses else case.embeds.sum() * 0.0
    return total, len(losses), logits_by_row


def run_terms(model, cases, **kwargs):
    """Run the objective on recorded corruption."""
    return jsft.joint_sft_terms(
        model,
        [case.sequence() for case in cases],
        block_length=kwargs.pop("block_length", BLOCK),
        mask_token_id=MASK_ID,
        corruption=[case.record() for case in cases],
        **kwargs,
    )


def grad_of(value: torch.Tensor, leaf: torch.Tensor) -> torch.Tensor:
    """Return d value / d leaf, keeping the graph for later calls."""
    return torch.autograd.grad(value, leaf, retain_graph=True)[0]


@pytest.mark.parametrize("name", sorted(CASES))
def test_terms_match_independent_oracles(model, name):
    case = CASES[name](model)
    causal, diffusion = run_terms(model, [case])
    causal_sum, causal_count = causal_oracle(model, case)
    diffusion_sum, diffusion_count, _ = block_oracle(model, case)
    masked_rows = case.masked.nonzero().flatten().tolist()

    assert (causal.name, causal.coefficient) == ("nemotron_causal_ce", 1.0)
    assert (diffusion.name, diffusion.coefficient) == ("nemotron_block_diffusion", 0.3)
    assert causal.rows.tolist() == [[0, row] for row in range(case.start, case.end)]
    assert diffusion.rows.tolist() == [[0, row] for row in masked_rows]
    assert causal.effective_weight.item() == causal_count == case.end - case.start
    assert diffusion.effective_weight.item() == diffusion_count == len(masked_rows)
    assert not causal.effective_weight.requires_grad
    assert not diffusion.effective_weight.requires_grad
    torch.testing.assert_close(causal.loss_sum, causal_sum, **TOL)
    torch.testing.assert_close(diffusion.loss_sum, diffusion_sum, **TOL)

    expected_causal = causal_sum / causal_count
    expected_diffusion = 0.3 * diffusion_sum / diffusion_count
    torch.testing.assert_close(causal.value(), expected_causal, **TOL)
    torch.testing.assert_close(diffusion.value(), expected_diffusion, **TOL)
    combined = combine_terms([causal, diffusion])
    torch.testing.assert_close(combined, expected_causal + expected_diffusion, **TOL)

    # Each component alone (causal only, pure diffusion) and the combination.
    pairs = [
        (causal.value(), expected_causal),
        (diffusion.value(), expected_diffusion),
        (combined, expected_causal + expected_diffusion),
    ]
    for got, want in pairs:
        torch.testing.assert_close(grad_of(got, case.embeds), grad_of(want, case.embeds), **TOL)


def test_unequal_corruption_probabilities_pool_rows_across_sequences(model):
    first = main_case(model, seed=3)
    second = dataclasses.replace(
        short_case(model, seed=4), t=0.95, masked=torch.tensor([0, 0, 0, 0, 1, 1, 1]).bool()
    )
    first.t = 0.05
    causal, diffusion = run_terms(model, [first, second], diffusion_coefficient=0.7)
    parts = [block_oracle(model, case) for case in (first, second)]
    sums = [part[0] for part in parts]
    counts = [part[1] for part in parts]
    torch.testing.assert_close(diffusion.loss_sum, sums[0] + sums[1], **TOL)
    assert diffusion.effective_weight.item() == counts[0] + counts[1] == 9
    pooled = 0.7 * (sums[0] + sums[1]) / (counts[0] + counts[1])
    torch.testing.assert_close(diffusion.value(), pooled, **TOL)
    # The pooled reduction is not a mean of per-sequence means.
    per_sequence = 0.7 * (sums[0] / counts[0] + sums[1] / counts[1]) / 2
    assert abs(pooled.item() - per_sequence.item()) > 1e-2
    assert diffusion.rows[:, 0].tolist() == [0] * 6 + [1] * 3
    causal_parts = [causal_oracle(model, case) for case in (first, second)]
    torch.testing.assert_close(causal.loss_sum, causal_parts[0][0] + causal_parts[1][0], **TOL)
    assert causal.effective_weight.item() == 10 + 3
    for case in (first, second):
        want = grad_of(pooled, case.embeds)
        torch.testing.assert_close(grad_of(diffusion.value(), case.embeds), want, **TOL)


# Main case, noisy block 1 = answer rows 9..12 = noisy indices 4..7; rows 9 and 11 corrupted.
BLOCK_ONE = slice(4, 8)
HIDDEN_FROM_BLOCK_ONE = {
    "its own corrupted rows' clean counterparts": (9, 11),
    "a later block": (13, 14),
    "later evidence": (15,),
}
VISIBLE_TO_BLOCK_ONE = {
    "an observation row": (2,),
    "a prompt token": (0,),
    "an earlier clean block": (5, 6, 7, 8),
    "its own uncorrupted row": (10,),
}


def noisy_logits(model, case, embeds=None, masked=None):
    """Return the noisy answer logits and states of one combined forward."""
    states = jsft.joint_sft_states(
        model,
        case.sequence(embeds),
        case.record(masked),
        block_length=BLOCK,
        mask_token_id=MASK_ID,
    )
    return model.diffusion_head(states.noisy_hidden), states


def perturbed(case, rows, seed=11):
    """Return detached clean rows with ``rows`` replaced by fresh random rows."""
    embeds = case.embeds.detach().clone()
    replacement = torch.randn(
        len(rows), embeds.shape[1], generator=torch.Generator().manual_seed(seed)
    )
    embeds[list(rows)] = replacement
    return embeds


def block_one_change(model, case, rows) -> float:
    """Return how far block 1's noisy logits move when ``rows`` change."""
    base, _ = noisy_logits(model, case)
    moved, _ = noisy_logits(model, case, embeds=perturbed(case, rows))
    return (moved[BLOCK_ONE] - base[BLOCK_ONE]).abs().max().item()


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_noisy_block_reads_only_permitted_rows(model, implementation):
    model.encoder.config._attn_implementation = implementation
    case = main_case(model)
    # Masked attention gives exact zero weights, so hidden rows leave no trace at all.
    for label, rows in HIDDEN_FROM_BLOCK_ONE.items():
        assert block_one_change(model, case, rows) == 0.0, label
    for label, rows in VISIBLE_TO_BLOCK_ONE.items():
        assert block_one_change(model, case, rows) > 1e-3, label


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_clean_stream_never_reads_the_noisy_stream(model, implementation):
    model.encoder.config._attn_implementation = implementation
    case = main_case(model)
    every_answer_row = case.masked.clone()
    every_answer_row[case.start : case.end] = True
    _, base = noisy_logits(model, case)
    _, other = noisy_logits(model, case, masked=every_answer_row)
    torch.testing.assert_close(other.clean_hidden, base.clean_hidden, **EXACT)
    causal, _ = run_terms(model, [case])
    weight = model.encoder.embed_tokens.weight
    assert torch.autograd.grad(causal.loss_sum, weight)[0].abs().max().item() == 0.0


def test_eager_and_sdpa_give_the_same_terms(model):
    case = main_case(model)
    sdpa = [term.loss_sum for term in run_terms(model, [case])]
    model.encoder.config._attn_implementation = "eager"
    eager = [term.loss_sum for term in run_terms(model, [case])]
    for got, want in zip(eager, sdpa, strict=True):
        torch.testing.assert_close(got, want, **TOL)
        torch.testing.assert_close(grad_of(got, case.embeds), grad_of(want, case.embeds), **TOL)


def test_gradient_flow_follows_visibility(model):
    case = main_case(model)
    logits, states = noisy_logits(model, case)
    weights = torch.randn(logits[BLOCK_ONE].shape, generator=torch.Generator().manual_seed(5))
    grad = grad_of((logits[BLOCK_ONE] * weights).sum(), case.embeds)
    assert grad[[9, 11, 13, 14, 15]].abs().max().item() == 0.0
    assert bool((grad[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12]].abs().amax(dim=1) > 0).all())
    mask_grad = grad_of((logits[BLOCK_ONE] * weights).sum(), model.encoder.embed_tokens.weight)
    assert mask_grad[MASK_ID].abs().max().item() > 0
    assert mask_grad[torch.arange(mask_grad.shape[0]) != MASK_ID].abs().max().item() == 0.0
    # The clean prediction of target row 9 reads clean rows 0..8 only.
    causal_row = model.diffusion_head(states.clean_hidden[8])
    grad = grad_of((causal_row * weights[0]).sum(), case.embeds)
    assert grad[9:].abs().max().item() == 0.0
    assert bool((grad[:9].abs().amax(dim=1) > 0).all())


ORIGINAL_VISIBILITY = jsft.joint_visibility


def leaky_visibility(*, answer_start, answer_end, block_length, device=None):
    """Negative control: a noisy block may also read its own clean rows."""
    visible = ORIGINAL_VISIBILITY(
        answer_start=answer_start, answer_end=answer_end, block_length=block_length, device=device
    )
    for offset in range(answer_end - answer_start):
        first = answer_start + (offset // block_length) * block_length
        visible[answer_end + offset, first : min(first + block_length, answer_end)] = True
    return visible


def test_negative_control_leaky_mask_is_caught(model, monkeypatch):
    monkeypatch.setattr(jsft, "joint_visibility", leaky_visibility)
    case = main_case(model)
    assert block_one_change(model, case, (9, 11)) > 1e-3
    assert block_one_change(model, case, (13, 14)) == 0.0


def test_negative_control_bidirectional_branch_drops_the_mask(model, monkeypatch):
    released_mode = jsft.attention_mode
    monkeypatch.setattr(
        jsft, "attention_mode", lambda m, *, diffusion_lm: released_mode(m, diffusion_lm=True)
    )
    case = main_case(model)
    assert block_one_change(model, case, (9, 11)) > 1e-3
    assert block_one_change(model, case, (13, 14)) > 1e-3


def test_negative_control_mask_needs_use_causal_mask(model, monkeypatch):
    forward = model.encoder.forward

    def without_flag(*args, **kwargs):
        kwargs.pop("use_causal_mask")
        return forward(*args, **kwargs)

    monkeypatch.setattr(model.encoder, "forward", without_flag)
    assert block_one_change(model, main_case(model), (9, 11)) > 1e-3


def test_gradient_checkpointing_needs_the_causal_mode_across_backward(model, monkeypatch):
    case = main_case(model)
    value = combine_terms(run_terms(model, [case]))
    want = grad_of(value, case.embeds)
    model.gradient_checkpointing_enable()
    model.train()
    with pytest.raises(ValueError, match="hold attention_mode"):
        run_terms(model, [case])
    with attention_mode(model, diffusion_lm=False):
        got_value = combine_terms(run_terms(model, [case]))
        got = grad_of(got_value, case.embeds)
    torch.testing.assert_close(got_value, value, **TOL)
    torch.testing.assert_close(got, want, **TOL)
    # Why the guard exists: backward outside the mode recomputes in the diffusion branch.
    monkeypatch.setattr(jsft, "current_modes", lambda m: (False,))
    outside = combine_terms(run_terms(model, [case]))
    with pytest.raises(torch.utils.checkpoint.CheckpointError):
        torch.autograd.grad(outside, case.embeds)


def documented_visibility(start: int, end: int, block: int) -> torch.Tensor:
    """Return the visibility the documented rules give over ``[clean | noisy answer]``.

    Rule source: the "Visibility" list in the ``nemotron_joint_sft`` module
    docstring and the spec's PR 13 joint SFT item. This oracle is an independent
    restatement of those rules, decided one (query, key) pair at a time; it is
    not derived from the released mask helper or from ``joint_visibility``.
    """
    answer_rows = end - start
    total = end + answer_rows

    def part_of(row: int) -> tuple[str, int]:
        """Return a layout row's stream and its row number within that stream."""
        if row < end:
            return "clean", row  # the sequence row itself
        return "noisy", row - end  # the 0-based answer row

    visible = torch.zeros(total, total, dtype=torch.bool)
    for query in range(total):
        query_part, query_at = part_of(query)
        for key in range(total):
            key_part, key_at = part_of(key)
            if query_part == "clean" and key_part == "clean":
                # A clean row sees the clean rows at or before it ...
                allowed = key_at <= query_at
            elif query_part == "clean":
                # ... and never a noisy row.
                allowed = False
            elif key_part == "clean":
                # Noisy answer row j is in block j // block, which begins at sequence
                # row start + (j // block) * block. It sees the clean rows before that
                # row (prompt, observations, earlier clean answer blocks), so never its
                # own clean counterpart or anything after it.
                allowed = key_at < start + (query_at // block) * block
            else:
                # Among noisy rows it sees only the rows of its own block.
                allowed = key_at // block == query_at // block
            visible[query, key] = allowed
    return visible


def lookup_rule(table: torch.Tensor):
    """Return a flex-attention ``mask_mod`` that reads a dense visibility table."""

    def mask_mod(batch, head, q_idx, kv_idx):
        return table[q_idx, kv_idx]

    return mask_mod


def check_visibility(start: int, end: int, block: int) -> None:
    """Compare ``joint_visibility`` with the documented-rule oracle on one layout."""
    got = jsft.joint_visibility(answer_start=start, answer_end=end, block_length=block)
    assert torch.equal(got, documented_visibility(start, end, block))
    # Two documented consequences, checked directly: every row sees itself, and
    # no noisy row sees its own clean counterpart.
    assert bool(got.diagonal().all())
    assert not any(bool(got[end + j, start + j]) for j in range(end - start))


VISIBILITY_LAYOUTS = [(5, 15, 4), (4, 7, 4), (1, 2, 4), (3, 12, 3)]


@pytest.mark.parametrize(("start", "end", "block"), VISIBILITY_LAYOUTS)
def test_visibility_matches_documented_rules(start, end, block):
    check_visibility(start, end, block)


def reads_block_start(*, answer_start, answer_end, block_length, device=None):
    """Mutant: ``<=`` for ``<``, so a noisy row also reads the clean row its block starts at."""
    visible = ORIGINAL_VISIBILITY(
        answer_start=answer_start, answer_end=answer_end, block_length=block_length, device=device
    )
    for j in range(answer_end - answer_start):
        visible[answer_end + j, answer_start + j - j % block_length] = True
    return visible


def reads_next_block_start(*, answer_start, answer_end, block_length, device=None):
    """Mutant: a noisy block also reads the first noisy row of the next block."""
    visible = ORIGINAL_VISIBILITY(
        answer_start=answer_start, answer_end=answer_end, block_length=block_length, device=device
    )
    answer_rows = answer_end - answer_start
    for j in range(answer_rows):
        following = j - j % block_length + block_length
        if following < answer_rows:
            visible[answer_end + j, answer_end + following] = True
    return visible


def blocks_one_row_longer(*, answer_start, answer_end, block_length, device=None):
    """Mutant: an off-by-one block length moves every later block boundary."""
    return ORIGINAL_VISIBILITY(
        answer_start=answer_start,
        answer_end=answer_end,
        block_length=block_length + 1,
        device=device,
    )


VISIBILITY_MUTANTS = {
    "noisy row reads its block's first clean row": reads_block_start,
    "noisy block reads the next block's first noisy row": reads_next_block_start,
    "block length one row too long": blocks_one_row_longer,
}


@pytest.mark.parametrize("label", sorted(VISIBILITY_MUTANTS))
@pytest.mark.parametrize(("start", "end", "block"), [(5, 15, 4), (3, 12, 3)])
def test_visibility_oracle_rejects_off_by_one_mutants(monkeypatch, label, start, end, block):
    monkeypatch.setattr(jsft, "joint_visibility", VISIBILITY_MUTANTS[label])
    with pytest.raises(AssertionError):
        check_visibility(start, end, block)


def test_states_match_eager_flex_attention_through_released_layers(model, monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention
    from transformers import AttentionInterface

    case = main_case(model)
    start, end = case.start, case.end
    total = 2 * end - start
    table = documented_visibility(start, end, BLOCK)
    rule = lookup_rule(table)
    assert torch.equal(create_mask(rule, None, None, total, total, "cpu")[0, 0], table)
    block_mask = create_block_mask(rule, None, None, total, total, device="cpu")

    def flex(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        output = flex_attention(
            query, key, value, block_mask=block_mask, scale=scaling, enable_gqa=True
        )
        return output.transpose(1, 2).contiguous(), None

    monkeypatch.setitem(AttentionInterface._global_mapping, "prism_test_flex", flex)
    mask_row = model.encoder.embed_tokens.weight[MASK_ID]
    noisy = torch.where(case.masked[start:end, None], mask_row, case.embeds[start:end])
    embeds = torch.cat([case.embeds[:end], noisy])
    positions = torch.cat([case.positions[:end], case.positions[start:end]])
    model.encoder.config._attn_implementation = "prism_test_flex"
    with attention_mode(model, diffusion_lm=False):
        hidden = model.encoder(
            inputs_embeds=embeds[None],
            position_ids=positions[None],
            cache_position=positions,
            use_cache=False,
        ).last_hidden_state[0]
    model.encoder.config._attn_implementation = "sdpa"
    _, states = noisy_logits(model, case)
    torch.testing.assert_close(states.clean_hidden, hidden[:end], **TOL)
    torch.testing.assert_close(states.noisy_hidden, hidden[end:], **TOL)


def eager_released_block_diff(code, monkeypatch):
    """Run the released block_diff attention eagerly on the CPU (no compile, no CUDA)."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    monkeypatch.setattr(
        torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit
    )
    cpu_masks = functools.partial(create_block_mask, device="cpu")
    monkeypatch.setattr(code.modeling, "create_block_mask", cpu_masks)
    monkeypatch.setattr(
        code.modeling,
        "fused_flex_attention",
        lambda q, k, v, block_mask=None: flex_attention(q, k, v, block_mask=block_mask),
    )


def block_diff_pair(code, monkeypatch, dtype):
    """Run the code under test and the released ``block_diff`` branch on one shared layout.

    The answer starts on a block boundary, every row is a token, and
    ``2 * length <= 64``, so the released query-scale positions stay at scale 1.
    """
    eager_released_block_diff(code, monkeypatch)
    model = tiny_model(code, seed=0).to(dtype)
    released = tiny_model(code, seed=0, dlm_paradigm="block_diff").to(dtype)
    released.load_state_dict(model.state_dict())
    case = aligned_case(model)
    ids, length = case.targets, case.targets.shape[0]
    answer = torch.zeros(length, dtype=torch.bool)
    answer[case.start : case.end] = True
    probability = (1 - EPS) * torch.tensor(case.t, dtype=torch.float32) + EPS
    output = released(
        input_ids=ids[None],
        labels=torch.where(answer, ids, -100)[None],
        masked_indices=case.masked[None].clone(),
        p_mask=probability.expand(1, length).clone(),
    )
    sequence = case.sequence(embeds=model.encoder.embed_tokens(ids))
    record = case.record()
    causal, diffusion = jsft.joint_sft_terms(
        model, [sequence], block_length=BLOCK, mask_token_id=MASK_ID, corruption=[record]
    )
    return SimpleNamespace(
        model=model,
        released=released,
        case=case,
        length=length,
        output=output,
        sequence=sequence,
        record=record,
        causal=causal,
        diffusion=diffusion,
    )


def block_diff_gradients(pair):
    """Return ``(name, ours, released)`` for the gradient of every parameter."""
    names = [name for name, _ in pair.model.named_parameters()]
    assert [name for name, _ in pair.released.named_parameters()] == names
    released_sum, _ = pair.output.loss
    ours = torch.autograd.grad(
        pair.causal.loss_sum + pair.diffusion.loss_sum, list(pair.model.parameters())
    )
    theirs = torch.autograd.grad(released_sum, list(pair.released.parameters()))
    return list(zip(names, ours, theirs, strict=True))


def strict_bound_report(pairs, *, rtol, atol):
    """Compare ``(name, candidate, reference)`` tensors with ``atol + rtol * |reference|``.

    Returns what a supplemental (non-gating) comparison reports: the verdict,
    the mismatch count, the count of non-finite residuals, the largest
    residual with the reference and candidate at that entry, and the entry
    furthest over (or nearest to) its bound. A non-finite residual is never
    within its bound, so once one occurs, both maxima name the first one (in
    pair order, then flat index) instead of any finite entry.
    """
    mismatches = elements = non_finite = 0
    worst = {}
    for name, got, want in pairs:
        got, want = got.detach().double(), want.detach().double()
        residual = (got - want).abs()
        bound = atol + rtol * want.abs()
        ratio = residual / bound
        # A NaN or infinite residual is never within its bound.
        bad = ~torch.isfinite(residual)
        mismatches += int((bad | (residual > bound)).sum())
        elements += residual.numel()
        first_bad = non_finite == 0 and bool(bad.any())
        non_finite += int(bad.sum())
        for key, values in (("max_residual", residual), ("max_residual_over_bound", ratio)):
            if first_bad:  # outranks every finite entry, before or after it
                index = int(bad.flatten().nonzero()[0])
            elif non_finite:  # an earlier non-finite entry stays named
                continue
            else:
                index = int(values.argmax())
            value = float(values.flatten()[index])
            if first_bad or key not in worst or value > worst[key][key]:
                where = torch.unravel_index(torch.tensor(index), values.shape)
                worst[key] = {
                    key: value,
                    "at": f"{name}[{', '.join(str(int(i)) for i in where)}]",
                    "residual": float(residual.flatten()[index]),
                    "reference": float(want.flatten()[index]),
                    "candidate": float(got.flatten()[index]),
                }
    return {
        "bound": f"rtol={rtol:g}, atol={atol:g}",
        "verdict": "PASS" if mismatches == 0 else "FAIL",
        "mismatches": mismatches,
        "non_finite": non_finite,
        "elements": elements,
        **worst,
    }


def test_the_strict_bound_report_fails_on_non_finite_values():
    inf, nan = float("inf"), float("nan")
    finite = torch.tensor([1.0, 2.0])
    assert strict_bound_report([("x", finite, finite.clone())], **TOL)["verdict"] == "PASS"
    for got, want, mismatches in (
        ([nan, 2.0], [1.0, 2.0], 1),
        ([inf, 2.0], [1.0, 2.0], 1),
        ([1.0, 2.0], [1.0, inf], 1),
        ([inf, -inf], [inf, -inf], 2),
        ([nan, nan], [nan, nan], 2),
    ):
        report = strict_bound_report([("x", torch.tensor(got), torch.tensor(want))], **TOL)
        assert (report["verdict"], report["mismatches"]) == ("FAIL", mismatches), (got, want)


@pytest.mark.parametrize(
    "pairs, at, entry, counts",
    [
        pytest.param(
            [("finite", [1.0], [1.0]), ("nan", [torch.nan], [1.0])],
            "nan[0]",
            (torch.nan, torch.nan, torch.nan, 1.0),
            (1, 1, 2),
            id="finite-then-nan",
        ),
        pytest.param(
            [("nan", [torch.nan], [1.0]), ("finite", [1.0, 9.0], [1.0, 2.0])],
            "nan[0]",
            (torch.nan, torch.nan, torch.nan, 1.0),
            (2, 1, 3),
            id="nan-then-finite",
        ),
        pytest.param(
            [("finite", [5.0], [1.0]), ("plus", [2.0, torch.inf], [2.0, 3.0])],
            "plus[1]",
            (torch.inf, torch.inf, torch.inf, 3.0),
            (2, 1, 3),
            id="plus-inf",
        ),
        pytest.param(
            [
                ("finite", [[1.0, 1.0]], [[1.0, 3.0]]),
                ("minus", [[0.0, 0.0], [-torch.inf, 0.0]], [[0.0, 0.0], [0.0, 0.0]]),
            ],
            "minus[1, 0]",
            (torch.inf, torch.inf, -torch.inf, 0.0),
            (2, 1, 6),
            id="minus-inf",
        ),
        pytest.param(
            [("finite", [3.0], [1.0]), ("reference", [1.0], [torch.inf])],
            "reference[0]",
            (torch.inf, torch.nan, 1.0, torch.inf),  # an infinite bound: inf / inf
            (2, 1, 2),
            id="infinite-reference",
        ),
        pytest.param(
            [
                ("finite", [4.0], [1.0]),
                ("first", [torch.nan], [0.0]),
                ("second", [torch.inf], [0.0]),
            ],
            "first[0]",
            (torch.nan, torch.nan, torch.nan, 0.0),
            (3, 2, 3),
            id="first-of-two",
        ),
    ],
)
def test_the_strict_bound_report_names_the_first_non_finite_entry(pairs, at, entry, counts):
    # Worked out by hand from the inputs: ``entry`` is (residual, residual over
    # bound, candidate, reference) at ``at``, and ``counts`` is (mismatches,
    # non-finite residuals, elements). Both maxima must name that entry, never a
    # finite one, whichever order the pairs come in.
    report = strict_bound_report(
        [(name, torch.tensor(got), torch.tensor(want)) for name, got, want in pairs], **TOL
    )
    assert report["verdict"] == "FAIL"
    assert (report["mismatches"], report["non_finite"], report["elements"]) == counts
    residual, ratio, candidate, reference = entry
    for key, maximum in (("max_residual", residual), ("max_residual_over_bound", ratio)):
        worst = report[key]
        assert worst["at"] == at, key
        torch.testing.assert_close(
            torch.tensor(
                [worst[key], worst["residual"], worst["candidate"], worst["reference"]],
                dtype=torch.float64,
            ),
            torch.tensor([maximum, residual, candidate, reference], dtype=torch.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            msg=lambda text, key=key: f"{key}: {text}",
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_numerators_match_released_block_diff_branch_on_shared_layout(code, monkeypatch, dtype):
    """Losses and logits; the parameter gradients are checked by the two tests below.

    The gating gradient check is
    ``test_parameter_gradients_match_released_block_diff_branch_in_fp64``;
    ``test_fp32_parameter_gradients_against_released_block_diff_supplemental``
    is a non-gating diagnostic.
    """
    pair = block_diff_pair(code, monkeypatch, dtype)
    model, released, case, output = pair.model, pair.released, pair.case, pair.output
    causal, diffusion, length = pair.causal, pair.diffusion, pair.length
    sequence, record = pair.sequence, pair.record
    tol = TOL if dtype == torch.float32 else TOL64
    released_sum, released_count = output.loss
    torch.testing.assert_close(causal.loss_sum + diffusion.loss_sum, released_sum, **tol)
    # The released attribute divides a Python float by an integer tensor: always float32.
    torch.testing.assert_close(diffusion.loss_sum.item(), released.loss_diffusion.item() * 7, **TOL)
    torch.testing.assert_close(causal.loss_sum.item(), released.loss_ar * length, **tol)
    # Same numerators, different normalization: the released pair pools one count.
    assert int(released_count) == 7 + length
    assert (causal.effective_weight.item(), diffusion.effective_weight.item()) == (10, 7)
    states = jsft.joint_sft_states(
        model, sequence, record, block_length=BLOCK, mask_token_id=MASK_ID
    )
    noisy = model.diffusion_head(states.noisy_hidden)
    torch.testing.assert_close(noisy, output.logits[0, case.start : case.end], **tol)
    clean = model.diffusion_head(states.clean_hidden[case.start - 1 : case.end - 1])
    torch.testing.assert_close(clean, output.causal_logits[case.start - 1 : case.end - 1], **tol)


def test_parameter_gradients_match_released_block_diff_branch_in_fp64(code, monkeypatch):
    """GATING gradient check: every parameter gradient, in FP64, within ``TOL64``.

    ``TOL64`` (rtol=1e-10, atol=1e-12) is tighter than the P0.1 bounds
    (rtol=1e-5, atol=1e-6). FP64 removes the float32 rounding of flex versus
    SDPA summation order (measured FP64 gap: 2.7e-15 at most), so any real
    difference in the objective's gradients fails here.
    """
    pair = block_diff_pair(code, monkeypatch, torch.float64)
    for name, got, want in block_diff_gradients(pair):
        torch.testing.assert_close(
            got, want, **TOL64, msg=lambda text, name=name: f"{name}: {text}"
        )


# A drift guard for the supplemental FP32 diagnostic below; not a P0.1 bound.
FP32_GRADIENT_ENVELOPE = {"rtol": 1e-5, "atol": 1e-5}


def test_fp32_parameter_gradients_against_released_block_diff_supplemental(
    code, monkeypatch, record_property
):
    """SUPPLEMENTAL, NON-GATING: FP32 parameter gradients against the released branch.

    Not P0.1 evidence: the gating gradient check is
    ``test_parameter_gradients_match_released_block_diff_branch_in_fp64``.
    In FP32, flex versus SDPA summation order moves gradients by rounding.
    Measured: 1 of 78,144 entries is over the strict P0.1 bound, an
    ``encoder.embed_tokens.weight`` entry of row 100 with residual 1.19e-6
    against a bound of 1.11e-6 (reference 0.0112). The largest residual,
    3.3e-6, is where the reference is -7.2, inside its bound. The test records
    that strict-bound report (verdict, mismatch count, largest residual with
    the reference there) as the ``supplemental_fp32_gradients`` property and
    prints it (see it with ``-rP`` or ``--junitxml``). It asserts only the
    drift envelope ``FP32_GRADIENT_ENVELOPE``, so a gross FP32-only regression
    still fails.
    """
    gradients = block_diff_gradients(block_diff_pair(code, monkeypatch, torch.float32))
    report = strict_bound_report(gradients, **TOL)
    record_property("supplemental_fp32_gradients", report)
    print(f"SUPPLEMENTAL (non-gating) FP32 gradients vs released block_diff: {report}")
    for name, got, want in gradients:
        torch.testing.assert_close(
            got, want, **FP32_GRADIENT_ENVELOPE, msg=lambda text, name=name: f"{name}: {text}"
        )


def released_rule(code, monkeypatch, total: int) -> torch.Tensor:
    """Return the released block_diff mask for ``total`` rows, as dense bools."""
    from torch.nn.attention.flex_attention import create_mask

    monkeypatch.setattr(
        code.modeling,
        "create_block_mask",
        lambda mask_mod, B, H, Q_LEN, KV_LEN: create_mask(mask_mod, B, H, Q_LEN, KV_LEN, "cpu"),
    )
    attention = code.modeling.NemotronLabsDiffusionFlexAttention
    return attention.compute_block_mask(None, mode="block_diff", q_len=total, block_size=BLOCK)[
        0, 0
    ]


def test_released_rule_differs_off_the_shared_layout(code, monkeypatch):
    # Shared layout [noisy n | clean n]: PRISM's rows map onto the released rule exactly.
    n = 14
    released = released_rule(code, monkeypatch, 2 * n)
    for start in (4, 5):
        order = list(range(n, 2 * n)) + list(range(start, n))
        visible = jsft.joint_visibility(answer_start=start, answer_end=n, block_length=BLOCK)
        if start % BLOCK == 0:
            assert torch.equal(released[order][:, order], visible)
        else:
            # Absolute blocks: the first answer row (5) cannot read prompt row 4.
            assert not torch.equal(released[order][:, order], visible)
            assert not bool(released[5, n + 4]) and bool(visible[n, 4])
    # PRISM's compact layout has unequal halves; split at q_len // 2, the released
    # rule lets clean rows read noisy answer rows.
    answer_rows, clean_rows = 6, 10
    released = released_rule(code, monkeypatch, answer_rows + clean_rows)
    assert bool(released[answer_rows:, :answer_rows].any())


def plain_sequences():
    """Model-free sequences for sampling and validation tests."""
    generator = torch.Generator().manual_seed(3)
    found = []
    for length, start, end in ((9, 2, 8), (5, 4, 5), (12, 1, 12)):
        answer = torch.zeros(length, dtype=torch.bool)
        answer[start:end] = True
        found.append(
            jsft.JointSftSequence(
                clean_embeds=torch.randn(length, 8, generator=generator),
                target_ids=torch.randint(0, 50, (length,), generator=generator),
                answer=answer,
            )
        )
    return found


@pytest.mark.parametrize("eps", [1e-3, 0.25])
def test_sample_corruption_follows_the_documented_draw_order(eps):
    sequences = plain_sequences()
    used = torch.Generator().manual_seed(7)
    records = jsft.sample_corruption(sequences, eps=eps, generator=used)
    oracle = torch.Generator().manual_seed(7)
    times = torch.rand(len(sequences), generator=oracle)
    for sequence, record, t in zip(sequences, records, times, strict=True):
        start, end = int(sequence.answer.nonzero()[0]), int(sequence.answer.nonzero()[-1]) + 1
        draws = torch.rand(end - start, generator=oracle)
        expected = torch.zeros_like(sequence.answer)
        expected[start:end] = draws < eps + (1 - eps) * t
        assert torch.equal(record.masked, expected)
        assert record.t.item() == t.item()
    assert torch.equal(torch.rand(4, generator=used), torch.rand(4, generator=oracle))


def test_generator_path_equals_recorded_corruption(model):
    case = main_case(model)
    sequence = case.sequence()
    drawn = jsft.joint_sft_terms(
        model,
        [sequence],
        block_length=BLOCK,
        mask_token_id=MASK_ID,
        generator=torch.Generator().manual_seed(9),
    )
    records = jsft.sample_corruption([sequence], generator=torch.Generator().manual_seed(9))
    recorded = jsft.joint_sft_terms(
        model, [sequence], block_length=BLOCK, mask_token_id=MASK_ID, corruption=records
    )
    for got, want in zip(drawn, recorded, strict=True):
        assert torch.equal(got.rows, want.rows)
        torch.testing.assert_close(got.loss_sum, want.loss_sum, **EXACT)


def test_zero_corrupted_rows_give_a_zero_weight_term(model):
    case = main_case(model)
    case.masked = torch.zeros_like(case.masked)
    causal, diffusion = run_terms(model, [case])
    assert diffusion.rows.shape == (0, 2)
    assert diffusion.effective_weight.item() == 0.0
    assert diffusion.loss_sum.item() == 0.0 and diffusion.loss_sum.requires_grad
    assert diffusion.value().item() == 0.0
    assert grad_of(diffusion.value(), case.embeds).abs().max().item() == 0.0
    causal_sum, _ = causal_oracle(model, case)
    torch.testing.assert_close(causal.loss_sum, causal_sum, **TOL)
    torch.testing.assert_close(combine_terms([causal, diffusion]), causal_sum / 10, **TOL)


@pytest.mark.parametrize("coefficient", [0.0, 1.0, 2.5])
def test_coefficient_scales_only_the_diffusion_value(model, coefficient):
    case = main_case(model)
    default = run_terms(model, [case])
    causal, diffusion = run_terms(model, [case], diffusion_coefficient=coefficient)
    assert diffusion.coefficient == coefficient and causal.coefficient == 1.0
    torch.testing.assert_close(diffusion.loss_sum, default[1].loss_sum, **EXACT)
    torch.testing.assert_close(causal.loss_sum, default[0].loss_sum, **EXACT)
    want = coefficient * default[1].loss_sum / default[1].effective_weight
    torch.testing.assert_close(diffusion.value(), want, **TOL)


def sequence_kwargs():
    """Return valid model-free constructor arguments (answer rows 2..4)."""
    answer = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.bool)
    return {
        "clean_embeds": torch.zeros(6, 8),
        "target_ids": torch.tensor([-100, 3, 4, 5, 6, 7]),
        "answer": answer,
        "positions": torch.tensor([0, 2, 3, 5, 8, 9]),
    }


SEQUENCE_ERRORS = {
    "embeds not a tensor": ({"clean_embeds": [[0.0]] * 6}, "clean_embeds must be a torch.Tensor"),
    "embeds integer": ({"clean_embeds": torch.zeros(6, 8, dtype=torch.long)}, "floating point"),
    "embeds 1-D": ({"clean_embeds": torch.zeros(6)}, "clean_embeds must have 2 dimensions"),
    "one row": (
        {
            "clean_embeds": torch.zeros(1, 8),
            "target_ids": torch.tensor([1]),
            "answer": torch.tensor([True]),
            "positions": None,
        },
        "at least 2 rows",
    ),
    "targets int32": (
        {"target_ids": torch.zeros(6, dtype=torch.int32)},
        "target_ids must have dtype",
    ),
    "targets short": (
        {"target_ids": torch.zeros(5, dtype=torch.long)},
        "target_ids must have length 6",
    ),
    "targets below -100": ({"target_ids": torch.tensor([-101, 3, 4, 5, 6, 7])}, "-100"),
    "targets -1": ({"target_ids": torch.tensor([-1, 3, 4, 5, 6, 7])}, "-100"),
    "answer int": ({"answer": torch.tensor([0, 0, 1, 1, 1, 0])}, "answer must have dtype"),
    "answer empty": ({"answer": torch.zeros(6, dtype=torch.bool)}, "at least one row"),
    "answer gap": ({"answer": torch.tensor([0, 1, 0, 1, 1, 0]).bool()}, "contiguous"),
    "answer at row 0": ({"answer": torch.tensor([1, 1, 0, 0, 0, 0]).bool()}, "row 1 or later"),
    "answer non-token": (
        {"target_ids": torch.tensor([3, 3, -100, 5, 6, 7])},
        "every answer row must be a token row",
    ),
    "targets elsewhere": (
        {"target_ids": torch.zeros(6, dtype=torch.long, device="meta")},
        "target_ids must be on cpu",
    ),
    "positions int32": (
        {"positions": torch.arange(6, dtype=torch.int32)},
        "positions must have dtype",
    ),
    "positions negative": ({"positions": torch.tensor([-1, 0, 1, 2, 3, 4])}, "nonnegative"),
    "positions repeat": ({"positions": torch.tensor([0, 1, 1, 2, 3, 4])}, "strictly increasing"),
}


@pytest.mark.parametrize("label", sorted(SEQUENCE_ERRORS))
def test_sequence_validation(label):
    changes, message = SEQUENCE_ERRORS[label]
    with pytest.raises(ValueError, match=message):
        jsft.JointSftSequence(**{**sequence_kwargs(), **changes})


def test_sequence_derived_fields():
    sequence = jsft.JointSftSequence(**sequence_kwargs())
    assert (sequence.answer_start, sequence.answer_end, sequence.answer_length) == (2, 5, 3)
    assert sequence.row_positions().tolist() == [0, 2, 3, 5, 8, 9]
    plain = dataclasses.replace(sequence, positions=None)
    assert plain.row_positions().tolist() == list(range(6))
    with pytest.raises(dataclasses.FrozenInstanceError):
        sequence.answer_start = 0


@pytest.mark.parametrize(
    ("t", "masked", "message"),
    [
        (True, torch.zeros(6, dtype=torch.bool), "t must be a real number"),
        (1.5, torch.zeros(6, dtype=torch.bool), r"t must lie in \[0, 1\]"),
        (float("nan"), torch.zeros(6, dtype=torch.bool), r"t must lie in \[0, 1\]"),
        (torch.zeros(1), torch.zeros(6, dtype=torch.bool), "0-d floating tensor"),
        (0.5, torch.zeros(6, dtype=torch.long), "masked must have dtype"),
    ],
)
def test_corruption_validation(t, masked, message):
    with pytest.raises(ValueError, match=message):
        jsft.BlockCorruption(t=t, masked=masked)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"answer_start": 0, "answer_end": 3, "block_length": 4}, "answer_start"),
        ({"answer_start": 2, "answer_end": 2, "block_length": 4}, "greater than answer_start"),
        ({"answer_start": 1, "answer_end": 3, "block_length": 0}, "block_length"),
    ],
)
def test_visibility_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        jsft.joint_visibility(**kwargs)


def test_sampling_validation():
    sequences = plain_sequences()
    generator = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="eps must lie"):
        jsft.sample_corruption(sequences, eps=0.0, generator=generator)
    with pytest.raises(ValueError, match="at least one sequence"):
        jsft.sample_corruption([], generator=generator)
    with pytest.raises(ValueError, match="sequences must be a sequence"):
        jsft.sample_corruption(sequences[0], generator=generator)
    with pytest.raises(ValueError, match="generator must be"):
        jsft.sample_corruption(sequences, generator=0)


def test_objective_validation(model):
    case = main_case(model)
    sequence, record = case.sequence(), case.record()

    def call(sequences=(sequence,), **kwargs):
        options = {"block_length": BLOCK, "mask_token_id": MASK_ID, "corruption": [record]}
        options.update(kwargs)
        return jsft.joint_sft_terms(model, list(sequences), **options)

    generator = torch.Generator().manual_seed(0)
    outside = record.masked.clone()
    outside[15] = True
    elsewhere = jsft.BlockCorruption(t=0.5, masked=torch.zeros(16, dtype=torch.bool, device="meta"))
    checks = [
        (lambda: call(sequences=("not a sequence",)), r"sequences\[0\] must be a JointSftSequence"),
        (lambda: call(corruption=["not a record"]), r"corruption\[0\] must be a BlockCorruption"),
        (lambda: call(corruption=[elsewhere]), r"corruption\[0\].masked must be on cpu"),
        (
            lambda: jsft.joint_sft_states(
                model, "not a sequence", record, block_length=BLOCK, mask_token_id=MASK_ID
            ),
            "sequence must be a JointSftSequence",
        ),
        (lambda: call(generator=generator), "exactly one of generator or corruption"),
        (lambda: call(corruption=None), "exactly one of generator or corruption"),
        (lambda: call(block_length=0), "block_length"),
        (lambda: call(eps=1.5), "eps must lie"),
        (lambda: call(diffusion_coefficient=-0.1), "finite and nonnegative"),
        (lambda: call(diffusion_coefficient=float("inf")), "finite and nonnegative"),
        (lambda: call(mask_token_id=99), "differs from the model's 100"),
        (lambda: call(mask_token_id=128), r"mask_token_id must be an integer in \[0, 128\)"),
        (lambda: call(corruption=[record, record]), "corruption needs 1 records"),
        (lambda: call(corruption=[case.record(outside)]), "outside the answer"),
        (lambda: call(corruption=[case.record(outside[:-1])]), "masked must have shape"),
        (lambda: call(sequences=()), "at least one sequence"),
    ]
    for action, message in checks:
        with pytest.raises(ValueError, match=message):
            action()

    def replaced(**changes):
        return dataclasses.replace(sequence, **changes)

    big_target = case.targets.clone()
    big_target[6] = 128
    mask_target = case.targets.clone()
    mask_target[6] = MASK_ID
    far = case.positions.clone()
    far[-1] = 1024
    sequence_checks = [
        (replaced(clean_embeds=case.embeds.detach().double()), "must be torch.float32"),
        (replaced(clean_embeds=torch.zeros(16, 32)), "differs from hidden_size 64"),
        (replaced(target_ids=big_target), r"answer target IDs outside \[0, 128\)"),
        (replaced(target_ids=mask_target), "mask token as an answer target"),
        (replaced(positions=far), "max_position_embeddings 1024"),
    ]
    for bad, message in sequence_checks:
        with pytest.raises(ValueError, match=message):
            call(sequences=(bad,))
        with pytest.raises(ValueError, match=message):
            jsft.joint_sft_states(model, bad, record, block_length=BLOCK, mask_token_id=MASK_ID)

    model.encoder.config._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError, match="needs one of"):
        call()
    model.encoder.config._attn_implementation = "sdpa"
    model.encoder.config.sliding_window = 8
    with pytest.raises(ValueError, match="sliding-window"):
        call()


def test_block_diff_models_are_rejected(code, monkeypatch):
    monkeypatch.setattr(
        torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit
    )
    released = tiny_model(code, seed=0, dlm_paradigm="block_diff")
    case = main_case(released)
    with pytest.raises(ValueError, match="block_diff attention ignores explicit masks"):
        run_terms(released, [case])
