"""Component arithmetic, uneven accumulation, empty ranks and interrupted windows.

Every expected value comes from an independent oracle: hand values, the
pinned ``prism_global_weighted_masked_ce_v1`` reducer, or a naive single
concatenated update written below (one division per component over all of its
targets, no rank or microbatch scaling). Float64 throughout, so the default
float64 ``assert_close`` tolerances (rtol=1e-7, atol=1e-7) are tighter than
the FP32 starting tolerances.
"""

import copy
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from src.objectives.masked_categorical import (
    GLOBAL_POLICY,
    masked_categorical_sums,
    reduce_masked_categorical,
)
from src.training.reduction import (
    POLICY,
    ComponentTerm,
    ObjectiveReductionError,
    clear_inactive_grads,
    component_weights,
    microbatch_loss,
    reduce_objective,
    reduce_objective_ranks,
    step_if_active,
    window_scales,
)

pytestmark = pytest.mark.unit
LN2 = math.log(2)
REPO = Path(__file__).resolve().parents[1]
F64 = torch.float64


class _Tiny(torch.nn.Module):
    """A shared trunk with text (5-class CE), time-series (2 outputs) and DNA heads."""

    def __init__(self, seed=3):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)

        def parameter(*shape):
            values = torch.randn(*shape, generator=generator, dtype=F64) * 0.7
            return torch.nn.Parameter(values)

        self.trunk_w = parameter(3, 4)
        self.trunk_b = parameter(3)
        self.text_w = parameter(5, 3)
        self.ts_w = parameter(2, 3)
        self.dna_w = parameter(1, 3)

    def hidden(self, x):
        return torch.tanh(x @ self.trunk_w.T + self.trunk_b)

    def anchor(self):
        """A finite scalar touching every parameter (for connected zeros)."""
        return sum(param.sum() for param in self.parameters())

    def groups(self):
        trunk = [self.trunk_w, self.trunk_b]
        return {
            "text": [*trunk, self.text_w],
            "time_series": [*trunk, self.ts_w],
            "dna": [*trunk, self.dna_w],
        }


def _data(seed=11):
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, dtype=F64)

    return {
        "text": {
            "x": normal(6, 4),
            "y": torch.randint(0, 5, (6,), generator=generator),
            "w": torch.rand(6, generator=generator, dtype=F64) + 0.5,
        },
        "time_series": {
            "x": normal(4, 4),
            "y": normal(4, 2),
            # Per-cell validity: partial rows exercise target-level counts.
            "w": torch.tensor([[1, 1], [1, 0], [0, 1], [1, 1]], dtype=F64),
        },
        "dna": {"x": normal(3, 4), "y": normal(3, 1), "w": torch.ones(3, 1, dtype=F64)},
    }


def _sums(model, data, component, rows):
    """Unweighted numerator and detached count for some rows of one component."""
    table = data[component]
    index = torch.tensor(rows, dtype=torch.long)
    hidden = model.hidden(table["x"][index])
    weights = table["w"][index]
    if component == "text":
        losses = F.cross_entropy(hidden @ model.text_w.T, table["y"][index], reduction="none")
    elif component == "time_series":
        losses = (hidden @ model.ts_w.T - table["y"][index]) ** 2
    else:
        losses = (hidden @ model.dna_w.T - table["y"][index]) ** 2
    return (losses * weights).sum(), weights.sum()


def _windows(model, data, layout):
    return [
        [
            [
                ComponentTerm(component, *_sums(model, data, component, rows))
                for component, rows in mb
            ]
            for mb in rank
        ]
        for rank in layout
    ]


def _rows(layout):
    rows = {}
    for rank in layout:
        for mb in rank:
            for component, members in mb:
                rows.setdefault(component, []).extend(members)
    return rows


def _concatenated(model, data, layout, weights):
    """The single concatenated update: one mean per component over all its rows."""
    total = model.anchor() * 0.0
    for component, rows in sorted(_rows(layout).items()):
        numerator, count = _sums(model, data, component, rows)
        if weights[component] > 0 and float(count) > 0:
            total = total + weights[component] * numerator / count
    return total


def _rank_mean_grads(model, losses):
    """Data-parallel mean of per-rank gradients (DDP averages over ranks)."""
    params = list(model.parameters())
    total = [torch.zeros_like(param) for param in params]
    for loss in losses:
        grads = torch.autograd.grad(
            loss, params, retain_graph=True, allow_unused=True, materialize_grads=True
        )
        total = [value + grad for value, grad in zip(total, grads, strict=True)]
    return [value / len(losses) for value in total]


def _grads(model, loss):
    return list(torch.autograd.grad(loss, list(model.parameters()), retain_graph=True))


def _assert_grads_close(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


def _simulated_window_scales(counts_by_rank, weights):
    """Two-phase simulation of a summing all-reduce across in-process ranks."""
    recorded = []

    def record(vector):
        recorded.append(vector.clone())
        return vector

    world = len(counts_by_rank)
    for counts in counts_by_rank:
        window_scales(counts, weights=weights, world_size=world, all_reduce=record)
    total = torch.stack(recorded).sum(dim=0)
    return [
        window_scales(
            counts, weights=weights, world_size=world, all_reduce=lambda _vector: total.clone()
        )
        for counts in counts_by_rank
    ]


def _layout_counts(data, layout):
    return [
        [
            {component: data[component]["w"][list(rows)].sum() for component, rows in mb}
            for mb in rank
        ]
        for rank in layout
    ]


WEIGHTS = {"dna": 2.0, "text": 1.0, "time_series": 0.5}

# rank -> microbatches -> (component, rows). Uneven windows, a packed
# microbatch, an empty rank and an empty microbatch.
UNEVEN = (
    ((("text", (0, 1, 2)), ("time_series", (0, 1))), (("dna", (0, 1)),), (("text", (3,)),)),
    ((("time_series", (2, 3)),),),
    (),
    ((), (("dna", (2,)), ("text", (4, 5)))),
)
# The same rows packed into one microbatch on one rank.
UNSPLIT = (
    (
        (
            ("text", (0, 1, 2, 3, 4, 5)),
            ("time_series", (0, 1, 2, 3)),
            ("dna", (0, 1, 2)),
        ),
    ),
)
# The same rows split by conversation: one row per microbatch, three ranks.
SPLIT = (
    tuple((("text", (row,)),) for row in (0, 1, 2, 3)) + ((("dna", (0,)),),),
    ((("time_series", (0,)),), (("time_series", (1,)),), (("text", (4,)),)),
    (
        (("time_series", (2,)),),
        (("time_series", (3,)),),
        (("dna", (1,)),),
        (("dna", (2,)),),
        (("text", (5,)),),
    ),
)


def _flat_targets(seed=7):
    generator = torch.Generator().manual_seed(seed)
    losses = (torch.rand(15, generator=generator, dtype=F64) * 2 + 0.1).requires_grad_()
    weights = torch.rand(15, generator=generator, dtype=F64) + 0.25
    weights[4] = 0.0  # a zero-weight target inside an active component
    return losses, weights


# (rank, microbatch, component, target indices) over 15 flat targets.
FLAT = (
    (
        (("text", (0, 1, 2)), ("time_series", (3, 4))),
        (("dna", (5, 6)),),
        (("text", (7,)),),
    ),
    ((("time_series", (8, 9, 10)),),),
    (),
    ((), (("dna", (11, 12)), ("text", (13, 14)))),
)


def test_component_arithmetic_matches_a_naive_concatenated_objective():
    losses, weights = _flat_targets()

    def term(component, members):
        index = torch.tensor(members)
        return ComponentTerm(
            component, (losses[index] * weights[index]).sum(), weights[index].sum()
        )

    windows = [[[term(c, m) for c, m in mb] for mb in rank] for rank in FLAT]
    results = reduce_objective_ranks(windows, weights=WEIGHTS, anchor=losses.sum())

    members = _rows(FLAT)
    naive = losses.sum() * 0.0
    for component, rows in members.items():
        index = torch.tensor(rows)
        naive = (
            naive
            + WEIGHTS[component] * (losses[index] * weights[index]).sum() / weights[index].sum()
        )
    world = len(FLAT)
    mean_loss = sum(result.loss for result in results) / world
    torch.testing.assert_close(mean_loss, naive)
    for result in results:
        assert result.policy == POLICY
        assert result.objective == pytest.approx(naive.item(), rel=1e-12, abs=0)
        assert result.components == ("dna", "text", "time_series")
        assert result.active == ("dna", "text", "time_series") and result.should_step
        for component, rows in members.items():
            count = math.fsum(float(weights[i]) for i in rows)
            assert result.global_counts[component] == pytest.approx(count, rel=1e-12)
            assert result.scales[component] == pytest.approx(
                WEIGHTS[component] * world / count, rel=1e-12
            )
    # Every rank, the empty one included, holds the same global view.
    assert len({tuple(r.global_counts.items()) for r in results}) == 1
    assert len({tuple(r.scales.items()) for r in results}) == 1
    expected = torch.autograd.grad(naive, losses, retain_graph=True)[0]
    actual = sum(
        torch.autograd.grad(result.loss, losses, retain_graph=True)[0] for result in results
    )
    torch.testing.assert_close(actual / world, expected)


def _pack(probabilities, weights=None):
    logits = torch.tensor(
        [[math.log(p), math.log(1 - p)] for p in probabilities], dtype=F64, requires_grad=True
    )
    labels = torch.zeros(len(probabilities), dtype=torch.long)
    weights = torch.tensor(weights or [1.0] * len(probabilities), dtype=F64)
    return logits, masked_categorical_sums(logits, labels, weights)


def _as_term(sums, component="text"):
    return ComponentTerm(component, sums.numerator, sums.effective_weight)


def test_pinned_global_mean_hand_values_and_the_existing_global_reducer():
    (first_logits, first), (second_logits, second) = _pack([0.5]), _pack([0.25, 0.25, 0.25])
    results = reduce_objective_ranks(
        [[[_as_term(first)]], [[_as_term(second)]]], weights={"text": 1.0}
    )
    assert [result.objective for result in results] == pytest.approx([1.75 * LN2] * 2)
    assert [result.loss.item() for result in results] == pytest.approx([0.5 * LN2, 3 * LN2])
    assert results[0].global_counts["text"] == 4.0
    reference = reduce_masked_categorical([[first], [second]], policy=GLOBAL_POLICY)
    assert reference.loss.item() == pytest.approx(results[0].objective, rel=1e-12)
    leaves = (first_logits, second_logits)
    for ours, theirs in zip(results, reference.per_rank_backward, strict=True):
        torch.testing.assert_close(ours.loss, theirs)
        mine = torch.autograd.grad(
            ours.loss, leaves, retain_graph=True, allow_unused=True, materialize_grads=True
        )
        pinned = torch.autograd.grad(
            theirs, leaves, retain_graph=True, allow_unused=True, materialize_grads=True
        )
        for got, want in zip(mine, pinned, strict=True):
            torch.testing.assert_close(got, want)


def test_packed_and_split_packs_match_the_pinned_global_weight():
    logits = torch.tensor(
        [[0.1, 0.7], [0.5, -0.2], [-0.9, 0.2], [0.0, 0.0]], dtype=F64, requires_grad=True
    )
    labels = torch.tensor([0, 1, 0, -100])
    weights = torch.tensor([0.25, 0.5, 2.0, 99.0], dtype=F64)
    one = masked_categorical_sums(logits, labels, weights)
    sums = [
        masked_categorical_sums(logits[i : i + 1], labels[i : i + 1], weights[i : i + 1])
        for i in range(4)
    ]
    parts = [_as_term(value) for value in sums]

    def ce(row, label):
        values = logits[row].tolist()
        return math.log(sum(math.exp(v) for v in values)) - values[label]

    hand = (0.25 * ce(0, 0) + 0.5 * ce(1, 1) + 2.0 * ce(2, 0)) / 2.75
    single = reduce_objective([[_as_term(one)]], weights={"text": 1.0})
    assert single.objective == pytest.approx(hand, rel=1e-12)
    assert single.loss.item() == pytest.approx(hand, rel=1e-12)
    expected = torch.autograd.grad(single.loss, logits, retain_graph=True)[0]
    pinned = reduce_masked_categorical([[sums[0], sums[3]], [], sums[1:3]], policy=GLOBAL_POLICY)
    assert pinned.global_weight.item() == 2.75
    packed = [[[parts[0], parts[3]]], [], [[parts[1], parts[2]]]]
    split = [[[parts[0]], [parts[3]]], [], [[parts[1]], [parts[2]]]]
    for layout in (packed, split):
        results = reduce_objective_ranks(layout, weights={"text": 1.0}, anchor=logits.sum())
        assert all(result.global_counts["text"] == 2.75 for result in results)
        assert all(result.objective == pytest.approx(hand, rel=1e-12) for result in results)
        mean_loss = sum(result.loss for result in results) / 3
        torch.testing.assert_close(mean_loss, single.loss)
        torch.testing.assert_close(mean_loss, pinned.loss)
        for ours, theirs in zip(results, pinned.per_rank_backward, strict=True):
            torch.testing.assert_close(ours.loss, theirs)
        actual = sum(
            torch.autograd.grad(result.loss, logits, retain_graph=True)[0] for result in results
        )
        torch.testing.assert_close(actual / 3, expected)


@pytest.mark.parametrize("layout", [UNEVEN, UNSPLIT, SPLIT], ids=["uneven", "unsplit", "split"])
def test_packed_split_and_unsplit_windows_match_the_concatenated_update(layout):
    model, data = _Tiny(), _data()
    results = reduce_objective_ranks(
        _windows(model, data, layout), weights=WEIGHTS, anchor=model.anchor()
    )
    oracle = _concatenated(model, data, layout, WEIGHTS)
    mean_loss = sum(result.loss for result in results) / len(results)
    torch.testing.assert_close(mean_loss, oracle)
    assert all(result.objective == pytest.approx(oracle.item(), rel=1e-12) for result in results)
    _assert_grads_close(_rank_mean_grads(model, [r.loss for r in results]), _grads(model, oracle))


def test_two_pass_window_scales_match_the_one_pass_reduction_and_the_oracle():
    model, data = _Tiny(), _data()
    one_pass = reduce_objective_ranks(
        _windows(model, data, UNEVEN), weights=WEIGHTS, anchor=model.anchor()
    )
    scales = _simulated_window_scales(_layout_counts(data, UNEVEN), WEIGHTS)
    for got, want in zip(scales, one_pass, strict=True):
        assert dict(got.scales) == pytest.approx(dict(want.scales), rel=1e-12)
        assert dict(got.global_counts) == pytest.approx(dict(want.global_counts), rel=1e-12)
        assert got.active == want.active and got.should_step is want.should_step
    model.zero_grad(set_to_none=True)
    for rank, rank_scales, expected in zip(UNEVEN, scales, one_pass, strict=True):
        local = []
        for mb in rank:
            terms = [ComponentTerm(c, *_sums(model, data, c, rows)) for c, rows in mb]
            loss = microbatch_loss(terms, rank_scales, anchor=model.anchor())
            loss.backward()  # per-microbatch backward: accumulation, no division
            local.append(loss.detach())
        if not rank:
            # An empty rank still runs one backward so it joins gradient sync.
            microbatch_loss([], rank_scales, anchor=model.anchor()).backward()
        torch.testing.assert_close(sum(local, torch.zeros((), dtype=F64)), expected.loss.detach())
    accumulated = [param.grad / len(UNEVEN) for param in model.parameters()]
    _assert_grads_close(accumulated, _grads(model, _concatenated(model, data, UNEVEN, WEIGHTS)))


def test_final_partial_and_interrupted_windows_match_their_own_concatenated_update():
    model, data = _Tiny(), _data()
    # Nominal accumulation is four microbatches; this final window has two and one.
    partial = (
        ((("text", (0, 1)),), (("time_series", (0,)),)),
        ((("dna", (0,)), ("text", (2,))),),
    )
    results = reduce_objective_ranks(
        _windows(model, data, partial), weights=WEIGHTS, anchor=model.anchor()
    )
    oracle = _concatenated(model, data, partial, WEIGHTS)
    torch.testing.assert_close(sum(r.loss for r in results) / 2, oracle)
    _assert_grads_close(_rank_mean_grads(model, [r.loss for r in results]), _grads(model, oracle))

    # An interrupted window keeps only the microbatches that ran; its counts
    # must come from them, not from the planned window.
    planned = (
        ((("text", (0,)),), (("text", (1,)),), (("text", (2,)),), (("text", (3,)),)),
        ((("text", (4,)),), (("time_series", (1,)),), (("text", (5,)),), (("dna", (2,)),)),
    )
    realized = tuple(rank[:2] for rank in planned)
    fresh = _simulated_window_scales(_layout_counts(data, realized), WEIGHTS)
    stale = _simulated_window_scales(_layout_counts(data, planned), WEIGHTS)
    target = _grads(model, _concatenated(model, data, realized, WEIGHTS))
    for scales, matches in ((fresh, True), (stale, False)):
        model.zero_grad(set_to_none=True)
        for rank, rank_scales in zip(realized, scales, strict=True):
            for mb in rank:
                terms = [ComponentTerm(c, *_sums(model, data, c, rows)) for c, rows in mb]
                microbatch_loss(terms, rank_scales, anchor=model.anchor()).backward()
        grads = [param.grad / 2 for param in model.parameters()]
        close = all(
            torch.allclose(g, t, rtol=1e-7, atol=1e-7) for g, t in zip(grads, target, strict=True)
        )
        assert close is matches


def test_a_missing_stream_and_an_empty_diffusion_component_do_not_suppress_causal_text():
    model, data = _Tiny(), _data()
    weights = {"causal_text": 1.0, "diffusion_text": 1.0, "time_series": 1.0}

    def causal(rows):
        return ComponentTerm("causal_text", *_sums(model, data, "text", rows))

    def no_masked_positions(rows):
        # A diffusion microbatch whose sampled mask selected no positions.
        numerator, count = _sums(model, data, "text", rows)
        return ComponentTerm("diffusion_text", numerator * 0.0, count * 0.0)

    windows = [
        [[causal([0, 1]), no_masked_positions([2])], [causal([3])]],
        [[no_masked_positions([4])]],
        [],
    ]
    results = reduce_objective_ranks(windows, weights=weights, anchor=model.anchor())
    numerator, count = _sums(model, data, "text", [0, 1, 3])
    oracle = numerator / count
    for result in results:
        assert result.active == ("causal_text",) and result.should_step
        assert result.global_counts["diffusion_text"] == 0.0
        assert result.global_counts["time_series"] == 0.0  # the stream never appeared
        assert result.scales["diffusion_text"] == result.scales["time_series"] == 0.0
        assert result.objective == pytest.approx(oracle.item(), rel=1e-12)
    grads = _rank_mean_grads(model, [r.loss for r in results])
    _assert_grads_close(grads, _grads(model, oracle + model.anchor() * 0.0))
    assert grads[2].abs().sum() > 0  # the causal head is trained


def test_unused_modality_heads_join_sync_then_keep_weight_decay_and_state_unchanged():
    model, data = _Tiny(), _data()
    layout = (
        ((("text", (0, 1)),),),
        ((("text", (2,)), ("time_series", (0, 1))),),
    )
    results = reduce_objective_ranks(
        _windows(model, data, layout), weights=WEIGHTS, anchor=model.anchor()
    )
    assert results[0].active == ("text", "time_series")  # dna never appears
    params = list(model.parameters())
    rank0 = torch.autograd.grad(results[0].loss, params, retain_graph=True)
    names = [name for name, _ in model.named_parameters()]
    # Locally absent heads still receive connected zero gradients on rank 0.
    assert torch.equal(rank0[names.index("ts_w")], torch.zeros_like(model.ts_w))
    assert torch.equal(rank0[names.index("dna_w")], torch.zeros_like(model.dna_w))

    def synchronized(target):
        for param, grad in zip(
            target.parameters(), _rank_mean_grads(model, [r.loss for r in results]), strict=True
        ):
            param.grad = grad.clone()

    control = copy.deepcopy(model)
    synchronized(model)
    synchronized(control)
    assert clear_inactive_grads(model.groups(), results[0]) == 1
    assert model.dna_w.grad is None
    assert model.trunk_w.grad is not None and model.ts_w.grad is not None
    assert model.ts_w.grad.abs().sum() > 0  # active elsewhere, so kept here
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    optimizer.step()
    assert torch.equal(model.dna_w, before["dna_w"])
    assert model.dna_w not in optimizer.state
    assert not torch.equal(model.ts_w, before["ts_w"])
    assert not torch.equal(model.text_w, before["text_w"])
    # Control: leaving the zero gradient in place lets weight decay move the head.
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=0.1, weight_decay=0.5)
    control_optimizer.step()
    assert not torch.equal(control.dna_w, before["dna_w"])


def _state_equal(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            _state_equal(first[key], second[key]) for key in first
        )
    if isinstance(first, list | tuple):
        return len(first) == len(second) and all(map(_state_equal, first, second))
    return first == second


def test_an_empty_global_step_skips_optimizer_weight_decay_and_scheduler_together():
    model, data = _Tiny(), _data()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1 + step))
    active = reduce_objective_ranks(
        _windows(model, data, UNEVEN), weights=WEIGHTS, anchor=model.anchor()
    )
    for param, grad in zip(
        model.parameters(), _rank_mean_grads(model, [r.loss for r in active]), strict=True
    ):
        param.grad = grad
    assert step_if_active(active[0], optimizer, scheduler) is True
    optimizer.zero_grad(set_to_none=True)
    params = {name: param.detach().clone() for name, param in model.named_parameters()}
    state = copy.deepcopy(optimizer.state_dict())
    epoch, rates = scheduler.last_epoch, scheduler.get_last_lr()

    def nothing_supervised(rows):
        numerator, count = _sums(model, data, "text", rows)
        return ComponentTerm("text", numerator * 0.0, count * 0.0)

    empty = reduce_objective_ranks(
        [[[nothing_supervised([0])]], [], [[nothing_supervised([1, 2])]]],
        weights=WEIGHTS,
        anchor=model.anchor(),
    )
    for result in empty:
        assert result.active == () and result.should_step is False
        assert result.objective == 0.0 and result.loss.item() == 0.0
        assert result.loss.requires_grad  # connected zero: every rank can still backward
    (sum(result.loss for result in empty) / 3).backward()
    assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in model.parameters())
    assert step_if_active(empty[0], optimizer, scheduler) is False
    assert all(torch.equal(p, params[name]) for name, p in model.named_parameters())
    assert _state_equal(optimizer.state_dict(), state)
    assert scheduler.last_epoch == epoch and scheduler.get_last_lr() == rates
    # Control: stepping on the zero gradients would decay every weight.
    optimizer.step()
    assert not torch.equal(model.text_w, params["text_w"])


def test_zero_weight_components_are_explicit_and_unknown_components_are_refused():
    model, data = _Tiny(), _data()
    weights = {"dna": 0.0, "text": 1.0}
    layout = (((("text", (0, 1)), ("dna", (0, 1))),), ((("dna", (2,)),),))
    results = reduce_objective_ranks(
        _windows(model, data, layout), weights=weights, anchor=model.anchor()
    )
    numerator, count = _sums(model, data, "text", [0, 1])
    for result in results:
        assert result.active == ("text",)
        assert result.global_counts["dna"] == 3.0 and result.scales["dna"] == 0.0
        assert result.objective == pytest.approx((numerator / count).item(), rel=1e-12)
    for param, grad in zip(
        model.parameters(), _rank_mean_grads(model, [r.loss for r in results]), strict=True
    ):
        param.grad = grad
    assert torch.equal(model.dna_w.grad, torch.zeros_like(model.dna_w))
    groups = {name: params for name, params in model.groups().items() if name in weights}
    assert clear_inactive_grads(groups, results[0]) == 1
    assert model.dna_w.grad is None and model.text_w.grad is not None

    crystal = ComponentTerm("crystal", *_sums(model, data, "text", [0]))
    with pytest.raises(ObjectiveReductionError, match="no explicit loss weight"):
        reduce_objective([[crystal]], weights=weights)
    with pytest.raises(ObjectiveReductionError, match="unknown components"):
        clear_inactive_grads({"crystal": [model.text_w]}, results[0])
    for bad in ({}, {"text": -1.0}, {"text": math.nan}, {"text": math.inf}, {"text": True}):
        with pytest.raises(ObjectiveReductionError):
            reduce_objective([], weights=bad)


def test_decoder_loss_weights_apply_exactly_once():
    assert component_weights({"text": 2.0, "time_series": 0.5}, ("text", "time_series", "dna")) == {
        "text": 2.0,
        "time_series": 0.5,
        "dna": 1.0,
    }
    assert component_weights(None, ["text"]) == {"text": 1.0}
    # One component per structured task; each takes its decoder's weight once.
    tasks = component_weights(
        {"text": 2.0},
        ("alm_core", "scits_qa", "scits_forecast"),
        decoder_of={"alm_core": "text", "scits_qa": "text", "scits_forecast": "time_series"},
        decoders=("text", "time_series", "dna"),
    )
    assert tasks == {"alm_core": 2.0, "scits_qa": 2.0, "scits_forecast": 1.0}
    assert component_weights({"crystal": 3.0}, ["text"], decoders=["text", "crystal"]) == {
        "text": 1.0
    }
    for bad in ({"crystal": 1.0}, {"text": -0.5}, {"text": math.inf}, {"text": False}):
        with pytest.raises(ObjectiveReductionError):
            component_weights(bad, ["text"])
    # Every configured entry is validated, even one no component uses yet.
    with pytest.raises(ObjectiveReductionError, match="crystal"):
        component_weights({"crystal": -1.0}, ["text"], decoders=["text", "crystal"])
    with pytest.raises(ObjectiveReductionError, match="unique"):
        component_weights(None, ["text", "text"])

    model, data = _Tiny(), _data()
    weights = component_weights({"text": 2.0, "time_series": 0.5}, ("text", "time_series", "dna"))
    results = reduce_objective_ranks(
        _windows(model, data, UNEVEN), weights=weights, anchor=model.anchor()
    )
    rows = _rows(UNEVEN)
    means = {c: _sums(model, data, c, rows[c]) for c in rows}
    hand = sum(
        factor * (means[c][0] / means[c][1])
        for c, factor in (("text", 2.0), ("time_series", 0.5), ("dna", 1.0))
    )
    assert all(r.objective == pytest.approx(hand.item(), rel=1e-12) for r in results)
    torch.testing.assert_close(sum(r.loss for r in results) / len(results), hand)


def test_clipping_after_normalization_matches_clipping_the_concatenated_update():
    model, data = _Tiny(), _data()
    results = reduce_objective_ranks(
        _windows(model, data, UNEVEN), weights=WEIGHTS, anchor=model.anchor()
    )
    per_rank = [
        torch.autograd.grad(r.loss, list(model.parameters()), retain_graph=True) for r in results
    ]
    reduced = [sum(grads) / len(per_rank) for grads in zip(*per_rank, strict=True)]
    concatenated = _grads(model, _concatenated(model, data, UNEVEN, WEIGHTS))
    norm = math.sqrt(sum(float((g * g).sum()) for g in concatenated))
    max_norm = 0.25 * norm  # make clipping active

    def clipped(grads):
        params = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads]
        for param, grad in zip(params, grads, strict=True):
            param.grad = grad.clone()
        total = torch.nn.utils.clip_grad_norm_(params, max_norm)
        return [param.grad for param in params], total

    ours, our_norm = clipped(reduced)
    oracle, oracle_norm = clipped(concatenated)
    torch.testing.assert_close(our_norm, oracle_norm)
    _assert_grads_close(ours, oracle)
    # Control: clipping each rank before the mean is a different update.
    early = [clipped(list(grads))[0] for grads in per_rank]
    averaged = [sum(grads) / len(early) for grads in zip(*early, strict=True)]
    assert not all(torch.allclose(a, b) for a, b in zip(averaged, oracle, strict=True))


def _scalar(value, dtype=F64, grad=False):
    return torch.tensor(value, dtype=dtype, requires_grad=grad)


def test_malformed_terms_weights_and_collectives_are_refused():
    good = ComponentTerm("text", _scalar(1.0, grad=True), _scalar(2.0))
    cases = [
        lambda: ComponentTerm("", _scalar(1.0), _scalar(1.0)),
        lambda: ComponentTerm("text", _scalar(1.0), _scalar(1.0, grad=True)),
        lambda: ComponentTerm("text", _scalar(-1.0), _scalar(1.0)),
        lambda: ComponentTerm("text", _scalar(1.0), _scalar(0.0)),
        lambda: ComponentTerm("text", _scalar(math.nan), _scalar(1.0)),
        lambda: ComponentTerm("text", _scalar(1.0, torch.float16), _scalar(1.0, torch.float16)),
        lambda: ComponentTerm("text", _scalar(1.0, torch.float32), _scalar(1.0)),
        lambda: ComponentTerm("text", torch.ones(2, dtype=F64), _scalar(1.0)),
        lambda: ComponentTerm("text", torch.tensor(1), torch.tensor(1)),
        lambda: reduce_objective([[good]], weights={"text": 1.0}, world_size=2),
        lambda: reduce_objective([[good]], weights={"text": 1.0}, world_size=0),
        lambda: reduce_objective([[good]], weights={"text": 1.0}, world_size=True),
        lambda: reduce_objective(
            [[good]], weights={"text": 1.0}, world_size=2, all_reduce=lambda v: v / 2
        ),
        lambda: reduce_objective(
            [[good]], weights={"text": 1.0}, world_size=2, all_reduce=lambda v: v[:1]
        ),
        lambda: reduce_objective(
            [[good]], weights={"text": 1.0}, world_size=2, all_reduce=lambda v: v.float()
        ),
        lambda: reduce_objective((mb for mb in [[good]]), weights={"text": 1.0}),
        lambda: reduce_objective([[good, "text"]], weights={"text": 1.0}),
        lambda: reduce_objective([[good]], weights={"text": 1.0}, anchor=_scalar(math.inf)),
        lambda: reduce_objective_ranks([], weights={"text": 1.0}),
        lambda: window_scales([{"text": -1.0}], weights={"text": 1.0}),
        lambda: window_scales([{"dna": 1.0}], weights={"text": 1.0}),
        lambda: window_scales([{"text": _scalar(1.0, grad=True)}], weights={"text": 1.0}),
        lambda: window_scales([{"text": 1.0}], weights={"text": 1.0}, world_size=3),
        lambda: microbatch_loss([good], {"dna": 1.0}),
        lambda: microbatch_loss([good], {"text": -1.0}),
    ]
    for case in cases:
        with pytest.raises(ObjectiveReductionError):
            case()
    # Tensor contents stay mutable, so a reduction revalidates every term.
    mutated = ComponentTerm("text", _scalar(1.0), _scalar(1.0))
    mutated.numerator.fill_(-1.0)
    with pytest.raises(ObjectiveReductionError, match="nonnegative"):
        reduce_objective([[mutated]], weights={"text": 1.0})
    # A FP32 backward scale of 4/1e-38 overflows; FP64 numerators are required.
    tiny = ComponentTerm("text", _scalar(1e-38, torch.float32), _scalar(1e-38, torch.float32))
    with pytest.raises(ObjectiveReductionError, match="overflows"):
        reduce_objective_ranks([[[tiny]], [], [], []], weights={"text": 1.0})
    precise = ComponentTerm("text", _scalar(1e-38, grad=True), _scalar(1e-38))
    results = reduce_objective_ranks([[[precise]], [], [], []], weights={"text": 1.0})
    assert results[0].objective == pytest.approx(1.0)
    assert results[0].loss.item() == pytest.approx(4.0)


def test_an_empty_rank_without_graph_returns_a_detached_zero_and_participates():
    calls = []

    def summing(vector):
        calls.append(vector.tolist())
        vector.add_(torch.tensor([3.0, 6.0], dtype=F64))  # in place, like dist.all_reduce
        return None

    result = reduce_objective([], weights={"text": 1.0}, world_size=2, all_reduce=summing)
    assert calls == [[0.0, 0.0]]  # the empty rank still joins the one collective
    assert result.global_counts["text"] == 3.0 and result.scales["text"] == pytest.approx(2 / 3)
    assert result.objective == pytest.approx(2.0)  # 1.0 * 6 / 3, the global mean
    assert result.loss.item() == 0.0 and not result.loss.requires_grad
    assert result.should_step


def test_importing_the_reduction_stays_free_of_trainers_models_and_transformers(tmp_path):
    code = textwrap.dedent(
        f"""
        import json
        import sys

        sys.path.insert(0, {str(REPO)!r})
        import src.training.reduction

        print(json.dumps(sorted(sys.modules)))
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert "src.training.reduction" in modules
    assert not {"transformers", "accelerate"} & {name.split(".")[0] for name in modules}
    banned = ("src.train", "src.model", "src.backends", "src.training.trainer_native")
    assert not [name for name in modules if name in banned or name.startswith("src.backends.")]


DDP_SCRIPT = textwrap.dedent(
    """
    import contextlib
    import datetime
    import json
    import sys

    sys.path.insert(0, sys.argv[1])
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel

    from src.training.reduction import (
        ComponentTerm,
        microbatch_loss,
        reduce_objective,
        window_scales,
    )

    rank, world, store, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    WEIGHTS = {"text": 1.0, "time_series": 0.5}


    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(5)
            self.trunk = torch.nn.Parameter(torch.randn(3, 4, generator=g, dtype=torch.float64))
            self.text = torch.nn.Parameter(torch.randn(5, 3, generator=g, dtype=torch.float64))
            self.ts = torch.nn.Parameter(torch.randn(2, 3, generator=g, dtype=torch.float64))

        def forward(self, component, rows):
            x, y, w = rows
            h = torch.tanh(x @ self.trunk.T)
            anchor = self.trunk.sum() + self.text.sum() + self.ts.sum()
            if component == "text":
                losses = F.cross_entropy(h @ self.text.T, y, reduction="none")
            else:
                losses = (h @ self.ts.T - y) ** 2
            return (losses * w).sum(), w.sum(), anchor


    g = torch.Generator().manual_seed(9)
    DATA = {
        "text": (
            torch.randn(5, 4, generator=g, dtype=torch.float64),
            torch.randint(0, 5, (5,), generator=g),
            torch.rand(5, generator=g, dtype=torch.float64) + 0.5,
        ),
        "time_series": (
            torch.randn(3, 4, generator=g, dtype=torch.float64),
            torch.randn(3, 2, generator=g, dtype=torch.float64),
            torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        ),
    }
    # Uneven windows: two microbatches, one, and an empty rank.
    LAYOUT = {0: [("text", [0, 1]), ("time_series", [0, 1])], 1: [("text", [2, 3, 4])], 2: []}


    def rows(component, members):
        return tuple(value[members] for value in DATA[component])


    model = Tiny()
    ddp = DistributedDataParallel(model)
    window = LAYOUT[rank]
    counts = [{c: rows(c, m)[2].sum()} for c, m in window]
    scales = window_scales(counts, weights=WEIGHTS, world_size=world, all_reduce=dist.all_reduce)
    with torch.no_grad():
        one_pass = reduce_objective(
            [[ComponentTerm(c, *model(c, rows(c, m))[:2])] for c, m in window],
            weights=WEIGHTS,
            world_size=world,
            all_reduce=dist.all_reduce,
        )
    if window:
        for index, (component, members) in enumerate(window):
            last = index == len(window) - 1
            with contextlib.nullcontext() if last else ddp.no_sync():
                numerator, count, anchor = ddp(component, rows(component, members))
                term = ComponentTerm(component, numerator, count)
                microbatch_loss([term], scales, anchor=anchor).backward()
    else:
        _, _, anchor = ddp("text", rows("text", [0]))
        microbatch_loss([], scales, anchor=anchor).backward()
    result = {
        "rank": rank,
        "grads": {name: p.grad.tolist() for name, p in model.named_parameters()},
        "objective": one_pass.objective,
        "scales": dict(scales.scales),
        "should_step": scales.should_step,
    }
    if rank == 0:
        oracle_model = Tiny()
        used = {}
        for members in LAYOUT.values():
            for component, chosen in members:
                used.setdefault(component, []).extend(chosen)
        objective = 0.0
        for component, chosen in used.items():
            numerator, count, _ = oracle_model(component, rows(component, chosen))
            objective = objective + WEIGHTS[component] * numerator / count
        objective.backward()
        result["oracle_grads"] = {
            name: p.grad.tolist() for name, p in oracle_model.named_parameters()
        }
        result["oracle_objective"] = objective.item()
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
    dist.barrier()
    dist.destroy_process_group()
    """
)


def test_real_gloo_ddp_ranks_with_uneven_windows_match_the_concatenated_update(tmp_path):
    """Three CPU gloo ranks (file:// store) run the two-pass form under real DDP."""
    script = tmp_path / "ddp_ranks.py"
    script.write_text(DDP_SCRIPT, encoding="utf-8")
    world = 3
    outputs = [tmp_path / f"rank{rank}.json" for rank in range(world)]
    logs = [tmp_path / f"rank{rank}.log" for rank in range(world)]
    handles = [path.open("w", encoding="utf-8") for path in logs]
    processes = []
    try:
        for rank, handle in enumerate(handles):
            command = [sys.executable, "-I", "-B", str(script), str(REPO), str(rank), str(world)]
            command += [str(tmp_path / "store"), str(outputs[rank])]
            processes.append(
                subprocess.Popen(command, cwd=tmp_path, stdout=handle, stderr=subprocess.STDOUT)
            )
        for process in processes:
            process.wait(timeout=120)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
        for handle in handles:
            handle.close()
    failures = [
        path.read_text(encoding="utf-8")[-4000:]
        for path, process in zip(logs, processes, strict=True)
        if process.returncode != 0
    ]
    assert not failures, failures
    results = [json.loads(path.read_text(encoding="utf-8")) for path in outputs]
    oracle = results[0]
    for result in results:
        assert result["should_step"] is True
        assert result["objective"] == pytest.approx(oracle["oracle_objective"], rel=1e-12)
        assert result["scales"] == results[0]["scales"]
        for name, grad in result["grads"].items():
            torch.testing.assert_close(
                torch.tensor(grad, dtype=F64), torch.tensor(oracle["oracle_grads"][name], dtype=F64)
            )
