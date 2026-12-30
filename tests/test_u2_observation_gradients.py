"""U2 v2 observation rows: input gradients, visibility and one optimizer step.

Gate items 2 and 4 for the U2 simple prefix, on the CPU toy of
``test_u2_native_contract`` (FP64 unless a test names another dtype). Expected
values come from central differences, literal visibility tables, bitwise
recomputation and an AdamW step written out by hand, never from the module
under test. This is fixture coverage: ``Frontend`` is a small stand-in for the
model's encoders and projectors, grouped by the trainer's optimizer builder.
The real U2 checkpoint and AION features are later Aurora qualifications.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from src.backends import u2_native, u2_observations
from src.backends.execution import Observation
from src.backends.u2_observations import observation_logits, prepare_pack
from src.data.diffusion_batch import IGNORE_INDEX
from src.objectives.masked_categorical import (
    GLOBAL_POLICY,
    REFERENCE_POLICY,
    masked_categorical_sums,
    reduce_masked_categorical,
)
from src.training.trainer_native import _build_source_optimizer_for_resume
from torch import nn

from test_diffusion_mask_topology import literal_two_block_visibility
from test_u2_native_contract import EOA, SYNTHETIC, sample, text_pack, two_block_sample
from test_u2_native_gradients import MISS, native, relative, same_selections

# Central differences. The toy is FP64, but its router computes gate scores in FP32
# (``u2_native._route``), so the loss carries rounding noise near 1e-7 relative that smaller
# steps amplify, while at 3e-2 a step already changed a routing selection. At EPS, in both loss
# scopes, the worst errors measured 1.6e-5 of |g| along the four test directions (4.2e-5 over
# eight probe directions) and 1.5e-5 along the gradient; the tolerances keep a margin of about
# five over the worst of these.
EPS = 1e-2
DIRECTION_TOL = 2e-4  # |g.u - FD_u| / |g| for a random unit direction u
MAGNITUDE_TOL = 1e-4  # |FD along g/|g| - |g|| / |g|
ENCODER_LR, PROJECTOR_LR, WEIGHT_DECAY = 1e-5, 2e-5, 0.1
ADAM_EPS = 1e-8  # torch.optim.AdamW's default; the trainer keeps it
SOURCES = ("spectrum", "image", "spectrum")  # the three observations of ``given``
SCOPES = {"every block": None, "a later answer block": (0, 2)}


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def answer_text(pad=2):
    """Sample 0's answer spans three blocks of two; ``pad`` padding rows end the pack."""
    return text_pack(
        sample(0, answer=(5, 6, 7, 8, 9, EOA)),
        sample(1, context=(3,), answer=(8, 9, EOA)),
        pad=pad,
    )


def leaves(seed, counts=(3, 2, 2), dtype=torch.float64):
    """Seeded observation rows that require grad: the inputs whose gradients are checked."""
    generator = torch.Generator().manual_seed(seed)
    return [
        (0.5 * torch.randn((count, 2048), generator=generator, dtype=torch.float64))
        .to(dtype)
        .requires_grad_(True)
        for count in counts
    ]


def given(rows):
    """Sample 0's prefix is a spectrum then an image observation; sample 1's is a spectrum."""
    spectrum, image, other = rows
    return {
        0: (Observation(0, spectrum, SOURCES[0]), Observation(0, image, SOURCES[1])),
        1: (Observation(0, other, SOURCES[2]),),
    }


def objective(forward, text, rows, *, scope=None, policy=REFERENCE_POLICY):
    """One pack's production loss: prepare, forward, masked CE and reduction.

    ``scope`` = (sample ID, block ID) keeps only that block's labels.
    """
    batch = prepare_pack(text, given(rows), SYNTHETIC)
    output = observation_logits(forward, batch, observe_routing=True)
    labels = output.labels
    if scope is not None:
        sample_ids, blocks = batch.sample_ids[output.rows], batch.block_ids[output.rows]
        keep = (sample_ids == scope[0]) & (blocks == scope[1])
        labels = torch.where(keep, labels, IGNORE_INDEX)
    sums = masked_categorical_sums(output.logits, labels, output.weights)
    return reduce_masked_categorical([[sums]], policy=policy).loss, output.router_selections


def input_gradients(loss, rows):
    """Gradients of ``loss`` at ``rows``, with zeros where no derivative reaches them."""
    if not loss.requires_grad:
        return [torch.zeros_like(item) for item in rows]
    found = torch.autograd.grad(loss, rows, allow_unused=True)
    return [torch.zeros_like(r) if g is None else g for r, g in zip(rows, found, strict=True)]


def unit(seed, like):
    """A seeded random unit direction over all the rows together."""
    generator = torch.Generator().manual_seed(seed)
    parts = [torch.randn(item.shape, generator=generator, dtype=torch.float64) for item in like]
    norm = torch.cat([part.flatten() for part in parts]).norm()
    return [part / norm for part in parts]


def dot(first, second):
    return float(sum((a * b).sum() for a, b in zip(first, second, strict=True)))


def norm_of(gradients):
    return float(torch.cat([gradient.flatten() for gradient in gradients]).norm())


def central_difference(forward, text, rows, direction, routes, **options):
    """The loss's derivative along ``direction``, refused near a routing tie."""
    values = []
    for scale in (EPS, -EPS, EPS / 2, -EPS / 2):
        with torch.no_grad():
            moved = [item + scale * step for item, step in zip(rows, direction, strict=True)]
        values.append(objective(forward, text, moved, **options))
    # Away from routing ties: no MoE layer changes a selection at either end or midpoint.
    assert all(same_selections(routes, other) for _, other in values)
    return float(values[0][0] - values[1][0]) / (2 * EPS)


# Gate item 4: input-gradient magnitude and direction against central differences.


@pytest.mark.parametrize("policy", (REFERENCE_POLICY, GLOBAL_POLICY))
@pytest.mark.parametrize("scope", tuple(SCOPES))
def test_input_gradients_match_central_differences(scope, policy):
    # Three layers, so the routed layers at the observation rows also feed later attention.
    forward, model = native(num_hidden_layers=3)
    text = answer_text()
    rows = leaves(21)
    options = {"scope": SCOPES[scope], "policy": policy}
    if SCOPES[scope] is not None:
        batch = prepare_pack(text, given(rows), SYNTHETIC)
        blocks = [
            (int(batch.sample_ids[r]), int(batch.block_ids[r])) for r in batch.supervised_rows
        ]
        assert blocks.count((0, 2)) == 1 and (0, 0) in blocks  # one row of a later block
    loss, routes = objective(forward, text, rows, **options)
    assert len(routes) == 2  # the first layer is dense, the other two are routed
    gradients = input_gradients(loss, rows)
    for gradient in gradients:
        assert gradient.dtype == torch.float64 and bool(torch.isfinite(gradient).all())
    every_row = [bool(gradient.ne(0).any(dim=1).all()) for gradient in gradients]
    if SCOPES[scope] is None:
        assert every_row == [True, True, True]
    else:
        # The later block's loss reaches every row of sample 0's two observations; sample 1's
        # rows are inactive for it and get an exact zero.
        assert every_row[:2] == [True, True] and not bool(gradients[2].any())
    norm = norm_of(gradients)
    along = central_difference(
        forward, text, rows, [g / norm for g in gradients], routes, **options
    )
    error = relative(norm, along)
    assert error < MAGNITUDE_TOL, f"magnitude error {error:.3e}"
    for seed in (1, 2, 3, 4):
        direction = unit(seed, rows)
        change = central_difference(forward, text, rows, direction, routes, **options)
        error = abs(dot(gradients, direction) - change) / norm
        assert error < DIRECTION_TOL, f"direction {seed}: error {error:.3e} of |g|"
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    forward.verify_frozen(full=True)


def cut(transform):
    """A shortcut for ``u2_observations._rows`` that applies ``transform`` to its result."""
    rows = u2_observations._rows

    def shortcut(batch, dtype, device):
        return transform(rows(batch, dtype, device))

    return shortcut


SHORTCUTS = {
    "a detached projection": lambda rows: rows.detach(),
    "a host snapshot copy": lambda rows: rows.detach().to("cpu", copy=True),
}


def test_a_detached_or_copied_projection_is_detected(monkeypatch):
    forward, _ = native(num_hidden_layers=3)
    text = answer_text()
    rows = leaves(21)
    loss, routes = objective(forward, text, rows)
    gradients = input_gradients(loss, rows)
    norm = norm_of(gradients)
    direction = [gradient / norm for gradient in gradients]
    along = central_difference(forward, text, rows, direction, routes)
    error = relative(dot(gradients, direction), along)
    assert error < MAGNITUDE_TOL
    for name, transform in SHORTCUTS.items():
        trial = leaves(21)
        with monkeypatch.context() as patch:
            patch.setattr(u2_observations, "_rows", cut(transform))
            value, _ = objective(forward, text, trial)
        assert torch.equal(value.detach(), loss.detach()), name  # same values, no derivative
        missed = relative(dot(input_gradients(value, trial), direction), along)
        assert missed > max(MISS, 10 * error), f"{name}: relative error only {missed:.3e}"


# Gate item 4: forbidden and inactive rows contribute no gradient.


def two_block_batch():
    """[obs A (2) | P N1a N1b N2a N2b C1a C1b C2a C2b | obs B (2) | text B (9) | padding (2)]."""
    text = text_pack(two_block_sample(10), two_block_sample(20), pad=2)
    first, second, third = leaves(22, counts=(2, 1, 1))
    observations = {
        10: (Observation(0, first, "spectrum"),),
        20: (Observation(0, second, "image"), Observation(0, third, "spectrum")),
    }
    return prepare_pack(text, observations, SYNTHETIC)


def literal_reach():
    """The rows each row may read through any number of layers, from literal tables alone."""
    literal = literal_two_block_visibility()
    allowed = torch.zeros((24, 24), dtype=torch.bool)
    allowed[2:11, 2:11] = literal
    allowed[13:22, 13:22] = literal
    allowed[0:11, 0:2] = True  # each valid row of a sample reads its observation rows
    allowed[11:22, 11:13] = True
    reach = allowed | torch.eye(24, dtype=torch.bool)  # residual paths
    for intermediate in range(24):  # boolean transitive closure
        reach |= reach[:, intermediate, None] & reach[intermediate, None, :]
    return reach


def input_support(forward, batch, monkeypatch, *, mask=None):
    """For each logit row, the rows whose input embedding gets a nonzero gradient from it."""
    embeddings = u2_observations.observation_embeddings
    captured = []

    def leaf(forward, batch):
        embeds = embeddings(forward, batch).detach().requires_grad_(True)
        captured.append(embeds)
        return embeds

    with monkeypatch.context() as patch:
        patch.setattr(u2_observations, "observation_embeddings", leaf)
        if mask is not None:
            patch.setattr(u2_native, "_additive_mask", mask)
        output = observation_logits(forward, batch)
    (embeds,) = captured
    generator = torch.Generator().manual_seed(43)
    support = {}
    for index, row in enumerate(output.rows.tolist()):
        cotangent = torch.randn(
            output.logits.shape[1], generator=generator, dtype=output.logits.dtype
        )
        scalar = (output.logits[index] * cotangent).sum()
        (gradient,) = torch.autograd.grad(scalar, embeds, retain_graph=True)
        support[row] = gradient.ne(0).any(dim=1)
    return support


def test_no_gradient_reaches_a_logit_from_a_forbidden_or_inactive_row(monkeypatch):
    # Three layers realize every path of this layout (none is longer than two hops).
    forward, _ = native(num_hidden_layers=3)
    batch = two_block_batch()
    reach = literal_reach()
    support = input_support(forward, batch, monkeypatch)
    assert sorted(support) == [3, 4, 5, 6, 14, 15, 16, 17]  # N1a..N2b of each sample
    for row, rows in support.items():
        # Exactly the reachable rows: no padding, other sample, later block or own clean copy.
        assert torch.equal(rows, reach[row]), row
    assert support[3].nonzero().flatten().tolist() == [0, 1, 2, 3, 4]  # obs A, P, N1
    assert support[5].nonzero().flatten().tolist() == [0, 1, 2, 5, 6, 7, 8]  # + C1, not C2
    assert support[16].nonzero().flatten().tolist() == [11, 12, 13, 16, 17, 18, 19]

    # Negative control: a leaked clean copy (N2 of sample A reading its own C2) is detected.
    additive = u2_native._additive_mask

    def leaky(allowed, dtype, device):
        leaked = allowed.clone()
        leaked[5:7, 9:11] = True
        return additive(leaked, dtype, device)

    leaked = input_support(forward, batch, monkeypatch, mask=leaky)
    assert [row for row in leaked if not torch.equal(leaked[row], reach[row])] == [5, 6]
    assert bool(leaked[5][9:11].all())
    forward.verify_frozen(full=True)


# Gate item 2: a deterministic positive control and padding invariance.


def logits_of(forward, text, rows):
    batch = prepare_pack(text, given(rows), SYNTHETIC)
    return observation_logits(forward, batch), batch


def test_each_evidence_row_moves_its_answer_logits_and_padding_moves_nothing(monkeypatch):
    forward, _ = native(num_hidden_layers=3)
    text = answer_text()
    rows = [item.detach() for item in leaves(21)]
    reference, batch = logits_of(forward, text, rows)
    owner = batch.sample_ids[reference.rows]
    supervised = reference.labels != IGNORE_INDEX
    generator = torch.Generator().manual_seed(40)
    for index, sample_id in enumerate((0, 0, 1)):
        own = owner == sample_id
        for row in range(rows[index].shape[0]):
            changed = [item.clone() for item in rows]
            noise = torch.randn(2048, generator=generator, dtype=torch.float64)
            changed[index][row] += 0.5 * noise
            output, _ = logits_of(forward, text, changed)
            moved = (output.logits - reference.logits).abs()
            # A supervised answer logit of its own sample moves (measured: by at least 0.10),
            # and no logit of the other sample moves at all.
            assert float(moved[own & supervised].max()) > 1e-3, (index, row)
            assert torch.equal(output.logits[~own], reference.logits[~own]), (index, row)

    # Only padding changes: noise in the padding rows' input embeddings, or more padding rows.
    embeddings = u2_observations.observation_embeddings

    def noisy_padding(forward, batch):
        embeds = embeddings(forward, batch)
        padding = (~batch.valid_mask).nonzero().flatten()
        assert padding.numel() == 2
        noise = torch.randn((2, 2048), generator=torch.Generator().manual_seed(41))
        return embeds.index_add(0, padding, 10 * noise.to(embeds.dtype))

    with monkeypatch.context() as patch:
        patch.setattr(u2_observations, "observation_embeddings", noisy_padding)
        output, _ = logits_of(forward, text, rows)
    assert torch.equal(output.logits, reference.logits)
    output, longer = logits_of(forward, answer_text(pad=5), rows)
    assert longer.length == batch.length + 3
    assert torch.equal(output.rows, reference.rows)
    assert torch.equal(output.logits, reference.logits)

    # Negative control: with one observation row dropped (sample 0's last image row zeroed
    # at the input), changing that row moves nothing, so the check above would fail.
    pack_rows = u2_observations._rows

    def dropped(batch, dtype, device):
        return pack_rows(batch, dtype, device).index_fill(0, torch.tensor([4]), 0.0)

    changed = [item.clone() for item in rows]
    changed[1][1] += 1.0
    with monkeypatch.context() as patch:
        patch.setattr(u2_observations, "_rows", dropped)
        kept, _ = logits_of(forward, text, rows)
        moved, _ = logits_of(forward, text, changed)
    assert not torch.equal(kept.logits, reference.logits)  # the drop itself is visible
    assert torch.equal(moved.logits, kept.logits)


# Gate item 2: one optimizer step through the trainer's parameter groups.


class Frontend(nn.Module):
    """A fixture frontend named like the model's: per-modality encoders and projectors.

    The spectrum encoder is trainable (a permitted unfrozen encoder); the image
    encoder and its scale buffer are frozen; both modalities share one
    projector; the sequence projector is trainable but inactive (the batch has
    no sequence evidence).
    """

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            encoders = {name: nn.Linear(16, 32, dtype=torch.float64) for name in SOURCES[:2]}
            shared = nn.Linear(32, 2048, dtype=torch.float64)
            sequence = nn.Linear(32, 2048, dtype=torch.float64)
        self.encoders = nn.ModuleDict(encoders)
        self.projectors = nn.ModuleDict({"spectrum": shared, "image": shared, "sequence": sequence})
        self.encoders["image"].requires_grad_(False)
        self.register_buffer("image_scale", torch.full((32,), 0.5, dtype=torch.float64))

    def forward(self, source, raw):
        features = self.encoders[source](raw)
        if source == "image":
            features = features * self.image_scale
        return self.projectors[source](features)


def raw_inputs():
    generator = torch.Generator().manual_seed(32)
    return [
        torch.randn((count, 16), generator=generator, dtype=torch.float64) for count in (3, 2, 2)
    ]


def frontend_objective(forward, text, frontend, raw):
    rows = [frontend(source, item) for source, item in zip(SOURCES, raw, strict=True)]
    return objective(forward, text, rows, policy=GLOBAL_POLICY)


def first_adamw_step(value, gradient, lr):
    """AdamW's first step, written out: decoupled decay, then bias-corrected moments.

    At step one ``m / (sqrt(v) + eps)`` reduces to ``g / (|g| + eps)``.
    """
    return value * (1 - lr * WEIGHT_DECAY) - lr * gradient / (gradient.abs() + ADAM_EPS)


def test_one_optimizer_step_trains_each_participating_module_and_nothing_else():
    forward, model = native(num_hidden_layers=3)
    text, raw, frontend = answer_text(), raw_inputs(), Frontend()
    encoder, frozen = frontend.encoders["spectrum"], frontend.encoders["image"]
    shared, inactive = frontend.projectors["spectrum"], frontend.projectors["sequence"]
    settings = SimpleNamespace(
        freeze_llm=True,
        freeze_vit=False,
        lr_connector=PROJECTOR_LR,
        lr_vit=ENCODER_LR,
        learning_rate=1.0,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer = _build_source_optimizer_for_resume(frontend, settings)
    # Shared parameters appear once in the optimizer, though the module lists them twice.
    aliases = [
        n for n, p in frontend.named_parameters(remove_duplicate=False) if p is shared.weight
    ]
    assert aliases == ["projectors.spectrum.weight", "projectors.image.weight"]
    listed = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(listed) == len(set(listed)) == 6
    groups = {g["name"]: (g["lr"], {id(p) for p in g["params"]}) for g in optimizer.param_groups}
    assert groups == {
        "encoder": (ENCODER_LR, {id(p) for p in encoder.parameters()}),
        "projector": (PROJECTOR_LR, {id(p) for m in (shared, inactive) for p in m.parameters()}),
    }

    # The shared projector's gradient is the sum of both modalities' contributions.
    untied = copy.deepcopy(frontend)
    untied.projectors["image"] = copy.deepcopy(untied.projectors["spectrum"])
    untied_loss, _ = frontend_objective(forward, text, untied, raw)
    untied_loss.backward()
    before = {name: value.clone() for name, value in frontend.state_dict().items()}
    frozen_state = {name: value.clone() for name, value in model.state_dict().items()}
    loss, routes = frontend_objective(forward, text, frontend, raw)
    assert torch.equal(loss.detach(), untied_loss.detach())
    loss.backward()
    for name in ("weight", "bias"):
        parts = [getattr(untied.projectors[m], name).grad for m in ("spectrum", "image")]
        assert all(bool(part.ne(0).any()) for part in parts)  # both modalities contribute
        # Same terms, another summation order: measured at most 1.7e-18 apart.
        torch.testing.assert_close(
            getattr(shared, name).grad, parts[0] + parts[1], rtol=0, atol=1e-16
        )

    # Finite, nonzero gradients in each participating trainable module; none elsewhere.
    for parameter in (*encoder.parameters(), *shared.parameters()):
        assert parameter.grad.dtype == torch.float64
        assert bool(torch.isfinite(parameter.grad).all()) and bool(parameter.grad.ne(0).any())
    assert all(p.grad is None for m in (frozen, inactive) for p in m.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    gradients = {
        name: p.grad.clone() for name, p in frontend.named_parameters() if p.grad is not None
    }
    assert sorted(gradients) == [
        "encoders.spectrum.bias",
        "encoders.spectrum.weight",
        "projectors.spectrum.bias",
        "projectors.spectrum.weight",
    ]

    optimizer.step()
    after = frontend.state_dict()
    for name, gradient in gradients.items():
        lr = ENCODER_LR if name.startswith("encoders.") else PROJECTOR_LR
        assert not torch.equal(after[name], before[name]), name  # a measured change
        # Rounding only (measured at most 1.4e-17): another order of the same operations.
        expected = first_adamw_step(before[name], gradient, lr)
        torch.testing.assert_close(after[name], expected, rtol=0, atol=1e-16)
    for name in ("projectors.image.weight", "projectors.image.bias"):  # the shared aliases
        assert torch.equal(after[name], after[name.replace("image", "spectrum")])
    unchanged = ("encoders.image.", "projectors.sequence.", "image_scale")
    for name in after:
        if name.startswith(unchanged):  # frozen, inactive and buffer state stays bitwise
            assert torch.equal(after[name], before[name]), name
    assert all(torch.equal(frozen_state[name], value) for name, value in model.state_dict().items())
    forward.verify_frozen(full=True)

    # The loss falls as the first-order change predicts. The rest is the curvature term,
    # which scales with the step (measured 2.1e-3 at these rates; a probe saw it fall from
    # 1.2e-2 to 3.1e-4 as one shared rate went from 1e-4 to 3e-6).
    stepped, stepped_routes = frontend_objective(forward, text, frontend, raw)
    assert same_selections(routes, stepped_routes)
    change = float(stepped.detach() - loss.detach())
    predicted = sum(float((g * (after[n] - before[n])).sum()) for n, g in gradients.items())
    assert change < 0 and predicted < 0
    assert relative(predicted, change) < 1e-2, (
        f"first-order error {relative(predicted, change):.3e}"
    )


# Precision: one cast at the input boundary.


def test_bf16_backbone_casts_fp32_rows_once_and_returns_fp32_gradients(monkeypatch):
    forward, model = native(torch.bfloat16)
    rows = leaves(21, dtype=torch.float32)
    embeddings = u2_observations.observation_embeddings
    captured = []

    def recorded(forward, batch):
        embeds = embeddings(forward, batch)
        captured.append(embeds.detach().clone())
        return embeds

    monkeypatch.setattr(u2_observations, "observation_embeddings", recorded)
    batch = prepare_pack(answer_text(), given(rows), SYNTHETIC)
    output = observation_logits(forward, batch)
    sums = masked_categorical_sums(output.logits, output.labels, output.weights)
    result = reduce_masked_categorical([[sums]], policy=GLOBAL_POLICY)
    assert output.logits.dtype == torch.bfloat16 and result.loss.dtype == torch.float32
    (embeds,) = captured
    assert embeds.dtype == torch.bfloat16
    # The FP32 rows, rounded once to BF16, sit at their rows; every text row, padding
    # included, is the frozen token embedding.
    projected = torch.cat([item.detach() for item in rows]).to(torch.bfloat16)
    assert torch.equal(embeds[batch.observation_rows], projected)
    table = model.model.word_embeddings.weight
    assert torch.equal(embeds[batch.text_rows], table[batch.input_ids[batch.text_rows]])
    result.loss.backward()
    for item in rows:
        assert item.grad.dtype == torch.float32 and bool(torch.isfinite(item.grad).all())
        assert bool(item.grad.ne(0).any(dim=1).all())
    assert all(p.grad is None for p in model.parameters())
    forward.verify_frozen(full=True)
