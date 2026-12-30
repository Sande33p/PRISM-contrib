"""DREAM expression route at decoder level: a mean over the eligible DNA rows, then the MLP head.

The task's route comes from ``STRUCTURED_TASK_ROUTES`` (``dream_expr`` ends in the
``dna_expression`` decoder). The factory's backend-preset block builds the pinned
``RegressionDecoder(input_dim=D, output_dim=1, pool="dna_span")`` with configured
training-split ``target_mean`` and ``target_std``. Expected values come from the pinned
decoder built directly with the same weights, from float64 oracles and from hand
computations written here, never from the decoder under test alone. CPU arithmetic runs
at two stand-in widths; the real widths (2,048 for U2, 5,120 for Nemotron) are built on
the meta device.

Fixture coverage only: synthetic hidden states, mock scalar labels and fixture
statistics; no Nucleotide Transformer weights, DREAM shards or backbone run. The pinned
decoder has no target mask, so "masked" here means rows outside the eligible spans
(text, structural markers, variant-only rows and padding), which must not reach the
pooled readout, the loss or the gradients. Contextual interactions through attention
belong to the backbone tests.
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf
from src.backends.execution import BackendIdentity
from src.decoders.factory import (
    CORE_DECODERS,
    EXTERNAL_DECODERS,
    DecoderConfigError,
    build_decoders,
    plan_decoders,
    plan_from_model_tree,
)
from src.decoders.regression import RegressionDecoder
from src.decoders.task_routes import (
    BACKENDS,
    INPUTS,
    STRUCTURED_TASK_ROUTES,
    TEXT_DECODER,
    TaskRoute,
    registry_name,
)
from src.decoders.types import DecoderCondition

pytestmark = pytest.mark.unit

TASK = "dream_expr"
ROUTE = STRUCTURED_TASK_ROUTES[TASK]
DECODER = ROUTE.decoder
KEY = f"decoder_configs.{DECODER}"
STAND_IN_WIDTHS = {"u2_native": 16, "nemotron_diffusion_14b": 24}
# Spec widths: U2 is 2,048 wide and Nemotron 5,120 wide.
REAL_WIDTHS = {"u2_native": 2048, "nemotron_diffusion_14b": 5120}
STATS = {"target_mean": 3.5, "target_std": 2.0}
TOL = {"rtol": 1e-5, "atol": 1e-6}
NAN, INF = float("nan"), float("inf")

# Per example: the length of its valid prefix and its eligible half-open spans. Every
# other row is text, a structural marker or padding. The spans are disjoint and unequal,
# and the last one runs into the padding.
SEQ_LEN = 12
LAYOUT = (
    (12, ((3, 7), (9, 11))),
    (8, ((2, 5), (6, 7))),
    (8, ((1, 4), (5, 12))),
)


def _identity(backend: str, width: int) -> BackendIdentity:
    name = registry_name(backend)
    return BackendIdentity(
        backend=name,
        preset=f"<{backend}-preset>",
        model_id=f"<{name}-model>",
        revision="<revision>",
        tokenizer_digest="sha256:" + "0" * 64,
        implementation_digest="sha256:" + "1" * 64,
        vocab_size=64,
        hidden_size=width,
        mask_token_id=60,
        eos_token_ids=(61,),
    )


def _block(**changes) -> dict:
    """The backend-preset options; a change to None drops that option."""
    block = {"output_dim": 1, "pool": "dna_span", **STATS}
    for name, value in changes.items():
        if value is None:
            block.pop(name, None)
        else:
            block[name] = value
    return block


def _plan(backend: str, width: int | None = None, block: dict | None = None):
    width = STAND_IN_WIDTHS[backend] if width is None else width
    return plan_decoders(
        ["text", DECODER],
        {DECODER: _block() if block is None else block},
        identity=_identity(backend, width),
    )


def _build(backend: str, width: int | None = None, block: dict | None = None):
    return build_decoders(_plan(backend, width, block))[DECODER]


def _eligible(layout=LAYOUT, seq_len: int = SEQ_LEN) -> torch.Tensor:
    """Independent oracle of the pooled rows: inside a span and inside the valid prefix."""
    rows = torch.zeros(len(layout), seq_len, dtype=torch.bool)
    for b, (valid, spans) in enumerate(layout):
        for start, end in spans:
            for t in range(start, end):
                if t < valid:
                    rows[b, t] = True
    return rows


def _condition(hidden: torch.Tensor, layout=LAYOUT, role: str = "dna", extra=None):
    batch, seq_len, _ = hidden.shape
    mask = torch.zeros(batch, seq_len, dtype=torch.long)
    for b, (valid, _) in enumerate(layout):
        mask[b, :valid] = 1
    spans = {role: [list(spans) for _, spans in layout]}
    spans.update(extra or {})
    return DecoderCondition(hidden_states=hidden, attention_mask=mask, modality_spans=spans)


def _hidden(width: int, seed: int = 0, batch: int = len(LAYOUT)) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, SEQ_LEN, width, generator=generator)


def _targets(seed: int = 1, batch: int = len(LAYOUT)) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 3.0 * torch.randn(batch, 1, generator=generator) + 7.0


def _oracle(decoder, hidden, eligible, targets=None, *, mean=None, std=None):
    """Float64 pooling, head and standardized MSE written from the formulas."""
    mean = STATS["target_mean"] if mean is None else mean
    std = STATS["target_std"] if std is None else std
    w1 = decoder.head[0].weight.detach().double()
    b1 = decoder.head[0].bias.detach().double()
    w2 = decoder.head[2].weight.detach().double()
    b2 = decoder.head[2].bias.detach().double()
    pooled = torch.stack(
        [hidden[b].detach().double()[eligible[b]].mean(dim=0) for b in range(hidden.shape[0])]
    )
    prediction = torch.relu(pooled @ w1.T + b1) @ w2.T + b2
    if targets is None:
        return pooled, prediction, None
    standardized = (targets.double() - mean) / std
    return pooled, prediction, ((prediction - standardized) ** 2).mean()


# ---------------------------------------------------------------- routes and widths


def test_the_task_route_ends_in_the_dna_expression_decoder():
    assert (ROUTE.input, ROUTE.task, ROUTE.decoder) == ("nt_2_5b", TASK, "dna_expression")
    assert ROUTE.structured
    TaskRoute(ROUTE.input, TASK, DECODER)


# Every other decoder the factory knows (the text decoder and the external regression
# decoder included) is a wrong route here.
OTHER_DECODERS = tuple(name for name in (*CORE_DECODERS, *EXTERNAL_DECODERS) if name != DECODER)


@pytest.mark.parametrize(
    ("input_path", "decoder"),
    [
        *[(ROUTE.input, other) for other in OTHER_DECODERS],
        *[(other, DECODER) for other in INPUTS if other != ROUTE.input],
    ],
)
def test_wrong_routes_are_refused(input_path, decoder):
    assert TEXT_DECODER in OTHER_DECODERS and "regression" in OTHER_DECODERS
    with pytest.raises(ValueError, match="structured route"):
        TaskRoute(input_path, TASK, decoder)


def test_other_tasks_cannot_borrow_the_dna_decoder():
    for task, route in STRUCTURED_TASK_ROUTES.items():
        if task != TASK:
            with pytest.raises(ValueError, match="structured route"):
                TaskRoute(route.input, task, DECODER)
    with pytest.raises(ValueError, match="structured route"):
        TaskRoute(ROUTE.input, "free_text_task", DECODER)


@pytest.mark.parametrize("backend", BACKENDS)
def test_factory_builds_the_pinned_dna_span_decoder(backend):
    width = STAND_IN_WIDTHS[backend]
    plan = _plan(backend)
    assert plan.width == width and plan.backend == registry_name(backend)
    assert plan.names == ("text", DECODER)
    spec = plan.spec(DECODER)
    assert spec.resolved == {
        "output_dim": 1,
        "pool": "dna_span",
        "target_mean": STATS["target_mean"],
        "target_std": STATS["target_std"],
    }
    decoders = build_decoders(plan)
    assert set(decoders) == {"text", DECODER}
    decoder = decoders[DECODER]
    assert type(decoder) is RegressionDecoder
    assert (decoder.input_dim, decoder.output_dim, decoder.pool) == (width, 1, "dna_span")
    assert (decoder.target_mean, decoder.target_std) == (STATS["target_mean"], STATS["target_std"])
    shapes = {name: tuple(p.shape) for name, p in decoder.named_parameters()}
    assert shapes == {
        "head.0.weight": (width, width),
        "head.0.bias": (width,),
        "head.2.weight": (1, width),
        "head.2.bias": (1,),
    }
    assert list(decoder.buffers()) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_tree_plans_the_same_decoder(backend):
    width = STAND_IN_WIDTHS[backend]
    tree = OmegaConf.create(
        {"output_decoders": ["text", DECODER], "decoder_configs": {DECODER: _block()}}
    )
    plan = plan_from_model_tree(tree, identity=_identity(backend, width))
    assert plan.spec(DECODER).resolved == _plan(backend).spec(DECODER).resolved
    assert plan.width == width


@pytest.mark.parametrize("backend", BACKENDS)
def test_real_widths_build_on_meta(backend):
    width = REAL_WIDTHS[backend]
    with torch.device("meta"):
        decoder = _build(backend, width)
    assert decoder.input_dim == width
    assert decoder.head[0].weight.shape == (width, width)
    assert decoder.head[2].weight.shape == (1, width)
    assert decoder.head[0].weight.device.type == "meta"


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrong_widths_are_refused(backend):
    width = STAND_IN_WIDTHS[backend]
    with pytest.raises(DecoderConfigError, match="disagrees with the backend hidden_size") as error:
        plan_decoders(
            ["text", DECODER],
            {DECODER: _block()},
            width=width + 8,
            identity=_identity(backend, width),
        )
    assert error.value.key == "width"
    decoder = _build(backend)
    with pytest.raises(ValueError, match=f"hidden_states width {width + 8} != input_dim {width}"):
        decoder.forward_condition(_condition(_hidden(width + 8)))
    other = next(STAND_IN_WIDTHS[name] for name in BACKENDS if name != backend)
    with pytest.raises(RuntimeError, match="size mismatch"):
        decoder.load_state_dict(_build(backend, other).state_dict())


# ---------------------------------------------------------------- configuration refusals


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("changes", "key", "message"),
    [
        ({"pool": "last"}, f"{KEY}.pool", "no fallback"),
        ({"pool": "mean"}, f"{KEY}.pool", "no fallback"),
        ({"pool": "max"}, f"{KEY}.pool", "must be one of"),
        ({"output_dim": 2}, f"{KEY}.output_dim", "must be integer 1"),
        ({"output_dim": 1.0}, f"{KEY}.output_dim", "must be integer 1"),
        ({"output_dim": True}, f"{KEY}.output_dim", "must be integer 1"),
        ({"target_mean": None}, f"{KEY}.target_mean", "training-split statistic"),
        ({"target_std": None}, f"{KEY}.target_std", "training-split statistic"),
        ({"target_mean": NAN}, f"{KEY}.target_mean", "finite number"),
        ({"target_mean": INF}, f"{KEY}.target_mean", "finite number"),
        ({"target_mean": True}, f"{KEY}.target_mean", "finite number"),
        ({"target_mean": "3.5"}, f"{KEY}.target_mean", "finite number"),
        ({"target_std": 0.0}, f"{KEY}.target_std", "finite positive number"),
        ({"target_std": -2.0}, f"{KEY}.target_std", "finite positive number"),
        ({"target_std": NAN}, f"{KEY}.target_std", "finite positive number"),
        ({"target_std": INF}, f"{KEY}.target_std", "finite positive number"),
        ({"horizon": 720}, f"{KEY}.horizon", "is not an option of this decoder"),
    ],
)
def test_backend_presets_refuse_fallbacks_and_bad_statistics(backend, changes, key, message):
    with pytest.raises(DecoderConfigError, match=message) as error:
        _plan(backend, block=_block(**changes))
    assert error.value.key == key


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["action", "regression"])
def test_backend_presets_refuse_the_action_decoder(backend, name):
    with pytest.raises(DecoderConfigError, match="is not supported on the") as error:
        plan_decoders(["text", name], {}, identity=_identity(backend, STAND_IN_WIDTHS[backend]))
    assert error.value.key == "output_decoders[1]"


@pytest.mark.parametrize("backend", BACKENDS)
def test_unlisted_outputs_cannot_be_configured(backend):
    width = STAND_IN_WIDTHS[backend]
    with pytest.raises(DecoderConfigError, match="not in output_decoders") as error:
        plan_decoders(["text"], {DECODER: _block()}, identity=_identity(backend, width))
    assert error.value.key == KEY


@pytest.mark.parametrize(
    "statistics",
    [{"target_std": 0.0}, {"target_std": -1.0}, {"target_std": NAN}, {"target_mean": INF}],
)
def test_pinned_decoder_refuses_bad_statistics(statistics):
    with pytest.raises(ValueError, match="must be a finite"):
        RegressionDecoder(input_dim=4, output_dim=1, pool="dna_span", **statistics)


# ---------------------------------------------------------------- forward values


@pytest.mark.parametrize("backend", BACKENDS)
def test_forward_matches_the_pinned_decoder_and_a_float64_oracle(backend):
    width = STAND_IN_WIDTHS[backend]
    torch.manual_seed(0)
    decoder = _build(backend)
    pinned = RegressionDecoder(input_dim=width, output_dim=1, pool="dna_span", **STATS)
    pinned.load_state_dict(decoder.state_dict())
    hidden, targets = _hidden(width), _targets()
    eligible = _eligible()

    prediction, loss = decoder.forward_condition(_condition(hidden), targets=targets)
    expected, expected_loss = pinned.forward_condition(_condition(hidden), targets=targets)
    assert prediction.shape == (len(LAYOUT), 1) and loss.shape == ()
    assert torch.isfinite(prediction).all() and torch.isfinite(loss)
    assert torch.equal(prediction, expected) and torch.equal(loss, expected_loss)

    _, oracle_prediction, oracle_loss = _oracle(decoder, hidden, eligible, targets)
    torch.testing.assert_close(prediction.double(), oracle_prediction, **TOL)
    torch.testing.assert_close(loss.double(), oracle_loss, **TOL)

    generated = decoder.generate_condition(_condition(hidden))
    mean, std = STATS["target_mean"], STATS["target_std"]
    torch.testing.assert_close(generated.double(), oracle_prediction * std + mean, **TOL)
    assert torch.equal(generated, pinned.generate_condition(_condition(hidden)))


def test_hand_computed_batch_of_one_with_paired_roles():
    """One example, two unequal disjoint reference spans, a variant span, offset and scale.

    Rows: 0 text, 1 marker, 2-3 reference, 4 marker, 5 variant only, 6 marker,
    7 reference, 8-9 padding (8 sits inside the second reference span).
    Pooled = ([1, 2] + [3, 4] + [5, 0]) / 3 = [3, 2]. With W1 = I and b1 = [0, -3] the
    ReLU gives [3, 0]; W2 = [0.5, 2] and b2 = -1 give the standardized prediction 0.5.
    The target 6 standardizes to (6 - 10) / 4 = -1, so the loss is (0.5 + 1)^2 = 2.25 and
    the prediction in original units is 0.5 * 4 + 10 = 12.
    """
    decoder = _build("u2_native", 2, _block(target_mean=10.0, target_std=4.0))
    with torch.no_grad():
        decoder.head[0].weight.copy_(torch.eye(2))
        decoder.head[0].bias.copy_(torch.tensor([0.0, -3.0]))
        decoder.head[2].weight.copy_(torch.tensor([[0.5, 2.0]]))
        decoder.head[2].bias.copy_(torch.tensor([-1.0]))
    rows = [
        [9.0, -9.0],
        [7.0, 7.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [7.0, 7.0],
        [100.0, -100.0],
        [7.0, 7.0],
        [5.0, 0.0],
        [50.0, 50.0],
        [50.0, 50.0],
    ]
    hidden = torch.tensor([rows], requires_grad=True)
    mask = torch.tensor([[1] * 8 + [0] * 2])
    spans = {"dna_reference": [[(2, 4), (7, 10)]], "dna_variant": [[(5, 6)]]}
    condition = DecoderCondition(hidden_states=hidden, attention_mask=mask, modality_spans=spans)

    prediction, loss = decoder.forward_condition(condition, targets=torch.tensor([[6.0]]))
    torch.testing.assert_close(prediction, torch.tensor([[0.5]]), **TOL)
    torch.testing.assert_close(loss, torch.tensor(2.25), **TOL)
    loss.backward()
    # dL/dprediction = 2 * (0.5 + 1) = 3; only the first hidden unit is active.
    torch.testing.assert_close(decoder.head[2].bias.grad, torch.tensor([3.0]), **TOL)
    torch.testing.assert_close(decoder.head[2].weight.grad, torch.tensor([[9.0, 0.0]]), **TOL)
    torch.testing.assert_close(decoder.head[0].bias.grad, torch.tensor([1.5, 0.0]), **TOL)
    torch.testing.assert_close(
        decoder.head[0].weight.grad, torch.tensor([[4.5, 3.0], [0.0, 0.0]]), **TOL
    )
    # Each of the three eligible rows gets dL/dpooled / 3 = [0.5, 0]; every other row none.
    expected_grad = torch.zeros(1, 10, 2)
    expected_grad[0, [2, 3, 7], 0] = 0.5
    torch.testing.assert_close(hidden.grad, expected_grad, **TOL)

    generated = decoder.generate_condition(condition)
    torch.testing.assert_close(generated, torch.tensor([[12.0]]), **TOL)
    assert (decoder.target_mean, decoder.target_std) == (10.0, 4.0)


def test_overlapping_spans_count_each_row_once():
    """The pooled rows are the union of an example's spans; an overlap counts once.

    The spans [1, 4) and [2, 6) cover rows 1-5. With each row's first feature equal to its
    index, the union mean is (1 + 2 + 3 + 4 + 5) / 5 = 3; counting the overlap twice would
    give 20 / 7. The head passes the first feature through, and the prediction in original
    units is 3 * 2 + 3.5 = 9.5.
    """
    decoder = _build("u2_native", 2)
    with torch.no_grad():
        decoder.head[0].weight.copy_(torch.eye(2))
        decoder.head[0].bias.zero_()
        decoder.head[2].weight.copy_(torch.tensor([[1.0, 0.0]]))
        decoder.head[2].bias.zero_()
    hidden = torch.stack([torch.arange(8.0), torch.ones(8)], dim=-1).unsqueeze(0)
    condition = DecoderCondition(
        hidden_states=hidden,
        attention_mask=torch.ones(1, 8, dtype=torch.long),
        modality_spans={"dna": [[(1, 4), (2, 6)]]},
    )
    prediction, _ = decoder.forward_condition(condition)
    torch.testing.assert_close(prediction, torch.tensor([[3.0]]), **TOL)
    torch.testing.assert_close(decoder.generate_condition(condition), torch.tensor([[9.5]]), **TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_excluded_rows_do_not_change_the_readout(backend):
    width = STAND_IN_WIDTHS[backend]
    torch.manual_seed(0)
    decoder = _build(backend)
    hidden, targets = _hidden(width), _targets()
    eligible = _eligible()
    variant = {"dna_variant": [[(0, 3)], [(0, 2), (7, 8)], [(4, 5)]]}
    prediction, loss = decoder.forward_condition(_condition(hidden, extra=variant), targets=targets)

    # Text, markers, variant-only rows and padding all change; eligible states stay fixed.
    noise = 50.0 * torch.randn(hidden.shape, generator=torch.Generator().manual_seed(9))
    changed = torch.where(eligible.unsqueeze(-1), hidden, hidden + noise)
    assert not torch.equal(changed, hidden)
    same_prediction, same_loss = decoder.forward_condition(
        _condition(changed, extra=variant), targets=targets
    )
    assert torch.equal(same_prediction, prediction) and torch.equal(same_loss, loss)

    # Positive control: one eligible row of the second example moves its prediction only.
    moved = hidden.clone()
    moved[1, 3] += 5.0
    moved_prediction, _ = decoder.forward_condition(_condition(moved, extra=variant))
    assert not torch.equal(moved_prediction[1], prediction[1].detach())
    assert torch.equal(moved_prediction[[0, 2]], prediction[[0, 2]].detach())


@pytest.mark.parametrize("backend", BACKENDS)
def test_decoder_loss_alone_trains_every_head_parameter(backend):
    width = STAND_IN_WIDTHS[backend]
    torch.manual_seed(0)
    decoder = _build(backend)
    hidden = _hidden(width).requires_grad_(True)
    eligible = _eligible()
    _, loss = decoder.forward_condition(_condition(hidden), targets=_targets())
    assert loss.requires_grad and torch.isfinite(loss) and loss > 0
    loss.backward()
    for name, parameter in decoder.named_parameters():
        assert parameter.requires_grad, name
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    row_grad = hidden.grad.abs().sum(dim=-1)
    assert torch.all(row_grad[~eligible] == 0)
    assert torch.all(row_grad[eligible] > 0)

    before = {name: p.detach().clone() for name, p in decoder.named_parameters()}
    torch.optim.SGD(decoder.parameters(), lr=0.1).step()
    for name, parameter in decoder.named_parameters():
        assert not torch.equal(parameter.detach(), before[name]), name


# ---------------------------------------------------------------- targets and spans


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(3,), (3, 2), (4, 1), (3, 1, 1), (1, 1)])
def test_targets_must_be_b_by_1(backend, shape):
    decoder = _build(backend)
    hidden = _hidden(STAND_IN_WIDTHS[backend])
    with pytest.raises(RuntimeError, match="Regression target shape"):
        decoder.forward_condition(_condition(hidden), targets=torch.zeros(shape))


@pytest.mark.parametrize("backend", BACKENDS)
def test_statistics_are_configured_not_fitted_on_the_batch(backend):
    width = STAND_IN_WIDTHS[backend]
    torch.manual_seed(0)
    decoder = _build(backend)
    hidden, eligible = _hidden(width), _eligible()
    for seed, scale, offset in ((1, 1.0, 0.0), (2, 40.0, -300.0)):
        generator = torch.Generator().manual_seed(seed)
        targets = scale * torch.randn(len(LAYOUT), 1, generator=generator) + offset
        _, loss = decoder.forward_condition(_condition(hidden), targets=targets)
        _, _, configured = _oracle(decoder, hidden, eligible, targets)
        mean, std = targets.mean().item(), targets.std().item()
        _, _, fitted = _oracle(decoder, hidden, eligible, targets, mean=mean, std=std)
        torch.testing.assert_close(loss.double(), configured, **TOL)
        assert not torch.isclose(loss.double(), fitted)
        assert (decoder.target_mean, decoder.target_std) == (
            STATS["target_mean"],
            STATS["target_std"],
        )
    assert set(decoder.state_dict()) == {
        "head.0.weight",
        "head.0.bias",
        "head.2.weight",
        "head.2.bias",
    }


@pytest.mark.parametrize(
    ("spans", "message"),
    [
        ({}, r"requires modality_spans\['dna'\]"),
        ({"dna_variant": [[(1, 3)], [(1, 3)]]}, r"requires modality_spans\['dna'\]"),
        ({"text": [[(0, 4)], [(0, 4)]]}, r"requires modality_spans\['dna'\]"),
        ({"dna": [[(1, 3)]]}, r"requires modality_spans\['dna'\]"),
        ({"dna": [[(1, 3)], []]}, "no valid DNA tokens for batch item 1"),
        ({"dna": [[(1, 3)], [(9, 12)]]}, "no valid DNA tokens for batch item 1"),
        ({"dna": [[(5, 2)], [(1, 3)]]}, "no valid DNA tokens for batch item 0"),
        ({"dna_reference": [[(1, 3)], [(4, 4)]]}, "no valid DNA tokens for batch item 1"),
    ],
)
def test_missing_or_empty_eligible_spans_are_refused(spans, message):
    decoder = _build("u2_native")
    hidden = _hidden(STAND_IN_WIDTHS["u2_native"], batch=2)
    mask = torch.ones(2, SEQ_LEN, dtype=torch.long)
    mask[1, 8:] = 0
    condition = DecoderCondition(hidden_states=hidden, attention_mask=mask, modality_spans=spans)
    with pytest.raises(ValueError, match=message):
        decoder.forward_condition(condition, targets=torch.zeros(2, 1))
    with pytest.raises(ValueError, match=message):
        decoder.generate_condition(condition)
