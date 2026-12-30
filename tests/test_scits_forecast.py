"""SciTS forecast route at decoder level: the linear quantile head over the last valid row.

The decoder comes from the factory's backend-preset block: nested options, the last
valid final-layer row, an identity bridge at width ``D`` and the ``linear_quantile``
generator with horizon 720, 10 variables and quantiles [0.1, 0.5, 0.9], so the head
maps ``D -> 21,600``. Expected values come from float64 oracles and hand computations
written here, never from the decoder under test. CPU arithmetic runs at two stand-in
widths; the real widths (2,048 for U2, 5,120 for Nemotron) are built on the meta
device, and the composed OLMo omnimodal preset runs once on CPU at 2,048.

Fixture coverage only: no Intern-S2-397B weights, SciTS shards or backbone run. The
pinned decoder returns ``(quantiles, loss)`` and exposes no valid-cell count, so the
empty case checks a finite, graph-connected zero and the oracle's zero count.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from src.backends.execution import BackendIdentity
from src.config import ModelConfig
from src.decoders.factory import (
    DecoderConfigError,
    build_decoders,
    plan_decoders,
    plan_from_model_tree,
)
from src.decoders.time_series import TimeSeriesDecoder
from src.decoders.types import DecoderCondition
from src.encoders.time_series import TimeSeriesEncoder
from src.model import UnifiedTransformer

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
HORIZON, NUM_VARS = 720, 10
QUANTILES = (0.1, 0.5, 0.9)
STAND_IN_WIDTHS = (16, 24)
BACKEND_WIDTHS = (("u2_native", 16), ("nemotron_diffusion", 24))
REAL_WIDTHS = (("u2_native", 2048), ("nemotron_diffusion", 5120))
TOL = {"rtol": 1e-5, "atol": 1e-6}
NAN, INF = float("nan"), float("inf")


def _identity(backend: str, width: int) -> BackendIdentity:
    return BackendIdentity(
        backend=backend,
        preset=f"<{backend}-preset>",
        model_id=f"<{backend}-model>",
        revision="<revision>",
        tokenizer_digest="sha256:" + "0" * 64,
        implementation_digest="sha256:" + "1" * 64,
        vocab_size=64,
        hidden_size=width,
        mask_token_id=60,
        eos_token_ids=(61,),
    )


def _forecast_block(width: int) -> dict:
    return {
        "readout": {"type": "pool", "layers": "final", "pool": "last"},
        "bridge": {"type": "identity", "output_dim": width},
        "generator": {
            "type": "linear_quantile",
            "horizon": HORIZON,
            "num_vars": NUM_VARS,
            "quantiles": list(QUANTILES),
        },
    }


def _plan(width: int, backend: str = "u2_native"):
    # ModelConfig's shorter defaults are passed on purpose: the backend path must ignore them.
    return plan_decoders(
        ["text", "time_series"],
        {"time_series": _forecast_block(width)},
        identity=_identity(backend, width),
        ts_forecast_horizon=ModelConfig.ts_forecast_horizon,
        ts_variates=ModelConfig.ts_variates,
    )


def _decoder(width: int, backend: str = "u2_native", seed: int = 0) -> TimeSeriesDecoder:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        decoder = build_decoders(_plan(width, backend))["time_series"]
    assert isinstance(decoder, TimeSeriesDecoder)
    return decoder


# Holes in every row, and a last valid index that is not the last physical row.
RAGGED_MASK = torch.tensor([[1, 1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1], [0, 1, 1, 0, 1, 0, 0]])
LAST_VALID = (3, 6, 4)


def _ragged_condition(width: int, seed: int) -> DecoderCondition:
    """Random valid rows; padded rows hold large values and one NaN row."""
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(3, RAGGED_MASK.shape[1], width, generator=generator)
    garbage = 1.0e4 * torch.randn(hidden.shape, generator=generator)
    hidden = torch.where(RAGGED_MASK.bool().unsqueeze(-1), hidden, garbage)
    hidden[0, 5] = NAN
    return DecoderCondition(hidden, RAGGED_MASK.clone())


def _oracle_quantiles(hidden, last, weight, bias) -> torch.Tensor:
    """Float64 head over the last valid rows, viewed as (B, H, V, Q) in row-major order."""
    pooled = torch.stack([hidden[row, index] for row, index in enumerate(last)]).double()
    flat = pooled @ weight.detach().double().T + bias.detach().double()
    return flat.reshape(len(last), HORIZON, NUM_VARS, len(QUANTILES))


def _naive_pinball(prediction, target, mask) -> tuple[float, int]:
    """Average max(q*e, (q-1)*e) over quantiles per valid cell, then over valid cells."""
    values, predicted = target.tolist(), prediction.tolist()
    valid = None if mask is None else mask.tolist()
    total, count = 0.0, 0
    batch, horizon, variates = target.shape
    for b, h, v in itertools.product(range(batch), range(horizon), range(variates)):
        value = values[b][h][v]
        if not math.isfinite(value) or (valid is not None and not valid[b][h][v]):
            continue
        cell = 0.0
        for k, level in enumerate(QUANTILES):
            error = value - predicted[b][h][v][k]
            cell += max(level * error, (level - 1.0) * error)
        total += cell / len(QUANTILES)
        count += 1
    return (total / count if count else 0.0), count


def _naive_pinball_grad(prediction, target, mask) -> torch.Tensor:
    """d loss / d prediction from the pinball subgradient, for inputs without ties."""
    _, count = _naive_pinball(prediction, target, mask)
    grad = torch.zeros(prediction.shape, dtype=torch.float64)
    batch, horizon, variates = target.shape
    for b, h, v in itertools.product(range(batch), range(horizon), range(variates)):
        value = float(target[b, h, v])
        if not math.isfinite(value) or (mask is not None and not bool(mask[b, h, v])):
            continue
        for k, level in enumerate(QUANTILES):
            error = value - float(prediction[b, h, v, k])
            assert error != 0.0, "the hand example avoids pinball ties"
            grad[b, h, v, k] = (-level if error > 0 else 1.0 - level) / (count * len(QUANTILES))
    return grad


# ---------------------------------------------------------------- construction


@pytest.mark.parametrize(("backend", "width"), BACKEND_WIDTHS)
def test_backend_block_builds_the_locked_forecast_route(backend, width):
    plan = _plan(width, backend)
    spec = plan.spec("time_series")
    assert spec.injected == ()  # no model-level horizon or variate count reaches the decoder
    assert ModelConfig.ts_forecast_horizon < HORIZON and ModelConfig.ts_variates < NUM_VARS
    assert spec.resolved["head_shape"] == (HORIZON * NUM_VARS * len(QUANTILES), width)
    decoder = _decoder(width, backend)
    assert (decoder.head.out_features, decoder.head.in_features) == (21600, width)
    assert decoder.conditioning_contract() == {
        "schema_version": 1,
        "readout": {"type": "pool", "layers": "final", "pool": "last"},
        "bridge": {"type": "identity", "input_dim": width, "output_dim": width},
        "layout": {"type": "single_token"},
        "generator": {
            "type": "linear_quantile",
            "conditioning_dim": width,
            "horizon": HORIZON,
            "num_vars": NUM_VARS,
            "quantiles": list(QUANTILES),
        },
    }
    assert decoder.quantiles == QUANTILES and decoder.quantiles[decoder._median_idx] == 0.5
    assert [name for name, _ in decoder.named_parameters()] == ["head.weight", "head.bias"]


@pytest.mark.parametrize(("backend", "width"), REAL_WIDTHS)
def test_real_widths_resolve_the_fixed_bridge_and_head_on_meta(backend, width):
    with torch.device("meta"):
        decoder = build_decoders(_plan(width, backend))["time_series"]
    assert decoder.head.weight.shape == (21600, width) and decoder.head.bias.shape == (21600,)
    assert decoder.conditioning_contract()["bridge"]["output_dim"] == width
    # The original fixed bridge width of 2,048 only resolves on a 2,048-wide backend.
    block = _forecast_block(2048)
    if width == 2048:
        plan_decoders(["time_series"], {"time_series": block}, identity=_identity(backend, width))
    else:
        with pytest.raises(DecoderConfigError) as error:
            plan_decoders(
                ["time_series"], {"time_series": block}, identity=_identity(backend, width)
            )
        assert error.value.key == "decoder_configs.time_series.bridge.output_dim"


# ---------------------------------------------------------------- forward values


@pytest.mark.parametrize("width", STAND_IN_WIDTHS)
def test_forward_matches_the_float64_oracle_on_ragged_rows(width):
    decoder = _decoder(width, seed=width)
    condition = _ragged_condition(width, seed=width + 1)
    weight, bias = decoder.head.weight.detach(), decoder.head.bias.detach()
    prediction, loss = decoder.forward_condition(condition)
    assert loss is None and prediction.shape == (3, HORIZON, NUM_VARS, 3)
    expected = _oracle_quantiles(condition.hidden_states, LAST_VALID, weight, bias)
    torch.testing.assert_close(prediction.double(), expected, **TOL)
    # Hand index formula for the flat head: row (h * V + v) * Q + q.
    for b, (h, v, q) in itertools.product(range(3), ((0, 0, 0), (719, 9, 2), (357, 4, 1))):
        row = (h * NUM_VARS + v) * len(QUANTILES) + q
        state = condition.hidden_states[b, LAST_VALID[b]].tolist()
        value = sum(w * x for w, x in zip(weight[row].tolist(), state, strict=True))
        actual = float(prediction.detach()[b, h, v, q])
        assert actual == pytest.approx(value + float(bias[row]), rel=1e-5, abs=1e-6)
    median = decoder.generate_condition(condition)
    assert median.shape == (3, HORIZON, NUM_VARS)
    torch.testing.assert_close(median.double(), expected[..., 1], **TOL)

    # Every row other than the last valid one is excluded, including valid earlier rows.
    changed = condition.hidden_states.clone()
    for b, last in enumerate(LAST_VALID):
        others = [index for index in range(changed.shape[1]) if index != last]
        changed[b, others] = -7.0 * changed[b, others] + 3.0
    moved = decoder.forward_condition(DecoderCondition(changed, condition.attention_mask))[0]
    assert torch.equal(moved, prediction)
    # Negative control: changing a selected row changes that example only.
    changed[1, LAST_VALID[1]] += 1.0
    moved = decoder.forward_condition(DecoderCondition(changed, condition.attention_mask))[0]
    assert torch.equal(moved[[0, 2]], prediction[[0, 2]]) and not torch.equal(
        moved[1], prediction[1]
    )


def test_hand_computed_forecast_with_statistics_and_missing_cells():
    width = STAND_IN_WIDTHS[0]
    decoder = _decoder(width)
    with torch.no_grad():
        decoder.head.weight.zero_()
        decoder.head.weight[:, 0] = 0.5
        decoder.head.bias.copy_(torch.tensor([-1.0, 0.0, 1.0]).repeat(HORIZON * NUM_VARS))
    hidden = torch.zeros(2, 4, width)
    hidden[0, :, 0] = torch.tensor([9.0, -9.0, 2.0, 50.0])  # rows 0 and 2 valid: last is 2
    hidden[1, :, 0] = torch.tensor([4.0, 7.0, 1.0, -2.0])  # all valid: last is 3
    hidden.requires_grad_(True)
    mask = torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1]])
    # Normalized quantiles are 0.5 * x + (-1, 0, 1): example 0 (0, 1, 2), example 1 (-2, -1, 0).
    variables = torch.arange(NUM_VARS, dtype=torch.float32)
    mean = torch.stack((variables, -variables)).requires_grad_(True)
    scale = torch.stack((2.0 + 2.0 * (variables % 2), torch.full((NUM_VARS,), 0.5)))
    scale.requires_grad_(True)
    targets = torch.tensor(
        [[[3.0, NAN, 5.0], [0.2, 1.0, 4.4]], [[-1.25, -2.25, -3.25], [0.5, 0.0, INF]]]
    )
    target_mask = torch.tensor([[[1, 1, 1], [1, 0, 1]], [[1, 1, 1], [1, 1, 1]]], dtype=torch.bool)
    condition = DecoderCondition(hidden, mask)
    stats = {"history_mean": mean, "history_scale": scale}
    prediction, loss = decoder.forward_condition(condition, targets, target_mask, **stats)

    # Original units, scaled exactly once: example 0 is (0, 1, 2) * s_v + v with s_v = 2 or 4,
    # example 1 is (-2, -1, 0) * 0.5 - v.
    assert prediction.shape == (2, HORIZON, NUM_VARS, 3)
    assert prediction[0, 0, 0].tolist() == [0.0, 2.0, 4.0]
    assert prediction[0, 719, 1].tolist() == [1.0, 5.0, 9.0]
    assert prediction[1, 0, 3].tolist() == [-4.0, -3.5, -3.0]
    for v in range(NUM_VARS):
        step = 2.0 + 2.0 * (v % 2)
        assert torch.equal(
            prediction[0, :, v], torch.tensor([v, v + step, v + 2 * step]).expand(HORIZON, 3)
        )
        assert torch.equal(
            prediction[1, :, v], torch.tensor([-1.0 - v, -0.5 - v, -v]).expand(HORIZON, 3)
        )
    # Nine valid cells; per-cell quantile sums 0.45, 0.45, 0.65, 0.30, 3 x 1.45, 2.2, 3.7 = 12.1.
    assert loss.item() == pytest.approx(12.1 / 27, rel=1e-6)
    median = decoder.generate_condition(condition, **stats)
    torch.testing.assert_close(median, prediction[..., 1].detach(), rtol=0.0, atol=0.0)

    loss.backward()
    normalized_prediction = torch.tensor([[0.0, 1.0, 2.0], [-2.0, -1.0, 0.0]], dtype=torch.float64)
    normalized_prediction = normalized_prediction[:, None, None, :].expand(2, HORIZON, NUM_VARS, 3)
    normalized_targets = (
        targets.double() - mean.detach().double()[:, None, :3]
    ) / scale.detach().double()[:, None, :3]
    grad = _naive_pinball_grad(normalized_prediction, normalized_targets, target_mask)
    torch.testing.assert_close(decoder.head.bias.grad.double(), grad.sum(0).flatten(), **TOL)
    pooled = torch.tensor([2.0, -2.0], dtype=torch.float64)
    expected_column = (grad * pooled[:, None, None, None]).sum(0).flatten()
    torch.testing.assert_close(decoder.head.weight.grad[:, 0].double(), expected_column, **TOL)
    assert torch.count_nonzero(decoder.head.weight.grad[:, 1:]) == 0
    # Only the selected rows receive gradient; the statistics are detached inputs.
    assert torch.count_nonzero(hidden.grad[0, [0, 1, 3]]) == 0
    assert torch.count_nonzero(hidden.grad[1, :3]) == 0
    assert hidden.grad[0, 2, 0] != 0 and hidden.grad[1, 3, 0] != 0
    assert mean.grad is None and scale.grad is None

    # The statistics, not the target window, set the units: other windows leave predictions alone.
    for window in (targets[:, :1, :1], torch.zeros(2, HORIZON, NUM_VARS), None):
        again, _ = decoder.forward_condition(condition, window, None, **stats)
        assert torch.equal(again, prediction)


@pytest.mark.parametrize("statistics", [False, True], ids=["raw_units", "history_statistics"])
@pytest.mark.parametrize("target_shape", [(5, 4), (HORIZON, NUM_VARS)], ids=["short", "full"])
@pytest.mark.parametrize("width", STAND_IN_WIDTHS)
def test_masked_pinball_matches_a_naive_oracle(width, target_shape, statistics):
    decoder = _decoder(width, seed=width)
    condition = _ragged_condition(width, seed=width + 1)
    generator = torch.Generator().manual_seed(width + 2)
    horizon, variates = target_shape
    targets = 3.0 * torch.randn(3, horizon, variates, generator=generator) + 1.0
    targets[0, 0, 0] = NAN
    targets[1, -1, -1] = INF
    targets[2, 1, 0] = -INF
    target_mask = torch.rand(3, horizon, variates, generator=generator) > 0.3
    raw = _oracle_quantiles(
        condition.hidden_states, LAST_VALID, decoder.head.weight, decoder.head.bias
    )
    stats: dict[str, torch.Tensor] = {}
    if statistics:
        stats = {
            "history_mean": 2.0 * torch.randn(3, NUM_VARS, generator=generator),
            "history_scale": 3.0 * torch.rand(3, NUM_VARS, generator=generator) + 0.25,
        }
        mean, scale = stats["history_mean"].double(), stats["history_scale"].double()
        expected_prediction = raw * scale[:, None, :, None] + mean[:, None, :, None]
        oracle_targets = (targets.double() - mean[:, None, :variates]) / scale[:, None, :variates]
    else:
        expected_prediction, oracle_targets = raw, targets.double()
    expected_loss, count = _naive_pinball(raw, oracle_targets, target_mask)
    assert count > 0

    prediction, loss = decoder.forward_condition(condition, targets, target_mask, **stats)
    torch.testing.assert_close(prediction.double(), expected_prediction, **TOL)
    assert loss.item() == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    loss.backward()
    assert (
        torch.isfinite(decoder.head.weight.grad).all()
        and torch.isfinite(decoder.head.bias.grad).all()
    )

    # Short targets are padded without supervision: the unsupervised quantiles get no gradient.
    if target_shape != (HORIZON, NUM_VARS):
        bias_grad = decoder.head.bias.grad.view(HORIZON, NUM_VARS, len(QUANTILES))
        assert torch.count_nonzero(bias_grad[horizon:]) == 0
        assert torch.count_nonzero(bias_grad[:, variates:]) == 0
        assert torch.count_nonzero(bias_grad[:horizon, :variates]) > 0


@pytest.mark.parametrize("statistics", [False, True], ids=["raw_units", "history_statistics"])
@pytest.mark.parametrize("empty", ["all_masked", "all_missing"])
def test_empty_supervision_is_a_finite_connected_zero(empty, statistics):
    width = STAND_IN_WIDTHS[0]
    decoder = _decoder(width)
    condition = _ragged_condition(width, seed=3)
    targets = torch.randn(3, 4, 2, generator=torch.Generator().manual_seed(4))
    target_mask = torch.ones(3, 4, 2, dtype=torch.bool)
    if empty == "all_masked":
        target_mask = torch.zeros_like(target_mask)
    else:
        targets = torch.full_like(targets, NAN)
    stats = {}
    if statistics:
        stats = {
            "history_mean": torch.ones(3, NUM_VARS),
            "history_scale": torch.full((3, NUM_VARS), 2.0),
        }
    assert _naive_pinball(torch.zeros(3, HORIZON, NUM_VARS, 3), targets, target_mask) == (0.0, 0)
    _, loss = decoder.forward_condition(condition, targets, target_mask, **stats)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() == 0.0
    assert loss.requires_grad and loss.grad_fn is not None
    loss.backward()
    assert (
        decoder.head.weight.grad is not None and torch.count_nonzero(decoder.head.weight.grad) == 0
    )


# ---------------------------------------------------------------- rejections


def _rejection_inputs(case: str):
    targets, mask = torch.zeros(2, 4, 2), None
    if case == "horizon_721":
        targets = torch.zeros(2, HORIZON + 1, NUM_VARS)
    elif case == "variables_11":
        targets = torch.zeros(2, 4, NUM_VARS + 1)
    elif case == "batch_mismatch":
        targets = torch.zeros(3, 4, 2)
    elif case == "flat_target":
        targets = torch.zeros(2, 8)
    elif case == "mask_mismatch":
        mask = torch.ones(2, 4, 3, dtype=torch.bool)
    return targets, mask


REJECTED_TARGETS = ["horizon_721", "variables_11", "batch_mismatch", "flat_target", "mask_mismatch"]


@pytest.mark.parametrize("statistics", [False, True], ids=["raw_units", "history_statistics"])
@pytest.mark.parametrize("case", REJECTED_TARGETS)
def test_malformed_targets_are_rejected(case, statistics):
    decoder = _decoder(STAND_IN_WIDTHS[0])
    condition = DecoderCondition(torch.randn(2, 3, STAND_IN_WIDTHS[0]), torch.ones(2, 3))
    targets, mask = _rejection_inputs(case)
    stats = {"history_mean": torch.zeros(2, NUM_VARS), "history_scale": torch.ones(2, NUM_VARS)}
    if not statistics:
        name = "target mask shape" if case == "mask_mismatch" else "target shape"
        with pytest.raises(RuntimeError, match=name):
            decoder.forward_condition(condition, targets, mask)
    else:
        # The statistics path rejects the same inputs; some fail in its broadcasting first.
        with pytest.raises(RuntimeError):
            decoder.forward_condition(condition, targets, mask, **stats)
    # The full 720 x 10 window is accepted.
    _, loss = decoder.forward_condition(condition, torch.zeros(2, HORIZON, NUM_VARS))
    assert torch.isfinite(loss)


REJECTED_STATISTICS = {
    "mean_only": ({"history_mean": torch.zeros(2, NUM_VARS)}, "provided together"),
    "scale_only": ({"history_scale": torch.ones(2, NUM_VARS)}, "provided together"),
    "too_few_variables": (
        {
            "history_mean": torch.zeros(2, NUM_VARS - 1),
            "history_scale": torch.ones(2, NUM_VARS - 1),
        },
        "must have shape",
    ),
    "wrong_batch": (
        {"history_mean": torch.zeros(3, NUM_VARS), "history_scale": torch.ones(3, NUM_VARS)},
        "must have shape",
    ),
    "nan_mean": (
        {
            "history_mean": torch.tensor([[NAN] + [0.0] * 9] * 2),
            "history_scale": torch.ones(2, NUM_VARS),
        },
        "finite with positive scales",
    ),
    "inf_scale": (
        {
            "history_mean": torch.zeros(2, NUM_VARS),
            "history_scale": torch.tensor([[INF] + [1.0] * 9] * 2),
        },
        "finite with positive scales",
    ),
    "zero_scale": (
        {
            "history_mean": torch.zeros(2, NUM_VARS),
            "history_scale": torch.tensor([[1.0] * 9 + [0.0]] * 2),
        },
        "finite with positive scales",
    ),
    "negative_scale": (
        {"history_mean": torch.zeros(2, NUM_VARS), "history_scale": -torch.ones(2, NUM_VARS)},
        "finite with positive scales",
    ),
}


@pytest.mark.parametrize("case", sorted(REJECTED_STATISTICS))
def test_malformed_statistics_are_rejected(case):
    decoder = _decoder(STAND_IN_WIDTHS[0])
    condition = DecoderCondition(torch.randn(2, 3, STAND_IN_WIDTHS[0]), torch.ones(2, 3))
    stats, message = REJECTED_STATISTICS[case]
    with pytest.raises(ValueError, match=message):
        decoder.forward_condition(condition, torch.zeros(2, 4, 2), **stats)
    with pytest.raises(ValueError, match=message):
        decoder.generate_condition(condition, **stats)


def _model_statistics(decoder, mean, scale):
    inputs = {"time_series_history_mean": mean, "time_series_history_scale": scale}
    stub = SimpleNamespace(decoders={"time_series": decoder})
    return UnifiedTransformer._forecast_statistics_kwargs(stub, inputs)


def test_model_pads_absent_variables_with_neutral_statistics():
    width = STAND_IN_WIDTHS[1]
    decoder = _decoder(width, seed=5)
    generator = torch.Generator().manual_seed(6)
    mean = torch.randn(3, 3, generator=generator).requires_grad_(True)
    scale = (torch.rand(3, 3, generator=generator) + 0.5).requires_grad_(True)
    stats = _model_statistics(decoder, mean, scale)
    assert not stats["history_mean"].requires_grad and not stats["history_scale"].requires_grad
    assert torch.equal(stats["history_mean"][:, :3], mean.detach())
    assert torch.equal(stats["history_scale"][:, :3], scale.detach())
    assert torch.equal(stats["history_mean"][:, 3:], torch.zeros(3, NUM_VARS - 3))
    assert torch.equal(stats["history_scale"][:, 3:], torch.ones(3, NUM_VARS - 3))
    condition = _ragged_condition(width, seed=7)
    raw, _ = decoder.forward_condition(condition)
    scaled, _ = decoder.forward_condition(condition, **stats)
    # Absent variables keep the head's units; present ones are rescaled once.
    assert torch.equal(scaled[:, :, 3:], raw[:, :, 3:])
    expected = (
        raw[:, :, :3].double() * scale.detach().double()[:, None, :, None]
        + mean.detach().double()[:, None, :, None]
    )
    torch.testing.assert_close(scaled[:, :, :3].double(), expected, **TOL)

    for bad_mean, bad_scale, message in (
        (mean, None, "supplied together"),
        (None, scale, "supplied together"),
        (mean, torch.ones(3, 4), "do not match"),
        (torch.zeros(3), torch.ones(3), "do not match"),
        (torch.zeros(3, NUM_VARS + 1), torch.ones(3, NUM_VARS + 1), "do not match"),
    ):
        with pytest.raises(ValueError, match=message):
            _model_statistics(decoder, bad_mean, bad_scale)
    assert _model_statistics(decoder, None, None) == {}


# ---------------------------------------------------------------- statistics producer


def _naive_statistics(
    history: torch.Tensor, observed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per variable: mean and population std of finite observed cells; scale 1 if degenerate."""
    means, scales = [], []
    rows, columns = history.shape
    for column in range(columns):
        values = [
            float(history[row, column])
            for row in range(rows)
            if bool(observed[row, column]) and math.isfinite(float(history[row, column]))
        ]
        if not values:
            means.append(0.0)
            scales.append(1.0)
            continue
        mean = sum(values) / len(values)
        std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
        means.append(mean)
        scales.append(std if len(values) > 1 and std > 1e-6 else 1.0)
    return torch.tensor(means, dtype=torch.float64), torch.tensor(scales, dtype=torch.float64)


HISTORY = torch.tensor(
    [
        [1.0, 5.0, 2.0, NAN, 7.0, NAN],
        [3.0, 5.0, NAN, NAN, -1.0, NAN],
        [2.0, 5.0, 4.0, NAN, 4.0, 3.5],
        [10.0, 5.0, 6.0, NAN, 0.5, NAN],
    ]
)
OBSERVED = torch.tensor(
    [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1]],
    dtype=torch.bool,
)


def test_history_statistics_match_a_naive_per_variable_oracle():
    mean, scale = TimeSeriesEncoder.forecast_statistics(HISTORY, OBSERVED)
    expected_mean, expected_scale = _naive_statistics(HISTORY, OBSERVED)
    torch.testing.assert_close(mean.double(), expected_mean, **TOL)
    torch.testing.assert_close(scale.double(), expected_scale, **TOL)
    # Hand values: observed (1, 3, 2); a constant; (2, 6); all missing; (7, 4, 0.5); one value.
    assert mean[0].item() == pytest.approx(2.0) and scale[0].item() == pytest.approx(
        math.sqrt(2 / 3)
    )
    assert (mean[1].item(), scale[1].item()) == (5.0, 1.0)
    assert (mean[2].item(), scale[2].item()) == pytest.approx((4.0, 2.0))
    assert (mean[3].item(), scale[3].item()) == (0.0, 1.0)
    assert mean[4].item() == pytest.approx(23 / 6)
    assert (mean[5].item(), scale[5].item()) == (3.5, 1.0)
    empty_mean, empty_scale = TimeSeriesEncoder.forecast_statistics(torch.empty(0, 3))
    assert torch.equal(empty_mean, torch.zeros(3)) and torch.equal(empty_scale, torch.ones(3))


def test_loader_statistics_come_from_each_history_only():
    from src.data.collate import MultimodalCollator
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))

    wrapper = ModalityAwareWebDatasetWrapper.__new__(ModalityAwareWebDatasetWrapper)
    wrapper._primary_modality = "time_series"
    wrapper.tokenizer = Tokenizer()
    wrapper.max_length = 16

    def sample(history, observed, target):
        metadata = {
            "numerical_task": "forecasting",
            "history_value_channels": history.shape[1],
            "history_has_observation_mask": True,
        }
        series = torch.cat((history, observed.float()), dim=1)
        return {
            "time_series": series,
            "time_series_target": target,
            "text": "f",
            "metadata": metadata,
        }

    generator = torch.Generator().manual_seed(11)
    history_a, observed_a = HISTORY[:, :3], OBSERVED[:, :3]
    history_b = torch.tensor([[4.0, -2.0], [8.0, NAN], [0.0, 6.0]])  # a shorter, narrower history
    observed_b = torch.tensor([[1, 1], [1, 1], [1, 0]], dtype=torch.bool)
    target_a = torch.randn(4, 3, generator=generator)
    target_a[1, 2] = NAN
    target_b = torch.randn(2, 2, generator=generator)
    first = wrapper.transform_sample(sample(history_a, observed_a, target_a))
    other_window = 100.0 + 50.0 * torch.randn(HORIZON, 3, generator=generator)
    second = wrapper.transform_sample(sample(history_a, observed_a, other_window))
    third = wrapper.transform_sample(sample(history_b, observed_b, target_b))
    for key in ("time_series_history_mean", "time_series_history_scale"):
        assert torch.equal(first[key], second[key])  # independent of the target window
    for item, history, observed in ((first, history_a, observed_a), (third, history_b, observed_b)):
        expected_mean, expected_scale = _naive_statistics(history, observed)
        torch.testing.assert_close(item["time_series_history_mean"].double(), expected_mean, **TOL)
        torch.testing.assert_close(
            item["time_series_history_scale"].double(), expected_scale, **TOL
        )

    batch = MultimodalCollator(Tokenizer(), passthrough_time_series=True)([first, third])
    width = STAND_IN_WIDTHS[0]
    decoder = _decoder(width, seed=12)
    stats = _model_statistics(
        decoder, batch["time_series_history_mean"], batch["time_series_history_scale"]
    )
    mean, scale = stats["history_mean"].double(), stats["history_scale"].double()
    # Per example: example 1 has two variables, so its third and later variables are neutral.
    assert mean[1, 2:].tolist() == [0.0] * (NUM_VARS - 2) and scale[1, 2:].tolist() == [1.0] * (
        NUM_VARS - 2
    )
    hidden = torch.randn(2, 5, width, generator=generator)
    condition = DecoderCondition(hidden, torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]))
    targets, target_mask = batch["time_series_target"], batch["time_series_target_mask"]
    assert targets.shape == (2, 4, 3) and not target_mask[0, 1, 2] and not target_mask[1, 2:].any()
    prediction, loss = decoder.forward_condition(condition, targets, target_mask, **stats)
    raw = _oracle_quantiles(hidden, (2, 4), decoder.head.weight, decoder.head.bias)
    oracle_targets = (targets.double() - mean[:, None, :3]) / scale[:, None, :3]
    expected_loss, count = _naive_pinball(raw, oracle_targets, target_mask)
    assert count == 11 + 4
    assert loss.item() == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    expected = raw * scale[:, None, :, None] + mean[:, None, :, None]
    torch.testing.assert_close(prediction.double(), expected, **TOL)


# ---------------------------------------------------------------- composed preset


def test_composed_omnimodal_preset_forecasts_720_steps(monkeypatch, tmp_path):
    monkeypatch.setenv("PRISM_CSP_DIR", str(tmp_path / "csp"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "src" / "conf")):
        cfg = compose(config_name="config", overrides=["model=prism_olmo_1b_omnimodal"])
    # The fork's model-level default horizon is shorter than the preset's.
    assert ModelConfig().ts_forecast_horizon < HORIZON
    plan = plan_from_model_tree(cfg.model, width=2048)
    spec = plan.spec("time_series")
    assert spec.injected == () and spec.resolved["horizon"] == HORIZON
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        decoder = build_decoders(dataclasses.replace(plan, specs=(spec,)))["time_series"]
    hidden = torch.randn(1, 3, 2048, generator=torch.Generator().manual_seed(1))
    condition = DecoderCondition(hidden, torch.tensor([[1, 1, 0]]))
    prediction, _ = decoder.forward_condition(condition)
    assert prediction.shape == (1, HORIZON, NUM_VARS, 3)
    assert decoder.generate_condition(condition).shape == (1, HORIZON, NUM_VARS)
    expected = _oracle_quantiles(hidden, (1,), decoder.head.weight, decoder.head.bias)
    torch.testing.assert_close(prediction.double(), expected, **TOL)
