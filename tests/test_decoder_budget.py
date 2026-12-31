"""Decoder memory budgets: hand counts and meta-device constructions as oracles.

The budgets are closed forms. Each test checks them against an independent
source: arithmetic written out here, or the real PR #21 module built on the meta
device (shapes only, no storage) at the two real widths, 2,048 (OLMo and U2) and
5,120 (Nemotron).
"""

from __future__ import annotations

import pytest
import torch
from src.connectors.alm_bridge import AtomsMapperProducerConsumer
from src.decoders.budget import (
    ADAM_OPTIMIZERS,
    ParameterShape,
    decoder_budget,
    decoder_parameter_shapes,
    plan_budget,
)
from src.decoders.factory import DecoderSpec, plan_decoders
from src.decoders.mattergen_backend import MatterGenBackend
from src.decoders.regression import RegressionDecoder
from src.decoders.time_series import TimeSeriesDecoder

pytestmark = pytest.mark.unit

REAL_WIDTHS = (2048, 5120)

FORECAST = {
    "readout": {"type": "pool", "layers": "final", "pool": "last"},
    "bridge": {"type": "identity"},
    "generator": {
        "type": "linear_quantile",
        "horizon": 720,
        "num_vars": 10,
        "quantiles": [0.1, 0.5, 0.9],
    },
}
DNA = {"output_dim": 1, "pool": "dna_span", "target_mean": 11.146762, "target_std": 2.370940}
CRYSTAL = {
    "atom_token_ids": list(range(50298, 50306)),
    "context_tokens": 128,
    "ipa_init_mode": "C",
    "ipa_c_scale": 0.001,
    "bridge_out_proj_init_std": 0.0,
}


def _plan(width: int):
    return plan_decoders(
        ["text", "time_series", "dna_expression", "crystal"],
        {"time_series": FORECAST, "dna_expression": DNA, "crystal": CRYSTAL},
        width=width,
    )


def _bridge_hand_count(width: int, d: int = 512, source: int = 136, queries: int = 16) -> int:
    """Count AtomsMapperProducerConsumer parameters by hand (two blocks, MLP ratio 4)."""
    layer_norm = 2 * d
    attention = (3 * d * d + 3 * d) + (d * d + d)
    mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)
    block = 4 * layer_norm + 2 * attention + mlp
    return (
        (width * d + d)  # in_proj
        + source * d  # pos_emb
        + 2 * d  # type_emb
        + queries * d  # query_emb
        + 2 * block
        + layer_norm  # final_ln
        + (d * d + d)  # out_proj
        + (d * 2 + 2)  # dir_head
        + d  # dir_proto
    )


def test_forecast_head_budget_at_nemotron_width_matches_the_hand_count():
    budget = decoder_budget(_plan(5120).spec("time_series"), 5120)
    # 720 steps x 10 variables x 3 quantiles = 21,600 outputs from D = 5,120.
    assert budget.num_parameters == 5120 * 21600 + 21600 == 110_613_600
    assert budget.trainable_parameters == 110_613_600
    assert budget.weight_bytes == 442_454_400
    assert budget.gradient_bytes == 442_454_400
    # AdamW keeps two FP32 moments per trainable parameter.
    assert budget.optimizer_bytes == 884_908_800
    assert budget.total_bytes == 1_769_817_600 == 4 * budget.weight_bytes
    assert budget.dtype == "float32" and budget.optimizer == "adamw"
    assert budget.scope == "decoder" and budget.excluded == ()


@pytest.mark.parametrize(
    ("width", "forecast", "dna", "bridge"),
    [
        (2048, 44_258_400, 4_198_401, 9_803_266),
        (5120, 110_613_600, 26_224_641, 11_376_130),
    ],
)
def test_plan_budget_matches_hand_counts_at_both_real_widths(width, forecast, dna, bridge):
    budgets = plan_budget(_plan(width))
    assert list(budgets) == ["text", "time_series", "dna_expression", "crystal"]
    assert budgets["text"].num_parameters == 0 and budgets["text"].total_bytes == 0
    assert budgets["time_series"].num_parameters == width * 720 * 10 * 3 + 720 * 10 * 3 == forecast
    # Linear(D, D) + Linear(D, 1) holds (D + 1) ** 2 parameters.
    assert budgets["dna_expression"].num_parameters == (width + 1) ** 2 == dna
    assert budgets["crystal"].num_parameters == _bridge_hand_count(width) == bridge
    for name in ("time_series", "dna_expression", "crystal"):
        item = budgets[name]
        assert item.width == width
        assert item.total_bytes == 16 * item.num_parameters  # 4 + 4 + 2 * 4 bytes


def test_budget_shapes_match_meta_device_modules_at_both_real_widths():
    for width in REAL_WIDTHS:
        plan = _plan(width)
        with torch.device("meta"):
            forecast = TimeSeriesDecoder(d_model=width, **FORECAST)
            dna = RegressionDecoder(input_dim=width, output_dim=1, pool="dna_span")
        backend = MatterGenBackend(conditioning_dim=width, context_tokens=128, num_atom_tokens=8)
        with torch.device("meta"):
            # The keyword mapping MatterGenBackend uses when it loads the checkpoint.
            bridge = AtomsMapperProducerConsumer(
                hidden_dim=backend.conditioning_dim,
                out_dim=backend.hidden_dim,
                num_queries=backend.num_queries,
                depth=backend.bridge_depth,
                n_heads=backend.bridge_heads,
                source_len=backend.source_len,
                n_context=backend.context_tokens,
                out_proj_init_std=backend.bridge_out_proj_init_std,
            )
        for name, module in (
            ("time_series", forecast),
            ("dna_expression", dna),
            ("crystal", bridge),
        ):
            shapes, _ = decoder_parameter_shapes(plan.spec(name), width)
            expected = {key: tuple(value.shape) for key, value in module.named_parameters()}
            assert {item.name: item.shape for item in shapes} == expected, (name, width)
            assert all(item.trainable for item in shapes)


def test_bfloat16_parameters_keep_fp32_adam_moments():
    spec = _plan(2048).spec("dna_expression")
    budget = decoder_budget(spec, 2048, dtype=torch.bfloat16)
    count = 4_198_401
    assert budget.dtype == "bfloat16"
    assert budget.weight_bytes == 2 * count
    assert budget.gradient_bytes == 2 * count
    assert budget.optimizer_bytes == 8 * count
    assert budget.total_bytes == 12 * count
    assert decoder_budget(spec, 2048, dtype="bf16").total_bytes == 12 * count
    assert decoder_budget(spec, 2048, dtype="FP32").total_bytes == 16 * count


def test_no_optimizer_counts_weights_and_gradients_only():
    budget = decoder_budget(_plan(2048).spec("time_series"), 2048, optimizer=None)
    assert budget.optimizer is None and budget.optimizer_bytes == 0
    assert budget.total_bytes == 8 * 44_258_400
    assert (
        decoder_budget(_plan(2048).spec("time_series"), 2048, optimizer="Adam").optimizer == "adam"
    )
    assert ADAM_OPTIMIZERS == ("adam", "adamw")


def test_crystal_budget_names_what_it_leaves_out():
    budget = decoder_budget(_plan(2048).spec("crystal"), 2048)
    assert budget.scope == "mattergen_bridge"
    assert len(budget.excluded) == 2
    assert any("CSP core" in item for item in budget.excluded)
    assert any("adapters" in item for item in budget.excluded)


@pytest.mark.parametrize("width", [24, 40])
def test_small_widths_follow_the_same_closed_forms(width):
    # A second small width exposes constants hard-coded for 2,048 or 5,120.
    budgets = plan_budget(_plan(width))
    assert budgets["time_series"].num_parameters == width * 21600 + 21600
    assert budgets["dna_expression"].num_parameters == (width + 1) ** 2
    assert budgets["crystal"].num_parameters == _bridge_hand_count(width)
    assert budgets["dna_expression"].gradient_bytes == 4 * (width + 1) ** 2
    assert ParameterShape("head.weight", (3, width)).numel == 3 * width


@pytest.mark.parametrize("dtype", [torch.int8, torch.int64, "int8", "double", 3])
def test_bad_dtype_is_rejected(dtype):
    with pytest.raises(ValueError, match="dtype"):
        decoder_budget(_plan(24).spec("time_series"), 24, dtype=dtype)


def test_unknown_optimizer_is_rejected():
    with pytest.raises(ValueError, match="optimizer"):
        decoder_budget(_plan(24).spec("time_series"), 24, optimizer="sgd")


@pytest.mark.parametrize("name", ["image", "geometry", "graph"])
def test_legacy_heads_have_no_closed_form(name):
    with pytest.raises(ValueError, match="no closed-form budget"):
        decoder_parameter_shapes(DecoderSpec(name), 24)
