"""Matrix B: ModalityProjector settings crossed with both backend widths.

Fixture coverage. Every case builds the pinned ``ModalityProjector`` at a
stand-in width for each backend (32 for U2, 64 for Nemotron, the width of the
tiny released-architecture fixture) and runs a generic ragged input. Expected
values come from a float64 computation written here from the documented
formulas (exact GELU, each norm formula, the embedding placement), never from
the projector. Nemotron insertion runs the tiny released model and skips as
BLOCKED without ``PRISM_NEMOTRON_CODE_DIR``. Inserting ``ModalityProjector``
rows into native U2 belongs to another slice and is not tested here.

The real widths (2,048 and 5,120) are covered by meta-device construction of
every variant and one real CPU smoke case each, never by the full real-weight
Cartesian product.
"""

from __future__ import annotations

import copy
import itertools
import math
from pathlib import Path

import pytest
import src.model as model_module
import torch
from omegaconf import OmegaConf
from src.backends.execution import Example, Observation, Turn, combine_terms
from src.config import ModelConfig
from src.encoders.orb import CachedOrbV3Encoder
from src.modules.projector import ModalityProjector, RMSNorm
from torch import nn

pytestmark = pytest.mark.unit

CONF = Path(__file__).resolve().parents[1] / "src" / "conf"

# The five named capacity variants as (hidden_mult, num_layers), restated here.
VARIANTS = {"BASE": (1, 2), "W2X": (2, 2), "W4X": (4, 2), "D2X": (1, 4), "D4X": (1, 8)}
NORM_MODES = (
    "none",
    "layernorm",
    "rmsnorm",
    "l2_token",
    "l2_sequence",
    "scale_only",
    "match_text_stats",
    "match_text_elemstats",
)
EMBED_POSITIONS = ("before_norm", "after_norm", "none")
STAND_IN_WIDTHS = {"u2_native": 32, "nemotron_diffusion_14b": 64}
REAL_WIDTHS = {"u2_native": 2048, "nemotron_diffusion_14b": 5120}
# Modes whose output row depends only on its own input row.
ROW_LOCAL = ("none", "layernorm", "rmsnorm", "l2_token", "scale_only", "match_text_elemstats")
# l2_sequence averages token norms over every row of a sequence, padding included;
# match_text_stats standardizes token norms over the whole batch.
COUPLED = {"l2_sequence": "sequence", "match_text_stats": "batch"}
CRYSTAL_REJECTED = ("l2_sequence", "match_text_stats", "match_text_elemstats")
CRYSTAL_PERMITTED = tuple(mode for mode in NORM_MODES if mode not in CRYSTAL_REJECTED)
# Documented text statistics and clip range (the PR #21 defaults).
TEXT_NORM_MEAN, TEXT_NORM_STD = 0.25, 0.05
TEXT_ELEM_MEAN, TEXT_ELEM_STD = 0.0, 0.006
CLIP_MIN, CLIP_MAX = 0.1, 0.5
# The locked projector settings; only the destination width may change.
LOCKED = {
    "norm_mode": "l2_token",
    "target_norm": 0.25,
    "modality_embed_pos": "after_norm",
    "modality_embed_scale": 0.0055,
    "hidden_mult": 1,
    "num_layers": 2,
}
VARIANTS_KEYS = ("hidden_mult", "num_layers")
INPUT_DIM = 8
LENGTHS = (5, 3, 1)
CASES = list(itertools.product(STAND_IN_WIDTHS, VARIANTS, NORM_MODES, EMBED_POSITIONS))
NEMOTRON_CASES = [case[1:] for case in CASES if case[0] == "nemotron_diffusion_14b"]
TOL = {"rtol": 1e-5, "atol": 1e-6}
TOL64 = {"rtol": 1e-10, "atol": 1e-12}
JOINT_SFT = "nemotron_joint_sft"


# LayerNorm and RMSNorm rescale every row to unit RMS, so the FP32 rounding of
# the deeper and wider stacks is not shrunk as it is under the 0.25-norm modes.
# Measured over all 240 cases: at most 1.6e-6 beyond the relative tolerance
# (W4X and D4X at width 64); every other mode stays under 4.4e-7. The float64
# run of the same module checks those formulas at 1e-10.
TOL_UNIT_RMS = {"rtol": 1e-5, "atol": 5e-6}
CASE_IDS = ["-".join(case) for case in CASES]
NEMOTRON_IDS = ["-".join(case) for case in NEMOTRON_CASES]


def _projector(width, variant, mode, position, *, seed=0, input_dim=INPUT_DIM, **settings):
    """Build the pinned projector from a seeded global RNG, then perturb it.

    The projector draws its initial weights from the global RNG, so the
    construction runs inside ``fork_rng``. Zero biases, unit norm weights and
    the initial scale would hide a formula that ignores them, so every bias,
    norm weight and scale is moved away from its initial value with a seeded
    generator.
    """
    hidden_mult, num_layers = VARIANTS[variant]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        projector = ModalityProjector(
            input_dim,
            width,
            norm_mode=mode,
            modality_embed_pos=position,
            hidden_mult=hidden_mult,
            num_layers=num_layers,
            **settings,
        )
    generator = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        for name, parameter in projector.named_parameters():
            if name == "output_scale":
                parameter.mul_(1.5)
            elif name.endswith("bias") or name.startswith("final_norm"):
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    return projector


def _ragged_input(*, seed=0, input_dim=INPUT_DIM, lengths=LENGTHS, padding_seed=None):
    """Return ``[B, T, input_dim]`` features and the valid-row mask.

    Padding rows hold large garbage (from ``padding_seed``) that a row-local
    projector must ignore.
    """
    generator = torch.Generator().manual_seed(seed)
    batch, steps = len(lengths), max(lengths)
    features = torch.randn(batch, steps, input_dim, generator=generator)
    valid = torch.arange(steps)[None, :] < torch.tensor(lengths)[:, None]
    noise = torch.Generator().manual_seed(500 + (seed if padding_seed is None else padding_seed))
    garbage = 3.0 * torch.randn(batch, steps, input_dim, generator=noise) + 2.0
    return torch.where(valid[..., None], features, garbage), valid


def _gelu(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _linear_names(variant):
    hidden_mult, num_layers = VARIANTS[variant]
    if (hidden_mult, num_layers) == (1, 2):
        return ["fc1", "fc2"]
    return [f"layers.{2 * index}" for index in range(num_layers)]


def _norms(h):
    return torch.sqrt((h * h).sum(-1, keepdim=True))


def _oracle_normalize(h, mode, p):
    if mode == "none":
        return h
    if mode == "layernorm":
        mean = h.mean(-1, keepdim=True)
        variance = ((h - mean) ** 2).mean(-1, keepdim=True)
        return (h - mean) / torch.sqrt(variance + 1e-5) * p["final_norm.weight"] + p[
            "final_norm.bias"
        ]
    if mode == "rmsnorm":
        return h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6) * p["final_norm.weight"]
    if mode == "l2_token":
        return h / _norms(h).clamp(min=1e-6) * p["output_scale"]
    if mode == "l2_sequence":
        return h / _norms(h).mean(1, keepdim=True).clamp(min=1e-6) * p["output_scale"]
    if mode == "scale_only":
        return h * p["output_scale"]
    if mode == "match_text_stats":
        norms = _norms(h)
        flat = norms.flatten()
        mean = flat.mean()
        std = torch.sqrt(((flat - mean) ** 2).sum() / (flat.numel() - 1)).clamp(min=1e-6)
        target = ((norms - mean) / std * TEXT_NORM_STD + TEXT_NORM_MEAN).clamp(CLIP_MIN, CLIP_MAX)
        return h / norms.clamp(min=1e-6) * target
    if mode == "match_text_elemstats":
        width = h.shape[-1]
        mean = h.mean(-1, keepdim=True)
        std = torch.sqrt(((h - mean) ** 2).sum(-1, keepdim=True) / (width - 1)).clamp(min=1e-6)
        z = (h - mean) / std * TEXT_ELEM_STD + TEXT_ELEM_MEAN
        norms = _norms(z)
        low = CLIP_MIN / norms.clamp(min=1e-6)
        high = CLIP_MAX / norms.clamp(min=1e-6)
        return z * torch.where(norms < CLIP_MIN, low, torch.where(norms > CLIP_MAX, high, 1.0))
    raise AssertionError(mode)


def _oracle(projector, x, variant, mode, position):
    """Recompute the projector output in float64 from its parameters alone."""
    p = {name: value.detach().double() for name, value in projector.named_parameters()}
    h = x.detach().double()
    names = _linear_names(variant)
    for index, name in enumerate(names):
        h = h @ p[f"{name}.weight"].T + p[f"{name}.bias"]
        if index < len(names) - 1:
            h = _gelu(h)
    if position == "before_norm":
        h = h + p["modality_embedding"]
    h = _oracle_normalize(h, mode, p)
    if position == "after_norm":
        h = h + p["modality_embedding"]
    return h


def _expected_shapes(variant, input_dim, width, mode, position):
    hidden_mult, num_layers = VARIANTS[variant]
    if (hidden_mult, num_layers) == (1, 2):
        dims = [(width, input_dim), (width, width)]
    else:
        hidden = width * hidden_mult
        dims = [(hidden, input_dim)] + [(hidden, hidden)] * (num_layers - 2) + [(width, hidden)]
    shapes = {}
    for name, (rows, columns) in zip(_linear_names(variant), dims, strict=True):
        shapes[f"{name}.weight"] = (rows, columns)
        shapes[f"{name}.bias"] = (rows,)
    if mode == "layernorm":
        shapes["final_norm.weight"] = (width,)
        shapes["final_norm.bias"] = (width,)
    if mode == "rmsnorm":
        shapes["final_norm.weight"] = (width,)
    if mode in ("l2_token", "l2_sequence", "scale_only"):
        shapes["output_scale"] = (1,)
    if position != "none":
        shapes["modality_embedding"] = (1, 1, width)
    return shapes


def _normalized_part(projector, out, position):
    if position == "after_norm":
        return out - projector.modality_embedding.detach()
    return out


def _probe_loss(out, valid, *, seed=7):
    """A masked mean of a fixed random linear readout over valid rows only."""
    probe = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed))
    return (out * probe).sum(-1)[valid].mean()


def _assert_parameter_grads(projector):
    for name, parameter in projector.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().sum()) > 0.0, name


# ---------------------------------------------------------------- the 240 cases


def test_matrix_b_has_240_distinct_cases():
    assert len(CASES) == len(set(CASES)) == 240
    for backend in STAND_IN_WIDTHS:
        assert sum(case[0] == backend for case in CASES) == 120
    assert ModalityProjector.VARIANT_MAP == VARIANTS
    assert ModalityProjector.VALID_NORM_MODES == set(NORM_MODES)
    assert ModalityProjector.VALID_EMBED_POSITIONS == set(EMBED_POSITIONS)


@pytest.mark.parametrize(("backend", "variant", "mode", "position"), CASES, ids=CASE_IDS)
def test_matrix_b_case(backend, variant, mode, position):
    width = STAND_IN_WIDTHS[backend]
    projector = _projector(width, variant, mode, position)
    shapes = {name: tuple(p.shape) for name, p in projector.named_parameters()}
    assert shapes == _expected_shapes(variant, INPUT_DIM, width, mode, position)
    assert isinstance(
        projector.final_norm, {"layernorm": nn.LayerNorm, "rmsnorm": RMSNorm}.get(mode, type(None))
    )

    x, valid = _ragged_input()
    x.requires_grad_()
    out = projector(x)
    assert out.shape == (len(LENGTHS), max(LENGTHS), width)
    assert out.dtype == torch.float32

    # Values and normalization against the float64 oracle: the projector run in
    # float64 must agree tightly, the float32 run at the FP32 tolerance.
    expected = _oracle(projector, x, variant, mode, position)
    exact = copy.deepcopy(projector).double()(x.detach().double())
    torch.testing.assert_close(exact, expected, **TOL64)
    tolerance = TOL_UNIT_RMS if mode in ("layernorm", "rmsnorm") else TOL
    torch.testing.assert_close(out.detach().double(), expected, **tolerance)

    part = _normalized_part(projector, out.detach(), position)
    norms = part.norm(dim=-1)
    if mode == "l2_token":
        torch.testing.assert_close(norms, projector.output_scale.detach().expand_as(norms), **TOL)
    if mode == "l2_sequence":
        means = norms.mean(dim=1)
        torch.testing.assert_close(means, projector.output_scale.detach().expand_as(means), **TOL)
    if mode in ("match_text_stats", "match_text_elemstats"):
        assert float(norms.min()) >= CLIP_MIN - 1e-6
        assert float(norms.max()) <= CLIP_MAX + 1e-6

    # Mask behavior: change only the padding rows of the input.
    other, other_valid = _ragged_input(padding_seed=99)
    assert torch.equal(other_valid, valid) and torch.equal(other[valid], x.detach()[valid])
    moved = projector(other).detach()
    if mode in ROW_LOCAL:
        assert torch.equal(moved[valid], out.detach()[valid])
        for row, length in enumerate(LENGTHS):
            alone = projector(x.detach()[row : row + 1, :length]).detach()[0]
            torch.testing.assert_close(alone, out.detach()[row, :length], **TOL)
    elif COUPLED[mode] == "sequence":
        # The full-length row has no padding; padded rows see their own padding.
        assert torch.equal(moved[0], out.detach()[0])
        for row in (1, 2):
            assert not torch.allclose(moved[row][valid[row]], out.detach()[row][valid[row]])
    else:
        assert not torch.allclose(moved[0], out.detach()[0])

    loss = _probe_loss(out, valid)
    assert torch.isfinite(loss)
    loss.backward()
    _assert_parameter_grads(projector)
    padding_grad = x.grad[~valid]
    if mode in ROW_LOCAL:
        assert torch.equal(padding_grad, torch.zeros_like(padding_grad))
    else:
        assert float(padding_grad.abs().sum()) > 0.0


# ---------------------------------------------------------------- Nemotron insertion


@pytest.fixture(scope="module")
def nemotron_tiny(tmp_path_factory):
    """The tiny released-architecture Nemotron backend (hidden 64), or a BLOCKED skip."""
    from tests.nemotron_text_fixture import tiny_backend

    return tiny_backend(
        tmp_path_factory.mktemp("nemotron-tokenizer"),
        policy=JOINT_SFT,
        diffusion_coefficient=0.25,
        eps=0.002,
    )


@pytest.mark.parametrize(("variant", "mode", "position"), NEMOTRON_CASES, ids=NEMOTRON_IDS)
def test_matrix_b_rows_enter_the_tiny_nemotron_backend(nemotron_tiny, variant, mode, position):
    from tests.nemotron_text_fixture import expected_ids

    backend = nemotron_tiny
    width = STAND_IN_WIDTHS["nemotron_diffusion_14b"]
    projector = _projector(width, variant, mode, position)
    x, valid = _ragged_input()
    x.requires_grad_()
    out = projector(x)
    rows = [out[index, :length] for index, length in enumerate(LENGTHS)]
    examples = [
        Example(
            f"e{index}",
            (Turn("user", "hi"), Turn("assistant", "yo", True)),
            (Observation(0, piece, "generic"),),
        )
        for index, piece in enumerate(rows)
    ]
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(0))
    header = len(expected_ids("<s>", "<|im_start|>", "user\n"))
    for sequence, piece in zip(batch.payload.sequences, rows, strict=True):
        continuous = [segment for segment in sequence.segments if segment[2] is not None]
        assert len(continuous) == 1
        start, stop, found = continuous[0]
        assert found is piece
        assert (start, stop) == (header, header + piece.shape[0])
        assert sequence.token_ids[start:stop].tolist() == [-100] * piece.shape[0]

    objective = combine_terms(backend.training_terms(batch, rng=torch.Generator().manual_seed(1)))
    assert torch.isfinite(objective) and float(objective.detach()) > 0.0
    objective.backward()
    _assert_parameter_grads(projector)
    padding_grad = x.grad[~valid]
    if mode in ROW_LOCAL:
        # Only valid rows are inserted, so padding rows get no gradient.
        assert torch.equal(padding_grad, torch.zeros_like(padding_grad))
    else:
        assert float(padding_grad.abs().sum()) > 0.0
    for name, parameter in backend.module.named_parameters():
        assert parameter.grad is None, name


# ---------------------------------------------------------------- capacity knobs


@pytest.mark.parametrize("width", sorted(STAND_IN_WIDTHS.values()))
@pytest.mark.parametrize(("hidden_mult", "num_layers"), [(2, 3), (3, 2), (3, 3), (1, 3)])
def test_nondefault_hidden_mult_and_num_layers(width, hidden_mult, num_layers):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        projector = ModalityProjector(
            INPUT_DIM, width, norm_mode="l2_token", hidden_mult=hidden_mult, num_layers=num_layers
        )
    hidden = width * hidden_mult
    dims = [(hidden, INPUT_DIM)] + [(hidden, hidden)] * (num_layers - 2) + [(width, hidden)]
    linears = [module for module in projector.layers if isinstance(module, nn.Linear)]
    assert [tuple(module.weight.shape) for module in linears] == dims
    assert sum(isinstance(module, nn.GELU) for module in projector.layers) == num_layers - 1
    assert not hasattr(projector, "fc1")

    x, valid = _ragged_input(seed=4)
    h = x.double()
    for index, module in enumerate(linears):
        h = h @ module.weight.detach().double().T + module.bias.detach().double()
        if index < len(linears) - 1:
            h = _gelu(h)
    h = h / _norms(h).clamp(min=1e-6) * 0.25 + projector.modality_embedding.detach().double()
    torch.testing.assert_close(projector(x).detach().double(), h, **TOL)


@pytest.mark.parametrize(("hidden_mult", "num_layers"), [(1, 1), (0, 2), (1, 0)])
def test_invalid_capacity_knobs_keep_their_errors(hidden_mult, num_layers):
    with pytest.raises(ValueError, match="ModalityProjector"):
        ModalityProjector(INPUT_DIM, 32, hidden_mult=hidden_mult, num_layers=num_layers)


def test_base_variant_keeps_the_legacy_layout_and_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        projector = ModalityProjector(INPUT_DIM, 32, **LOCKED)
    # Checkpoints load by key, so the key set is the legacy layout.
    assert set(projector.state_dict()) == {
        "fc1.weight",
        "fc1.bias",
        "fc2.weight",
        "fc2.bias",
        "output_scale",
        "modality_embedding",
    }
    assert isinstance(projector.act, nn.GELU) and projector.act.approximate == "none"
    assert torch.equal(projector.fc1.bias, torch.zeros(32))
    assert torch.equal(projector.fc2.bias, torch.zeros(32))
    assert projector.output_scale.item() == pytest.approx(0.25)
    bound = math.sqrt(6.0 / (INPUT_DIM + 32))
    assert float(projector.fc1.weight.detach().abs().max()) <= bound


# ---------------------------------------------------------------- real widths


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_every_variant_builds_at_the_real_width_on_meta(backend, variant):
    width = REAL_WIDTHS[backend]
    settings = {key: value for key, value in LOCKED.items() if key not in VARIANTS_KEYS}
    hidden_mult, num_layers = VARIANTS[variant]
    with torch.device("meta"):
        projector = ModalityProjector(
            256, width, hidden_mult=hidden_mult, num_layers=num_layers, **settings
        )
    shapes = {name: tuple(p.shape) for name, p in projector.named_parameters()}
    assert shapes == _expected_shapes(variant, 256, width, "l2_token", "after_norm")
    hidden = width * hidden_mult
    linear = 256 * hidden + hidden + (num_layers - 2) * (hidden * hidden + hidden)
    linear += hidden * width + width
    assert sum(p.numel() for p in projector.parameters()) == linear + 1 + width


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
def test_locked_base_projector_runs_on_cpu_at_the_real_width(backend):
    width = REAL_WIDTHS[backend]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        projector = ModalityProjector(16, width, **LOCKED)
    x, valid = _ragged_input(seed=8, input_dim=16, lengths=(3, 1))
    out = projector(x)
    assert out.shape == (2, 3, width)
    part = _normalized_part(projector, out.detach(), "after_norm")
    torch.testing.assert_close(part.norm(dim=-1), torch.full((2, 3), 0.25), **TOL)
    loss = _probe_loss(out, valid)
    loss.backward()
    _assert_parameter_grads(projector)


# ---------------------------------------------------------------- model.py construction


class _EncoderStub(nn.Module):
    """Stands in for the text and time-series encoders; only ``hidden_dim`` is read."""

    def __init__(self, **kwargs):
        super().__init__()
        self.hidden_dim = 12


def _unified(monkeypatch, width, modalities, *, meta=True, **settings):
    monkeypatch.setattr(model_module, "TextEncoder", _EncoderStub)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _EncoderStub)
    config = ModelConfig(
        modalities=list(modalities),
        d_text=4,
        d_ts=4,
        d_model=width,
        num_heads=1,
        num_layers=1,
        num_experts=1,
        vocab_size=32,
        is_interleaved_qa="crystal" in modalities,
        **settings,
    )
    if meta:
        with torch.device("meta"):
            return model_module.UnifiedTransformer(config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        return model_module.UnifiedTransformer(config)


def _settings(projector):
    return {
        "norm_mode": projector.norm_mode,
        "target_norm": projector.target_norm,
        "modality_embed_pos": projector.modality_embed_pos,
        "modality_embed_scale": projector.modality_embed_scale,
        "hidden_mult": projector.hidden_mult,
        "num_layers": projector.num_layers,
    }


def _global_settings(settings):
    return {
        "projector_norm_mode": settings["norm_mode"],
        "projector_target_norm": settings["target_norm"],
        "projector_modality_embed_pos": settings["modality_embed_pos"],
        "projector_modality_embed_scale": settings["modality_embed_scale"],
        "projector_hidden_mult": settings["hidden_mult"],
        "projector_num_layers": settings["num_layers"],
    }


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
def test_time_series_projector_gets_only_the_capacity_knobs_by_default(monkeypatch, backend):
    width = REAL_WIDTHS[backend]
    settings = dict(LOCKED, hidden_mult=2, num_layers=3)
    model = _unified(monkeypatch, width, ["text", "time_series"], **_global_settings(settings))
    assert _settings(model.projectors["text"]) == settings
    # Legacy semantics: the time-series path keeps the constructor defaults for
    # everything except the capacity knobs unless it is overridden explicitly.
    assert _settings(model.projectors["time_series"]) == {
        "norm_mode": "layernorm",
        "target_norm": 0.25,
        "modality_embed_pos": "after_norm",
        "modality_embed_scale": 0.02,
        "hidden_mult": 2,
        "num_layers": 3,
    }
    linears = [m for m in model.projectors["time_series"].layers if isinstance(m, nn.Linear)]
    assert tuple(linears[0].weight.shape) == (2 * width, 12)
    assert tuple(linears[-1].weight.shape) == (width, 2 * width)


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
def test_explicit_time_series_overrides_reach_the_projector(monkeypatch, backend):
    width = REAL_WIDTHS[backend]
    override = {
        "norm_mode": "rmsnorm",
        "modality_embed_pos": "before_norm",
        "modality_embed_scale": 0.0055,
        "num_layers": 4,
    }
    model = _unified(
        monkeypatch,
        width,
        ["text", "time_series"],
        projector_norm_mode="l2_token",
        projector_overrides={"time_series": override},
    )
    assert _settings(model.projectors["time_series"]) == {
        "norm_mode": "rmsnorm",
        "target_norm": 0.25,
        "modality_embed_pos": "before_norm",
        "modality_embed_scale": 0.0055,
        "hidden_mult": 1,
        "num_layers": 4,
    }
    assert isinstance(model.projectors["time_series"].final_norm, RMSNorm)
    assert model.projectors["text"].norm_mode == "l2_token"


@pytest.mark.parametrize("backend", sorted(STAND_IN_WIDTHS))
def test_time_series_override_arithmetic_at_the_stand_in_width(monkeypatch, backend):
    width = STAND_IN_WIDTHS[backend]
    override = {"norm_mode": "match_text_elemstats", "modality_embed_pos": "before_norm"}
    model = _unified(
        monkeypatch,
        width,
        ["text", "time_series"],
        meta=False,
        projector_overrides={"time_series": override},
    )
    projector = model.projectors["time_series"]
    x, _ = _ragged_input(seed=10, input_dim=12)
    expected = _oracle(projector, x, "BASE", "match_text_elemstats", "before_norm")
    torch.testing.assert_close(projector(x).detach().double(), expected, **TOL)


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        # The shared frontend refuses unknown keys by name before any encoder loads.
        (
            {"time_series": {"bogus": 1}},
            ValueError,
            r"Unknown projector override keys for 'time_series': \['bogus'\]",
        ),
        ({"crystal": {"norm_mode": "none"}}, ValueError, r"absent projectors: \['crystal'\]"),
        ({"graph": {"norm_mode": "none"}}, ValueError, r"Unsupported projector overrides"),
        ({"time_series": ["l2_token"]}, TypeError, "'time_series' must be a mapping"),
    ],
    ids=["unknown_key", "unused", "unsupported", "not_a_mapping"],
)
def test_unknown_and_unused_overrides_are_rejected(monkeypatch, backend, overrides, error, message):
    with pytest.raises(error, match=message):
        _unified(
            monkeypatch,
            REAL_WIDTHS[backend],
            ["text", "time_series"],
            projector_overrides=overrides,
        )


# ---------------------------------------------------------------- crystal rules


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
@pytest.mark.parametrize("mode", CRYSTAL_REJECTED)
@pytest.mark.parametrize("form", ["global", "override"])
def test_crystal_rejects_sequence_and_text_stat_modes(monkeypatch, backend, mode, form):
    settings = (
        {"projector_norm_mode": mode}
        if form == "global"
        else {"projector_overrides": {"crystal": {"norm_mode": mode}}}
    )
    with pytest.raises(ValueError, match="^Crystal projectors require per-token normalization$"):
        _unified(monkeypatch, REAL_WIDTHS[backend], ["text", "crystal"], **settings)


@pytest.mark.parametrize("backend", sorted(STAND_IN_WIDTHS))
@pytest.mark.parametrize("mode", CRYSTAL_PERMITTED)
def test_permitted_crystal_modes_on_a_ragged_crystal_batch(monkeypatch, backend, mode):
    width = STAND_IN_WIDTHS[backend]
    model = _unified(
        monkeypatch,
        width,
        ["text", "crystal"],
        meta=False,
        projector_overrides={"crystal": dict(LOCKED, norm_mode=mode)},
    )
    projector = model.projectors["crystal"]
    assert _settings(projector) == dict(LOCKED, norm_mode=mode)
    generator = torch.Generator().manual_seed(11)
    crystals = [torch.randn(count, 256, generator=generator) for count in (7, 3, 1)]
    encoder = CachedOrbV3Encoder(16)
    features = encoder(crystals)
    valid = ~encoder._last_pad_mask
    out = projector(features).detach()
    expected = _oracle(projector, features, "BASE", mode, "after_norm")
    # Unit-RMS modes enlarge FP32 rounding (see TOL_UNIT_RMS); x86 vector kernels
    # reached 1.3e-6 here on the CI runner.
    tolerance = TOL_UNIT_RMS if mode in ("layernorm", "rmsnorm") else TOL
    torch.testing.assert_close(out.double(), expected, **tolerance)
    # Each crystal's atom rows match the crystal projected alone.
    for row, crystal in enumerate(crystals):
        alone = projector(encoder([crystal])).detach()[0]
        torch.testing.assert_close(out[row][valid[row]], alone, **tolerance)


# ---------------------------------------------------------------- locked settings


def _compose(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name="config", overrides=list(overrides))


@pytest.mark.parametrize("backend", sorted(REAL_WIDTHS))
def test_locked_settings_change_only_the_destination_width(monkeypatch, tmp_path, backend):
    monkeypatch.setenv("PRISM_CSP_DIR", str(tmp_path / "csp"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    tree = OmegaConf.to_container(_compose("model=prism_olmo_1b_omnimodal").model, resolve=True)
    preset = {key: tree[key] for key in tree if key.startswith("projector_")}
    assert preset == {
        "projector_norm_mode": "l2_token",
        "projector_target_norm": 0.25,
        "projector_modality_embed_pos": "after_norm",
        "projector_modality_embed_scale": 0.0055,
        "projector_hidden_mult": 1,
        "projector_num_layers": 2,
        "projector_overrides": {
            "crystal": {
                "norm_mode": "l2_token",
                "target_norm": 0.25,
                "modality_embed_pos": "after_norm",
                "modality_embed_scale": 0.0055,
            }
        },
    }
    width = REAL_WIDTHS[backend]
    model = _unified(monkeypatch, width, ["text", "crystal"], **preset)
    for name in ("text", "crystal"):
        projector = model.projectors[name]
        assert _settings(projector) == LOCKED
        assert projector.d_model == width
    assert tuple(model.projectors["crystal"].fc1.weight.shape) == (width, 256)
    assert tuple(model.projectors["crystal"].fc2.weight.shape) == (width, width)
