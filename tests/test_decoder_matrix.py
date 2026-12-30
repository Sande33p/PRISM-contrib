"""Matrix C: the six structured task and backbone cases through the decoder factory.

Each case of :func:`src.decoders.task_routes.matrix_c_cases` pairs a diffusion
backend with one structured route (input path, task, decoder). For every case
this file checks that

* the route is the table's entry and the factory plans its decoder at the
  backend's real width ``D`` (2,048 on U2, 5,120 on Nemotron), from plain
  options and from the composed backend preset;
* the decoder builds at the real width on the meta device, and at a reduced
  width per backend (24 and 40, two widths that expose hard-coded constants)
  for CPU arithmetic;
* the route's training entry (``forward_condition`` with targets) and its
  prediction entry (``generate_condition``) run on tiny synthetic inputs with
  finite outputs of the expected shape, checked against independent oracles;
* one supervised step moves every trainable parameter and lowers the loss,
  frozen parameters stay fixed, and a fresh build restarts from the state dict;
* wrong pairings are refused with a clear error: the other backend's width (in
  the plan, in the route options, in an injected crystal backend and in the
  hidden states) and routes outside the table.

Coverage notes. Backend identities are synthetic: only their names, widths and
vocabulary sizes reach the factory. The Nemotron width and vocabulary are also
checked against the pinned released ``config.json`` when
``PRISM_NEMOTRON_CODE_DIR`` names it (a BLOCKED skip otherwise, and a failure
under ``PRISM_REQUIRE_NEMOTRON_NATIVE=1``). The crystal route is fixture
coverage: it runs the real ``CrystalDecoder``, ``TokenIdReadout`` and
``MatterGenBackend`` around a tiny fake diffusion module injected through the
backend's ``diffusion_module`` seam, because MatterGen itself is not installed
in these lanes. The fake's loss and sampler are stand-ins, so nothing here
qualifies real CSP training or sampling.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from src.backends.execution import BackendIdentity
from src.config import ModelConfig
from src.decoders.crystal import CrystalDecoder
from src.decoders.factory import (
    CRYSTAL_CONTEXT_TOKENS,
    CRYSTAL_QUERY_COUNT,
    DecoderConfigError,
    build_decoders,
    plan_decoders,
    plan_from_model_tree,
)
from src.decoders.mattergen_backend import MatterGenBackend
from src.decoders.regression import RegressionDecoder
from src.decoders.task_routes import (
    BACKENDS,
    INPUTS,
    STRUCTURED_ROUTES,
    STRUCTURED_TASK_ROUTES,
    TEXT_DECODER,
    TaskRoute,
    matrix_c_cases,
    preset_name,
    registry_name,
)
from src.decoders.time_series import TimeSeriesDecoder
from src.decoders.types import DecoderCondition
from torch import nn

pytestmark = pytest.mark.unit

CONF = Path(__file__).resolve().parents[1] / "src" / "conf"

#: Real destination widths ``D`` of the two backends.
REAL_WIDTHS = {"u2_native": 2048, "nemotron_diffusion_14b": 5120}
#: Distinct reduced widths for CPU arithmetic, one per backend.
SMALL_WIDTHS = {"u2_native": 24, "nemotron_diffusion_14b": 40}
#: ``(vocab_size, mask_token_id, eos_token_id)`` per backend, and a tiny one.
REAL_VOCABS = {"u2_native": (157184, 156895, 157166), "nemotron_diffusion_14b": (131072, 100, 11)}
SMALL_VOCAB = (64, 60, 61)

#: Forecast head of the ``scits_forecast`` route: 720 steps, 10 variables, 3 quantiles.
HORIZON, NUM_VARS, QUANTILES = 720, 10, (0.1, 0.5, 0.9)
#: Fixture training-split statistics of the ``dream_expr`` route.
DNA_MEAN, DNA_STD = 3.5, 2.0
#: Rows the crystal route hands MatterGen: the 128-row context, then the queries.
SOURCE_LEN = CRYSTAL_CONTEXT_TOKENS + CRYSTAL_QUERY_COUNT
#: Bridge settings the backend presets pin; its 16 queries are internal to the bridge.
BRIDGE = {"hidden_dim": 512, "num_queries": 16, "bridge_depth": 2, "bridge_heads": 8}
LOCKED = {"ipa_init_mode": "C", "ipa_c_scale": 0.001, "bridge_out_proj_init_std": 0.0}

DECODER_CLASSES = {
    "time_series": TimeSeriesDecoder,
    "dna_expression": RegressionDecoder,
    "crystal": CrystalDecoder,
}
#: How each decoder refuses hidden states of the wrong width.
WIDTH_ERRORS = {
    "time_series": r"d_model",
    "dna_expression": r"hidden_states width \d+ != input_dim \d+",
    "crystal": r"d_model",
}

#: Forecast and DNA conditions: example 0 ends in two padding rows, so its last
#: valid row (3) is not its last physical row.
SEQUENCE_MASK = ((1, 1, 1, 1, 0, 0), (1, 1, 1, 1, 1, 1))
#: DNA spans (end exclusive); example 0's second span lies on padding rows.
DNA_SPANS = [[(1, 3), (4, 6)], [(0, 2), (4, 6)]]
#: Valid DNA rows the readout averages, per example.
DNA_ROWS = ([1, 2], [0, 1, 4, 5])
#: Rows the crystal readout gathers, per example of the crystal condition: the
#: valid rows before the first query, front-padded to 128 with the first of
#: them, then the eight query rows.
CRYSTAL_ROWS = (
    [0] * 124 + [0, 1, 2, 3] + list(range(4, 12)),
    [1] * 123 + [1, 2, 3, 4, 5] + list(range(6, 14)),
)

#: The six cases written out, so a dropped, renamed or reordered case fails.
EXPECTED_CASES = (
    ("u2_native", "intern_s2_397b", "scits_forecast", "time_series"),
    ("u2_native", "cached_orbv3", "alm_edit", "crystal"),
    ("u2_native", "nt_2_5b", "dream_expr", "dna_expression"),
    ("nemotron_diffusion_14b", "intern_s2_397b", "scits_forecast", "time_series"),
    ("nemotron_diffusion_14b", "cached_orbv3", "alm_edit", "crystal"),
    ("nemotron_diffusion_14b", "nt_2_5b", "dream_expr", "dna_expression"),
)

CASES = matrix_c_cases()
matrix_case = pytest.mark.parametrize(
    "case", CASES, ids=[f"{backend}-{task}" for backend, _, task, _ in CASES]
)


# ---------------------------------------------------------------- helpers


def _other(backend: str) -> str:
    (other,) = (name for name in BACKENDS if name != backend)
    return other


def _identity(backend: str, width: int, vocab: tuple[int, int, int]) -> BackendIdentity:
    vocab_size, mask, eos = vocab
    return BackendIdentity(
        backend=registry_name(backend),
        preset=preset_name(backend),
        model_id=f"<{backend}-model>",
        revision="<revision>",
        tokenizer_digest="sha256:" + "0" * 64,
        implementation_digest="sha256:" + "1" * 64,
        vocab_size=vocab_size,
        hidden_size=width,
        mask_token_id=mask,
        eos_token_ids=(eos,),
    )


def _real_identity(backend: str) -> BackendIdentity:
    return _identity(backend, REAL_WIDTHS[backend], REAL_VOCABS[backend])


def _small_identity(backend: str) -> BackendIdentity:
    return _identity(backend, SMALL_WIDTHS[backend], SMALL_VOCAB)


def _query_ids(identity: BackendIdentity) -> list[int]:
    """Eight crystal query IDs just past the backend vocabulary."""
    return list(range(identity.vocab_size, identity.vocab_size + CRYSTAL_QUERY_COUNT))


def _decoder_config(decoder: str, identity: BackendIdentity) -> dict:
    """The backend-preset options of a structured route's decoder."""
    if decoder == "time_series":
        return {
            "readout": {"type": "pool", "layers": "final", "pool": "last"},
            "bridge": {"type": "identity", "output_dim": identity.hidden_size},
            "generator": {
                "type": "linear_quantile",
                "horizon": HORIZON,
                "num_vars": NUM_VARS,
                "quantiles": list(QUANTILES),
            },
        }
    if decoder == "dna_expression":
        return {"output_dim": 1, "pool": "dna_span", "target_mean": DNA_MEAN, "target_std": DNA_STD}
    if decoder == "crystal":
        return {
            "atom_token_ids": _query_ids(identity),
            "context_tokens": CRYSTAL_CONTEXT_TOKENS,
            "checkpoint_dir": "<csp-checkpoint-dir>",
            **LOCKED,
        }
    raise AssertionError(f"not a structured decoder: {decoder!r}")


def _plan(case: tuple[str, str, str, str], identity: BackendIdentity, **kwargs):
    """Plan a case: check its route against the table, then plan text plus its decoder."""
    _, input_path, task, decoder = case
    assert TaskRoute(input_path, task, decoder).structured
    config = {decoder: _decoder_config(decoder, identity)}
    return plan_decoders([TEXT_DECODER, decoder], config, identity=identity, **kwargs)


def _compose(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name="config", overrides=list(overrides))


def _crystal_condition(identity: BackendIdentity, generator: torch.Generator) -> DecoderCondition:
    """Example 0: four context rows, the queries, a text row and a padding row.

    Example 1: a padding row, five context rows and the queries.
    """
    queries = torch.tensor(_query_ids(identity))
    ids = torch.zeros(2, 14, dtype=torch.long)
    mask = torch.zeros(2, 14, dtype=torch.long)
    ids[0, :4] = torch.tensor([5, 6, 7, 8])
    ids[0, 4:12] = queries
    ids[0, 12] = 9
    mask[0, :13] = 1
    ids[1, 1:6] = torch.tensor([10, 11, 12, 13, 14])
    ids[1, 6:] = queries
    mask[1, 1:] = 1
    hidden = torch.randn(2, 14, identity.hidden_size, generator=generator)
    return DecoderCondition(hidden_states=hidden, attention_mask=mask, token_ids=ids)


def _condition(decoder: str, identity: BackendIdentity, seed: int) -> DecoderCondition:
    """A tiny synthetic condition at the identity's width for a route's decoder."""
    generator = torch.Generator().manual_seed(seed)
    if decoder == "crystal":
        return _crystal_condition(identity, generator)
    return DecoderCondition(
        hidden_states=torch.randn(2, 6, identity.hidden_size, generator=generator),
        attention_mask=torch.tensor(SEQUENCE_MASK),
        modality_spans={"dna": DNA_SPANS},
    )


class _FakeCSPCore(nn.Module):
    """A tiny stand-in for MatterGen's diffusion module (fixture, not CSP).

    ``model.core`` plays the pretrained CSP core and
    ``model.gemnet.cond_adapt_layers`` an adapter, a name ``MatterGenBackend``
    keeps trainable while the core is frozen. ``calc_loss`` scores the live
    ``alm_embedding`` against a scalar target; ``sample`` records its
    conditioning and returns placeholder strings.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.core = nn.Linear(width, 1)
        self.model.gemnet = nn.Module()
        self.model.gemnet.cond_adapt_layers = nn.ModuleList([nn.Linear(width, 1)])
        self.batches: list[dict] = []
        self.requests: list[tuple[torch.Tensor, int]] = []

    def calc_loss(self, batch: dict, **kwargs):
        self.batches.append(dict(batch))
        embedding = batch["alm_embedding"]
        score = self.model.core(embedding) + self.model.gemnet.cond_adapt_layers[0](embedding)
        loss = (score.squeeze(-1).mean(dim=1) - batch["energy"]).square().mean()
        return loss, {"loss": loss.detach()}

    def sample(self, conditioning: torch.Tensor, *, num_samples: int, **kwargs) -> list[str]:
        self.requests.append((conditioning.clone(), num_samples))
        rows = range(len(conditioning))
        return [f"data_fake_{row}_{draw}" for row in rows for draw in range(num_samples)]


def _crystal_backend(width: int, core: nn.Module | None = None) -> MatterGenBackend:
    return MatterGenBackend(
        conditioning_dim=width,
        context_tokens=CRYSTAL_CONTEXT_TOKENS,
        num_atom_tokens=CRYSTAL_QUERY_COUNT,
        diffusion_module=core,
    )


def _build_head(case: tuple[str, str, str, str], identity: BackendIdentity) -> nn.Module:
    """Build a case's decoder; the crystal route gets a fresh fake CSP core."""
    decoder = case[3]
    width = identity.hidden_size
    injected = None
    if decoder == "crystal":
        injected = {"crystal": _crystal_backend(width, _FakeCSPCore(width))}
    built = build_decoders(_plan(case, identity), backends=injected)
    assert list(built) == [TEXT_DECODER, decoder]
    return built[decoder]


def _route_loss(decoder: str, head: nn.Module, condition: DecoderCondition) -> torch.Tensor:
    """The route's training loss on fixed synthetic targets in original units."""
    if decoder == "time_series":
        targets = torch.linspace(-1.0, 1.0, 24).reshape(2, 4, 3)
    elif decoder == "dna_expression":
        targets = torch.tensor([[4.5], [1.0]])
    else:
        targets = {"energy": torch.tensor([0.5, -0.5])}
    return head.forward_condition(condition, targets)[1]


def _assert_live_gradient(parameter: torch.Tensor) -> None:
    grad = parameter.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def _check_forecast(head: TimeSeriesDecoder, condition: DecoderCondition) -> None:
    width = condition.hidden_states.shape[-1]
    assert (head.head.in_features, head.head.out_features) == (width, 21600)
    # Short targets with a missing cell and a masked step; the rest is unsupervised padding.
    steps, variables = 4, 3
    targets = torch.randn(2, steps, variables, generator=torch.Generator().manual_seed(width))
    targets[0, 1, 2] = float("nan")
    target_mask = torch.ones(2, steps, variables, dtype=torch.bool)
    target_mask[1, 3] = False
    quantiles, loss = head.forward_condition(condition, targets, target_mask=target_mask)
    assert quantiles.shape == (2, HORIZON, NUM_VARS, len(QUANTILES))
    assert torch.isfinite(quantiles).all() and loss.ndim == 0 and torch.isfinite(loss)
    # Independent pinball oracle: mean over quantiles per valid cell, then over valid cells.
    valid = torch.isfinite(targets) & target_mask
    error = targets.nan_to_num().unsqueeze(-1) - quantiles[:, :steps, :variables].detach()
    levels = torch.tensor(QUANTILES)
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(dim=-1)
    torch.testing.assert_close(loss.detach(), pinball[valid].mean())
    loss.backward()
    _assert_live_gradient(head.head.weight)
    median = head.generate_condition(condition)
    assert median.shape == (2, HORIZON, NUM_VARS)
    torch.testing.assert_close(median, quantiles[..., QUANTILES.index(0.5)].detach())
    # The readout pools the last valid row: padding rows are inert, that row is not.
    hidden = condition.hidden_states.clone()
    hidden[0, 4:] += 10.0
    padded = head.generate_condition(dataclasses.replace(condition, hidden_states=hidden))
    torch.testing.assert_close(padded, median)
    hidden[0, 3] += 1.0
    moved = head.generate_condition(dataclasses.replace(condition, hidden_states=hidden))
    assert not torch.allclose(moved[0], median[0])
    torch.testing.assert_close(moved[1], median[1])


def _check_dna(head: RegressionDecoder, condition: DecoderCondition) -> None:
    width = condition.hidden_states.shape[-1]
    assert head.input_dim == head.head[0].in_features == width
    assert (head.target_mean, head.target_std) == (DNA_MEAN, DNA_STD)
    targets = torch.tensor([[4.5], [1.0]])  # original units
    prediction, loss = head.forward_condition(condition, targets)
    assert prediction.shape == (2, 1) and torch.isfinite(prediction).all()
    # Independent pooling oracle: the mean of each example's valid DNA rows.
    hidden = condition.hidden_states
    pooled = torch.stack([hidden[row, rows].mean(dim=0) for row, rows in enumerate(DNA_ROWS)])
    torch.testing.assert_close(prediction.detach(), head.predict(pooled).detach())
    standardized = (targets - DNA_MEAN) / DNA_STD
    torch.testing.assert_close(loss.detach(), (prediction.detach() - standardized).square().mean())
    loss.backward()
    _assert_live_gradient(head.head[0].weight)
    # Prediction restores original units exactly once.
    restored = head.generate_condition(condition)
    assert restored.shape == (2, 1)
    torch.testing.assert_close(restored, prediction.detach() * DNA_STD + DNA_MEAN)


def _check_crystal(head: CrystalDecoder, condition: DecoderCondition) -> None:
    width = condition.hidden_states.shape[-1]
    backend = head.backend
    core = backend.diffusion_module
    assert isinstance(core, _FakeCSPCore)
    assert (backend.conditioning_dim, backend.source_len) == (width, SOURCE_LEN)
    # The CSP core is frozen as built and after the default training setup; the adapter trains.
    adapter = ["model.gemnet.cond_adapt_layers.0.weight", "model.gemnet.cond_adapt_layers.0.bias"]
    assert backend.train_diffusion is False
    assert [name for name, param in core.named_parameters() if param.requires_grad] == adapter
    for configure in (head.configure_training, backend.configure_training):
        configure()
        assert backend.train_diffusion is False
        assert [name for name, param in core.named_parameters() if param.requires_grad] == adapter
    # Without a target the forward returns the gathered conditioning rows.
    conditioning, nothing = head.forward_condition(condition)
    assert nothing is None and conditioning.shape == (2, SOURCE_LEN, width)
    for row, rows in enumerate(CRYSTAL_ROWS):
        torch.testing.assert_close(conditioning[row], condition.hidden_states[row, rows])
    # With a target: (diagnostic, live loss) through the backend's calc_loss path.
    hidden = condition.hidden_states.clone().requires_grad_(True)
    diagnostic, loss = head.forward_condition(
        dataclasses.replace(condition, hidden_states=hidden), {"energy": torch.tensor([0.5, -0.5])}
    )
    assert not diagnostic.requires_grad and loss.requires_grad
    torch.testing.assert_close(diagnostic, loss.detach())
    embedding = core.batches[-1]["alm_embedding"]
    assert embedding.dtype == torch.float32 and embedding.requires_grad
    assert embedding.shape == (2, SOURCE_LEN, width)
    loss.backward()
    _assert_live_gradient(core.model.gemnet.cond_adapt_layers[0].weight)
    assert core.model.core.weight.grad is None
    # Only gathered rows get gradient: not the text row after the queries, not padding.
    touched = hidden.grad.abs().sum(dim=-1) > 0
    for row, rows in enumerate(CRYSTAL_ROWS):
        expected = torch.zeros(hidden.shape[1], dtype=torch.bool)
        expected[rows] = True
        assert torch.equal(touched[row], expected)
    # Prediction hands the same conditioning to the (stub) sampler.
    samples = head.generate_condition(condition, num_samples=2)
    assert len(samples) == 4
    sent, count = core.requests[-1]
    assert count == 2
    torch.testing.assert_close(sent, conditioning)
    with pytest.raises(ValueError, match="num_samples"):
        head.generate_condition(condition, num_samples=0)


# ---------------------------------------------------------------- the case set


def test_parametrized_cases_equal_matrix_c_cases_exactly():
    assert CASES == matrix_c_cases() == EXPECTED_CASES
    assert len(CASES) == len(set(CASES)) == 6
    assert set(CASES) == {(backend, *route) for backend in BACKENDS for route in STRUCTURED_ROUTES}
    parametrized = {
        name: mark.args[1]
        for name, test in globals().items()
        if name.startswith("test_")
        for mark in getattr(test, "pytestmark", ())
        if mark.name == "parametrize" and mark.args[0] == "case"
    }
    assert len(parametrized) >= 7
    for name, values in parametrized.items():
        assert tuple(values) == CASES, name


# ---------------------------------------------------------------- plan and build


@matrix_case
def test_case_plans_its_decoder_at_the_backend_width(case):
    backend, input_path, task, decoder = case
    route = STRUCTURED_TASK_ROUTES[task]
    assert (route.input, route.task, route.decoder) == (input_path, task, decoder)
    identity = _real_identity(backend)
    width = REAL_WIDTHS[backend]
    plan = _plan(case, identity)
    assert (plan.width, plan.backend) == (width, registry_name(backend))
    assert plan.names == (TEXT_DECODER, decoder) and plan.skipped == ()
    spec = plan.spec(decoder)
    assert spec.injected == () and not spec.implicit
    if decoder == "time_series":
        assert spec.resolved == {
            "horizon": HORIZON,
            "num_vars": NUM_VARS,
            "quantiles": QUANTILES,
            "pool": "last",
            "bridge": {"type": "identity", "input_dim": width, "output_dim": width},
            "head_shape": (HORIZON * NUM_VARS * len(QUANTILES), width),
        }
    elif decoder == "dna_expression":
        assert spec.resolved == {
            "output_dim": 1,
            "pool": "dna_span",
            "target_mean": DNA_MEAN,
            "target_std": DNA_STD,
        }
    else:
        resolved = spec.resolved
        assert resolved["token_ids"] == tuple(_query_ids(identity))
        assert min(resolved["token_ids"]) >= identity.vocab_size
        assert (resolved["context_tokens"], resolved["source_len"]) == (128, SOURCE_LEN)
        assert resolved["conditioning_dim"] == width
        assert {name: resolved[name] for name in (*BRIDGE, *LOCKED)} == {**BRIDGE, **LOCKED}


@matrix_case
def test_case_plans_on_the_composed_backend_preset(case, monkeypatch, tmp_path):
    monkeypatch.setenv("PRISM_CSP_DIR", str(tmp_path / "csp"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    backend, _, _, decoder = case
    width = REAL_WIDTHS[backend]
    cfg = _compose(f"model={preset_name(backend)}")
    assert cfg.model.d_text == width
    if backend == "u2_native":
        options = cfg.model.backend_options
        assert (options.vocab_size, options.mask_token_id) == REAL_VOCABS[backend][:2]
    identity = _real_identity(backend)
    with open_dict(cfg.model):
        cfg.model.output_decoders = [TEXT_DECODER, decoder]
        cfg.model.decoder_configs = {decoder: _decoder_config(decoder, identity)}
    plan = plan_from_model_tree(cfg.model, identity=identity)
    assert plan.width == width and plan.names == (TEXT_DECODER, decoder)
    spec = plan.spec(decoder)
    assert spec.injected == ()
    if decoder == "time_series":
        # ModelConfig's own horizon is shorter; the nested 720 must win untouched.
        assert ModelConfig.ts_forecast_horizon < HORIZON
        assert spec.resolved["horizon"] == HORIZON
        assert spec.resolved["head_shape"] == (21600, width)


@matrix_case
def test_case_builds_at_the_real_width_on_the_meta_device(case):
    backend, _, _, decoder = case
    identity = _real_identity(backend)
    width = REAL_WIDTHS[backend]
    with torch.device("meta"):
        built = build_decoders(_plan(case, identity))
    assert list(built) == [TEXT_DECODER, decoder]
    head = built[decoder]
    assert type(head) is DECODER_CLASSES[decoder]
    assert all(tensor.is_meta for tensor in (*head.parameters(), *head.buffers()))
    if decoder == "time_series":
        assert tuple(head.head.weight.shape) == (HORIZON * NUM_VARS * len(QUANTILES), width)
    elif decoder == "dna_expression":
        assert head.input_dim == head.head[0].in_features == width
    else:
        assert head.d_model == width
        assert head.readout.token_ids == tuple(_query_ids(identity))
        assert head.readout.context_tokens == CRYSTAL_CONTEXT_TOKENS
        backend_module = head.backend
        assert (backend_module.conditioning_dim, backend_module.source_len) == (width, SOURCE_LEN)
        settings = {name: getattr(backend_module, name) for name in (*BRIDGE, *LOCKED)}
        assert settings == {**BRIDGE, **LOCKED}


@matrix_case
def test_case_trains_and_predicts_at_a_reduced_width(case):
    backend, _, _, decoder = case
    identity = _small_identity(backend)
    head = _build_head(case, identity)
    assert type(head) is DECODER_CLASSES[decoder]
    condition = _condition(decoder, identity, seed=identity.hidden_size)
    if decoder == "time_series":
        _check_forecast(head, condition)
    elif decoder == "dna_expression":
        _check_dna(head, condition)
    else:
        _check_crystal(head, condition)


@matrix_case
def test_case_updates_and_restarts_at_a_reduced_width(case):
    backend, _, _, decoder = case
    identity = _small_identity(backend)
    head = _build_head(case, identity)
    condition = _condition(decoder, identity, seed=7)
    trainable = {name: param for name, param in head.named_parameters() if param.requires_grad}
    frozen = {
        name: param.detach().clone()
        for name, param in head.named_parameters()
        if not param.requires_grad
    }
    before = {name: param.detach().clone() for name, param in trainable.items()}
    assert trainable
    loss = _route_loss(decoder, head, condition)
    loss.backward()
    for parameter in trainable.values():
        _assert_live_gradient(parameter)
    # One supervised step moves every trainable parameter and lowers the loss.
    torch.optim.SGD(trainable.values(), lr=1e-3).step()
    for name, parameter in trainable.items():
        torch.testing.assert_close(parameter.detach(), before[name] - 1e-3 * parameter.grad)
        assert not torch.equal(parameter.detach(), before[name]), name
    for name, parameter in head.named_parameters():
        if name in frozen:
            assert torch.equal(parameter.detach(), frozen[name]), name
    with torch.no_grad():
        updated = _route_loss(decoder, head, condition)
    assert updated < loss.detach()
    # Restart: a fresh build of the same plan loads the state and reproduces the loss.
    restarted = _build_head(case, identity)
    assert restarted.state_dict().keys() == head.state_dict().keys()
    restarted.load_state_dict(head.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(_route_loss(decoder, restarted, condition), updated)


# ---------------------------------------------------------------- wrong pairings


@matrix_case
def test_case_refuses_the_other_backends_width(case):
    backend, _, _, decoder = case
    other = _other(backend)
    identity = _real_identity(backend)
    with pytest.raises(DecoderConfigError) as error:
        _plan(case, identity, width=REAL_WIDTHS[other])
    assert error.value.key == "width"
    assert f"{REAL_WIDTHS[other]} disagrees" in error.value.reason
    if decoder == "time_series":
        # This backend's forecast options on the other backend name the bridge width.
        with pytest.raises(DecoderConfigError) as error:
            plan_decoders(
                [TEXT_DECODER, decoder],
                {decoder: _decoder_config(decoder, identity)},
                identity=_real_identity(other),
            )
        assert error.value.key == "decoder_configs.time_series.bridge.output_dim"
    plan = _plan(case, _small_identity(backend))
    if decoder == "crystal":
        with pytest.raises(DecoderConfigError) as error:
            build_decoders(plan, backends={"crystal": _crystal_backend(SMALL_WIDTHS[other])})
        assert error.value.key == "backends.crystal.conditioning_dim"
    # A decoder built at this backend's width refuses the other backend's states.
    head = build_decoders(plan)[decoder]
    foreign = _condition(decoder, _small_identity(other), seed=1)
    with pytest.raises(ValueError, match=WIDTH_ERRORS[decoder]):
        head.forward_condition(foreign)


@matrix_case
def test_case_refuses_routes_outside_the_table(case):
    backend, input_path, task, decoder = case
    for other_decoder in (*DECODER_CLASSES, TEXT_DECODER):
        if other_decoder != decoder:
            with pytest.raises(ValueError, match="structured route"):
                TaskRoute(input_path, task, other_decoder)
    for other_input in INPUTS:
        if other_input != input_path:
            with pytest.raises(ValueError, match="structured route"):
                TaskRoute(other_input, task, decoder)
    with pytest.raises(ValueError, match="structured route"):
        TaskRoute(input_path, "free_text_qa", decoder)
    # The backend contract builds only text and the three structured decoders.
    identity = _real_identity(backend)
    for name in ("regression", "action", "image"):
        with pytest.raises(DecoderConfigError) as error:
            plan_decoders([TEXT_DECODER, name], identity=identity)
        assert error.value.key == "output_decoders[1]"


# ---------------------------------------------------------------- released config


def test_nemotron_width_and_vocabulary_match_the_released_config():
    from src.backends import nemotron_code
    from tests.nemotron_tiny import code_dir_or_skip

    pinned = nemotron_code.read_pinned_json(
        code_dir_or_skip(require_runtime=False), nemotron_code.CONFIG_FILE
    )
    backend = "nemotron_diffusion_14b"
    released = (pinned["vocab_size"], pinned["mask_token_id"], pinned["eos_token_id"])
    assert pinned["hidden_size"] == REAL_WIDTHS[backend]
    assert released == REAL_VOCABS[backend]
    identity = _identity(backend, pinned["hidden_size"], released)
    planned = [_plan(case, identity).width for case in CASES if case[0] == backend]
    assert planned == [REAL_WIDTHS[backend]] * 3
