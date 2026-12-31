"""ALM Edit route at decoder level: 128 context rows plus eight queries, live into MatterGen.

The task's route comes from ``STRUCTURED_TASK_ROUTES`` (``alm_edit`` ends in the
``crystal`` decoder). The factory's backend-preset block builds ``CrystalDecoder`` with a
``TokenIdReadout`` over eight ordered query IDs outside the backend vocabulary and the 128
valid rows before the first query, and a ``MatterGenBackend`` with ``conditioning_dim=D``,
the pinned checkpoint digest and the pinned bridge settings (width 512, depth 2, eight
heads, 16 internal bridge queries, ``ipa_init_mode="C"``, ``ipa_c_scale=0.001`` and
``bridge_out_proj_init_std=0.0``). CPU arithmetic runs at two stand-in widths and once at
each real width (2,048 for U2, 5,120 for Nemotron); the readout has no weights, so the
real widths are cheap.

Fixture coverage only. MatterGen needs Python 3.12 or newer and is not installed here, so
every test injects a fake CSP diffusion module through
``MatterGenBackend(diffusion_module=...)`` and records what reaches it, and an import
guard fails any test that tries to import MatterGen. The fake copies the CSP parameter
namespaces (a frozen core, trainable adapters and bridge), not CSP arithmetic; its
``sample`` stub cannot qualify real CSP sampling, so composition checks, CIF parsing and
the two-composition sampling test need the real dependency. The target-to-graph
conversion runs against stand-in ``mattergen`` modules.
"""

from __future__ import annotations

import importlib.abc
import math
import sys
import types

import pytest
import torch
import torch.nn as nn
from src.backends.execution import BackendIdentity
from src.connectors.sequence import TokenIdReadout
from src.decoders.crystal import CrystalDecoder
from src.decoders.factory import (
    CORE_DECODERS,
    CRYSTAL_CONTEXT_TOKENS,
    CRYSTAL_LOCKED_SETTINGS,
    CRYSTAL_QUERY_COUNT,
    EXTERNAL_DECODERS,
    DecoderConfigError,
    build_decoders,
    plan_decoders,
)
from src.decoders.mattergen_backend import (
    ADAPTER_KEY_PREFIXES,
    DEFAULT_CHECKPOINT_SHA256,
    MatterGenBackend,
)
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

TASK = "alm_edit"
ROUTE = STRUCTURED_TASK_ROUTES[TASK]
DECODER = ROUTE.decoder
KEY = f"decoder_configs.{DECODER}"
STAND_IN_WIDTHS = {"u2_native": 16, "nemotron_diffusion_14b": 24}
# Spec widths: U2 is 2,048 wide and Nemotron 5,120 wide.
REAL_WIDTHS = {"u2_native": 2048, "nemotron_diffusion_14b": 5120}
VOCAB = 64
# Metadata IDs outside the backend vocabulary, in [atoms_0] .. [atoms_7] order.
QUERY_IDS = tuple(range(VOCAB, VOCAB + CRYSTAL_QUERY_COUNT))
CONTEXT = CRYSTAL_CONTEXT_TOKENS
SOURCE_LEN = CONTEXT + CRYSTAL_QUERY_COUNT
FAKE_WIDTH, FAKE_QUERIES = 8, 16
TOL = {"rtol": 1e-5, "atol": 1e-6}
NAN = float("nan")
DROP = object()
SEQ_LEN = 150

# Per example: the first query row, masked holes and the valid length. The eight queries
# are consecutive; the rows after them are answer text, then padding. Stray query IDs on
# masked rows must be ignored.
LAYOUT = (
    {"first_query": 140, "holes": (), "valid": 150, "stray": {}},
    {"first_query": 135, "holes": (100, 101, 102, 103), "valid": 146, "stray": {101: 3, 148: 0}},
)


class _MatterGenGuard(importlib.abc.MetaPathFinder):
    """Refuse and record any ``mattergen`` import that is not a registered stand-in."""

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self.allowed: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mattergen" or fullname.startswith("mattergen."):
            self.attempts.append(fullname)
            raise ImportError(f"test guard: {fullname} must not be imported")
        return None


def _mattergen_modules() -> set[str]:
    return {name for name in sys.modules if name == "mattergen" or name.startswith("mattergen.")}


@pytest.fixture(autouse=True)
def mattergen_guard(monkeypatch):
    before = _mattergen_modules()
    guard = _MatterGenGuard()
    monkeypatch.setattr(sys, "meta_path", [guard, *sys.meta_path])
    yield guard
    assert guard.attempts == []
    assert _mattergen_modules() - before - guard.allowed == set()


class FakeCSPModule(nn.Module):
    """Stand-in CSP diffusion module with MatterGen's parameter namespaces.

    ``model.gemnet.core`` plays the pretrained CSP core, frozen by default. The input
    adapter, the 16 internal bridge queries, the conditioning layer and the bridge output
    gate sit under ``ADAPTER_KEY_PREFIXES``. The core reads only the gated bridge output,
    so a zero gate blocks every upstream gradient, as a zero-initialized output
    projection does. ``calc_loss`` and ``sample`` record every call.
    """

    def __init__(self, width: int, *, gate: float = 0.5, sampler: bool = True) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(3)
        self.model = nn.Module()
        self.model.property_embeddings_adapt = nn.Module()
        self.model.property_embeddings_adapt.proj = nn.Linear(width, FAKE_WIDTH)
        self.model.property_embeddings_adapt.queries = nn.Parameter(
            torch.randn(FAKE_QUERIES, FAKE_WIDTH, generator=generator)
        )
        self.model.gemnet = nn.Module()
        self.model.gemnet.cond_adapt_layers = nn.Linear(FAKE_WIDTH, FAKE_WIDTH)
        self.model.gemnet.bridge_gate = nn.Parameter(torch.full((FAKE_WIDTH,), gate))
        self.model.gemnet.core = nn.Linear(FAKE_WIDTH, FAKE_WIDTH)
        self.loss_calls: list[dict] = []
        self.sample_calls: list[dict] = []
        if not sampler:
            self.sample = None

    def bridge(self, embedding: torch.Tensor) -> torch.Tensor:
        adapt, gemnet = self.model.property_embeddings_adapt, self.model.gemnet
        keys = adapt.proj(embedding)
        scores = adapt.queries @ keys.transpose(1, 2) / math.sqrt(FAKE_WIDTH)
        pooled = torch.softmax(scores, dim=-1) @ keys
        return gemnet.core(gemnet.cond_adapt_layers(pooled) * gemnet.bridge_gate).mean(dim=1)

    def calc_loss(self, batch, **kwargs):
        embedding = batch["alm_embedding"]
        self.loss_calls.append({"batch": batch, "embedding": embedding, "kwargs": dict(kwargs)})
        loss = (self.bridge(embedding) - batch["target"]).square().mean()
        return loss, {"loss": loss.detach()}

    def sample(self, conditioning, *, num_samples: int = 1, **kwargs):
        self.sample_calls.append(
            {"conditioning": conditioning, "num_samples": num_samples, "kwargs": dict(kwargs)}
        )
        return [f"data_fake_{b}_{s}" for b in range(len(conditioning)) for s in range(num_samples)]


def _oracle_loss(module: FakeCSPModule, rows: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The fake's loss in float64 on independently selected rows."""

    def f64(tensor):
        return tensor.detach().double()

    adapt, gemnet = module.model.property_embeddings_adapt, module.model.gemnet
    keys = f64(rows) @ f64(adapt.proj.weight).T + f64(adapt.proj.bias)
    scores = f64(adapt.queries) @ keys.transpose(1, 2) / math.sqrt(FAKE_WIDTH)
    pooled = torch.softmax(scores, dim=-1) @ keys
    mixed = pooled @ f64(gemnet.cond_adapt_layers.weight).T + f64(gemnet.cond_adapt_layers.bias)
    out = (mixed * f64(gemnet.bridge_gate)) @ f64(gemnet.core.weight).T + f64(gemnet.core.bias)
    return ((out.mean(dim=1) - f64(target)) ** 2).mean()


def _identity(backend: str, width: int) -> BackendIdentity:
    name = registry_name(backend)
    return BackendIdentity(
        backend=name,
        preset=f"<{backend}-preset>",
        model_id=f"<{name}-model>",
        revision="<revision>",
        tokenizer_digest="sha256:" + "0" * 64,
        implementation_digest="sha256:" + "1" * 64,
        vocab_size=VOCAB,
        hidden_size=width,
        mask_token_id=60,
        eos_token_ids=(61,),
    )


def _block(**changes) -> dict:
    """The backend-preset options; a change to ``DROP`` removes that option."""
    block = {
        "atom_token_ids": list(QUERY_IDS),
        "context_tokens": CONTEXT,
        **CRYSTAL_LOCKED_SETTINGS,
    }
    for name, value in changes.items():
        if value is DROP:
            block.pop(name, None)
        else:
            block[name] = value
    return block


def _nested_block() -> dict:
    readout = {
        "type": "select",
        "layers": "final",
        "positions": "token_ids",
        "token_ids": list(QUERY_IDS),
        "context_tokens": CONTEXT,
    }
    return {"readout": readout, **CRYSTAL_LOCKED_SETTINGS}


def _plan(backend: str, width: int | None = None, block: dict | None = None, **kwargs):
    width = STAND_IN_WIDTHS[backend] if width is None else width
    return plan_decoders(
        ["text", DECODER],
        {DECODER: _block() if block is None else block},
        identity=_identity(backend, width),
        **kwargs,
    )


def _backend(width: int, module: nn.Module | None = None, **overrides) -> MatterGenBackend:
    options = {
        "conditioning_dim": width,
        "context_tokens": CONTEXT,
        "num_atom_tokens": CRYSTAL_QUERY_COUNT,
        "diffusion_module": module,
    }
    options.update(overrides)
    return MatterGenBackend(**options)


def _build(backend: str, width: int | None = None, module: FakeCSPModule | None = None):
    width = STAND_IN_WIDTHS[backend] if width is None else width
    torch.manual_seed(0)
    module = FakeCSPModule(width) if module is None else module
    plan = _plan(backend, width)
    decoder = build_decoders(plan, backends={DECODER: _backend(width, module)})[DECODER]
    return decoder, module


def _condition(hidden: torch.Tensor, layout=LAYOUT) -> DecoderCondition:
    batch, seq_len, _ = hidden.shape
    generator = torch.Generator().manual_seed(5)
    token_ids = torch.randint(0, VOCAB, (batch, seq_len), generator=generator)
    mask = torch.zeros(batch, seq_len, dtype=torch.long)
    for b, spec in enumerate(layout):
        mask[b, : spec["valid"]] = 1
        mask[b, list(spec["holes"])] = 0
        token_ids[b, 30:40] = -1  # spliced modality rows: valid context without a text ID
        token_ids[b, spec["valid"] :] = -1
        start = spec["first_query"]
        token_ids[b, start : start + CRYSTAL_QUERY_COUNT] = torch.tensor(QUERY_IDS)
        for row, query in spec["stray"].items():
            token_ids[b, row] = QUERY_IDS[query]
    return DecoderCondition(hidden_states=hidden, attention_mask=mask, token_ids=token_ids)


def _expected_rows(layout=LAYOUT) -> list[list[int]]:
    """Independent oracle: the last 128 valid rows before the first query, then the queries."""
    rows = []
    for spec in layout:
        valid = [t for t in range(spec["valid"]) if t not in spec["holes"]]
        start = spec["first_query"]
        context = [t for t in valid if t < start][-CONTEXT:]
        assert len(context) == CONTEXT
        rows.append(context + list(range(start, start + CRYSTAL_QUERY_COUNT)))
    return rows


def _gather(hidden: torch.Tensor, rows: list[list[int]]) -> torch.Tensor:
    return torch.stack([hidden[b, index] for b, index in enumerate(rows)])


def _hidden(width: int, seed: int = 0, layout=LAYOUT, seq_len: int = SEQ_LEN) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(len(layout), seq_len, width, generator=generator)


def _targets(batch: int = len(LAYOUT), seed: int = 1) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {"target": torch.randn(batch, FAKE_WIDTH, generator=generator)}


def _adapter_names(module: nn.Module) -> set[str]:
    return {name for name, _ in module.named_parameters() if name.startswith(ADAPTER_KEY_PREFIXES)}


# ---------------------------------------------------------------- routes


def test_the_task_route_ends_in_the_crystal_decoder():
    assert (ROUTE.input, ROUTE.task, ROUTE.decoder) == ("cached_orbv3", TASK, "crystal")
    assert ROUTE.structured
    TaskRoute(ROUTE.input, TASK, DECODER)


# Every other decoder the factory knows (the text decoder included) is a wrong route here.
OTHER_DECODERS = tuple(name for name in (*CORE_DECODERS, *EXTERNAL_DECODERS) if name != DECODER)


@pytest.mark.parametrize(
    ("input_path", "decoder"),
    [
        *[(ROUTE.input, other) for other in OTHER_DECODERS],
        *[(other, DECODER) for other in INPUTS if other != ROUTE.input],
    ],
)
def test_wrong_routes_are_refused(input_path, decoder):
    assert TEXT_DECODER in OTHER_DECODERS
    with pytest.raises(ValueError, match="structured route"):
        TaskRoute(input_path, TASK, decoder)


def test_other_tasks_cannot_borrow_the_crystal_decoder():
    for task, route in STRUCTURED_TASK_ROUTES.items():
        if task != TASK:
            with pytest.raises(ValueError, match="structured route"):
                TaskRoute(route.input, task, DECODER)
    with pytest.raises(ValueError, match="structured route"):
        TaskRoute(ROUTE.input, "free_text_task", DECODER)


# ---------------------------------------------------------------- factory and widths


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("form", ["flat", "nested"])
def test_factory_builds_the_pinned_crystal_route(backend, form):
    width = STAND_IN_WIDTHS[backend]
    plan = _plan(backend, block=_block() if form == "flat" else _nested_block())
    assert plan.width == width and plan.backend == registry_name(backend)
    assert plan.names == ("text", DECODER)
    assert plan.spec(DECODER).resolved == {
        "token_ids": QUERY_IDS,
        "context_tokens": CONTEXT,
        "source_len": SOURCE_LEN,
        "conditioning_dim": width,
        "checkpoint_sha256": DEFAULT_CHECKPOINT_SHA256,
        "hidden_dim": 512,
        "num_queries": 16,
        "bridge_depth": 2,
        "bridge_heads": 8,
        **CRYSTAL_LOCKED_SETTINGS,
    }
    module = FakeCSPModule(width)
    backend_module = _backend(width, module)
    decoders = build_decoders(plan, backends={DECODER: backend_module})
    assert set(decoders) == {"text", DECODER}
    decoder = decoders[DECODER]
    assert type(decoder) is CrystalDecoder and decoder.backend is backend_module
    assert backend_module.diffusion_module is module
    readout = decoder.readout
    assert type(readout) is TokenIdReadout
    assert (readout.d_model, readout.token_ids, readout.context_tokens) == (
        width,
        QUERY_IDS,
        CONTEXT,
    )
    # The eight readout queries are distinct from the bridge's 16 internal queries.
    assert (backend_module.num_atom_tokens, backend_module.num_queries) == (8, 16)
    assert (backend_module.conditioning_dim, backend_module.source_len) == (width, SOURCE_LEN)
    assert (
        backend_module.hidden_dim,
        backend_module.bridge_depth,
        backend_module.bridge_heads,
    ) == (
        512,
        2,
        8,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_without_an_injected_module_the_backend_stays_lazy(backend):
    width = STAND_IN_WIDTHS[backend]
    decoder = build_decoders(_plan(backend))[DECODER]
    assert decoder.backend.diffusion_module is None
    # Nothing is trainable until the module is loaded, so a crystal run must materialize
    # it before creating the optimizer.
    assert list(decoder.parameters()) == []
    conditioning, loss = decoder.forward_condition(_condition(_hidden(width)))
    assert conditioning.shape == (len(LAYOUT), SOURCE_LEN, width) and loss is None
    assert decoder.backend.diffusion_module is None
    with pytest.raises(RuntimeError, match="requires checkpoint_dir"):
        decoder.forward_condition(_condition(_hidden(width)), targets=_targets())
    with pytest.raises(RuntimeError, match="requires checkpoint_dir"):
        decoder.generate_condition(_condition(_hidden(width)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_real_widths_condition_the_backend(backend):
    width = REAL_WIDTHS[backend]
    layout = ({"first_query": 130, "holes": (), "valid": 140, "stray": {}},)
    assert _plan(backend, width).spec(DECODER).resolved["conditioning_dim"] == width
    decoder, module = _build(backend, width)
    hidden = _hidden(width, layout=layout, seq_len=140).requires_grad_(True)
    diagnostic, loss = decoder.forward_condition(_condition(hidden, layout), targets=_targets(1))
    embedding = module.loss_calls[-1]["embedding"]
    assert embedding.shape == (1, SOURCE_LEN, width)
    assert torch.equal(embedding, _gather(hidden, _expected_rows(layout)))
    assert torch.isfinite(loss) and torch.equal(diagnostic, loss.detach())
    loss.backward()
    assert torch.isfinite(hidden.grad).all() and hidden.grad.abs().sum() > 0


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
    other = next(STAND_IN_WIDTHS[name] for name in BACKENDS if name != backend)
    with pytest.raises(DecoderConfigError) as error:
        build_decoders(_plan(backend), backends={DECODER: _backend(other, FakeCSPModule(other))})
    assert error.value.key == "backends.crystal.conditioning_dim"
    decoder, module = _build(backend)
    with pytest.raises(ValueError, match="readout hidden_states must have shape"):
        decoder.forward_condition(_condition(_hidden(width + 8)), targets=_targets())
    for shape in ((2, SOURCE_LEN, width + 8), (2, SOURCE_LEN - 1, width), (SOURCE_LEN, width)):
        with pytest.raises(ValueError, match="conditioning"):
            decoder.backend.training_step(torch.zeros(shape), _targets())
    assert module.loss_calls == []


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("block", "key", "message"),
    [
        (_block(context_tokens=64), f"{KEY}.context_tokens", "gather 128 rows"),
        (_block(atom_token_ids=list(QUERY_IDS[:7])), f"{KEY}.atom_token_ids", "needs 8 ordered"),
        (
            _block(atom_token_ids=list(range(8))),
            f"{KEY}.atom_token_ids",
            "collide with the backend",
        ),
        (_block(atom_token_ids=[VOCAB] * 8), f"{KEY}.atom_token_ids", "distinct nonnegative"),
        (_block(atom_token_ids=DROP), f"{KEY}.atom_token_ids", "collision-free query IDs"),
        (_block(ipa_init_mode="A"), f"{KEY}.ipa_init_mode", "is fixed at 'C'"),
        (_block(ipa_c_scale=0.01), f"{KEY}.ipa_c_scale", "is fixed at 0.001"),
        (
            _block(bridge_out_proj_init_std=0.02),
            f"{KEY}.bridge_out_proj_init_std",
            "is fixed at 0.0",
        ),
        (_block(checkpoint_sha256="0" * 64), f"{KEY}.checkpoint_sha256", "pinned MatterGen CSP"),
        (_block(horizon=720), f"{KEY}.horizon", "is not an option of this decoder"),
        (
            {**_nested_block(), "atom_token_ids": list(QUERY_IDS)},
            f"{KEY}.atom_token_ids",
            "duplicates",
        ),
        (
            {**_nested_block(), "readout": {"positions": "all_valid"}},
            f"{KEY}.readout.positions",
            "selects 'token_ids'",
        ),
    ],
)
def test_backend_presets_refuse_off_preset_crystal_options(backend, block, key, message):
    with pytest.raises(DecoderConfigError, match=message) as error:
        _plan(backend, block=block)
    assert error.value.key == key


@pytest.mark.parametrize("backend", BACKENDS)
def test_condition_builder_query_ids_must_match_the_configuration(backend):
    plan = _plan(backend, block=_block(atom_token_ids=DROP), atom_query_ids=QUERY_IDS)
    assert plan.spec(DECODER).resolved["token_ids"] == QUERY_IDS
    with pytest.raises(DecoderConfigError, match="disagrees with the condition builder") as error:
        _plan(backend, atom_query_ids=QUERY_IDS[::-1])
    assert error.value.key == f"{KEY}.atom_token_ids"


# ---------------------------------------------------------------- readout rows


@pytest.mark.parametrize("backend", BACKENDS)
def test_readout_selects_the_valid_context_rows_and_the_queries(backend):
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    hidden = _hidden(width)
    hidden[:, :, 0] = torch.arange(SEQ_LEN, dtype=torch.float32)  # each row carries its index
    conditioning, loss = decoder.forward_condition(_condition(hidden))
    assert loss is None and module.loss_calls == [] and module.sample_calls == []
    assert conditioning.shape == (len(LAYOUT), SOURCE_LEN, width)
    expected = _expected_rows()
    assert conditioning[:, :, 0].long().tolist() == expected
    assert torch.equal(conditioning, _gather(hidden, expected))
    # The hole rows 100-103 and everything from the first query on stay out of the context.
    assert expected[1][:CONTEXT][96:98] == [99, 104] and expected[1][CONTEXT - 1] == 134


def test_short_context_repeats_the_first_valid_row():
    """Pinned readout rule: fewer than 128 valid rows are left-filled with the first one."""
    decoder, _ = _build("u2_native")
    width = STAND_IN_WIDTHS["u2_native"]
    hidden = _hidden(width, layout=(None,), seq_len=24)
    hidden[:, :, 0] = torch.arange(24, dtype=torch.float32)
    short = ({"first_query": 10, "holes": (2,), "valid": 20, "stray": {}},)
    conditioning, _ = decoder.forward_condition(_condition(hidden, short))
    context = [0, 1, 3, 4, 5, 6, 7, 8, 9]
    expected = [0] * (CONTEXT - len(context)) + context + list(range(10, 18))
    assert conditioning[0, :, 0].long().tolist() == expected
    # With no row before the queries the context repeats the first query row.
    none_before = ({"first_query": 0, "holes": (), "valid": 20, "stray": {}},)
    conditioning, _ = decoder.forward_condition(_condition(hidden, none_before))
    assert conditioning[0, :, 0].long().tolist() == [0] * CONTEXT + list(range(8))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ("missing", "must occur exactly once per example"),
        ("duplicate", "must occur exactly once per example"),
        ("masked", "must occur exactly once per example"),
        ("unordered", "must appear in configured order"),
        ("no_ids", "requires merged-sequence token IDs"),
    ],
)
def test_readout_refuses_missing_duplicate_or_unordered_queries(edit, message):
    decoder, module = _build("u2_native")
    condition = _condition(_hidden(STAND_IN_WIDTHS["u2_native"]))
    token_ids, mask = condition.token_ids.clone(), condition.attention_mask.clone()
    start = LAYOUT[1]["first_query"]
    if edit == "missing":
        token_ids[1, start + 2] = 5
    elif edit == "duplicate":
        token_ids[1, 20] = QUERY_IDS[4]
    elif edit == "masked":
        mask[1, start + 7] = 0
    elif edit == "unordered":
        token_ids[1, start : start + 2] = torch.tensor(QUERY_IDS[1::-1])
    edited = DecoderCondition(
        hidden_states=condition.hidden_states,
        attention_mask=mask,
        token_ids=None if edit == "no_ids" else token_ids,
    )
    with pytest.raises(ValueError, match=message):
        decoder.forward_condition(edited, targets=_targets())
    assert module.loss_calls == []


# ---------------------------------------------------------------- loss branch


@pytest.mark.parametrize("backend", BACKENDS)
def test_training_conditions_the_injected_module_live(backend):
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    hidden = _hidden(width).requires_grad_(True)
    targets = _targets()
    diagnostic, loss = decoder.forward_condition(_condition(hidden), targets=targets, step=3)
    assert len(module.loss_calls) == 1 and module.sample_calls == []
    call = module.loss_calls[0]
    embedding = call["embedding"]
    assert embedding.dtype == torch.float32 and embedding.shape == (len(LAYOUT), SOURCE_LEN, width)
    assert embedding.grad_fn is not None  # live: no detach between the readout and the module
    assert torch.equal(embedding, _gather(hidden, _expected_rows()))
    assert call["batch"]["alm_embedding"] is embedding and call["kwargs"] == {"step": 3}
    assert set(targets) == {"target"}  # the caller's targets are not mutated
    # The wrapper returns (diagnostic, loss): backpropagate through the second item.
    assert loss.shape == () and torch.isfinite(loss) and loss.requires_grad
    assert not diagnostic.requires_grad and torch.equal(diagnostic, loss.detach())
    oracle = _oracle_loss(module, _gather(hidden, _expected_rows()), targets["target"])
    torch.testing.assert_close(loss.double(), oracle, **TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_factory_route_matches_the_pinned_constructor(backend):
    """Identical fake weights and inputs: the factory route equals a directly built decoder."""
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    twin = FakeCSPModule(width)
    twin.load_state_dict(module.state_dict())
    pinned = CrystalDecoder(
        d_model=width,
        atom_token_ids=QUERY_IDS,
        context_tokens=CONTEXT,
        backend=_backend(width, twin),
    )
    hidden = _hidden(width)
    results = []
    for candidate, fake in ((decoder, module), (pinned, twin)):
        states = hidden.clone().requires_grad_(True)
        conditioning, none = candidate.forward_condition(_condition(states))
        assert none is None
        _, loss = candidate.forward_condition(_condition(states), targets=_targets())
        loss.backward()
        grads = {name: p.grad for name, p in fake.named_parameters() if p.requires_grad}
        results.append((conditioning.detach(), loss.detach(), states.grad, grads))
    (cond_a, loss_a, rows_a, grads_a), (cond_b, loss_b, rows_b, grads_b) = results
    assert cond_a.shape == (len(LAYOUT), SOURCE_LEN, width)
    assert torch.equal(cond_a, cond_b) and torch.equal(loss_a, loss_b)
    assert torch.equal(rows_a, rows_b)
    assert grads_a.keys() == grads_b.keys() == _adapter_names(module)
    for name in grads_a:
        assert torch.equal(grads_a[name], grads_b[name]), name


def test_bfloat16_states_reach_the_module_as_float32():
    decoder, module = _build("u2_native")
    hidden = _hidden(STAND_IN_WIDTHS["u2_native"]).bfloat16().requires_grad_(True)
    _, loss = decoder.forward_condition(_condition(hidden), targets=_targets())
    embedding = module.loss_calls[0]["embedding"]
    assert embedding.dtype == torch.float32 and embedding.grad_fn is not None
    assert torch.equal(embedding, _gather(hidden, _expected_rows()).float())
    loss.backward()
    assert hidden.grad.dtype == torch.bfloat16 and hidden.grad.abs().sum() > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_backprop_reaches_adapters_and_selected_rows_not_the_core(backend):
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    prefix = "backend._diffusion_module."
    trainable = {name for name, p in decoder.named_parameters() if p.requires_grad}
    assert trainable == {prefix + name for name in _adapter_names(module)}
    assert len(trainable) == 6
    core = module.model.gemnet.core
    assert not any(p.requires_grad for p in core.parameters())

    hidden = _hidden(width).requires_grad_(True)
    _, loss = decoder.forward_condition(_condition(hidden), targets=_targets())
    loss.backward()
    for name, parameter in decoder.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name
        else:
            assert parameter.grad is None, name
    selected = torch.zeros(len(LAYOUT), SEQ_LEN, dtype=torch.bool)
    for b, rows in enumerate(_expected_rows()):
        selected[b, rows] = True
    row_grad = hidden.grad.abs().sum(dim=-1)
    assert torch.all(row_grad[~selected] == 0) and torch.all(row_grad[selected] > 0)

    frozen = {name: p.detach().clone() for name, p in core.named_parameters()}
    before = {name: p.detach().clone() for name, p in decoder.named_parameters() if p.requires_grad}
    optimizer = torch.optim.SGD([p for p in decoder.parameters() if p.requires_grad], lr=0.1)
    optimizer.step()
    for name, parameter in decoder.named_parameters():
        if parameter.requires_grad:
            assert not torch.equal(parameter.detach(), before[name]), name
    for name, parameter in core.named_parameters():
        assert torch.equal(parameter, frozen[name]), name


def test_training_policy_freezes_the_core_by_default():
    decoder, module = _build("u2_native")
    core = list(module.model.gemnet.core.parameters())
    assert decoder.backend.train_diffusion is False
    assert decoder.configure_training(train_diffusion=True) is decoder
    assert all(p.requires_grad for p in module.parameters())
    decoder.configure_training()
    assert not any(p.requires_grad for p in core)
    assert {n for n, p in module.named_parameters() if p.requires_grad} == _adapter_names(module)
    with pytest.raises(TypeError, match="train_diffusion must be bool"):
        decoder.configure_training(train_diffusion=1)


def test_zero_gate_gets_the_first_update_then_upstream_gradients():
    """A zero bridge output blocks upstream gradients until its own first update."""
    width = STAND_IN_WIDTHS["u2_native"]
    torch.manual_seed(0)
    decoder, module = _build("u2_native", module=FakeCSPModule(width, gate=0.0))
    gate = module.model.gemnet.bridge_gate
    upstream = [
        module.model.property_embeddings_adapt.proj.weight,
        module.model.gemnet.cond_adapt_layers.weight,
    ]
    optimizer = torch.optim.SGD([p for p in decoder.parameters() if p.requires_grad], lr=1.0)
    targets = _targets()

    hidden = _hidden(width).requires_grad_(True)
    _, loss = decoder.forward_condition(_condition(hidden), targets=targets)
    loss.backward()
    assert gate.grad.abs().sum() > 0
    assert torch.all(hidden.grad == 0) and all(torch.all(p.grad == 0) for p in upstream)
    optimizer.step()
    optimizer.zero_grad()
    assert gate.abs().sum() > 0

    hidden = _hidden(width).requires_grad_(True)
    _, loss = decoder.forward_condition(_condition(hidden), targets=targets)
    loss.backward()
    assert hidden.grad.abs().sum() > 0 and all(p.grad.abs().sum() > 0 for p in upstream)


@pytest.mark.parametrize("backend", BACKENDS)
def test_excluded_rows_do_not_change_conditioning_or_loss(backend):
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    hidden, targets = _hidden(width), _targets()
    _, loss = decoder.forward_condition(_condition(hidden), targets=targets)
    expected = _expected_rows()
    selected = torch.zeros(len(LAYOUT), SEQ_LEN, dtype=torch.bool)
    for b, rows in enumerate(expected):
        selected[b, rows] = True

    # Padding, holes, answer rows and rows before the 128-row window change, even to NaN.
    noise = 50.0 * torch.randn(hidden.shape, generator=torch.Generator().manual_seed(9))
    changed = torch.where(selected.unsqueeze(-1), hidden, hidden + noise)
    changed[1, 101] = NAN
    changed[0, 0] = NAN
    _, same = decoder.forward_condition(_condition(changed), targets=targets)
    assert torch.equal(same, loss)
    assert torch.equal(module.loss_calls[1]["embedding"], module.loss_calls[0]["embedding"])

    # Positive control: one selected context row changes the loss.
    moved = hidden.clone()
    moved[0, expected[0][5]] += 3.0
    _, moved_loss = decoder.forward_condition(_condition(moved), targets=targets)
    assert not torch.equal(moved_loss, loss)
    # A non-finite selected row is refused before the module runs.
    broken = hidden.clone()
    broken[1, expected[1][-1]] = NAN
    with pytest.raises(ValueError, match="non-finite values"):
        decoder.forward_condition(_condition(broken), targets=targets)
    assert len(module.loss_calls) == 3


def test_empty_or_non_finite_supervision_is_refused():
    decoder, module = _build("u2_native")
    condition = _condition(_hidden(STAND_IN_WIDTHS["u2_native"]))
    with pytest.raises(ValueError, match="targets list must be nonempty"):
        decoder.forward_condition(condition, targets=[])
    bad = _targets()
    bad["target"][0, 0] = NAN
    with pytest.raises(RuntimeError, match="Non-finite MatterGen diffusion loss"):
        decoder.forward_condition(condition, targets=bad)
    assert len(module.loss_calls) == 1


def test_target_structures_become_graphs_inside_the_loss_branch_only(monkeypatch, mattergen_guard):
    """Fixture coverage: stand-in ``mattergen`` modules record the conversion."""
    calls: list[tuple] = []

    class ChemGraph(dict):
        def __init__(self, **fields):
            super().__init__(fields)
            calls.append(("graph", self))

    class Collated(dict):
        def to(self, device):
            calls.append(("to", torch.device(device)))
            return self

    def symmetrize_lattice(graph):
        calls.append(("symmetrize", graph))
        return graph

    def set_chemical_system_string(graph):
        calls.append(("chemical_system", graph))
        return graph

    def collate(graphs):
        calls.append(("collate", list(graphs)))
        return Collated(target=torch.zeros(len(graphs), FAKE_WIDTH))

    stand_ins = {
        "mattergen": {},
        "mattergen.common": {},
        "mattergen.common.data": {},
        "mattergen.common.data.chemgraph": {"ChemGraph": ChemGraph},
        "mattergen.common.data.collate": {"collate": collate},
        "mattergen.common.data.transform": {
            "symmetrize_lattice": symmetrize_lattice,
            "set_chemical_system_string": set_chemical_system_string,
        },
    }
    for name, attributes in stand_ins.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        mattergen_guard.allowed.add(name)

    decoder, fake = _build("u2_native")
    condition = _condition(_hidden(STAND_IN_WIDTHS["u2_native"]))
    structures = [
        {
            "frac": torch.rand(2, 3),
            "cell": 4.0 * torch.eye(3),
            "atomic_numbers": torch.tensor([8, 12]),
        },
        {
            "frac": torch.rand(3, 3),
            "cell": 5.0 * torch.eye(3),
            "atomic_numbers": torch.tensor([3, 3, 9]),
        },
    ]
    decoder.forward_condition(condition)
    decoder.generate_condition(condition)
    assert calls == []

    _, loss = decoder.forward_condition(condition, targets=structures)
    assert torch.isfinite(loss)
    graphs = [graph for kind, graph in calls if kind == "graph"]
    assert len(graphs) == 2
    for graph, structure in zip(graphs, structures, strict=True):
        assert (
            graph["pos"] is structure["frac"]
            and graph["atomic_numbers"] is structure["atomic_numbers"]
        )
        assert torch.equal(graph["cell"], structure["cell"].unsqueeze(0))
        assert graph["num_atoms"].tolist() == [len(structure["atomic_numbers"])]
    kinds = [kind for kind, _ in calls]
    assert kinds == ["graph", "symmetrize", "chemical_system"] * 2 + ["collate", "to"]
    batch = fake.loss_calls[0]["batch"]
    assert (
        type(batch).__name__ == "Collated"
        and batch["alm_embedding"] is fake.loss_calls[0]["embedding"]
    )


# ---------------------------------------------------------------- generation


@pytest.mark.parametrize("backend", BACKENDS)
def test_sampling_stub_receives_each_request_context(backend, monkeypatch):
    width = STAND_IN_WIDTHS[backend]
    decoder, module = _build(backend)
    forwarded: list[dict] = []
    original = decoder.backend.generate

    def spy(conditioning, **kwargs):
        forwarded.append(kwargs)
        return original(conditioning, **kwargs)

    monkeypatch.setattr(decoder.backend, "generate", spy)
    first, second = _hidden(width, seed=0), _hidden(width, seed=4)
    options = {"atomic_numbers": [8, 12], "diffusion_steps": 7, "guidance_scale": 2.0}
    samples = decoder.generate_condition(_condition(first), num_samples=2, **options)
    decoder.generate_condition(_condition(second), num_samples=2, **options)
    assert samples == [f"data_fake_{b}_{s}" for b in range(2) for s in range(2)]
    assert forwarded == [{"num_samples": 2, **options}] * 2
    assert module.loss_calls == [] and len(module.sample_calls) == 2
    for call, hidden in zip(module.sample_calls, (first, second), strict=True):
        conditioning = call["conditioning"]
        assert conditioning.dtype == torch.float32 and not conditioning.requires_grad
        assert torch.equal(conditioning, _gather(hidden, _expected_rows()))
        # The backend consumes the composition and sampler settings; a stub sees only the
        # context and the count, which is why it cannot qualify real CSP sampling.
        assert call["num_samples"] == 2 and call["kwargs"] == {}
    assert not torch.equal(
        module.sample_calls[0]["conditioning"], module.sample_calls[1]["conditioning"]
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_samples": 0}, "num_samples must be a positive integer"),
        ({"num_samples": True}, "num_samples must be a positive integer"),
        ({"num_samples": 1.5}, "num_samples must be a positive integer"),
        ({"diffusion_steps": 0}, "diffusion_steps must be a positive integer"),
        ({"diffusion_steps": 2.0}, "diffusion_steps must be a positive integer"),
        ({}, r"requires atomic_numbers \(fixed composition\)"),
    ],
)
def test_sampling_arguments_and_composition_are_checked_before_mattergen(options, message):
    width = STAND_IN_WIDTHS["u2_native"]
    torch.manual_seed(0)
    decoder, module = _build("u2_native", module=FakeCSPModule(width, sampler=False))
    with pytest.raises(ValueError, match=message):
        decoder.generate_condition(_condition(_hidden(width)), **options)
    assert module.loss_calls == [] and module.sample_calls == []
