"""U2 backbone adapters in PRISM's torchtune LoRA format (``src/backends/u2_lora_export.py``).

The U2 adapters (``src.backends.u2_lora``) act through a torch function mode inside U2's own
forwards; PRISM's LoRA tooling (``src/utils/lora_utils.py``) works on module-calling models. These
tests pin that an exported adapter, loaded by that tooling into the module-form toy U2 of the M13
tests (the paths of the bound plan's linears), gives the outputs of the adapted toy: through
``apply_lora_torchtune`` + ``load_lora_adapter`` (with torchtune when it is installed, skipped
otherwise; a stand-in that mirrors torchtune's ``LoRALinear`` runs everywhere) and through
``merge_lora_into_base`` on plain linears. They also pin the exported tensors against
``W + alpha / rank * B @ A``, the sidecar, the refusals and the command line, on a synthetic
``state.pt`` and on a checkpoint of a toy training run. Nothing is downloaded. Results are wiring
evidence, not checkpoint parity.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F
from src.backends import u2_lora, u2_lora_export
from src.backends.u2_lora import LORA_TARGETS, U2BackboneLoRA, U2LoRASettings
from src.backends.u2_lora_export import (
    U2LoRAExportError,
    adapter_from_checkpoint,
    adapter_from_lora,
    check_fits,
    lora_identity,
    write_adapter,
)
from src.backends.u2_native import prepare_native_batch
from src.utils import lora_utils
from src.utils.lora_utils import apply_lora_torchtune, load_lora_adapter, merge_lora_into_base
from tools import export_u2_lora as cli
from torch import nn

from test_train_u2_backend import LOADER, install, run, section
from test_u2_native_contract import (
    EOA,
    SYNTHETIC,
    build_toy,
    native,
    oracle_logits,
    projector,
    sample,
    text_pack,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
RANK, ALPHA = 4, 8.0
LORA = {"rank": RANK, "alpha": ALPHA}
TOY_LABELS = (
    "model.layers.0.attention.query_key_value",
    "model.layers.0.attention.dense",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.1.attention.query_key_value",
    "model.layers.1.attention.dense",
    "model.layers.1.mlp.shared_experts.gate_proj",
    "model.layers.1.mlp.shared_experts.up_proj",
    "model.layers.1.mlp.shared_experts.down_proj",
)
CONFIG_DIGEST = "c" * 64


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ---- torchtune, or a stand-in that mirrors it ------------------------------------------------


class StandInLoRALinear(nn.Module):
    """torchtune's ``LoRALinear`` as PRISM builds it (no quantized base, no DoRA).

    Base ``weight`` and ``bias`` parameters, ``lora_a`` ``[rank, in]`` and ``lora_b``
    ``[out, rank]`` linears without bias (Kaiming-uniform and zero), forward
    ``F.linear(x, W, b) + alpha / rank * lora_b(lora_a(dropout(x)))``.
    """

    def __init__(self, in_dim, out_dim, rank, alpha, dropout=0.0, use_bias=False):
        super().__init__()
        self.in_dim, self.out_dim, self.rank, self.alpha = in_dim, out_dim, rank, alpha
        self.use_bias = use_bias
        base = nn.Linear(in_dim, out_dim, bias=use_bias)
        self.register_parameter("weight", nn.Parameter(base.weight.detach().clone()))
        bias = nn.Parameter(base.bias.detach().clone()) if use_bias else None
        self.register_parameter("bias", bias)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Linear(in_dim, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def adapter_params(self):
        return ["lora_a.weight", "lora_b.weight"]

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        lora_out = self.lora_a(self.dropout(x))
        lora_out = (self.alpha / self.rank) * self.lora_b(lora_out)
        return out + lora_out


def _get_adapter_params(model):
    """torchtune's ``get_adapter_params``: each module's ``adapter_params()``, by full key."""
    found = {}
    for key, value in model.state_dict(keep_vars=True).items():
        owner, _, leaf = key.rpartition(".")
        holder, _, part = owner.rpartition(".")
        module = model.get_submodule(holder)
        if callable(getattr(module, "adapter_params", None)) and (
            f"{part}.{leaf}" in module.adapter_params()
        ):
            found[key] = value
    return found


def _set_trainable_params(model, adapter_params):
    for key, value in model.state_dict(keep_vars=True).items():
        if isinstance(value, nn.Parameter):
            value.requires_grad_(key in adapter_params)


@pytest.fixture(params=["torchtune", "stand-in"])
def peft(request, monkeypatch):
    """``torchtune.modules.peft`` for ``lora_utils``: the real one (skipped without it) or the stand-in."""
    if request.param == "torchtune":
        return pytest.importorskip("torchtune.modules.peft")
    module = ModuleType("torchtune.modules.peft")
    module.LoRALinear = StandInLoRALinear
    module.get_adapter_params = _get_adapter_params
    module.set_trainable_params = _set_trainable_params
    for key in ("torchtune", "torchtune.modules"):
        monkeypatch.setitem(sys.modules, key, ModuleType(key))
    monkeypatch.setitem(sys.modules, "torchtune.modules.peft", module)
    return module


@contextlib.contextmanager
def default_dtype(dtype):
    """``LoRALinear`` builds its tensors in the default dtype; the toy is float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _torchtune_model(oracle, meta, adapter_path):
    """The module toy with ``LoRALinear`` layers from the sidecar, loaded from the adapter file."""
    model = copy.deepcopy(oracle)
    with default_dtype(next(oracle.parameters()).dtype):
        apply_lora_torchtune(
            model,
            rank=meta["rank"],
            alpha=meta["alpha"],
            dropout=meta["dropout"],
            target_modules=meta["target_modules"],
        )
    assert check_fits(model, adapter_path, route="load") == len(meta["module_paths"])
    load_lora_adapter(model, str(adapter_path), expected_rank=meta["rank"])
    return model.eval()


# ---- helpers ------------------------------------------------------------------------------


def _settings(**changes):
    return u2_lora.parse_settings({**LORA, **changes})


def _perturb(lora, seed=11, scale=0.05):
    """Give every ``lora_b`` a nonzero value, as a few optimizer steps would."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for pair in lora.adapters.values():
            pair.lora_b.copy_(scale * torch.randn(pair.lora_b.shape, generator=gen))


def _trained(dtype=torch.float64, *, seed=3, **changes):
    """A bound toy, its unbound module copy and adapters whose ``lora_b`` moved."""
    forward, oracle = native(dtype)
    lora = U2BackboneLoRA(forward, _settings(**changes), seed=seed)
    _perturb(lora)
    return forward, oracle, lora


def _text():
    return text_pack(sample(0), sample(1, context=(3,), answer=(8, 9, 10, 11, EOA)), pad=2)


def _adapted(forward, lora, text):
    """Logits of the adapted toy: the v1 functional forward and the module forward, in the mode."""
    batch = prepare_native_batch(text, {}, SYNTHETIC)
    with lora.applied() as calls:
        functional = forward.forward(batch, projector()).logits.detach()
    lora.check_applied(calls, 1)
    with torch.no_grad(), lora.applied() as calls:
        module = oracle_logits(forward._bound.model, text, forward.dtype)
    lora.check_applied(calls, 1)
    torch.testing.assert_close(functional, module, rtol=1e-12, atol=1e-12)
    return module


def _pair(lora, label):
    pair = lora.adapters[label.replace(".", "-")]
    return pair.lora_a.detach(), pair.lora_b.detach()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _trainable(lora):
    """The trainable tensors as ``ModelArmAdapter`` keeps them: connector, then backbone_lora."""
    tensors = {"connector.frontend.0.weight": torch.ones(2, 3)}
    tensors.update(
        {f"backbone_lora.{key}": value.clone() for key, value in lora.state_dict().items()}
    )
    return tensors


def _write_state(root, lora, *, step=3, trainable=None, identity=None, **changes):
    """Write a checkpoint laid out as ``ModelTrainer.save_checkpoint`` writes one."""
    directory = root / "checkpoints" / f"step-{step:06d}"
    directory.mkdir(parents=True)
    if identity is None:
        identity = {
            "arm": "u2_native",
            "backend": "u2_native",
            "model_id": "fixture/u2-toy:nvidia",
            "backbone_lora": lora.identity(),
        }
    state = {
        "schema": "prism.arm_workflow_checkpoint.v1",
        "arm": "u2_native",
        "identity": identity,
        "config_digest": CONFIG_DIGEST,
        "plan_digest": "b" * 64,
        "manifest_digest": "d" * 64,
        "ranks": 2,
        "next_window": step,
        "stepped_windows": step,
        "nonfinite_streak": 0,
        "trainable": _trainable(lora) if trainable is None else trainable,
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.0, "params": [0]}]},
        "scheduler": {"last_epoch": step},
    }
    state.update(changes)
    torch.save(state, directory / "state.pt")
    return directory


def _write_run(root, options, config_digest=CONFIG_DIGEST):
    """A ``run_manifest.json`` with the parts the exporter reads."""
    record = {
        "schema": "prism.arm_workflow_run.v1",
        "config_digest": config_digest,
        "config": {"arm": "u2_native", "options": options},
    }
    (root / "run_manifest.json").write_text(json.dumps(record), encoding="utf-8")


# ---- the format -----------------------------------------------------------------------------


def test_the_checkpoint_layout_constants_are_the_trainers():
    from src.training import arm_workflow as aw
    from src.training import backend_train as bt

    assert u2_lora_export.CHECKPOINT_SCHEMA == aw.CHECKPOINT_SCHEMA
    assert (u2_lora_export.STATE_FILE, u2_lora_export.RUN_FILE) == (aw.STATE_FILE, aw.RUN_FILE)
    assert u2_lora_export.GROUP == bt.LORA == u2_lora.OPTION


@pytest.mark.parametrize("dtype", (torch.float64, torch.float32, torch.bfloat16), ids=str)
def test_the_recomputed_identity_is_the_adapters_own(dtype):
    forward, _ = native(dtype)
    for changes in ({}, {"target_modules": ["up_proj", "dense"]}, {"rank": 2, "alpha": 3}):
        lora = U2BackboneLoRA(forward, _settings(**changes), seed=0)
        tensors = next(lora.parameters()).dtype
        code = u2_lora._code_digest()
        assert lora_identity(lora.settings, lora.labels, tensors, code) == lora.identity()
        assert lora_identity(lora.settings, lora.labels[::-1], tensors, code) != lora.identity()
        adapter = adapter_from_lora(lora)
        assert adapter.meta["dtype"] == ("float64" if dtype == torch.float64 else "float32")
        assert adapter.meta["u2_lora"]["identity"] == lora.identity()


def test_the_exported_tensors_are_the_adapters_at_their_linears_paths():
    """torchtune-free: each exported pair gives its linear ``W + alpha / rank * B @ A`` exactly."""
    forward, oracle, lora = _trained()
    adapter = adapter_from_lora(lora)
    keys = [f"{label}.{part}.weight" for label in TOY_LABELS for part in ("lora_a", "lora_b")]
    assert list(adapter.state) == keys and adapter.paths == TOY_LABELS
    meta = adapter.meta
    assert (meta["rank"], meta["alpha"], meta["dropout"]) == (RANK, ALPHA, 0.0)
    assert meta["target_modules"] == list(LORA_TARGETS) and adapter.rank == RANK
    scale = meta["alpha"] / meta["rank"]
    assert scale == lora.scale == meta["scale"] == adapter.alpha / adapter.rank
    gen = torch.Generator().manual_seed(5)
    for label in TOY_LABELS:
        a, b = adapter.state[f"{label}.lora_a.weight"], adapter.state[f"{label}.lora_b.weight"]
        live_a, live_b = _pair(lora, label)
        assert torch.equal(a, live_a) and torch.equal(b, live_b)
        assert a.dtype == b.dtype == torch.float64 and not (a.requires_grad or b.requires_grad)
        assert a.data_ptr() != live_a.data_ptr() and a.is_contiguous() and a.device.type == "cpu"
        weight = forward._bound.model.get_submodule(label).weight
        assert tuple(weight.shape) == (b.shape[0], a.shape[1])
        # The module toy holds the same linear at the same path.
        plain = oracle.get_submodule(label)
        assert type(plain) is nn.Linear and torch.equal(plain.weight, weight)
        merged = weight + scale * (b @ a)
        assert torch.equal(merged, weight + lora.scale * (live_b @ live_a))
        # What the mode adds to F.linear(x, W) is the map of W + scale * B @ A.
        x = torch.randn((3, weight.shape[1]), dtype=torch.float64, generator=gen)
        with torch.no_grad(), lora.applied():
            adapted = F.linear(x, weight)
        torch.testing.assert_close(adapted, F.linear(x, merged), rtol=1e-12, atol=1e-12)
        assert not torch.allclose(adapted, F.linear(x, weight))


def test_the_sidecar_is_the_one_lora_utils_reads(tmp_path):
    _, _, lora = _trained()
    written = write_adapter(adapter_from_lora(lora), tmp_path)
    assert written.adapter == tmp_path / "lora_adapter.pt"
    assert written.meta == tmp_path / "lora_adapter.pt.meta.json"
    meta = lora_utils._load_adapter_meta(str(written.adapter))
    assert meta == written.record == json.loads(written.meta.read_text(encoding="utf-8"))
    assert list(meta)[:3] == ["rank", "alpha", "target_modules"]
    assert meta["adapter_sha256"] == _sha256(written.adapter)
    assert meta["adapter_file"] == "lora_adapter.pt" and meta["checkpoint"] is None
    assert meta["u2_lora"] == {
        "implementation": u2_lora.IMPLEMENTATION,
        "code_sha256": _sha256(ROOT / "src" / "backends" / "u2_lora.py"),
        "identity": lora.identity(),
    }
    assert meta["exporter_sha256"] == _sha256(ROOT / "src" / "backends" / "u2_lora_export.py")
    assert meta["module_paths"] == list(TOY_LABELS) and meta["model_class"] == "LLaDA2MoeModelLM"
    # The adapter file is a plain mapping of tensors that loads with weights_only=True.
    state = torch.load(written.adapter, map_location="cpu", weights_only=True)
    assert list(state) == list(adapter_from_lora(lora).state)
    assert all(type(value) is torch.Tensor for value in state.values())
    # No temporary file is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "lora_adapter.pt",
        "lora_adapter.pt.meta.json",
    ]


# ---- round trips through lora_utils -------------------------------------------------------


def test_torchtune_layers_loaded_from_the_export_give_the_adapted_outputs(peft, tmp_path):
    """(a) apply_lora_torchtune + load_lora_adapter on the module toy = the toy in the mode."""
    forward, oracle, lora = _trained()
    text = _text()
    adapted = _adapted(forward, lora, text)
    frozen = oracle_logits(oracle, text, torch.float64)
    assert float((adapted - frozen).abs().max()) > 1e-2  # the adapters change the logits
    written = write_adapter(adapter_from_lora(lora), tmp_path)
    model = _torchtune_model(oracle, written.record, written.adapter)
    got = oracle_logits(model, text, torch.float64)
    torch.testing.assert_close(got, adapted, rtol=1e-12, atol=1e-12)
    # The leaf labels also wrapped the routed experts; those keep lora_b at zero.
    suffix = ".lora_a.weight"
    paths = [key[: -len(suffix)] for key in model.state_dict() if key.endswith(suffix)]
    layers = {path: model.get_submodule(path) for path in paths}
    assert all(isinstance(layer, peft.LoRALinear) for layer in layers.values())
    extra = sorted(set(layers) - set(TOY_LABELS))
    assert set(TOY_LABELS) <= set(layers) and extra
    assert all(".mlp.experts." in key for key in extra)
    assert not any(bool(layers[key].lora_b.weight.any()) for key in extra)
    for label in TOY_LABELS:
        a, b = _pair(lora, label)
        assert torch.equal(layers[label].lora_a.weight, a)
        assert torch.equal(layers[label].lora_b.weight, b)
    # The sidecar's rank guards the load.
    with pytest.raises(ValueError, match="rank=4"):
        load_lora_adapter(model, str(written.adapter), expected_rank=8)


def test_merge_lora_into_base_folds_the_export_into_plain_linears(tmp_path):
    """(b) merge_lora_into_base(exported) gives plain linears the adapted outputs."""
    forward, oracle, lora = _trained()
    text = _text()
    adapted = _adapted(forward, lora, text)
    written = write_adapter(adapter_from_lora(lora), tmp_path / "out" / "adapter.pt")
    assert written.meta.name == "adapter.pt.meta.json"
    merged = copy.deepcopy(oracle)
    before = {key: value.clone() for key, value in merged.state_dict().items()}
    assert check_fits(merged, written.adapter, route="merge") == len(TOY_LABELS)
    merge_lora_into_base(merged, str(written.adapter), alpha=written.record["alpha"])
    weights = {f"{label}.weight": label for label in TOY_LABELS}
    for key, value in merged.state_dict().items():
        if key in weights:
            a, b = _pair(lora, weights[key])
            assert torch.equal(value, before[key] + lora.scale * (b @ a)), key
        else:
            assert torch.equal(value, before[key]), key
    torch.testing.assert_close(
        oracle_logits(merged, text, torch.float64), adapted, rtol=1e-10, atol=1e-10
    )
    # The sidecar's alpha guards the merge scale.
    with pytest.raises(ValueError, match="alpha=8.0"):
        merge_lora_into_base(copy.deepcopy(oracle), str(written.adapter), alpha=16.0)


def test_a_model_rooted_at_the_backbone_takes_a_stripped_export(tmp_path):
    forward, oracle, lora = _trained()
    text = _text()
    adapted = _adapted(forward, lora, text)
    adapter = adapter_from_lora(lora, strip_prefix="model.")
    assert adapter.paths == tuple(label.removeprefix("model.") for label in TOY_LABELS)
    assert adapter.meta["strip_prefix"] == "model."
    written = write_adapter(adapter, tmp_path)
    merged = copy.deepcopy(oracle)
    # Rooted at the LM, the stripped paths are not there; at the backbone they all are.
    with pytest.raises(U2LoRAExportError, match="10 of 10 linears.*not in the model"):
        check_fits(merged, written.adapter, route="merge")
    assert check_fits(merged.model, written.adapter, route="merge") == len(TOY_LABELS)
    merge_lora_into_base(merged.model, str(written.adapter), alpha=ALPHA)
    torch.testing.assert_close(
        oracle_logits(merged, text, torch.float64), adapted, rtol=1e-10, atol=1e-10
    )
    prefixed = adapter_from_lora(lora, key_prefix="backbone.")
    assert prefixed.paths == tuple(f"backbone.{label}" for label in TOY_LABELS)
    holder = nn.Module()
    holder.backbone = copy.deepcopy(oracle)
    assert check_fits(holder, prefixed, route="merge") == len(TOY_LABELS)


def test_check_fits_refuses_a_model_of_other_shapes():
    _, oracle, lora = _trained()
    adapter = adapter_from_lora(lora)
    other = build_toy(torch.float64, intermediate_size=20)
    with pytest.raises(U2LoRAExportError, match=r"3 of 10 linears.*mlp.gate_proj: weight"):
        check_fits(other, adapter, route="merge")
    wide = copy.deepcopy(oracle)
    with default_dtype(torch.float64):
        wide.model.layers[0].attention.dense = StandInLoRALinear(32, 2048, rank=2, alpha=4.0)
    with pytest.raises(U2LoRAExportError, match=r"attention.dense: LoRA shapes"):
        check_fits(wide, adapter, route="load")
    # Same shapes, another alpha: load_lora_adapter would mis-scale it without an error.
    with default_dtype(torch.float64):
        wide.model.layers[0].attention.dense = StandInLoRALinear(32, 2048, rank=4, alpha=16.0)
    with pytest.raises(U2LoRAExportError, match=r"dense: LoRA scale 16.0 / 4 is not .* 8.0 / 4"):
        check_fits(wide, adapter, route="load")
    with pytest.raises(U2LoRAExportError, match="no lora_a tensors"):
        check_fits(oracle, u2_lora_export.ExportedAdapter({}, {}), route="merge")
    # The route must match the model: a merge target holds plain linears, a load target
    # holds LoRALinear layers at every exported path.
    with pytest.raises(U2LoRAExportError, match=r"attention.dense: a LoRALinear, which merge"):
        check_fits(wide, adapter, route="merge")
    with pytest.raises(U2LoRAExportError, match=r"a plain linear, which load_lora_adapter"):
        check_fits(oracle, adapter, route="load")
    with pytest.raises(U2LoRAExportError, match="route must be one of"):
        check_fits(oracle, adapter, route="both")


# ---- checkpoints ----------------------------------------------------------------------------


def test_a_checkpoint_exports_the_adapters_it_holds(tmp_path):
    _, _, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora)
    adapter = adapter_from_checkpoint(checkpoint, _settings(learning_rate=1e-3))
    live = adapter_from_lora(lora)
    assert list(adapter.state) == list(live.state)
    assert all(torch.equal(adapter.state[key], live.state[key]) for key in live.state)
    record = adapter.meta["checkpoint"]
    assert record["sha256"] == _sha256(checkpoint / "state.pt")
    assert (record["file"], record["step_dir"], record["next_window"]) == (
        "state.pt",
        "step-000003",
        3,
    )
    assert record["identity"]["backbone_lora"] == adapter.meta["u2_lora"]["identity"]
    assert record["config_digest"] == CONFIG_DIGEST
    # The state.pt file itself, a mapping of the run's options and the run manifest all serve.
    same = adapter_from_checkpoint(checkpoint / "state.pt", {**LORA, "learning_rate": 1e-3})
    assert same.meta == adapter.meta
    _write_run(tmp_path / "run", {"example_loader": LOADER, "backbone_lora": dict(LORA)})
    assert adapter_from_checkpoint(checkpoint).meta == adapter.meta
    # The settings order the checkpoint's keys by the plan, not by their order in the file.
    shuffled = dict(reversed(list(_trainable(lora).items())))
    other = _write_state(tmp_path / "shuffled", lora, trainable=shuffled)
    assert list(adapter_from_checkpoint(other, _settings()).state) == list(live.state)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda t: {k: v for k, v in t.items() if not k.startswith("backbone_lora.")},
            "holds no backbone_lora tensors",
        ),
        (
            lambda t: {
                k: v
                for k, v in t.items()
                if not k.endswith("model-layers-1-attention-dense.lora_b")
            },
            r"without both lora_a and lora_b: model\.layers\.1\.attention\.dense",
        ),
        (
            lambda t: {k: v for k, v in t.items() if "model-layers-1-attention-dense." not in k},
            "or it lacks adapters it trained",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model-layers-0-attention-dense.lora_b": torch.zeros(
                    2048, 3, dtype=torch.float64
                ),
            },
            r"attention\.dense: lora_a \(4, 32\) and lora_b \(2048, 3\)",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model-layers-0-mlp-up_proj.lora_a": torch.zeros(4, 2048),
            },
            "floating dtype",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model-layers-0-mlp-up_proj.lora_a": torch.zeros(
                    4, 2048, dtype=torch.long
                ),
            },
            "floating dtype",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model-layers-1-mlp-shared_experts-down_proj.lora_b": torch.full(
                    (2048, 4), float("nan"), dtype=torch.float64
                ),
            },
            "non-finite",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model-layers-1-mlp-experts-0-up_proj.lora_a": torch.zeros(
                    4, 2048, dtype=torch.float64
                ),
            },
            "is not an adaptable U2 linear",
        ),
        (
            lambda t: {**t, "backbone_lora.scale": torch.ones(())},
            "unexpected tensor backbone_lora.scale",
        ),
        (
            lambda t: {
                **t,
                "backbone_lora.adapters.model.layers.0.attention.dense.lora_a": torch.ones(4, 32),
            },
            "unexpected tensor",
        ),
    ],
    ids=[
        "frozen",
        "half",
        "missing",
        "rank",
        "float32",
        "long",
        "nan",
        "routed",
        "stray",
        "dotted",
    ],
)
def test_a_checkpoint_with_bad_adapter_tensors_is_refused(tmp_path, change, match):
    _, _, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora, trainable=change(_trainable(lora)))
    with pytest.raises(U2LoRAExportError, match=match):
        adapter_from_checkpoint(checkpoint, _settings())


def test_settings_that_did_not_train_the_checkpoint_are_refused(tmp_path):
    """Rank, alpha, dropout, targets and the u2_lora code must be the ones that trained it."""
    _, _, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora)
    cases = (
        (_settings(rank=8), "rank mismatch: the adapters have rank 4, the settings say 8"),
        (_settings(alpha=16), r"identity .* alpha 16\.0.*another alpha"),
        (_settings(target_modules=["dense", "query_key_value"]), "target mismatch"),
        (U2LoRASettings(RANK, ALPHA, 0.05), "dropout 0.05: the U2 adapters are trained without"),
        ({**LORA, "dropout": 0.1}, "dropout 0.1"),
        ({**LORA, "r": 4}, "invalid adapter settings: unknown options.backbone_lora keys"),
    )
    for settings, match in cases:
        with pytest.raises(U2LoRAExportError, match=match):
            adapter_from_checkpoint(checkpoint, settings)
    with pytest.raises(U2LoRAExportError, match="identity"):
        adapter_from_checkpoint(checkpoint, _settings(), code_digest="0" * 64)
    with pytest.raises(U2LoRAExportError, match="code_digest must be 64 lowercase hex"):
        adapter_from_checkpoint(checkpoint, _settings(), code_digest="ABC")
    # The digest of the u2_lora.py that trained it is this tree's.
    code = _sha256(ROOT / "src" / "backends" / "u2_lora.py")
    assert adapter_from_checkpoint(checkpoint, _settings(), code_digest=code).rank == RANK
    with pytest.raises(TypeError, match="settings must be U2LoRASettings or a mapping"):
        adapter_from_checkpoint(checkpoint, [4, 8.0])


def test_a_checkpoint_other_than_an_adapter_checkpoint_is_refused(tmp_path):
    _, _, lora = _trained()
    cases = (
        (_write_state(tmp_path / "a", lora, schema="other"), "not a trainer checkpoint"),
        (
            _write_state(tmp_path / "b", lora, identity={"arm": "u2_native"}),
            "records no backbone_lora identity",
        ),
        (_write_state(tmp_path / "c", lora, trainable=[1, 2]), "holds no trainable tensors"),
    )
    for checkpoint, match in cases:
        with pytest.raises(U2LoRAExportError, match=match):
            adapter_from_checkpoint(checkpoint, _settings())
    bad = tmp_path / "d" / "state.pt"
    bad.parent.mkdir()
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(U2LoRAExportError, match="does not load with weights_only=True"):
        adapter_from_checkpoint(bad, _settings())
    with pytest.raises(FileNotFoundError):
        adapter_from_checkpoint(tmp_path / "missing", _settings())


def test_the_run_manifest_must_be_the_checkpoints_and_set_the_adapters(tmp_path):
    _, _, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora)
    with pytest.raises(U2LoRAExportError, match="no adapter settings were given"):
        adapter_from_checkpoint(checkpoint)
    _write_run(tmp_path / "run", {"backbone_lora": dict(LORA)}, config_digest="e" * 64)
    with pytest.raises(U2LoRAExportError, match="is not the run manifest of the run"):
        adapter_from_checkpoint(checkpoint)
    _write_run(tmp_path / "run", {"example_loader": LOADER})
    with pytest.raises(U2LoRAExportError, match="sets no options.backbone_lora"):
        adapter_from_checkpoint(checkpoint)
    # A run manifest elsewhere serves when it is the checkpoint's; settings and one are refused.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _write_run(elsewhere, {"backbone_lora": {**LORA, "alpha": 16}})
    with pytest.raises(U2LoRAExportError, match="another alpha"):
        adapter_from_checkpoint(checkpoint, run_manifest=elsewhere / "run_manifest.json")
    _write_run(elsewhere, {"backbone_lora": dict(LORA)})
    assert (
        adapter_from_checkpoint(checkpoint, run_manifest=elsewhere / "run_manifest.json").rank == 4
    )
    with pytest.raises(U2LoRAExportError, match="not both"):
        adapter_from_checkpoint(
            checkpoint, _settings(), run_manifest=elsewhere / "run_manifest.json"
        )


def test_live_adapters_with_dropout_or_bad_prefixes_are_refused():
    forward, _ = native(torch.float64)
    with pytest.raises(U2LoRAExportError, match="dropout 0.05"):
        adapter_from_lora(U2BackboneLoRA(forward, U2LoRASettings(RANK, ALPHA, 0.05), seed=0))
    lora = U2BackboneLoRA(forward, _settings(), seed=0)
    for options, match in (
        ({"strip_prefix": "model"}, "strip_prefix must be empty or dotted"),
        ({"key_prefix": ".x."}, "key_prefix must be empty or dotted"),
        ({"strip_prefix": "lm."}, "does not start with strip_prefix 'lm.'"),
    ):
        with pytest.raises(U2LoRAExportError, match=match):
            adapter_from_lora(lora, **options)
    with pytest.raises(TypeError, match="lora must be a U2BackboneLoRA"):
        adapter_from_lora(object())


def test_existing_output_is_kept_unless_overwrite(tmp_path):
    _, _, lora = _trained()
    first = write_adapter(adapter_from_lora(lora), tmp_path)
    before = first.adapter.read_bytes(), first.meta.read_bytes()
    _perturb(lora, seed=12)
    changed = adapter_from_lora(lora)
    with pytest.raises(U2LoRAExportError, match="already exist"):
        write_adapter(changed, tmp_path)
    assert (first.adapter.read_bytes(), first.meta.read_bytes()) == before
    first.adapter.unlink()
    with pytest.raises(U2LoRAExportError, match="lora_adapter.pt.meta.json already exist"):
        write_adapter(changed, tmp_path)  # a stray sidecar is not replaced either
    again = write_adapter(changed, tmp_path, overwrite=True)
    state = torch.load(again.adapter, weights_only=True)
    assert all(torch.equal(state[key], changed.state[key]) for key in changed.state)
    assert again.record["adapter_sha256"] == _sha256(again.adapter)
    with pytest.raises(TypeError, match="adapter must be an ExportedAdapter"):
        write_adapter(dict(changed.state), tmp_path, overwrite=True)


# ---- the command line -----------------------------------------------------------------------


def _files(path):
    return sorted(p.name for p in path.iterdir()) if path.exists() else []


def test_the_cli_round_trips_a_synthetic_checkpoint(tmp_path, capsys):
    """(d) state.pt -> adapter file + sidecar -> the same tensors, and lora_utils merges them."""
    _, oracle, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora)
    out = tmp_path / "export" / "lora_adapter.pt"
    assert cli.main([str(checkpoint), "--out", str(out), "--rank", "4", "--alpha", "8"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (
        summary["adapter"] == "lora_adapter.pt" and summary["meta"] == "lora_adapter.pt.meta.json"
    )
    assert (summary["adapted_linears"], summary["tensors"]) == (10, 20)
    assert (summary["rank"], summary["alpha"], summary["dtype"]) == (4, 8.0, "float64")
    assert summary["checkpoint_sha256"] == _sha256(checkpoint / "state.pt")
    assert summary["adapter_sha256"] == _sha256(out)
    assert summary["identity"] == lora.identity() and summary["step_dir"] == "step-000003"
    state = torch.load(out, map_location="cpu", weights_only=True)
    trained = _trainable(lora)
    assert list(state) == [
        f"{label}.{part}.weight" for label in TOY_LABELS for part in ("lora_a", "lora_b")
    ]
    for label in TOY_LABELS:
        for part in ("lora_a", "lora_b"):
            kept = trained[f"backbone_lora.adapters.{label.replace('.', '-')}.{part}"]
            assert torch.equal(state[f"{label}.{part}.weight"], kept)
    meta = json.loads(out.with_name("lora_adapter.pt.meta.json").read_text(encoding="utf-8"))
    assert meta == lora_utils._load_adapter_meta(str(out))
    assert meta["checkpoint"]["sha256"] == summary["checkpoint_sha256"]
    # Without --rank/--alpha the settings come from the run manifest; the result is the same.
    _write_run(tmp_path / "run", {"backbone_lora": {**LORA, "learning_rate": 2e-3}})
    again = tmp_path / "again"
    again.mkdir()
    assert cli.main([str(checkpoint / "state.pt"), "--out", str(again)]) == 0
    capsys.readouterr()
    second = json.loads((again / "lora_adapter.pt.meta.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in second.items() if k != "adapter_sha256"} == {
        k: v for k, v in meta.items() if k != "adapter_sha256"
    }
    copy_state = torch.load(again / "lora_adapter.pt", weights_only=True)
    assert all(torch.equal(copy_state[key], state[key]) for key in state)
    # merge_lora_into_base takes the written file and the sidecar's alpha.
    merged = copy.deepcopy(oracle)
    merge_lora_into_base(merged, str(out), alpha=meta["alpha"])
    for label in TOY_LABELS:
        a, b = _pair(lora, label)
        base = oracle.get_submodule(label).weight
        assert torch.equal(merged.get_submodule(label).weight, base + lora.scale * (b @ a))


def test_the_cli_refuses_and_writes_nothing(tmp_path, capsys):
    """(c) through the command line: every refusal exits 1 and leaves no file."""
    _, _, lora = _trained()
    checkpoint = _write_state(tmp_path / "run", lora)
    frozen = _write_state(
        tmp_path / "frozen", lora, trainable={"connector.frontend.0.weight": torch.ones(2, 3)}
    )
    out = tmp_path / "out"
    out.mkdir()
    cases = (
        ([str(checkpoint), "--rank", "4", "--alpha", "8", "--dropout", "0.05"], "dropout 0.05"),
        ([str(checkpoint), "--rank", "8", "--alpha", "8"], "rank mismatch"),
        ([str(checkpoint), "--rank", "4", "--alpha", "16"], "another alpha"),
        (
            [str(checkpoint), "--rank", "4", "--alpha", "8", "--target-modules", "dense"],
            "target mismatch",
        ),
        ([str(checkpoint)], "no adapter settings were given"),
        ([str(frozen), "--rank", "4", "--alpha", "8"], "holds no backbone_lora tensors"),
        (
            [str(checkpoint), "--rank", "4", "--alpha", "8", "--lora-code-digest", "0" * 64],
            "identity",
        ),
        ([str(tmp_path / "nowhere"), "--rank", "4", "--alpha", "8"], "No such file"),
    )
    for argv, match in cases:
        assert cli.main([*argv, "--out", str(out)]) == 1, argv
        captured = capsys.readouterr()
        assert match in captured.err and captured.out == "", (argv, captured.err)
        assert _files(out) == [], argv
    # The output is an existing directory or a .pt file path.
    loose = [str(checkpoint), "--rank", "4", "--alpha", "8", "--out", str(out / "adapter")]
    assert cli.main(loose) == 1
    assert "neither an existing directory nor a .pt file path" in capsys.readouterr().err
    usage = (
        ["--rank", "4", "--out", str(out)],
        ["--alpha", "8", "--out", str(out)],
        ["--dropout", "0.0", "--out", str(out)],
        ["--rank", "4", "--alpha", "8", "--run-manifest", "x.json", "--out", str(out)],
        ["--rank", "4", "--alpha", "8"],  # no --out
    )
    for argv in usage:
        with pytest.raises(SystemExit) as caught:
            cli.main([str(checkpoint), *argv])
        assert caught.value.code == 2, argv
        capsys.readouterr()
    assert _files(out) == []
    # An existing file is kept unless --overwrite.
    good = [str(checkpoint), "--rank", "4", "--alpha", "8", "--out", str(out)]
    assert cli.main(good) == 0
    written = (out / "lora_adapter.pt").read_bytes()
    assert cli.main(good) == 1 and "already exist" in capsys.readouterr().err
    assert (out / "lora_adapter.pt").read_bytes() == written
    assert cli.main([*good, "--overwrite"]) == 0
    assert _files(out) == ["lora_adapter.pt", "lora_adapter.pt.meta.json"]


def test_a_toy_training_runs_checkpoint_exports_to_its_adapted_outputs(tmp_path, monkeypatch, peft):
    """A real (toy) run's checkpoint, exported with the settings of its run manifest."""
    toy = install(monkeypatch)
    options = {"example_loader": LOADER, "backbone_lora": {**LORA, "learning_rate": 2e-3}}
    assert run(section(options=options), tmp_path / "run").stepped_windows == 3
    checkpoint = tmp_path / "run" / "checkpoints" / "step-000003"
    out = tmp_path / "export"
    out.mkdir()
    assert cli.main([str(checkpoint), "--out", str(out)]) == 0
    adapter_path = out / "lora_adapter.pt"
    meta = json.loads((out / "lora_adapter.pt.meta.json").read_text(encoding="utf-8"))
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    trained = {
        key.removeprefix("backbone_lora."): value
        for key, value in state["trainable"].items()
        if key.startswith("backbone_lora.")
    }
    assert len(trained) == 2 * len(TOY_LABELS) and all(bool(v.any()) for v in trained.values())
    assert meta["u2_lora"]["identity"] == state["identity"]["backbone_lora"]
    # The trained adapters attached again: the outputs the export must reproduce.
    lora = toy.backend.attach_backbone_lora(_settings(), seed=0)
    try:
        lora.load_state_dict(trained)
        text = _text()
        with torch.no_grad(), lora.applied():
            adapted = oracle_logits(toy.bound.model, text, torch.float64)
    finally:
        toy.backend.detach_backbone_lora(lora)
    frozen = oracle_logits(toy.oracle, text, torch.float64)
    assert float((adapted - frozen).abs().max()) > 1e-6
    merged = copy.deepcopy(toy.oracle)
    assert check_fits(merged, adapter_path, route="merge") == len(TOY_LABELS)
    merge_lora_into_base(merged, str(adapter_path), alpha=meta["alpha"])
    torch.testing.assert_close(
        oracle_logits(merged, text, torch.float64), adapted, rtol=1e-10, atol=1e-10
    )
    loaded = _torchtune_model(toy.oracle, meta, adapter_path)
    torch.testing.assert_close(
        oracle_logits(loaded, text, torch.float64), adapted, rtol=1e-12, atol=1e-12
    )
