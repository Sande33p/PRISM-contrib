"""Width rules, projector-weight refusals, warm starts and override checks.

Fixture coverage: tiny models built in code with test-owned stand-in encoders
(nothing is downloaded) and plumbing backends registered under the real factory
names. The spec widths are written out here from the M14 brief and cross-checked
with the constants the repo already pins.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import src.model as model_module
import torch
import yaml
from src.backends import capabilities, factory
from src.backends.capabilities import describe_backend
from src.backends.contracts import BackendDescriptor
from src.backends.execution import BackendCapabilities, BackendIdentity
from src.config import ModelConfig
from src.decoders import task_routes
from src.frontend import widths
from src.modules.projector import U2_FEATURE_DIM, U2_HIDDEN_SIZE, ModalityProjector
from torch import nn

pytestmark = pytest.mark.unit
REPO = Path(__file__).resolve().parents[1]
BACKENDS = pytest.mark.parametrize(
    "name,width", [("u2_native", 8), ("nemotron_diffusion", 12)], ids=["u2", "nemotron"]
)


class _Image(nn.Module):
    def __init__(self, d_img, model_name):
        super().__init__()
        self.output_dim = d_img
        self.patch = nn.Linear(3, d_img)

    def forward(self, images):
        return self.patch(images.flatten(2).transpose(1, 2))


class _Series(nn.Module):
    width = None  # None: d_ts, as PR #21's linear encoder

    def __init__(self, **kwargs):
        super().__init__()
        self.hidden_dim = self.width or kwargs["d_ts"]
        self.step = nn.Linear(kwargs["num_vars"], self.hidden_dim)
        self._last_pad_mask = None

    def forward(self, series):
        self._last_pad_mask = (series == 0).all(dim=-1)
        return self.step(series)


class _DNA(nn.Module):
    width = None

    def __init__(self, d_dna, model_name, dna_is_evo2, max_dna_length):
        super().__init__()
        self.hidden_dim = self.width or d_dna
        self.embed = nn.Embedding(8, self.hidden_dim)

    def forward(self, inputs, attention_mask=None):
        return self.embed(inputs)


class _Text(nn.Module):
    def __init__(self, d_text):
        super().__init__()
        self.embedding = nn.Embedding(32, d_text)

    def forward(self, ids):
        return self.embedding(ids)


class _Backend:
    """Plumbing only: a conformant ``LanguageBackend`` nothing here calls."""

    def __init__(self, name, preset, width):
        self.identity = BackendIdentity(
            backend=name,
            preset=preset,
            model_id="fixture/frontend",
            revision="0" * 40,
            tokenizer_digest="sha256:" + "1" * 64,
            implementation_digest="sha256:" + "2" * 64,
            vocab_size=32,
            hidden_size=width,
            mask_token_id=3,
            eos_token_ids=(2,),
        )
        self.input_width = width
        self.capabilities = BackendCapabilities(describe_backend(name).capabilities)
        self.module = nn.Linear(1, 1)

    def embed_tokens(self, token_ids):
        raise AssertionError("not called")

    def compile(self, examples, *, mode, rng):
        raise AssertionError("not called")

    def training_terms(self, batch, *, rng):
        raise AssertionError("not called")

    def generate(self, prompts, options, *, rng):
        raise AssertionError("not called")

    def encode_context(self, context):
        raise AssertionError("not called")


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(model_module, "ImageEncoder", _Image)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _Series)
    monkeypatch.setattr(model_module, "DNAEncoder", _DNA)
    monkeypatch.setattr(model_module, "TextEncoder", _Text)


_SIZES = dict(
    vocab_size=32,
    d_model=16,
    d_text=16,
    d_img=6,
    d_ts=5,
    d_dna=4,
    ts_variates=2,
    max_ts_length=3,
    max_dna_length=5,
    num_layers=1,
    num_heads=2,
    num_experts=2,
    num_experts_per_token=1,
    dropout=0.0,
    max_seq_len=16,
    is_interleaved_qa=True,
)
_FRONTEND = ["text", "image", "time_series", "crystal", "dna"]


@pytest.fixture
def build(monkeypatch):
    """Return ``build(name, width, **fields)``: a model on a plumbing backend."""

    def _build(name, width, *, seed=5, **fields):
        registry = dict(capabilities._BACKENDS)
        registry[name] = BackendDescriptor(name, capabilities=describe_backend(name).capabilities)
        monkeypatch.setattr(capabilities, "_BACKENDS", MappingProxyType(registry))
        options_name, adapter_name = factory.adapter_modules(name)
        options_module = types.ModuleType(options_name)
        options_module.parse_options = lambda mapping: dict(mapping)
        adapter_module = types.ModuleType(adapter_name)

        def create_backend(options, *, preset, device, dtype):
            return _Backend(name, preset, width)

        adapter_module.create_backend = create_backend
        monkeypatch.setitem(sys.modules, options_name, options_module)
        monkeypatch.setitem(sys.modules, adapter_name, adapter_module)
        values = dict(
            backend=name,
            backend_options={"root": "fixture-root"},
            backend_preset=f"{name}_fixture",
            **_SIZES,
            modalities=_FRONTEND,
        )
        values.update(fields)
        torch.manual_seed(seed)
        return model_module.UnifiedTransformer(ModelConfig(**values))

    return _build


def _local(*, seed=5, **fields):
    values = dict(_SIZES, modalities=_FRONTEND)
    values.update(fields)
    torch.manual_seed(seed)
    return model_module.UnifiedTransformer(ModelConfig(**values))


def _projector_state(model):
    return {key: value.clone() for key, value in model.projectors.state_dict().items()}


def _same(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def test_spec_tables_match_the_brief_the_routes_and_the_repo():
    # The M14 brief's widths, written out as the oracle.
    assert dict(widths.SELECTED_SOURCE_WIDTHS) == {
        "siglip2": 768,
        "intern_s2_397b": 4096,
        "cached_orbv3": 256,
        "nt_2_5b": 2560,
    }
    assert dict(widths.EXPECTED_BACKEND_WIDTHS) == {"u2_native": 2048, "nemotron_diffusion": 5120}
    assert dict(widths.REFERENCE_BACKBONE_WIDTHS) == {"allenai/OLMo-1B-0724-hf": 2048}
    # The same numbers where the repo already pins them.
    from src.backends.nemotron_adapter import RELEASED_SHAPE

    assert widths.EXPECTED_BACKEND_WIDTHS["nemotron_diffusion"] == RELEASED_SHAPE["hidden_size"]
    assert widths.EXPECTED_BACKEND_WIDTHS["u2_native"] == U2_HIDDEN_SIZE
    assert widths.SELECTED_SOURCE_WIDTHS["siglip2"] == U2_FEATURE_DIM  # U2 v1's SigLIP2 rows
    assert (
        widths.SELECTED_SOURCE_WIDTHS["cached_orbv3"]
        == model_module.CachedOrbV3Encoder(4).output_dim
    )
    assert dict(widths.SELECTED_INPUT_MODALITIES) == dict(task_routes.INPUT_MODALITIES)
    for name in widths.EXPECTED_BACKEND_WIDTHS:
        factory.adapter_modules(name)  # each key is a factory-built backend
    # Every ModalityProjector setting but the two widths is overridable.
    parameters = set(inspect.signature(ModalityProjector.__init__).parameters)
    assert widths.PROJECTOR_OVERRIDE_KEYS == parameters - {"self", "input_dim", "d_model"}


@BACKENDS
def test_widths_follow_the_built_encoders_and_the_backend(build, name, width):
    model = build(name, width)
    assert widths.backend_input_width(model) == width
    entries = {entry.modality: entry for entry in widths.resolve_frontend_widths(model)}
    assert {
        key: (e.source_width, e.projector_input_width, e.output_width) for key, e in entries.items()
    } == {
        "image": (6, 6, width),
        "time_series": (5, 5, width),
        "crystal": (256, 256, width),
        "dna": (4, 4, width),
    }
    assert entries["image"].input_path == "siglip2"
    assert entries["time_series"].input_path is None  # the linear encoder, not Intern-S2
    assert entries["crystal"].input_path == "cached_orbv3"
    assert entries["dna"].input_path == "nt_2_5b"
    assert all(projector.d_model == width for projector in model.projectors.values())


def test_ar_widths_come_from_the_backbone():
    model = _local()
    assert widths.backend_input_width(model) == 16
    assert {e.output_width for e in widths.resolve_frontend_widths(model)} == {16}
    assert model.projectors["text"].d_model == 16


def test_source_widths_are_read_from_the_encoder_that_was_built(build, monkeypatch):
    monkeypatch.setattr(_Series, "width", 7)
    monkeypatch.setattr(_DNA, "width", 9)
    model = build("u2_native", 8)
    assert model.projectors["time_series"].fc1.in_features == 7  # not d_ts=5
    assert model.projectors["dna"].fc1.in_features == 9  # not d_dna=4
    entries = {e.modality: e.source_width for e in widths.resolve_frontend_widths(model)}
    assert entries == {"image": 6, "time_series": 7, "crystal": 256, "dna": 9}


def test_resolve_refuses_a_projector_that_does_not_fit(build):
    model = build("u2_native", 8)
    model.projectors["time_series"] = ModalityProjector(3, 8)
    with pytest.raises(widths.FrontendWidthError, match="time_series projector takes width 3"):
        widths.resolve_frontend_widths(model)
    model.projectors["time_series"] = ModalityProjector(5, 9)
    with pytest.raises(widths.FrontendWidthError, match="produces width 9; the backend takes 8"):
        widths.resolve_frontend_widths(model)


def _entry(modality, path, source, out, native=None):
    return widths.FrontendWidth(modality, path, source, native, source, out)


def test_selected_paths_must_have_the_spec_widths(build):
    spec = [
        _entry("image", "siglip2", 768, 2048),
        _entry("time_series", "intern_s2_397b", 4096, 2048),
        _entry("crystal", "cached_orbv3", 256, 2048),
        _entry("dna", "nt_2_5b", 2560, 2048, native=2560),
    ]
    widths.check_selected_widths(spec, backend="u2_native")
    widths.check_selected_widths(spec)  # the OLMo reference has the same width
    nemotron = [_entry(e.modality, e.input_path, e.source_width, 5120) for e in spec]
    widths.check_selected_widths(nemotron, backend="nemotron_diffusion")
    with pytest.raises(widths.FrontendWidthError, match="nemotron_diffusion takes width 5120"):
        widths.check_selected_widths(spec, backend="nemotron_diffusion")
    with pytest.raises(
        widths.FrontendWidthError, match="siglip2 must hand its projector width 768"
    ):
        widths.check_selected_widths([_entry("image", "siglip2", 1152, 2048)])
    with pytest.raises(widths.FrontendWidthError, match="nt_2_5b encoder is 1024 wide"):
        widths.check_selected_widths([_entry("dna", "nt_2_5b", 2560, 2048, native=1024)])
    widths.check_selected_widths([_entry("image", None, 1152, 2048)])  # not a selected path

    # The tiny fixture model is not at spec widths, and the check says so.
    entries = widths.resolve_frontend_widths(build("u2_native", 8))
    with pytest.raises(
        widths.FrontendWidthError, match="siglip2 must hand its projector width 768; got 6"
    ):
        widths.check_selected_widths(entries, backend="u2_native")


def _models(build, backend):
    return build("u2_native", 8) if backend == "u2" else _local()


@pytest.mark.parametrize("backend", ["u2", "ar"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize(
    "key,shapes",
    [
        # Shapes per backend width (u2 stub 8, AR d_model 16).
        ("projectors.time_series.fc1.weight", {"u2": (8, 6), "ar": (16, 6)}),  # truncation
        ("projectors.dna.fc1.weight", {"u2": (8, 3), "ar": (16, 3)}),  # padding
        ("projectors.image.fc2.bias", {"u2": (2, 4), "ar": (4, 4)}),  # a reshape
        ("projectors.crystal.fc2.weight", {"u2": (16, 8), "ar": (32, 16)}),  # a wider backbone
    ],
)
def test_projector_shape_mismatches_are_refused_on_load(build, backend, strict, key, shapes):
    model = _models(build, backend)
    before = _projector_state(model)
    state = model.state_dict()
    assert tuple(state[key].shape) != shapes[backend]
    state[key] = torch.zeros(shapes[backend])
    with pytest.raises(
        widths.ProjectorWeightError, match="refusing to truncate, reshape or pad"
    ) as info:
        model.load_state_dict(state, strict=strict)
    assert key in str(info.value)
    assert _same(_projector_state(model), before)


def test_adapter_backends_refuse_a_partial_projector_state(build):
    model = build("nemotron_diffusion", 12)
    before = _projector_state(model)
    state = model.state_dict()
    missing = dict(state)
    del missing["projectors.time_series.fc2.bias"]
    with pytest.raises(
        widths.ProjectorWeightError, match=r"time_series\.\*: checkpoint lacks \['fc2.bias'\]"
    ):
        model.load_state_dict(missing, strict=False)
    extra = dict(state)
    extra["projectors.dna.output_scale"] = torch.ones(1)
    with pytest.raises(widths.ProjectorWeightError, match=r"dna\.\*: checkpoint has unknown keys"):
        model.load_state_dict(extra, strict=False)
    assert _same(_projector_state(model), before)
    # A projector left out of the state entirely is not checked.
    without_dna = {k: v for k, v in state.items() if not k.startswith("projectors.dna.")}
    result = model.load_state_dict(without_dna, strict=False)
    assert sorted(result.missing_keys) == sorted(
        f"projectors.dna.{key}" for key in model.projectors["dna"].state_dict()
    )


def test_ar_models_keep_pr21_partial_loads():
    model = _local()
    state = model.state_dict()
    del state["projectors.time_series.fc2.bias"]
    state["projectors.dna.output_scale"] = torch.ones(1)
    result = model.load_state_dict(state, strict=False)
    assert result.missing_keys == ["projectors.time_series.fc2.bias"]
    assert result.unexpected_keys == ["projectors.dna.output_scale"]


def test_warm_start_from_another_backbone_needs_opt_in(build):
    target = build("u2_native", 8, seed=5)
    same = build("u2_native", 8, seed=6)
    other = build("nemotron_diffusion", 8, seed=7)  # same width, another backbone
    assert widths.backbone_identity(target) == "u2_native:fixture/frontend@" + "0" * 40
    assert widths.backbone_identity(other) == "nemotron_diffusion:fixture/frontend@" + "0" * 40

    loaded = widths.load_projector_state(
        target, same.state_dict(), source_backbone=widths.backbone_identity(same)
    )
    assert loaded.requires_realignment is False
    assert loaded.names == tuple(target.projectors)
    assert set(loaded.names) == {"image", "time_series", "crystal", "dna"}
    assert _same(_projector_state(target), _projector_state(same))

    before = _projector_state(target)
    source = widths.backbone_identity(other)
    with pytest.raises(widths.ProjectorSourceError, match="pass warm_start=True"):
        widths.load_projector_state(target, other.state_dict(), source_backbone=source)
    assert _same(_projector_state(target), before)

    warm = widths.load_projector_state(
        target, other.projectors.state_dict(), source_backbone=source, warm_start=True
    )
    assert warm == widths.ProjectorLoad(
        names=tuple(target.projectors),
        source_backbone=source,
        target_backbone=widths.backbone_identity(target),
        requires_realignment=True,
    )
    assert _same(_projector_state(target), _projector_state(other))


def test_a_width_change_is_refused_even_on_warm_start(build):
    target = build("u2_native", 8)
    wider = build("nemotron_diffusion", 12)
    before = _projector_state(target)
    with pytest.raises(widths.ProjectorWeightError, match="checkpoint shape"):
        widths.load_projector_state(
            target,
            wider.state_dict(),
            source_backbone=widths.backbone_identity(wider),
            warm_start=True,
        )
    assert _same(_projector_state(target), before)


def test_load_projector_state_checks_its_arguments(build):
    model = build("u2_native", 8)
    state = model.state_dict()
    me = widths.backbone_identity(model)
    for kwargs in ({"source_backbone": " "}, {"source_backbone": me, "warm_start": 1}):
        with pytest.raises(widths.ProjectorSourceError):
            widths.load_projector_state(model, state, **kwargs)
    with pytest.raises(widths.ProjectorSourceError, match="holds no weights"):
        widths.load_projector_state(
            model, {"encoders.image.patch.weight": torch.zeros(1)}, source_backbone=me
        )
    stray = dict(state, **{"projectors.text.fc1.weight": torch.zeros(1)})
    with pytest.raises(
        widths.ProjectorWeightError, match=r"no projector of this model: \['text.fc1.weight'\]"
    ):
        widths.load_projector_state(model, stray, source_backbone=me)
    partial = {k: v for k, v in state.items() if k != "projectors.image.fc1.bias"}
    with pytest.raises(widths.ProjectorWeightError, match="checkpoint lacks"):
        widths.load_projector_state(model, partial, source_backbone=me)


def test_backbone_identity_of_ar_models(tmp_path):
    assert widths.backbone_identity(_local()) == "local_ar"
    config = SimpleNamespace(llm_backbone_id="allenai/OLMo-1B-0724-hf")
    hf = SimpleNamespace(_execution_backend=None, backbone=object(), config=config)
    assert widths.backbone_identity(hf) == "hf_ar:allenai/OLMo-1B-0724-hf"
    config.llm_backbone_id = str(tmp_path / "olmo-copy")
    assert widths.backbone_identity(hf) == "hf_ar:local:olmo-copy"


@BACKENDS
def test_override_refusals_on_the_new_backends(build, name, width):
    with pytest.raises(
        ValueError, match=r"Unknown projector override keys for 'time_series': \['bogus'\]"
    ):
        build(
            name, width, projector_overrides={"time_series": {"norm_mode": "l2_token", "bogus": 1}}
        )
    with pytest.raises(ValueError, match="Unknown projector override keys for 'image'"):
        build(name, width, projector_overrides={"image": {"input_dim": 3}})
    with pytest.raises(ValueError, match=r"Overrides provided for absent projectors: \['dna'\]"):
        build(name, width, modalities=["text", "time_series"], projector_overrides={"dna": {}})
    with pytest.raises(ValueError, match=r"Overrides provided for absent projectors: \['text'\]"):
        build(name, width, projector_overrides={"text": {"norm_mode": "l2_token"}})
    with pytest.raises(ValueError, match="Unsupported projector overrides"):
        build(name, width, projector_overrides={"graph": {}})
    with pytest.raises(TypeError, match="must be a mapping"):
        build(name, width, projector_overrides={"time_series": 3})


def test_override_refusals_on_the_ar_path():
    with pytest.raises(ValueError, match="Unknown projector override keys for 'crystal'"):
        _local(projector_overrides={"crystal": {"norm": "l2_token"}})
    with pytest.raises(ValueError, match=r"Overrides provided for absent projectors: \['image'\]"):
        _local(modalities=["text", "crystal"], projector_overrides={"image": {}})


@BACKENDS
def test_explicit_time_series_overrides_on_the_new_backends(build, name, width):
    model = build(
        name,
        width,
        projector_overrides={"time_series": {"norm_mode": "l2_token", "target_norm": 0.5}},
    )
    ts = model.projectors["time_series"]
    assert (ts.norm_mode, ts.target_norm, ts.d_model) == ("l2_token", 0.5, width)
    assert model.projectors["image"].norm_mode == "layernorm"


@pytest.mark.parametrize("backend", ["u2", "ar"])
def test_time_series_defaults_path_ignores_the_global_norm_settings(build, backend):
    fields = dict(
        projector_norm_mode="l2_token",
        projector_target_norm=0.7,
        projector_modality_embed_scale=0.01,
        projector_hidden_mult=2,
        projector_num_layers=3,
    )
    model = build("u2_native", 8, **fields) if backend == "u2" else _local(**fields)
    ts, image = model.projectors["time_series"], model.projectors["image"]
    # ModalityProjector's own defaults for the norm settings; the capacity knobs apply.
    assert (ts.norm_mode, ts.target_norm, ts.modality_embed_scale) == ("layernorm", 0.25, 0.02)
    assert (ts.hidden_mult, ts.num_layers) == (2, 3)
    assert (image.norm_mode, image.target_norm, image.modality_embed_scale) == (
        "l2_token",
        0.7,
        0.01,
    )
    assert (image.hidden_mult, image.num_layers) == (2, 3)


def _overrides_in(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "projector_overrides":
                yield value
            else:
                yield from _overrides_in(value)
    elif isinstance(node, list):
        for value in node:
            yield from _overrides_in(value)


def test_shipped_presets_use_only_known_override_keys():
    found = {}
    for path in sorted((REPO / "src" / "conf").rglob("*.yaml")):
        for overrides in _overrides_in(yaml.safe_load(path.read_text())):
            assert isinstance(overrides, dict) and all(
                isinstance(v, dict) for v in overrides.values()
            )
            widths.check_projector_override_keys(overrides)
            found[path.relative_to(REPO).as_posix()] = overrides
    legacy = found["src/conf/model/prism_olmo_1b_omnimodal.yaml"]
    assert legacy == {
        "crystal": {
            "norm_mode": "l2_token",
            "target_norm": 0.25,
            "modality_embed_pos": "after_norm",
            "modality_embed_scale": 0.0055,
        }
    }
    # The legacy override still builds the crystal projector it did.
    model = _local(modalities=["text", "crystal"], projector_overrides=legacy)
    crystal = model.projectors["crystal"]
    assert (crystal.norm_mode, crystal.target_norm, crystal.modality_embed_scale) == (
        "l2_token",
        0.25,
        0.0055,
    )
    assert crystal.fc1.in_features == 256


def test_override_key_check_leaves_non_mappings_to_construction():
    widths.check_projector_override_keys({"time_series": 3, "image": {"num_layers": 3}})
    with pytest.raises(ValueError, match="Unknown projector override keys for 'dna'"):
        widths.check_projector_override_keys({"dna": {"layers": 3}})


def test_importing_the_width_rules_imports_no_torch():
    script = textwrap.dedent("""\
        import sys

        sys.path.insert(0, sys.argv[1])
        import src.frontend
        import src.frontend.widths

        heavy = ("torch", "transformers", "numpy", "src.model", "src.backends")
        print(sorted(name for name in sys.modules if name.startswith(heavy)))
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(REPO)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip() == "[]", result.stdout + result.stderr


def test_importing_the_shared_frontend_imports_no_adapter():
    script = textwrap.dedent("""\
        import sys

        sys.path.insert(0, sys.argv[1])
        import src.frontend.shared

        def watched(name):
            return (
                name.startswith(("transformers", "src.model", "src.sampling", "src.encoders"))
                or any(word in name.lower() for word in ("diffusion", "nemotron", "u2_"))
            )

        print(sorted(name for name in sys.modules if watched(name)))
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(REPO)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip() == "[]", result.stdout + result.stderr
