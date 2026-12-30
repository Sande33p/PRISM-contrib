"""Observation records from the shared frontend (``UnifiedTransformer.observation_records``).

Fixture coverage: the image, time-series and DNA encoders are test-owned
stand-ins (nothing is downloaded); crystal uses the real cached OrbV3 encoder.
The adapter-built backends are plumbing stubs registered under the real
registry names (``u2_native``, ``nemotron_diffusion``) at two small widths;
the frontend never calls them. Expected rows are computed per instance by
running the stand-in encoder and the projector on that one instance, and the
expected masks and row indices are written out by hand.
"""

from __future__ import annotations

import sys
import types
from types import MappingProxyType

import pytest
import src.model as model_module
import torch
from src.backends import capabilities, factory
from src.backends.capabilities import describe_backend
from src.backends.contracts import BackendDescriptor
from src.backends.execution import BackendCapabilities, BackendIdentity
from src.config import ModelConfig
from src.frontend.observation import AbsentObservationError, to_backend_observation
from src.frontend.shared import (
    EncodedModality,
    SlotBinding,
    bindings_from_plan,
    build_observation_records,
    instance_rows_for,
    projector_parameter_groups,
)
from src.layout.plan import (
    ConversationPlan,
    ObservationSlot,
    SlotPlan,
    TextSegment,
    TurnPlan,
    bind_records,
)
from torch import nn

pytestmark = pytest.mark.unit
TOL = {"rtol": 1e-5, "atol": 1e-6}
WIDTHS = pytest.mark.parametrize(
    "name,width", [("u2_native", 8), ("nemotron_diffusion", 12)], ids=["u2", "nemotron"]
)


class _Image(nn.Module):
    """Stand-in image encoder: ``[M, 3, H, W]`` -> one row per pixel."""

    def __init__(self, d_img, model_name):
        super().__init__()
        self.output_dim = d_img
        self.patch = nn.Linear(3, d_img)

    def forward(self, images):
        return self.patch(images.flatten(2).transpose(1, 2))


class _Series(nn.Module):
    """Stand-in time-series encoder; an all-zero step is padding."""

    def __init__(self, **kwargs):
        super().__init__()
        self.hidden_dim = kwargs["d_ts"]
        self.budget = kwargs["max_ts_length"]
        self.step = nn.Linear(kwargs["num_vars"], self.hidden_dim)
        self._last_pad_mask = None

    def tokens_per_instance(self):
        return self.budget

    def forward(self, series):
        self._last_pad_mask = (series == 0).all(dim=-1)
        return self.step(series)


class _DNA(nn.Module):
    """Stand-in DNA encoder: per-token embeddings; never sets a pad mask."""

    def __init__(self, d_dna, model_name, dna_is_evo2, max_dna_length):
        super().__init__()
        self.hidden_dim = d_dna
        self.model_hidden_dim = d_dna
        self._tokens_per_instance = max_dna_length
        self.embed = nn.Embedding(8, d_dna)
        self._last_pad_mask = None

    def tokens_per_instance(self):
        return self._tokens_per_instance

    def forward(self, inputs, attention_mask=None):
        ids = inputs["input_ids"] if isinstance(inputs, dict) else inputs
        if ids.dim() == 3:
            ids = ids.squeeze(1)
        return self.embed(ids)


class _Text(nn.Module):
    def __init__(self, d_text):
        super().__init__()
        self.embedding = nn.Embedding(32, d_text)

    def forward(self, ids):
        return self.embedding(ids)


class _Backend:
    """Plumbing only: a conformant ``LanguageBackend`` the frontend never calls."""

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
        raise AssertionError("the frontend must not call the backend")

    def compile(self, examples, *, mode, rng):
        raise AssertionError("the frontend must not call the backend")

    def training_terms(self, batch, *, rng):
        raise AssertionError("the frontend must not call the backend")

    def generate(self, prompts, options, *, rng):
        raise AssertionError("the frontend must not call the backend")

    def encode_context(self, context):
        raise AssertionError("the frontend must not call the backend")


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(model_module, "ImageEncoder", _Image)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _Series)
    monkeypatch.setattr(model_module, "DNAEncoder", _DNA)
    monkeypatch.setattr(model_module, "TextEncoder", _Text)


@pytest.fixture
def build(monkeypatch):
    """Return ``build(name, width, **fields)``: a model on a stub backend."""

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
            modalities=["text", "image", "time_series", "crystal", "dna"],
        )
        values.update(fields)
        torch.manual_seed(seed)
        model = model_module.UnifiedTransformer(ModelConfig(**values))
        return model.eval()

    return _build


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


def _generator(seed):
    return torch.Generator().manual_seed(seed)


def _inputs():
    generator = _generator(101)
    images = torch.randn(2, 2, 3, 2, 2, generator=generator)
    series = torch.randn(2, 6, 2, generator=generator)
    series[0, 4:] = 0.0  # row 0, second series: steps 1-2 of 3 are padding
    series[1, 3:] = 0.0  # row 1, second series: all padding (absent)
    crystals = [torch.randn(3, 256, generator=generator), torch.randn(5, 256, generator=generator)]
    reference = torch.randint(0, 8, (2, 5), generator=generator)
    variant = torch.randint(0, 8, (2, 5), generator=generator)
    attention = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    return {
        "text": torch.randint(0, 32, (2, 3), generator=generator),
        "image": images,
        "image_mask": torch.tensor([[1, 1], [1, 0]]),
        "time_series": series,
        "crystal": crystals,
        "dna": {"dna_reference": (reference, attention), "dna_variant": [variant]},
    }


# (sample, instance id) -> (modality, batch row, instance ordinal), in slot order.
_SOURCES = {
    0: [
        ("img-0a", ("image", 0, 0)),
        ("img-0b", ("image", 0, 1)),
        ("ts-0a", ("time_series", 0, 0)),
        ("ts-0b", ("time_series", 0, 1)),
        ("xtal-0", ("crystal", 0, 0)),
        ("ref-0", ("dna_reference", 0, 0)),
        ("var-0", ("dna_variant", 0, 0)),
    ],
    1: [
        ("img-1a", ("image", 1, 0)),
        ("ts-1a", ("time_series", 1, 0)),
        ("xtal-1", ("crystal", 1, 0)),
        ("ref-1", ("dna_reference", 1, 0)),
        ("var-1", ("dna_variant", 1, 0)),
    ],
}

# Hand-written validity of every bound instance.
_VALID = {
    "img-0a": [True] * 4,
    "img-0b": [True] * 4,
    "img-1a": [True] * 4,
    "ts-0a": [True, True, True],
    "ts-0b": [True, False, False],
    "ts-1a": [True, True, True],
    "xtal-0": [True] * 3,
    "xtal-1": [True] * 5,
    "ref-0": [True, True, True, False, False],
    "ref-1": [True] * 5,
    "var-0": [True] * 5,
    "var-1": [True] * 5,
}


def _plan(sources=_SOURCES):
    conversations = []
    for sample, slots in sources.items():
        items = [TextSegment("Compare these.")]
        items += [
            ObservationSlot(sample_id=sample, turn_id=0, slot=index, instance_id=instance)
            for index, (instance, _) in enumerate(slots)
        ]
        turns = (
            TurnPlan(role="user", items=tuple(items)),
            TurnPlan(role="assistant", items=(TextSegment("Done."),), target=True),
        )
        conversations.append(ConversationPlan(sample_id=sample, turns=turns))
    return SlotPlan(conversations=tuple(conversations))


def _bindings(sources=_SOURCES):
    mapping = {
        (sample, instance): source
        for sample, slots in sources.items()
        for instance, source in slots
    }
    return bindings_from_plan(_plan(sources), mapping)


def _expected_rows(model, inputs, instance):
    """Encode and project one instance on its own (the oracle)."""
    modality, row, ordinal = next(
        source for slots in _SOURCES.values() for name, source in slots if name == instance
    )
    with torch.no_grad():
        if modality == "image":
            features = model.encoders["image"](inputs["image"][row, ordinal : ordinal + 1])
            return model.projectors["image"](features)[0]
        if modality == "time_series":
            steps = inputs["time_series"][row : row + 1, 3 * ordinal : 3 * ordinal + 3]
            return model.projectors["time_series"](model.encoders["time_series"](steps))[0]
        if modality == "crystal":
            return model.projectors["crystal"](inputs["crystal"][row].unsqueeze(0))[0]
        feature = inputs["dna"][modality]
        ids = feature[0][row : row + 1]
        return model.projectors["dna"](model.encoders["dna"](ids))[0]


@WIDTHS
def test_records_cut_every_path_into_ordered_valid_rows(build, name, width):
    model = build(name, width)
    inputs = _inputs()
    records = model.observation_records(inputs, _bindings())

    order = [instance for slots in _SOURCES.values() for instance, _ in slots]
    assert [record.instance_id for record in records] == order
    assert [(record.sample_id, record.turn_id, record.slot) for record in records] == [
        (sample, 0, slot) for sample, slots in _SOURCES.items() for slot in range(len(slots))
    ]
    for record in records:
        valid = _VALID[record.instance_id]
        rows = [index if ok else -1 for index, ok in enumerate(valid)]
        assert record.values.shape == (len(valid), width)
        assert record.values.dtype == torch.float32
        assert record.valid.tolist() == valid
        assert record.projected_rows.tolist() == rows
        assert record.role == "user"
        torch.testing.assert_close(
            record.values.detach(), _expected_rows(model, inputs, record.instance_id), **TOL
        )
    modalities = {record.instance_id: record.modality for record in records}
    assert modalities["ref-0"] == "dna_reference" and modalities["var-1"] == "dna_variant"


@WIDTHS
def test_records_carry_their_provenance(build, name, width, tmp_path):
    local_encoder = str(tmp_path / "ts-encoder")
    model = build(name, width, ts_encoder_id=local_encoder)
    records = {r.instance_id: r for r in model.observation_records(_inputs(), _bindings())}
    common = {"encoder_frozen": "true", "projector_class": "ModalityProjector"}
    assert records["img-0b"].provenance == {
        **common,
        "encoder": "image",
        "encoder_class": "_Image",
        "encoder_id": "google/siglip2-base-patch16-224",
        "projector": "image",
        "input_width": "6",
        "output_width": str(width),
        "input_path": "siglip2",
        "batch_row": "0",
        "instance_ordinal": "1",
        "instance_rows": "4",
    }
    assert records["ts-0b"].provenance == {
        **common,
        "encoder": "time_series",
        "encoder_class": "_Series",
        "encoder_id": "linear:local:ts-encoder",
        "projector": "time_series",
        "input_width": "5",
        "output_width": str(width),
        "batch_row": "0",
        "instance_ordinal": "1",
        "instance_rows": "3",
    }
    assert records["xtal-1"].provenance == {
        **common,
        "encoder": "crystal",
        "encoder_class": "CachedOrbV3Encoder",
        "encoder_id": "cached_orbv3",
        "projector": "crystal",
        "input_width": "256",
        "output_width": str(width),
        "input_path": "cached_orbv3",
        "feature_source": "cached",
        "batch_row": "1",
        "instance_ordinal": "0",
        "instance_rows": "5",
    }
    for role, instance in (("dna_reference", "ref-0"), ("dna_variant", "var-0")):
        assert records[instance].provenance == {
            **common,
            "encoder": "dna",
            "encoder_class": "_DNA",
            "encoder_id": "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
            "projector": "dna",
            "input_width": "4",
            "output_width": str(width),
            "input_path": "nt_2_5b",
            "sequence_role": role,
            "batch_row": "0",
            "instance_ordinal": "0",
            "instance_rows": "5",
        }
    # A local encoder path never reaches provenance beyond its file name.
    assert not any(
        str(tmp_path) in value for r in records.values() for value in r.provenance.values()
    )


def _assert_same_record(actual, expected, *, exact):
    assert actual.key == expected.key and actual.modality == expected.modality
    assert torch.equal(actual.valid, expected.valid)
    assert torch.equal(actual.projected_rows, expected.projected_rows)
    got, want = actual.values[actual.valid].detach(), expected.values[expected.valid].detach()
    if exact:
        assert torch.equal(got, want)
    else:
        torch.testing.assert_close(got, want, **TOL)


def _differs(actual, expected):
    return not torch.allclose(actual.values.detach(), expected.values.detach(), **TOL)


@WIDTHS
def test_padding_changes_leave_valid_records_unchanged(build, name, width):
    model = build(name, width)
    base = {r.instance_id: r for r in model.observation_records(_inputs(), _bindings())}

    padded = _inputs()
    padded["image"][1, 1] = 100.0  # the padded image slot
    reference, attention = padded["dna"]["dna_reference"]
    reference = reference.clone()
    reference[0, 3:] = (reference[0, 3:] + 1) % 8  # masked DNA tokens
    padded["dna"]["dna_reference"] = (reference, attention)
    zeros = torch.zeros(2, 3, 2)
    padded["time_series"] = torch.cat([padded["time_series"], zeros], dim=1)  # a padded series
    longer = torch.randn(6, 256, generator=_generator(7))
    longer[:5] = padded["crystal"][1]
    padded["crystal"] = [padded["crystal"][0], longer]  # row 0 now has 3 padded rows
    changed = {r.instance_id: r for r in model.observation_records(padded, _bindings())}

    for instance, record in base.items():
        if instance == "xtal-1":
            continue
        exact = not instance.startswith(("ts-", "xtal-"))
        _assert_same_record(changed[instance], record, exact=exact)
    # Positive control: the crystal that gained an atom is a different record.
    assert changed["xtal-1"].num_rows == 6 and changed["xtal-1"].valid.all()

    evidence = _inputs()
    evidence["image"][0, 0, :, 0, 0] += 1.0
    evidence["time_series"][0, 3] += 1.0
    reference, attention = evidence["dna"]["dna_reference"]
    reference = reference.clone()
    reference[0, 0] = (reference[0, 0] + 1) % 8
    evidence["dna"]["dna_reference"] = (reference, attention)
    moved = {r.instance_id: r for r in model.observation_records(evidence, _bindings())}
    for instance in ("img-0a", "ts-0b", "ref-0"):
        assert _differs(moved[instance], base[instance]), instance
    for instance in ("img-0b", "ts-0a", "ref-1", "var-0"):
        _assert_same_record(moved[instance], base[instance], exact=False)


def _weights(record):
    # A fixed draw per instance, so a loss over a subset reuses the same weights.
    # A plain sum would hide fc1: LayerNorm rows sum to a constant.
    seed = 1000 + list(_VALID).index(record.instance_id)
    return torch.randn(record.values.shape, generator=_generator(seed))


def _loss(records):
    total = 0.0
    for record in records:
        total = total + (record.values * _weights(record))[record.valid].sum()
    return total


@pytest.mark.parametrize("freeze", [True, False], ids=["frozen", "trainable"])
def test_gradients_reach_projectors_and_only_unfrozen_encoders(build, freeze):
    model = build("u2_native", 8, freeze_encoders=freeze)
    records = model.observation_records(_inputs(), _bindings())
    assert all(record.values.requires_grad for record in records)
    groups = projector_parameter_groups(model)
    assert [group["name"] for group in groups] == ["image", "time_series", "crystal", "dna"]
    encoders = {name: p.detach().clone() for name, p in model.encoders.named_parameters()}
    projectors = {name: p.detach().clone() for name, p in model.projectors.named_parameters()}
    optimizer = torch.optim.SGD(
        groups + ([] if freeze else [{"params": list(model.encoders.parameters())}]), lr=0.5
    )
    _loss(records).backward()

    for name, param in model.projectors.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, name
    for name, param in model.encoders.named_parameters():
        assert param.requires_grad is (not freeze), name
        if freeze:
            assert param.grad is None, name
        else:
            assert param.grad is not None and param.grad.abs().sum() > 0, name
    optimizer.step()
    for name, param in model.encoders.named_parameters():
        assert torch.equal(param, encoders[name]) is freeze, name
    for name, param in model.projectors.named_parameters():
        assert not torch.equal(param, projectors[name]), name


def test_the_shared_dna_projector_is_one_optimizer_group(build):
    model = build("nemotron_diffusion", 12, freeze_encoders=False)
    groups = projector_parameter_groups(model)
    seen = [id(param) for group in groups for param in group["params"]]
    assert len(seen) == len(set(seen))
    (dna,) = [group for group in groups if group["name"] == "dna"]
    assert [id(p) for p in dna["params"]] == [id(p) for p in model.projectors["dna"].parameters()]
    torch.optim.AdamW(groups, lr=1e-3)  # refuses a parameter listed in two groups

    def dna_grads(keep):
        model.zero_grad(set_to_none=True)
        records = model.observation_records(_inputs(), _bindings())
        _loss([r for r in records if r.modality in keep]).backward()
        return [p.grad.clone() for p in model.projectors["dna"].parameters()]

    both = dna_grads({"dna_reference", "dna_variant"})
    reference = dna_grads({"dna_reference"})
    variant = dna_grads({"dna_variant"})
    for total, ref, var in zip(both, reference, variant, strict=True):
        assert ref.abs().sum() > 0 and var.abs().sum() > 0
        torch.testing.assert_close(total, ref + var, **TOL)


@WIDTHS
def test_records_feed_backend_observations_and_the_slot_plan(build, name, width):
    model = build(name, width)
    records = model.observation_records(_inputs(), _bindings())
    assert bind_records(_plan(), reversed(records)) == records
    for record in records:
        observation = to_backend_observation(record, turn=0, input_width=width)
        assert observation.source == record.instance_id
        assert torch.equal(observation.rows, record.values[record.valid])
    partial = next(r for r in records if r.instance_id == "ts-0b")
    observation = to_backend_observation(partial, turn=1, input_width=width)
    (observation.rows * _weights(partial)[partial.valid]).sum().backward()
    assert model.projectors["time_series"].fc1.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        to_backend_observation(partial, turn=1, input_width=width + 1)


def test_four_d_images_and_the_projector_dtype(build):
    model = build("nemotron_diffusion", 12, modalities=["text", "image", "crystal"])
    model.projectors.to(torch.float64)
    images = torch.randn(2, 3, 2, 2, generator=_generator(31))  # one image per row
    crystals = _inputs()["crystal"]
    sources = {
        0: [("img-0", ("image", 0, 0)), ("xtal-0", ("crystal", 0, 0))],
        1: [("img-1", ("image", 1, 0)), ("xtal-1", ("crystal", 1, 0))],
    }
    records = model.observation_records({"image": images, "crystal": crystals}, _bindings(sources))
    assert [r.instance_id for r in records] == ["img-0", "xtal-0", "img-1", "xtal-1"]
    assert all(r.values.dtype == torch.float64 and r.valid.all() for r in records)
    assert [r.num_rows for r in records] == [4, 3, 4, 5]
    with torch.no_grad():
        for row in (0, 1):
            features = model.encoders["image"](images[row : row + 1]).double()
            image = model.projectors["image"](features)[0]
            crystal = model.projectors["crystal"](crystals[row].unsqueeze(0).double())[0]
            torch.testing.assert_close(records[2 * row].values, image, **TOL)
            torch.testing.assert_close(records[2 * row + 1].values, crystal, **TOL)


def test_unbound_or_absent_instances_are_refused(build):
    model = build("u2_native", 8)
    inputs = _inputs()
    bindings = list(_bindings())

    unbound = [b for b in bindings if b.slot.instance_id != "ts-0b"]
    with pytest.raises(ValueError, match="time_series row 0 instance 1 holds evidence but no slot"):
        model.observation_records(inputs, unbound)

    padded_slot = SlotBinding(
        row=1, modality="image", ordinal=1, slot=ObservationSlot(1, 0, 9, "img-1b"), role="user"
    )
    with pytest.raises(AbsentObservationError, match="has no valid rows"):
        model.observation_records(inputs, bindings + [padded_slot])

    outside = SlotBinding(
        row=2, modality="crystal", ordinal=0, slot=ObservationSlot(1, 0, 9, "x"), role="user"
    )
    with pytest.raises(ValueError, match="outside the encoded batch"):
        model.observation_records(inputs, bindings + [outside])

    twice = SlotBinding(
        row=0, modality="crystal", ordinal=0, slot=ObservationSlot(1, 0, 9, "x"), role="user"
    )
    with pytest.raises(ValueError, match="is bound twice"):
        model.observation_records(inputs, bindings + [twice])

    without_crystal = {key: value for key, value in inputs.items() if key != "crystal"}
    with pytest.raises(ValueError, match="no crystal input was encoded"):
        model.observation_records(without_crystal, bindings)

    no_images = dict(inputs, image_mask=torch.zeros(2, 2))
    with pytest.raises(AbsentObservationError, match="the image input has no valid instance"):
        model.observation_records(no_images, bindings)
    others = [b for b in bindings if b.modality != "image"]
    assert len(model.observation_records(no_images, others)) == len(others)


def test_dna_spans_keep_their_own_validity(build):
    model = build("u2_native", 8)
    inputs = _inputs()
    sources = {
        sample: [(i, s) for i, s in slots if s[0] != "dna_variant"]
        for sample, slots in _SOURCES.items()
    }
    only_reference = dict(inputs, dna={"dna_reference": inputs["dna"]["dna_reference"]})
    records = model.observation_records(only_reference, _bindings(sources))
    assert {r.modality for r in records} >= {"dna_reference"}
    assert "dna_variant" not in {r.modality for r in records}
    with pytest.raises(ValueError, match="no dna_variant input was encoded"):
        model.observation_records(only_reference, _bindings())

    reference, _ = inputs["dna"]["dna_reference"]
    silent = torch.tensor([[0, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
    masked = dict(
        inputs,
        dna={"dna_reference": (reference, silent), "dna_variant": inputs["dna"]["dna_variant"]},
    )
    with pytest.raises(
        AbsentObservationError, match="dna_reference row 0 instance 0 has no valid rows"
    ):
        model.observation_records(masked, _bindings())
    sources = {
        sample: [(i, s) for i, s in slots if i != "ref-0"] for sample, slots in _SOURCES.items()
    }
    records = {r.instance_id: r for r in model.observation_records(masked, _bindings(sources))}
    assert records["ref-1"].valid.tolist() == [True, True, False, False, False]
    assert records["var-0"].valid.all() and records["var-1"].valid.all()

    # The [B, 1, T] layout and the list-of-rows mask DNAEncoder also accepts.
    encoding = {"input_ids": reference.unsqueeze(1), "attention_mask": list(silent.unsqueeze(1))}
    as_encoding = dict(
        masked, dna={"dna_reference": encoding, "dna_variant": inputs["dna"]["dna_variant"]}
    )
    again = {r.instance_id: r for r in model.observation_records(as_encoding, _bindings(sources))}
    assert torch.equal(again["ref-1"].valid, records["ref-1"].valid)

    short = dict(inputs, dna={"dna_reference": (reference, silent[:, :4])})
    with pytest.raises(ValueError, match="input validity shape"):
        model.observation_records(short, _bindings(sources))


def test_the_ar_path_gets_records_at_its_own_width_and_keeps_its_masks():
    torch.manual_seed(5)
    model = model_module.UnifiedTransformer(
        ModelConfig(**_SIZES, modalities=["text", "time_series"])
    ).eval()
    sentinel = {"time_series": torch.ones(1, dtype=torch.bool)}
    model._modality_pad_masks = sentinel
    inputs = {"text": torch.ones(2, 3, dtype=torch.long), "time_series": _inputs()["time_series"]}
    sources = {
        sample: [(i, s) for i, s in slots if s[0] == "time_series"]
        for sample, slots in _SOURCES.items()
    }
    records = model.observation_records(inputs, _bindings(sources))
    assert [r.instance_id for r in records] == ["ts-0a", "ts-0b", "ts-1a"]
    assert all(r.width == 16 for r in records)
    assert records[1].valid.tolist() == [True, False, False]
    assert model._modality_pad_masks is sentinel


def test_binding_and_block_validation():
    slot = ObservationSlot(0, 0, 0, "a")
    for kwargs in (
        {"row": -1},
        {"row": True},
        {"ordinal": 1.0},
        {"modality": "text"},
        {"role": "robot"},
        {"slot": (0, 0, 0, "a")},
    ):
        values = dict(row=0, modality="image", ordinal=0, slot=slot, role="user")
        values.update(kwargs)
        with pytest.raises(ValueError):
            SlotBinding(**values)
    assert SlotBinding(
        row=0, modality="dna_variant", ordinal=0, slot=slot, role="system"
    ).source == ("dna_variant", 0, 0)

    plan = _plan({0: [("a", ("image", 0, 0))]})
    with pytest.raises(ValueError, match="no encoded source for slot"):
        bindings_from_plan(plan, {})
    with pytest.raises(ValueError, match="sources without a slot"):
        bindings_from_plan(plan, {(0, "a"): ("image", 0, 0), (0, "b"): ("image", 0, 1)})

    assert instance_rows_for(2, 3) == 2 and instance_rows_for(6, 3) == 3
    for rows, budget in ((7, 3), (4, 0), (4, True)):
        with pytest.raises(ValueError):
            instance_rows_for(rows, budget)

    rows = torch.zeros(2, 3, 8)
    prefix = torch.tensor([[True, True, False], [True, True, True]])
    EncodedModality("crystal", rows, prefix, lengths=torch.tensor([2, 3]))
    for kwargs in (
        {
            "valid": torch.tensor([[True, False, True], [True, True, True]]),
            "lengths": torch.tensor([2, 3]),
        },
        {"valid": prefix, "lengths": torch.tensor([2, 3]), "instance_rows": 3},
        {"valid": prefix.long(), "instance_rows": 3},
        {"valid": prefix, "instance_rows": 2},
        {"valid": prefix, "instance_rows": 3, "modality": "text"},
        {"valid": prefix, "instance_rows": 3, "projected": rows.long()},
    ):
        values = dict(modality="crystal", projected=rows)
        values.update(kwargs)
        with pytest.raises(ValueError):
            EncodedModality(**values)

    block = EncodedModality("image", torch.zeros(1, 4, 7), torch.ones(1, 4, dtype=torch.bool), 4)
    with pytest.raises(ValueError, match="rows are 7 wide; the backend takes 8"):
        build_observation_records([block], [], output_width=8)
    with pytest.raises(ValueError, match="two encoded blocks"):
        build_observation_records([block, block], [], output_width=7)
    with pytest.raises(ValueError, match="only SlotBinding"):
        build_observation_records([block], [object()], output_width=7)
