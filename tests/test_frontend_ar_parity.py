"""AR parity of the shared encode-and-project step (M14 frontend).

``UnifiedTransformer._process_multimodal_embeddings`` now calls the shared
``_encode_and_project_modality`` helper, the same one
``UnifiedTransformer.observation_records`` calls. The oracle below is a verbatim
copy of the method as it stood at the M14 base, before the helper was factored
out. Each case runs the current method and the oracle on one model from the same
RNG state and compares, exactly: the ``(name, tensor)`` list,
``_modality_pad_masks``, the RNG state afterwards, gradients after backward, log
records and errors.

Encoders are test-owned stand-ins (fixture coverage; nothing is downloaded).
Crystal uses the real cached OrbV3 encoder, and text with a backbone uses the
tiny local causal LM from ``tests/offline_hf.py``.
"""

from __future__ import annotations

import logging
import random
from unittest.mock import Mock

import pytest
import src.model as model_module
import torch
from src.config import ModelConfig
from src.modalities import Modality
from torch import nn

pytestmark = pytest.mark.unit

# The oracle logs through the same logger the model uses.
logger = logging.getLogger("src.model")


# The oracle: PR #21's method at the M14 base (d4f063e), copied verbatim.
# fmt: off
class _BaseFrontend:
    def _process_multimodal_embeddings(self, inputs):
        """Encodes and projects all modalities into a list of (name, tensor).

        Args:
            inputs: Dict mapping modality name to input tensor.

        Returns:
            List of (modality_name, projected_embedding) tuples.
        """
        embeddings = []
        self._modality_pad_masks = {}
        for modality in self.config.modalities:
            if modality in inputs:
                # Special handling for text if backbone is present
                if modality == "text" and self.backbone is not None:
                    # Use backbone's own embedding layer directly
                    # This ensures tokenizer compatibility (e.g. OLMo input -> OLMo embedding)
                    embed_layer = self.backbone.get_input_embeddings()
                    projected = embed_layer(inputs[modality])

                    # --- Text-Only Dropout (Molmo Paper) ---
                    # Dropping entire text tokens (masking) to force reliance on image.
                    # Only apply during training.
                    if self.training and getattr(self.config, "text_dropout", 0.0) > 0.0:
                        mask_prob = self.config.text_dropout
                        # Token-level dropout (Molmo paper): zero entire text token vectors
                        # to force reliance on image/modality tokens during training.
                        # mask shape: (B, T_text, 1) — broadcasts over embedding dim
                        mask = torch.bernoulli(
                            torch.ones_like(projected[:, :, :1]) * (1 - mask_prob)
                        )
                        projected = projected * mask
                        # Alternative: element-wise dropout (may suit non-VLM modalities)
                        # projected = F.dropout(projected, p=mask_prob, training=True)
                    # ---------------------------------------

                    embeddings.append((modality, projected))
                    continue

                # DNA: reference/variant sequences arrive as two independent
                # sub-inputs under one "dna" entry. They share the single
                # DNAEncoder/projector registered above, but each gets encoded
                # and projected separately (early fusion) and emitted as its
                # own (name, embedding) entry — "dna_reference"/"dna_variant"
                # — so the merge step below can splice each into its own
                # token span (see _PARENT_MODALITY in
                # _merge_text_input_ids_with_modality_embeds).
                if modality == Modality.DNA and isinstance(inputs[modality], dict):
                    raw_features = inputs[modality]
                    if "dna_reference" in raw_features or "dna_variant" in raw_features:
                        for sub_modality in ("dna_reference", "dna_variant"):
                            if sub_modality not in raw_features:
                                continue
                            feature = raw_features[sub_modality]
                            if (
                                isinstance(feature, list | tuple)
                                and len(feature) == 2
                                and all(isinstance(x, torch.Tensor) for x in feature)
                            ):
                                encoder_input = {
                                    "input_ids": feature[0],
                                    "attention_mask": feature[1],
                                }
                            elif isinstance(feature, list | tuple) and len(feature) == 1:
                                encoder_input = feature[0]
                            else:
                                encoder_input = feature

                            sub_encoded = self.encoders[modality](encoder_input)
                            if getattr(self, "_encoder_frozen_cache", {}).get(modality, False):
                                sub_encoded = sub_encoded.detach()

                            try:
                                projected = self._project_modality_features(modality, sub_encoded)
                            except Exception as e:
                                logger.error(f"Error projecting {sub_modality}: {e}")
                                logger.error(f"Feature Shape: {sub_encoded.shape}")
                                logger.error(f"Projector: {self.projectors[modality]}")
                                raise e

                            embeddings.append((sub_modality, projected))
                        continue  # dna_reference/dna_variant handled above; skip the generic path below

                # 1. Encode
                # Forward through encoder unconditionally for static_graph compatibility.
                # Detach output of frozen encoders to prevent autograd graph building through them.
                # This achieves the same memory/compute savings as torch.no_grad() without
                # changing the forward graph structure (which breaks DDP static_graph).
                encoder_input = inputs[modality]
                reference_shape = None
                reference_valid = None
                if modality == "image" and encoder_input.ndim == 5:
                    reference_shape = encoder_input.shape[:2]
                    reference_valid = inputs.get("image_mask")
                    if reference_valid is None:
                        reference_valid = torch.ones(reference_shape, device=encoder_input.device, dtype=torch.bool)
                    if reference_valid.shape != reference_shape or not torch.all((reference_valid == 0) | (reference_valid == 1)):
                        raise ValueError("image_mask must be binary with shape (B, N)")
                    reference_valid = reference_valid.to(device=encoder_input.device, dtype=torch.bool).flatten()
                    if not reference_valid.any():
                        continue
                    # Padding must not affect projector batch statistics or
                    # consume encoder work, even before the sequence is merged.
                    encoder_input = encoder_input.flatten(0, 1)[reference_valid]
                features = self.encoders[modality](encoder_input)
                pad_mask = getattr(self.encoders[modality], "_last_pad_mask", None)


                # Detach if encoder is frozen (avoids backward through encoder)
                # Use cached frozen state to avoid O(params) check every forward
                if getattr(self, "_encoder_frozen_cache", {}).get(modality, False):
                    features = features.detach()


                # 2. Project
                try:
                    projected = self._project_modality_features(modality, features)
                except Exception as e:
                    logger.error(f"Error projecting {modality}: {e}")
                    logger.error(f"Feature Shape: {features.shape}")
                    logger.error(f"Projector: {self.projectors[modality]}")
                    raise e
                if reference_shape is not None:
                    per_reference, width = projected.shape[1:]
                    scattered = projected.new_zeros((reference_shape[0] * reference_shape[1], per_reference, width))
                    scattered[reference_valid.to(projected.device)] = projected
                    projected = scattered.reshape(reference_shape[0], reference_shape[1] * per_reference, width)
                if pad_mask is not None:
                    if pad_mask.shape != projected.shape[:2]:
                        raise ValueError(
                            f"{modality} pad mask shape {tuple(pad_mask.shape)} does not "
                            f"match projected features {tuple(projected.shape)}"
                        )
                    self._modality_pad_masks[modality] = pad_mask.detach()
                embeddings.append((modality, projected))
        return embeddings
# fmt: on


def _oracle(model, inputs):
    return _BaseFrontend._process_multimodal_embeddings(model, inputs)


def _current(model, inputs):
    return model._process_multimodal_embeddings(inputs)


class _Text(nn.Module):
    """Stand-in text encoder: a token embedding."""

    def __init__(self, d_text):
        super().__init__()
        self.embedding = nn.Embedding(32, d_text)

    def forward(self, ids):
        return self.embedding(ids)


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
    """Stand-in DNA encoder; like the real one it never sets a pad mask."""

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


@pytest.fixture(autouse=True)
def _restore_global_rng():
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    yield
    random.setstate(python_state)
    torch.set_rng_state(torch_state)


@pytest.fixture
def stand_ins(monkeypatch):
    monkeypatch.setattr(model_module, "TextEncoder", _Text)
    monkeypatch.setattr(model_module, "ImageEncoder", _Image)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _Series)
    monkeypatch.setattr(model_module, "DNAEncoder", _DNA)


def _model(modalities, *, seed=7, **fields):
    values = {
        "vocab_size": 32,
        "d_model": 16,
        "d_text": 8,
        "d_img": 6,
        "d_ts": 5,
        "d_dna": 4,
        "ts_variates": 2,
        "max_ts_length": 3,
        "max_dna_length": 5,
        "num_layers": 1,
        "num_heads": 2,
        "num_experts": 2,
        "num_experts_per_token": 1,
        "dropout": 0.0,
        "max_seq_len": 64,
        "modalities": modalities,
    }
    values.update(fields)
    torch.manual_seed(seed)
    return model_module.UnifiedTransformer(ModelConfig(**values))


def _generator(seed):
    return torch.Generator().manual_seed(seed)


def _images(*shape, seed=11):
    return torch.randn(*shape, generator=_generator(seed))


def _series(seed=12):
    series = torch.randn(2, 6, 2, generator=_generator(seed))
    series[0, 4:] = 0.0  # padded steps of row 0
    series[1, 5:] = 0.0
    return series


def _dna_ids(seed=13):
    return torch.randint(0, 8, (2, 5), generator=_generator(seed))


def _crystals(seed=14):
    generator = _generator(seed)
    return [torch.randn(3, 256, generator=generator), torch.randn(5, 256, generator=generator)]


def _text(seed=15):
    return torch.randint(1, 32, (2, 4), generator=_generator(seed))


def _run(fn, model, inputs, seed):
    model._modality_pad_masks = {"stale": torch.ones(1)}
    torch.manual_seed(seed)
    out = fn(model, inputs)
    return out, dict(model._modality_pad_masks), torch.get_rng_state()


def _assert_same_embeddings(actual, expected):
    assert [name for name, _ in actual] == [name for name, _ in expected]
    for (name, got), (want_name, want) in zip(actual, expected, strict=True):
        assert type(name) is type(want_name), name
        assert got.dtype == want.dtype, name
        assert got.requires_grad == want.requires_grad, name
        assert torch.equal(got, want), name


def _assert_same_masks(actual, expected):
    assert list(actual) == list(expected)
    for key, want in expected.items():
        assert actual[key].dtype == want.dtype, key
        assert torch.equal(actual[key], want), key


def _grads(model):
    return {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def _backward(embeddings, seed):
    generator = _generator(seed)
    loss = sum(
        (tensor * torch.randn(tensor.shape, generator=generator)).sum()
        for _, tensor in embeddings
        if tensor.requires_grad
    )
    if torch.is_tensor(loss):
        loss.backward()


def _assert_parity(model, inputs, *, seed=3, train=True):
    model.train(train)
    actual, actual_masks, actual_rng = _run(_current, model, inputs, seed)
    _backward(actual, seed)
    actual_grads = _grads(model)
    model.zero_grad(set_to_none=True)
    expected, expected_masks, expected_rng = _run(_oracle, model, inputs, seed)
    _backward(expected, seed)
    expected_grads = _grads(model)
    model.zero_grad(set_to_none=True)

    _assert_same_embeddings(actual, expected)
    _assert_same_masks(actual_masks, expected_masks)
    assert torch.equal(actual_rng, expected_rng)
    assert list(actual_grads) == list(expected_grads)
    for name, want in expected_grads.items():
        assert torch.equal(actual_grads[name], want), name
    return actual, actual_masks, actual_grads


def _assert_same_error(model, inputs, caplog, *, seed=3):
    caplog.set_level(logging.ERROR, logger="src.model")
    caplog.clear()
    torch.manual_seed(seed)
    with pytest.raises(Exception) as actual:
        _current(model, inputs)
    actual_logs = [(r.levelno, r.getMessage()) for r in caplog.records]
    caplog.clear()
    torch.manual_seed(seed)
    with pytest.raises(Exception) as expected:
        _oracle(model, inputs)
    expected_logs = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)
    assert actual_logs == expected_logs
    return actual.value, actual_logs


FREEZE = pytest.mark.parametrize("freeze", [True, False], ids=["frozen", "trainable"])
MODE = pytest.mark.parametrize("train", [True, False], ids=["train", "eval"])


@FREEZE
@MODE
def test_image_batches_match_the_base_merge(stand_ins, freeze, train):
    model = _model(["text", "image"], freeze_encoders=freeze)
    four_d = {"text": _text(), "image": _images(2, 3, 2, 2)}
    out, masks, grads = _assert_parity(model, four_d, train=train)
    assert [name for name, _ in out] == ["text", "image"]
    assert out[1][1].shape == (2, 4, 16) and masks == {}
    # Positive control: the trainable path really reaches the encoder.
    assert any(name.startswith("encoders.image.") for name in grads) is (not freeze)

    mask = torch.tensor([[1, 0, 1], [0, 1, 0]])
    padded = {"text": _text(), "image": _images(2, 3, 3, 2, 2), "image_mask": mask}
    out, _, _ = _assert_parity(model, padded, train=train)
    image = out[1][1]
    assert image.shape == (2, 12, 16)
    assert torch.equal(image[0, 4:8], torch.zeros(4, 16)) and torch.equal(
        image[1, :4], torch.zeros(4, 16)
    )

    no_mask = {"image": _images(1, 2, 3, 2, 2)}
    _assert_parity(model, no_mask, train=train)
    all_padded = {"text": _text(), "image": _images(1, 2, 3, 2, 2), "image_mask": torch.zeros(1, 2)}
    out, _, _ = _assert_parity(model, all_padded, train=train)
    assert [name for name, _ in out] == ["text"]


@FREEZE
@MODE
def test_time_series_pad_masks_match_the_base_merge(stand_ins, freeze, train):
    model = _model(["text", "time_series"], freeze_encoders=freeze)
    out, masks, _ = _assert_parity(model, {"text": _text(), "time_series": _series()}, train=train)
    assert list(masks) == ["time_series"]
    assert masks["time_series"].tolist() == [[False] * 4 + [True] * 2, [False] * 5 + [True]]
    assert out[1][1].shape == (2, 6, 16)


@FREEZE
@MODE
def test_crystal_batches_match_the_base_merge(stand_ins, freeze, train):
    model = _model(["text", "crystal"], freeze_encoders=freeze, is_interleaved_qa=True)
    out, masks, _ = _assert_parity(model, {"crystal": _crystals()}, train=train)
    assert [name for name, _ in out] == ["crystal"]
    assert masks["crystal"].tolist() == [[False] * 3 + [True] * 2, [False] * 5]


@FREEZE
@MODE
def test_dna_spans_match_the_base_merge(stand_ins, freeze, train):
    model = _model(["text", "dna"], freeze_encoders=freeze)
    ids = _dna_ids()
    attention = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    spans = {
        "dna_reference": (ids, attention),
        "dna_variant": [ids.flip(1)],
    }
    out, masks, _ = _assert_parity(model, {"text": _text(), "dna": spans}, train=train)
    assert [name for name, _ in out] == ["text", "dna_reference", "dna_variant"]
    assert masks == {}

    encoding = {
        "dna_variant": {"input_ids": ids.unsqueeze(1), "attention_mask": attention.unsqueeze(1)}
    }
    out, _, _ = _assert_parity(model, {"dna": encoding}, train=train)
    assert [name for name, _ in out] == ["dna_variant"]

    # A stale, misshapen encoder pad mask: the span path never reads it, the
    # generic path does (and both versions then refuse the same way).
    model.encoders["dna"]._last_pad_mask = torch.ones(3, 3, dtype=torch.bool)
    _assert_parity(model, {"dna": spans}, train=train)
    model.encoders["dna"]._last_pad_mask = torch.zeros(2, 5, dtype=torch.bool)
    out, masks, _ = _assert_parity(model, {"dna": ids}, train=train)
    assert [name for name, _ in out] == ["dna"] and list(masks) == ["dna"]


@MODE
def test_all_paths_together_match_the_base_merge(stand_ins, train):
    model = _model(
        ["text", "image", "time_series", "dna", "crystal"],
        freeze_encoders=False,
        is_interleaved_qa=True,
    )
    inputs = {
        "text": _text(),
        "image": _images(2, 2, 3, 2, 2),
        "image_mask": torch.tensor([[True, False], [True, True]]),
        "time_series": _series(),
        "dna": {"dna_reference": [_dna_ids()], "dna_variant": [_dna_ids(seed=21)]},
        "crystal": _crystals(),
    }
    out, masks, _ = _assert_parity(model, inputs, train=train)
    assert [name for name, _ in out] == [
        "text",
        "image",
        "time_series",
        "dna_reference",
        "dna_variant",
        "crystal",
    ]
    assert list(masks) == ["time_series", "crystal"]


@MODE
def test_a_stale_frozen_cache_detaches_like_the_base(stand_ins, train):
    # The base detaches on the frozen-state cache taken at construction, not on
    # requires_grad: encoders unfrozen later still get no gradient.
    model = _model(["text", "image", "time_series", "dna"], freeze_encoders=True)
    frozen = ("encoders.image.", "encoders.time_series.", "encoders.dna.")
    for name, param in model.named_parameters():
        if name.startswith(frozen):
            param.requires_grad_(True)
    inputs = {
        "text": _text(),
        "image": _images(2, 3, 2, 2),
        "time_series": _series(),
        "dna": {"dna_reference": [_dna_ids()], "dna_variant": [_dna_ids(seed=21)]},
    }
    _, _, grads = _assert_parity(model, inputs, train=train)
    assert all(model._encoder_frozen_cache[key] for key in ("image", "time_series", "dna"))
    assert not any(name.startswith(frozen) for name in grads)
    # Positive control: with the cache cleared the same encoders do get gradients.
    for key in ("image", "time_series", "dna"):
        model._encoder_frozen_cache[key] = False
    _, _, grads = _assert_parity(model, inputs, train=train)
    assert {name.split(".")[1] for name in grads if name.startswith(frozen)} == {
        "image",
        "time_series",
        "dna",
    }


def test_text_dropout_with_a_backbone_matches_the_base_merge(stand_ins, monkeypatch):
    import transformers  # a hard dependency of the repo: fail, never skip, without it

    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip(
            "BLOCKED: this transformers release has no Qwen3ForCausalLM for the tiny local HF model"
        )
    from tests.offline_hf import StubTokenizer, build_tiny_causal_lm

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        Mock(side_effect=lambda *args, **kwargs: build_tiny_causal_lm(transformers)),
    )
    monkeypatch.setattr(
        model_module, "load_cached_tokenizer", Mock(side_effect=lambda *a, **k: StubTokenizer())
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    model = _model(
        ["text", "image"],
        llm_backbone_id="fixture/backbone",
        text_dropout=0.5,
        freeze_encoders=False,
    )
    assert model.backbone is not None and model.backbone_dim == 64
    inputs = {"text": _text(), "image": _images(2, 3, 2, 2)}
    out, _, _ = _assert_parity(model, inputs, seed=5, train=True)
    text = out[0][1]
    # Positive control: dropout really zeroed whole token vectors in training.
    zeroed = (text == 0).all(dim=-1)
    assert zeroed.any() and not zeroed.all()
    out, _, _ = _assert_parity(model, inputs, seed=5, train=False)
    assert not (out[0][1] == 0).all(dim=-1).any()


def test_errors_and_logs_match_the_base_merge(stand_ins, caplog):
    model = _model(["text", "image", "time_series", "dna"])
    for mask in (torch.tensor([[1, 2]]), torch.ones(1, 3)):
        error, logs = _assert_same_error(
            model, {"image": _images(1, 2, 3, 2, 2), "image_mask": mask}, caplog
        )
        assert isinstance(error, ValueError) and "image_mask must be binary" in str(error)
        assert logs == []

    model.encoders["dna"]._last_pad_mask = torch.ones(3, 3, dtype=torch.bool)
    error, _ = _assert_same_error(model, {"dna": _dna_ids()}, caplog)
    assert "pad mask shape (3, 3) does not match" in str(error)
    model.encoders["dna"]._last_pad_mask = None

    # A projector built for another source width fails inside the projector.
    model.projectors["time_series"].fc1 = nn.Linear(
        7, model.projectors["time_series"].fc1.out_features
    )
    error, logs = _assert_same_error(model, {"time_series": _series()}, caplog)
    assert isinstance(error, RuntimeError)
    assert [message.split(":")[0] for _, message in logs] == [
        "Error projecting time_series",
        "Feature Shape",
        "Projector",
    ]

    model.projectors["dna"].fc1 = nn.Linear(9, model.projectors["dna"].fc1.out_features)
    spans = {"dna": {"dna_variant": (_dna_ids(), torch.ones(2, 5, dtype=torch.long))}}
    error, logs = _assert_same_error(model, spans, caplog)
    assert logs[0][1].startswith("Error projecting dna_variant: ")


def test_projected_dtype_follows_the_projector_like_the_base(stand_ins):
    model = _model(["text", "time_series"])
    model.projectors["time_series"].to(torch.float64)
    out, _, _ = _assert_parity(model, {"time_series": _series()}, train=False)
    assert out[0][1].dtype == torch.float64


def test_modality_enum_and_string_configs_merge_alike(stand_ins):
    enum_model = _model([Modality.TEXT, Modality.TIME_SERIES])
    inputs = {"text": _text(), "time_series": _series()}
    out, masks, _ = _assert_parity(enum_model, inputs)
    assert [str(name) for name, _ in out] == ["text", "time_series"]
    assert [str(key) for key in masks] == ["time_series"]
