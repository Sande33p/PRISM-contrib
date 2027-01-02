"""Tests for the per-input validators in ``src/frontend/validation.py``.

Expected values are written by hand or come from independent code: naive
loops, a tiny transformers SigLIP patch embedding built from a config (no
weights), PR #21's cached OrbV3 encoder and cache reader, and PR #21's
Intern-S2 token padding.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from src.frontend.validation import (
    INTERN_S2_397B_PRESET,
    NT_2_5B_WIDTH,
    ORBV3_PRESET_MAX_ATOMS,
    ORBV3_PRESET_MAX_MERGED_LENGTH,
    SIGLIP2_BASE,
    SOURCE_WIDTHS,
    CacheAlignmentError,
    CrystalEvidence,
    DnaCheck,
    DnaSpanCheck,
    DnaSpanInput,
    ImageInputSpec,
    InputValidationError,
    LengthOverflowError,
    MalformedInputError,
    MaskError,
    MissingEvidenceError,
    MixedPlacementError,
    NonFiniteInputError,
    SpanRoleError,
    TimeSeriesLimits,
    WidthChangeError,
    check_crystal_padding,
    check_image_features,
    check_time_series_tokens,
    resolve_input_width,
    row_major_patches,
    siglip2_patch_positions,
    validate_cached_crystals,
    validate_dna_spans,
    validate_images,
    validate_time_series,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
PRESET = REPO / "src" / "conf" / "model" / "prism_olmo_1b_omnimodal.yaml"
META = torch.device("meta")

CKPT = "0123456789abcdef" * 4
SOURCE_SHA = "fedcba9876543210" * 4
FEATURES_SHA = "00112233445566778899aabbccddeeff" * 2


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _refuses(
    error: type[Exception], fn: Callable[..., object], *args: object, **kwargs: object
) -> str:
    """Call ``fn``, require exactly ``error`` (not a subclass) and return its message."""
    with pytest.raises(error) as info:
        fn(*args, **kwargs)
    assert type(info.value) is error, f"{type(info.value).__name__}: {info.value}"
    return str(info.value)


# ------------------------------------------------------------ constants


def test_constants_match_the_selected_preset_and_the_spec_widths():
    from src.decoders.task_routes import INPUT_MODALITIES

    preset = yaml.safe_load(PRESET.read_text(encoding="utf-8"))
    assert (preset["ts_variates"], preset["max_ts_length"]) == (10, 512)
    assert (preset["max_crystal_atoms"], preset["max_merged_seq_length"]) == (1792, 4096)
    assert (preset["d_img"], preset["d_ts"], preset["d_dna"]) == (768, 4096, 2560)
    assert preset["dna_is_evo2"] is False
    assert (INTERN_S2_397B_PRESET.max_variates, INTERN_S2_397B_PRESET.max_length) == (10, 512)
    assert (ORBV3_PRESET_MAX_ATOMS, ORBV3_PRESET_MAX_MERGED_LENGTH) == (1792, 4096)
    assert dict(SOURCE_WIDTHS) == {
        "siglip2": 768,
        "intern_s2_397b": 4096,
        "cached_orbv3": 256,
        "nt_2_5b": 2560,
    }
    assert set(SOURCE_WIDTHS) == set(INPUT_MODALITIES)
    assert NT_2_5B_WIDTH == 2560
    assert (SIGLIP2_BASE.image_size, SIGLIP2_BASE.patch_size, SIGLIP2_BASE.width) == (224, 16, 768)
    assert SIGLIP2_BASE.grid == (14, 14)
    assert SIGLIP2_BASE.tokens == 196


def test_every_refusal_is_a_value_error():
    for error in (
        MalformedInputError,
        WidthChangeError,
        MaskError,
        LengthOverflowError,
        NonFiniteInputError,
        MixedPlacementError,
        CacheAlignmentError,
        MissingEvidenceError,
        SpanRoleError,
    ):
        assert issubclass(error, InputValidationError)
        assert issubclass(error, ValueError)
    assert issubclass(WidthChangeError, MalformedInputError)


# --------------------------------------------------------------- widths


@pytest.mark.parametrize(
    "name, width",
    [("siglip2", 768), ("intern_s2_397b", 4096), ("cached_orbv3", 256), ("nt_2_5b", 2560)],
)
def test_native_widths_resolve(name, width):
    assert resolve_input_width(name, native_width=width) == width
    assert resolve_input_width(name, native_width=width, configured_width=width) == width


@pytest.mark.parametrize(
    "name, width", [("intern_s2_397b", 4096), ("cached_orbv3", 256), ("nt_2_5b", 2560)]
)
def test_fixed_width_paths_refuse_other_widths(name, width):
    _refuses(WidthChangeError, resolve_input_width, name, native_width=width + 1)
    _refuses(
        WidthChangeError, resolve_input_width, name, native_width=width, configured_width=width - 1
    )


def test_an_alternative_siglip2_width_is_an_explicit_width_change():
    assert resolve_input_width("siglip2", native_width=1152) == 1152
    assert resolve_input_width("siglip2", native_width=1152, configured_width=1152) == 1152
    # A configured width never stands in for the native one: PR #21's d_img default (512)
    # and the base width (768) against a wider encoder both need a rebuilt mapping.
    _refuses(
        WidthChangeError, resolve_input_width, "siglip2", native_width=768, configured_width=512
    )
    _refuses(
        WidthChangeError, resolve_input_width, "siglip2", native_width=1152, configured_width=768
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_name": "orb", "native_width": 256},
        {"input_name": "siglip2", "native_width": 0},
        {"input_name": "siglip2", "native_width": True},
        {"input_name": "siglip2", "native_width": 768.0},
        {"input_name": "siglip2", "native_width": 768, "configured_width": 0},
        {"input_name": "nt_2_5b", "native_width": 2560, "configured_width": "2560"},
    ],
)
def test_width_arguments_are_checked(kwargs):
    _refuses(MalformedInputError, resolve_input_width, **kwargs)


# --------------------------------------------------------------- images

TINY = ImageInputSpec("<tiny-siglip2>", image_size=32, patch_size=8, width=8)


def test_image_spec_geometry():
    assert TINY.grid == (4, 4)
    assert TINY.tokens == 16
    for args in [
        ("<x>", 30, 8, 8),
        ("", 32, 8, 8),
        (" <x>", 32, 8, 8),
        ("<x>", 32, 0, 8),
        ("<x>", 32, 8, 0),
        ("<x>", 32.0, 8, 8),
    ]:
        _refuses(MalformedInputError, ImageInputSpec, *args)


def test_single_images_are_one_valid_slot_each():
    pixels = torch.randn(3, 3, 32, 32, generator=_gen(0))
    check = validate_images(pixels, spec=TINY)
    assert check.layout == "single"
    assert check.valid.tolist() == [[True], [True], [True]]
    assert check.lengths.dtype == torch.int64
    assert check.lengths.tolist() == [[16], [16], [16]]
    assert check.num_valid == 3


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64, torch.float32])
def test_padded_slots_follow_the_mask(mask_dtype):
    pixels = torch.randn(2, 3, 3, 32, 32, generator=_gen(1))
    pixels[0, 1] = pixels[0, 0]  # a repeated image is a slot of its own
    pixels[0, 2] = float("nan")  # padding slots are never read
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]]).to(mask_dtype)
    check = validate_images(pixels, mask, spec=TINY)
    assert check.layout == "slots"
    assert check.valid.dtype == torch.bool
    assert check.valid.tolist() == [[True, True, False], [False, True, True]]
    assert check.lengths.tolist() == [[16, 16, 0], [0, 16, 16]]
    assert check.num_valid == 4


def test_the_base_resolution_is_required():
    check = validate_images(torch.zeros(1, 3, 224, 224))
    assert check.spec is SIGLIP2_BASE
    assert check.lengths.tolist() == [[196]]
    _refuses(MalformedInputError, validate_images, torch.zeros(1, 3, 256, 256))
    _refuses(MalformedInputError, validate_images, torch.zeros(1, 3, 224, 192))


def test_image_refusals():
    pixels = torch.randn(2, 3, 3, 32, 32, generator=_gen(2))
    mask = torch.tensor([[True, True, False], [False, True, True]])
    # PR #21 treats every slot of a 5-D batch as real when image_mask is missing.
    _refuses(MaskError, validate_images, pixels, spec=TINY)
    _refuses(MaskError, validate_images, pixels[:, 0], mask[:, :1], spec=TINY)
    _refuses(MaskError, validate_images, pixels, mask[:, :2], spec=TINY)
    _refuses(MaskError, validate_images, pixels, mask.long() * 2, spec=TINY)
    _refuses(MaskError, validate_images, pixels, mask.float() * 0.5, spec=TINY)
    _refuses(MaskError, validate_images, pixels, mask.tolist(), spec=TINY)
    _refuses(MixedPlacementError, validate_images, pixels, mask.to(META), spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels[0, 0], spec=TINY)
    _refuses(MalformedInputError, validate_images, (pixels * 255).to(torch.uint8), mask, spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels.tolist(), mask, spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels[:, :, :1], mask, spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels[..., :16, :16], mask, spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels[:0], mask[:0], spec=TINY)
    _refuses(MalformedInputError, validate_images, pixels[:, :0], mask[:, :0], spec=TINY)
    broken = pixels.clone()
    broken[1, 1, 0, 0, 0] = float("inf")
    assert "sample 1, slot 1" in _refuses(
        NonFiniteInputError, validate_images, broken, mask, spec=TINY
    )
    single = pixels[:, 0].clone()
    single[1, 2, 5, 5] = float("nan")
    assert "sample 1, slot 0" in _refuses(NonFiniteInputError, validate_images, single, spec=TINY)


def test_image_features_must_cover_the_valid_slots():
    pixels = torch.randn(2, 3, 3, 32, 32, generator=_gen(3))
    check = validate_images(pixels, torch.tensor([[1, 1, 0], [0, 1, 1]]), spec=TINY)
    features = torch.randn(4, 16, 8, generator=_gen(4))
    assert torch.equal(check_image_features(features, check), check.lengths)
    _refuses(WidthChangeError, check_image_features, features[..., :7], check)
    cls_token = torch.randn(4, 17, 8, generator=_gen(5))  # SigLIP2 has no CLS token
    _refuses(MalformedInputError, check_image_features, cls_token, check)
    _refuses(MalformedInputError, check_image_features, features[:3], check)
    _refuses(MalformedInputError, check_image_features, features[0], check)
    _refuses(MalformedInputError, check_image_features, features.to(torch.int32), check)
    broken = features.clone()
    broken[2, 3, 1] = float("nan")
    _refuses(NonFiniteInputError, check_image_features, broken, check)


def test_patch_positions_are_row_major():
    expected = [[row, col] for row in range(4) for col in range(4)]
    assert siglip2_patch_positions(TINY).tolist() == expected
    base = siglip2_patch_positions()
    assert base.shape == (196, 2)
    assert base.dtype == torch.int64
    assert base[[0, 1, 13, 14, 15, 195]].tolist() == [
        [0, 0],
        [0, 1],
        [0, 13],
        [1, 0],
        [1, 1],
        [13, 13],
    ]


@pytest.mark.parametrize("lead", [(2,), (2, 3)])
def test_row_major_patches_match_a_naive_loop(lead):
    pixels = torch.randn(*lead, 3, 32, 32, generator=_gen(6))
    patches = row_major_patches(pixels, 8)
    assert patches.shape == (*lead, 16, 3 * 8 * 8)
    images = pixels.reshape(-1, 3, 32, 32)
    flat = patches.reshape(-1, 16, 192)
    for image in range(images.shape[0]):
        for row in range(4):
            for col in range(4):
                block = images[image, :, row * 8 : (row + 1) * 8, col * 8 : (col + 1) * 8]
                assert torch.equal(flat[image, row * 4 + col], block.reshape(-1))


def test_row_major_patches_follow_the_siglip_patch_embedding():
    from transformers import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipVisionEmbeddings

    torch.manual_seed(0)  # the module's own initialization; no weights are loaded
    config = SiglipVisionConfig(
        hidden_size=8,
        image_size=32,
        patch_size=8,
        num_channels=3,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    embeddings = SiglipVisionEmbeddings(config).double().eval()
    pixels = torch.randn(2, 3, 32, 32, generator=_gen(7), dtype=torch.float64)
    with torch.no_grad():
        oracle = embeddings(pixels) - embeddings.position_embedding.weight
        conv = embeddings.patch_embedding
        ours = row_major_patches(pixels, 8) @ conv.weight.reshape(8, -1).T + conv.bias
    torch.testing.assert_close(ours, oracle, rtol=1e-5, atol=1e-6)


def test_row_major_patch_refusals():
    pixels = torch.randn(2, 3, 32, 32, generator=_gen(8))
    _refuses(MalformedInputError, row_major_patches, pixels, 7)
    _refuses(MalformedInputError, row_major_patches, pixels, 0)
    _refuses(MalformedInputError, row_major_patches, pixels[0, 0], 8)
    _refuses(MalformedInputError, row_major_patches, pixels.tolist(), 8)


# ---------------------------------------------------------- time series


def test_ragged_repeated_and_absent_series():
    first = torch.randn(7, 3, generator=_gen(10))
    longest = torch.randn(512, 10, generator=_gen(11))  # both preset caps, inclusive
    check = validate_time_series([first, None, longest, first.clone()])
    assert check.limits is INTERN_S2_397B_PRESET
    assert check.valid.tolist() == [True, False, True, True]
    assert check.lengths.tolist() == [7, 0, 512, 7]
    assert check.variates.tolist() == [3, 0, 10, 3]
    assert check.nonfinite.tolist() == [0, 0, 0, 0]
    assert check.num_present == 3
    assert check.lengths.dtype == check.variates.dtype == torch.int64


def test_all_absent_series():
    check = validate_time_series([None, None])
    assert check.valid.tolist() == [False, False]
    assert check.num_present == 0
    assert check.valid.device == torch.device("cpu")


def test_series_above_the_caps_are_refused():
    # PR #21 left-truncates histories up to 300,000 steps and never checks variates.
    _refuses(LengthOverflowError, validate_time_series, [torch.zeros(513, 10)])
    _refuses(LengthOverflowError, validate_time_series, [torch.zeros(512, 11)])
    short = TimeSeriesLimits("<short>", max_variates=2, max_length=4)
    assert validate_time_series([torch.zeros(4, 2)], limits=short).lengths.tolist() == [4]
    _refuses(LengthOverflowError, validate_time_series, [torch.zeros(5, 2)], limits=short)
    _refuses(LengthOverflowError, validate_time_series, [torch.zeros(4, 3)], limits=short)
    for args in [("<x>", 0, 4), ("<x>", 2, 0), ("", 2, 4), ("<x>", 2.0, 4)]:
        _refuses(MalformedInputError, TimeSeriesLimits, *args)


def test_non_finite_series_are_refused_unless_allowed():
    series = torch.randn(6, 2, generator=_gen(12))
    series[3, 1] = float("nan")
    series[0, 0] = float("-inf")
    _refuses(NonFiniteInputError, validate_time_series, [series])
    check = validate_time_series([None, series], allow_nonfinite=True)
    assert check.nonfinite.tolist() == [0, 2]
    assert check.valid.tolist() == [False, True]
    _refuses(MalformedInputError, validate_time_series, [series], allow_nonfinite=1)


def test_time_series_refusals():
    good = torch.randn(4, 2, generator=_gen(13))
    for value in ([], good, "series", [good[:, 0]], [good.long()], [good.tolist()]):
        _refuses(MalformedInputError, validate_time_series, value)
    _refuses(MissingEvidenceError, validate_time_series, [torch.zeros(0, 2)])
    _refuses(MissingEvidenceError, validate_time_series, [torch.zeros(4, 0)])
    _refuses(MixedPlacementError, validate_time_series, [good, good.double()])
    _refuses(MixedPlacementError, validate_time_series, [good, torch.zeros(4, 2, device=META)])


def _three_present():
    return validate_time_series([torch.zeros(7, 3), None, torch.zeros(9, 1), torch.zeros(2, 2)])


def test_token_lengths_follow_the_right_padded_mask():
    pad = torch.tensor(
        [
            [False, False, False, True, True, True],
            [False] * 6,
            [False, False, True, True, True, True],
        ]
    )
    lengths = check_time_series_tokens(pad, _three_present(), budget=6)
    assert lengths.dtype == torch.int64
    assert lengths.tolist() == [3, 0, 6, 2]


def test_token_lengths_match_pr21_intern_s2_padding():
    from src.encoders.time_series import TimeSeriesEncoder

    # The padding method reads only these three attributes of its encoder.
    encoder = SimpleNamespace(
        tokens_per_instance=lambda: 6, max_ts_length=512, encoder_type="intern_s2_397b"
    )
    check = _three_present()
    # Width 9 > budget 6: PR #21 keeps short rows and pools the 9-token row to 6.
    # Width 4 < budget 6: PR #21 right-pads every row.
    for width, raw, expected in [(9, [5, 2, 9], [5, 0, 2, 6]), (4, [4, 1, 3], [4, 0, 1, 3])]:
        embeddings = torch.randn(3, width, 4, generator=_gen(14))
        raw_pad = torch.arange(width)[None, :] >= torch.tensor(raw)[:, None]
        _, pad = TimeSeriesEncoder._pad_intern_s2_tokens(encoder, embeddings, raw_pad)
        assert pad.shape == (3, 6)
        assert check_time_series_tokens(pad, check, budget=6).tolist() == expected


def test_token_mask_refusals():
    check = _three_present()
    good = torch.zeros(3, 6, dtype=torch.bool)
    assert check_time_series_tokens(good, check, budget=6).tolist() == [6, 0, 6, 6]
    _refuses(MaskError, check_time_series_tokens, good.long(), check, budget=6)
    _refuses(MaskError, check_time_series_tokens, good[0], check, budget=6)
    _refuses(MaskError, check_time_series_tokens, good.tolist(), check, budget=6)
    # One row per present series: two series in one row, or one split over two, is refused.
    _refuses(MaskError, check_time_series_tokens, good[:2], check, budget=6)
    _refuses(
        MaskError, check_time_series_tokens, torch.zeros(4, 6, dtype=torch.bool), check, budget=6
    )
    wide = torch.zeros(3, 7, dtype=torch.bool)
    _refuses(LengthOverflowError, check_time_series_tokens, wide, check, budget=6)
    holed = good.clone()
    holed[1, 2] = True  # padding before a real token
    _refuses(MaskError, check_time_series_tokens, holed, check, budget=6)
    silent = good.clone()
    silent[2] = True
    _refuses(MissingEvidenceError, check_time_series_tokens, silent, check, budget=6)
    _refuses(MalformedInputError, check_time_series_tokens, good, check, budget=0)


# ------------------------------------------------------------- crystals


def _manifest(**changes: object) -> dict[str, object]:
    manifest: dict[str, object] = {
        "format": "alm-orbv3-node-features-v1",
        "complete": True,
        "model": "orb_v3_direct_20_omat",
        "checkpoint_sha256": CKPT,
        "structure_field": "atoms",
        "feature_width": 256,
        "feature_dtype": "float32",
        "samples": 2,
        "atoms": 8,
        "source_sha256": SOURCE_SHA,
        "features_sha256": FEATURES_SHA,
    }
    manifest.update(changes)
    return manifest


def _cached(key: str, atoms: int) -> CrystalEvidence:
    return CrystalEvidence.from_cache_manifest(_manifest(), sample_key=key, atoms=atoms)


def _online(key: str, atoms: int) -> CrystalEvidence:
    return CrystalEvidence(kind="online_orbv3", sample_key=key, atoms=atoms, checkpoint_sha256=CKPT)


def _atoms(count: int, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(count, 256, generator=_gen(seed), dtype=dtype)


def test_cached_crystals_with_absent_rows():
    rows = [_atoms(3, 20), None, torch.empty(0, 256), _atoms(5, 21)]
    evidence = [_cached("s0", 3), None, None, _cached("s3", 5)]
    check = validate_cached_crystals(rows, evidence, sample_keys=["s0", "s1", "s2", "s3"])
    assert check.valid.tolist() == [True, False, False, True]
    assert check.lengths.dtype == torch.int64
    assert check.lengths.tolist() == [3, 0, 0, 5]
    assert check.pad_mask.tolist() == [
        [False, False, False, True, True],
        [True] * 5,
        [True] * 5,
        [False] * 5,
    ]
    assert check.provenance[1] is None
    assert check.provenance[2] is None
    record = check.provenance[0]
    assert record is not None
    assert dict(record) == {
        "orbv3_features": "cached_verified",
        "orbv3_model": "orb_v3_direct_20_omat",
        "orbv3_checkpoint_sha256": CKPT,
        "sample_key": "s0",
        "atoms": "3",
        "orbv3_cache_format": "alm-orbv3-node-features-v1",
        "orbv3_source_sha256": SOURCE_SHA,
        "orbv3_features_sha256": FEATURES_SHA,
    }
    with pytest.raises(TypeError):
        record["atoms"] = "4"  # type: ignore[index]
    assert (check.max_atoms, check.max_merged_length) == (1792, None)


def test_all_absent_crystals():
    check = validate_cached_crystals(
        [None, torch.empty(0, 256)], [None, None], sample_keys=["a", "b"]
    )
    assert check.valid.tolist() == [False, False]
    assert check.pad_mask.shape == (2, 0)


def test_lengths_and_padding_match_pr21_cached_orbv3_encoder():
    from src.encoders.orb import CachedOrbV3Encoder, cached_orb_lengths

    rows = [_atoms(3, 22), torch.empty(0, 256), _atoms(6, 23), _atoms(1, 24)]
    evidence = [_cached("a", 3), None, _cached("c", 6), _cached("d", 1)]
    check = validate_cached_crystals(rows, evidence, sample_keys=["a", "b", "c", "d"])
    encoder = CachedOrbV3Encoder(1792)
    padded = encoder(rows)
    assert torch.equal(check.pad_mask, encoder._last_pad_mask)
    assert torch.equal(check.lengths, cached_orb_lengths(padded, encoder._last_pad_mask))
    assert torch.equal(check_crystal_padding(padded, encoder._last_pad_mask), check.lengths)


def _add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def test_evidence_from_a_cache_that_pr21_verifies(tmp_path):
    from src.data.alm_cached_shard import iter_cached_shard

    atoms = [2, 3]
    source, cache = tmp_path / "source.tar", tmp_path / "cache"
    cache.mkdir()
    with tarfile.open(source, "w") as tar:
        for key, count in enumerate(atoms):
            record = {"record": {"atoms": {"elements": ["Si"] * count}}}
            _add_member(tar, f"{key}.json", json.dumps(record).encode())
    with tarfile.open(cache / "features.tar", "w") as tar:
        for key, count in enumerate(atoms):
            buffer = io.BytesIO()
            np.save(buffer, _atoms(count, 25 + key).numpy())
            _add_member(tar, f"{key}.npy", buffer.getvalue())
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    features_sha = hashlib.sha256((cache / "features.tar").read_bytes()).hexdigest()
    manifest = _manifest(samples=2, atoms=5, source_sha256=source_sha, features_sha256=features_sha)
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    loaded = list(iter_cached_shard(source, cache, structure_field="atoms", checkpoint_sha256=CKPT))
    keys = [key for key, _, _ in loaded]
    evidence = [
        CrystalEvidence.from_cache_manifest(
            manifest, sample_key=key, atoms=len(sample["record"]["atoms"]["elements"])
        )
        for key, sample, _ in loaded
    ]
    check = validate_cached_crystals(
        [features for _, _, features in loaded], evidence, sample_keys=keys
    )
    assert keys == ["0", "1"]
    assert check.lengths.tolist() == [2, 3]
    record = check.provenance[1]
    assert record is not None
    assert record["orbv3_features"] == "cached_verified"
    assert record["orbv3_source_sha256"] == source_sha
    assert record["orbv3_features_sha256"] == features_sha
    assert record["orbv3_checkpoint_sha256"] == CKPT
    assert (record["sample_key"], record["atoms"]) == ("1", "3")


def test_online_orbv3_runs_are_labeled_and_opt_in():
    rows = [_atoms(2, 27)]
    _refuses(
        MissingEvidenceError, validate_cached_crystals, rows, [_online("s0", 2)], sample_keys=["s0"]
    )
    online = validate_cached_crystals(
        rows, [_online("s0", 2)], sample_keys=["s0"], allow_online=True
    )
    cached = validate_cached_crystals(rows, [_cached("s0", 2)], sample_keys=["s0"])
    online_record, cached_record = online.provenance[0], cached.provenance[0]
    assert online_record is not None and cached_record is not None
    assert dict(online_record) == {
        "orbv3_features": "online_orbv3",
        "orbv3_model": "orb_v3_direct_20_omat",
        "orbv3_checkpoint_sha256": CKPT,
        "sample_key": "s0",
        "atoms": "2",
    }
    assert cached_record["orbv3_features"] == "cached_verified"
    assert torch.equal(online.lengths, cached.lengths)


@pytest.mark.parametrize(
    "error, changes",
    [
        (MalformedInputError, {"kind": "cached"}),
        (MalformedInputError, {"sample_key": ""}),
        (MalformedInputError, {"sample_key": " s0"}),
        (MalformedInputError, {"atoms": 0}),
        (MalformedInputError, {"atoms": 2.0}),
        (MissingEvidenceError, {"checkpoint_sha256": CKPT.upper()}),
        (MissingEvidenceError, {"checkpoint_sha256": CKPT[:-1]}),
        (MissingEvidenceError, {"model": "orb_v2"}),
        (MissingEvidenceError, {"cache_format": None}),
        (MissingEvidenceError, {"cache_format": "alm-orbv3-node-features-v0"}),
        (MissingEvidenceError, {"source_sha256": None}),
        (MissingEvidenceError, {"features_sha256": "f" * 63}),
    ],
)
def test_cached_evidence_refusals(error, changes):
    fields = {
        "kind": "cached_verified",
        "sample_key": "s0",
        "atoms": 2,
        "checkpoint_sha256": CKPT,
        "cache_format": "alm-orbv3-node-features-v1",
        "source_sha256": SOURCE_SHA,
        "features_sha256": FEATURES_SHA,
        **changes,
    }
    _refuses(error, CrystalEvidence, **fields)


def test_online_evidence_cannot_carry_cache_fields():
    for name in ("cache_format", "source_sha256", "features_sha256"):
        _refuses(
            MalformedInputError,
            CrystalEvidence,
            kind="online_orbv3",
            sample_key="s0",
            atoms=2,
            checkpoint_sha256=CKPT,
            **{name: SOURCE_SHA},
        )
    _refuses(
        MissingEvidenceError,
        CrystalEvidence,
        kind="online_orbv3",
        sample_key="s0",
        atoms=2,
        checkpoint_sha256="",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"format": "alm-orbv3-node-features-v0"},
        {"complete": False},
        {"complete": "true"},
        {"feature_width": 128},
        {"feature_dtype": "float16"},
        {"model": "orb_v2"},
        {"checkpoint_sha256": None},
        {"source_sha256": 7},
    ],
)
def test_incomplete_or_foreign_manifests_are_refused(changes):
    _refuses(
        MissingEvidenceError,
        CrystalEvidence.from_cache_manifest,
        _manifest(**changes),
        sample_key="s0",
        atoms=2,
    )


def test_manifests_without_digests_or_not_mappings_are_refused():
    manifest = _manifest()
    del manifest["features_sha256"]
    _refuses(
        MissingEvidenceError,
        CrystalEvidence.from_cache_manifest,
        manifest,
        sample_key="s0",
        atoms=2,
    )
    _refuses(
        MissingEvidenceError,
        CrystalEvidence.from_cache_manifest,
        list(_manifest().items()),
        sample_key="s0",
        atoms=2,
    )


def test_cache_misalignment_is_refused():
    first, second = _atoms(3, 28), _atoms(5, 29)
    keys = ["s0", "s1"]
    aligned = [_cached("s0", 3), _cached("s1", 5)]
    assert validate_cached_crystals(
        [first, second], aligned, sample_keys=keys
    ).lengths.tolist() == [
        3,
        5,
    ]
    # Evidence shifted by one row: each row would carry another sample's features.
    shifted = [_cached("s1", 5), _cached("s0", 3)]
    _refuses(
        CacheAlignmentError, validate_cached_crystals, [first, second], shifted, sample_keys=keys
    )
    # Features shifted against aligned evidence: the atom counts disagree.
    _refuses(
        CacheAlignmentError, validate_cached_crystals, [second, first], aligned, sample_keys=keys
    )
    _refuses(
        CacheAlignmentError, validate_cached_crystals, [first, None], aligned, sample_keys=keys
    )
    _refuses(
        CacheAlignmentError,
        validate_cached_crystals,
        [first, torch.empty(0, 256)],
        aligned,
        sample_keys=keys,
    )
    _refuses(
        CacheAlignmentError,
        validate_cached_crystals,
        [first, second],
        aligned[:1],
        sample_keys=keys,
    )
    _refuses(CacheAlignmentError, validate_cached_crystals, [first], aligned[:1], sample_keys=keys)


def test_present_rows_need_evidence():
    rows = [_atoms(3, 30)]
    _refuses(MissingEvidenceError, validate_cached_crystals, rows, [None], sample_keys=["s0"])
    as_mapping = [_cached("s0", 3).provenance()]
    _refuses(MalformedInputError, validate_cached_crystals, rows, as_mapping, sample_keys=["s0"])


def test_atom_cap_is_inclusive_and_never_truncates():
    at_cap = validate_cached_crystals([_atoms(1792, 31)], [_cached("s0", 1792)], sample_keys=["s0"])
    assert at_cap.lengths.tolist() == [1792]
    # PR #21 truncates this row to 1,792 atoms; here it is refused.
    message = _refuses(
        LengthOverflowError,
        validate_cached_crystals,
        [_atoms(1793, 31)],
        [_cached("s0", 1793)],
        sample_keys=["s0"],
    )
    assert "1793" in message
    small = validate_cached_crystals(
        [_atoms(4, 32)], [_cached("s0", 4)], sample_keys=["s0"], max_atoms=4
    )
    assert small.max_atoms == 4
    _refuses(
        LengthOverflowError,
        validate_cached_crystals,
        [_atoms(5, 32)],
        [_cached("s0", 5)],
        sample_keys=["s0"],
        max_atoms=4,
    )


def test_merged_cap_counts_text_and_atoms():
    rows = [_atoms(1792, 33), None]
    evidence = [_cached("s0", 1792), None]
    keys = ["s0", "s1"]
    check = validate_cached_crystals(
        rows, evidence, sample_keys=keys, max_merged_length=2048, text_lengths=[256, 2048]
    )
    assert check.max_merged_length == 2048
    _refuses(
        LengthOverflowError,
        validate_cached_crystals,
        rows,
        evidence,
        sample_keys=keys,
        max_merged_length=2048,
        text_lengths=[257, 0],
    )
    for kwargs in [
        {"max_merged_length": 2048},
        {"max_merged_length": 2048, "text_lengths": [256]},
        {"max_merged_length": 2048, "text_lengths": [256, -1]},
        {"max_merged_length": 2048, "text_lengths": [256.0, 0]},
        {"text_lengths": [256, 0]},
        {"max_merged_length": 0, "text_lengths": [0, 0]},
    ]:
        _refuses(
            MalformedInputError,
            validate_cached_crystals,
            rows,
            evidence,
            sample_keys=keys,
            **kwargs,
        )


def test_malformed_crystal_rows_are_refused():
    evidence = [_cached("s0", 3), _cached("s1", 3)]
    keys = ["s0", "s1"]
    good = _atoms(3, 34)
    cases = [
        (MalformedInputError, [good, good[:, :128]]),
        (MalformedInputError, [good, good[0]]),
        (MalformedInputError, [good, good.to(torch.int32)]),
        (MalformedInputError, [good, good.tolist()]),
        (MixedPlacementError, [good, good.double()]),
        (MixedPlacementError, [good, torch.zeros(3, 256, device=META)]),
    ]
    for error, rows in cases:
        _refuses(error, validate_cached_crystals, rows, evidence, sample_keys=keys)
    for value in (float("nan"), float("inf")):
        broken = good.clone()
        broken[2, 17] = value
        _refuses(
            NonFiniteInputError,
            validate_cached_crystals,
            [good, broken],
            evidence,
            sample_keys=keys,
        )
    one = evidence[:1]
    _refuses(MalformedInputError, validate_cached_crystals, [], [], sample_keys=[])
    _refuses(MalformedInputError, validate_cached_crystals, [good], one, sample_keys="s0")
    _refuses(MalformedInputError, validate_cached_crystals, [good], one[0], sample_keys=["s0"])
    _refuses(MalformedInputError, validate_cached_crystals, [good], one, sample_keys=[0])
    _refuses(
        MalformedInputError,
        validate_cached_crystals,
        [good],
        one,
        sample_keys=["s0"],
        allow_online=1,
    )
    _refuses(
        MalformedInputError, validate_cached_crystals, [good], one, sample_keys=["s0"], max_atoms=0
    )


def test_crystal_padding_matches_pr21_lengths_and_is_strict():
    from src.encoders.orb import cached_orb_lengths

    features = torch.randn(3, 4, 256, generator=_gen(35))
    pad = torch.arange(4)[None, :] >= torch.tensor([4, 2, 0])[:, None]
    features[1, 3] = float("nan")  # padding rows are never read
    lengths = check_crystal_padding(features, pad)
    assert lengths.tolist() == [4, 2, 0]
    assert torch.equal(lengths, cached_orb_lengths(features, pad))
    holed = pad.clone()
    holed[0, 1] = True
    with pytest.raises(ValueError, match="right-aligned"):
        cached_orb_lengths(features, holed)  # PR #21 refuses the hole as well
    _refuses(MaskError, check_crystal_padding, features, holed)
    _refuses(MaskError, check_crystal_padding, features, pad.long())
    _refuses(MaskError, check_crystal_padding, features, pad[:, :3])
    _refuses(MixedPlacementError, check_crystal_padding, features, pad.to(META))
    _refuses(MalformedInputError, check_crystal_padding, features[..., :255], pad)
    _refuses(MalformedInputError, check_crystal_padding, features[0], pad)
    _refuses(
        MalformedInputError, check_crystal_padding, torch.zeros(3, 4, 256, dtype=torch.int64), pad
    )
    _refuses(LengthOverflowError, check_crystal_padding, features, pad, max_atoms=3)
    _refuses(MalformedInputError, check_crystal_padding, features, pad, max_atoms=0)
    broken = features.clone()
    broken[0, 0, 0] = float("inf")
    _refuses(NonFiniteInputError, check_crystal_padding, broken, pad)


# ------------------------------------------------------------------ DNA

NT_METADATA = {
    "encoder": "dna",
    "projector": "dna",
    "dna_model": "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
    "dna_is_evo2": "false",
    "width": "2560",
}


def _span(
    role: str,
    ids: list[list[int]],
    mask: list[list[int]] | None = None,
    present: list[bool] | None = None,
    **metadata: str,
) -> DnaSpanInput:
    return DnaSpanInput(
        role=role,
        input_ids=torch.tensor(ids),
        attention_mask=None if mask is None else torch.tensor(mask),
        present=None if present is None else torch.tensor(present),
        metadata=metadata,
    )


def _role(check: DnaCheck, role: str) -> DnaSpanCheck:
    span = check.span(role)
    assert span is not None
    return span


def test_a_single_reference_span():
    span = _span(
        "dna_reference",
        [[5, 6, 7, 1], [8, 9, 1, 1]],
        [[1, 1, 1, 0], [1, 1, 0, 0]],
        locus="chr1:100-104",
    )
    check = validate_dna_spans([span], vocab_size=10)
    assert check.roles == ("dna_reference",)
    assert check.span("dna_variant") is None
    reference = _role(check, "dna_reference")
    assert reference.valid.tolist() == [True, True]
    assert reference.lengths.dtype == torch.int64
    assert reference.lengths.tolist() == [3, 2]
    assert reference.tokens == 4
    assert dict(reference.metadata) == {
        "role": "dna_reference",
        "locus": "chr1:100-104",
        **NT_METADATA,
    }
    with pytest.raises(TypeError):
        reference.metadata["locus"] = "chr2:1-2"  # type: ignore[index]
    unmasked = validate_dna_spans([_span("dna_reference", [[5, 6, 7]])], vocab_size=10)
    assert _role(unmasked, "dna_reference").lengths.tolist() == [3]


def test_paired_spans_keep_order_validity_and_metadata_per_role():
    reference = _span(
        "dna_reference",
        [[4, 4, 4], [7, 1, 1], [2, 3, 1]],
        [[1, 1, 1], [1, 0, 0], [1, 1, 0]],
        allele="ref",
    )
    variant = _span(
        "dna_variant",
        [[1, 2, 0, 0], [3, 3, 0, 0], [3, 4, 5, 6]],
        [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]],
        present=[True, False, True],
        allele="alt",
    )
    check = validate_dna_spans([reference, variant], vocab_size=10)
    assert check.roles == ("dna_reference", "dna_variant")
    ref, var = _role(check, "dna_reference"), _role(check, "dna_variant")
    assert ref.valid.tolist() == [True, True, True]
    assert ref.lengths.tolist() == [3, 1, 2]
    assert var.valid.tolist() == [True, False, True]
    assert var.lengths.tolist() == [2, 0, 4]  # an absent span counts no token
    assert (ref.tokens, var.tokens) == (3, 4)
    assert dict(ref.metadata) == {"role": "dna_reference", "allele": "ref", **NT_METADATA}
    assert dict(var.metadata) == {"role": "dna_variant", "allele": "alt", **NT_METADATA}


def test_a_variant_needs_its_reference_in_every_sample():
    ids = [[1, 2], [3, 4]]
    reference_only = validate_dna_spans(
        [_span("dna_reference", ids), _span("dna_variant", ids, present=[True, False])],
        vocab_size=10,
    )
    assert _role(reference_only, "dna_variant").valid.tolist() == [True, False]
    both_absent = validate_dna_spans(
        [
            _span("dna_reference", ids, present=[True, False]),
            _span("dna_variant", ids, present=[True, False]),
        ],
        vocab_size=10,
    )
    assert _role(both_absent, "dna_reference").lengths.tolist() == [2, 0]
    orphan = [_span("dna_reference", ids, present=[True, False]), _span("dna_variant", ids)]
    assert "sample 1" in _refuses(SpanRoleError, validate_dna_spans, orphan, vocab_size=10)


def test_dna_role_refusals():
    ids = [[1, 2]]
    reference, variant = _span("dna_reference", ids), _span("dna_variant", ids)
    for spans in (
        [variant, reference],
        [variant],
        [reference, reference],
        [reference, _span("dna_alt", ids)],
    ):
        _refuses(SpanRoleError, validate_dna_spans, spans, vocab_size=10)
    _refuses(SpanRoleError, validate_dna_spans([reference], vocab_size=10).span, "dna")
    _refuses(MalformedInputError, validate_dna_spans, [], vocab_size=10)
    _refuses(MalformedInputError, validate_dna_spans, [{"role": "dna_reference"}], vocab_size=10)
    _refuses(MalformedInputError, validate_dna_spans, reference, vocab_size=10)


def test_dna_configuration_and_id_refusals():
    reference = _span("dna_reference", [[1, 2, 3], [4, 5, 0]], [[1, 1, 1], [1, 1, 0]])
    _refuses(MalformedInputError, validate_dna_spans, [reference], vocab_size=10, dna_is_evo2=True)
    _refuses(MalformedInputError, validate_dna_spans, [reference], vocab_size=10, dna_is_evo2=0)
    _refuses(WidthChangeError, validate_dna_spans, [reference], vocab_size=10, width=2048)
    _refuses(MalformedInputError, validate_dna_spans, [reference], vocab_size=10, width="2560")
    _refuses(MalformedInputError, validate_dna_spans, [reference], vocab_size=0)
    for ids in (
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[True, False]]),
        torch.tensor([1, 2]),
        torch.tensor([[[1, 2]]]),  # [B, 1, T], which PR #21 squeezes
        torch.zeros(1, 0, dtype=torch.int64),
        torch.zeros(0, 3, dtype=torch.int64),
    ):
        _refuses(
            MalformedInputError,
            validate_dna_spans,
            [DnaSpanInput("dna_reference", ids)],
            vocab_size=10,
        )
    three = DnaSpanInput("dna_variant", torch.tensor([[1, 2], [3, 4], [5, 6]]))
    _refuses(MalformedInputError, validate_dna_spans, [reference, three], vocab_size=10)
    elsewhere = DnaSpanInput("dna_variant", torch.zeros(2, 2, dtype=torch.int64, device=META))
    _refuses(MixedPlacementError, validate_dna_spans, [reference, elsewhere], vocab_size=10)


def test_dna_ids_must_lie_in_the_vocabulary():
    for bad in (10, -1):
        ids = torch.tensor([[1, 2, bad], [4, 5, 6]])
        _refuses(
            MalformedInputError,
            validate_dna_spans,
            [DnaSpanInput("dna_reference", ids)],
            vocab_size=10,
        )
        # Padding of a present span is embedded too, so a leaked text pad ID is refused.
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        _refuses(
            MalformedInputError,
            validate_dna_spans,
            [DnaSpanInput("dna_reference", ids, attention_mask=mask)],
            vocab_size=10,
        )
        # An absent span is never encoded.
        absent = DnaSpanInput("dna_reference", ids, present=torch.tensor([False, True]))
        check = validate_dna_spans([absent], vocab_size=10)
        assert _role(check, "dna_reference").valid.tolist() == [False, True]
    edges = validate_dna_spans(
        [DnaSpanInput("dna_reference", torch.tensor([[0, 9]]))], vocab_size=10
    )
    assert _role(edges, "dna_reference").lengths.tolist() == [2]


def test_dna_mask_and_presence_refusals():
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    for mask, error in [
        (torch.tensor([[1, 0, 1], [1, 1, 1]]), MaskError),  # a hole in right padding
        (torch.tensor([[1, 1, 2], [1, 1, 1]]), MaskError),
        (torch.ones(2, 2, dtype=torch.int64), MaskError),
        ([[1, 1, 1], [1, 1, 1]], MaskError),
        (torch.ones(2, 3, device=META), MixedPlacementError),
    ]:
        span = DnaSpanInput("dna_reference", ids, attention_mask=mask)  # type: ignore[arg-type]
        _refuses(error, validate_dna_spans, [span], vocab_size=10)
    for present, error in [
        (torch.tensor([1, 1]), MaskError),
        (torch.tensor([True]), MaskError),
        ([True, True], MaskError),
        (torch.ones(2, dtype=torch.bool, device=META), MixedPlacementError),
    ]:
        span = DnaSpanInput("dna_reference", ids, present=present)  # type: ignore[arg-type]
        _refuses(error, validate_dna_spans, [span], vocab_size=10)
    silent = torch.tensor([[1, 1, 1], [0, 0, 0]])
    empty = DnaSpanInput("dna_reference", ids, attention_mask=silent)
    _refuses(MissingEvidenceError, validate_dna_spans, [empty], vocab_size=10)
    absent = DnaSpanInput(
        "dna_reference", ids, attention_mask=silent, present=torch.tensor([True, False])
    )
    check = validate_dna_spans([absent], vocab_size=10)
    assert _role(check, "dna_reference").lengths.tolist() == [3, 0]


def test_dna_metadata_cannot_override_computed_keys():
    ids = torch.tensor([[1, 2]])
    for key in ("role", "encoder", "projector", "dna_model", "dna_is_evo2", "width"):
        span = DnaSpanInput("dna_reference", ids, metadata={key: "x"})
        _refuses(MalformedInputError, validate_dna_spans, [span], vocab_size=10)
    wrong = DnaSpanInput("dna_reference", ids, metadata={"locus": 7})  # type: ignore[dict-item]
    _refuses(MalformedInputError, validate_dna_spans, [wrong], vocab_size=10)


# -------------------------------------------------------------- imports


def test_importing_the_validators_loads_no_encoder_or_transformers():
    code = (
        "import sys; import src.frontend.validation; "
        "bad = [m for m in ('transformers', 'src.model', 'src.encoders', 'src.encoders.orb', "
        "'src.encoders.time_series', 'src.data.alm_cached_shard', 'src.backends.u2_adapter', "
        "'src.backends.nemotron_adapter', 'src.backends.u2_native') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
