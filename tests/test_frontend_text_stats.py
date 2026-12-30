"""Tests for ``src.frontend.text_stats``: ``match_text_*`` statistics per backend.

Expected values never come from the module under test. The oracles are hand
computations on tiny tables, a separate pure-Python loop, the protected
``ModalityProjector`` normalization, the read-only ``ModelConfig`` and
constructor defaults, and the Nemotron fixture's own token table.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from src.backends.execution import BackendIdentity
from src.frontend import text_stats as ts

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
REL = 1e-12  # float64 statistics against float64 oracles; only summation order differs

# Hand table: ordinary rows 0..2, a zero padding row 3 (as nn.Embedding's
# padding_idx initializes it) and a large reserved row 4.
HAND_TABLE = [[3.0, 4.0], [0.0, 2.0], [6.0, 8.0], [0.0, 0.0], [100.0, -100.0]]
PAD_ID, RESERVED_ID = 3, 4
# Norms 5, 2, 10. Row means 3.5, 1, 7; unbiased row stds sqrt(.5), sqrt(2), sqrt(2).
HAND = {
    "norm_mean": 17.0 / 3.0,
    "norm_std": 7.0 / math.sqrt(3.0),  # var = (129 - 3 * (17/3)^2) / 2 = 49/3
    "elem_mean": 23.0 / 6.0,
    "elem_std": 5.0 * math.sqrt(2.0) / 6.0,
}
# Linear interpolation over sorted norms [2, 5, 10] at position 2p.
HAND_QUANTILES = {
    0.0: 2.0,
    0.01: 2.06,
    0.05: 2.3,
    0.25: 3.5,
    0.5: 5.0,
    0.75: 7.5,
    0.95: 9.5,
    0.99: 9.9,
    1.0: 10.0,
}


def _key(**changes: Any) -> ts.TextStatsKey:
    fields = {
        "backend": "u2_native",
        "checkpoint": "model-a@rev-1",
        "template": "template-a",
        "scale": 1.0,
        "dtype": "float32",
    }
    fields.update(changes)
    return ts.TextStatsKey(**fields)


class Recorder:
    """An embedding function over a fixed table that records every requested ID."""

    def __init__(self, table: torch.Tensor) -> None:
        self.table = table
        self.seen: list[int] = []
        self.calls = 0

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        assert ids.dtype == torch.long and ids.ndim == 1
        self.calls += 1
        self.seen.extend(int(i) for i in ids)
        return self.table[ids]


def _hand_table(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(HAND_TABLE, dtype=dtype)


def _random_table(seed: int, rows: int = 41, width: int = 6) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 0.02 * torch.randn(rows, width, generator=generator)


def _naive(table: torch.Tensor, excluded: set[int]) -> dict[str, Any]:
    """Pure-Python oracle: per-row loops in Python floats (float64)."""
    rows = table.to(torch.float64).tolist()
    norms, means, stds = [], [], []
    for index, row in enumerate(rows):
        if index in excluded:
            continue
        width = len(row)
        norms.append(math.sqrt(sum(x * x for x in row)))
        mean = sum(row) / width
        means.append(mean)
        stds.append(math.sqrt(sum((x - mean) ** 2 for x in row) / (width - 1)))
    count = len(norms)
    norm_mean = sum(norms) / count
    ordered = sorted(norms)
    quantiles = {}
    for prob in ts.QUANTILE_PROBS:
        position = (count - 1) * prob
        low = math.floor(position)
        high = min(low + 1, count - 1)
        quantiles[prob] = ordered[low] + (position - low) * (ordered[high] - ordered[low])
    return {
        "count": count,
        "norm_mean": norm_mean,
        "norm_std": math.sqrt(sum((n - norm_mean) ** 2 for n in norms) / (count - 1)),
        "elem_mean": sum(means) / count,
        "elem_std": sum(stds) / count,
        "quantiles": quantiles,
    }


def _assert_matches(stats: ts.TextEmbeddingStats, expected: dict[str, Any]) -> None:
    for name in ("norm_mean", "norm_std", "elem_mean", "elem_std"):
        assert math.isclose(getattr(stats, name), expected[name], rel_tol=REL, abs_tol=1e-15), name
    for prob, value in expected["quantiles"].items():
        assert math.isclose(stats.norms.quantile(prob), value, rel_tol=REL, abs_tol=1e-15), prob
    assert stats.norms.mean == stats.norm_mean and stats.norms.std == stats.norm_std


# ----------------------------------------------------------------- statistics


def test_hand_table_statistics_exclude_padding_and_reserved_rows():
    embed = Recorder(_hand_table())
    stats = ts.compute_text_stats(
        embed, key=_key(), vocab_size=5, reserved_ids=[RESERVED_ID], padding_ids=[PAD_ID]
    )
    _assert_matches(stats, {**HAND, "quantiles": HAND_QUANTILES})
    assert sorted(embed.seen) == [0, 1, 2]
    assert (stats.vocab_size, stats.width, stats.ordinary_count) == (5, 2, 3)
    assert (stats.reserved_count, stats.padding_count) == (1, 1)
    assert stats.norms.count == 3 and stats.label == ts.CALIBRATION_LABEL
    assert stats.native_norm_range() == (2.0, 10.0)


@pytest.mark.parametrize(
    "pad_row, reserved_row",
    [
        ([float("nan"), 1.0], [float("inf"), 0.0]),
        ([1e30, -1e30], [7.0, 7.0]),
        ([0.5, 0.25], [0.0, 0.0]),
    ],
)
def test_changing_padding_and_reserved_rows_has_no_effect(pad_row, reserved_row):
    baseline = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    table = _hand_table()
    table[PAD_ID] = torch.tensor(pad_row)
    table[RESERVED_ID] = torch.tensor(reserved_row)
    embed = Recorder(table)
    changed = ts.compute_text_stats(
        embed, key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    assert changed == baseline
    assert PAD_ID not in embed.seen and RESERVED_ID not in embed.seen


def test_including_a_zero_padding_row_is_refused_as_degenerate():
    # Without the padding exclusion the zero row would enter the statistics.
    with pytest.raises(ts.DegenerateFeatureError, match="row 3 is all zero"):
        ts.compute_text_stats(
            Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[]
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("chunk_rows", [1, 4, 4096])
def test_statistics_match_a_naive_loop(dtype, chunk_rows):
    table = _random_table(seed=11).to(dtype)
    reserved, padding = {0, 7, 40}, {38, 39}
    stats = ts.compute_text_stats(
        Recorder(table),
        key=_key(dtype=ts._dtype_name(dtype)),
        vocab_size=41,
        reserved_ids=reserved,
        padding_ids=padding,
        chunk_rows=chunk_rows,
    )
    expected = _naive(table, reserved | padding)
    _assert_matches(stats, expected)
    assert stats.ordinary_count == expected["count"] == 36


def test_chunking_is_bit_identical():
    table = _random_table(seed=3)
    results = [
        ts.compute_text_stats(
            Recorder(table),
            key=_key(),
            vocab_size=41,
            reserved_ids=[1, 2],
            padding_ids=[40],
            chunk_rows=chunk,
        )
        for chunk in (1, 3, 7, 4096)
    ]
    assert all(result == results[0] for result in results[1:])


@pytest.mark.parametrize("scale", [2.0, 0.5])
def test_the_injection_scale_multiplies_every_statistic(scale):
    # Power-of-two scales are exact in binary floating point, so the factor is exact.
    table = _random_table(seed=5)
    one = ts.compute_text_stats(
        Recorder(table), key=_key(), vocab_size=41, reserved_ids=[0], padding_ids=[]
    )
    scaled = ts.compute_text_stats(
        Recorder(table), key=_key(scale=scale), vocab_size=41, reserved_ids=[0], padding_ids=[]
    )
    for name in ("norm_mean", "norm_std", "elem_mean", "elem_std"):
        assert getattr(scaled, name) == scale * getattr(one, name)
    assert [v for _, v in scaled.norms.quantiles] == [scale * v for _, v in one.norms.quantiles]


def _projector(width: int, mode: str, kwargs: dict[str, float]):
    from src.modules.projector import ModalityProjector

    return ModalityProjector(width, width, norm_mode=mode, **kwargs).to(torch.float64)


def _ordinary(table: torch.Tensor, excluded: set[int]) -> torch.Tensor:
    keep = [i for i in range(table.shape[0]) if i not in excluded]
    return table.to(torch.float64)[keep]


def test_resolved_stats_make_match_text_stats_the_identity_on_text_rows():
    # The projector itself is the oracle: with the resolved mean and unbiased std,
    # match_text_stats maps a batch holding every ordinary row onto itself.
    table = _random_table(seed=7, rows=64, width=8)
    excluded = {0, 1, 63}
    stats = ts.compute_text_stats(
        Recorder(table), key=_key(), vocab_size=64, reserved_ids=[0, 1], padding_ids=[63]
    )
    rows = _ordinary(table, excluded)[None]
    projector = _projector(8, "match_text_stats", stats.projector_kwargs())
    with torch.no_grad():
        out = projector._apply_normalization(rows)
    torch.testing.assert_close(out, rows, rtol=1e-12, atol=1e-15)
    # Control: the population std (correction 0) breaks the identity.
    biased = dict(stats.projector_kwargs())
    biased["text_norm_std"] = float(rows[0].norm(dim=1).std(correction=0))
    with torch.no_grad():
        off = _projector(8, "match_text_stats", biased)._apply_normalization(rows)
    assert not torch.allclose(off, rows, rtol=1e-6, atol=0.0)


def test_resolved_elem_stats_minimize_the_match_text_elemstats_error():
    table = _random_table(seed=9, rows=50, width=8)
    stats = ts.compute_text_stats(
        Recorder(table), key=_key(), vocab_size=50, reserved_ids=[3], padding_ids=[]
    )
    rows = _ordinary(table, {3})[None]
    wide = stats.projector_kwargs(norm_clip=(1e-9, 1e9))

    def error(elem_mean: float, elem_std: float) -> float:
        kwargs = {**wide, "text_elem_mean": elem_mean, "text_elem_std": elem_std}
        with torch.no_grad():
            out = _projector(8, "match_text_elemstats", kwargs)._apply_normalization(rows)
        return float(((out - rows) ** 2).sum())

    best = error(stats.elem_mean, stats.elem_std)
    step = 0.01 * stats.elem_std
    for d_mean, d_std in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
        assert error(stats.elem_mean + d_mean, stats.elem_std + d_std) > best


# ----------------------------------------------------------------- legacy values


def test_legacy_values_are_the_config_and_constructor_defaults():
    from src.config import ModelConfig
    from src.modules.projector import ModalityProjector

    config = {f.name: f.default for f in dataclasses.fields(ModelConfig)}
    signature = inspect.signature(ModalityProjector.__init__).parameters
    legacy = ts.LEGACY_AR_TEXT_STATS
    assert legacy.label == ts.LEGACY_LABEL
    for name, value in legacy.projector_kwargs().items():
        assert config[f"projector_{name}"] == value, name
        assert signature[name].default == value, name
    assert (legacy.norm_mean, legacy.norm_std, legacy.elem_mean, legacy.elem_std) == (
        0.25,
        0.05,
        0.0,
        0.006,
    )


def test_projector_kwargs_name_the_constructor_parameters():
    from src.modules.projector import ModalityProjector

    stats = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    params = set(inspect.signature(ModalityProjector.__init__).parameters)
    kwargs = stats.projector_kwargs()
    assert set(kwargs) <= params and len(kwargs) == 6
    assert (kwargs["norm_clip_min"], kwargs["norm_clip_max"]) == (2.0, 10.0)
    assert kwargs["text_norm_mean"] == stats.norm_mean
    assert stats.projector_kwargs(norm_clip=(1.0, 20.0))["norm_clip_max"] == 20.0


@pytest.mark.parametrize("clip", [(0.0, 20.0), (-1.0, 20.0), (6.0, 20.0), (1.0, 5.0), (7.0, 6.0)])
def test_clip_bounds_that_cannot_hold_the_norm_mean_are_refused(clip):
    stats = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    with pytest.raises(ts.TextStatsClipError):
        stats.projector_kwargs(norm_clip=clip)


@pytest.mark.parametrize("clip", [(float("nan"), 20.0), (1.0, float("inf")), (True, 20.0)])
def test_non_numeric_clip_bounds_are_refused(clip):
    stats = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    with pytest.raises(ts.TextStatsError):
        stats.projector_kwargs(norm_clip=clip)


# ----------------------------------------------------------------- cache


def test_a_cache_hit_returns_the_entry_without_embedding_again():
    cache = ts.TextStatsCache()
    embed = Recorder(_hand_table())
    first = cache.resolve(_key(), embed, vocab_size=5, reserved_ids=[4], padding_ids=[3])
    calls = embed.calls
    again = cache.resolve(_key(), embed, vocab_size=5, reserved_ids=[4], padding_ids=[3])
    assert again is first and embed.calls == calls
    assert _key() in cache and len(cache) == 1 and cache.get(_key()) is first


def test_distinct_keys_never_share_an_entry():
    cache = ts.TextStatsCache()
    variants = {
        "base": (_key(), _random_table(1)),
        "backend": (_key(backend="nemotron_diffusion"), _random_table(2)),
        "checkpoint": (_key(checkpoint="model-a@rev-2"), _random_table(3)),
        "template": (_key(template="template-b"), _random_table(4)),
        "scale": (_key(scale=2.0), _random_table(1)),
        "dtype": (_key(dtype="bfloat16"), _random_table(1).to(torch.bfloat16)),
    }
    resolved = {}
    for name, (key, table) in variants.items():
        resolved[name] = cache.resolve(
            key, Recorder(table), vocab_size=41, reserved_ids=[0], padding_ids=[40]
        )
    assert len(cache) == len(variants) == len(set(cache.keys()))
    for name, (key, table) in variants.items():
        entry = cache.get(key)
        assert entry is resolved[name] and entry.key == key
        expected = _naive(table.to(torch.float64) * key.scale, {0, 40})
        _assert_matches(entry, expected)
    # Same table, different scale or dtype: different values, not a shared entry.
    assert resolved["scale"].norm_mean == 2.0 * resolved["base"].norm_mean
    assert resolved["dtype"].norm_mean != resolved["base"].norm_mean


def test_recomputing_a_backend_after_another_returns_its_exact_values():
    table_a, table_b = _random_table(21), _random_table(22, rows=41, width=6) * 3.0
    key_a, key_b = _key(), _key(backend="nemotron_diffusion", checkpoint="model-b@rev-9")
    args = {"vocab_size": 41, "reserved_ids": [0, 5], "padding_ids": [40]}
    fresh_a = ts.compute_text_stats(Recorder(table_a), key=key_a, **args)
    cache = ts.TextStatsCache()
    cached_a = cache.resolve(key_a, Recorder(table_a), **args)
    cached_b = cache.resolve(key_b, Recorder(table_b), **args)
    assert cache.resolve(key_a, Recorder(table_a), **args) is cached_a
    assert cached_a == fresh_a and cached_b != cached_a
    cache.clear()
    assert len(cache) == 0
    cache.resolve(key_b, Recorder(table_b), **args)
    assert cache.resolve(key_a, Recorder(table_a), **args) == fresh_a
    ts.compute_text_stats(Recorder(table_b), key=key_b, **args)
    assert ts.compute_text_stats(Recorder(table_a), key=key_a, **args) == fresh_a


@pytest.mark.parametrize(
    "changes",
    [
        {"reserved_ids": [4, 2]},
        {"padding_ids": []},
        {"reserved_ids": [], "padding_ids": [3, 4]},  # same union, different roles
        {"vocab_size": 6},
    ],
)
def test_reusing_a_key_with_another_exclusion_set_is_refused(changes):
    cache = ts.TextStatsCache()
    table = torch.cat([_hand_table(), torch.tensor([[1.0, 3.0]])])
    args = {"vocab_size": 5, "reserved_ids": [4], "padding_ids": [3]}
    cache.resolve(_key(), Recorder(table), **args)
    with pytest.raises(ts.TextStatsKeyConflictError):
        cache.resolve(_key(), Recorder(table), **{**args, **changes})


# ----------------------------------------------------------------- keys and scales


@pytest.mark.parametrize(
    "changes",
    [
        {"backend": ""},
        {"backend": " u2_native"},
        {"checkpoint": 3},
        {"template": ""},
        {"scale": 0.0},
        {"scale": -1.0},
        {"scale": float("nan")},
        {"scale": float("inf")},
        {"scale": True},
        {"scale": "1.0"},
        {"dtype": "int64"},
        {"dtype": "bool"},
        {"dtype": "not_a_dtype"},
        {"dtype": "float32 "},
    ],
)
def test_malformed_keys_are_refused(changes):
    with pytest.raises(ts.TextStatsError):
        _key(**changes)


def test_keys_compare_by_value_and_normalize_scale_and_dtype():
    assert _key(scale=1) == _key(scale=1.0) and hash(_key(scale=1)) == hash(_key())
    assert isinstance(_key(scale=1).scale, float)
    assert _key(dtype="float") == _key(dtype="float32") and _key(dtype="float").dtype == "float32"
    assert _key(dtype="half").dtype == "float16"
    assert _key(dtype="bfloat16").torch_dtype is torch.bfloat16


def test_every_registered_backend_has_a_recorded_scale_and_others_have_none():
    from src.decoders.task_routes import BACKEND_REGISTRY_NAMES

    assert set(ts.INJECTION_SCALES) == set(BACKEND_REGISTRY_NAMES.values())
    for backend in BACKEND_REGISTRY_NAMES.values():
        assert ts.injection_scale(backend) == 1.0  # neither backend scales its rows
    with pytest.raises(ts.TextStatsError, match="no recorded injection scale"):
        ts.injection_scale("olmo")


# ----------------------------------------------------------------- refusals


def test_non_finite_ordinary_rows_are_refused():
    table = _hand_table()
    table[1, 0] = float("nan")
    with pytest.raises(ts.NonFiniteFeatureError, match="row 1"):
        ts.compute_text_stats(
            Recorder(table), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
        )
    table[1, 0] = float("-inf")
    with pytest.raises(ts.NonFiniteFeatureError, match="row 1"):
        ts.compute_text_stats(
            Recorder(table), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
        )


def test_constant_and_collapsed_ordinary_rows_are_refused():
    table = _hand_table()
    table[2] = torch.tensor([0.7, 0.7])
    with pytest.raises(ts.DegenerateFeatureError, match="row 2 is constant"):
        ts.compute_text_stats(
            Recorder(table), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
        )
    same = torch.tensor([[1.0, 2.0]] * 5)
    with pytest.raises(ts.DegenerateFeatureError, match="identical"):
        ts.compute_text_stats(
            Recorder(same), key=_key(), vocab_size=5, reserved_ids=[], padding_ids=[], chunk_rows=2
        )


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"reserved_ids": [True]}, "integer token IDs"),
        ({"reserved_ids": [1.0]}, "integer token IDs"),
        ({"padding_ids": [5]}, "outside"),
        ({"padding_ids": [-1]}, "outside"),
        ({"reserved_ids": "0"}, "iterables of token IDs"),
        ({"vocab_size": 0}, "vocab_size"),
        ({"vocab_size": 5.0}, "vocab_size"),
        ({"chunk_rows": 0}, "chunk_rows"),
        ({"reserved_ids": [0, 1], "padding_ids": [3, 4]}, "at least two ordinary"),
    ],
)
def test_malformed_arguments_are_refused(changes, match):
    args = {"vocab_size": 5, "reserved_ids": [4], "padding_ids": [3], **changes}
    with pytest.raises(ts.TextStatsError, match=match):
        ts.compute_text_stats(Recorder(_hand_table()), key=_key(), **args)


def test_embedding_outputs_that_disagree_with_the_key_are_refused():
    args = {"vocab_size": 5, "reserved_ids": [4], "padding_ids": [3]}
    with pytest.raises(ts.TextStatsError, match="dtype bfloat16; the key says float32"):
        ts.compute_text_stats(Recorder(_hand_table(torch.bfloat16)), key=_key(), **args)
    with pytest.raises(ts.TextStatsError, match=r"\[n, D\]"):
        ts.compute_text_stats(lambda ids: torch.zeros(len(ids), 2, 2), key=_key(), **args)
    with pytest.raises(ts.TextStatsError, match="width >= 2"):
        ts.compute_text_stats(lambda ids: torch.ones(len(ids), 1), key=_key(), **args)


# ----------------------------------------------------------------- summaries


def test_summary_of_hand_rows_ignores_invalid_rows():
    rows = torch.tensor([[3.0, 4.0], [float("nan"), 0.0], [0.0, 2.0], [6.0, 8.0]])
    valid = torch.tensor([True, False, True, True])
    summary = ts.summarize_norms(rows, valid)
    assert summary.count == 3
    assert math.isclose(summary.mean, HAND["norm_mean"], rel_tol=REL)
    assert math.isclose(summary.std, HAND["norm_std"], rel_tol=REL)
    for prob, value in HAND_QUANTILES.items():
        assert math.isclose(summary.quantile(prob), value, rel_tol=REL)
    assert summary.as_dict()["q0.5"] == summary.quantile(0.5) and summary.max == 10.0


def test_summary_of_a_padded_batch_matches_a_naive_loop():
    generator = torch.Generator().manual_seed(4)
    rows = torch.randn(3, 5, 4, generator=generator)
    valid = torch.rand(3, 5, generator=generator) > 0.3
    summary = ts.summarize_norms(rows, valid)
    flat = [rows[b, t] for b in range(3) for t in range(5) if bool(valid[b, t])]
    norms = [math.sqrt(sum(float(x) ** 2 for x in row.double())) for row in flat]
    mean = sum(norms) / len(norms)
    assert summary.count == len(norms)
    assert math.isclose(summary.mean, mean, rel_tol=REL)
    std = math.sqrt(sum((n - mean) ** 2 for n in norms) / (len(norms) - 1))
    assert math.isclose(summary.std, std, rel_tol=REL)
    assert summary.min == min(norms) and summary.max == max(norms)


def test_a_single_row_summary_has_zero_spread():
    summary = ts.summarize_norms(torch.tensor([[3.0, 4.0]]))
    assert (summary.count, summary.mean, summary.std, summary.min) == (1, 5.0, 0.0, 5.0)


@pytest.mark.parametrize(
    "rows, error, match",
    [
        ([[3.0, 4.0], [float("nan"), 1.0]], ts.NonFiniteFeatureError, "row 1 is not finite"),
        ([[3.0, 4.0], [float("inf"), 1.0]], ts.NonFiniteFeatureError, "row 1 is not finite"),
        ([[3.0, 4.0], [0.0, 0.0]], ts.DegenerateFeatureError, "row 1 is all zero"),
        ([[3.0, 4.0], [2.0, 2.0]], ts.DegenerateFeatureError, "row 1 is constant"),
        ([[3.0, 4.0], [3.0, 4.0], [3.0, 4.0]], ts.DegenerateFeatureError, "identical"),
        ([[3.0, 4.0], [3.0 * (1 + 1e-7), 4.0]], ts.DegenerateFeatureError, "identical"),
    ],
)
def test_non_finite_and_degenerate_features_are_refused(rows, error, match):
    with pytest.raises(error, match=match):
        ts.summarize_norms(torch.tensor(rows, dtype=torch.float64))


def test_rows_that_differ_beyond_the_collapse_tolerance_are_accepted():
    summary = ts.summarize_norms(torch.tensor([[3.0, 4.0], [3.0 * (1 + 1e-4), 4.0]]))
    assert summary.count == 2


@pytest.mark.parametrize(
    "rows, valid, match",
    [
        (torch.ones(2, 3, dtype=torch.long), None, "floating"),
        (torch.ones(3), None, r"\[\.\.\., D\]"),
        (torch.ones(3, 1), None, r"D >= 2"),
        (torch.randn(2, 3), torch.zeros(2, dtype=torch.bool), "no valid rows"),
        (torch.randn(2, 3), torch.ones(2), "bool tensor"),
        (torch.randn(2, 3), torch.ones(3, dtype=torch.bool), "shape"),
    ],
)
def test_malformed_summary_inputs_are_refused(rows, valid, match):
    with pytest.raises(ts.TextStatsError, match=match):
        ts.summarize_norms(rows, valid)


def test_projected_versus_native_record_leaves_the_graph_alone():
    native = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    generator = torch.Generator().manual_seed(8)
    projected = torch.randn(2, 3, 2, generator=generator, requires_grad=True)
    before = projected.detach().clone()
    valid = torch.tensor([[True, True, False], [True, False, True]])
    record = ts.record_norm_distributions(projected, native, source="image", valid=valid)
    assert record.native == native.norms and record.key == native.key
    kept = before[valid].double()
    norms = [math.sqrt(float(a) ** 2 + float(b) ** 2) for a, b in kept.tolist()]
    assert record.projected.count == 4
    assert math.isclose(record.projected.mean, sum(norms) / 4, rel_tol=REL)
    assert math.isclose(record.mean_ratio, (sum(norms) / 4) / HAND["norm_mean"], rel_tol=REL)
    flat = record.as_dict()
    assert flat["source"] == "image" and flat["native/count"] == 3 and "projected/q0.99" in flat
    assert torch.equal(projected.detach(), before) and projected.grad is None
    projected.sum().backward()
    assert torch.equal(projected.grad, torch.ones_like(before))


def test_projected_records_refuse_other_widths_and_bad_rows():
    native = ts.compute_text_stats(
        Recorder(_hand_table()), key=_key(), vocab_size=5, reserved_ids=[4], padding_ids=[3]
    )
    with pytest.raises(ts.TextStatsError, match="native width 2"):
        ts.record_norm_distributions(torch.randn(3, 4), native, source="dna")
    bad = torch.tensor([[1.0, 2.0], [float("nan"), 1.0]])
    with pytest.raises(ts.NonFiniteFeatureError, match="projected dna"):
        ts.record_norm_distributions(bad, native, source="dna")
    masked = ts.record_norm_distributions(
        bad, native, source="dna", valid=torch.tensor([True, False])
    )
    assert masked.projected.count == 1
    with pytest.raises(ts.DegenerateFeatureError):
        ts.record_norm_distributions(torch.ones(4, 2), native, source="dna")


# ----------------------------------------------------------------- tokenizers and backends


class _HFLike:
    all_special_ids = [0, 2]
    added_tokens_decoder = {2: "<s>", 9: "<role>"}


class _CodecLike:
    special_ids = frozenset({10, 11})


class _BoundLike:
    special_token_ids = {"<|mask|>": 30, "<user>": 31}


def test_reserved_ids_are_collected_from_each_tokenizer_kind():
    assert ts.reserved_ids_from_tokenizer(_HFLike()) == {0, 2, 9}
    assert ts.reserved_ids_from_tokenizer(_CodecLike()) == {10, 11}
    assert ts.reserved_ids_from_tokenizer(_BoundLike()) == {30, 31}
    with pytest.raises(ts.TextStatsError, match="exposes no"):
        ts.reserved_ids_from_tokenizer(object())


def test_reserved_ids_of_a_real_fast_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    model = models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3}, unk_token="[UNK]")
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"pad_token": "[PAD]", "additional_special_tokens": ["<role>"]})
    tokenizer.add_tokens(["<marker>"])
    expected = set(tokenizer.convert_tokens_to_ids(["[UNK]", "[PAD]", "<role>", "<marker>"]))
    assert len(expected) == 4 and not expected & {1, 2, 3}
    assert ts.reserved_ids_from_tokenizer(tokenizer) == expected


class _FakeBackend:
    """A LanguageBackend stand-in: a real identity and an adapter-style embed_tokens."""

    def __init__(self, table: torch.Tensor, backend: str = "u2_native") -> None:
        self.table = table
        self.calls = 0
        self.identity = BackendIdentity(
            backend=backend,
            preset=backend,
            model_id="org/tiny",
            revision="rev-1",
            tokenizer_digest="tok-digest",
            implementation_digest="impl-digest",
            vocab_size=int(table.shape[0]),
            hidden_size=int(table.shape[1]),
            mask_token_id=5,
            eos_token_ids=(6,),
        )

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a long tensor")
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= self.identity.vocab_size:
            raise ValueError("token_ids out of range")
        self.calls += 1
        return self.table[token_ids]


def test_backend_resolution_excludes_mask_and_eos_and_keys_by_identity():
    table = _random_table(31, rows=24, width=4)
    backend = _FakeBackend(table)
    cache = ts.TextStatsCache()
    stats = ts.resolve_backend_text_stats(backend, cache=cache, reserved_ids=[0], padding_ids=[7])
    assert stats.key == ts.TextStatsKey(
        backend="u2_native",
        checkpoint="org/tiny@rev-1",
        template="tok-digest",
        scale=1.0,
        dtype="float32",
    )
    _assert_matches(stats, _naive(table, {0, 5, 6, 7}))
    assert (stats.reserved_count, stats.padding_count) == (3, 1)
    calls = backend.calls
    again = ts.resolve_backend_text_stats(backend, cache=cache, reserved_ids=[0], padding_ids=[7])
    assert again is stats and backend.calls == calls + 1  # only the dtype probe ran
    other = ts.resolve_backend_text_stats(
        backend, cache=cache, reserved_ids=[0], padding_ids=[7], template="chat-template-b"
    )
    assert other.key.template == "chat-template-b" and len(cache) == 2


def test_backend_resolution_refuses_a_backend_without_a_recorded_scale():
    backend = _FakeBackend(_random_table(32, rows=24, width=4), backend="olmo_ar")
    with pytest.raises(ts.TextStatsError, match="no recorded injection scale"):
        ts.resolve_backend_text_stats(
            backend, cache=ts.TextStatsCache(), reserved_ids=[], padding_ids=[]
        )


def test_real_tiny_nemotron_backend_matches_its_pristine_table(tmp_path):
    from tests.nemotron_text_fixture import (
        PLAIN_TOKENS,
        SPECIAL_TOKENS,
        fixture_codec,
        pristine_model,
        tiny_backend,
    )

    backend = tiny_backend(tmp_path / "tokenizer")
    codec = fixture_codec(tmp_path / "codec")
    assert ts.reserved_ids_from_tokenizer(codec) == set(SPECIAL_TOKENS.values())
    reserved = set(SPECIAL_TOKENS.values()) | set(PLAIN_TOKENS.values())
    stats = ts.resolve_backend_text_stats(
        backend, cache=ts.TextStatsCache(), reserved_ids=reserved, padding_ids=[]
    )
    identity = backend.identity
    assert stats.key.backend == "nemotron_diffusion" == identity.backend
    assert stats.key.checkpoint == f"{identity.model_id}@{identity.revision}"
    assert (stats.key.scale, stats.key.dtype, stats.width) == (1.0, "float32", 64)
    table = pristine_model().encoder.embed_tokens.weight.detach()
    _assert_matches(stats, _naive(table, reserved))


# ----------------------------------------------------------------- imports


def test_importing_the_module_loads_no_adapter_or_transformers():
    code = (
        "import sys; import src.frontend.text_stats; "
        "bad = [m for m in ('transformers', 'src.backends.u2_adapter', "
        "'src.backends.nemotron_adapter', 'src.model', 'src.backends.u2_native') "
        "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
