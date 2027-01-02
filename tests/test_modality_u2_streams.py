"""U2 streams for the modality tasks: ALM core, SciTS QA and KEGG QA (synthetic fixtures)."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from src.data import alm_u2_stream as alm
from src.data import kegg_u2_stream as kegg
from src.data import modality_u2_streams as ms
from src.data import scits_u2_stream as scits
from src.training import backend_train as bt

CHECKPOINT = "a" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]


def _record(window, lane, source, microbatch=0):
    return SimpleNamespace(
        window=window,
        microbatch=microbatch,
        lane=lane,
        source=source,
        example_id=f"{source}:{window}:{lane}",
    )


def _tar(path, entries):
    with tarfile.open(path, "w") as archive:
        for name, payload in entries:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def _npy(array):
    data = io.BytesIO()
    np.save(data, array, allow_pickle=False)
    return data.getvalue()


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- ALM -------------------------------------------------------------------------------


def _alm_pairs(tmp_path, shards=4, per_shard=2, long_text=False):
    pairs = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for shard in range(shards):
        source = tmp_path / f"alm-{shard}.tar"
        cache = tmp_path / f"alm-cache-{shard}"
        cache.mkdir(exist_ok=True)
        records, features = [], []
        for index in range(per_shard):
            key = f"{index:012}"
            text = f"Crystal {shard}-{index}." + (" long" * 400 if long_text and index else "")
            record = {
                "record": {
                    "cif_structure": "fixture",
                    "description": text,
                    "Ef_per_atom": str(shard + index / 2),
                }
            }
            records.append((key + ".json", json.dumps(record).encode()))
            atoms = (index + 1) * (shard + 1)
            features.append((key + ".npy", _npy(np.full((atoms, 256), shard, np.float32))))
        feature_path = cache / "features.tar"
        _tar(source, records)
        _tar(feature_path, features)
        manifest = {
            "format": "alm-orbv3-node-features-v1",
            "complete": True,
            "model": "orb_v3_direct_20_omat",
            "checkpoint_sha256": CHECKPOINT,
            "structure_field": "cif_structure",
            "feature_width": 256,
            "feature_dtype": "float32",
            "samples": per_shard,
            "atoms": sum((i + 1) * (shard + 1) for i in range(per_shard)),
            "source_sha256": _digest(source),
            "features_sha256": _digest(feature_path),
        }
        (cache / "manifest.json").write_text(json.dumps(manifest))
        pairs.append((source, cache))
    return pairs


def _alm(pairs, rank=0, world=1, **kwargs):
    kwargs.setdefault("checkpoint_sha256", CHECKPOINT)
    return alm.AlmU2Dataset(pairs, rank=rank, world_size=world, **kwargs)


def test_alm_row_shape_and_text(tmp_path):
    rows = list(_alm(_alm_pairs(tmp_path, shards=1)))
    assert [r["answer"] for r in rows] == ["Crystal 0-0.", "Crystal 0-1."]
    first = rows[0]
    assert first["system"] == alm.DESCRIBE_SYSTEM and first["user"] == alm.DESCRIBE_USER
    assert "<crystal" not in first["user"] + first["system"]
    (spec,) = first["observations"]
    assert spec["modality"] == "crystal" and spec["turn"] == 0
    (crystal,) = spec["input"]
    assert crystal.shape == (1, 256) and crystal.dtype == torch.float32
    checked = bt.check_row({**first, "example_id": "x", "features": None})
    assert checked["observations"][0]["modality"] == "crystal"


def test_alm_property_rows(tmp_path):
    dataset = _alm(_alm_pairs(tmp_path, shards=1), task="property", property_name="Ef_per_atom")
    first = next(iter(dataset))
    assert first["system"] == alm.PROPERTY_SYSTEM
    assert first["user"] == "Property name: Ef_per_atom."
    assert json.loads(first["answer"]) == {"Ef_per_atom": 0.0}


def test_alm_prompt_constants_match_native_formatter(tmp_path, monkeypatch):
    from src.data import alm_tasks

    seen = []

    def capture(*args, **kwargs):
        seen.append((args, kwargs))
        return None

    monkeypatch.setattr(alm_tasks, "_format_crystal_chat", capture)
    alm_tasks.format_alm_describe(
        {"description": "d"}, None, None, max_crystal_atoms=16, max_merged_length=64
    )
    alm_tasks.format_alm_property(
        {"Ef_per_atom": "1.0"},
        "Ef_per_atom",
        None,
        None,
        max_crystal_atoms=16,
        max_merged_length=64,
    )
    flat = [str(part) for args, kwargs in seen for part in (*args, *kwargs.values())]
    for text in (alm.DESCRIBE_SYSTEM, alm.DESCRIBE_USER, alm.PROPERTY_SYSTEM):
        assert any(text in part for part in flat)


def test_alm_caps_skip_rows(tmp_path):
    pairs = _alm_pairs(tmp_path, shards=2, long_text=True)
    dataset = _alm(pairs, max_atoms=2, max_chars=200)
    rows = list(dataset)
    assert [r["answer"] for r in rows] == ["Crystal 0-0.", "Crystal 1-0."]
    assert dataset.skipped["too_many_rows"] + dataset.skipped["too_long_text"] == 2
    assert dataset.skipped["too_many_rows"] >= 1 or dataset.skipped["too_long_text"] >= 1
    with pytest.raises(ValueError):
        _alm(pairs, max_atoms=0)


def test_alm_ranks_disjoint_deterministic(tmp_path):
    pairs = _alm_pairs(tmp_path)
    by_rank = [[r["answer"] for r in _alm(pairs, rank=k, world=2)] for k in range(2)]
    assert not set(by_rank[0]) & set(by_rank[1])
    assert len(by_rank[0]) + len(by_rank[1]) == 8
    again = [r["answer"] for r in _alm(pairs, rank=0, world=2)]
    assert again == by_rank[0]


# --- SciTS -----------------------------------------------------------------------------


def _sample(index, steps=8, caption=None):
    series = np.arange(steps * 2, dtype=np.float32).reshape(steps, 2) + index
    return {
        "time_series": series,
        "text": caption or f"Question: what is trend {index}?\nAnswer: up {index}",
        "metadata": {},
    }


def _scits(samples, **kwargs):
    return scits.ScitsU2Dataset(inner=samples, **kwargs)


def _rows(prefix, count, *, steps, channels, caption=None):
    """``count`` shard rows ``(key, series [steps, channels], caption)``."""
    return [
        (
            f"{prefix}{index:03d}",
            np.arange(steps * channels, dtype=np.float32).reshape(steps, channels) + index,
            caption or f"Question: q {prefix}{index}\nAnswer: a {prefix}{index}",
        )
        for index in range(count)
    ]


def _scits_dir(path, shards):
    """Write one SciTS text shard per row list, plus the local manifest; return ``path``."""
    path.mkdir(parents=True, exist_ok=True)
    files = []
    for number, rows in enumerate(shards):
        entries = []
        for key, series, caption in rows:
            entries.append((f"{key}.ts.npy", _npy(series)))
            entries.append((f"{key}.text", caption.encode()))
        _tar(path / f"shard-{number}.tar", entries)
        files.append(f"shard-{number}.tar")
    (path / "local_manifest.json").write_text(json.dumps({"shards": files}))
    return path


def _input(row):
    (spec,) = row["observations"]
    return spec["input"]


def test_scits_row_shape():
    rows = list(_scits([_sample(1)]))
    assert len(rows) == 1
    row = rows[0]
    assert row["user"] == "Question: what is trend 1?" and row["answer"] == "up 1"
    (spec,) = row["observations"]
    assert spec["modality"] == "time_series" and spec["turn"] == 0
    series = spec["input"]
    assert series.shape == (1, 8, scits.DEFAULT_TS_VARIATES) and series.dtype == torch.float32
    # the two stored channels first, then zero channels up to the encoder width
    assert torch.equal(series[0, :, :2], torch.from_numpy(_sample(1)["time_series"]))
    assert not series[0, :, 2:].any()
    assert bt.check_row({**row, "example_id": "x", "features": None})["answer"] == "up 1"


def test_scits_skips_and_counters():
    samples = [
        _sample(0),
        _sample(1, steps=40),
        _sample(2, caption="Question: no delimiter here"),
        _sample(3, caption="Question: q\nAnswer: <answer>x</answer>"),
        _sample(4, caption="Question: " + "q" * 100 + "\nAnswer: a"),
        _sample(5),
    ]
    dataset = _scits(samples, max_steps=16, max_chars=50)
    rows = list(dataset)
    # The long series is cut to its most recent steps, not skipped; the cut steps are counted.
    assert [r["answer"] for r in rows] == ["up 0", "up 1", "up 5"]
    assert dict(dataset.skipped) == {"no_answer": 1, "marker": 1, "too_long_text": 1}
    assert dict(dataset.adjusted) == {"truncated": 1, "truncated_steps": 40 - 16}


def test_scits_long_series_keep_the_most_recent_steps():
    long = _sample(7, steps=40)
    dataset = _scits([long], max_steps=16)
    assert dataset._ts_history_cap == 16  # the wrapper's own history cap does the cut
    (row,) = list(dataset)
    series = _input(row)[0]
    assert series.shape == (16, scits.DEFAULT_TS_VARIATES)
    assert torch.equal(series[:, :2], torch.from_numpy(long["time_series"][-16:]))
    assert dataset.adjusted["truncated_steps"] == 24
    uncapped = _scits([long], max_steps=None)
    (whole,) = list(uncapped)
    assert _input(whole).shape[1] == 40 and not uncapped.adjusted


def test_scits_channels_fit_the_encoder_width():
    width = scits.DEFAULT_TS_VARIATES
    flat = {"time_series": np.arange(6, dtype=np.float32), "text": "Question: q\nAnswer: a"}
    wide = np.arange(5 * 23, dtype=np.float32).reshape(5, 23)
    samples = [flat, _sample(1), {**_sample(2), "time_series": wide}]
    dataset = _scits(samples)
    rows = list(dataset)
    assert [tuple(_input(r).shape) for r in rows] == [(1, 6, width), (1, 8, width), (1, 5, width)]
    assert torch.equal(_input(rows[0])[0, :, 0], torch.arange(6.0))
    assert not _input(rows[0])[0, :, 1:].any()
    # a wider series keeps its first channels, as PRISM's variate cap does
    assert torch.equal(_input(rows[2])[0], torch.from_numpy(wide[:, :width]))
    assert dict(dataset.adjusted) == {"channels_cut": 1} and not dataset.skipped
    # null keeps the stored channels, for an encoder that takes any count (intern_s2_397b)
    stored = [tuple(_input(r).shape) for r in _scits(samples, ts_variates=None)]
    assert stored == [(1, 6, 1), (1, 8, 2), (1, 5, 23)]


def test_scits_nonfinite_values_become_zero():
    series = np.ones((4, 2), np.float32)
    series[1, 0], series[2, 1] = np.nan, np.inf
    dataset = _scits([{**_sample(0), "time_series": series}])
    (row,) = list(dataset)
    values = _input(row)[0, :, :2]
    assert torch.isfinite(values).all() and values[1, 0] == 0 and values[2, 1] == 0
    assert values[0, 0] == 1 and dataset.adjusted["nonfinite"] == 1


def test_scits_rows_fit_the_u2_linear_encoder():
    from src.encoders.time_series import TimeSeriesEncoder
    from src.frontend.shared import instance_rows_for

    group = yaml.safe_load((REPO_ROOT / "src/conf/model/u2_native_omnimodal.yaml").read_text())
    assert group["ts_projector"] == "linear"
    assert group["ts_variates"] == scits.DEFAULT_TS_VARIATES == 10
    assert group["max_ts_length"] >= scits.DEFAULT_MAX_STEPS
    encoder = TimeSeriesEncoder(
        encoder_type="linear",
        num_vars=group["ts_variates"],
        d_ts=8,
        max_ts_length=group["max_ts_length"],
    )
    samples = [_sample(1), {**_sample(2), "time_series": np.ones((700, 23), np.float32)}]
    steps = []
    for row in _scits(samples):
        series = _input(row)
        assert encoder(series).shape == (1, series.shape[1], 8)
        # one instance of at most max_ts_length rows, as the observation binding needs
        assert instance_rows_for(series.shape[1], encoder.tokens_per_instance()) == series.shape[1]
        steps.append(series.shape[1])
    assert steps == [8, scits.DEFAULT_MAX_STEPS]


def test_scits_default_cap_fits_u2_and_the_dropped_steps_are_logged(tmp_path):
    """One U2 position per kept step: the default keeps 128 and leaves 640 for the text.

    PR #21's encoder pools up to 300,000 steps; this cap drops the rest of a long series, so
    the dropped steps are counted and logged in each fingerprint entry for monitoring.
    """
    assert scits.DEFAULT_MAX_STEPS == 128
    samples = [_sample(0, steps=300), _sample(1, steps=8), _sample(2, steps=200)]
    stream = ms.ModalityU2Stream(
        task="scits_qa",
        label=scits.LABEL,
        factories={0: lambda: _scits(samples)},
        ranks=1,
        trace_dir=tmp_path / "trace",
    )
    rows = [stream.load(_record(window, 0, "scits_qa")) for window in range(3)]
    assert [_input(r).shape[1] for r in rows] == [128, 8, 128]
    assert stream.adjusted_counts() == {"truncated": 2, "truncated_steps": 172 + 72}
    path = tmp_path / "trace" / "u2_stream_scits_qa_rank0.jsonl"
    logged = [json.loads(line).get("adjusted") for line in path.read_text().splitlines()]
    assert logged == [
        {"truncated": 1, "truncated_steps": 172},
        {"truncated": 1, "truncated_steps": 172},
        {"truncated": 2, "truncated_steps": 244},
    ]
    assert ms.CombinedStream([stream]).adjusted_counts() == stream.adjusted_counts()


def test_scits_starvation_raises_instead_of_reading_forever():
    unusable = _sample(0, caption="Question: no delimiter")
    # bounded, so a missing guard fails the match below instead of hanging the test
    endless = itertools.islice(itertools.cycle([unusable]), 10_000)
    dataset = _scits(endless, max_consecutive_skips=50)
    with pytest.raises(
        scits.ScitsStarvationError,
        match="rank 0 of 1 found no usable row in 50 candidates in a row; "
        "rows skipped so far: no_answer 50",
    ):
        next(iter(dataset))
    marker = _sample(1, caption="Question: q\nAnswer: <answer>x</answer>")
    with pytest.raises(
        scits.ScitsStarvationError, match="a full pass; rows skipped so far: marker 1, no_answer 1"
    ):
        list(_scits([unusable, marker]))
    # a usable row restarts the count
    mixed = itertools.islice(itertools.cycle([unusable, unusable, _sample(2)]), 30)
    assert len(list(_scits(mixed, max_consecutive_skips=3))) == 10


def test_scits_starved_rank_fails_the_stream_load(tmp_path):
    unusable = _sample(0, caption="Question: no delimiter")
    stream = ms.ModalityU2Stream(
        task="scits_qa",
        label=scits.LABEL,
        factories={
            0: lambda: _scits([_sample(i) for i in range(3)]),
            1: lambda: _scits(
                itertools.islice(itertools.cycle([unusable]), 10_000),
                rank=1,
                world_size=2,
                max_consecutive_skips=20,
            ),
        },
        ranks=2,
        trace_dir=tmp_path / "trace",
    )
    assert stream.load(_record(0, 0, "scits_qa"))["answer"] == "up 0"
    with pytest.raises(
        scits.ScitsStarvationError, match="scits_qa.*rank 1 of 2.*20 candidates in a row"
    ):
        stream.load(_record(0, 1, "scits_qa"))


def test_scits_deterministic_and_fingerprints_differ():
    samples = [_sample(i) for i in range(4)]
    one = [ms.row_fingerprint(r) for r in _scits(samples)]
    two = [ms.row_fingerprint(r) for r in _scits(samples)]
    assert one == two and len(set(one)) == 4


def test_scits_local_shards_partition_by_global_rank(tmp_path, monkeypatch):
    pytest.importorskip("webdataset")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    # (the dataset must ignore these and partition by the reference rank)
    shards = []
    for shard in range(2):
        path = tmp_path / f"shard-{shard}.tar"
        entries = []
        for index in range(3):
            key = f"s{shard}i{index}"
            entries.append((f"{key}.ts.npy", _npy(np.ones((4, 1), np.float32) * index)))
            entries.append(
                (f"{key}.text", f"Question: q {shard}-{index}\nAnswer: a{shard}{index}".encode())
            )
        _tar(path, entries)
        shards.append(path.name)
    (tmp_path / "local_manifest.json").write_text(
        json.dumps({"shards": shards, "total_samples_estimate": 6})
    )
    seen = []
    for rank in range(2):
        dataset = scits.ScitsU2Dataset(
            local_shards_dir=str(tmp_path),
            rank=rank,
            world_size=2,
            resampled=False,
            shuffle_buffer=2,
        )
        seen.append(sorted(r["answer"] for r in dataset))
    assert seen[0] and seen[1]
    assert not set(seen[0]) & set(seen[1])
    assert len(seen[0]) + len(seen[1]) == 6


def test_scits_shards_of_long_multichannel_rows_feed_their_rank(tmp_path):
    pytest.importorskip("webdataset")
    # Rank 1's only shard holds long rows with 1 and 12 channels: the old rules (skip a series
    # over max_steps, crash on more than one channel) left that rank nothing usable.
    shards = [
        _rows("a", 4, steps=8, channels=1),
        _rows("b", 2, steps=300, channels=1) + _rows("c", 2, steps=300, channels=12),
    ]
    root = _scits_dir(tmp_path, shards)
    dataset = scits.ScitsU2Dataset(
        local_shards_dir=str(root), rank=1, world_size=2, max_steps=16, shuffle_buffer=2
    )
    rows = {r["answer"]: _input(r) for r in dataset}
    assert sorted(rows) == ["a b0", "a b1", "a c0", "a c1"]
    assert all(series.shape == (1, 16, scits.DEFAULT_TS_VARIATES) for series in rows.values())
    stored = shards[1][3][1]  # c1: 300 steps, 12 channels
    assert torch.equal(rows["a c1"][0], torch.from_numpy(stored[-16:, :10]))
    assert dataset.adjusted == Counter(truncated=4, truncated_steps=4 * (300 - 16), channels_cut=2)
    assert not dataset.skipped


def test_scits_finite_stream_repeats_and_a_resampled_one_is_guarded(tmp_path):
    pytest.importorskip("webdataset")
    root = _scits_dir(tmp_path / "ok", [_rows(f"s{k}", 6, steps=4, channels=1) for k in range(3)])

    def passes(count):
        dataset = scits.ScitsU2Dataset(local_shards_dir=str(root), shuffle_buffer=4)
        return [[r["answer"] for r in dataset] for _ in range(count)]

    # The default is finite: each pass reads every row once, in an order fixed by the seed and
    # the pass number, so a new reader (a resume replay) meets the same rows.
    first = passes(2)
    assert len(first[0]) == 18 and sorted(first[0]) == sorted(first[1])
    assert passes(2) == first
    bad = _scits_dir(tmp_path / "bad", [_rows("x", 4, steps=4, channels=1, caption="Question: q")])
    dataset = scits.ScitsU2Dataset(
        local_shards_dir=str(bad), resampled=True, shuffle_buffer=2, max_consecutive_skips=5
    )
    with pytest.raises(scits.ScitsStarvationError, match="5 candidates in a row"):
        next(iter(dataset))


def test_scits_sample_partition_splits_every_shard(tmp_path):
    pytest.importorskip("webdataset")
    long_text = "Question: " + "q" * 400 + "\nAnswer: a"
    shards = [
        _rows("g", 6, steps=4, channels=3),
        _rows("bad", 6, steps=4, channels=1, caption=long_text),
        _rows("h", 6, steps=4, channels=3),
    ]
    root = _scits_dir(tmp_path, shards)
    common = dict(local_shards_dir=str(root), world_size=2, max_chars=200, shuffle_buffer=4)
    # The shard partition gives rank 1 only the shard of long texts: it fails fast.
    with pytest.raises(scits.ScitsStarvationError, match="rank 1 of 2 .*too_long_text 6"):
        list(scits.ScitsU2Dataset(rank=1, **common))
    by_rank = [
        [r["answer"] for r in scits.ScitsU2Dataset(rank=k, partition="samples", **common)]
        for k in range(2)
    ]
    assert by_rank[0] and by_rank[1] and not set(by_rank[0]) & set(by_rank[1])
    expected = [f"a {p}{i}" for p in "gh" for i in range(6)]
    assert sorted(by_rank[0] + by_rank[1]) == sorted(expected)
    again = [r["answer"] for r in scits.ScitsU2Dataset(rank=0, partition="samples", **common)]
    assert again == by_rank[0]
    with pytest.raises(ValueError, match="resampled: false"):
        scits.ScitsU2Dataset(rank=0, partition="samples", resampled=True, **common)


def test_scits_factories_check_options_and_default_to_a_finite_stream(tmp_path):
    pytest.importorskip("webdataset")
    root = tmp_path / "scits"
    _scits_dir(root / "text" / "shards", [_rows("s", 2, steps=4, channels=2)])
    dataset = scits.factories_from_options({"root": str(root)}, ranks=1)[0]()
    assert dataset.multi_ds.resampled is False
    assert dataset.ts_variates == scits.DEFAULT_TS_VARIATES
    assert dataset.max_consecutive_skips == scits.DEFAULT_MAX_CONSECUTIVE_SKIPS
    # no pooling by default: the history cap is max_steps, the most recent steps
    assert dataset.pooling is None and dataset._ts_history_cap == scits.DEFAULT_MAX_STEPS
    for bad in (
        {"ts_variates": 0},
        {"max_steps": 0},
        {"partition": "rows"},
        {"resampled": "yes"},
        {"partition": "samples", "resampled": True},
        {"max_consecutive_skips": 0},
    ):
        with pytest.raises(ValueError):
            scits.factories_from_options({"root": str(root), **bad}, ranks=2)
    assert {"ts_variates", "partition", "max_consecutive_skips"} <= scits.OPTION_KEYS


# --- SciTS pooling: the whole history in at most max_steps rows ---------------------------


def _bins(steps, rows):
    """Torch's adaptive pooling bins: row ``i`` covers ``[floor(i*T/N), ceil((i+1)*T/N))``."""
    return [(i * steps // rows, -(-(i + 1) * steps // rows)) for i in range(rows)]


def _pooled(values, rows, reduce=np.mean):
    """Reference pooling in float64 over ``_bins``, returned as float32 ``[rows, C]``."""
    values = np.asarray(values, dtype=np.float64)
    bins = _bins(values.shape[0], rows)
    return torch.from_numpy(np.stack([reduce(values[a:b], axis=0) for a, b in bins])).float()


def test_scits_pooling_summarizes_the_whole_history_in_max_steps_rows():
    steps, rows = 1000, 16
    long = _sample(3, steps=steps)
    dataset = _scits([long, _sample(4, steps=rows)], max_steps=rows, pooling="mean")
    pooled, short = list(dataset)
    series = _input(pooled)[0]
    assert series.shape == (rows, scits.DEFAULT_TS_VARIATES) and series.dtype == torch.float32
    # every step is in a bin: the first row starts at step 0 and the last ends at the last step
    assert _bins(steps, rows)[0][0] == 0 and _bins(steps, rows)[-1][1] == steps
    expected = _pooled(long["time_series"], rows)
    assert torch.allclose(series[:, :2], expected, rtol=1e-6, atol=0)
    assert series[0, 0] < series[-1, 0]  # the rows keep the time order
    assert not series[:, 2:].any()  # zero channels pool to zero
    # A series of at most max_steps steps keeps one row per step, as without pooling.
    (plain,) = list(_scits([_sample(4, steps=rows)], max_steps=rows))
    assert torch.equal(_input(short), _input(plain))
    assert dict(dataset.adjusted) == {"pooled": 1, "pooled_steps": steps}
    assert not dataset.skipped


def test_scits_pooling_keeps_max_history_steps_and_counts_the_rest():
    long = _sample(5, steps=100)
    dataset = _scits([long], max_steps=16, pooling="mean", max_history=64)
    assert dataset._ts_history_cap == 64  # the wrapper's own cap keeps the most recent 64 steps
    (row,) = list(dataset)
    expected = _pooled(long["time_series"][-64:], 16)
    assert torch.allclose(_input(row)[0, :, :2], expected, rtol=1e-6, atol=0)
    assert dict(dataset.adjusted) == {
        "truncated": 1,
        "truncated_steps": 100 - 64,
        "pooled": 1,
        "pooled_steps": 64,
    }
    # With no history cap the whole stored series is pooled.
    whole = _scits([long], max_steps=16, pooling="mean", max_history=None)
    (row,) = list(whole)
    assert torch.allclose(_input(row)[0, :, :2], _pooled(long["time_series"], 16), rtol=1e-6)
    assert dict(whole.adjusted) == {"pooled": 1, "pooled_steps": 100}


def test_scits_pooling_default_history_is_pr21s_ts_max_history():
    from src.config import ModelConfig
    from src.encoders.time_series import TimeSeriesEncoder

    assert scits.DEFAULT_MAX_HISTORY == TimeSeriesEncoder.INTERN_S2_397B_MAX_HISTORY == 300_000
    assert ModelConfig.__dataclass_fields__["ts_max_history"].default == scits.DEFAULT_MAX_HISTORY
    dataset = _scits([], pooling="max")
    assert dataset.max_history == dataset._ts_history_cap == scits.DEFAULT_MAX_HISTORY
    # without pooling max_history is not read: the cap stays max_steps
    plain = _scits([], max_steps=32, max_history=1000)
    assert plain.max_history is None and plain._ts_history_cap == 32


def test_scits_max_pooling_keeps_a_short_spike():
    series = np.zeros((400, 1), np.float32)
    series[201, 0] = 50.0
    sample = {**_sample(0), "time_series": series}
    (mean_row,) = list(_scits([sample], max_steps=8, pooling="mean"))
    (max_row,) = list(_scits([sample], max_steps=8, pooling="max"))
    # 400 steps in 8 rows: bins of 50 steps, and step 201 falls in bin 4 (steps 200 to 249)
    assert _input(max_row)[0, :, 0].tolist() == [0, 0, 0, 0, 50, 0, 0, 0]
    assert _input(mean_row)[0, :, 0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    reference = _pooled(series, 8, reduce=np.max)
    assert torch.equal(_input(max_row)[0, :, :1], reference)


def test_scits_pool_series_guards_and_precision():
    series = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    assert scits.pool_series(series, 6, "mean") is series  # nothing to pool
    assert scits.pool_series(series, 3, "mean").tolist() == [[1, 2], [5, 6], [9, 10]]
    assert scits.pool_series(series, 3, "max").tolist() == [[2, 3], [6, 7], [10, 11]]
    # bins of 7 steps in 3 rows share a step: [0, 3), [2, 5), [4, 7)
    seven = torch.arange(7, dtype=torch.float32).reshape(7, 1)
    assert scits.pool_series(seven, 3, "mean")[:, 0].tolist() == [1, 3, 5]
    # the mean of a long bin of large float32 values does not overflow
    big = torch.full((4096, 1), 3.0e38)
    assert torch.equal(scits.pool_series(big, 2, "mean"), torch.full((2, 1), 3.0e38))
    for args, match in (
        ((series, 2, "median"), "pooling must be one of"),
        ((series, 0, "mean"), "rows must be a positive integer"),
        ((series[:, 0], 2, "mean"), r"\[T, C\] series"),
    ):
        with pytest.raises(ValueError, match=match):
            scits.pool_series(*args)


def test_scits_pooled_rows_fit_the_u2_linear_encoder():
    from src.encoders.time_series import TimeSeriesEncoder
    from src.frontend.shared import instance_rows_for

    group = yaml.safe_load((REPO_ROOT / "src/conf/model/u2_native_omnimodal.yaml").read_text())
    encoder = TimeSeriesEncoder(
        encoder_type="linear",
        num_vars=group["ts_variates"],
        d_ts=8,
        max_ts_length=group["max_ts_length"],
    )
    samples = [_sample(1), {**_sample(2), "time_series": np.ones((5000, 23), np.float32)}]
    dataset = _scits(samples, pooling="mean")
    steps = []
    for row in dataset:
        series = _input(row)
        assert encoder(series).shape == (1, series.shape[1], 8)
        assert instance_rows_for(series.shape[1], encoder.tokens_per_instance()) == series.shape[1]
        steps.append(series.shape[1])
    assert steps == [8, scits.DEFAULT_MAX_STEPS]
    assert dict(dataset.adjusted) == {"pooled": 1, "pooled_steps": 5000, "channels_cut": 1}


def test_scits_pooled_stream_replays_and_logs_its_counters(tmp_path):
    samples = [_sample(0, steps=300), _sample(1, steps=8), _sample(2, steps=200)]

    def stream(name):
        return ms.ModalityU2Stream(
            task="scits_qa",
            label=scits.LABEL,
            factories={0: lambda: _scits(samples, pooling="mean")},
            ranks=1,
            trace_dir=tmp_path / name,
        )

    first = stream("one")
    rows = [first.load(_record(window, 0, "scits_qa")) for window in range(3)]
    assert [_input(r).shape[1] for r in rows] == [128, 8, 128]
    assert first.adjusted_counts() == {"pooled": 2, "pooled_steps": 300 + 200}
    path = tmp_path / "one" / "u2_stream_scits_qa_rank0.jsonl"
    logged = [json.loads(line).get("adjusted") for line in path.read_text().splitlines()]
    assert logged == [
        {"pooled": 1, "pooled_steps": 300},
        {"pooled": 1, "pooled_steps": 300},
        {"pooled": 2, "pooled_steps": 500},
    ]
    # A second reader yields the same rows byte for byte, so replay and fingerprints hold.
    second = stream("two")
    again = [second.load(_record(window, 0, "scits_qa")) for window in range(3)]
    assert [ms.row_fingerprint(r) for r in again] == [ms.row_fingerprint(r) for r in rows]
    # Pooled rows differ from the most-recent-steps rows only for the long series.
    plain = [ms.row_fingerprint(r) for r in _scits(samples)]
    pooled = [ms.row_fingerprint(r) for r in rows]
    assert [a == b for a, b in zip(plain, pooled, strict=True)] == [False, True, False]


def test_scits_pooling_options_are_checked(tmp_path):
    root = tmp_path / "scits"
    (root / "text" / "shards").mkdir(parents=True)
    assert {"pooling", "max_history"} <= scits.OPTION_KEYS
    factories = scits.factories_from_options(
        {"root": str(root), "pooling": "mean", "max_history": 1000}, ranks=2
    )
    assert sorted(factories) == [0, 1]
    for bad, match in (
        ({"pooling": "median"}, "pooling must be null or one of"),
        ({"pooling": "mean", "max_steps": None}, "pooling needs max_steps"),
        ({"pooling": "mean", "max_history": 64}, r"max_history \(64\) must be at least"),
        ({"pooling": "max", "max_history": 0}, "max_history must be a positive integer"),
        ({"max_history": 1000}, "read only with pooling"),
    ):
        with pytest.raises(ValueError, match=match):
            scits.factories_from_options({"root": str(root), **bad}, ranks=2)
    # The options parser of the streams accepts the two keys (and still refuses unknown ones).
    ms._check_keys("scits_qa", {"pooling": "mean", "max_history": 1000}, scits.OPTION_KEYS)
    with pytest.raises(ValueError, match="unknown native_streams.scits_qa options"):
        ms._check_keys("scits_qa", {"pool": "mean"}, scits.OPTION_KEYS)


def test_both_run_configs_pool_scits_rows_over_pr21s_history(tmp_path, monkeypatch):
    """The smoke and production configs pool each series (mean) into at most 128 rows.

    The kept history is PR #21's 300,000 steps; a longer series gives exactly max_steps rows
    and a short one keeps one row per step. The Intern-S2 config does not pool (its encoder
    does; see tests/test_launch_u2.py).
    """
    pytest.importorskip("webdataset")
    root = tmp_path / "scits"
    # Six shards, one per rank (shards[rank::6]); rank 0's holds a long and a short series.
    first = _rows("a", 1, steps=1000, channels=1) + _rows("b", 1, steps=8, channels=1)
    others = [_rows(f"z{rank}", 1, steps=4, channels=1) for rank in range(1, 6)]
    _scits_dir(root / "text" / "shards", [first, *others])
    monkeypatch.setenv("PRISM_SCITS_ROOT", str(root))
    for name in ("u2_combined_smoke", "u2_production_train"):
        data = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
        options = data["options"]["native_streams"]["scits_qa"]
        assert set(options) <= scits.OPTION_KEYS
        assert options["pooling"] == "mean" and options["max_steps"] == 128
        assert options["max_history"] == scits.DEFAULT_MAX_HISTORY == 300_000
        factories = scits.factories_from_options(options, ranks=6)
        assert sorted(factories) == list(range(6))
        dataset = factories[0]()
        shapes = sorted(tuple(_input(row).shape) for row in dataset)
        assert shapes == [(1, 8, options["ts_variates"]), (1, 128, options["ts_variates"])]
        assert dataset.adjusted == Counter(pooled=1, pooled_steps=1000)


def test_scits_local_shards_pool_long_multichannel_rows(tmp_path):
    pytest.importorskip("webdataset")
    shards = [
        _rows("a", 4, steps=8, channels=1),
        _rows("b", 2, steps=300, channels=1) + _rows("c", 2, steps=300, channels=12),
    ]
    root = _scits_dir(tmp_path, shards)
    dataset = scits.ScitsU2Dataset(
        local_shards_dir=str(root),
        rank=1,
        world_size=2,
        max_steps=16,
        pooling="mean",
        shuffle_buffer=2,
    )
    rows = {r["answer"]: _input(r) for r in dataset}
    assert sorted(rows) == ["a b0", "a b1", "a c0", "a c1"]
    assert all(series.shape == (1, 16, scits.DEFAULT_TS_VARIATES) for series in rows.values())
    stored = shards[1][3][1]  # c1: 300 steps, 12 channels, pooled over all 300 steps
    assert torch.allclose(rows["a c1"][0], _pooled(stored[:, :10], 16), rtol=1e-6, atol=0)
    assert dataset.adjusted == Counter(pooled=4, pooled_steps=4 * 300, channels_cut=2)
    assert not dataset.skipped


# --- KEGG ------------------------------------------------------------------------------


class _FakeStream(list):
    """HF-like stream: ``n_shards``, ``shard`` and ``shuffle`` (seeded, deterministic)."""

    n_shards = 4

    def shard(self, num_shards, index):
        return _FakeStream(self[index::num_shards])

    def shuffle(self, buffer_size, seed):
        order = list(range(len(self)))
        np.random.default_rng(seed).shuffle(order)
        return _FakeStream(self[i] for i in order)


class _FakeDna:
    def __call__(self, text, return_tensors, padding, truncation, max_length):
        ids = torch.zeros(1, max_length, dtype=torch.long)
        codes = [ord(c) % 7 + 1 for c in text][:max_length]
        ids[0, : len(codes)] = torch.tensor(codes)
        return {"input_ids": ids, "attention_mask": (ids > 0).long()}


def _kegg_items(count=8, reasoning="because"):
    return [
        {
            "question": f"What is disease {i}?",
            "answer": f"disease{i}",
            "reasoning": reasoning,
            "reference_sequence": "ACGT" * (i + 1),
            "variant_sequence": "TGCA" * (i + 1),
        }
        for i in range(count)
    ]


def _kegg(items, rank=0, world=1, **kwargs):
    kwargs.setdefault("max_dna_length", 16)
    return kegg.KeggU2Dataset(
        lambda: _FakeStream(items),
        dna_tokenizer=_FakeDna(),
        rank=rank,
        world_size=world,
        **kwargs,
    )


def test_kegg_row_shape_and_answer_styles():
    row = next(iter(_kegg(_kegg_items())))
    assert "<think>" not in row["answer"] and "<answer>" not in row["answer"]
    assert row["answer"].endswith("Answer: " + row["answer"].split("Answer: ")[-1])
    assert row["answer"].startswith("because")
    (spec,) = row["observations"]
    assert spec["modality"] == "dna" and spec["turn"] == 0
    assert list(spec["input"]) == ["dna_reference", "dna_variant"]
    for part in spec["input"].values():
        assert part["input_ids"].shape == (1, 16) and part["attention_mask"].shape == (1, 16)
    assert (
        bt.check_row({**row, "example_id": "x", "features": None})["observations"][0]["modality"]
        == "dna"
    )
    only = next(iter(_kegg(_kegg_items(), answer_style="answer_only")))
    assert only["answer"].startswith("Answer: ")
    with pytest.raises(ValueError):
        _kegg(_kegg_items(), answer_style="tags")


def test_kegg_prefix_width_guard():
    with pytest.raises(ValueError, match="no room"):
        _kegg(_kegg_items(), max_dna_length=400)


def test_kegg_caps_and_invalid():
    items = _kegg_items(4)
    items[1]["reasoning"] = "x" * 3000
    items[2]["reference_sequence"] = ""
    items[3]["question"] = "<user> hi"
    dataset = _kegg(items)
    rows = list(dataset)
    assert len(rows) == 1
    assert dataset.skipped["too_long_text"] == 1
    assert dataset.skipped["invalid"] >= 1
    assert sum(dataset.skipped.values()) == 3


def test_kegg_deterministic_and_rank_disjoint():
    items = _kegg_items(8)
    one = [r["user"] for r in _kegg(items, seed=3)]
    assert one == [r["user"] for r in _kegg(items, seed=3)]
    by_rank = [[r["user"] for r in _kegg(items, rank=k, world=2)] for k in range(2)]
    assert not set(by_rank[0]) & set(by_rank[1])
    assert sorted(by_rank[0] + by_rank[1]) == sorted(r["user"] for r in _kegg(items))


# --- fingerprints, stream, provider ------------------------------------------------------


def _alm_stream(tmp_path, ranks=2, task="alm_core"):
    pairs = _alm_pairs(tmp_path / "data", shards=4)
    return ms.ModalityU2Stream(
        task=task,
        label=alm.LABEL,
        factories={r: (lambda r=r: _alm(pairs, rank=r, world=ranks)) for r in range(ranks)},
        ranks=ranks,
        trace_dir=tmp_path / "trace",
    )


def test_fingerprint_covers_tensor_bytes():
    row = next(iter(_scits([_sample(1)])))
    base = ms.row_fingerprint(row)
    other = next(iter(_scits([_sample(1)])))
    assert ms.row_fingerprint(other) == base
    other["observations"][0]["input"][0, 0, 0] += 1
    assert ms.row_fingerprint(other) != base
    changed = dict(row, answer="different")
    assert ms.row_fingerprint(changed) != base


def test_stream_serves_ranks_and_writes_sidecar(tmp_path):
    stream = _alm_stream(tmp_path)
    rows = {lane: [] for lane in range(2)}
    for window in range(3):
        for lane in range(2):
            rows[lane].append(stream.load(_record(window, lane, "alm_core")))
    assert rows[0][0]["features"] is None and rows[0][0]["example_id"] == "alm_core:0:0"
    assert {r["answer"] for r in rows[0]}.isdisjoint({r["answer"] for r in rows[1]})
    for lane in range(2):
        path = tmp_path / "trace" / f"u2_stream_alm_core_rank{lane}.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        positions = [e["position"] for e in entries]
        assert positions == list(range(positions[0], positions[0] + 3))
        assert entries[0]["fingerprint"] == ms.row_fingerprint(rows[lane][0])
        assert "skipped" in entries[0]
    with pytest.raises(ValueError, match="not served"):
        stream.load(_record(4, 0, "text_lm"))
    assert stream.skip_counts() == {}


def test_stream_resume_matches_full_run(tmp_path):
    full = _alm_stream(tmp_path)
    answers = [full.load(_record(w, 0, "alm_core"))["answer"] for w in range(3)]
    resumed = _alm_stream(tmp_path)
    assert resumed.load(_record(2, 0, "alm_core"))["answer"] == answers[2]


def test_combined_stream_routes_and_refuses_duplicates(tmp_path):
    a = _alm_stream(tmp_path)
    b = ms.ModalityU2Stream(
        task="scits_qa",
        label=scits.LABEL,
        factories={0: lambda: _scits([_sample(i) for i in range(3)])},
        ranks=1,
        trace_dir=tmp_path / "trace",
    )
    combined = ms.CombinedStream([a, b])
    assert combined.tasks == ("alm_core", "scits_qa")
    assert combined.load(_record(0, 0, "scits_qa"))["observations"][0]["modality"] == "time_series"
    assert combined.load(_record(0, 0, "alm_core"))["observations"][0]["modality"] == "crystal"
    with pytest.raises(ValueError, match="two streams"):
        ms.CombinedStream([a, _alm_stream(tmp_path)])


def test_stream_from_options_validates(tmp_path):
    config = SimpleNamespace(ranks=2, output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="no reader"):
        ms.stream_from_options({"text_lm": {}}, config)
    with pytest.raises(ValueError, match="unknown"):
        ms.stream_from_options({"alm_core": {"bogus": 1}}, config)
    with pytest.raises(ValueError, match="required"):
        ms.stream_from_options({"alm_core": {}}, config)
    with pytest.raises(ValueError, match="nonempty"):
        ms.stream_from_options({}, config)
    with pytest.raises(ValueError, match="required"):
        ms.stream_from_options({"kegg_qa": {"root": str(tmp_path)}}, config)


def test_stream_from_options_alm(tmp_path):
    root, cache = tmp_path / "alm", tmp_path / "orb"
    sub = Path("understanding/describe/train")
    (root / sub).mkdir(parents=True)
    (cache / sub).mkdir(parents=True)
    for index, (source, cache_dir) in enumerate(_alm_pairs(tmp_path / "data", shards=2)):
        name = f"shard-{index:05d}"
        (root / sub / f"{name}.tar").write_bytes(source.read_bytes())
        target = cache / sub / name
        target.mkdir()
        for item in cache_dir.iterdir():
            (target / item.name).write_bytes(item.read_bytes())
    config = SimpleNamespace(ranks=2, output_dir=str(tmp_path / "out"), options={})
    options = {
        "alm_core": {"alm_root": str(root), "orb_cache": str(cache), "orb_sha256": CHECKPOINT}
    }
    stream = ms.stream_from_options(options, config)
    row = stream.load(_record(0, 0, "alm_core"))
    assert row["observations"][0]["modality"] == "crystal"
    other = stream.load(_record(0, 1, "alm_core"))
    assert other["answer"] != row["answer"]
    assert (tmp_path / "out" / "stream_trace" / "u2_stream_alm_core_rank1.jsonl").is_file()
    config.options = {"native_streams": options}
    provider = bt.build_provider(config)
    checked = provider.load(_record(1, 0, "alm_core"))
    assert checked["observations"][0]["modality"] == "crystal"
    with pytest.raises(bt.BackendTrainError, match="not served"):
        provider.load(_record(1, 0, "text_lm"))


def test_build_provider_wraps_value_errors(tmp_path):
    config = SimpleNamespace(
        ranks=1, output_dir=str(tmp_path), options={"native_streams": {"alm_core": {"x": 1}}}
    )
    with pytest.raises(bt.BackendTrainError, match="unknown"):
        bt.build_provider(config)
    assert "native_streams" in bt.ALLOWED_OPTIONS and "text_stream" in bt.ALLOWED_OPTIONS


def test_the_stream_provider_reports_and_passes_on_stream_cursors(tmp_path):
    plan = _plan_of(["alm_core"] * 2, ranks=1)
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    provider = bt._StreamRoutedProvider(ms.CombinedStream([stream]), None)
    provider.begin(0, plan)
    provider.load(plan.record_at(0, 0, 0))
    cursors = provider.stream_cursors(0)
    assert cursors == stream.cursors(0) and cursors["u2_stream_alm_core_rank0.jsonl"]["rows"] == 1
    provider.begin(1, plan, cursors=cursors)
    with pytest.raises(bt.BackendTrainError, match="holds no stream cursor"):
        provider.begin(1, plan, cursors={})
    # A stream without cursors keeps none, so the checkpoint saves none for it.
    assert bt._StreamRoutedProvider(SimpleNamespace(tasks=()), None).stream_cursors(0) is None


def test_adapter_binds_dna_roles_in_order(monkeypatch):
    from src.frontend import observation as observation_module

    calls = {}

    class Model:
        def observation_records(self, inputs, bindings):
            calls["inputs"], calls["bindings"] = inputs, bindings
            return [SimpleNamespace(name=b.modality) for b in bindings]

    monkeypatch.setattr(
        observation_module,
        "to_backend_observation",
        lambda record, turn, input_width: SimpleNamespace(turn=turn, name=record.name),
    )
    adapter = SimpleNamespace(
        u2_projector=None, device=torch.device("cpu"), model=Model(), input_width=4
    )
    turns = [SimpleNamespace(role="user", target=False), SimpleNamespace(role="a", target=True)]
    dna = next(iter(_kegg(_kegg_items())))
    out = bt.ModelArmAdapter._observations(
        adapter, {"features": None, "observations": dna["observations"]}, turns
    )
    assert [o.name for o in out] == ["dna_reference", "dna_variant"]
    assert [b.modality for b in calls["bindings"]] == ["dna_reference", "dna_variant"]
    assert list(calls["inputs"]["dna"]) == ["dna_reference", "dna_variant"]


# --- fresh run or resume follows the run's start window; replaced rows -------------------


def _plan_of(layout, ranks=2):
    """A real schedule plan: window ``w`` is one microbatch of task ``layout[w]``, ``ranks`` lanes."""
    from src.data import replay_trace as rt

    tasks = sorted(set(layout))
    regime = rt.RegimeSpec(
        "synthetic",
        0,
        tuple((task, 1 / len(tasks)) for task in tasks),
        windows=len(layout),
        reference_ranks=ranks,
    )
    records = [
        rt.ScheduleRecord(
            order=window * ranks + lane,
            window=window,
            microbatch=0,
            lane=lane,
            source=task,
            bucket=None,
            example_id=f"{task}-{window}-{lane}",
            occurrence=0,
            augmentation_seed=window * ranks + lane,
        )
        for window, task in enumerate(layout)
        for lane in range(ranks)
    ]
    return rt.SchedulePlan(regime, records)


def _memory_rows(task, rank, count=40):
    return [
        {"system": None, "user": f"{task} r{rank} q{i}", "answer": f"a{i}", "observations": []}
        for i in range(count)
    ]


def _memory_stream(task, trace_dir, ranks=2):
    return ms.ModalityU2Stream(
        task=task,
        label=task,
        factories={r: (lambda r=r: _memory_rows(task, r)) for r in range(ranks)},
        ranks=ranks,
        trace_dir=trace_dir,
    )


def _two_tasks(trace_dir, ranks=2):
    return ms.CombinedStream(
        [_memory_stream(t, trace_dir, ranks) for t in ("alm_core", "scits_qa")]
    )


def _feed(stream, plan, start=0):
    """Load every planned record from window ``start`` on, in plan order; slot -> answer."""
    return {r.slot: stream.load(r)["answer"] for r in plan.records if r.window >= start}


def _windows(path):
    return [json.loads(line)["window"] for line in path.read_text().splitlines()]


def test_a_fresh_run_starts_every_stream_whatever_window_its_first_record_has(tmp_path):
    plan = _plan_of(["alm_core", "scits_qa", "alm_core", "scits_qa"])
    # Without the start window (no begin) a rank's first record stands in for it, so a task
    # that first appears at window 1 looks like a resume without its trace.
    legacy = _two_tasks(tmp_path / "legacy")
    with pytest.raises(ValueError, match="rank 0 at window 1: u2_stream_scits_qa_rank0.jsonl"):
        _feed(legacy, plan)
    stream = _two_tasks(tmp_path / "trace")
    stream.begin(0, plan)  # what the trainer does before the first load of a fresh run
    answers = _feed(stream, plan)
    assert answers[(1, 0, 0)] == "a0" and answers[(3, 0, 1)] == "a1"
    late = tmp_path / "trace" / "u2_stream_scits_qa_rank0.jsonl"
    assert _windows(late) == [1, 3]
    # A second fresh run in the same directory truncates the old files: same rows, same traces.
    before = {path.name: path.read_text() for path in (tmp_path / "trace").iterdir()}
    again = _two_tasks(tmp_path / "trace")
    again.begin(0, plan)
    assert _feed(again, plan) == answers
    assert {path.name: path.read_text() for path in (tmp_path / "trace").iterdir()} == before


def _texts(trace_dir):
    return {path.name: path.read_text() for path in sorted(Path(trace_dir).iterdir())}


def test_a_resume_allows_a_missing_trace_only_before_the_task_first_appears(tmp_path):
    plan = _plan_of(["alm_core", "alm_core", "scits_qa", "alm_core", "scits_qa"])
    straight = _two_tasks(tmp_path / "trace")
    straight.begin(0, plan)
    answers = _feed(straight, plan)
    # Resume at 2: scits_qa has no record before window 2, so its traces may be missing.
    for path in (tmp_path / "trace").glob("u2_stream_scits_qa_rank*.jsonl"):
        path.unlink()
    resumed = _two_tasks(tmp_path / "trace")
    resumed.begin(2, plan)
    assert _feed(resumed, plan, start=2) == {s: a for s, a in answers.items() if s[0] >= 2}
    # Resume at 3: the plan gave scits_qa rank 1 a record at window 2, so its trace is needed.
    # begin refuses it before any row is read, although scits_qa next loads at window 4.
    (tmp_path / "trace" / "u2_stream_scits_qa_rank1.jsonl").unlink()
    before = _texts(tmp_path / "trace")
    refused = _two_tasks(tmp_path / "trace")
    with pytest.raises(
        ValueError,
        match="cannot resume rank 1 at window 3: u2_stream_scits_qa_rank1.jsonl is missing",
    ):
        refused.begin(3, plan)
    assert _texts(tmp_path / "trace") == before


def test_a_resume_checks_the_kept_entries_against_the_plan(tmp_path):
    plan = _plan_of(["alm_core", "alm_core", "scits_qa", "alm_core"])
    straight = _two_tasks(tmp_path / "trace")
    straight.begin(0, plan)
    later = {s: a for s, a in _feed(straight, plan).items() if s[0] >= 2}
    # A trace left by another run for a rank with no record before the start window is replaced.
    stale = tmp_path / "trace" / "u2_stream_scits_qa_rank0.jsonl"
    stale.write_text(json.dumps({"window": 0, "chain": "x"}) + "\n")
    resumed = _two_tasks(tmp_path / "trace")
    resumed.begin(2, plan)
    assert _feed(resumed, plan, start=2) == later
    assert _windows(stale) == [2]
    # A trace cut short before the start window is refused rather than replayed out of step.
    alm = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    assert _windows(alm) == [0, 1, 3]
    lines = alm.read_text().splitlines(keepends=True)
    alm.write_text(lines[0])
    with pytest.raises(
        ValueError,
        match="window 2: u2_stream_alm_core_rank0.jsonl lacks 1 of the plan's 2 records of "
        "this stream and rank before that window and holds 0 others",
    ):
        _two_tasks(tmp_path / "trace").begin(2, plan)
    # So is one that lost its first entry: the kept entries must start at position 1.
    alm.write_text("".join(lines[1:]))
    with pytest.raises(
        ValueError, match="u2_stream_alm_core_rank0.jsonl breaks at stream position 1"
    ):
        _two_tasks(tmp_path / "trace").begin(2, plan)


def test_begin_checks_every_rank_of_every_task_and_lists_each_problem(tmp_path):
    # scits_qa appears only in window 0, so a resume at 3 never loads it again: until begin
    # checked every rank, its bad traces went unnoticed.
    plan = _plan_of(["scits_qa", "alm_core", "alm_core", "alm_core"])
    straight = _two_tasks(tmp_path / "trace")
    straight.begin(0, plan)
    _feed(straight, plan)
    trace = tmp_path / "trace"
    (trace / "u2_stream_scits_qa_rank0.jsonl").unlink()
    alm = trace / "u2_stream_alm_core_rank1.jsonl"
    alm.write_text(alm.read_text().splitlines(keepends=True)[0])
    before = _texts(trace)
    with pytest.raises(ValueError) as refused:
        _two_tasks(trace).begin(3, plan)
    message = str(refused.value)
    assert "rank 0 at window 3: u2_stream_scits_qa_rank0.jsonl is missing" in message
    assert "rank 1 at window 3: u2_stream_alm_core_rank1.jsonl lacks 1 of the plan's 2" in message
    assert message.count("cannot resume") == 2
    assert _texts(trace) == before  # nothing was read or rewritten
    # One stream object checks the files of every rank, not only the ranks it will load, so
    # every process of a run reaches the same verdict.
    single = _memory_stream("scits_qa", trace)
    with pytest.raises(ValueError, match="scits_qa_rank0.jsonl is missing"):
        single.begin(1, plan)


def test_a_resume_refuses_a_trace_that_lost_a_replaced_row(tmp_path):
    plan = _plan_of(["alm_core"] * 3, ranks=1)
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    stream.begin(0, plan)
    stream.load(plan.record_at(0, 0, 0))
    stream.replace(plan.record_at(0, 0, 0), "over_positions")
    stream.load(plan.record_at(1, 0, 0))
    path = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    # Without the replacement entry the plan's slots are still all there, but a replay would
    # skip one row too few and serve window 1 the wrong row.
    path.write_text(lines[0] + lines[2])
    with pytest.raises(ValueError, match="rank0.jsonl breaks at stream position 2"):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, plan)
    # An edited fingerprint breaks the chain hash.
    first = json.loads(lines[0])
    path.write_text(json.dumps({**first, "fingerprint": "0" * 32}) + "\n" + "".join(lines[1:]))
    with pytest.raises(ValueError, match="rank0.jsonl breaks at stream position 1"):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, plan)


def test_a_resume_checks_the_replacement_chain(tmp_path):
    # Row a0 of window 0 is replaced by a1; window 1 serves a2. The chain hash covers the
    # fingerprints only, so edits of ``replaces`` or ``rejected`` keep it whole: the replacement
    # chain check catches them.
    plan = _plan_of(["alm_core"] * 3, ranks=1)
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    stream.begin(0, plan)
    stream.load(plan.record_at(0, 0, 0))
    stream.replace(plan.record_at(0, 0, 0), "over_positions")
    stream.load(plan.record_at(1, 0, 0))
    path = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    whole = path.read_text()
    entries = [json.loads(line) for line in whole.splitlines()]

    def refused(edited, match):
        path.write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in edited))
        with pytest.raises(ValueError, match=match):
            _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, plan)

    first, replacement, later = entries
    position = "rank0.jsonl breaks at stream position"
    # A replacement that holds another row's fingerprint, or that does not follow its row.
    refused(
        [first, {**replacement, "replaces": "0" * 32}, later],
        f"{position} 2: its replacement entry does not come right after the row it replaces",
    )
    refused(
        [first, replacement, {**later, "replaces": replacement["fingerprint"]}],
        f"{position} 3: its replacement entry does not come right after",
    )
    # A second row for one slot that is not marked as a replacement.
    unmarked = {key: value for key, value in replacement.items() if key != "replaces"}
    refused([first, unmarked, later], f"{position} 2: a second row for the slot")
    # Running rejected counts that do not grow by one at the replacement, or change elsewhere.
    refused(
        [first, {**replacement, "rejected": {"over_positions": 2}}, later],
        f"{position} 2: its running rejected counts do not follow",
    )
    dropped = {key: value for key, value in later.items() if key != "rejected"}
    refused([first, replacement, dropped], f"{position} 3: its running rejected counts")
    refused(
        [first, {**replacement, "rejected": ["over_positions"]}, later],
        f"{position} 2: its rejected counts are not a mapping",
    )
    # The file as written resumes, and window 2 gets the next row.
    path.write_text(whole)
    resumed = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    resumed.begin(2, plan)
    assert resumed.load(plan.record_at(2, 0, 0))["answer"] == "a3"


def test_a_resume_checks_the_saved_stream_cursors(tmp_path):
    # Window 1's row a1 is replaced by a2: the replacement is the last entry before window 2.
    plan = _plan_of(["alm_core"] * 3, ranks=1)
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    stream.begin(0, plan)
    name = "u2_stream_alm_core_rank0.jsonl"
    assert stream.cursors(0) == {name: {"rows": 0, "chain": ""}}  # a fresh run, no row yet
    stream.load(plan.record_at(0, 0, 0))
    stream.load(plan.record_at(1, 0, 0))
    stream.replace(plan.record_at(1, 0, 0), "over_positions")
    path = tmp_path / "trace" / name
    whole = path.read_text()
    lines = whole.splitlines(keepends=True)
    cursors = stream.cursors(0)  # what the checkpoint at window 2 saves
    assert cursors == {name: {"rows": 3, "chain": json.loads(lines[-1])["chain"]}}
    # Without its last entry the plan's slots are all still there, so a check of the slots
    # alone resumes, skips one row too few and serves the used replacement a2 again.
    path.write_text("".join(lines[:2]))
    blind = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    blind.begin(2, plan)
    assert blind.load(plan.record_at(2, 0, 0))["answer"] == "a2"
    # The saved cursor catches it, before any row is read or the file is rewritten.
    path.write_text("".join(lines[:2]))
    with pytest.raises(
        ValueError,
        match=f"cannot resume rank 0 at window 2: {name}: its entries before that window end at "
        r"stream position 2 \(chain [0-9a-f]{8}\), but the checkpoint saved this stream at "
        r"position 3 \(chain [0-9a-f]{8}\)",
    ):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, plan, cursors)
    assert path.read_text() == "".join(lines[:2])
    # A cursor the checkpoint lacks is refused too; the cursors need the plan.
    with pytest.raises(ValueError, match=f"{name}: the checkpoint holds no stream cursor"):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, plan, {})
    with pytest.raises(ValueError, match="need the run's plan"):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(2, None, cursors)
    # The whole file matches its cursor and resumes at the right row.
    path.write_text(whole)
    resumed = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    resumed.begin(2, plan, cursors)
    assert resumed.cursors(0) == cursors  # not loaded yet: where its kept entries end
    assert resumed.load(plan.record_at(2, 0, 0))["answer"] == "a3"
    assert resumed.cursors(0)[name]["rows"] == 4


def test_every_process_checks_the_cursors_of_every_rank_and_task(tmp_path):
    plan = _plan_of(["alm_core", "scits_qa", "alm_core"])
    straight = _two_tasks(tmp_path / "trace")
    straight.begin(0, plan)
    _feed(straight, plan)
    # The checkpoint at window 2: the cursors of both ranks and tasks, one mapping per rank.
    resumed = _two_tasks(tmp_path / "trace")
    resumed.begin(2, plan)
    saved = {rank: resumed.cursors(rank) for rank in (0, 1)}
    assert sorted(saved[1]) == ["u2_stream_alm_core_rank1.jsonl", "u2_stream_scits_qa_rank1.jsonl"]
    cursors = {**saved[0], **saved[1]}
    _two_tasks(tmp_path / "trace").begin(2, plan, cursors)
    # A cursor of rank 1 that does not match its file stops a stream object that would only
    # load rank 0, so every process reaches the same verdict.
    wrong = {**cursors, "u2_stream_scits_qa_rank1.jsonl": {"rows": 2, "chain": "0" * 32}}
    with pytest.raises(ValueError) as refused:
        _memory_stream("scits_qa", tmp_path / "trace").begin(2, plan, wrong)
    assert "rank 1 at window 2: u2_stream_scits_qa_rank1.jsonl: its entries before" in str(
        refused.value
    )
    with pytest.raises(ValueError, match="rank must be an integer"):
        resumed.cursors(2)


def test_a_resume_drops_a_last_line_cut_short_and_refuses_other_damage(tmp_path):
    plan = _plan_of(["alm_core"] * 4, ranks=1)
    straight = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    straight.begin(0, plan)
    answers = _feed(straight, plan)
    path = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    whole = path.read_text()
    # A crash while the entry of window 3 was written: a last line with no newline.
    path.write_text(whole + '{"window": 3, "micro')
    resumed = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    resumed.begin(3, plan)
    assert resumed.load(plan.record_at(3, 0, 0))["answer"] == answers[(3, 0, 0)]
    assert _windows(path) == [0, 1, 2, 3]
    assert [item.name for item in path.parent.iterdir()] == [path.name]  # no temporary file
    # A damaged line elsewhere is not a crash's last write: refused.
    lines = whole.splitlines(keepends=True)
    path.write_text(lines[0] + "not json\n" + "".join(lines[1:]))
    with pytest.raises(ValueError, match="rank0.jsonl line 2 is not a stream entry"):
        _memory_stream("alm_core", tmp_path / "trace", ranks=1).begin(3, plan)


def test_a_failed_rewrite_leaves_the_trace_whole(tmp_path, monkeypatch):
    from src.data import tulu3_u2_stream as ts

    plan = _plan_of(["alm_core"] * 3, ranks=1)
    straight = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    straight.begin(0, plan)
    _feed(straight, plan)
    path = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    whole = path.read_text()

    def crash(*args, **kwargs):
        raise OSError("node lost")

    monkeypatch.setattr(ts.os, "replace", crash)
    resumed = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    resumed.begin(1, plan)
    with pytest.raises(OSError, match="node lost"):
        resumed.load(plan.record_at(1, 0, 0))
    assert path.read_text() == whole  # the resume can be tried again
    assert [item.name for item in path.parent.iterdir()] == [path.name]


def test_the_streams_need_one_lane_per_rank(tmp_path):
    from src.data import replay_trace as rt
    from src.data import tulu3_u2_stream as ts

    # per_rank_batch 2 on two ranks: a microbatch of four lanes, two per rank. Lanes 0 and 2
    # share rank stream 0 but train on ranks 0 and 1, so two processes would read the same
    # rows and write one trace file.
    records = _plan_of(["alm_core"], ranks=4).records
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=2)
    views = rt.contiguous_reshard(records, 2)
    assert [[stream._rank_of(record) for record in view] for view in views] == [[0, 1], [0, 1]]
    config = SimpleNamespace(ranks=2, per_rank_batch=2, output_dir=str(tmp_path), options={})
    with pytest.raises(ValueError, match="per_rank_batch is 2, but the U2 data streams"):
        ms.stream_from_options({"alm_core": {}}, config)
    with pytest.raises(ValueError, match="per_rank_batch is 2, but the U2 data streams"):
        ts.stream_from_options({"root": str(tmp_path)}, config)
    config.options = {"native_streams": {"alm_core": {}}}
    with pytest.raises(bt.BackendTrainError, match="need per_rank_batch 1"):
        bt.build_provider(config)


def test_a_rejected_row_is_replaced_by_the_next_row_and_replayed(tmp_path):
    plan = _plan_of(["alm_core"] * 3, ranks=1)
    stream = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    stream.begin(0, plan)
    first = plan.record_at(0, 0, 0)
    assert stream.load(first)["answer"] == "a0"
    replacement = stream.replace(first, "over_positions")
    assert replacement["answer"] == "a1" and replacement["example_id"] == first.example_id
    assert stream.load(plan.record_at(1, 0, 0))["answer"] == "a2"
    assert stream.skip_counts() == {"over_positions": 1}
    path = tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(e["window"], e["position"]) for e in entries] == [(0, 1), (0, 2), (1, 3)]
    assert entries[1]["replaces"] == entries[0]["fingerprint"] and "replaces" not in entries[2]
    assert "rejected" not in entries[0]
    assert entries[1]["rejected"] == entries[2]["rejected"] == {"over_positions": 1}
    # A resume replays both rows of window 0 (one per entry) and keeps the count.
    resumed = _memory_stream("alm_core", tmp_path / "trace", ranks=1)
    resumed.begin(1, plan)
    assert resumed.load(plan.record_at(1, 0, 0))["answer"] == "a2"
    assert resumed.skip_counts() == {"over_positions": 1}
    # Only the row a rank served last can be replaced, and the reason must be a tag.
    with pytest.raises(ValueError, match="served no row at window 0 microbatch 0 lane 0"):
        resumed.replace(first, "over_positions")
    with pytest.raises(ValueError, match="reason"):
        resumed.replace(plan.record_at(1, 0, 0), " ")
    combined = ms.CombinedStream([resumed])
    assert combined.replace(plan.record_at(1, 0, 0), "over_positions")["answer"] == "a3"
    assert combined.skip_counts() == {"over_positions": 2}
