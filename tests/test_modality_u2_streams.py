"""U2 streams for the modality tasks: ALM core, SciTS QA and KEGG QA (synthetic fixtures)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src.data import alm_u2_stream as alm
from src.data import kegg_u2_stream as kegg
from src.data import modality_u2_streams as ms
from src.data import scits_u2_stream as scits
from src.training import backend_train as bt

CHECKPOINT = "a" * 64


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


def test_scits_row_shape():
    rows = list(_scits([_sample(1)]))
    assert len(rows) == 1
    row = rows[0]
    assert row["user"] == "Question: what is trend 1?" and row["answer"] == "up 1"
    (spec,) = row["observations"]
    assert spec["modality"] == "time_series" and spec["turn"] == 0
    assert spec["input"].shape == (1, 8, 2) and spec["input"].dtype == torch.float32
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
    assert [r["answer"] for r in rows] == ["up 0", "up 5"]
    assert dataset.skipped["too_many_rows"] == 1
    assert dataset.skipped["no_answer"] == 1
    assert dataset.skipped["marker"] == 1
    assert dataset.skipped["too_long_text"] == 1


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
