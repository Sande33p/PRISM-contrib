"""Tests for the per-task split resolvers (``src/data/split_resolvers.py``).

Fixture coverage only: every data tree is synthetic and built in ``tmp_path``
to the layout the PR #21 loaders read. The real releases are checked on
Aurora. Expected IDs, groups, digests and statistics come from independent
computations here (``hashlib``, ``json`` and the ``statistics`` module), never
from the code under test.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import random
import re
import statistics
import sys
import tarfile
from pathlib import Path

import pytest
from src.data import split_manifest as sm
from src.data import split_resolvers as sr

RELEASE = "pr21@392444b"
REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- oracles


def _canon(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _sha(value: object) -> str:
    return hashlib.sha256(_canon(value)).hexdigest()


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _eid(task: str, *parts: object) -> str:
    return f"{task}:{_sha(['example', task, *parts])[:24]}"


def _gid(namespace: str, *parts: object) -> str:
    return f"{namespace}:{_sha(['group', namespace, *parts])[:24]}"


def _fp(namespace: str, payload: object) -> str:
    return f"{namespace}:{_sha(['fingerprint', namespace, payload])[:24]}"


def _split_digest_of_file(path: Path) -> str:
    """Digest of a manifest file's body with its statistics emptied."""
    body = json.loads(path.read_text(encoding="utf-8"))
    body.pop("digest")
    body["statistics"] = []
    return _sha(body)


def _manifest(resolution: sr.TaskResolution) -> sm.SplitManifest:
    return sm.SplitManifest(
        release=RELEASE,
        sources=resolution.sources,
        tasks=(resolution.entry,),
        records=resolution.records,
        exclusions=resolution.exclusions,
        corrections=resolution.corrections,
        statistics=resolution.statistics,
    )


def _run_builder(tmp_path: Path, argv: list[str], environ: dict[str, str]):
    from tools import build_split_manifest as builder

    out, summary = tmp_path / "out" / "manifest.json", tmp_path / "out" / "summary.json"
    base = ["--release", RELEASE, "--out", str(out), "--summary", str(summary)]
    code = builder.main([*base, *argv], environ=environ)
    return code, out, summary


def _ctx(task: str, root: Path | None, **kwargs) -> sr.ResolveContext:
    return sr.ResolveContext(task, RELEASE, root, **kwargs)


# ----------------------------------------------------------------------------- DREAM

PINNED_MEAN, PINNED_STD = 11.146762, 2.370940
# mean +/- std, twice: the population mean and standard deviation are the pins.
DREAM_TRAIN = [
    ("ACGTACGT", f"{PINNED_MEAN - PINNED_STD:.6f}"),
    ("TTGACCAA", f"{PINNED_MEAN + PINNED_STD:.6f}"),
    ("GGGCCCAA", f"{PINNED_MEAN - PINNED_STD:.6f}"),
    ("CATCATCA", f"{PINNED_MEAN + PINNED_STD:.6f}"),
]
# Extreme held-out values: a refit that touched them would miss the pins.
DREAM_VAL = [("AAAACCCC", "100.0"), ("CCCCGGGG", "-50.0")]
DREAM_TEST = [("GTGTGTGT", "75.5"), ("ACACACAC", "0.25"), ("TGCATGCA", "33.0")]


def _write_dream(root: Path, *, train=DREAM_TRAIN, val=DREAM_VAL, test=DREAM_TEST, extra=""):
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "train.txt": train,
        "val.txt": val,
        "filtered_test_data_with_MAUDE_expression.txt": test,
    }
    for name, rows in files.items():
        if rows is None:
            continue
        lines = [f"{seq}\t{value}" for seq, value in rows]
        text = "\n".join(lines) + "\n"
        if name == "train.txt":
            text += extra
        (root / name).write_text(text, encoding="utf-8")
    return root


def _dream_lines(rows) -> dict[int, tuple[str, str]]:
    return {n: row for n, row in enumerate(rows, 1)}


def test_pinned_dream_statistics_match_the_pr21_model_config():
    text = (REPO / "src/conf/model/prism_olmo_1b_omnimodal.yaml").read_text(encoding="utf-8")
    block = re.search(r"\n  dna_expression:\n((?:    .*\n)+)", text)
    assert block is not None
    pins = dict(re.findall(r"(target_mean|target_std): ([0-9.]+)", block.group(1)))
    assert pins == {"target_mean": "11.146762", "target_std": "2.370940"}
    pinned = sr.PINNED_STATISTICS["dream_expr"]["target_standardization"]
    assert pinned == {k: float(v) for k, v in pins.items()}


def test_dream_resolves_official_files_and_refits_on_training_rows_only(tmp_path):
    root = _write_dream(tmp_path / "dream", extra="\nNOVALUEROW\n")
    resolution = sr.resolve_dream_expr(_ctx("dream_expr", root))
    manifest = _manifest(resolution)
    entry = manifest.task_entry("dream_expr")
    assert entry.status == "ready"
    assert entry.validation.kind == "official_split"
    assert [(p.role, p.split) for p in entry.partitions] == [
        ("train", "train"),
        ("validation", "val"),
        ("final_eval", "test"),
    ]
    for split, role, rows in (
        ("train", "train", DREAM_TRAIN),
        ("val", "validation", DREAM_VAL),
        ("test", "final_eval", DREAM_TEST),
    ):
        lines = _dream_lines(rows)
        assert manifest.example_ids("dream_expr", role) == tuple(
            sorted(_eid("dream_expr", split, n) for n in lines)
        )
        for n, (seq, value) in lines.items():
            record = manifest.record(_eid("dream_expr", split, n))
            assert record.parent_id == _gid("dream_sequence", seq)
            assert record.source_digest == _text_sha(seq)
            assert record.target_digest == _text_sha(value)
            assert (record.shard_key, record.row_key) == (
                sr.DREAM_FILES[split],
                f"line:{n}",
            )
    # The blank line is skipped; the line without a value is an exclusion.
    no_value_line = len(DREAM_TRAIN) + 2
    assert [(e.example_id, e.code) for e in manifest.exclusions] == [
        (_eid("dream_expr", "train", no_value_line), "dream_line_no_value")
    ]
    files = sorted(
        (name, hashlib.sha256((root / name).read_bytes()).hexdigest())
        for name in sr.DREAM_FILES.values()
    )
    assert manifest.sources == (sm.SourceRevision("dream", "sha256:" + _sha(files)),)

    (fit,) = resolution.fits
    train_ids = {_eid("dream_expr", "train", n) for n in _dream_lines(DREAM_TRAIN)}
    assert set(fit.fit_ids) == train_ids
    values = [float(v) for _, v in DREAM_TRAIN]
    assert fit.refit["target_mean"] == pytest.approx(statistics.fmean(values), rel=1e-12)
    assert fit.refit["target_std"] == pytest.approx(statistics.pstdev(values), rel=1e-12)
    check = sr.check_fit(manifest, fit)
    assert (check.status, check.code, check.n_examples) == ("pass", "pinned_values_match", 4)
    assert check.fit_ids_digest == _sha(["fit", manifest.digest, "dream_expr", sorted(train_ids)])
    assert check.max_abs_error < 1e-6


def test_dream_statistics_fail_when_the_training_split_disagrees_with_the_pins(tmp_path):
    train = [("ACGTACGT", "1.0"), ("TTGACCAA", "2.0"), ("GGGCCCAA", "4.0")]
    root = _write_dream(tmp_path / "dream", train=train)
    resolution = sr.resolve_dream_expr(_ctx("dream_expr", root))
    check = sr.check_fit(_manifest(resolution), resolution.fits[0])
    assert (check.status, check.code) == ("fail", "pinned_value_mismatch")
    assert check.max_abs_error == pytest.approx(PINNED_MEAN - statistics.fmean([1.0, 2.0, 4.0]))


def test_a_refit_on_held_out_rows_is_refused_as_a_leak(tmp_path):
    root = _write_dream(tmp_path / "dream")
    resolution = sr.resolve_dream_expr(_ctx("dream_expr", root))
    manifest = _manifest(resolution)
    leaked = sr.FitStatistic(
        "dream_expr",
        "target_standardization",
        (*resolution.fits[0].fit_ids, _eid("dream_expr", "test", 1)),
        resolution.fits[0].refit,
        resolution.fits[0].pinned,
    )
    with pytest.raises(sm.SplitLeakError, match="final_eval row"):
        sr.check_fit(manifest, leaked)


def test_dream_missing_training_file_blocks_train_and_its_statistic(tmp_path):
    root = _write_dream(tmp_path / "dream", train=None)
    resolution = sr.resolve_dream_expr(_ctx("dream_expr", root))
    manifest = _manifest(resolution)
    entry = manifest.task_entry("dream_expr")
    assert entry.status == "blocked"
    assert [(role, b.code) for role, b in entry.blockers] == [
        ("train", "dream_training_file_missing")
    ]
    assert manifest.records_for("dream_expr", "train") == ()
    with pytest.raises(sm.SplitBlockedError, match="dream_training_file_missing"):
        manifest.example_ids("dream_expr", "train")
    assert manifest.final_eval_ids("dream_expr") == tuple(
        sorted(_eid("dream_expr", "test", n) for n in _dream_lines(DREAM_TEST))
    )
    assert resolution.fits == ()
    assert [(s.status, s.code) for s in manifest.statistics] == [
        ("blocked", "training_split_blocked")
    ]


@pytest.mark.parametrize(
    ("make_root", "code"),
    [
        (lambda tmp: tmp / "absent", "data_root_missing"),
        (lambda tmp: _write_dream(tmp / "d", train=[("ACGT", "1.5"), ("ACGA", "n/a")]), None),
    ],
)
def test_dream_unusable_inputs_are_blocked_never_empty(tmp_path, make_root, code):
    resolution = sr.resolve_dream_expr(_ctx("dream_expr", make_root(tmp_path)))
    manifest = _manifest(resolution)
    blockers = dict(manifest.task_entry("dream_expr").blockers)
    if code == "data_root_missing":
        assert {b.code for b in blockers.values()} == {"data_root_missing"}
        assert set(blockers) == {"train", "final_eval"}
    else:
        assert blockers["train"].code == "dream_unparseable_row"
        assert blockers["train"].detail == "train.txt line 2: the expression value is not a number"
        assert str(tmp_path) not in json.dumps(sm.public_view(manifest))


def test_dream_sequences_shared_across_splits_are_reported_as_parent_overlaps(tmp_path):
    test = [*DREAM_TEST, DREAM_TRAIN[1]]
    root = _write_dream(tmp_path / "dream", test=test)
    manifest = _manifest(sr.resolve_dream_expr(_ctx("dream_expr", root)))
    overlaps = sm.check_disjointness(manifest)
    assert [(o.kind, o.key) for o in overlaps] == [
        ("parent", _gid("dream_sequence", DREAM_TRAIN[1][0]))
    ]
    members = set(overlaps[0].example_ids)
    assert members == {_eid("dream_expr", "train", 2), _eid("dream_expr", "test", len(test))}


def test_builder_records_the_dream_statistic_check_bound_to_the_split_digest(tmp_path, capsys):
    root = _write_dream(tmp_path / "dream")
    code, out, summary = _run_builder(
        tmp_path, ["--tasks", "dream_expr"], {"PRISM_DREAM_ROOT": str(root)}
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    (check,) = manifest.statistics
    train_ids = sorted(_eid("dream_expr", "train", n) for n in _dream_lines(DREAM_TRAIN))
    split_digest = _split_digest_of_file(out)
    assert manifest.split_digest == split_digest != manifest.digest
    assert (check.status, check.fit_ids_digest) == (
        "pass",
        _sha(["fit", split_digest, "dream_expr", train_ids]),
    )
    # A consumer can re-run the training-only check on the loaded manifest.
    assert sm.assert_training_only(manifest, "dream_expr", train_ids) == check.fit_ids_digest
    assert "statistic dream_expr/target_standardization: pass" in capsys.readouterr().out
    text = summary.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "ACGTACGT" not in text


# ----------------------------------------------------------------------------- SciTS


def _wds_tar(path: Path, samples: dict[str, dict[str, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for key, members in samples.items():
            for extension, data in members.items():
                info = tarfile.TarInfo(f"{key}.{extension}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def _scits_samples(
    rng: random.Random, task_id: str, ids: range, origins: dict[int, str], numerical: bool
) -> dict[str, dict[str, bytes]]:
    samples = {}
    for i in ids:
        key = f"{task_id}__{i}"
        meta = {"source_path": origins.get(i, f"series/{task_id}_{i}.npy"), "id": i}
        meta |= {"task_id": task_id, "gt_result": f"answer-{key}"}
        members = {
            "ts.npy": rng.randbytes(32),
            "text": f"question about {key}".encode(),
            "meta.json": json.dumps(meta).encode(),
        }
        if numerical:
            members["gt_ts.npy"] = rng.randbytes(16)
        samples[key] = members
    return samples


def _write_scits_task(root: Path, sub: str, train: list[dict], val: list[dict]) -> dict:
    """Write one split_scits_tasks.py task directory; return its manifest.json."""
    task_dir = root / sub
    listed: dict[str, list[dict]] = {"shards": [], "val_shards": []}
    for subdir, shards in (("shards", train), ("val_shards", val)):
        for i, samples in enumerate(shards):
            name = f"scits-{sub}-{i:06d}.tar"
            _wds_tar(task_dir / subdir / name, samples)
            size = (task_dir / subdir / name).stat().st_size
            listed[subdir].append({"name": name, "samples": len(samples), "size_bytes": size})
    manifest = {
        "dataset": f"scits_{sub}",
        # split_scits_tasks.py records where it read from; it must never be copied.
        "source": str(root.parent / "scits-source-release"),
        "shards": listed["shards"],
        "val_shards": listed["val_shards"],
        "train_samples": sum(len(s) for s in train),
        "val_samples": sum(len(s) for s in val),
    }
    (task_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _scits_release(root: Path) -> dict[str, dict]:
    """Text and numerical tasks; text val sample 1 shares its series with numerical train 0."""
    rng = random.Random(20261230)
    shared = {1: "series/shared.npy"}
    text = {
        "train": [
            _scits_samples(rng, "qa01", range(0, 3), {}, False),
            _scits_samples(rng, "qa01", range(3, 5), {}, False),
        ],
        "val": [_scits_samples(rng, "qa01", range(5, 7), {6: "series/shared.npy"}, False)],
    }
    numerical = {
        "train": [_scits_samples(rng, "fc01", range(0, 3), {0: shared[1]}, True)],
        "val": [_scits_samples(rng, "fc01", range(3, 5), {}, True)],
    }
    _write_scits_task(root, "text", text["train"], text["val"])
    _write_scits_task(root, "numerical", numerical["train"], numerical["val"])
    return {"scits_qa": text, "scits_forecast": numerical}


def _keys(shards: list[dict]) -> list[str]:
    return [key for samples in shards for key in samples]


def test_scits_tasks_resolve_independently_with_exhaustive_final_eval_ids(tmp_path, capsys):
    root = tmp_path / "scits"
    release = _scits_release(root)
    code, out, summary = _run_builder(
        tmp_path, ["--tasks", "scits_qa,scits_forecast"], {"PRISM_SCITS_ROOT": str(root)}
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    for task, splits in release.items():
        entry = manifest.task_entry(task)
        assert [(p.role, p.split, p.ready) for p in entry.partitions] == [
            ("train", "train", True),
            ("final_eval", "val", True),
        ]
        assert entry.validation.kind == "fixed_final_checkpoint"
        assert manifest.example_ids(task, "train") == tuple(
            sorted(_eid(task, "train", k) for k in _keys(splits["train"]))
        )
        assert manifest.final_eval_ids(task) == tuple(
            sorted(_eid(task, "val", k) for k in _keys(splits["val"]))
        )
        for split in ("train", "val"):
            for samples in splits[split]:
                for key, members in samples.items():
                    record = manifest.record(_eid(task, split, key))
                    origin = json.loads(members["meta.json"])["source_path"]
                    assert record.parent_id == _gid("scits_series", origin)
                    series = hashlib.sha256(members["ts.npy"]).hexdigest()
                    assert set(record.fingerprints) == {
                        _fp("scits_series_bytes", series),
                        _fp("scits_key", key),
                    }
    assert {s.name for s in manifest.sources} == {"scits_text", "scits_numerical"}
    # The series shared by text val and numerical train is reported across tasks.
    overlaps = sm.check_disjointness(manifest)
    assert [(o.kind, o.key) for o in overlaps] == [
        ("parent", _gid("scits_series", "series/shared.npy"))
    ]
    assert set(overlaps[0].example_ids) == {
        _eid("scits_qa", "val", "qa01__6"),
        _eid("scits_forecast", "train", "fc01__0"),
    }
    # Deterministic: a rebuild from the same release is byte-identical.
    assert (
        _run_builder(
            tmp_path, ["--tasks", "scits_qa,scits_forecast"], {"PRISM_SCITS_ROOT": str(root)}
        )[0]
        == 0
    )
    assert "unchanged manifest.json" in capsys.readouterr().out
    for path in (out, summary):
        text = path.read_text(encoding="utf-8")
        assert "scits-source-release" not in text and str(tmp_path) not in text


def test_scits_final_eval_ids_are_finite_next_to_a_resampled_training_stream(tmp_path):
    root = tmp_path / "scits"
    release = _scits_release(root)
    resolution = sr.resolve_scits_qa(_ctx("scits_qa", root / "text"))
    manifest = _manifest(resolution)
    stream_dir, names = sr.scits_stream_shards(root / "text")
    assert stream_dir == root / "text" / "shards"
    pool = []
    for name in names:
        with tarfile.open(stream_dir / name) as archive:
            pool.extend((name, m.name.partition(".")[0]) for m in archive.getmembers())
    # A resampled stream draws with replacement and never ends ...
    rng = random.Random(7)
    draws = [rng.choice(pool) for _ in range(500)]
    train_ids = set(manifest.example_ids("scits_qa", "train"))
    assert {_eid("scits_qa", "train", key) for _, key in draws} <= train_ids
    # ... while final evaluation is a fixed, exhaustive list of every val sample.
    expected = sorted(_eid("scits_qa", "val", k) for k in _keys(release["scits_qa"]["val"]))
    assert list(manifest.final_eval_ids("scits_qa")) == expected
    assert not train_ids & set(expected)


def test_scits_missing_val_listing_blocks_final_eval_without_using_training_data(tmp_path):
    root = tmp_path / "scits"
    _scits_release(root)
    path = root / "text" / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["val_shards"]
    path.write_text(json.dumps(data), encoding="utf-8")
    manifest = _manifest(sr.resolve_scits_qa(_ctx("scits_qa", root / "text")))
    entry = manifest.task_entry("scits_qa")
    assert [(r, b.code) for r, b in entry.blockers] == [("final_eval", "scits_split_not_listed")]
    assert manifest.records_for("scits_qa", "final_eval") == ()
    with pytest.raises(sm.SplitBlockedError):
        manifest.final_eval_ids("scits_qa")
    assert len(manifest.example_ids("scits_qa", "train")) == 5


@pytest.mark.parametrize("case", ["heldout_copy", "extra_unlisted", "count_mismatch"])
def test_scits_training_stream_must_read_exactly_the_listed_training_shards(tmp_path, case):
    root = tmp_path / "scits"
    _scits_release(root)
    text = root / "text"
    if case == "heldout_copy":
        # A val shard copied into the training directory under a new name.
        source = text / "val_shards" / "scits-text-000000.tar"
        (text / "shards" / "scits-text-000099.tar").write_bytes(source.read_bytes())
        expected = ("train", "scits_stream_reads_heldout")
    elif case == "extra_unlisted":
        _wds_tar(text / "shards" / "scits-text-000050.tar", {"qa01__99": {"ts.npy": b"x"}})
        expected = ("train", "scits_stream_mismatch")
    else:
        data = json.loads((text / "manifest.json").read_text(encoding="utf-8"))
        data["val_shards"][0]["samples"] = 5
        (text / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        expected = ("final_eval", "scits_shard_count_mismatch")
    manifest = _manifest(sr.resolve_scits_qa(_ctx("scits_qa", text)))
    assert [(r, b.code) for r, b in manifest.task_entry("scits_qa").blockers] == [expected]
    # numerical is resolved on its own and is unaffected.
    numerical = _manifest(sr.resolve_scits_forecast(_ctx("scits_forecast", root / "numerical")))
    assert numerical.task_entry("scits_forecast").status == "ready"


def test_scits_local_manifest_selects_the_stream_shards(tmp_path):
    root = tmp_path / "scits"
    _scits_release(root)
    shards = root / "text" / "shards"
    (shards / "local_manifest.json").write_text(
        json.dumps({"shards": ["scits-text-000000.tar"]}), encoding="utf-8"
    )
    assert sr.scits_stream_shards(root / "text") == (shards, ("scits-text-000000.tar",))
    manifest = _manifest(sr.resolve_scits_qa(_ctx("scits_qa", root / "text")))
    assert [(r, b.code) for r, b in manifest.task_entry("scits_qa").blockers] == [
        ("train", "scits_stream_mismatch")
    ]


# ----------------------------------------------------------------------------- ALM

ORB_SHA = "5b8dcf334f0bd47a9a84b62f07cee1f819e2293cb665fe423213b23b5f9c3c49"
_NO_ROW_ID = object()


def _k(index: int) -> str:
    return f"{index:012d}"


def _shard(number: int) -> str:
    return f"shard-{number:06d}.tar"


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _npy(rows: int, dtype: str = "<f4") -> bytes:
    import numpy as np

    buffer = io.BytesIO()
    np.save(buffer, np.zeros((rows, 256), dtype=np.dtype(dtype)))
    return buffer.getvalue()


def _alm_bucket(bucket_dir: Path, splits: dict[str, list[list[dict]]]) -> None:
    """Write one ALM bucket as ``convert_alm_to_webdataset.py`` lays it out.

    Each split gets ``shard-%06d.tar`` files of ``{source, source_index,
    record}`` JSON members whose ``%012d`` keys count across the split, and the
    bucket gets a ``manifest.json`` listing every split and shard.
    """
    listing = {}
    for split, shards in splits.items():
        index, entries = 0, []
        for number, rows in enumerate(shards):
            members = {}
            for record in rows:
                sample = {"source": "fixture", "source_index": index, "record": record}
                members[_k(index)] = {"json": json.dumps(sample).encode("utf-8")}
                index += 1
            _wds_tar(bucket_dir / split / _shard(number), members)
            entries.append({"name": _shard(number), "samples": len(rows)})
        listing[split] = {"samples": index, "sources": {"fixture": index}, "shards": entries}
    bucket_dir.mkdir(parents=True, exist_ok=True)
    body = {"format": "alm-source-records-v1", "complete": True, "splits": listing}
    (bucket_dir / "manifest.json").write_text(json.dumps(body), encoding="utf-8")


def _orb_cache(
    cache_dir: Path,
    shard: Path,
    field: str,
    *,
    exclude: tuple[str, ...] = (),
    dtype: str = "<f4",
    reverse: bool = False,
    **overrides,
) -> None:
    """Write one source shard's OrbV3 cache as ``cache_orbv3_shard.py`` lays it out.

    Every kept member gets a zero ``[atoms, 256]`` array (two rows for a CIF,
    whose atoms the loader does not count). ``overrides`` replace manifest
    fields; ``reverse`` writes the feature members in reverse order.
    """
    members, atoms = {}, 0
    with tarfile.open(shard, "r") as archive:
        for member in archive:
            key = member.name[: -len(".json")]
            record = json.load(archive.extractfile(member))["record"]
            if key in exclude:
                continue
            rows = 2 if field == "cif_structure" else len(record[field]["elements"])
            members[key] = {"npy": _npy(rows, dtype)}
            atoms += rows
    if reverse:
        members = dict(reversed(list(members.items())))
    _wds_tar(cache_dir / "features.tar", members)
    body = {
        "format": "alm-orbv3-node-features-v1",
        "complete": True,
        "source_sha256": _file_sha(shard),
        "structure_field": field,
        "model": "orb_v3_direct_20_omat",
        "checkpoint_sha256": ORB_SHA,
        "feature_dtype": "float32",
        "feature_width": 256,
        "samples": len(members),
        "excluded": [{"key": key, "reason": "nonfinite_orb_features"} for key in exclude],
        "atoms": atoms,
        "features_sha256": _file_sha(cache_dir / "features.tar"),
    }
    body.update(overrides)
    (cache_dir / "manifest.json").write_text(json.dumps(body), encoding="utf-8")


def test_orb_checkpoint_pin_matches_the_pr21_config_and_builder_default():
    config = (REPO / "src" / "conf" / "config.yaml").read_text(encoding="utf-8")
    builder = (REPO / "src" / "data" / "omnimodal_builder.py").read_text(encoding="utf-8")
    pins = re.findall(r'orb_checkpoint_sha256:\s*"([0-9a-f]{64})"', config)
    pins += re.findall(r'^DEFAULT_ORB_SHA256 = "([0-9a-f]{64})"', builder, flags=re.M)
    assert pins == [ORB_SHA, ORB_SHA]
    assert sr.ORB_CHECKPOINT_SHA256 == ORB_SHA


# ALM Core ------------------------------------------------------------------------------


def _cif(name: str) -> str:
    return f"data_{name}\n_cell_length_a 4.0\n"


def _core_row(name: str, crystal: str | None = None) -> dict:
    return {"cif_structure": crystal or _cif(name), "description": f"a description of {name}"}


def _core_release(tmp_path: Path) -> tuple[Path, Path]:
    """ALM Core fixture: ``understanding/describe`` with four splits and two caches.

    Train shard 0 is cached with key 1 excluded; train shard 1 has no cache;
    validation is cached; test has no cache; ``unspecified`` is not mapped.
    """
    root, cache = tmp_path / "alm" / "understanding", tmp_path / "cache" / "understanding"
    describe = root / "describe"
    splits = {
        "train": [[_core_row(n) for n in ("c0", "c1", "c2")], [_core_row("c3"), _core_row("c4")]],
        "validation": [[_core_row("v0"), _core_row("v1")]],
        # s1 repeats c0's crystal text in another split.
        "test": [[_core_row("s0"), _core_row("s1", _cif("c0"))]],
        "unspecified": [[_core_row("u0"), _core_row("u1")]],
    }
    _alm_bucket(describe, splits)
    _alm_bucket(root / "property_apps", {"train": [[_core_row("p0")]]})  # not read by ALM Core
    for split, exclude in (("train", (_k(1),)), ("validation", ())):
        cache_dir = cache / "describe" / split / "shard-000000"
        _orb_cache(cache_dir, describe / split / _shard(0), "cif_structure", exclude=exclude)
    return root, cache


def _core_expected(split, role, shard, index, name, crystal=None, cached=False) -> tuple:
    row, key = _core_row(name, crystal), _k(index)
    return (
        _eid("alm_core", "describe", split, _shard(shard), key),
        role,
        f"describe/{split}/{_shard(shard)}",
        key,
        _gid("alm_cif", _sha(["alm_cif", row["cif_structure"]])),
        _sha(["alm_core_input", row["cif_structure"]]),
        _sha(["alm_core_target", row["description"]]),
        f"describe/{split}/shard-{shard:06d}/features.tar:{key}.npy" if cached else None,
    )


def _core_got(record: sm.SplitRecord) -> tuple:
    return (
        record.example_id,
        record.role,
        record.shard_key,
        record.row_key,
        record.parent_id,
        record.source_digest,
        record.target_digest,
        record.cache_key,
    )


def test_alm_core_maps_the_describe_splits_and_pairs_the_caches_exactly(tmp_path):
    root, cache = _core_release(tmp_path)
    resolution = sr.resolve_alm_core(_ctx("alm_core", root, cache_root=cache))
    entry = resolution.entry
    assert [(p.role, p.split, p.ready) for p in entry.partitions] == [
        ("train", "train", True),
        ("validation", "validation", True),
        ("final_eval", "test", True),
    ]
    assert entry.validation.kind == "official_split"
    assert sorted(_core_got(r) for r in resolution.records) == sorted(
        [
            _core_expected("train", "train", 0, 0, "c0", cached=True),
            _core_expected("train", "train", 0, 2, "c2", cached=True),
            _core_expected("validation", "validation", 0, 0, "v0", cached=True),
            _core_expected("validation", "validation", 0, 1, "v1", cached=True),
            _core_expected("test", "final_eval", 0, 0, "s0"),
            _core_expected("test", "final_eval", 0, 1, "s1", _cif("c0")),
        ]
    )

    def excluded(split, shard, index, code):
        return (_eid("alm_core", "describe", split, _shard(shard), _k(index)), split, code, None)

    assert sorted((x.example_id, x.split, x.code, x.related_id) for x in resolution.exclusions) == (
        sorted(
            [
                excluded("train", 0, 1, "alm_cache_excluded"),
                excluded("train", 1, 3, "alm_cache_unpaired_shard"),
                excluded("train", 1, 4, "alm_cache_unpaired_shard"),
                excluded("unspecified", 0, 0, "alm_split_not_used"),
                excluded("unspecified", 0, 1, "alm_split_not_used"),
            ]
        )
    )
    (note,) = resolution.notes
    assert note.startswith("alm_core test: 1 shard(s) have no OrbV3 cache")
    # The revision pins every release file read; the cache revision every cache file.
    describe, cached = root / "describe", cache / "describe"
    read = ["manifest.json", *(f"train/{_shard(n)}" for n in (0, 1))]
    read += ["validation/shard-000000.tar", "test/shard-000000.tar"]
    pinned = [
        f"{s}/shard-000000/{n}"
        for s in ("train", "validation")
        for n in ("manifest.json", "features.tar")
    ]
    (source,) = resolution.sources
    assert source.name == "alm_understanding_describe"
    assert source.revision == "sha256:" + _sha(
        sorted([f"describe/{n}", _file_sha(describe / n)] for n in read)
    )
    assert source.cache_revision == "sha256:" + _sha(
        sorted([f"describe/{n}", _file_sha(cached / n)] for n in pinned)
    )
    # The crystal shared by train and test is reported, never dropped.
    (overlap,) = sm.check_disjointness(_manifest(resolution))
    assert (overlap.kind, overlap.key, overlap.roles) == (
        "parent",
        _gid("alm_cif", _sha(["alm_cif", _cif("c0")])),
        ("train", "final_eval"),
    )
    assert set(overlap.example_ids) == {
        _eid("alm_core", "describe", "train", _shard(0), _k(0)),
        _eid("alm_core", "describe", "test", _shard(0), _k(1)),
    }


CACHE_DEFECTS = {
    "checkpoint": {"checkpoint_sha256": "0" * 64},
    "model": {"model": "orb_v3_conservative_inf_omat"},
    "structure_field": {"structure_field": "atoms"},
    "incomplete": {"complete": False},
    "source_digest": {"source_sha256": "f" * 64},
    "features_digest": {"features_sha256": "e" * 64},
    "sample_count": {"samples": 99},
    "atom_count": {"atoms": 99},
    "phantom_exclusion": {"exclude": (_k(7),)},
    "float64": {"dtype": "<f8"},
    "key_order": {"reverse": True},
}


@pytest.mark.parametrize("defect", sorted(CACHE_DEFECTS))
def test_alm_core_blocks_training_on_a_cache_the_loader_would_reject(tmp_path, defect):
    root, cache = _core_release(tmp_path)
    shard = root / "describe" / "train" / _shard(0)
    cache_dir = cache / "describe" / "train" / "shard-000000"
    _orb_cache(cache_dir, shard, "cif_structure", **CACHE_DEFECTS[defect])
    resolution = sr.resolve_alm_core(_ctx("alm_core", root, cache_root=cache))
    train = resolution.entry.partition("train")
    assert train is not None and train.blocker is not None
    assert train.blocker.code == "alm_cache_invalid"
    assert {r.role for r in resolution.records} == {"validation", "final_eval"}
    assert {x.split for x in resolution.exclusions} == {"unspecified"}
    assert _manifest(resolution).task_entry("alm_core").status == "blocked"


def _drop_train_caches(root: Path, cache: Path) -> None:
    (cache / "describe" / "train" / "shard-000000" / "manifest.json").unlink()


def _add_unlisted_shard(root: Path, cache: Path) -> None:
    _wds_tar(root / "describe" / "train" / _shard(9), {})


def _overstate_a_shard(root: Path, cache: Path) -> None:
    path = root / "describe" / "manifest.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["splits"]["train"]["shards"][0]["samples"] += 1
    body["splits"]["train"]["samples"] += 1
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        (_drop_train_caches, "alm_orb_cache_missing"),
        (_add_unlisted_shard, "alm_shards_mismatch"),
        (_overstate_a_shard, "alm_shard_count_mismatch"),
    ],
)
def test_alm_core_training_split_the_trainer_cannot_read_as_listed_is_blocked(
    tmp_path, damage, code
):
    root, cache = _core_release(tmp_path)
    damage(root, cache)
    resolution = sr.resolve_alm_core(_ctx("alm_core", root, cache_root=cache))
    blockers = _manifest(resolution).task_entry("alm_core").blockers
    assert [(role, b.code) for role, b in blockers] == [("train", code)]
    assert not [r for r in resolution.records if r.role == "train"]


def test_alm_core_needs_the_orb_cache_root_and_a_release_listing(tmp_path):
    root, cache = _core_release(tmp_path)
    unconfigured = sr.resolve_alm_core(_ctx("alm_core", root))
    assert {b.code for _, b in unconfigured.entry.blockers} == {"alm_orb_cache_not_configured"}
    assert [(p.role, p.split) for p in unconfigured.entry.partitions] == [
        ("train", "train"),
        ("final_eval", "test"),
    ]
    (root / "describe" / "manifest.json").write_text('{"format": "other"}', encoding="utf-8")
    unlisted = sr.resolve_alm_core(_ctx("alm_core", root, cache_root=cache))
    assert {b.code for _, b in unlisted.entry.blockers} == {"alm_release_manifest_invalid"}
    assert unconfigured.records == unlisted.records == ()


# ALM Edit ------------------------------------------------------------------------------


def _struct(a: float, elements: tuple = ("Si", "O"), **extra) -> dict:
    """A cubic ``atoms_struct`` of side ``a`` with fractional coordinates."""
    n = len(elements)
    struct = {
        "elements": list(elements),
        "lattice_mat": [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        "coords": [[i / n, 0.5, 0.25] for i in range(n)],
        "cartesian": False,
    }
    struct.update(extra)
    return struct


def _src(a: float) -> dict:
    return _struct(a, ("Na", "Cl", "Cl"))


def _edit_row(row_id: object, target: dict, source: dict | None = None) -> dict:
    record: dict = {"atoms_struct": target, "text": "an edit instruction"}
    if row_id is not _NO_ROW_ID:
        record["row_id"] = row_id
    if source is not None:
        record["input_atoms_struct"] = source
    return record


def _edit_print(struct: dict) -> str:
    """The upstream target fingerprint, restated: blake2b-8 of the rounded geometry."""
    payload = json.dumps(
        [
            len(struct["elements"]),
            struct["elements"][:16],
            [[round(float(x), 3) for x in row] for row in struct["lattice_mat"]],
            [[round(float(x), 3) for x in row] for row in struct["coords"][:8]],
        ],
        separators=(",", ":"),
    )
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()
    return _fp("alm_target_structure", digest)


def _edit_id(bucket: str, split: str, shard: int, index: int) -> str:
    return _eid("alm_edit", bucket, split, _shard(shard), _k(index))


SHARED = _struct(5.1)  # an ood eval target that two training rows repeat


def _edit_release(tmp_path: Path) -> tuple[Path, Path]:
    """ALM Edit fixture: the seven ``generation`` buckets, three with OrbV3 caches."""
    root, cache = tmp_path / "alm" / "generation", tmp_path / "cache" / "generation"
    ood_train = [
        [
            _edit_row("e0", _struct(4.50)),  # 0: an eval row ID
            _edit_row("t1", dict(SHARED)),  # 1: an eval target
            _edit_row("t2", _struct(4.52)),  # 2: kept
        ],
        [
            _edit_row("t2", _struct(4.53)),  # 3: repeats kept row 2
            _edit_row("t4", _struct(4.54, ("Si",))),  # 4: one atom
            _edit_row("t5", _struct(0.05)),  # 5: volume below 1e-3, after the filter saw t5
            _edit_row("t5", _struct(4.56)),  # 6: repeats row 5, which was never kept
        ],
        [
            _edit_row(None, _struct(4.57)),  # 7: the trainer reads row ID "None": kept
            _edit_row(None, _struct(4.58)),  # 8: so this repeats row 7
            _edit_row(_NO_ROW_ID, _struct(4.59)),  # 9: no row ID: kept
            _edit_row(_NO_ROW_ID, _struct(4.60)),  # 10: kept
        ],
    ]
    buckets = {
        # describe and csp have no upstream eval split, so no filter and no dedup.
        "describe": {
            "train": [
                [
                    _edit_row("d0", _struct(4.00)),
                    _edit_row("d0", _struct(4.01)),
                    _edit_row("d2", dict(SHARED)),
                ]
            ]
        },
        "csp": {"train": [[_edit_row("c0", _struct(4.02)), _edit_row("c1", _struct(4.03))]]},
        "ood": {
            "eval": [
                [
                    _edit_row("e0", _struct(5.0)),
                    _edit_row("e1", SHARED),
                    _edit_row(None, _struct(5.2)),
                ]
            ],
            "train": ood_train,
        },
        "app": {
            "eval": [[_edit_row("a0", _struct(4.04))]],
            "train": [[_edit_row("a1", _struct(4.05))]],
        },
        "atomtxt": {
            "eval": [[_edit_row("x9", _struct(3.9), _src(3.9))]],
            "train": [
                [
                    _edit_row("x0", _struct(3.1), _src(3.1)),  # cache-excluded
                    _edit_row("x0", _struct(3.2), _src(3.2)),  # kept: row 0 never met the filter
                    _edit_row("x2", _struct(3.3), _src(3.3)),
                ]
            ],
        },
        "polymorph": {
            "eval": [[_edit_row("p9", _struct(2.9), _src(2.9))]],
            "train": [[_edit_row("p0", _struct(2.1), _src(2.1))]],
        },
        "doping": {
            "eval": [[_edit_row("g9", _struct(1.9), _src(1.9))]],
            "train": [
                [_edit_row("g0", _struct(2.2), _src(2.2))],
                [_edit_row("g1", _struct(2.3), _src(2.3))],
            ],
        },
    }
    for bucket, splits in buckets.items():
        _alm_bucket(root / bucket, splits)
    for bucket, split, exclude in (
        ("atomtxt", "train", (_k(0),)),
        ("atomtxt", "eval", ()),
        ("polymorph", "train", ()),  # polymorph eval has no cache
        ("doping", "train", ()),  # doping train shard 1 has none
        ("doping", "eval", ()),
    ):
        shard = root / bucket / split / _shard(0)
        cache_dir = cache / bucket / split / "shard-000000"
        _orb_cache(cache_dir, shard, "input_atoms_struct", exclude=exclude)
    return root, cache


def test_alm_edit_buckets_are_the_seven_weighted_mixture_buckets():
    import yaml

    text = (REPO / "src" / "conf" / "data" / "omnimodal_mixture.yaml").read_text(encoding="utf-8")
    buckets = yaml.safe_load(text)["sources"]["alm_edit"]["buckets"]
    assert tuple(buckets) == sr.ALM_EDIT_BUCKETS
    builder = (REPO / "src" / "data" / "omnimodal_builder.py").read_text(encoding="utf-8")
    (inputs,) = re.findall(r"^_EDIT_INPUT_BUCKETS = frozenset\(\{([^}]*)\}\)", builder, flags=re.M)
    assert set(re.findall(r'"(\w+)"', inputs)) == sr.ALM_EDIT_INPUT_BUCKETS


def test_alm_edit_follows_the_trainer_filter_order_and_names_each_cause(tmp_path):
    root, cache = _edit_release(tmp_path)
    resolution = sr.resolve_alm_edit(_ctx("alm_edit", root, cache_root=cache))
    entry = resolution.entry
    assert [(p.role, p.split, p.ready) for p in entry.partitions] == [
        ("train", "train", True),
        ("final_eval", "eval", True),
    ]
    assert entry.validation.kind == "fixed_final_checkpoint"
    train = {
        "describe": [(0, 0), (0, 1), (0, 2)],
        "csp": [(0, 0), (0, 1)],
        "ood": [(0, 2), (2, 7), (2, 9), (2, 10)],
        "app": [(0, 0)],
        "atomtxt": [(0, 1), (0, 2)],
        "polymorph": [(0, 0)],
        "doping": [(0, 0)],
    }
    held_out = {b: [(0, 0)] for b in ("app", "atomtxt", "polymorph", "doping")}
    held_out["ood"] = [(0, 0), (0, 1), (0, 2)]
    expected = {(_edit_id(b, "train", *at), "train", b) for b, ats in train.items() for at in ats}
    expected |= {
        (_edit_id(b, "eval", *at), "final_eval", b) for b, ats in held_out.items() for at in ats
    }
    assert len(resolution.records) == len(expected)
    assert {(r.example_id, r.role, r.bucket) for r in resolution.records} == expected

    def ood(shard, index):
        return _edit_id("ood", "train", shard, index)

    assert sorted((x.example_id, x.code, x.related_id) for x in resolution.exclusions) == sorted(
        [
            (ood(0, 0), "eval_row_id_overlap", _edit_id("ood", "eval", 0, 0)),
            (ood(0, 1), "eval_target_overlap", _edit_id("ood", "eval", 0, 1)),
            (ood(1, 3), "train_duplicate_row_id", ood(0, 2)),
            (ood(1, 4), "alm_edit_invalid_target", None),
            (ood(1, 5), "alm_edit_invalid_target", None),
            (ood(1, 6), "train_duplicate_row_id", None),
            (ood(2, 8), "train_duplicate_row_id", ood(2, 7)),
            (_edit_id("atomtxt", "train", 0, 0), "alm_cache_excluded", None),
            (_edit_id("doping", "train", 1, 1), "alm_cache_unpaired_shard", None),
        ]
    )
    assert {(x.split, x.bucket) for x in resolution.exclusions} == {
        ("train", "ood"),
        ("train", "atomtxt"),
        ("train", "doping"),
    }
    assert sorted(resolution.notes) == [
        "alm_edit/csp: the release has no eval split, so no bucket score",
        "alm_edit/describe: the release has no eval split, so no bucket score",
        "alm_edit/polymorph eval: 1 shard(s) have no OrbV3 cache; their records carry no cache key",
    ]


def test_alm_edit_records_keep_source_free_rows_and_pin_each_bucket(tmp_path):
    root, cache = _edit_release(tmp_path)
    resolution = sr.resolve_alm_edit(_ctx("alm_edit", root, cache_root=cache))
    by_id = {r.example_id: r for r in resolution.records}
    conditioned = by_id[_edit_id("atomtxt", "train", 0, 1)]
    assert (
        conditioned.parent_id,
        conditioned.source,
        conditioned.shard_key,
        conditioned.row_key,
        conditioned.source_digest,
        conditioned.target_digest,
        conditioned.preprocessing,
        conditioned.cache_key,
        conditioned.fingerprints,
    ) == (
        _gid("alm_edit_row", "atomtxt", "x0"),
        "alm_generation_atomtxt",
        "atomtxt/train/shard-000000.tar",
        _k(1),
        _sha(["alm_edit_input", _src(3.2)]),
        _sha(["alm_edit_target", _struct(3.2)]),
        "orbv3-cached-input",
        f"atomtxt/train/shard-000000/features.tar:{_k(1)}.npy",
        (_edit_print(_struct(3.2)),),
    )
    free = by_id[_edit_id("ood", "train", 2, 7)]
    assert (free.parent_id, free.source_digest, free.preprocessing, free.cache_key) == (
        _gid("alm_edit_sample", "ood", "train", _shard(2), _k(7)),
        None,
        "source-free",
        None,
    )
    uncached = by_id[_edit_id("polymorph", "eval", 0, 0)]
    assert (uncached.cache_key, uncached.source_digest) == (
        None,
        _sha(["alm_edit_input", _src(2.9)]),
    )
    sources = {s.name: s for s in resolution.sources}
    assert sorted(sources) == sorted(f"alm_generation_{b}" for b in sr.ALM_EDIT_BUCKETS)
    files = ["manifest.json", "eval/shard-000000.tar", *(f"train/{_shard(n)}" for n in range(3))]
    assert sources["alm_generation_ood"].revision == "sha256:" + _sha(
        sorted([f"ood/{n}", _file_sha(root / "ood" / n)] for n in files)
    )
    assert sources["alm_generation_ood"].cache_revision is None
    pinned = [
        f"{s}/shard-000000/{n}"
        for s in ("train", "eval")
        for n in ("manifest.json", "features.tar")
    ]
    assert sources["alm_generation_atomtxt"].cache_revision == "sha256:" + _sha(
        sorted([f"atomtxt/{n}", _file_sha(cache / "atomtxt" / n)] for n in pinned)
    )


def test_alm_edit_reports_a_target_shared_across_buckets_and_roles(tmp_path):
    root, cache = _edit_release(tmp_path)
    resolution = sr.resolve_alm_edit(_ctx("alm_edit", root, cache_root=cache))
    # describe has no eval filter, so its copy of an ood eval target is kept and reported.
    (overlap,) = sm.check_disjointness(_manifest(resolution))
    assert (overlap.kind, overlap.key, overlap.roles) == (
        "fingerprint",
        _edit_print(SHARED),
        ("train", "final_eval"),
    )
    assert set(overlap.example_ids) == {
        _edit_id("describe", "train", 0, 2),
        _edit_id("ood", "eval", 0, 1),
    }


def _break_ood_eval(root: Path) -> None:
    members = {_k(0): {"json": b"not json"}, _k(1): {"json": b"{}"}, _k(2): {"json": b"{}"}}
    _wds_tar(root / "ood" / "eval" / _shard(0), members)


EDIT_DEFECTS = {
    "unreadable_eval": (
        _break_ood_eval,
        "alm_edit_eval_filter_unreadable",
        "alm_source_shard_invalid",
    ),
    "missing_bucket": (
        lambda root: (root / "doping" / "manifest.json").unlink(),
        "alm_release_manifest_invalid",
        "alm_release_manifest_invalid",
    ),
    "unlisted_train_shard": (
        lambda root: _wds_tar(root / "csp" / "train" / _shard(5), {}),
        "alm_shards_mismatch",
        None,
    ),
    "unlisted_eval_shard": (
        lambda root: _wds_tar(root / "app" / "eval" / _shard(3), {}),
        None,
        "alm_shards_mismatch",
    ),
}


@pytest.mark.parametrize("defect", sorted(EDIT_DEFECTS))
def test_alm_edit_unusable_release_parts_block_whole_partitions(tmp_path, defect):
    root, cache = _edit_release(tmp_path)
    damage, train_code, eval_code = EDIT_DEFECTS[defect]
    damage(root)
    resolution = sr.resolve_alm_edit(_ctx("alm_edit", root, cache_root=cache))
    manifest = _manifest(resolution)  # also checks every related_id names a record
    blockers = dict(manifest.task_entry("alm_edit").blockers)
    assert {role: b.code for role, b in blockers.items()} == {
        role: code
        for role, code in (("train", train_code), ("final_eval", eval_code))
        if code is not None
    }
    for role in blockers:
        assert not [r for r in resolution.records if r.role == role]
    if eval_code is not None and train_code is None:
        # The trainer still filters on the eval rows, but no eval record can be named.
        overlaps = {x.code: x.related_id for x in resolution.exclusions}
        assert overlaps["eval_row_id_overlap"] is overlaps["eval_target_overlap"] is None


def test_alm_edit_without_the_cache_root_blocks_training_and_keeps_eval_uncached(tmp_path):
    root, _ = _edit_release(tmp_path)
    resolution = sr.resolve_alm_edit(_ctx("alm_edit", root))
    train = resolution.entry.partition("train")
    assert train is not None and train.blocker is not None
    assert train.blocker.code == "alm_orb_cache_not_configured"
    assert "(and 2 more blocked bucket(s))" in train.blocker.detail
    assert resolution.entry.partition("final_eval").ready
    assert {r.role for r in resolution.records} == {"final_eval"}
    assert all(r.cache_key is None for r in resolution.records)
    assert sum("no OrbV3 cache" in n for n in resolution.notes) == 3


EDIT_TARGETS = [
    ("two atoms", _struct(4.0), True),
    ("padded symbols", _struct(4.0, (" Si", "O ")), True),
    (
        "numeric strings",
        _struct(4.0, coords=[["0.0", "0.5", "0.25"], ["0.5", "0.5", "0.25"]]),
        True,
    ),
    ("cartesian flag", _struct(4.0, cartesian=True), True),
    ("97.6 A^3 per atom", _struct(5.8), True),
    ("one atom", _struct(4.0, ("Si",)), False),
    ("dummy symbol", _struct(4.0, ("X", "O")), False),
    ("unknown symbol", _struct(4.0, ("Si", "Qq")), False),
    ("numeric symbol", _struct(4.0, (14, "O")), False),
    ("2x3 lattice", _struct(4.0, lattice_mat=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]), False),
    ("three rows for two atoms", _struct(4.0, coords=[[0.0, 0.0, 0.0]] * 3), False),
    ("NaN coordinate", _struct(4.0, coords=[[math.nan, 0.5, 0.25], [0.5, 0.5, 0.25]]), False),
    ("infinite lattice", _struct(4.0, lattice_mat=[[math.inf, 0, 0], [0, 4, 0], [0, 0, 4]]), False),
    ("volume below 1e-3", _struct(0.05), False),
    ("108 A^3 per atom", _struct(6.0), False),
    ("left-handed cell", _struct(4.0, lattice_mat=[[0, 4, 0], [4, 0, 0], [0, 0, 4]]), False),
    ("string flag", _struct(4.0, cartesian="yes"), False),
    ("no coordinates", _struct(4.0, coords=None), False),
    ("not a mapping", [["Si", "O"]], False),
]


@pytest.mark.parametrize(
    ("struct", "valid"), [c[1:] for c in EDIT_TARGETS], ids=[c[0] for c in EDIT_TARGETS]
)
def test_edit_target_validity_restates_the_stage3_geometry_filter(struct, valid):
    assert sr.edit_target_valid(struct) is valid


def test_edit_target_validity_agrees_with_the_loader():
    pytest.importorskip("ase", reason="BLOCKED: ase is not installed in this env (Aurora check)")
    from src.data.alm_tasks import prepare_alm_edit_target

    for name, struct, valid in EDIT_TARGETS:
        try:
            prepare_alm_edit_target(struct)
        except ValueError:
            accepted = False
        else:
            accepted = True
        assert accepted is valid, name


def test_element_symbols_are_the_118_named_elements():
    table = sr._ELEMENTS
    assert len(table) == 118 and "X" not in table
    assert {"H", "He", "C", "O", "Si", "Fe", "U", "Nh", "Ts", "Og"} <= table
    assert all(re.fullmatch(r"[A-Z][a-z]?", symbol) for symbol in table)


def test_element_symbols_match_ase():
    data = pytest.importorskip(
        "ase.data", reason="BLOCKED: ase is not installed in this env (Aurora check)"
    )
    assert sr._ELEMENTS == frozenset(data.chemical_symbols[1:])


def test_builder_resolves_both_alm_tasks_and_prints_their_notes(tmp_path, capsys):
    _core_release(tmp_path)
    _edit_release(tmp_path)
    environ = {
        "PRISM_ALM_ROOT": str(tmp_path / "alm"),
        "PRISM_ALM_ORB_CACHE": str(tmp_path / "cache"),
    }
    code, out, summary = _run_builder(tmp_path, ["--tasks", "alm_core,alm_edit"], environ)
    assert code == 0
    manifest = sm.load_manifest(out)
    assert [(e.task, e.status) for e in manifest.tasks] == [
        ("alm_core", "ready"),
        ("alm_edit", "ready"),
    ]
    printed = capsys.readouterr().out
    assert "  note: alm_core test: 1 shard(s) have no OrbV3 cache" in printed
    assert "  note: alm_edit/describe: the release has no eval split" in printed
    text = summary.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "_cell_length_a" not in text


# ----------------------------------------------------------------------------- KEGG

# The staged ``save_to_disk`` layout (bioreason download helper) under
# PRISM_DATA_ROOT, and the columns ``datasets_config.json`` requires.
KEGG_DIRS = {
    "train": "dna_local_shards/kegg",
    "val": "dna_local_shards_val/kegg",
    "test": "dna_local_shards_test/kegg",
}
KEGG_ROLES = {"train": "train", "val": "validation", "test": "final_eval"}
KEGG_COLS = ("question", "answer", "reasoning", "reference_sequence", "variant_sequence")
SHARED_VARIANT = {"reference_sequence": "ACGT001", "variant_sequence": "TGCA001"}


def _pa():
    return pytest.importorskip("pyarrow", reason="BLOCKED: pyarrow is not installed in this env")


def _kegg_row(n: int, **overrides: str) -> dict[str, str]:
    row = {
        "question": f"Which disease does variant {n} exhibit?",
        "answer": f"disease {n % 3}",
        "reasoning": f"pathway step {n}",
        "reference_sequence": f"ACGT{n:03d}",
        "variant_sequence": f"TGCA{n:03d}",
    }
    row.update(overrides)
    return row


def _write_arrow(path: Path, rows: list[dict], *, types: dict | None = None, columns=KEGG_COLS):
    """Write an Arrow IPC stream file, the format ``save_to_disk`` writes."""
    pa = _pa()
    import pyarrow.ipc as ipc

    kinds = types or {}
    table = pa.table(
        {c: pa.array([r[c] for r in rows], type=kinds.get(c, pa.string())) for c in columns}
    )
    with path.open("wb") as sink, ipc.new_stream(sink, table.schema) as writer:
        for batch in table.to_batches(max_chunksize=2):
            writer.write_batch(batch)


def _kegg_names(count: int) -> list[str]:
    return [f"data-{i:05d}-of-{count:05d}.arrow" for i in range(count)]


def _kegg_split_dir(data_root: Path, split: str, shards: list[list[dict]], **state) -> Path:
    directory = data_root / KEGG_DIRS[split]
    directory.mkdir(parents=True)
    names = _kegg_names(len(shards))
    for name, rows in zip(names, shards, strict=True):
        _write_arrow(directory / name, rows)
    body = {
        "_data_files": [{"filename": n} for n in names],
        "_fingerprint": "0123456789abcdef",
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": split,
    }
    body.update(state)
    (directory / "state.json").write_text(json.dumps(body), encoding="utf-8")
    info = {"citation": "", "description": "fixture"}
    (directory / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")
    return directory


def _kegg_spec() -> dict[str, list[list[dict]]]:
    return {
        "train": [[_kegg_row(0), _kegg_row(1), _kegg_row(2)], [_kegg_row(3), _kegg_row(4)]],
        "val": [[_kegg_row(10), _kegg_row(11)]],
        "test": [[_kegg_row(20), _kegg_row(21)], [_kegg_row(22), _kegg_row(23, **SHARED_VARIANT)]],
    }


def _kegg_release(tmp_path: Path, spec: dict | None = None) -> Path:
    data_root = tmp_path / "data"
    for split, shards in (spec or _kegg_spec()).items():
        _kegg_split_dir(data_root, split, shards)
    return data_root


def _kegg_ctx(data_root: Path | None, root: Path | None = None) -> sr.ResolveContext:
    if root is None and data_root is not None:
        root = data_root / KEGG_DIRS["train"]
    return _ctx("kegg_qa", root, data_root=data_root)


def _kegg_parent(row: dict) -> str:
    pair = [row["reference_sequence"], row["variant_sequence"]]
    return _gid("kegg_variant", _sha(["kegg_variant", pair]))


def _kegg_digests(row: dict) -> tuple[str, str]:
    prompt = [row["question"], row["reference_sequence"], row["variant_sequence"]]
    return _sha(["kegg_prompt", prompt]), _sha(["kegg_target", [row["answer"], row["reasoning"]]])


def _kegg_expected(spec: dict, splits=("train", "val", "test")) -> set[tuple]:
    out = set()
    for split in splits:
        shards = spec[split]
        index = 0
        for name, rows in zip(_kegg_names(len(shards)), shards, strict=True):
            for row in rows:
                out.add(
                    (
                        _eid("kegg_qa", split, index),
                        split,
                        KEGG_ROLES[split],
                        _kegg_parent(row),
                        f"{KEGG_DIRS[split]}/{name}",
                        f"row:{index}",
                        *_kegg_digests(row),
                    )
                )
                index += 1
    return out


def _kegg_got(resolution: sr.TaskResolution) -> set[tuple]:
    return {
        (
            r.example_id,
            r.split,
            r.role,
            r.parent_id,
            r.shard_key,
            r.row_key,
            r.source_digest,
            r.target_digest,
        )
        for r in resolution.records
    }


def _kegg_blockers(resolution: sr.TaskResolution) -> dict[str, str | None]:
    return {p.role: (p.blocker.code if p.blocker else None) for p in resolution.entry.partitions}


def test_kegg_maps_the_staged_splits_in_the_evaluator_row_order(tmp_path):
    spec = _kegg_spec()
    data_root = _kegg_release(tmp_path, spec)
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    entry = resolution.entry
    assert entry.status == "ready" and entry.validation.kind == "official_split"
    assert [(p.role, p.split, p.blocker) for p in entry.partitions] == [
        ("train", "train", None),
        ("validation", "val", None),
        ("final_eval", "test", None),
    ]
    assert _kegg_got(resolution) == _kegg_expected(spec)
    assert {
        (r.bucket, r.source, r.prompt_version, r.preprocessing, r.cache_key, r.fingerprints)
        for r in resolution.records
    } == {("default", "kegg", "pr21-kegg-bioreason-sft", "clean-kegg-answer", None, ())}
    assert resolution.exclusions == () and resolution.statistics == () and resolution.fits == ()
    pins = []
    for split, shards in spec.items():
        directory = data_root / KEGG_DIRS[split]
        for name in [*_kegg_names(len(shards)), "state.json", "dataset_info.json"]:
            digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            pins.append([f"{KEGG_DIRS[split]}/{name}", digest])
    assert resolution.sources == (sm.SourceRevision("kegg", "sha256:" + _sha(sorted(pins))),)
    (note,) = resolution.notes
    assert "USE_MULTI_DATASET" in note and "WEBDATASET_LOCAL_MODALITY" in note
    (overlap,) = sm.check_disjointness(_manifest(resolution))
    assert (overlap.kind, overlap.key, overlap.roles) == (
        "parent",
        _kegg_parent(SHARED_VARIANT),
        ("train", "final_eval"),
    )
    assert set(overlap.example_ids) == {_eid("kegg_qa", "train", 1), _eid("kegg_qa", "test", 3)}


def test_kegg_training_partition_follows_the_stream_not_prism_kegg_root(tmp_path):
    spec = _kegg_spec()
    data_root = _kegg_release(tmp_path, spec)
    # PRISM_KEGG_ROOT names the test split: the trainer would still stream the train dir.
    elsewhere = sr.resolve_kegg_qa(_kegg_ctx(data_root, data_root / KEGG_DIRS["test"]))
    assert _kegg_blockers(elsewhere) == {
        "train": "kegg_root_not_read_by_stream",
        "validation": None,
        "final_eval": None,
    }
    assert _kegg_got(elsewhere) == _kegg_expected(spec, ("val", "test"))
    # A link to the streamed directory is the same directory.
    link = tmp_path / "kegg-link"
    link.symlink_to(data_root / KEGG_DIRS["train"], target_is_directory=True)
    linked = sr.resolve_kegg_qa(_kegg_ctx(data_root, link))
    assert linked.entry.status == "ready"
    assert _kegg_got(linked) == _kegg_expected(spec)


@pytest.mark.parametrize(
    "listing", ["local_manifest.json", "manifest.json", "extra.tar", "shards/shard-000000.tar"]
)
def test_kegg_stream_that_would_read_webdataset_shards_is_blocked(tmp_path, listing):
    data_root = _kegg_release(tmp_path)
    target = data_root / KEGG_DIRS["train"] / listing
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b'{"shards": [{"name": "shard-000000.tar"}]}')
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    assert _kegg_blockers(resolution) == {
        "train": "kegg_stream_not_arrow",
        "validation": None,
        "final_eval": None,
    }
    assert {r.role for r in resolution.records} == {"validation", "final_eval"}


def _break_state(directory: Path, **changes) -> None:
    path = directory / "state.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body.update(changes)
    path.write_text(json.dumps(body), encoding="utf-8")


KEGG_STATE_DEFECTS = {
    "state_missing": lambda d: (d / "state.json").unlink(),
    "state_unreadable": lambda d: (d / "state.json").write_text("{", encoding="utf-8"),
    "wrong_split": lambda d: _break_state(d, _split="val"),
    "split_unnamed": lambda d: _break_state(d, _split=None),
    "no_data_files": lambda d: _break_state(d, _data_files=[]),
    "listed_file_missing": lambda d: _break_state(
        d, _data_files=[{"filename": n} for n in [*_kegg_names(2), "data-x.arrow"]]
    ),
    "listed_twice": lambda d: _break_state(
        d, _data_files=[{"filename": n} for n in [*_kegg_names(2), _kegg_names(2)[0]]]
    ),
    "nested_file": lambda d: _break_state(d, _data_files=[{"filename": "sub/data.arrow"}]),
    "unlisted_arrow_file": lambda d: _write_arrow(d / "cache-0a1b2c.arrow", [_kegg_row(99)]),
}


@pytest.mark.parametrize("defect", sorted(KEGG_STATE_DEFECTS))
@pytest.mark.parametrize("split", ["train", "test"])
def test_kegg_split_state_must_name_the_split_and_its_files(tmp_path, split, defect):
    spec = _kegg_spec()
    data_root = _kegg_release(tmp_path, spec)
    KEGG_STATE_DEFECTS[defect](data_root / KEGG_DIRS[split])
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    blockers = _kegg_blockers(resolution)
    role = KEGG_ROLES[split]
    if defect == "unlisted_arrow_file" and split == "test":
        # load_from_disk reads only the listed files; the stream reads every one.
        assert blockers == {"train": None, "validation": None, "final_eval": None}
        assert _kegg_got(resolution) == _kegg_expected(spec)
        return
    assert blockers == {r: ("kegg_split_state_invalid" if r == role else None) for r in blockers}
    assert role not in {r.role for r in resolution.records}
    others = tuple(s for s in ("train", "val", "test") if s != split)
    assert _kegg_got(resolution) == _kegg_expected(spec, others)


def test_kegg_evaluator_needs_dataset_info_but_the_stream_does_not(tmp_path):
    spec = _kegg_spec()
    data_root = _kegg_release(tmp_path, spec)
    (data_root / KEGG_DIRS["train"] / "dataset_info.json").unlink()
    (data_root / KEGG_DIRS["test"] / "dataset_info.json").unlink()
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    assert _kegg_blockers(resolution) == {
        "train": None,
        "validation": None,
        "final_eval": "kegg_split_state_invalid",
    }
    assert _kegg_got(resolution) == _kegg_expected(spec, ("train", "val"))


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("column_missing", "kegg_columns_missing"),
        ("column_not_text", "kegg_columns_not_text"),
        ("not_arrow", "kegg_rows_unreadable"),
        ("no_rows", "kegg_split_empty"),
    ],
)
def test_kegg_rows_must_carry_the_required_text_columns(tmp_path, damage, code):
    pa = _pa()
    data_root = _kegg_release(tmp_path)
    directory = data_root / KEGG_DIRS["val"]
    path = directory / _kegg_names(1)[0]
    rows = [_kegg_row(10), _kegg_row(11)]
    if damage == "column_missing":
        _write_arrow(path, rows, columns=KEGG_COLS[:2] + KEGG_COLS[3:])
    elif damage == "column_not_text":
        _write_arrow(path, [dict(r, answer=7) for r in rows], types={"answer": pa.int64()})
    elif damage == "not_arrow":
        path.write_bytes(b"not an arrow stream")
    else:
        _write_arrow(path, [])
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    assert _kegg_blockers(resolution) == {"train": None, "validation": code, "final_eval": None}
    assert "validation" not in {r.role for r in resolution.records}


def test_kegg_missing_inputs_block_explicitly(tmp_path):
    data_root = _kegg_release(tmp_path)
    unset = sr.resolve_kegg_qa(_kegg_ctx(None, data_root / KEGG_DIRS["train"]))
    assert [(p.role, p.split, p.blocker.code) for p in unset.entry.partitions] == [
        ("train", "train", "data_root_not_configured"),
        ("final_eval", "test", "data_root_not_configured"),
    ]
    assert unset.records == () and unset.sources == ()
    gone = sr.resolve_kegg_qa(
        _ctx("kegg_qa", data_root / KEGG_DIRS["train"], data_root=tmp_path / "x")
    )
    assert {p.blocker.code for p in gone.entry.partitions} == {"data_root_missing"}
    no_root = sr.resolve_kegg_qa(_kegg_ctx(data_root, tmp_path / "missing"))
    assert {p.blocker.code for p in no_root.entry.partitions} == {"data_root_missing"}


@pytest.mark.parametrize(
    ("split", "code"),
    [
        ("train", "kegg_training_stream_missing"),
        ("val", "kegg_split_missing"),
        ("test", "kegg_split_missing"),
    ],
)
def test_kegg_unstaged_split_blocks_only_its_partition(tmp_path, split, code):
    spec = _kegg_spec()
    data_root = _kegg_release(tmp_path, spec)
    directory = data_root / KEGG_DIRS[split]
    for path in directory.iterdir():
        path.unlink()
    directory.rmdir()
    root = tmp_path / "kegg-root"
    root.mkdir()
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root, root if split == "train" else None))
    role = KEGG_ROLES[split]
    assert _kegg_blockers(resolution) == {
        r: (code if r == role else None) for r in ("train", "validation", "final_eval")
    }
    others = tuple(s for s in ("train", "val", "test") if s != split)
    assert _kegg_got(resolution) == _kegg_expected(spec, others)


def test_kegg_without_pyarrow_blocks_every_staged_split(tmp_path, monkeypatch):
    data_root = _kegg_release(tmp_path)
    for name in ("pyarrow", "pyarrow.ipc", "pyarrow.types"):
        monkeypatch.setitem(sys.modules, name, None)
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    assert set(_kegg_blockers(resolution).values()) == {"arrow_reader_unavailable"}
    assert resolution.records == ()


def test_kegg_matches_a_save_to_disk_release_and_the_stream_read(tmp_path):
    datasets = pytest.importorskip(
        "datasets", reason="BLOCKED: the datasets library is not installed in this env"
    )
    data_root = tmp_path / "data"
    rows = {
        "train": [_kegg_row(n) for n in range(5)],
        "val": [_kegg_row(n) for n in (10, 11)],
        "test": [_kegg_row(n) for n in (20, 21, 22)],
    }
    for split, items in rows.items():
        table = datasets.Dataset.from_dict(
            {c: [r[c] for r in items] for c in KEGG_COLS}, split=split
        )
        table.save_to_disk(str(data_root / KEGG_DIRS[split]), num_shards=2)
    resolution = sr.resolve_kegg_qa(_kegg_ctx(data_root))
    assert resolution.entry.status == "ready"
    by_key = {(r.role, r.row_key): r for r in resolution.records}
    # The evaluator: load_from_disk, then dataset[i] for i in range(n).
    test = datasets.load_from_disk(str(data_root / KEGG_DIRS["test"]))
    assert len([r for r in resolution.records if r.role == "final_eval"]) == len(test) == 3
    for i in range(len(test)):
        record = by_key[("final_eval", f"row:{i}")]
        assert record.example_id == _eid("kegg_qa", "test", i)
        assert (record.source_digest, record.target_digest) == _kegg_digests(test[i])
    # The stream: multimodal.py's local Arrow branch globs the train dir and loads it as "train".
    files = glob.glob(str(data_root / KEGG_DIRS["train"] / "*.arrow"))
    stream = datasets.load_dataset(
        "arrow", data_files=files, split="train", streaming=True, cache_dir=str(tmp_path / "hf")
    )
    streamed = sorted(_kegg_digests(row) for row in stream)
    assert streamed == sorted(
        (r.source_digest, r.target_digest) for r in resolution.records if r.role == "train"
    )
    assert len(streamed) == 5


def test_builder_resolves_kegg_with_the_data_root(tmp_path, capsys):
    data_root = _kegg_release(tmp_path)
    environ = {
        "PRISM_KEGG_ROOT": str(data_root / KEGG_DIRS["train"]),
        "PRISM_DATA_ROOT": str(data_root),
    }
    code, out, summary = _run_builder(tmp_path, ["--tasks", "kegg_qa"], environ)
    assert code == 0
    manifest = sm.load_manifest(out)
    assert [(e.task, e.status) for e in manifest.tasks] == [("kegg_qa", "ready")]
    assert "  note: kegg_qa: the manifest follows the local Arrow stream" in capsys.readouterr().out
    text = summary.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "Which disease" not in text
    del environ["PRISM_DATA_ROOT"]
    code, out2, _ = _run_builder(tmp_path / "again", ["--tasks", "kegg_qa"], environ)
    assert code == 0
    (entry,) = sm.load_manifest(out2).tasks
    assert {p.blocker.code for p in entry.partitions} == {"data_root_not_configured"}


# ----------------------------------------------------------------------------- Tulu 3


def _hash_bucket(key: str) -> float:
    """The loader's split hash, written independently: blake2b-64 as a fraction of 2**64."""
    return int(hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest(), 16) / 2**64


def _tulu_ids(kind: str, count: int) -> list[str]:
    """The first ``count`` IDs ``tulu-<n>`` the 1% split hash sends to ``kind``."""
    found, n = [], 0
    while len(found) < count:
        if (_hash_bucket(f"tulu-{n}") < 0.01) == (kind == "eval"):
            found.append(f"tulu-{n}")
        n += 1
    return found


TRAIN_IDS, EVAL_IDS = _tulu_ids("train", 8), _tulu_ids("eval", 2)


def _msg(role: str, content: str | None) -> dict:
    return {"role": role, "content": content}


def _tulu(rid, messages, code=None, key=None) -> dict:
    return {"id": rid, "messages": messages, "code": code, "key": rid if key is None else key}


CHAT = [_msg("user", "Name a noble gas."), _msg("assistant", "Argon.")]
SYSTEM_CHAT = [
    _msg("system", "Be brief."),
    _msg("user", "Name a halogen."),
    _msg("assistant", "Iodine."),
]
METAL_CHAT = [_msg("user", "Name a metal."), _msg("assistant", "Iron.")]
TWO_TURNS = [
    _msg("user", "Hi."),
    _msg("assistant", "Hello."),
    _msg("user", "Bye."),
    _msg("assistant", "Bye!"),
]
QUESTION_ONLY = [_msg("user", "Only a question.")]
TULU3_FILES = {
    "data/train-00000-of-00002.parquet": [
        _tulu(TRAIN_IDS[0], CHAT),
        _tulu(EVAL_IDS[0], CHAT, "tulu3_hash_eval"),
        _tulu(None, SYSTEM_CHAT, key="system:Be brief.\0user:Name a halogen.\0assistant:Iodine."),
        _tulu(TRAIN_IDS[1], QUESTION_ONLY, "tulu3_not_encodable"),
        _tulu(TRAIN_IDS[2], [_msg("user", "Q."), _msg("assistant", "  ")], "tulu3_not_encodable"),
        _tulu(
            TRAIN_IDS[3],
            [_msg("user", "Q."), _msg("assistant", "<crystal_start>x")],
            "tulu3_not_encodable",
        ),
        _tulu(TRAIN_IDS[4], [_msg("tool", "Q."), _msg("assistant", "A.")], "tulu3_not_encodable"),
        # Hashed to eval and not encodable: the loader's split check comes first.
        _tulu(EVAL_IDS[1], QUESTION_ONLY, "tulu3_hash_eval"),
    ],
    "data/train-00001-of-00002.parquet": [
        _tulu(TRAIN_IDS[5], TWO_TURNS),
        _tulu("   ", METAL_CHAT, key="user:Name a metal.\0assistant:Iron."),
        _tulu(TRAIN_IDS[6], [], "tulu3_not_encodable"),
        _tulu(TRAIN_IDS[7], [_msg("user", "Q."), _msg("assistant", None)], "tulu3_not_encodable"),
    ],
}


def _write_parquet(path: Path, rows: list[dict], *, with_id: bool = True) -> None:
    pa = _pa()
    import pyarrow.parquet as pq

    message = pa.struct([("role", pa.string()), ("content", pa.string())])
    columns = {"messages": pa.array([r["messages"] for r in rows], type=pa.list_(message))}
    if with_id:
        columns = {"id": pa.array([r["id"] for r in rows], type=pa.string()), **columns}
    columns["source"] = pa.array(["fixture"] * len(rows), type=pa.string())
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, row_group_size=3)


def _tulu3_release(tmp_path: Path, files: dict | None = None) -> Path:
    root = tmp_path / "tulu3"
    for rel, rows in (files or TULU3_FILES).items():
        _write_parquet(root / rel, rows)
    return root


def _tulu3_target(messages: list[dict]) -> str:
    return _sha(["tulu3_target", [m["content"] for m in messages if m["role"] == "assistant"]])


def _tulu3_expected(files: dict) -> tuple[set, set]:
    records, exclusions = set(), set()
    for rel, rows in files.items():
        for n, row in enumerate(rows):
            example_id = _eid("text_lm", "train", rel, n)
            if row["code"] is not None:
                exclusions.add((example_id, "text_lm", "train", "default", row["code"], None))
                continue
            messages = row["messages"]
            turns = [[m["role"], m["content"]] for m in messages if m["role"] != "assistant"]
            records.add(
                (
                    example_id,
                    _gid("tulu3_row", row["key"]),
                    rel,
                    f"row:{n}",
                    _sha(["tulu3_prompt", turns]),
                    _tulu3_target(messages),
                )
            )
    return records, exclusions


def _tulu3_got(resolution: sr.TaskResolution) -> tuple[set, set]:
    records = {
        (r.example_id, r.parent_id, r.shard_key, r.row_key, r.source_digest, r.target_digest)
        for r in resolution.records
    }
    exclusions = {
        (e.example_id, e.task, e.split, e.bucket, e.code, e.related_id)
        for e in resolution.exclusions
    }
    return records, exclusions


def test_tulu3_fixture_keys_hash_where_the_rows_say():
    for rows in TULU3_FILES.values():
        for row in rows:
            assert (_hash_bucket(row["key"]) < 0.01) == (row["code"] == "tulu3_hash_eval")


def test_tulu3_records_follow_the_loader_split_hash_and_encoder(tmp_path):
    root = _tulu3_release(tmp_path)
    resolution = sr.resolve_text_lm(_ctx("text_lm", root))
    entry = resolution.entry
    assert [(p.role, p.split, p.blocker) for p in entry.partitions] == [("train", "train", None)]
    assert entry.validation.kind == "fixed_final_checkpoint"
    assert _tulu3_got(resolution) == _tulu3_expected(TULU3_FILES)
    assert {
        (r.task, r.split, r.role, r.bucket, r.source, r.prompt_version, r.preprocessing)
        for r in resolution.records
    } == {
        ("text_lm", "train", "train", "default", "tulu3", "pr21-tulu3-sft", "assistant-only-labels")
    }
    pins = sorted(
        [rel, hashlib.sha256((root / rel).read_bytes()).hexdigest()] for rel in TULU3_FILES
    )
    assert resolution.sources == (sm.SourceRevision("tulu3", "sha256:" + _sha(pins)),)
    (note,) = resolution.notes
    assert "max_length" in note
    assert resolution.statistics == () and resolution.fits == ()
    manifest = _manifest(resolution)
    assert sm.check_disjointness(manifest) == ()
    assert manifest.task_entry("text_lm").status == "ready"


class _CharTokenizer:
    """One token per character; EOS is 0, so supervised labels decode back to text."""

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def _supervised_answers(labels) -> list[str]:
    text = "".join(chr(t) for t in labels.tolist() if t != -100)
    return text.split("\0")[:-1]


def test_tulu3_restatement_matches_the_loader_functions():
    pytest.importorskip("torch", reason="BLOCKED: torch is not installed in this env")
    from src.data.tulu3 import assign_tulu3_split, encode_tulu3_sft

    rng = random.Random(1234)
    roles = ["system", "user", "assistant", "tool", None]
    contents = ["", "  ", "Hi.", "Argon.", "<crystal_end>", "Na\u00efve.", None, 7]
    cases = [
        {},
        {"id": None},
        {"id": "", "messages": None},
        {"messages": "not a list"},
        {"messages": [["user", "Hi."]]},
        {"messages": [_msg("assistant", "A.")]},
        {"messages": [{"content": "A."}, _msg("assistant", "A.")]},
    ]
    for _ in range(3000):
        messages = [
            {"role": rng.choice(roles), "content": rng.choice(contents)}
            for _ in range(rng.randrange(0, 4))
        ]
        rid = rng.choice([None, "", "   ", f"row-{rng.randrange(10**6)}", 5])
        cases.append({"id": rid, "messages": messages})
    tokenizer = _CharTokenizer()
    eval_count = 0
    for record in cases:
        expected = assign_tulu3_split(record)
        eval_count += expected == "eval"
        assert sr._tulu3_split(record) == expected
        try:
            encode_tulu3_sft(record, tokenizer, max_length=10**9)
            encodable = True
        except ValueError:
            encodable = False
        assert sr._tulu3_encodable(record) is encodable, record
    assert eval_count > 0


def test_tulu3_resolver_keeps_exactly_the_rows_the_loader_yields(tmp_path):
    pytest.importorskip("torch", reason="BLOCKED: torch is not installed in this env")
    from src.data.omnimodal_builder import Tulu3ParquetDataset

    root = _tulu3_release(tmp_path)
    resolution = sr.resolve_text_lm(_ctx("text_lm", root))
    loader = Tulu3ParquetDataset(root, _CharTokenizer(), max_length=10**9, rank=0, world_size=1)
    yielded = sorted(
        _sha(["tulu3_target", _supervised_answers(item["text_labels"])]) for item in loader
    )
    assert yielded == sorted(r.target_digest for r in resolution.records)
    assert len(yielded) == 4


def test_tulu3_reads_the_data_directory_first_then_the_top_level(tmp_path):
    root = _tulu3_release(tmp_path)
    _write_parquet(root / "extra.parquet", [_tulu(TRAIN_IDS[0], METAL_CHAT)])
    nested = sr.resolve_text_lm(_ctx("text_lm", root))
    assert {r.shard_key for r in nested.records} == set(TULU3_FILES)
    assert _tulu3_got(nested) == _tulu3_expected(TULU3_FILES)
    flat_files = {"train-00000-of-00001.parquet": TULU3_FILES["data/train-00001-of-00002.parquet"]}
    flat_root = _tulu3_release(tmp_path / "flat", flat_files)
    flat = sr.resolve_text_lm(_ctx("text_lm", flat_root))
    assert _tulu3_got(flat) == _tulu3_expected(flat_files)


def _no_messages(root: Path) -> None:
    rows = TULU3_FILES["data/train-00000-of-00002.parquet"]
    pa = _pa()
    import pyarrow.parquet as pq

    table = pa.table({"id": pa.array([r["id"] for r in rows], type=pa.string())})
    pq.write_table(table, root / "data" / "train-00000-of-00002.parquet")


TULU3_DEFECTS = {
    "root_missing": ("data_root_missing", lambda root: None),
    "no_parquet": (
        "tulu3_parquet_missing",
        lambda root: [p.unlink() for p in (root / "data").iterdir()],
    ),
    "hidden_file": (
        "tulu3_file_name_unusable",
        lambda root: _write_parquet(root / "data" / ".partial.parquet", [_tulu("x", CHAT)]),
    ),
    "not_parquet": (
        "tulu3_parquet_unreadable",
        lambda root: (root / "data" / "train-00001-of-00002.parquet").write_bytes(b"PAR1 no"),
    ),
    "no_messages_column": ("tulu3_columns_missing", _no_messages),
    "nothing_kept": (
        "tulu3_training_rows_missing",
        lambda root: [
            _write_parquet(root / rel, [r for r in rows if r["code"]])
            for rel, rows in TULU3_FILES.items()
        ],
    ),
}


@pytest.mark.parametrize("defect", sorted(TULU3_DEFECTS))
def test_tulu3_unusable_release_blocks_the_source(tmp_path, defect):
    code, damage = TULU3_DEFECTS[defect]
    root = _tulu3_release(tmp_path)
    damage(root)
    target = tmp_path / "absent" if defect == "root_missing" else root
    resolution = sr.resolve_text_lm(_ctx("text_lm", target))
    assert [(p.role, p.split, p.blocker.code) for p in resolution.entry.partitions] == [
        ("train", "train", code)
    ]
    assert resolution.records == () and resolution.exclusions == () and resolution.sources == ()


def test_tulu3_without_pyarrow_blocks_the_source(tmp_path, monkeypatch):
    root = _tulu3_release(tmp_path)
    for name in ("pyarrow", "pyarrow.parquet"):
        monkeypatch.setitem(sys.modules, name, None)
    resolution = sr.resolve_text_lm(_ctx("text_lm", root))
    assert [p.blocker.code for p in resolution.entry.partitions] == ["parquet_reader_unavailable"]


def test_builder_resolves_tulu3_and_keeps_text_out_of_the_summary(tmp_path, capsys):
    root = _tulu3_release(tmp_path)
    code, out, summary = _run_builder(
        tmp_path, ["--tasks", "text_lm"], {"PRISM_TULU3_ROOT": str(root)}
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    assert [(e.task, e.status) for e in manifest.tasks] == [("text_lm", "ready")]
    assert len(manifest.records_for("text_lm")) == 4
    assert "  note: text_lm: rows longer than the trainer's max_length" in capsys.readouterr().out
    for path in (out, summary):
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text and "Argon" not in text and TRAIN_IDS[0] not in text
