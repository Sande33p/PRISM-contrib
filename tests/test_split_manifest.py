"""Tests for the locked split manifest (``src/data/split_manifest.py``).

All fixtures are synthetic. Expected IDs, digests and file bytes come from
independent computations in this file (``hashlib`` and ``json`` applied to
hand-written values, or naive pairwise loops), never from the code under test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from src.data import split_manifest as sm

RELEASE = "pr21@392444b"
SOURCE = sm.SourceRevision("fixture_src", "rev-1", "cache-rev-1")


# ----------------------------------------------------------------------------- oracles


def _canon(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _sha(value: object) -> str:
    return hashlib.sha256(_canon(value)).hexdigest()


def _eid(task: str, *parts: object) -> str:
    """Documented example-ID rule, recomputed independently."""
    return f"{task}:{_sha(['example', task, *parts])[:24]}"


def _gid(namespace: str, *parts: object) -> str:
    """Documented group-ID rule, recomputed independently."""
    return f"{namespace}:{_sha(['group', namespace, *parts])[:24]}"


def _fp(namespace: str, payload: object) -> str:
    return f"{namespace}:{_sha(['fingerprint', namespace, payload])[:24]}"


def _carve_selected(seed: int, fraction: float, parent: str) -> bool:
    """Documented sha256-threshold-v1 carve-out rule, recomputed independently."""
    digest = hashlib.sha256(f"prism-carve-out-v1|{seed}|{parent}".encode()).hexdigest()
    return int(digest[:16], 16) < int(fraction * 2**64)


# ----------------------------------------------------------------------------- fixtures


def rec(
    task: str,
    role: str,
    split: str,
    row: object,
    parent: str,
    *,
    bucket: str = "default",
    namespace: str = "material",
    fingerprints: tuple[str, ...] = (),
    window: sm.TimeWindow | None = None,
    source_free: bool = False,
    shard_key: str | None = None,
    cache_key: str | None = None,
) -> sm.SplitRecord:
    return sm.SplitRecord(
        example_id=_eid(task, split, str(row)),
        task=task,
        split=split,
        role=role,
        bucket=bucket,
        parent_id=_gid(namespace, parent),
        source="fixture_src",
        shard_key=shard_key or f"{task}/{split}/shard-000.jsonl",
        row_key=str(row),
        cache_key=cache_key,
        source_digest=None if source_free else _sha(["source", task, str(row)]),
        target_digest=_sha(["target", task, str(row)]),
        prompt_version="pr21-prompt-v1",
        preprocessing="none",
        fingerprints=fingerprints,
        time_window=window,
    )


def entries_for(records: tuple[sm.SplitRecord, ...]) -> tuple[sm.TaskEntry, ...]:
    """One ready partition per (task, role) seen in the records."""
    roles: dict[str, dict[str, str]] = defaultdict(dict)
    for record in records:
        roles[record.task][record.role] = record.split
    out = []
    for task, by_role in roles.items():
        policy = sm.ValidationPolicy("official_split") if "validation" in by_role else None
        partitions = tuple(sm.Partition(role, split) for role, split in by_role.items())
        out.append(
            sm.TaskEntry(task, partitions, policy) if policy else sm.TaskEntry(task, partitions)
        )
    return tuple(out)


def build(records, tasks=None, **kwargs) -> sm.SplitManifest:
    records = tuple(records)
    return sm.SplitManifest(
        release=RELEASE,
        sources=(SOURCE,),
        tasks=tasks if tasks is not None else entries_for(records),
        records=records,
        **kwargs,
    )


def pair(task: str = "alm_core", train_parent: str = "m1", eval_parent: str = "m2", **kw):
    return (
        rec(task, "train", "train", 1, train_parent, **kw),
        rec(task, "final_eval", "test", 2, eval_parent, **kw),
    )


# ----------------------------------------------------------------------------- IDs and format


def test_ids_follow_the_documented_opaque_formulas():
    assert sm.make_example_id("alm_core", "train", "row-7") == _eid("alm_core", "train", "row-7")
    assert sm.make_group_id("material", "mp-1") == _gid("material", "mp-1")
    assert sm.make_fingerprint("struct", {"a": [1, 2]}) == _fp("struct", {"a": [1, 2]})
    assert sm.make_example_id("alm_core", "x", 1) != sm.make_example_id("alm_core", "x", "1")
    with pytest.raises(sm.SplitManifestError):
        sm.make_example_id("not_a_task", "x")
    with pytest.raises(sm.SplitManifestError):
        sm.make_example_id("alm_core")


def test_manifest_file_matches_a_hand_written_canonical_body():
    train = rec("alm_core", "train", "train", 1, "m1", bucket="understanding/describe")
    final = rec("alm_core", "final_eval", "test", 2, "m2", cache_key="orb/cache-0.npy")
    manifest = build((final, train))

    def record_body(eid, split, role, row, parent, bucket, cache_key):
        return {
            "example_id": eid,
            "task": "alm_core",
            "split": split,
            "role": role,
            "bucket": bucket,
            "parent_id": _gid("material", parent),
            "source": "fixture_src",
            "shard_key": f"alm_core/{split}/shard-000.jsonl",
            "row_key": row,
            "cache_key": cache_key,
            "source_digest": _sha(["source", "alm_core", row]),
            "target_digest": _sha(["target", "alm_core", row]),
            "prompt_version": "pr21-prompt-v1",
            "preprocessing": "none",
            "fingerprints": [],
            "time_window": None,
        }

    train_id, final_id = _eid("alm_core", "train", "1"), _eid("alm_core", "test", "2")
    bodies = {
        train_id: record_body(
            train_id, "train", "train", "1", "m1", "understanding/describe", None
        ),
        final_id: record_body(
            final_id, "test", "final_eval", "2", "m2", "default", "orb/cache-0.npy"
        ),
    }
    expected_body = {
        "schema": "prism.split_manifest",
        "schema_version": 1,
        "release": RELEASE,
        "sources": [{"name": "fixture_src", "revision": "rev-1", "cache_revision": "cache-rev-1"}],
        "tasks": [
            {
                "task": "alm_core",
                "partitions": [
                    {"role": "train", "split": "train", "blocker": None},
                    {"role": "final_eval", "split": "test", "blocker": None},
                ],
                "validation": {
                    "kind": "fixed_final_checkpoint",
                    "seed": None,
                    "fraction": None,
                    "method": None,
                },
            }
        ],
        "records": [bodies[key] for key in sorted(bodies)],
        "exclusions": [],
        "corrections": [],
        "statistics": [],
    }
    expected_digest = hashlib.sha256(_canon(expected_body)).hexdigest()
    assert manifest.digest == expected_digest
    assert (
        sm.dumps_manifest(manifest) == _canon({**expected_body, "digest": expected_digest}) + b"\n"
    )
    # Input order never changes the content or the digest.
    assert build((train, final)).digest == expected_digest


def _edited(manifest: sm.SplitManifest, edit) -> bytes:
    obj = json.loads(sm.dumps_manifest(manifest))
    edit(obj)
    return _canon(obj)


def test_loading_refuses_an_edited_record():
    manifest = build(pair())
    assert sm.loads_manifest(sm.dumps_manifest(manifest)).digest == manifest.digest

    def flip_role(obj):
        obj["records"][0]["role"] = (
            "train" if obj["records"][0]["role"] != "train" else "final_eval"
        )

    def swap_cache_row(obj):
        obj["records"][1]["cache_key"] = "orb/cache-9.npy"

    for edit in (flip_role, swap_cache_row):
        with pytest.raises(sm.ManifestIntegrityError, match="edited"):
            sm.loads_manifest(_edited(manifest, edit))


def test_loading_refuses_non_canonical_or_foreign_content():
    manifest = build(pair())

    def resealed(edit) -> bytes:
        obj = json.loads(sm.dumps_manifest(manifest))
        del obj["digest"]
        edit(obj)
        return _canon({**obj, "digest": _sha(obj)})

    # A resealed body with records out of canonical order is not canonical.
    with pytest.raises(sm.ManifestIntegrityError, match="canonical"):
        sm.loads_manifest(resealed(lambda o: o["records"].reverse()))
    with pytest.raises(sm.ManifestIntegrityError, match="unknown"):
        sm.loads_manifest(resealed(lambda o: o["records"][0].update(raw_text="x")))
    with pytest.raises(sm.ManifestIntegrityError, match="schema_version"):
        sm.loads_manifest(resealed(lambda o: o.update(schema_version=2)))
    with pytest.raises(sm.ManifestIntegrityError, match="invalid"):
        sm.loads_manifest(resealed(lambda o: o["records"][0].update(shard_key="/abs/shard")))
    with pytest.raises(sm.ManifestIntegrityError, match="duplicate JSON key"):
        sm.loads_manifest(b'{"digest": "a", "digest": "b"}')
    with pytest.raises(sm.ManifestIntegrityError, match="constant"):
        sm.loads_manifest(b'{"digest": NaN}')
    with pytest.raises(sm.ManifestIntegrityError, match="pinned"):
        sm.loads_manifest(sm.dumps_manifest(manifest), expected_digest="0" * 64)


def test_manifest_and_records_are_immutable():
    manifest = build(pair())
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.release = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.records[0].role = "final_eval"  # type: ignore[misc]
    assert isinstance(manifest.records, tuple)
    with pytest.raises(TypeError):
        manifest._index["x"] = manifest.records[0]  # type: ignore[index]


@pytest.mark.parametrize(
    "field, value",
    [
        ("example_id", "alm_core:mp-1234"),
        ("example_id", _eid("alm_edit", "train", "1")),
        ("shard_key", "/abs/alm/shard.parquet"),
        ("shard_key", "~/alm/shard.parquet"),
        ("shard_key", "alm/../../etc"),
        ("row_key", "C:\\data\\row"),
        ("parent_id", "material:mp-1234"),
        ("target_digest", "abc"),
        ("split", "harness-only:common"),
    ],
)
def test_records_refuse_raw_ids_and_absolute_keys(field, value):
    with pytest.raises(sm.SplitManifestError):
        dataclasses.replace(rec("alm_core", "train", "train", 1, "m1"), **{field: value})


# ----------------------------------------------------------------------------- partitions


def test_single_held_out_partition_keeps_its_official_name_for_final_scoring():
    records = (
        rec("kegg_qa", "train", "train", 1, "v1", namespace="variant"),
        rec("kegg_qa", "train", "train", 2, "v2", namespace="variant"),
        rec("kegg_qa", "final_eval", "test", 3, "v3", namespace="variant"),
    )
    manifest = build(records)
    entry = manifest.task_entry("kegg_qa")
    assert entry.validation.kind == "fixed_final_checkpoint"
    assert entry.partition("final_eval").split == "test"
    assert manifest.final_eval_ids("kegg_qa") == (_eid("kegg_qa", "test", "3"),)
    assert manifest.example_ids("kegg_qa", "train") == tuple(
        sorted([_eid("kegg_qa", "train", "1"), _eid("kegg_qa", "train", "2")])
    )
    with pytest.raises(sm.SplitManifestError, match="no validation partition"):
        manifest.example_ids("kegg_qa", "validation")
    # A fixed-final-checkpoint task cannot also carry a validation partition.
    with pytest.raises(sm.SplitManifestError, match="fixed_final_checkpoint"):
        sm.TaskEntry(
            "kegg_qa",
            (
                sm.Partition("train", "train"),
                sm.Partition("validation", "val"),
                sm.Partition("final_eval", "test"),
            ),
        )


def test_training_carve_out_follows_the_documented_seeded_rule():
    seed, fraction = 7, 0.3
    parents = [f"m{i}" for i in range(40)]
    train = [rec("alm_core", "train", "train", i, parent) for i, parent in enumerate(parents)]
    # Two rows of the same parent always move together.
    train.append(rec("alm_core", "train", "train", 100, "m3"))
    final = rec("alm_core", "final_eval", "test", 200, "held")
    policy = sm.ValidationPolicy.carve_out(seed, fraction)
    carved = sm.carve_out_validation(train, policy)
    expected_validation = sorted(
        r.example_id for r in train if _carve_selected(seed, fraction, r.parent_id)
    )
    assert 0 < len(expected_validation) < len(train)
    tasks = (
        sm.TaskEntry(
            "alm_core",
            (
                sm.Partition("train", "train"),
                sm.Partition("validation", "train"),
                sm.Partition("final_eval", "test"),
            ),
            policy,
        ),
    )
    manifest = build((*carved, final), tasks)
    assert list(manifest.example_ids("alm_core", "validation")) == expected_validation
    assert {r.split for r in manifest.records_for("alm_core", "validation")} == {"train"}
    train_parents = {r.parent_id for r in manifest.records_for("alm_core", "train")}
    validation_parents = {r.parent_id for r in manifest.records_for("alm_core", "validation")}
    assert not train_parents & validation_parents
    # Moving one extra group by hand breaks the documented rule and is refused.
    moved = next(r for r in carved if r.role == "train")
    tampered = tuple(dataclasses.replace(r, role="validation") if r is moved else r for r in carved)
    with pytest.raises(sm.SplitManifestError, match="does not follow"):
        build((*tampered, final), tasks)


def test_no_authoritative_held_out_ids_blocks_parity_and_labels_the_harness_split():
    blocker = sm.Blocker("no_authoritative_heldout_ids", "the cache split is labelled unspecified")
    tasks = (
        sm.TaskEntry(
            "scits_qa",
            (
                sm.Partition("train", "train"),
                sm.Partition("final_eval", "unspecified", blocker),
                sm.Partition("harness_only", "harness-only:common-v1"),
            ),
        ),
    )
    records = (
        rec("scits_qa", "train", "train", 1, "q1", namespace="question"),
        rec("scits_qa", "harness_only", "harness-only:common-v1", 2, "q2", namespace="question"),
    )
    manifest = build(records, tasks)
    assert manifest.task_entry("scits_qa").status == "blocked"
    with pytest.raises(sm.SplitBlockedError, match="no_authoritative_heldout_ids"):
        manifest.final_eval_ids("scits_qa")
    assert manifest.harness_ids("scits_qa") == (_eid("scits_qa", "harness-only:common-v1", "2"),)
    view = sm.public_view(manifest)
    harness = [p for p in view["tasks"][0]["partitions"] if p["role"] == "harness_only"]
    assert harness[0]["upstream"] is False
    assert {"task": "scits_qa", "role": "final_eval", "reason": "no_authoritative_heldout_ids"} in (
        view["blocked"]
    )
    # The harness split can never carry an upstream name, nor an upstream split the label.
    with pytest.raises(sm.SplitManifestError, match="harness-only"):
        sm.Partition("harness_only", "test")
    with pytest.raises(sm.SplitManifestError, match="reserved"):
        sm.Partition("final_eval", "harness-only:test")
    # An unlabelled or "unspecified" split is never mapped to evaluation or validation.
    for label in ("unspecified", "Unknown", "all"):
        with pytest.raises(sm.SplitManifestError, match="not authoritative"):
            sm.Partition("final_eval", label)
        with pytest.raises(sm.SplitManifestError, match="not authoritative"):
            sm.Partition("validation", label)


def test_blocked_partitions_are_explicit_never_empty():
    blocker = sm.Blocker("dream_training_files_missing", "8 release files are missing")
    tasks = (
        sm.TaskEntry(
            "dream_expr",
            (sm.Partition("train", "train", blocker), sm.Partition("final_eval", "test")),
        ),
    )
    final = rec("dream_expr", "final_eval", "test", 1, "seq1", namespace="sequence")
    manifest = build((final,), tasks)
    with pytest.raises(sm.SplitBlockedError, match="dream_training_files_missing"):
        manifest.example_ids("dream_expr", "train")
    assert manifest.final_eval_ids("dream_expr") == (final.example_id,)
    # A BLOCKED partition holds no records ...
    train = rec("dream_expr", "train", "train", 2, "seq2", namespace="sequence")
    with pytest.raises(sm.SplitManifestError, match="BLOCKED and must hold no records"):
        build((final, train), tasks)
    # ... and a ready partition without records is refused rather than kept empty.
    ready = (sm.TaskEntry("dream_expr", (sm.Partition("train", "train"), tasks[0].partitions[1])),)
    with pytest.raises(sm.SplitManifestError, match="never as an empty split"):
        build((final,), ready)
    # A scored task must declare a final_eval partition, even a BLOCKED one.
    with pytest.raises(sm.SplitManifestError, match="final_eval"):
        sm.TaskEntry("dream_expr", (sm.Partition("train", "train"),))


# ----------------------------------------------------------------------------- disjointness


def _kinds(manifest, **kwargs):
    return [(o.kind, o.key, o.roles, o.tasks) for o in sm.check_disjointness(manifest, **kwargs)]


def test_shared_parent_is_found_and_distinct_parents_pass():
    shared = build(pair(train_parent="m1", eval_parent="m1"))
    assert _kinds(shared) == [
        ("parent", _gid("material", "m1"), ("train", "final_eval"), ("alm_core",))
    ]
    with pytest.raises(sm.SplitLeakError, match="parent"):
        sm.assert_disjoint(shared)
    clean = build(
        (*pair(train_parent="m1", eval_parent="m2"), rec("alm_core", "train", "train", 3, "m1"))
    )
    assert _kinds(clean) == []
    sm.assert_disjoint(clean)


def test_parent_shared_across_related_tasks_is_found():
    records = (
        *pair("alm_core", train_parent="m1", eval_parent="m2"),
        rec("alm_edit", "train", "train", 3, "m3"),
        rec("alm_edit", "final_eval", "eval", 4, "m1"),
    )
    overlaps = sm.check_disjointness(build(records))
    assert [(o.kind, o.key, o.roles, o.tasks, o.cross_task) for o in overlaps] == [
        ("parent", _gid("material", "m1"), ("train", "final_eval"), ("alm_core", "alm_edit"), True)
    ]
    assert overlaps[0].example_ids == tuple(
        sorted([_eid("alm_core", "train", "1"), _eid("alm_edit", "eval", "4")])
    )
    # The same parent in the same role of two tasks is not a leak.
    same_role = (
        *pair("alm_core", train_parent="m1", eval_parent="m2"),
        rec("alm_edit", "train", "train", 3, "m1"),
        rec("alm_edit", "final_eval", "eval", 4, "m4"),
    )
    assert _kinds(build(same_role)) == []


def test_duplicate_structure_fingerprint_is_found():
    structure = _fp("struct", {"formula": "NaCl", "sites": 2})
    other = _fp("struct", {"formula": "KCl", "sites": 2})
    records = (
        rec("alm_edit", "train", "train", 1, "m1", fingerprints=(structure,)),
        rec("alm_edit", "final_eval", "eval", 2, "m2", fingerprints=(other, structure)),
    )
    assert _kinds(build(records)) == [
        ("fingerprint", structure, ("train", "final_eval"), ("alm_edit",))
    ]
    distinct = (
        rec("alm_edit", "train", "train", 1, "m1", fingerprints=(structure,)),
        rec("alm_edit", "final_eval", "eval", 2, "m2", fingerprints=(other,)),
    )
    assert _kinds(build(distinct)) == []


def _windowed(windows):
    """Records (task scits_forecast) for (row, role, series, start, end) tuples."""
    split = {"train": "train", "validation": "val", "final_eval": "test"}
    return tuple(
        rec(
            "scits_forecast",
            role,
            split[role],
            row,
            f"w{row}",
            namespace="window",
            window=sm.TimeWindow(_gid("series", series), start, end),
        )
        for row, role, series, start, end in windows
    )


def test_partially_overlapping_time_windows_are_found_not_just_equal_keys():
    overlapping = _windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 50, 150)])
    assert _kinds(build(overlapping)) == [
        ("time_window", _gid("series", "s1"), ("train", "final_eval"), ("scits_forecast",))
    ]
    touching = _windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 100, 200)])
    assert _kinds(build(touching)) == []
    other_series = _windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s2", 0, 100)])
    assert _kinds(build(other_series)) == []
    # A long training window stays active across later short windows.
    nested = _windowed(
        [
            (1, "train", "s1", 0, 1000),
            (2, "train", "s1", 10, 20),
            (3, "final_eval", "s1", 500, 510),
        ]
    )
    overlaps = sm.check_disjointness(build(nested))
    assert [o.example_ids for o in overlaps] == [
        tuple(sorted([_eid("scits_forecast", "train", "1"), _eid("scits_forecast", "test", "3")]))
    ]


def test_time_window_overlaps_match_a_naive_pairwise_oracle():
    rng = random.Random(20261230)
    roles = ("train", "validation", "final_eval")
    windows = []
    for row in range(120):
        start = rng.randrange(0, 400)
        windows.append(
            (row, roles[row % 3], f"s{rng.randrange(3)}", start, start + rng.randrange(1, 40))
        )
    manifest = build(_windowed(windows))
    split = {"train": "train", "validation": "val", "final_eval": "test"}
    expected: dict[str, set[str]] = defaultdict(set)
    for a in windows:
        for b in windows:
            if a[2] == b[2] and a[1] != b[1] and a[3] < b[4] and b[3] < a[4]:
                expected[_gid("series", a[2])].add(_eid("scits_forecast", split[a[1]], str(a[0])))
    found = {
        o.key: set(o.example_ids)
        for o in sm.check_disjointness(manifest)
        if o.kind == "time_window"
    }
    assert expected and found == expected


def test_time_windows_are_half_open_so_touching_windows_do_not_overlap():
    s1, s2 = _gid("series", "s1"), _gid("series", "s2")
    base = sm.TimeWindow(s1, 0, 100)
    # [0, 100) and [100, 200) share no instant; [0, 100) and [99, 200) share [99, 100).
    touching = sm.TimeWindow(s1, 100, 200)
    one_unit = sm.TimeWindow(s1, 99, 200)
    other_series = sm.TimeWindow(s2, 0, 100)
    assert (base.overlaps(touching), touching.overlaps(base)) == (False, False)
    assert (base.overlaps(one_unit), one_unit.overlaps(base)) == (True, True)
    assert (base.overlaps(other_series), other_series.overlaps(base)) == (False, False)
    assert base.overlaps(sm.TimeWindow(s1, 0, 100))

    disjoint = build(_windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 100, 200)]))
    assert sm.check_disjointness(disjoint) == ()
    sm.assert_disjoint(disjoint)

    leak = build(_windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s1", 99, 200)]))
    both = tuple(
        sorted([_eid("scits_forecast", "train", "1"), _eid("scits_forecast", "test", "2")])
    )
    assert [(o.kind, o.key, o.example_ids) for o in sm.check_disjointness(leak)] == [
        ("time_window", s1, both)
    ]
    with pytest.raises(sm.SplitLeakError, match="time_window"):
        sm.assert_disjoint(leak)

    separate = build(_windowed([(1, "train", "s1", 0, 100), (2, "final_eval", "s2", 0, 100)]))
    assert sm.check_disjointness(separate) == ()
    sm.assert_disjoint(separate)


# ----------------------------------------------------------------------------- corrections


def test_corrections_keep_the_reference_split_next_to_the_corrected_one():
    records = pair(train_parent="m1", eval_parent="m1")
    leaking = records[0].example_id
    manifest = build(
        (*records, rec("alm_core", "train", "train", 3, "m3")),
        corrections=(sm.Correction(leaking, "shares_parent_with_final_eval"),),
    )
    assert _kinds(manifest, corrected=False) == [
        ("parent", _gid("material", "m1"), ("train", "final_eval"), ("alm_core",))
    ]
    assert _kinds(manifest) == []
    assert manifest.record(leaking).role == "train"
    assert manifest.is_corrected(leaking)
    assert leaking in manifest.example_ids("alm_core", "train", corrected=False)
    assert leaking not in manifest.example_ids("alm_core", "train")
    view = sm.public_view(manifest)
    assert view["corrections"] == [
        {"task": "alm_core", "code": "shares_parent_with_final_eval", "count": 1}
    ]
    train_sizes = [r["examples"] for r in view["sizes"] if r["role"] == "train"]
    reference_sizes = [r["examples"] for r in view["reference_sizes"] if r["role"] == "train"]
    assert (train_sizes, reference_sizes) == ([1], [2])
    assert len(view["reference_overlaps"]) == 1 and view["overlaps"] == []


# ----------------------------------------------------------------------------- statistics


def test_training_only_statistics_check_fails_when_held_out_rows_were_used():
    train = [
        rec("dream_expr", "train", "train", i, f"s{i}", namespace="sequence") for i in range(4)
    ]
    final = rec("dream_expr", "final_eval", "test", 9, "s9", namespace="sequence")
    other = rec("kegg_qa", "train", "train", 1, "v1", namespace="variant")
    other_final = rec("kegg_qa", "final_eval", "test", 2, "v2", namespace="variant")
    manifest = build((*train, final, other, other_final))
    labels = {r.example_id: value for r, value in zip(train, (1.0, 2.0, 3.0, 6.0), strict=True)}
    labels[final.example_id] = 100.0
    train_ids = [r.example_id for r in train]
    digest = sm.assert_training_only(manifest, "dream_expr", train_ids)
    assert digest == _sha(["fit", manifest.digest, "dream_expr", sorted(train_ids)])
    # Pinned values computed by hand from the training rows: mean 3.0.
    pinned = {"target_mean": 3.0}
    assert (
        sm.compare_statistics(pinned, {"target_mean": sum(labels[i] for i in train_ids) / 4}) == ()
    )
    leaked_ids = [*train_ids, final.example_id]
    with pytest.raises(sm.SplitLeakError, match="final_eval row"):
        sm.assert_training_only(manifest, "dream_expr", leaked_ids)
    leaked_mean = sum(labels[i] for i in leaked_ids) / 5
    assert sm.compare_statistics(pinned, {"target_mean": leaked_mean}) != ()
    with pytest.raises(sm.SplitLeakError, match="belongs to kegg_qa"):
        sm.assert_training_only(manifest, "dream_expr", [*train_ids, other.example_id])
    with pytest.raises(sm.SplitLeakError, match="not in the manifest"):
        sm.assert_training_only(manifest, "dream_expr", [_eid("dream_expr", "train", "77")])
    assert sm.compare_statistics({"a": 1.0}, {"b": 1.0}) == (
        "a: pinned but not refitted",
        "b: refitted but not pinned",
    )


def test_training_only_check_refuses_a_training_row_excluded_by_a_correction():
    train = [
        rec("dream_expr", "train", "train", i, f"s{i}", namespace="sequence") for i in range(4)
    ]
    final = rec("dream_expr", "final_eval", "test", 9, "s9", namespace="sequence")
    corrected = train[3].example_id
    manifest = build(
        (*train, final),
        corrections=(sm.Correction(corrected, "shares_parent_with_final_eval"),),
    )
    assert manifest.record(corrected).role == "train" and manifest.is_corrected(corrected)
    with pytest.raises(sm.SplitLeakError, match="excluded by a correction") as refused:
        sm.assert_training_only(manifest, "dream_expr", [r.example_id for r in train])
    assert corrected in str(refused.value)
    assert "1 rows are not training rows" in str(refused.value)
    # The other training rows still pass, with the documented fit digest.
    rest = sorted(r.example_id for r in train[:3])
    digest = sm.assert_training_only(manifest, "dream_expr", rest)
    assert digest == _sha(["fit", manifest.split_digest, "dream_expr", rest])
    # The digest binds the corrected split: the same rows without the correction
    # bind a different split digest.
    plain = build((*train, final))
    assert plain.split_digest != manifest.split_digest
    assert sm.assert_training_only(plain, "dream_expr", rest) == _sha(
        ["fit", plain.split_digest, "dream_expr", rest]
    )


# ----------------------------------------------------------------------------- files and views


def test_write_refuses_to_overwrite_a_different_manifest(tmp_path: Path):
    path = tmp_path / "splits" / "manifest.json"
    first = build(pair())
    assert sm.write_manifest(path, first) is True
    original = path.read_bytes()
    assert sm.write_manifest(path, first) is False
    changed = build(pair(eval_parent="m9"))
    with pytest.raises(sm.ManifestOverwriteError, match="different manifest"):
        sm.write_manifest(path, changed)
    assert path.read_bytes() == original
    assert sm.load_manifest(path, expected_digest=first.digest).digest == first.digest
    assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.json"]


def test_public_view_holds_no_raw_text_keys_or_paths():
    secrets = {
        "shard": "alm/raw_release/shard-SECRET-000.parquet",
        "row": "row-SECRET-7",
        "cache": "orbv3/cache-SECRET.npy",
        "detail": "missing dream/train_sequences_SECRET.fa",
    }
    blocker = sm.Blocker("dream_training_files_missing", secrets["detail"])
    records = (
        rec("alm_core", "train", "train", 1, "m1", shard_key=secrets["shard"]),
        dataclasses.replace(
            rec("alm_core", "final_eval", "test", 2, "m2", cache_key=secrets["cache"]),
            row_key=secrets["row"],
        ),
        rec("dream_expr", "final_eval", "test", 3, "s3", namespace="sequence"),
    )
    tasks = (
        *entries_for(records[:2]),
        sm.TaskEntry(
            "dream_expr",
            (sm.Partition("train", "train", blocker), sm.Partition("final_eval", "test")),
        ),
    )
    manifest = build(records, tasks)
    private = sm.dumps_manifest(manifest).decode()
    assert all(value in private for value in secrets.values())
    view = json.dumps(sm.public_view(manifest, include_records=True))
    for value in secrets.values():
        assert value not in view
    assert "SECRET" not in view
    public_record_fields = set(sm.public_view(manifest, include_records=True)["records"][0])
    assert public_record_fields == {
        "example_id",
        "task",
        "role",
        "split",
        "bucket",
        "parent_id",
        "source_digest",
        "target_digest",
        "corrected",
    }


def test_partition_digest_changes_when_one_cache_row_is_swapped():
    records = pair(cache_key="orb/cache-0.npy")
    manifest = build(records)
    swapped = build((records[0], dataclasses.replace(records[1], cache_key="orb/cache-1.npy")))
    assert manifest.partition_digest("alm_core", "train") == swapped.partition_digest(
        "alm_core", "train"
    )
    assert manifest.partition_digest("alm_core", "final_eval") != swapped.partition_digest(
        "alm_core", "final_eval"
    )
    assert manifest.digest != swapped.digest


def test_source_free_examples_are_counted_per_bucket():
    records = (
        rec("alm_edit", "train", "train", 1, "m1", bucket="generate", source_free=True),
        rec("alm_edit", "train", "train", 2, "m2", bucket="generate"),
        rec("alm_edit", "final_eval", "eval", 3, "m3", bucket="generate", source_free=True),
    )
    sizes = [row.to_dict() for row in sm.split_sizes(build(records))]
    assert sizes == [
        {
            "task": "alm_edit",
            "role": "train",
            "split": "train",
            "bucket": "generate",
            "examples": 2,
            "source_free": 1,
        },
        {
            "task": "alm_edit",
            "role": "final_eval",
            "split": "eval",
            "bucket": "generate",
            "examples": 1,
            "source_free": 1,
        },
    ]


def test_importing_the_manifest_module_stays_light():
    code = (
        "import sys; import src.data.split_manifest; "
        "heavy = [m for m in ('torch', 'transformers', 'numpy', 'pandas') if m in sys.modules]; "
        "print(heavy)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.stdout.strip() == "[]"


# ----------------------------------------------------------------------------- builder CLI


def _write_kegg_tree(root: Path, rows) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in rows]
    (root / "questions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _kegg_fixture_resolver(ctx):
    """Synthetic resolver: split labels come from the rows, never from directories."""
    from src.data import split_resolvers as sr

    text = (ctx.root / "questions.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    role_of = {"train": "train", "test": "final_eval"}
    records = tuple(
        sm.SplitRecord(
            example_id=sm.make_example_id("kegg_qa", row["split"], row["id"]),
            task="kegg_qa",
            split=row["split"],
            role=role_of[row["split"]],
            bucket="default",
            parent_id=sm.make_group_id("pathway", row["pathway"]),
            source="kegg_fixture",
            shard_key="questions.jsonl",
            row_key=row["id"],
            source_digest=None,
            target_digest=hashlib.sha256(row["answer"].encode()).hexdigest(),
            prompt_version="fixture-v1",
            preprocessing="none",
        )
        for row in rows
    )
    entry = sm.TaskEntry(
        "kegg_qa", (sm.Partition("train", "train"), sm.Partition("final_eval", "test"))
    )
    return sr.TaskResolution(entry, records, sources=(sm.SourceRevision("kegg_fixture", "r1"),))


KEGG_ROWS = (
    {"id": "q1", "split": "train", "pathway": "map00010", "answer": "glycolysis"},
    {"id": "q2", "split": "train", "pathway": "map00020", "answer": "tca"},
    {"id": "q3", "split": "test", "pathway": "map00030", "answer": "pentose"},
)


def _run_builder(tmp_path: Path, argv, environ, resolvers=None):
    from tools import build_split_manifest as builder

    out, summary = tmp_path / "out" / "manifest.json", tmp_path / "out" / "summary.json"
    base = ["--release", RELEASE, "--out", str(out), "--summary", str(summary)]
    registry = {"kegg_qa": _kegg_fixture_resolver} if resolvers is None else resolvers
    code = builder.main([*base, *argv], environ=environ, resolvers=registry)
    return code, out, summary


def test_builder_writes_manifest_and_public_summary_from_a_synthetic_tree(tmp_path, capsys):
    root = _write_kegg_tree(tmp_path / "data" / "kegg", KEGG_ROWS)
    code, out, summary = _run_builder(
        tmp_path, ["--tasks", "kegg_qa,dream_expr"], {"PRISM_KEGG_ROOT": str(root)}
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    assert manifest.example_ids("kegg_qa", "train") == tuple(
        sorted([_eid("kegg_qa", "train", "q1"), _eid("kegg_qa", "train", "q2")])
    )
    assert manifest.final_eval_ids("kegg_qa") == (_eid("kegg_qa", "test", "q3"),)
    assert manifest.group_of(_eid("kegg_qa", "test", "q3")) == _gid("pathway", "map00030")
    # No PRISM_DREAM_ROOT: the task is BLOCKED with a reason, not skipped or empty.
    dream = manifest.task_entry("dream_expr")
    assert [(role, b.code) for role, b in dream.blockers] == [
        ("train", "data_root_not_configured"),
        ("final_eval", "data_root_not_configured"),
    ]
    with pytest.raises(sm.SplitBlockedError):
        manifest.example_ids("dream_expr", "train")
    text = summary.read_text(encoding="utf-8")
    view = json.loads(text)
    assert view["manifest_digest"] == manifest.digest
    assert str(tmp_path) not in text and "questions.jsonl" not in text
    assert "glycolysis" not in text and '"q1"' not in text
    printed = capsys.readouterr().out
    assert "BLOCKED dream_expr train: data_root_not_configured" in printed
    assert str(tmp_path) not in printed


def test_builder_refuses_to_overwrite_a_manifest_with_different_content(tmp_path, capsys):
    root = _write_kegg_tree(tmp_path / "data" / "kegg", KEGG_ROWS)
    env = {"PRISM_KEGG_ROOT": str(root)}
    code, out, _ = _run_builder(tmp_path, ["--tasks", "kegg_qa"], env)
    assert code == 0
    first = out.read_bytes()
    assert _run_builder(tmp_path, ["--tasks", "kegg_qa"], env)[0] == 0
    assert "unchanged manifest.json" in capsys.readouterr().out
    moved = [dict(row, split="test") if row["id"] == "q2" else row for row in KEGG_ROWS]
    _write_kegg_tree(root, moved)
    code, out, _ = _run_builder(tmp_path, ["--tasks", "kegg_qa"], env)
    assert code == 1
    assert "refusing to overwrite manifest.json" in capsys.readouterr().err
    assert out.read_bytes() == first


def test_builder_flags_win_over_env_and_missing_resolvers_are_blocked(tmp_path):
    root = _write_kegg_tree(tmp_path / "data" / "kegg", KEGG_ROWS)
    env = {"PRISM_KEGG_ROOT": str(tmp_path / "absent"), "PRISM_SCITS_ROOT": str(tmp_path)}
    code, out, _ = _run_builder(
        tmp_path, ["--tasks", "kegg_qa,scits_qa", "--kegg-root", str(root)], env
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    assert len(manifest.example_ids("kegg_qa", "train")) == 2
    scits = manifest.task_entry("scits_qa")
    assert {b.code for _, b in scits.blockers} == {"no_resolver"}


def test_builder_carve_out_moves_whole_training_groups_by_the_documented_rule(tmp_path):
    rows = [
        {"id": f"q{i}", "split": "train", "pathway": f"map{i // 2:05d}", "answer": f"a{i}"}
        for i in range(40)
    ] + [{"id": "t1", "split": "test", "pathway": "map99999", "answer": "t"}]
    root = _write_kegg_tree(tmp_path / "data" / "kegg", rows)
    code, out, _ = _run_builder(
        tmp_path,
        ["--tasks", "kegg_qa", "--carve-out", "kegg_qa=11:0.3"],
        {"PRISM_KEGG_ROOT": str(root)},
    )
    assert code == 0
    manifest = sm.load_manifest(out)
    expected_validation = sorted(
        _eid("kegg_qa", "train", row["id"])
        for row in rows
        if row["split"] == "train" and _carve_selected(11, 0.3, _gid("pathway", row["pathway"]))
    )
    assert 0 < len(expected_validation) < 40
    assert list(manifest.example_ids("kegg_qa", "validation")) == expected_validation
    assert manifest.task_entry("kegg_qa").partition("validation").split == "train"
    assert len(manifest.example_ids("kegg_qa", "train")) == 40 - len(expected_validation)
    assert sm.check_disjointness(manifest) == ()


@pytest.mark.parametrize(
    "argv",
    [
        ["--carve-out", "kegg_qa=seven:0.1"],
        ["--carve-out", "kegg_qa=1:1.5"],
        ["--carve-out", "text_lm=1:0.1"],
        ["--tasks", "kegg_qa,kegg_qa"],
        ["--tasks", "not_a_task"],
    ],
)
def test_builder_rejects_bad_usage(tmp_path, argv):
    with pytest.raises(SystemExit) as info:
        _run_builder(tmp_path, argv, {})
    assert info.value.code == 2
