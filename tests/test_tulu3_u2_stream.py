"""Tulu 3 U2 stream: same rows and order as the native reader, folded to U2 strings."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from src.data.omnimodal_builder import Tulu3ParquetDataset
from src.data.tulu3_u2_stream import (
    Tulu3U2Dataset,
    Tulu3U2Stream,
    fingerprint,
    fold_messages,
    stream_from_options,
)


class CharTokenizer:
    eos_token_id = 1

    @staticmethod
    def encode(text, add_special_tokens=False):
        return [ord(c) + 2 for c in text]


def _msg(role, content):
    return {"role": role, "content": content}


def _rows(count=40):
    rows = []
    for i in range(count):
        if i % 9 == 4:
            messages = [_msg("system", "sys"), _msg("user", f"q{i}")]  # no answer
        elif i % 9 == 7:
            messages = [_msg("user", f"q{i}"), _msg("assistant", "   ")]  # empty answer
        else:
            messages = [_msg("user", f"q{i}"), _msg("assistant", f"a{i}")]
        rows.append({"id": f"row-{i}", "messages": messages})
    return rows


def _write(root, rows, shards=2, group=5):
    root.mkdir(parents=True, exist_ok=True)
    size = -(-len(rows) // shards)
    for index in range(shards):
        part = rows[index * size : (index + 1) * size]
        pq.write_table(
            pa.Table.from_pylist(part), root / f"part-{index}.parquet", row_group_size=group
        )
    return root


def _answers_ar(root, **kwargs):
    dataset = Tulu3ParquetDataset(root, CharTokenizer(), max_length=10_000, **kwargs)
    out = []
    for item in dataset:
        ids = [t for t in item["text_labels"].tolist() if t >= 2]
        out.append("".join(chr(t - 2) for t in ids))
    return out


def test_order_matches_native_reader(tmp_path):
    root = _write(tmp_path / "t", _rows())
    for rank, world in ((0, 1), (0, 2), (1, 2), (2, 3)):
        ar = _answers_ar(root, rank=rank, world_size=world, eval_fraction=0.3)
        u2 = [
            r["answer"]
            for r in Tulu3U2Dataset(root, rank=rank, world_size=world, eval_fraction=0.3)
        ]
        assert u2 == ar
        assert u2


def test_eval_split_matches(tmp_path):
    root = _write(tmp_path / "t", _rows())
    ar = _answers_ar(root, rank=0, world_size=1, split="eval", eval_fraction=0.3)
    u2 = [
        r["answer"]
        for r in Tulu3U2Dataset(root, rank=0, world_size=1, split="eval", eval_fraction=0.3)
    ]
    assert u2 == ar and u2


def test_ranks_are_disjoint_and_cover(tmp_path):
    root = _write(tmp_path / "t", _rows())
    first = [r["answer"] for r in Tulu3U2Dataset(root, rank=0, world_size=2, eval_fraction=0.3)]
    second = [r["answer"] for r in Tulu3U2Dataset(root, rank=1, world_size=2, eval_fraction=0.3)]
    whole = [r["answer"] for r in Tulu3U2Dataset(root, rank=0, world_size=1, eval_fraction=0.3)]
    assert not set(first) & set(second)
    assert sorted(first + second) == sorted(whole)


def test_deterministic(tmp_path):
    root = _write(tmp_path / "t", _rows())
    one = list(Tulu3U2Dataset(root, rank=1, world_size=2))
    two = list(Tulu3U2Dataset(root, rank=1, world_size=2))
    assert one == two


def test_folding():
    assert fold_messages([_msg("user", "u"), _msg("assistant", "a")]) == {
        "system": None,
        "user": "u",
        "answer": "a",
    }
    folded = fold_messages(
        [
            _msg("system", "s1"),
            _msg("system", "s2"),
            _msg("user", "u1"),
            _msg("assistant", "a1"),
            _msg("user", "u2"),
            _msg("assistant", "a2"),
            _msg("user", "trailing"),
        ]
    )
    assert folded == {
        "system": "s1\n\ns2",
        "user": "User: u1\n\nAssistant: a1\n\nUser: u2",
        "answer": "a2",
    }


@pytest.mark.parametrize(
    "messages",
    [
        [_msg("system", "s"), _msg("user", "u")],
        [_msg("user", "u"), _msg("assistant", " ")],
        [_msg("assistant", "a")],
        [_msg("user", "u"), _msg("assistant", "a <crystal_start>")],
        [_msg("user", "u"), _msg("tool", "x"), _msg("assistant", "a")],
        [],
        None,
    ],
)
def test_skipped_rows(messages):
    assert fold_messages(messages) is None


def test_u2_markers_and_max_chars_skip(tmp_path):
    rows = [
        {"id": "a", "messages": [_msg("user", "ok"), _msg("assistant", "fine")]},
        {"id": "b", "messages": [_msg("user", "ok"), _msg("assistant", "x <think> y")]},
        {"id": "c", "messages": [_msg("user", "z" * 100), _msg("assistant", "long")]},
    ]
    root = _write(tmp_path / "t", rows, shards=1)
    assert [
        r["answer"] for r in Tulu3U2Dataset(root, rank=0, world_size=1, eval_fraction=0.01)
    ] == [
        "fine",
        "long",
    ]
    capped = Tulu3U2Dataset(root, rank=0, world_size=1, eval_fraction=0.01, max_chars=50)
    assert [r["answer"] for r in capped] == ["fine"]


def test_fingerprint_stable():
    row = {"system": None, "user": "u", "answer": "a"}
    assert fingerprint(row) == fingerprint(dict(row))
    assert fingerprint(row) != fingerprint({**row, "answer": "b"})
    assert fingerprint(row) != fingerprint({**row, "system": ""})


def _record(window, microbatch, lane, source="text_lm"):
    return SimpleNamespace(
        window=window,
        microbatch=microbatch,
        lane=lane,
        source=source,
        example_id=f"{source}:{lane}",
    )


def _stream(root, tmp_path, ranks=2):
    return Tulu3U2Stream(root=root, ranks=ranks, trace_dir=tmp_path / "trace", eval_fraction=0.3)


def test_stream_serves_rank_streams_and_logs(tmp_path):
    root = _write(tmp_path / "t", _rows())
    expected = {
        r: [x["answer"] for x in Tulu3U2Dataset(root, rank=r, world_size=2, eval_fraction=0.3)]
        for r in (0, 1)
    }
    stream = _stream(root, tmp_path)
    got = {0: [], 1: []}
    for window in range(2):
        for lane in range(4):
            row = stream.load(_record(window, 0, lane))
            got[lane % 2].append(row["answer"])
            assert row["example_id"] == f"text_lm:{lane}"
    assert got[0] == expected[0][:4] and got[1] == expected[1][:4]
    lines = (tmp_path / "trace" / "u2_stream_rank0.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["position"] == 1
    # a second run over the same rows logs the same fingerprints
    again = Tulu3U2Stream(root=root, ranks=2, trace_dir=tmp_path / "trace2", eval_fraction=0.3)
    for window in range(2):
        for lane in range(4):
            again.load(_record(window, 0, lane))
    assert (tmp_path / "trace2" / "u2_stream_rank0.jsonl").read_text() == "\n".join(lines) + "\n"


def test_stream_resume_skips_and_truncates(tmp_path):
    root = _write(tmp_path / "t", _rows())
    full = _stream(root, tmp_path)
    answers = [full.load(_record(w, 0, 0))["answer"] for w in range(4)]
    resumed = _stream(root, tmp_path)
    assert resumed.load(_record(2, 0, 0))["answer"] == answers[2]
    lines = (tmp_path / "trace" / "u2_stream_rank0.jsonl").read_text().splitlines()
    assert [json.loads(x)["window"] for x in lines] == [0, 1, 2]


def test_stream_cursors_name_the_rank_file_and_are_checked_on_resume(tmp_path):
    root = _write(tmp_path / "t", _rows())
    full = _stream(root, tmp_path)
    for window in range(3):
        full.load(_record(window, 0, 0))
    lines = (tmp_path / "trace" / "u2_stream_rank0.jsonl").read_text().splitlines()
    assert full.cursors(0) == {
        "u2_stream_rank0.jsonl": {"rows": 3, "chain": json.loads(lines[-1])["chain"]}
    }
    assert full.cursors(1) == {"u2_stream_rank1.jsonl": {"rows": 0, "chain": ""}}
    plan = SimpleNamespace(records=[_record(window, 0, 0) for window in range(4)])
    cursors = {**full.cursors(0), **full.cursors(1)}
    resumed = _stream(root, tmp_path)
    resumed.begin(3, plan, cursors)
    assert resumed.cursors(0) == full.cursors(0)
    with pytest.raises(ValueError, match="position 2 .* saved this stream at position 3"):
        _stream(root, tmp_path).begin(2, plan, cursors)  # the cursors of window 3, not 2


def test_stream_resume_without_trace_refused(tmp_path):
    root = _write(tmp_path / "t", _rows())
    with pytest.raises(ValueError, match="missing"):
        _stream(root, tmp_path).load(_record(3, 0, 0))


def test_stream_wraps_epochs_and_refuses_other_tasks(tmp_path):
    root = _write(tmp_path / "t", _rows(6), shards=1)
    stream = Tulu3U2Stream(root=root, ranks=1, trace_dir=tmp_path / "trace", eval_fraction=0.99)
    stream._datasets[0].split = "eval"
    first = [stream.load(_record(i, 0, 0))["answer"] for i in range(8)]
    assert first[0] in first[1:] or len(set(first)) < len(first)
    with pytest.raises(ValueError, match="not served"):
        stream.load(_record(9, 0, 0, source="alm_core"))


def test_stream_from_options(tmp_path):
    root = _write(tmp_path / "t", _rows())
    config = SimpleNamespace(ranks=2, output_dir=str(tmp_path / "out"))
    stream = stream_from_options({"root": str(root)}, config)
    assert stream.ranks == 2 and stream.trace_dir == tmp_path / "out" / "stream_trace"
    with pytest.raises(ValueError, match="unknown"):
        stream_from_options({"root": str(root), "bogus": 1}, config)
