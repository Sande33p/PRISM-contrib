"""Tulu 3 (``text_lm``) on the U2 path: language-only rows, left out of U2's runs by decision.

Decided for the U2 runs: Tulu 3 is not trained on. Every production U2 run config excludes
``text_lm`` (``options.exclude_tasks``), so its plan draws the three modality tasks, a third each,
and no Tulu 3 stream is opened. These tests pin that decision and its reason: while the U2 backbone
is frozen and only the projectors train, a Tulu row reaches the backend with no observation and no
features, no trainable tensor is on its path, and in a window it only adds its supervised weight
to the one ``text`` count that every text-route task shares, which scales the modality gradient
down. The Tulu 3 stream keeps its guards for a run that trains a text path, such as the separate
LoRA experiment (``tests/test_u2_backbone_lora.py``). The toy U2 of the backend tests stands in for
the real weights; nothing is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from src.benchmark import plan as bplan
from src.data import modality_u2_streams as ms
from src.data import replay_trace as rt
from src.data import split_manifest as sm
from src.data import tulu3_u2_stream as ts
from src.data.hierarchical_mixture import resolve_hierarchical_preset
from src.data.split_resolvers import TULU3_EVAL_FRACTION
from src.training import arm_workflow as aw
from src.training import backend_train as bt
from src.training import reduction as red

from test_train_u2_backend import install, make_row, model_config, run, section

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_CONFIGS = ("u2_combined_smoke", "u2_production_train", "u2_production_train_intern_s2")
MODALITY_TASKS = ("alm_core", "scits_qa", "kegg_qa")


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture()
def toy(monkeypatch):
    return install(monkeypatch)


def _tulu_root(root: Path, offset: int = 0, count: int = 60) -> Path:
    """Write a Tulu 3 parquet the toy tokenizer reads (whitespace-separated IDs).

    ``offset`` changes every token ID and keeps every length, so two roots differ only in
    content.
    """
    rows = []
    for i in range(count):
        user = " ".join(str(1 + offset + (i + k) % 9) for k in range(3))
        answer = " ".join(str(12 + offset + (i * k) % 11) for k in range(6))
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        rows.append({"id": f"row-{i}", "messages": messages})
    (root / "data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "train-00000-of-00001.parquet")
    return root


def _record(example_id: str, task: str, *, window: int = 0, lane: int = 0, seed: int = 5):
    return SimpleNamespace(
        window=window,
        microbatch=0,
        lane=lane,
        source=task,
        example_id=example_id,
        augmentation_seed=seed,
    )


def _image_row(example_id: str) -> dict:
    """A text-route row with one image observation (the toy model's modality)."""
    row = make_row(example_id, "modality")
    generator = torch.Generator().manual_seed(int.from_bytes(example_id.encode()[:6], "big"))
    image = torch.randn(1, 3, 2, 2, generator=generator)
    row["observations"] = [{"modality": "image", "turn": 0, "input": image}]
    return row


def _load_config(name: str) -> aw.WorkflowConfig:
    path = REPO_ROOT / "configs" / f"{name}.yaml"
    config, _ = bt.workflow_config(
        {"config": str(path)}, arm="u2_native", seed=42, world_size=6, output_dir="out"
    )
    return config


# ---- the run configs leave Tulu 3 out -------------------------------------------------------


@pytest.mark.parametrize("name", RUN_CONFIGS)
def test_text_lm_is_left_out_of_every_run_config(name):
    config = _load_config(name)
    assert config.regime == bplan.MAIN_REGIME and config.options["text_route_only"] is True
    assert config.options["exclude_tasks"] == ["text_lm"] and "text_stream" not in config.options
    weights = resolve_hierarchical_preset(
        aw._text_route_mixture(config), config.regime, expand_buckets=True
    )
    # The Tulu share of PR #21's main regime goes to the three modality tasks, a third each.
    assert set(weights) == set(MODALITY_TASKS)
    assert all(value == pytest.approx(1 / 3) for value in weights.values())
    assert bt.plan_tasks(config) == MODALITY_TASKS
    # The designs' preset is the same mixture.
    mixture_file = REPO_ROOT / "src" / "conf" / "data" / "omnimodal_u2.yaml"
    design = resolve_hierarchical_preset(
        yaml.safe_load(mixture_file.read_text()), "u2_text_route_no_tulu3", expand_buckets=True
    )
    assert design == pytest.approx(weights)
    # The OLMo arm's plan keeps Tulu 3 at 0.10, so the two schedules differ.
    olmo = resolve_hierarchical_preset(bplan.load_mixture(), config.regime, expand_buckets=True)
    assert olmo["text_lm"] == pytest.approx(bplan.MAIN_REPLAY_WEIGHT)


def test_a_tulu_stream_in_a_run_that_excludes_text_lm_is_refused_at_startup():
    """The block would open the Tulu 3 files for rows no record asks for; it is not ignored."""
    path = REPO_ROOT / "configs" / "u2_combined_smoke.yaml"
    options = dict(_load_config("u2_combined_smoke").options)
    data = {"config": str(path), "options": {**options, "text_stream": {"tasks": ["text_lm"]}}}
    with pytest.raises(bt.BackendTrainError, match=r"options.text_stream \(text_lm\)"):
        bt.workflow_config(data, arm="u2_native", seed=42, world_size=6, output_dir="out")
    # Keeping Tulu 3 in the plan with no stream for it is refused at startup too.
    data["options"] = {key: value for key, value in options.items() if key != "exclude_tasks"}
    with pytest.raises(bt.BackendTrainError, match=r"draws \['text_lm'\].*no stream serves"):
        bt.workflow_config(data, arm="u2_native", seed=42, world_size=6, output_dir="out")


def test_the_tulu_stream_still_serves_only_the_manifests_training_rows(tmp_path, monkeypatch):
    """For a run that trains a text path: the train side of the manifest's eval hash."""
    assert "text_lm" in sm.TRAINING_ONLY_SOURCES
    monkeypatch.setenv("PRISM_TULU3_ROOT", str(_tulu_root(tmp_path / "tulu3")))
    stream = ts.stream_from_options({}, SimpleNamespace(ranks=6, output_dir=tmp_path))
    assert stream.tasks == ("text_lm",)
    assert {(d.split, d.eval_fraction) for d in stream._datasets.values()} == {
        ("train", TULU3_EVAL_FRACTION)
    }


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"split": "eval"}, "split must be 'train'"),
        ({"eval_fraction": 0.005}, "eval_fraction must be 0.01"),
        ({"eval_fraction": 0.5}, "eval_fraction must be 0.01"),
        ({"tasks": ["text_lm", "alm_core"]}, "tasks must be \\['text_lm'\\]"),
        ({"tasks": ["alm_core"]}, "tasks must be \\['text_lm'\\]"),
        ({"tasks": "text_lm"}, "tasks must be \\['text_lm'\\]"),
    ],
)
def test_the_stream_refuses_options_that_leave_tulus_training_rows(tmp_path, change, match):
    """Held-out Tulu rows, or Tulu rows in a modality task's slots, are refused.

    The stream checks these options when it is built, with the run's provider (after the
    manifest, the plan and the model load), not at startup.
    """
    root = _tulu_root(tmp_path / "tulu3")
    config = SimpleNamespace(ranks=2, output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match=match):
        ts.stream_from_options({"root": str(root), **change}, config)
    same = {"split": "train", "eval_fraction": TULU3_EVAL_FRACTION, "tasks": ["text_lm"]}
    assert ts.stream_from_options({"root": str(root), **same}, config).tasks == ("text_lm",)


# ---- a Tulu row is a plain language row, and no trainable tensor is on its path -------------


def test_a_tulu_row_reaches_u2_as_a_plain_language_row(tmp_path, toy):
    root = _tulu_root(tmp_path / "tulu3")
    stream = ts.stream_from_options(
        {"root": str(root)}, SimpleNamespace(ranks=1, output_dir=str(tmp_path / "out"))
    )
    provider = bt._StreamRoutedProvider(stream, None)
    record = _record("text_lm:0", "text_lm")
    row = provider.load(record)
    assert row["features"] is None and row["observations"] == []
    seen = []
    original = toy.backend.compile

    def spy(examples, *, mode, rng):
        seen.extend(examples)
        return original(examples, mode=mode, rng=rng)

    toy.backend.compile = spy
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    adapter.prepare([record], [row])
    (example,) = seen
    assert example.observations == ()
    assert [(turn.role, turn.text) for turn in example.turns] == [
        ("user", row["user"]),
        ("assistant", row["answer"]),
    ]


def _window_gradient(adapter, params, microbatches):
    """The gradient ``ModelTrainer._window`` steps on, for one rank and these microbatches.

    Each microbatch is ``(records, rows)``. As in the trainer, the counts pass fixes the
    window's scales before any forward, and each microbatch back-propagates its scaled terms
    plus the zero anchor over every trainable tensor. Also returns, per microbatch, which
    trainable tensors its loss reaches at all.
    """
    for parameter in params:
        parameter.grad = None
    prepared = [adapter.prepare(records, rows) for records, rows in microbatches]
    scales = red.window_scales([dict(item.counts) for item in prepared], weights={bt.TEXT: 1.0})
    terms, reached = [], []
    for item in prepared:
        (term,) = adapter.forward_terms(item)
        terms.append(term)
        paths = torch.autograd.grad(term.numerator, params, retain_graph=True, allow_unused=True)
        reached.append([path is not None for path in paths])
        anchor = sum(parameter.sum() * 0.0 for parameter in params)
        red.microbatch_loss([term], scales, anchor=anchor).backward()
    return terms, reached, [parameter.grad.clone() for parameter in params]


def test_a_language_only_row_gives_no_trainable_tensor_a_gradient(tmp_path, toy):
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    params = [p for group in adapter.trainable_groups().values() for p in group]
    assert params and not any(p.requires_grad for p in model.language_backend.parameters())
    stream = ts.stream_from_options(
        {"root": str(_tulu_root(tmp_path / "tulu3"))},
        SimpleNamespace(ranks=1, output_dir=str(tmp_path / "out")),
    )
    record = _record("text_lm:0", "text_lm")
    tulu = bt.check_row(stream.load(record))
    (term,), (reached,), grads = _window_gradient(adapter, params, [([record], [tulu])])
    # Supervised text, counted like any other text-route row, but no trainable tensor is in
    # its loss's graph: the window's backward reaches them through the zero anchor only.
    assert float(term.count) > 0 and not any(reached)
    assert all(torch.count_nonzero(grad) == 0 for grad in grads)
    # The same path does reach the projector for a row with an observation.
    image = _record("alm_core:0", "alm_core")
    rows = [([image], [_image_row("alm_core:0")])]
    _, (reached,), grads = _window_gradient(adapter, params, rows)
    assert any(reached) and any(torch.count_nonzero(grad) > 0 for grad in grads)


def test_a_tulu_microbatch_only_rescales_the_windows_gradient(tmp_path, toy):
    """Every text-route task adds to one ``text`` count; a Tulu microbatch does nothing else.

    The modality gradient of a window that also holds a Tulu microbatch is the gradient of
    the same window without it, times ``C_mod / (C_mod + C_tulu)``.
    """
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    params = [p for group in adapter.trainable_groups().values() for p in group]
    stream = ts.stream_from_options(
        {"root": str(_tulu_root(tmp_path / "tulu3"))},
        SimpleNamespace(ranks=1, output_dir=str(tmp_path / "out")),
    )
    image = ([_record("alm_core:0", "alm_core")], [_image_row("alm_core:0")])
    text_record = _record("text_lm:0", "text_lm", seed=9)
    tulu = ([text_record], [bt.check_row(stream.load(text_record))])
    (alone,), _, want = _window_gradient(adapter, params, [image])
    (modality, text), _, got = _window_gradient(adapter, params, [image, tulu])
    assert float(modality.count) == float(alone.count)
    factor = float(alone.count) / (float(alone.count) + float(text.count))
    assert 0.0 < factor < 1.0
    for before, after in zip(want, got, strict=True):
        scale = float(before.abs().max())
        torch.testing.assert_close(after, before * factor, rtol=1e-5, atol=1e-6 * scale)


# ---- through the trainer: Tulu content never reaches the trained state ----------------------


def _use_streams(monkeypatch, tulu_root: Path, trace_dir: Path) -> None:
    """Serve text_lm from a real Tulu 3 stream and the modality tasks from image rows."""

    def rows(task, rank):
        return lambda: [_image_row(f"{task}-r{rank}-{i}") for i in range(40)]

    def build(config):
        tulu = ts.stream_from_options({"root": str(tulu_root), "trace_dir": str(trace_dir)}, config)
        modality = [
            ms.ModalityU2Stream(
                task=task,
                label=task,
                factories={rank: rows(task, rank) for rank in range(config.ranks)},
                ranks=config.ranks,
                trace_dir=trace_dir,
            )
            for task in MODALITY_TASKS
        ]
        return bt._StreamRoutedProvider(ms.CombinedStream([tulu, *modality]), None)

    monkeypatch.setattr(bt, "build_provider", build)


def test_the_trained_state_does_not_depend_on_what_the_tulu_rows_say(tmp_path, toy, monkeypatch):
    """Two runs whose Tulu rows differ in every token (same lengths) train the same tensors.

    Their logged objectives differ, so the Tulu rows were consumed; the gradient norms, the
    trainable tensors and the optimizer moments are identical, so nothing of their content
    reached a trainable tensor.
    """
    cfg = section(
        regime="joint_6task_tulu3", windows=3, accumulation=4, options={"text_route_only": True}
    )
    for label, offset in (("a", 0), ("b", 20)):
        root = _tulu_root(tmp_path / f"tulu3-{label}", offset=offset)
        _use_streams(monkeypatch, root, tmp_path / f"trace-{label}")
        assert run(cfg, tmp_path / f"run-{label}").stepped_windows == 3
    plan = rt.SchedulePlan.from_json((tmp_path / "run-a" / aw.PLAN_FILE).read_text())
    planned = {record.source for record in plan.records}
    assert "text_lm" in planned and planned - {"text_lm"}
    logs = {
        label: [
            json.loads(line)
            for line in (tmp_path / f"run-{label}" / aw.LOG_FILE).read_text().splitlines()
        ]
        for label in ("a", "b")
    }
    assert [entry["grad_norm"] for entry in logs["a"]] == [e["grad_norm"] for e in logs["b"]]
    assert [entry["objective"] for entry in logs["a"]] != [e["objective"] for e in logs["b"]]
    first, second = (
        torch.load(
            tmp_path / f"run-{label}" / "checkpoints" / "step-000003" / "state.pt",
            map_location="cpu",
            weights_only=False,
        )
        for label in ("a", "b")
    )
    assert first["trainable"] and set(first["trainable"]) == set(second["trainable"])
    for key, value in first["trainable"].items():
        assert torch.equal(value, second["trainable"][key]), key
    moments, others = first["optimizer"]["state"], second["optimizer"]["state"]
    assert moments and set(moments) == set(others)
    for index, state in moments.items():
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[name], others[index][name]), (index, name)
