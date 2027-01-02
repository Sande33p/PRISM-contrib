"""``src/train.py`` trains ``u2_native`` through ``src.training.backend_train`` (CPU, toy U2).

The backend is the real ``create_backend`` over the module-form toy of the M13 tests, handed to
a real ``UnifiedTransformer`` (stand-in encoders; nothing is downloaded). The run is the arm
workflow's loop: plan, S7 reduction, trace, checkpoint, resume. The two-process test uses the
gloo backend on CPU. Results are wiring evidence, not checkpoint parity.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import socket
from pathlib import Path

import pytest
import src.model as model_module
import torch
import torch.distributed as dist
from src.backends import factory
from src.benchmark import olmo_reference as ref
from src.config import ModelConfig
from src.data import replay_trace as rt
from src.training import arm_workflow as aw
from src.training import backend_train as bt
from src.training import reduction as red
from torch import nn

from test_frontend_shared import _Image, _Series, _Text
from test_u2_backend_adapter import toy_backend

pytestmark = pytest.mark.unit

LOADER = "test_train_u2_backend:make_loader"
SIZES = dict(
    vocab_size=32,
    d_model=16,
    d_text=16,
    d_img=6,
    d_ts=5,
    ts_variates=2,
    max_ts_length=3,
    num_layers=1,
    num_heads=2,
    num_experts=2,
    num_experts_per_token=1,
    dropout=0.0,
    max_seq_len=16,
)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _digits(key: str, count: int) -> list[int]:
    raw = hashlib.sha256(key.encode()).digest()
    return [1 + raw[i] % 38 for i in range(count)]


def make_row(example_id: str, task: str) -> dict:
    """A deterministic text row; even hashes also carry one image observation."""
    row = {
        "example_id": example_id,
        "system": None,
        "user": " ".join(map(str, _digits(example_id + "u", 3))),
        "answer": " ".join(map(str, _digits(example_id + "a", 7))),
        "features": None,
        "task": task,
    }
    if hashlib.sha256(example_id.encode()).digest()[0] % 2 == 0:
        generator = torch.Generator().manual_seed(int.from_bytes(example_id.encode()[:6], "big"))
        row["observations"] = [
            {"modality": "image", "turn": 0, "input": torch.randn(1, 3, 2, 2, generator=generator)}
        ]
    return row


def make_loader(config):
    return make_row


def stand_ins(monkeypatch):
    monkeypatch.setattr(model_module, "ImageEncoder", _Image)
    monkeypatch.setattr(model_module, "TimeSeriesEncoder", _Series)
    monkeypatch.setattr(model_module, "TextEncoder", _Text)


def model_config(**fields):
    values = dict(
        backend="u2_native",
        backend_preset="u2_native",
        backend_options={},
        modalities=["text", "image"],
        **SIZES,
    )
    values.update(fields)
    return ModelConfig(**values)


def install(monkeypatch):
    """Patch the library encoders and the backend factory; return the toy."""
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    stand_ins(monkeypatch)
    toy = toy_backend(monkeypatch)
    monkeypatch.setattr(factory, "create_language_backend", lambda *a, **k: toy.backend)
    return toy


def section(**changes):
    values = dict(
        regime="single_alm_core",
        windows=3,
        accumulation=1,
        ranks=2,
        save_every=1,
        eval_every=1,
        warmup_steps=0,
        dry_run=True,
        options={"example_loader": LOADER},
    )
    values.update(changes)
    return {bt.SECTION: values}


def run(cfg, out, *, rank=0, world_size=1, **kwargs):
    torch.manual_seed(7)
    return bt.train_adapter_backend(
        cfg,
        model_config(),
        rank=rank,
        world_size=world_size,
        device="cpu",
        output_dir=str(out),
        seed=1,
        **kwargs,
    )


def backbone_state(toy):
    return {k: v.clone() for k, v in toy.backend.module.state_dict().items()}


@pytest.fixture()
def toy(monkeypatch):
    return install(monkeypatch)


def test_single_process_run_trains_the_frontend_and_leaves_the_backbone(tmp_path, toy):
    before = backbone_state(toy)
    result = run(section(), tmp_path / "run")
    assert result.stepped_windows == 3 and result.next_window == 3
    assert len(result.checkpoints) == 3
    for name, value in toy.backend.module.state_dict().items():
        assert torch.equal(value, before[name]), name
    out = tmp_path / "run" / "checkpoints" / "step-000003"
    assert {p.name for p in out.iterdir()} >= {"state.pt", "meta.json", "trace_rank0.json"}
    state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
    assert any(key.startswith("connector.") for key in state["trainable"])
    assert not any("language_backend" in key for key in state["trainable"])


def test_the_reference_ranks_are_simulated_on_one_process(tmp_path, toy):
    result = run(section(ranks=2), tmp_path / "run")
    assert result.stepped_windows == 3
    meta = json.loads((tmp_path / "run" / "checkpoints" / "step-000003" / "meta.json").read_text())
    assert meta["schema"] == aw.CHECKPOINT_SCHEMA
    assert (tmp_path / "run" / "checkpoints" / "step-000003" / "trace_rank1.json").exists()


def test_resume_equals_the_uninterrupted_run(tmp_path, toy):
    run(section(), tmp_path / "whole")
    first = section(until_window=2)
    run(first, tmp_path / "split")
    resumed = section(resume=str(tmp_path / "split" / "checkpoints" / "step-000002"))
    done = run(resumed, tmp_path / "split2")
    assert done.next_window == 3 and len(done.checkpoints) == 1
    load = lambda root: torch.load(  # noqa: E731
        root / "checkpoints" / "step-000003" / "state.pt", map_location="cpu", weights_only=False
    )
    want, got = load(tmp_path / "whole"), load(tmp_path / "split2")
    _same(want, got)


def _same(want, got):
    assert type(want) is type(got)
    if isinstance(want, torch.Tensor):
        assert torch.equal(want, got)
    elif isinstance(want, dict):
        assert set(want) == set(got)
        for key in want:
            _same(want[key], got[key])
    elif isinstance(want, (list, tuple)):
        assert len(want) == len(got)
        for a, b in zip(want, got, strict=True):
            _same(a, b)


def test_a_resume_from_another_config_is_refused(tmp_path, toy):
    run(section(until_window=1), tmp_path / "a")
    other = section(resume=str(tmp_path / "a" / "checkpoints" / "step-000001"), grad_clip=0.5)
    with pytest.raises(aw.WorkflowError):
        run(other, tmp_path / "b")


def test_observations_reach_the_backend_through_observation_records(tmp_path, toy):
    seen = []
    original = toy.backend.compile

    def spy(examples, *, mode, rng):
        seen.append([len(e.turns) and len(e.observations) for e in examples])
        return original(examples, mode=mode, rng=rng)

    toy.backend.compile = spy
    run(section(windows=2), tmp_path / "run")
    flat = [count for batch in seen for count in batch]
    assert 0 in flat and 1 in flat


def test_nemotron_is_still_refused():
    with pytest.raises(
        NotImplementedError, match="no training workflow.*'nemotron_diffusion'.*no fallback"
    ):
        bt.require_backend("nemotron_diffusion")
    assert bt.require_backend("u2_native")


def test_only_the_text_route_is_supported(tmp_path, toy):
    class Record:
        source = "dna_variant_effect"
        example_id = "x"

    provider = bt.BackendExampleProvider(make_row)
    with pytest.raises(bt.BackendTrainError, match="structured decoders"):
        provider.load(Record())


def test_config_errors(tmp_path):
    base = dict(arm="u2_native", seed=1, world_size=2, output_dir=str(tmp_path))
    with pytest.raises(bt.BackendTrainError, match="reference topology"):
        bt.workflow_config(section(ranks=6)[bt.SECTION], **base)
    with pytest.raises(bt.BackendTrainError, match="unknown u2_train options"):
        bt.workflow_config(section(options={"bogus": 1})[bt.SECTION], **base)
    with pytest.raises(bt.BackendTrainError, match="not 'olmo_pr21_ar'"):
        bt.workflow_config(section(arm="olmo_pr21_ar")[bt.SECTION], **base)
    config, controls = bt.workflow_config(section(ranks=2)[bt.SECTION], **{**base, "world_size": 1})
    assert controls["simulated"] and config.output_dir == str(tmp_path)


# ---- arm outputs go under the run's output directory ----------------------------------------


def _config_file(tmp_path, **changes):
    """Write a run config file like the shipped smoke configs (no output_dir, no seed)."""
    values = {**section()[bt.SECTION], "arm": "u2_native", **changes}
    path = tmp_path / "u2_run.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return path


def test_a_config_file_without_output_dir_writes_under_the_run_dir(tmp_path, toy, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    run_dir = tmp_path / "hydra-run"
    cfg = {bt.SECTION: {"config": str(_config_file(tmp_path, ranks=2))}}
    result = run(cfg, run_dir)
    assert result.next_window == 3
    assert list(cwd.iterdir()) == []  # nothing relative to the working directory
    entries = {path.name for path in run_dir.iterdir()}
    assert {aw.RUN_FILE, aw.PLAN_FILE, aw.LOG_FILE, "perf.jsonl", "checkpoints"} <= entries
    assert all(path.startswith(str(run_dir)) for path in result.checkpoints)
    described = json.loads((run_dir / aw.RUN_FILE).read_text())
    assert described["config"]["output_dir"] == str(run_dir)


@pytest.mark.parametrize(
    ("configured", "inline", "expected"),
    [
        (None, None, "run"),
        ("sub/arm", None, "run/sub/arm"),
        ("ABSOLUTE", None, "elsewhere"),
        ("sub/arm", "inline", "run/inline"),
    ],
)
def test_output_dir_is_resolved_against_the_run_dir(tmp_path, configured, inline, expected):
    changes = {}
    if configured == "ABSOLUTE":
        changes["output_dir"] = str(tmp_path / "elsewhere")
    elif configured is not None:
        changes["output_dir"] = configured
    data = {"config": str(_config_file(tmp_path, **changes))}
    if inline is not None:
        data["output_dir"] = inline
    config, _ = bt.workflow_config(
        data, arm="u2_native", seed=5, world_size=1, output_dir=str(tmp_path / "run")
    )
    assert config.output_dir == str(tmp_path / expected)


def test_a_relative_run_dir_is_made_absolute_and_bad_values_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bt.run_output_dir(None, "out") == str(Path.cwd() / "out")
    for bad in ("", "  ", 5):
        with pytest.raises(bt.BackendTrainError, match="output_dir"):
            bt.run_output_dir(bad, "out")


def test_the_run_seed_is_system_seed_and_ranks_fall_back_to_the_world_size(tmp_path):
    path = _config_file(tmp_path)
    data = json.loads(path.read_text())
    del data["ranks"]
    path.write_text(json.dumps(data), encoding="utf-8")
    base = dict(arm="u2_native", world_size=1, output_dir=str(tmp_path))
    config, controls = bt.workflow_config({"config": str(path)}, seed=5, **base)
    assert (config.seed, config.ranks) == (5, 1) and "simulated" not in controls
    # A seed in the run config may repeat system.seed but never replace it.
    pinned = _config_file(tmp_path, seed=42, ranks=2)
    with pytest.raises(bt.BackendTrainError, match="seed 42 is not system.seed 5"):
        bt.workflow_config({"config": str(pinned)}, seed=5, **base)
    config, controls = bt.workflow_config({"config": str(pinned)}, seed=42, **base)
    assert (config.seed, config.ranks) == (42, 2) and controls["simulated"]
    with pytest.raises(bt.BackendTrainError, match="seed 43 is not system.seed 42"):
        bt.workflow_config({"config": str(pinned), "seed": 43}, seed=42, **base)


# ---- Hydra settings of a src/train.py run --------------------------------------------------


def test_hydra_settings_fill_what_the_run_config_leaves_out(tmp_path):
    path = _config_file(tmp_path)
    data = json.loads(path.read_text())
    for key in ("windows", "save_every", "eval_every"):
        del data[key]
    path.write_text(json.dumps(data), encoding="utf-8")
    cfg = {
        "training": {
            "max_steps": 7,
            "save_every_n_steps": 3,
            "eval_every_n_steps": 2,
            "gradient_accumulation_steps": 1,
            "u2": {"grad_clip": 0.5, "text_route_only": True},
        },
        "data": {"sample_every": "microbatch"},
    }
    config, _ = bt.workflow_config(
        {"config": str(path)},
        arm="u2_native",
        seed=1,
        world_size=1,
        output_dir=str(tmp_path),
        cfg=cfg,
    )
    assert (config.windows, config.save_every, config.eval_every) == (7, 3, 2)
    assert config.grad_clip == 0.5 and config.options["text_route_only"] is True
    assert config.options["example_loader"] == LOADER


def test_a_run_config_that_disagrees_with_hydra_is_refused(tmp_path):
    path = _config_file(tmp_path, grad_clip=1.0)
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    section_data = {
        "config": str(path),
        "options": {"example_loader": LOADER, "text_route_only": True},
    }
    cfg = {"training": {"max_steps": 5, "u2": {"grad_clip": 0.5, "text_route_only": False}}}
    with pytest.raises(bt.BackendTrainError) as error:
        bt.workflow_config(section_data, **base, cfg=cfg)
    message = str(error.value)
    for part in (
        "windows is 3 but training.max_steps is 5",
        "grad_clip is 1.0 but training.u2.grad_clip is 0.5",
        "options.text_route_only is True but training.u2.text_route_only is False",
    ):
        assert part in message
    # Agreeing values pass; numbers agree by value, booleans only with booleans.
    cfg = {"training": {"max_steps": 3, "learning_rate": 0.00005, "u2": {"grad_clip": 1}}}
    config, _ = bt.workflow_config({"config": str(path)}, **base, cfg=cfg)
    assert (config.windows, config.grad_clip, config.learning_rate) == (3, 1.0, 5e-5)
    with pytest.raises(bt.BackendTrainError, match="dry_run is True but training.u2.dry_run is 1"):
        bt.workflow_config({"config": str(path)}, **base, cfg={"training": {"u2": {"dry_run": 1}}})


@pytest.mark.parametrize(
    ("u2", "match"),
    [
        ({"trace_dir": "traces"}, r"training\.u2\.trace_dir"),
        ({"example_store": {"rows_dir": "rows"}}, r"training\.u2\.example_store\.rows_dir"),
        ({"plan": "plan.json"}, r"\['training\.u2\.plan'\]"),
        ({"resume_verify": False}, "resume_verify must stay true"),
    ],
)
def test_training_u2_keys_this_path_cannot_honor_are_refused(tmp_path, u2, match):
    with pytest.raises(bt.BackendTrainError, match=match):
        bt.workflow_config(
            {"config": str(_config_file(tmp_path))},
            arm="u2_native",
            seed=1,
            world_size=1,
            output_dir=str(tmp_path),
            cfg={"training": {"u2": u2}},
        )


def test_training_max_steps_sets_the_windows_of_a_run(tmp_path, toy):
    values = section()[bt.SECTION]
    del values["windows"]

    def stop(window, microbatch):
        # Ignoring training.max_steps would fall back to 5000 windows; stop such a run at once.
        return window >= 2

    result = run({bt.SECTION: values, "training": {"max_steps": 2}}, tmp_path / "run", stop=stop)
    assert result.next_window == 2 and len(result.log) == 2
    described = json.loads((tmp_path / "run" / aw.RUN_FILE).read_text())
    assert described["config"]["windows"] == 2


def test_a_mixture_preset_other_than_the_planned_mixture_is_refused(tmp_path):
    path = _config_file(tmp_path)  # regime single_alm_core
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    mixture = "src/conf/data/omnimodal_u2.yaml"
    same = {"data": {"mixture_config": mixture, "mixture_preset": "single_alm_core"}}
    bt.workflow_config({"config": str(path)}, **base, cfg=same)
    other = {"data": {"mixture_config": mixture, "mixture_preset": "single_kegg_qa"}}
    with pytest.raises(bt.BackendTrainError, match="'single_kegg_qa' .* is not the mixture"):
        bt.workflow_config({"config": str(path)}, **base, cfg=other)
    # The text-route preset is joint_6task_tulu3 restricted to the text-route tasks.
    joint = _config_file(tmp_path, regime="joint_6task_tulu3")
    route = {"data": {"mixture_config": mixture, "mixture_preset": "u2_text_route_tulu3"}}
    with pytest.raises(bt.BackendTrainError, match="regime 'joint_6task_tulu3' \\("):
        bt.workflow_config({"config": str(joint)}, **base, cfg=route)
    restricted = {**route, "training": {"u2": {"text_route_only": True}}}
    config, _ = bt.workflow_config({"config": str(joint)}, **base, cfg=restricted)
    assert config.options["text_route_only"] is True
    # Without text_lm (options.exclude_tasks) only the preset without Tulu 3 is that mixture.
    options = {"example_loader": LOADER, "text_route_only": True, "exclude_tasks": ["text_lm"]}
    no_tulu = _config_file(tmp_path, regime="joint_6task_tulu3", options=options)
    with pytest.raises(bt.BackendTrainError, match="tasks without \\['text_lm'\\] \\("):
        bt.workflow_config({"config": str(no_tulu)}, **base, cfg=restricted)
    design = {
        "data": {"mixture_config": mixture, "mixture_preset": "u2_text_route_no_tulu3"},
        "training": {"u2": {"text_route_only": True}},
    }
    config, _ = bt.workflow_config({"config": str(no_tulu)}, **base, cfg=design)
    assert config.options["exclude_tasks"] == ["text_lm"]
    assert bt.plan_tasks(config) == ("alm_core", "scits_qa", "kegg_qa")


@pytest.mark.parametrize(
    "regime", ["joint_6task_tulu3", "joint_6task_uniform", "single_alm_core", "pair_crystal"]
)
def test_without_mixture_config_the_preset_is_read_from_the_arm_mixture(tmp_path, regime):
    """Without ``data.mixture_config`` the preset comes from the mixture the plan samples.

    Not from PR #21's current ``omnimodal_mixture.yaml``: since 5dd4ee9 it splits ALM Core into
    five buckets, which the arm plans do not sample, so each shared preset drawing alm_core
    would be refused although it states the planned mixture.
    """
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    path = _config_file(tmp_path, regime=regime)
    design = {"data": {"mixture_preset": regime}}
    config, _ = bt.workflow_config({"config": str(path)}, **base, cfg=design)
    assert "alm_core" in bt.plan_tasks(config)
    # A preset that is not the planned mixture is still refused.
    with pytest.raises(bt.BackendTrainError, match="'single_kegg_qa' .* is not the mixture"):
        bt.workflow_config(
            {"config": str(path)}, **base, cfg={"data": {"mixture_preset": "single_kegg_qa"}}
        )
    # So is the same preset of the bucketed file when a design sets that file.
    bucketed = {"data": {"mixture_config": ref.MIXTURE_PATH, "mixture_preset": regime}}
    with pytest.raises(bt.BackendTrainError, match=r"\(alm_core/arxiv .* is not the mixture"):
        bt.workflow_config({"config": str(path)}, **base, cfg=bucketed)


@pytest.mark.parametrize(
    ("regime", "options", "match"),
    [
        ("joint_6task_tulu3", {"exclude_tasks": ["text_lm"]}, "needs options.text_route_only"),
        ("joint_6task_tulu3", {"exclude_tasks": "text_lm"}, "must be a list of task IDs"),
        ("joint_6task_tulu3", {"exclude_tasks": ["text_lm"] * 2}, "lists a task twice"),
        ("joint_6task_tulu3", {"exclude_tasks": ["kegg_qa"]}, r"only \['text_lm'\], not"),
        ("single_kegg_qa", {"exclude_tasks": ["text_lm"]}, r"cannot exclude \['text_lm'\]"),
    ],
)
def test_exclude_tasks_is_checked_before_the_manifest_loads(tmp_path, regime, options, match):
    """Only text_lm can be left out, of a text-route plan that draws it; checked at startup."""
    route = {} if "needs" in match else {"text_route_only": True}
    path = _config_file(
        tmp_path, regime=regime, options={"example_loader": LOADER, **route, **options}
    )
    with pytest.raises(bt.BackendTrainError, match=match):
        bt.workflow_config(
            {"config": str(path)}, arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path)
        )


def test_the_configured_streams_must_match_the_planned_tasks(tmp_path):
    """Checked at startup: no stream for a task the plan never draws, none missing."""
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    streams = {task: {"root": "unused"} for task in ("alm_core", "scits_qa", "kegg_qa")}
    plan = {"text_route_only": True, "exclude_tasks": ["text_lm"], "native_streams": streams}

    def check(regime, options):
        path = _config_file(tmp_path, regime=regime, options=options)
        return bt.workflow_config({"config": str(path)}, **base)

    config, _ = check("joint_6task_tulu3", plan)
    assert bt.plan_tasks(config) == tuple(streams)
    # A Tulu 3 stream in a run that excludes text_lm is refused, not ignored.
    with pytest.raises(bt.BackendTrainError, match="options.text_stream \\(text_lm\\)"):
        check("joint_6task_tulu3", {**plan, "text_stream": {"tasks": ["text_lm"]}})
    # So is a modality stream the regime never draws.
    with pytest.raises(bt.BackendTrainError, match="options.native_streams.alm_core"):
        check("single_kegg_qa", {"text_route_only": True, "native_streams": streams})
    # A planned task with no stream stops here unless the example loader serves it.
    missing = {**plan, "native_streams": {"alm_core": {}, "kegg_qa": {}}}
    with pytest.raises(bt.BackendTrainError, match="draws \\['scits_qa'\\].*no stream serves"):
        check("joint_6task_tulu3", missing)
    config, _ = check("joint_6task_tulu3", {**missing, "example_loader": LOADER})
    assert "scits_qa" not in config.options["native_streams"]
    # Without text_route_only the plan draws the structured-decoder tasks, which no stream serves.
    with pytest.raises(bt.BackendTrainError, match="set options.text_route_only"):
        check("joint_6task_tulu3", {"native_streams": streams})


# ---- resume through PRISM's resume setting ---------------------------------------------------


def test_training_resume_from_checkpoint_resumes_the_run(tmp_path, toy):
    run(section(), tmp_path / "whole")
    run(section(until_window=2), tmp_path / "split")
    checkpoint = tmp_path / "split" / "checkpoints" / "step-000002"
    cfg = {**section(), "training": {"resume_from_checkpoint": str(checkpoint)}}
    done = run(cfg, tmp_path / "split2")
    assert done.next_window == 3 and len(done.checkpoints) == 1
    load = lambda root: torch.load(  # noqa: E731
        root / "checkpoints" / "step-000003" / "state.pt", map_location="cpu", weights_only=False
    )
    _same(load(tmp_path / "whole"), load(tmp_path / "split2"))
    # Still the verified resume: a checkpoint of another config is refused before any change.
    other = {**section(grad_clip=0.5), "training": {"resume_from_checkpoint": str(checkpoint)}}
    with pytest.raises(aw.CheckpointMismatchError, match="config_digest"):
        run(other, tmp_path / "other")


def test_resume_settings_that_cannot_be_honored_are_refused(tmp_path):
    base = dict(arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path))
    data = {"config": str(_config_file(tmp_path)), "resume": "a/step-000002"}
    elsewhere = {"training": {"resume_from_checkpoint": "b/step-000002"}}
    with pytest.raises(bt.BackendTrainError, match="give one checkpoint"):
        bt.workflow_config(data, **base, cfg=elsewhere)
    same = {"training": {"resume_from_checkpoint": os.path.abspath("a/step-000002")}}
    _, controls = bt.workflow_config(data, **base, cfg=same)
    assert controls["resume"] == os.path.abspath("a/step-000002")
    weights = {"training": {"resume_weights_only": "w/step-000002"}}
    with pytest.raises(bt.BackendTrainError, match="resume_weights_only"):
        bt.workflow_config({"config": data["config"]}, **base, cfg=weights)
    _, controls = bt.workflow_config({"config": data["config"]}, **base, cfg={"training": {}})
    assert "resume" not in controls


# ---- run configs ------------------------------------------------------------------------------


def test_the_train_arm_production_config_is_refused_with_the_reason(tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs" / "u2_production.yaml"
    with pytest.raises(
        bt.BackendTrainError, match=r"\['backend_options', 'device'\] are tools/train_arm.py"
    ):
        bt.workflow_config(
            {"config": str(path)}, arm="u2_native", seed=42, world_size=6, output_dir=str(tmp_path)
        )


@pytest.mark.parametrize(
    "name",
    ["u2_kegg_smoke", "u2_combined_smoke", "u2_production_train", "u2_production_train_intern_s2"],
)
def test_the_shipped_smoke_configs_write_under_the_run_dir(tmp_path, name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    config, _ = bt.workflow_config(
        {"config": str(path)}, arm="u2_native", seed=42, world_size=6, output_dir=str(tmp_path)
    )
    assert config.output_dir == str(tmp_path)


def test_a_frozen_frontend_has_nothing_to_train(tmp_path, monkeypatch):
    install(monkeypatch)
    cfg = model_config(modalities=["text"])
    with pytest.raises(aw.NothingToTrainError):
        bt.train_adapter_backend(
            section(), cfg, rank=0, world_size=1, device="cpu", output_dir=str(tmp_path), seed=1
        )


# ---- gradient sync over the trainable tensors only -------------------------------------------


def _params(count=2, size=3, grads=None):
    params = [nn.Parameter(torch.zeros(size)) for _ in range(count)]
    for p, g in zip(params, grads or [], strict=False):
        p.grad = None if g is None else torch.full((size,), float(g))
    return params


def test_sync_is_the_mean_and_skips_unreached_tensors():
    ranks = [_params(grads=[2.0, None]), _params(grads=[4.0, None])]
    syncs = [bt.GradientSync(p, world_size=2, all_reduce=lambda b: None) for p in ranks]
    # Two-phase emulation: fill both buffers, sum, then let each rank read the sum.
    fills = []
    for sync in syncs:
        total = sum(sync.sizes)
        buf = torch.zeros(total + len(sync.params))
        offset = 0
        for i, (p, n) in enumerate(zip(sync.params, sync.sizes, strict=True)):
            if p.grad is not None:
                buf[offset : offset + n] = p.grad
                buf[total + i] = 1.0
            offset += n
        fills.append(buf)
    summed = sum(fills)
    for sync in syncs:
        sync._all_reduce = lambda b, s=summed: b.copy_(s)
        sync()
    for p in (ranks[0][0], ranks[1][0]):
        assert torch.equal(p.grad, torch.full((3,), 3.0))
    for group in ranks:
        assert group[1].grad is None


def test_the_frozen_backbone_is_not_in_the_synced_set(toy, monkeypatch):
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    synced = {id(p) for params in adapter.trainable_groups().values() for p in params}
    backbone = {id(p) for p in model.language_backend.parameters()}
    assert synced and not synced & backbone
    assert all(p.requires_grad for params in adapter.trainable_groups().values() for p in params)


# ---- two processes over gloo -----------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank, world, port, out, extra, queue, same_start=False, poison=None):
    out = out[rank] if isinstance(out, list) else out
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    patch = pytest.MonkeyPatch()
    try:
        install(patch)
        # Different starting points by default: rank 0's must win. ``same_start`` also gives the
        # frozen stand-in encoders one value on every rank, as a shared system.seed does.
        torch.manual_seed(100 if same_start else 100 + rank)
        model = bt.build_model(model_config(), "cpu")
        stop = None
        if poison is not None and rank in poison["ranks"]:
            stop = Poison(_trainable(model), poison["windows"]).stop
        result = bt.train_adapter_backend(
            section(**extra),
            model_config(),
            rank=rank,
            world_size=world,
            device="cpu",
            output_dir=out,
            seed=1,
            model=model,
            stop=stop,
        )
        digest = hashlib.sha256(
            b"".join(p.detach().numpy().tobytes() for p in _trainable(model))
        ).hexdigest()
        queue.put((rank, result.next_window, result.log, digest, None))
    except BaseException as error:  # noqa: BLE001
        queue.put((rank, None, None, None, repr(error)))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch(out, *, logs=None, digests=None, same_start=False, poison=None, **extra):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    out = [str(item) for item in out] if isinstance(out, list) else str(out)
    procs = [
        ctx.Process(target=_worker, args=(r, 2, port, out, extra, queue, same_start, poison))
        for r in range(2)
    ]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=240) for _ in procs]
    for proc in procs:
        proc.join(timeout=60)
    assert all(error is None for *_, error in results), results
    if logs is not None:
        logs.update({rank: log for rank, _, log, _, _ in results})
    if digests is not None:
        digests.update({rank: digest for rank, _, _, digest, _ in results})
    return {rank: window for rank, window, *_ in results}


def test_two_gloo_ranks_train_checkpoint_and_resume(tmp_path):
    whole = tmp_path / "whole"
    assert _launch(whole) == {0: 3, 1: 3}
    metrics = [json.loads(row) for row in (whole / "perf.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1, 2, 3]
    assert all(row["global_batch_size"] == 2 and row["loss"] > 0 for row in metrics)
    step = whole / "checkpoints" / "step-000003"
    assert {p.name for p in step.iterdir()} >= {"state.pt", "trace_rank0.json", "trace_rank1.json"}

    split = tmp_path / "split"
    assert _launch(split, until_window=2) == {0: 2, 1: 2}
    resumed = tmp_path / "resumed"
    again = _launch(resumed, resume=str(split / "checkpoints" / "step-000002"))
    assert again == {0: 3, 1: 3}
    load = lambda root: torch.load(  # noqa: E731
        root / "checkpoints" / "step-000003" / "state.pt", map_location="cpu", weights_only=False
    )
    _same(load(whole), load(resumed))


def test_two_gloo_ranks_clip_the_cross_rank_mean_gradient(tmp_path, toy):
    """Real GradientSync: the clip sees the synced mean, so every rank logs one pre-clip norm.

    It is the norm of the one-process run that simulates both ranks (whose gradient is the
    objective's, see the oracle test below); a clip before the sync would log each rank's own.
    """
    logs = {}
    assert _launch(tmp_path / "gloo", logs=logs, same_start=True, accumulation=2) == {0: 3, 1: 3}
    torch.manual_seed(100)  # the start every gloo rank used
    simulated = bt.train_adapter_backend(
        section(accumulation=2),
        model_config(),
        rank=0,
        world_size=1,
        device="cpu",
        output_dir=str(tmp_path / "simulated"),
        seed=1,
    )
    want = [entry["grad_norm"] for entry in simulated.log]
    assert len(want) == 3 and all(norm > 0 for norm in want)
    for rank in (0, 1):
        assert [entry["grad_norm"] for entry in logs[rank]] == pytest.approx(want, rel=1e-5)
        assert [entry["objective"] for entry in logs[rank]] == pytest.approx(
            [entry["objective"] for entry in simulated.log], rel=1e-9
        )


class _BeginFailsOnRankOne:
    """The configured provider, with a ``begin`` that refuses to start on rank 1 only."""

    def __init__(self, inner):
        self.inner = inner

    def begin(self, start_window, plan):
        if dist.get_rank() == 1:
            raise bt.BackendTrainError("rank 1 cannot resume its stream")

    def load(self, record):
        return self.inner.load(record)


def _begin_worker(rank, world, port, out, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    # A short timeout: without the agreement rank 0 would wait in the first window's collective.
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=60)
    )
    patch = pytest.MonkeyPatch()
    try:
        install(patch)
        real = bt.build_provider
        patch.setattr(bt, "build_provider", lambda config: _BeginFailsOnRankOne(real(config)))
        bt.train_adapter_backend(
            section(),
            model_config(),
            rank=rank,
            world_size=world,
            device="cpu",
            output_dir=out,
            seed=1,
        )
        queue.put((rank, None))
    except BaseException as error:  # noqa: BLE001
        queue.put((rank, f"{type(error).__name__}: {error}"))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_a_begin_refused_on_one_gloo_rank_stops_every_rank(tmp_path):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_begin_worker, args=(r, 2, port, str(tmp_path / "run"), queue))
        for r in range(2)
    ]
    for proc in procs:
        proc.start()
    errors = dict(queue.get(timeout=240) for _ in procs)
    for proc in procs:
        proc.join(timeout=60)
    assert errors[1] == "BackendTrainError: rank 1 cannot resume its stream"
    assert errors[0] == (
        "WorkflowError: the data streams of 1 other rank(s) refused to start at window 0; "
        "their own error says why"
    )
    assert not (tmp_path / "run" / aw.LOG_FILE).exists()  # no window ran


# ---- a non-finite gradient never reaches the weights -----------------------------------------


def _trainable(model):
    return [p for name, p in model.named_parameters() if p.requires_grad]


class Poison:
    """Replace the trainable gradients by NaN during chosen windows (the loss stays finite)."""

    def __init__(self, params, windows):
        self.window = -1
        self.windows = set(windows)
        for parameter in params:
            parameter.register_hook(self._hook)

    def _hook(self, grad):
        return torch.full_like(grad, float("nan")) if self.window in self.windows else grad

    def stop(self, window, microbatch):
        self.window = window
        return False


def test_a_non_finite_gradient_skips_the_window_on_the_u2_path(tmp_path, toy):
    torch.manual_seed(7)
    model = bt.build_model(model_config(), "cpu")
    poison = Poison(_trainable(model), {1})
    starts = {}

    def stop(window, microbatch):
        if microbatch == 0:
            starts[window] = [p.detach().clone() for p in _trainable(model)]
        return poison.stop(window, microbatch)

    result = run(section(max_nonfinite_windows=2), tmp_path / "run", model=model, stop=stop)
    assert result.next_window == 3 and result.stepped_windows == 2
    assert [entry["nonfinite_grad"] for entry in result.log] == [None, "nan", None]
    assert all(torch.equal(a, b) for a, b in zip(starts[1], starts[2], strict=True))
    rows = [json.loads(line) for line in (tmp_path / "run" / aw.LOG_FILE).read_text().splitlines()]
    assert [row["stepped"] for row in rows] == [True, False, True]
    # The default limit of 1 stops the run at the first such window.
    fresh = bt.build_model(model_config(), "cpu")
    with pytest.raises(aw.NonFiniteGradientError, match="window 1"):
        run(section(), tmp_path / "default", model=fresh, stop=Poison(_trainable(fresh), {1}).stop)


def test_a_non_finite_gradient_on_one_gloo_rank_is_skipped_by_every_rank(tmp_path):
    """Rank 0 alone produces the NaN gradient; both ranks skip that window and stay equal."""
    logs, digests = {}, {}
    poison = {"ranks": [0], "windows": [1]}
    windows = _launch(
        tmp_path / "gloo", logs=logs, digests=digests, poison=poison, max_nonfinite_windows=2
    )
    assert windows == {0: 3, 1: 3}
    for rank in (0, 1):
        assert [entry["stepped"] for entry in logs[rank]] == [True, False, True]
        assert logs[rank][1]["nonfinite_grad"] is not None
        assert [entry["nonfinite_streak"] for entry in logs[rank]] == [0, 1, 0]
    assert digests[0] == digests[1]
    perf = [json.loads(row) for row in (tmp_path / "gloo" / "perf.jsonl").read_text().splitlines()]
    assert [row["step"] for row in perf] == [1, 2, 3] and perf[1]["nonfinite_grad"] == "nan"


# ---- the clipped gradient is the gradient of the logged objective ----------------------------


def _total_norm(params, grads):
    """The trainer's logged norm: clip_grad_norm_'s total, here with nothing clipped."""
    for parameter, grad in zip(params, grads, strict=True):
        parameter.grad = grad
    try:
        used = [p for p in params if p.grad is not None]
        return float(nn.utils.clip_grad_norm_(used, float("inf")))
    finally:
        for parameter in params:
            parameter.grad = None


def test_the_logged_grad_norm_is_the_gradient_norm_of_the_logged_objective(
    tmp_path, toy, monkeypatch
):
    """The clip acts on the gradient of the objective the log reports, nothing else.

    The objective is one weighted mean over every microbatch of the window on every reference
    rank: the summed per-target losses over the summed target weights. The oracle runs the
    trainer's own rank views and takes one autograd gradient of that mean. A sum, a mean of
    per-microbatch means or a missing rank average gives a different norm, so a wrong
    normalization cannot pass.
    """
    torch.manual_seed(7)
    model = bt.build_model(model_config(), "cpu")
    adapter = bt.ModelArmAdapter(model, arm="u2_native", count_fn=bt.u2_counts)
    config, _ = bt.workflow_config(
        section(windows=1, accumulation=3)[bt.SECTION],
        arm="u2_native",
        seed=1,
        world_size=1,
        output_dir=str(tmp_path),
    )
    assert config.ranks == 2  # two simulated reference ranks, three microbatches each
    manifest = aw.load_manifest(config)
    plan = aw.build_plan(config, manifest)
    provider = bt.build_provider(config)
    params = [p for group in adapter.trainable_groups().values() for p in group]
    model.train()
    feed = rt.PlanFeed(plan, ranks=config.ranks, reshard=rt.contiguous_reshard)
    units = []  # one (numerator, weight) per microbatch per rank
    for batch in feed.logical_batches(start_window=0):
        for view in feed.views(batch):
            prepared = adapter.prepare(view.records, [provider.load(r) for r in view.records])
            (term,) = adapter.forward_terms(prepared)
            units.append((term.numerator, term.count))
    assert len(units) == 6 and len({float(count) for _, count in units}) > 1
    numerator = sum(n for n, _ in units)
    objective = numerator / sum(c for _, c in units)

    def norm(loss):
        return _total_norm(
            params, torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        )

    want = norm(objective)
    wrong = {
        "sum": norm(numerator),
        "mean of means": norm(sum(n / c for n, c in units) / len(units)),
        "no rank mean": norm(objective * config.ranks),
    }

    at_step = []
    real_step = red.step_if_active

    def spy(reduction, optimizer, scheduler=None):
        grads = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        at_step.append(float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))))
        return real_step(reduction, optimizer, scheduler)

    monkeypatch.setattr(red, "step_if_active", spy)
    clipped = dataclasses.replace(config, grad_clip=want / 4)
    trainer = aw.ArmTrainer(clipped, adapter, provider, plan, manifest_digest=manifest.digest)
    (entry,) = trainer.train().log
    assert entry["objective"] == pytest.approx(float(objective.detach()), rel=1e-12)
    assert entry["grad_norm"] == pytest.approx(want, rel=1e-6)
    for label, value in wrong.items():
        assert value != pytest.approx(want, rel=1e-3), label
    # What clipping did is logged, and it is what the optimizer received.
    assert entry["clipped"] is True
    assert entry["clip_coef"] == pytest.approx(0.25, rel=1e-5)
    assert entry["grad_norm_post_clip"] == pytest.approx(clipped.grad_clip, rel=1e-5)
    assert at_step == [pytest.approx(entry["grad_norm_post_clip"], rel=1e-5)]
    row = json.loads((tmp_path / aw.LOG_FILE).read_text().splitlines()[0])
    perf = json.loads((tmp_path / "perf.jsonl").read_text().splitlines()[0])
    for key in ("grad_norm", "grad_norm_post_clip", "clip_coef", "clipped"):
        assert row[key] == perf[key] == entry[key], key


def test_cpu_reduction_vector_is_staged_on_the_accelerator_when_the_group_has_no_cpu_backend(
    monkeypatch,
):
    import types

    from src.training import trainer_zone_a_new as tz

    calls = []

    def fake_all_reduce(tensor, *args, **kwargs):
        calls.append(tensor.device.type)
        tensor.add_(tensor)

    class FakeXpu:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_device():
            return 0

    real_to = torch.Tensor.to

    def fake_to(self, *a, **k):
        if a and isinstance(a[0], str) and a[0].startswith("xpu"):
            return self.clone()
        return real_to(self, *a, **k)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "get_backend", lambda *a, **k: "xccl")
    monkeypatch.setattr(torch, "xpu", types.SimpleNamespace(**vars(FakeXpu)), raising=False)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    vector = torch.tensor([1.0, 2.0], dtype=torch.float64)
    tz._accelerator_all_reduce(vector)
    assert calls == ["cpu"]  # the fake stage is a CPU clone, so the call ran once
    assert vector.tolist() == [2.0, 4.0]

    calls.clear()
    monkeypatch.setattr(dist, "get_backend", lambda *a, **k: "gloo")
    vector = torch.tensor([1.0], dtype=torch.float64)
    tz._accelerator_all_reduce(vector)
    assert vector.tolist() == [2.0]


def test_a_failed_adapter_run_reports_the_error_and_skips_the_barrier(monkeypatch, caplog):
    import src.train as train_module

    calls = []
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "barrier", lambda *a, **k: calls.append("barrier"))
    monkeypatch.setattr(dist, "destroy_process_group", lambda *a, **k: calls.append("destroy"))

    def boom(*args, **kwargs):
        raise RuntimeError("first window failed")

    monkeypatch.setattr(bt, "train_adapter_backend", boom)
    with pytest.raises(RuntimeError, match="first window failed"):
        train_module._train_adapter_backend(None, None, 3, 6, "cpu", "out", 0)
    assert calls == ["destroy"]
    assert "rank 3: adapter-backend training failed" in caplog.text

    calls.clear()
    monkeypatch.setattr(bt, "train_adapter_backend", lambda *a, **k: "ok")
    assert train_module._train_adapter_backend(None, None, 0, 6, "cpu", "out", 0) == "ok"
    assert calls == ["barrier", "destroy"]


# ---- streamed rows: the run's start window and rows over U2's position budget ---------------

TEXT_ROUTE_TASKS = ("text_lm", "alm_core", "scits_qa", "kegg_qa")
MODALITY_TASKS = ("alm_core", "scits_qa", "kegg_qa")
OVERLONG = " ".join(["7"] * 400)  # compiles to 809 positions, over U2's 768


def make_overlong_loader(config):
    return lambda example_id, task: {**make_row(example_id, task), "answer": OVERLONG}


def _stream_row(example_id, task, overlong=False):
    row = make_row(example_id, task)
    row.setdefault("observations", [])
    if overlong:
        row["answer"] = OVERLONG
    return row


def use_streams(
    monkeypatch, trace_dir, tasks=TEXT_ROUTE_TASKS, ranks=2, overlong=None, dropped=None
):
    """Serve ``tasks`` from in-memory streams through the stream-routed provider.

    Each run builds fresh streams that log to ``trace_dir``. Row ``i`` of a rank's stream is
    ``<task>-r<rank>-<i>``; ``overlong[(task, rank)]`` lists the rows that compile over U2's
    768 positions and ``dropped[(task, rank)]`` the rows the stream leaves out.
    """
    from src.data import modality_u2_streams as ms

    overlong, dropped = overlong or {}, dropped or {}

    def rows(task, rank):
        bad, gone = set(overlong.get((task, rank), ())), set(dropped.get((task, rank), ()))
        count = max([40, *bad, *gone]) + 1
        return lambda: [
            _stream_row(f"{task}-r{rank}-{i}", task, i in bad)
            for i in range(count)
            if i not in gone
        ]

    def build(config):
        streams = [
            ms.ModalityU2Stream(
                task=task,
                label=task,
                factories={rank: rows(task, rank) for rank in range(ranks)},
                ranks=ranks,
                trace_dir=trace_dir,
            )
            for task in tasks
        ]
        return bt._StreamRoutedProvider(ms.CombinedStream(streams), None)

    monkeypatch.setattr(bt, "build_provider", build)


def _state(root, step):
    path = root / "checkpoints" / f"step-{step:06d}" / "state.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def _entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_fresh_multi_task_run_starts_a_task_that_first_appears_after_window_0(
    tmp_path, toy, monkeypatch
):
    cfg = section(regime="joint_6task_tulu3", windows=4, options={"text_route_only": True})
    use_streams(monkeypatch, tmp_path / "trace")
    result = run(cfg, tmp_path / "run")  # kegg_qa first appears at window 1 of this plan
    assert result.next_window == 4 and result.stepped_windows == 4
    plan = rt.SchedulePlan.from_json((tmp_path / "run" / aw.PLAN_FILE).read_text())
    first = {}
    for record in plan.records:
        first.setdefault(record.source, record.window)
    assert first == {"alm_core": 0, "kegg_qa": 1}
    for rank in (0, 1):
        kegg = _entries(tmp_path / "trace" / f"u2_stream_kegg_qa_rank{rank}.jsonl")
        assert [e["window"] for e in kegg] == [1, 2]


def test_a_resume_starts_a_stream_whose_first_record_is_after_the_checkpoint(
    tmp_path, toy, monkeypatch
):
    cfg = section(regime="joint_6task_tulu3", windows=4, options={"text_route_only": True})
    use_streams(monkeypatch, tmp_path / "whole-trace")
    run(cfg, tmp_path / "whole")
    use_streams(monkeypatch, tmp_path / "trace")
    run({bt.SECTION: {**cfg[bt.SECTION], "until_window": 1}}, tmp_path / "split")
    assert not list((tmp_path / "trace").glob("u2_stream_kegg_qa_*"))  # kegg_qa starts at 1
    resume = str(tmp_path / "split" / "checkpoints" / "step-000001")
    done = run({bt.SECTION: {**cfg[bt.SECTION], "resume": resume}}, tmp_path / "split2")
    assert done.next_window == 4
    _same(_state(tmp_path / "whole", 4), _state(tmp_path / "split2", 4))
    # kegg_qa rank 1 had a record at window 1 and has one at 2: a resume at 2 needs its trace.
    (tmp_path / "trace" / "u2_stream_kegg_qa_rank1.jsonl").unlink()
    resume = str(tmp_path / "split2" / "checkpoints" / "step-000002")
    with pytest.raises(ValueError, match="rank 1 at window 2: u2_stream_kegg_qa_rank1.jsonl is"):
        run({bt.SECTION: {**cfg[bt.SECTION], "resume": resume}}, tmp_path / "split3")


def _four_task_manifest(tmp_path):
    """Write a frozen manifest of text_lm, alm_core, scits_qa and kegg_qa, like the pinned one.

    The split manifest built on Aurora for the combined smoke covers exactly these four tasks
    (text_lm training only); this is the synthetic manifest restricted to them.
    """
    from src.data import split_manifest as sm
    from src.training.arm_toy import synthetic_manifest

    full = synthetic_manifest()
    manifest = dataclasses.replace(
        full,
        tasks=tuple(entry for entry in full.tasks if entry.task in TEXT_ROUTE_TASKS),
        records=tuple(record for record in full.records if record.task in TEXT_ROUTE_TASKS),
    )
    assert {entry.task for entry in manifest.tasks} == set(TEXT_ROUTE_TASKS)
    assert manifest.digest != full.digest
    path = tmp_path / "split_manifest.json"
    sm.write_manifest(path, manifest)
    return path, manifest


def test_a_four_task_manifest_serves_a_plan_without_text_lm(tmp_path, toy, monkeypatch):
    """The pinned manifest also holds text_lm; a plan that excludes it reads only its tasks.

    The manifest loads with its pinned digest, the plan draws only alm_core, scits_qa and
    kegg_qa (a third each), and a run whose provider has no Tulu 3 stream trains every window:
    a text_lm record would have stopped it ("not served").
    """
    path, manifest = _four_task_manifest(tmp_path)
    options = {"text_route_only": True, "exclude_tasks": ["text_lm"]}
    pin = dict(manifest_path=str(path), manifest_digest=manifest.digest)
    cfg = section(regime="joint_6task_tulu3", windows=6, accumulation=2, options=options, **pin)
    config, _ = bt.workflow_config(
        cfg[bt.SECTION], arm="u2_native", seed=1, world_size=1, output_dir=str(tmp_path)
    )
    loaded = aw.load_manifest(config)
    assert loaded.digest == manifest.digest and loaded.records_for("text_lm", "train")
    plan = aw.build_plan(config, loaded, mixture=aw._text_route_mixture(config))
    assert dict(plan.regime.weights) == pytest.approx(dict.fromkeys(MODALITY_TASKS, 1 / 3))
    assert set(plan.realized_counts()) == set(MODALITY_TASKS)
    text_ids = {record.example_id for record in loaded.records_for("text_lm")}
    assert not text_ids & {record.example_id for record in plan.records}
    # The same manifest plans text_lm when the run config keeps it (the earlier plans).
    kept = dataclasses.replace(config, options={"text_route_only": True})
    with_tulu = aw.build_plan(kept, loaded, mixture=aw._text_route_mixture(kept))
    assert set(with_tulu.realized_counts()) == {"text_lm", *MODALITY_TASKS}
    # Through the trainer: the modality streams alone serve the whole run.
    use_streams(monkeypatch, tmp_path / "trace", tasks=MODALITY_TASKS)
    result = run(cfg, tmp_path / "run")
    assert result.next_window == 6 and result.stepped_windows == 6
    written = rt.SchedulePlan.from_json((tmp_path / "run" / aw.PLAN_FILE).read_text())
    assert written.digest == plan.digest
    # The run records what it left out: the option is in the run manifest and the config digest.
    described = json.loads((tmp_path / "run" / aw.RUN_FILE).read_text())
    assert described["manifest_digest"] == manifest.digest
    assert described["config"]["options"]["exclude_tasks"] == ["text_lm"]
    assert described["config_digest"] == config.digest != kept.digest
    assert set(described["realized_counts"]) == set(MODALITY_TASKS)


def test_a_row_over_the_position_budget_is_replaced_by_the_next_row_of_its_stream(
    tmp_path, toy, monkeypatch
):
    # Rank 1's second alm_core row compiles to 809 positions. The run takes the next row of the
    # same stream for that record, so it trains exactly as a stream without that row would.
    use_streams(monkeypatch, tmp_path / "trace", overlong={("alm_core", 1): [1]})
    result = run(section(), tmp_path / "run")
    assert result.next_window == 3 and result.stepped_windows == 3
    use_streams(monkeypatch, tmp_path / "plain-trace", dropped={("alm_core", 1): [1]})
    run(section(), tmp_path / "plain")
    want = _state(tmp_path / "plain", 3)
    _same(want, _state(tmp_path / "run", 3))
    entries = _entries(tmp_path / "trace" / "u2_stream_alm_core_rank1.jsonl")
    assert [(e["window"], e["position"]) for e in entries] == [(0, 1), (1, 2), (1, 3), (2, 4)]
    assert entries[2]["replaces"] == entries[1]["fingerprint"]
    assert [e.get("rejected") for e in entries] == [None, None, *[{"over_positions": 1}] * 2]
    assert "rejected" not in _entries(tmp_path / "trace" / "u2_stream_alm_core_rank0.jsonl")[-1]
    # The replay trace still matches the plan: the record keeps its slot and example ID.
    plan = rt.SchedulePlan.from_json((tmp_path / "run" / aw.PLAN_FILE).read_text())
    assert aw.verify_trace_dir(tmp_path / "run" / "checkpoints" / "step-000003", plan).ok
    # A resume after the rejection replays both rows (one per entry) and trains the same.
    use_streams(monkeypatch, tmp_path / "split-trace", overlong={("alm_core", 1): [1]})
    run(section(until_window=2), tmp_path / "split")
    resume = str(tmp_path / "split" / "checkpoints" / "step-000002")
    run(section(resume=resume), tmp_path / "split2")
    _same(want, _state(tmp_path / "split2", 3))


def test_a_rejected_row_without_a_replacement_stops_the_run_clearly(tmp_path, toy, monkeypatch):
    # Looked up by example ID: there is no next row to take the record's place.
    cfg = section(options={"example_loader": "test_train_u2_backend:make_overlong_loader"})
    with pytest.raises(aw.WorkflowError, match="exceeds max_positions=768 \\(over_positions\\)"):
        run(cfg, tmp_path / "by-id")
    # A stream whose rows all fail stops after a bounded number of replacements.
    from src.training import trainer_zone_a_new as tz

    monkeypatch.setattr(tz, "MAX_REJECTED_ROWS", 3)
    use_streams(monkeypatch, tmp_path / "trace", overlong={("alm_core", 0): range(60)})
    with pytest.raises(aw.WorkflowError, match="3 rows were rejected in one microbatch"):
        run(section(), tmp_path / "all-long")


# ---- a resume continues the uninterrupted run: random state and stream cursors ---------------


class _DropoutImage(_Image):
    """A frozen image encoder that still runs dropout in training mode, as Intern-S2's does."""

    def __init__(self, d_img, model_name):
        super().__init__(d_img, model_name)
        self.dropout = nn.Dropout(0.5)

    def forward(self, images):
        return self.dropout(super().forward(images))


def test_a_resume_with_a_dropout_encoder_reproduces_the_uninterrupted_run(
    tmp_path, toy, monkeypatch
):
    monkeypatch.setattr(model_module, "ImageEncoder", _DropoutImage)
    run(section(), tmp_path / "whole")
    run(section(until_window=2), tmp_path / "split")
    checkpoint = tmp_path / "split" / "checkpoints" / "step-000002"
    done = run(section(resume=str(checkpoint)), tmp_path / "split2")
    assert done.next_window == 3
    model = bt.build_model(model_config(), "cpu")
    frozen = model.encoders["image"]
    assert isinstance(frozen, _DropoutImage)
    assert not any(p.requires_grad for p in frozen.parameters())  # frozen, yet it draws
    _same(_state(tmp_path / "whole", 3), _state(tmp_path / "split2", 3))
    for rank in (0, 1):
        name = f"checkpoints/step-000003/state_rank{rank}.pt"
        want = torch.load(tmp_path / "whole" / name, weights_only=True)["rng"]
        assert torch.equal(want["cpu"], torch.load(tmp_path / "split2" / name)["rng"]["cpu"])
    # The dropout draws matter: without the saved random state the resumed run differs.
    for path in checkpoint.glob("state_rank*.pt"):
        path.unlink()
    run(section(resume=str(checkpoint)), tmp_path / "legacy")
    with pytest.raises(AssertionError):
        _same(_state(tmp_path / "whole", 3), _state(tmp_path / "legacy", 3))


def test_a_resume_refuses_a_stream_trace_that_lost_its_last_replacement(tmp_path, toy, monkeypatch):
    # Rank 1's second alm_core row is over U2's positions: window 1 serves it and then its
    # replacement, the last entry before the checkpoint at window 2. Both share the record's slot.
    overlong = {("alm_core", 1): [1]}
    use_streams(monkeypatch, tmp_path / "trace", overlong=overlong)
    run(section(until_window=2), tmp_path / "split")
    checkpoint = tmp_path / "split" / "checkpoints" / "step-000002"
    name = "u2_stream_alm_core_rank1.jsonl"
    path = tmp_path / "trace" / name
    whole = path.read_text()
    entries = _entries(path)
    assert [(e["window"], "replaces" in e) for e in entries] == [(0, False), (1, False), (1, True)]
    cut = "".join(whole.splitlines(keepends=True)[:2])
    path.write_text(cut)
    with pytest.raises(
        bt.BackendTrainError,
        match=f"rank 1 at window 2: {name}: its entries before that window end at stream "
        r"position 2 \(chain [0-9a-f]{8}\), but the checkpoint saved this stream at position 3",
    ):
        run(section(resume=str(checkpoint)), tmp_path / "split2")
    assert path.read_text() == cut  # refused before any row was read or rewritten
    # The cursors rank 1 saved: one per stream of the rank; the streams of the tasks this plan
    # never draws read no row.
    saved = torch.load(checkpoint / "state_rank1.pt", weights_only=True)["stream_cursors"]
    assert saved[name] == {"rows": 3, "chain": entries[-1]["chain"]}
    assert sorted(saved) == [f"u2_stream_{task}_rank1.jsonl" for task in sorted(TEXT_ROUTE_TASKS)]
    assert all(cursor == {"rows": 0, "chain": ""} for key, cursor in saved.items() if key != name)
    # With its whole trace the same checkpoint resumes and trains as the uninterrupted run.
    path.write_text(whole)
    run(section(resume=str(checkpoint)), tmp_path / "split3")
    use_streams(monkeypatch, tmp_path / "whole-trace", overlong=overlong)
    run(section(), tmp_path / "whole")
    _same(_state(tmp_path / "whole", 3), _state(tmp_path / "split3", 3))


def test_a_checkpoint_without_per_rank_state_still_resumes_its_streams(
    tmp_path, toy, monkeypatch, caplog
):
    overlong = {("alm_core", 1): [1]}
    use_streams(monkeypatch, tmp_path / "whole-trace", overlong=overlong)
    run(section(), tmp_path / "whole")
    use_streams(monkeypatch, tmp_path / "trace", overlong=overlong)
    run(section(until_window=2), tmp_path / "split")
    # As a checkpoint saved before the per-rank state and the non-finite streak were added.
    checkpoint = tmp_path / "split" / "checkpoints" / "step-000002"
    for path in checkpoint.glob("state_rank*.pt"):
        path.unlink()
    state = torch.load(checkpoint / "state.pt", weights_only=False)
    del state["nonfinite_streak"]
    torch.save(state, checkpoint / "state.pt")
    with caplog.at_level("WARNING", logger="src.training.trainer_zone_a_new"):
        done = run(section(resume=str(checkpoint)), tmp_path / "split2")
    assert done.next_window == 3
    assert "has no state_rank<r>.pt files" in caplog.text
    assert "without checking the data streams against saved cursors" in caplog.text
    _same(_state(tmp_path / "whole", 3), _state(tmp_path / "split2", 3))


def _stream_worker(rank, world, port, out, extra, queue, trace, overlong):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=60)
    )
    patch = pytest.MonkeyPatch()
    try:
        install(patch)
        use_streams(patch, Path(trace), overlong=overlong)
        torch.manual_seed(100)
        result = bt.train_adapter_backend(
            section(**extra),
            model_config(),
            rank=rank,
            world_size=world,
            device="cpu",
            output_dir=out,
            seed=1,
        )
        queue.put((rank, result.next_window, None))
    except BaseException as error:  # noqa: BLE001
        queue.put((rank, None, f"{type(error).__name__}: {error}"))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch_streams(out, trace, overlong, **extra):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    args = (str(out), extra, queue, str(trace), overlong)
    procs = [ctx.Process(target=_stream_worker, args=(r, 2, port, *args)) for r in range(2)]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=240) for _ in procs]
    for proc in procs:
        proc.join(timeout=60)
    return {rank: (window, error) for rank, window, error in results}


def test_two_gloo_ranks_save_their_stream_cursors_and_both_refuse_a_lost_replacement(tmp_path):
    overlong = {("alm_core", 1): [1]}
    trace = tmp_path / "trace"
    assert _launch_streams(tmp_path / "split", trace, overlong, until_window=2) == {
        0: (2, None),
        1: (2, None),
    }
    checkpoint = tmp_path / "split" / "checkpoints" / "step-000002"
    # Rank 1's file loses its last entry, the replacement: rank 0 reads and refuses it too.
    path = trace / "u2_stream_alm_core_rank1.jsonl"
    whole = path.read_text()
    path.write_text("".join(whole.splitlines(keepends=True)[:2]))
    refused = _launch_streams(tmp_path / "resumed", trace, overlong, resume=str(checkpoint))
    for rank in (0, 1):
        window, error = refused[rank]
        assert window is None and error.startswith("BackendTrainError: "), refused
        assert "rank 1 at window 2: u2_stream_alm_core_rank1.jsonl: its entries before" in error
    # Each process saved its own rank's cursors.
    saved = {
        rank: torch.load(checkpoint / f"state_rank{rank}.pt", weights_only=True)["stream_cursors"]
        for rank in (0, 1)
    }
    assert saved[0]["u2_stream_alm_core_rank0.jsonl"]["rows"] == 2
    assert saved[1]["u2_stream_alm_core_rank1.jsonl"]["rows"] == 3
    path.write_text(whole)
    again = _launch_streams(tmp_path / "resumed", trace, overlong, resume=str(checkpoint))
    assert again == {0: (3, None), 1: (3, None)}


# ---- the ranks of a run agree on its output directory -------------------------------------


def test_every_rank_takes_rank_0s_output_dir(tmp_path, caplog):
    sent = {}

    def rank0(buffer):
        sent["buffer"] = buffer.clone()  # one rank: the sum is its own buffer

    assert bt.shared_output_dir(str(tmp_path / "zero"), rank=0, all_reduce=rank0) == str(
        tmp_path / "zero"
    )
    # Rank 1's Hydra made another time-stamped directory: it takes rank 0's and says so.
    got = bt.shared_output_dir(
        str(tmp_path / "one"), rank=1, all_reduce=lambda b: b.add_(sent["buffer"])
    )
    assert got == str(tmp_path / "zero")
    assert "pin hydra.run.dir" in caplog.text
    with pytest.raises(bt.BackendTrainError, match="intact"):  # a mean, not a sum
        bt.shared_output_dir("out", rank=1, all_reduce=lambda b: b.add_(sent["buffer"] / 2))
    with pytest.raises(bt.BackendTrainError, match="1 to 4096 bytes"):
        bt.shared_output_dir("x" * 4097, rank=0, all_reduce=lambda b: None)


def test_two_gloo_ranks_with_different_run_dirs_write_one_run(tmp_path):
    # As if hydra.run.dir were not pinned: each rank got its own time-stamped directory.
    assert _launch([tmp_path / "rank0-dir", tmp_path / "rank1-dir"]) == {0: 3, 1: 3}
    step = tmp_path / "rank0-dir" / "checkpoints" / "step-000003"
    assert {"state.pt", "trace_rank0.json", "trace_rank1.json"} <= {p.name for p in step.iterdir()}
    assert not (tmp_path / "rank1-dir").exists()
