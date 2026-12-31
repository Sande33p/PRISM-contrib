"""``src/train.py`` trains ``u2_native`` through ``src.training.backend_train`` (CPU, toy U2).

The backend is the real ``create_backend`` over the module-form toy of the M13 tests, handed to
a real ``UnifiedTransformer`` (stand-in encoders; nothing is downloaded). The run is the arm
workflow's loop: plan, S7 reduction, trace, checkpoint, resume. The two-process test uses the
gloo backend on CPU. Results are wiring evidence, not checkpoint parity.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import socket

import pytest
import src.model as model_module
import torch
import torch.distributed as dist
from src.backends import factory
from src.config import ModelConfig
from src.training import arm_workflow as aw
from src.training import backend_train as bt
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


def _worker(rank, world, port, out, extra, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    patch = pytest.MonkeyPatch()
    try:
        install(patch)
        torch.manual_seed(100 + rank)  # different starting points: rank 0's must win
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
        queue.put((rank, None, repr(error)))
    finally:
        patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch(out, **extra):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, 2, port, str(out), extra, queue)) for r in range(2)
    ]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=240) for _ in procs]
    for proc in procs:
        proc.join(timeout=60)
    assert all(error is None for _, _, error in results), results
    return {rank: window for rank, window, _ in results}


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
