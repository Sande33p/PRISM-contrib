"""Synthetic CPU tests for the projector-only U2 engineering test.

Everything runs on the PR4 toy ``BoundCheckpoint`` with a fake caption codec
and synthetic features; no real model, tokenizer or accelerator is involved.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src.backends import u2_text_renderer
from src.backends.u2_native import (
    PROVENANCE_FIELDS,
    NativeConfigV1,
    U2NativeForward,
    load_projector_checkpoint,
    projector_manifest,
    save_projector_checkpoint,
)
from src.training import u2_projector_engtest as engtest

from test_u2_native_contract import CONTRACT, FEATURES, PROMPT_VOCAB, SYNTHETIC, bind, build_toy

ROWS = 3
PROMPT = (1, 2, 3)
CAPTIONS = (
    "A blue continuum with weak lines.",
    "Strong emission near the red end.",
    "Faint absorption features overall.",
    "Noisy flux with a broad bump.",
    "Flat spectrum, no clear lines.",
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_features(root, captions=CAPTIONS, *, rows=ROWS, seed=0, identity=None):
    root = Path(root)
    root.mkdir()
    generator = np.random.default_rng(seed)
    count = len(captions)
    features = (0.5 * generator.standard_normal((count, rows, 768))).astype(np.float32)
    np.save(root / "features.npy", features)
    np.save(root / "codec_tokens.npy", np.arange(count * rows, dtype=np.int64).reshape(count, rows))
    with open(root / "samples.jsonl", "w", encoding="utf-8") as handle:
        for index, caption in enumerate(captions):
            record = {
                "sample_index": index,
                "candidate_index": 100 + index,
                "caption": caption,
                "caption_sha256": sha(caption),
                "source_digest": "sha256:" + sha(f"source-{index}"),
            }
            handle.write(json.dumps(record) + "\n")
    files = {
        name: {"bytes": (root / name).stat().st_size, "sha256": engtest.sha256_file(root / name)}
        for name in engtest.FEATURE_FILES
    }
    manifest = {
        "schema": engtest.FEATURES_SCHEMA,
        "feature_identity": dict(FEATURES if identity is None else identity),
        "dataset": {"source_revision": "synthetic-source-v1"},
        "counts": {"samples": count},
        "feature_rows": rows,
        "files": files,
    }
    (root / "manifest.json").write_text(engtest.canonical(manifest) + "\n")
    return root


def fake_codec(prompt=PROMPT):
    def encode(caption):
        if any(marker in caption for marker in engtest.INPUT_MARKERS):
            raise engtest.EngtestRefused("caption contains a reserved U2 marker")
        return tuple(ord(character) % 40 + 1 for character in caption.strip())

    return engtest.CaptionCodec(tuple(prompt), encode, {"codec": "synthetic-caption-codec-v1"})


def fresh_forward(dtype=torch.float64, *, seed=0):
    # One forward per simulated process: a new toy, a new binding.
    return U2NativeForward(bind(build_toy(dtype, seed=seed)), SYNTHETIC)


def run(forward, features, run_dir, label, *, resume=False, config=None, control=None, **extra):
    return engtest.train(
        forward=forward,
        features=features,
        codec=fake_codec(),
        contract=CONTRACT,
        native_config=SYNTHETIC,
        config=config or engtest.TrainConfig(steps=4, grad_accum=2, lr=1e-3, block_size=4),
        control=control or engtest.RunControl(),
        run_dir=run_dir,
        label=label,
        resume=resume,
        **extra,
    )


def seed_globals(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def draw_globals():
    return random.random(), float(np.random.random()), float(torch.rand(()))


@pytest.fixture(scope="module")
def resumed_runs(tmp_path_factory):
    """One uninterrupted 0->4 run and one 0->2 forced stop plus 2->4 resume."""
    base = tmp_path_factory.mktemp("engtest-runs")
    features = engtest.load_feature_set(write_features(base / "features"))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed_globals(1234)
        reference = run(fresh_forward(), features, base / "reference", "reference")
        straight_draw = draw_globals()

        seed_globals(1234)
        stop = engtest.RunControl(stop_after_step=2)
        first = run(fresh_forward(), features, base / "split", "part-a", control=stop)
        seed_globals(999)  # a new process starts from unrelated RNG state
        second = run(fresh_forward(), features, base / "split", "part-b", resume=True)
        split_draw = draw_globals()
    finally:
        torch.set_num_threads(previous)
    return SimpleNamespace(
        base=base,
        features=features,
        reference=reference,
        first=first,
        second=second,
        straight_draw=straight_draw,
        split_draw=split_draw,
    )


def test_input_markers_mirror_the_renderer():
    assert engtest.INPUT_MARKERS == u2_text_renderer._INPUT_MARKERS


def test_order_and_compile_seeds_are_pure_functions():
    admitted = tuple(range(7))
    first = engtest.epoch_order(admitted, seed=3, epoch=0)
    assert sorted(first) == list(admitted)
    assert first == engtest.epoch_order(admitted, seed=3, epoch=0)
    assert first != engtest.epoch_order(admitted, seed=3, epoch=1)
    assert engtest.compile_seed(3, 5) == engtest.compile_seed(3, 5)
    assert engtest.compile_seed(3, 5) != engtest.compile_seed(3, 6)
    assert 0 <= engtest.compile_seed(0, 0) < 2**31


def test_feature_set_loads_and_builds_owned_prefixes(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    assert len(features) == len(CAPTIONS) and features.rows == ROWS
    prefix = features.prefix(2)
    assert set(prefix.provenance) == set(PROVENANCE_FIELDS)
    assert prefix.provenance["source_revision"] == "synthetic-source-v1"
    assert prefix.sample_id == 2 and bool(prefix.valid.all())
    assert prefix.features.dtype == torch.float32 and not prefix.features.requires_grad
    assert torch.equal(prefix.features, torch.from_numpy(np.array(features.features[2])))


@pytest.mark.parametrize(
    "tamper",
    ["feature_bytes", "caption", "expected_sha", "identity_field", "modality", "symlink", "nan"],
)
def test_feature_set_fails_closed(tmp_path, tamper):
    root = tmp_path / "f"
    expected = None
    if tamper == "identity_field":
        write_features(root, identity={k: v for k, v in FEATURES.items() if k != "codec_digest"})
    elif tamper == "modality":
        write_features(root, identity={**FEATURES, "modality": "image"})
    else:
        write_features(root)
    if tamper == "feature_bytes":
        data = bytearray((root / "features.npy").read_bytes())
        data[-1] ^= 1
        (root / "features.npy").write_bytes(bytes(data))
    elif tamper == "caption":
        lines = (root / "samples.jsonl").read_text().splitlines()
        record = json.loads(lines[0])
        record["caption"] = "Changed."
        lines[0] = json.dumps(record)
        (root / "samples.jsonl").write_text("\n".join(lines) + "\n")
    elif tamper == "expected_sha":
        expected = "0" * 64
    elif tamper == "symlink":
        target = tmp_path / "elsewhere.npy"
        (root / "codec_tokens.npy").rename(target)
        (root / "codec_tokens.npy").symlink_to(target)
    elif tamper == "nan":
        array = np.load(root / "features.npy")
        array[1, 0, 0] = np.nan
        np.save(root / "features.npy", array)
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["files"]["features.npy"] = {
            "bytes": (root / "features.npy").stat().st_size,
            "sha256": engtest.sha256_file(root / "features.npy"),
        }
        (root / "manifest.json").write_text(engtest.canonical(manifest) + "\n")
    with pytest.raises(engtest.EngtestRefused):
        engtest.load_feature_set(root, expected_manifest_sha256=expected)


def test_data_plan_admits_and_excludes_with_reasons(tmp_path):
    long_caption = "x" * 80
    captions = ("Short one.", *CAPTIONS[1:3], "Has a reserved <answer> marker.", long_caption)
    features = engtest.load_feature_set(write_features(tmp_path / "f", captions))
    tight = NativeConfigV1(profile="synthetic", max_positions=96)
    plan = engtest.build_data_plan(
        features,
        fake_codec(),
        CONTRACT,
        native_config=tight,
        capacity=768,
        block_size=4,
        min_admitted=1,
    )
    assert plan.admitted == (0, 1, 2)
    reasons = {item["sample_index"]: item["reason"] for item in plan.record["excluded"]}
    assert reasons[3] == "caption_tokens"
    assert reasons[4] in ("text_exceeds_positions", "native_exceeds_positions")
    assert plan.record["counts"] == {"samples": 5, "admitted": 3, "excluded": 2}
    for item in plan.record["admitted"]:
        assert item["native_rows"] == item["text_rows"] + ROWS <= 96
    assert plan.digest == engtest.sha256_hex(engtest.canonical(plan.record).encode())
    with pytest.raises(engtest.EngtestRefused, match="at least 4"):
        engtest.build_data_plan(
            features,
            fake_codec(),
            CONTRACT,
            native_config=tight,
            capacity=768,
            block_size=4,
            min_admitted=4,
        )
    # The model capacity bounds admission as well as the configured limit.
    smaller = engtest.build_data_plan(
        features,
        fake_codec(),
        CONTRACT,
        native_config=SYNTHETIC,
        capacity=plan.record["admitted"][1]["native_rows"] - 1,
        block_size=4,
        min_admitted=1,
    )
    assert 0 in smaller.admitted and 1 not in smaller.admitted


def test_u2_caption_codec_refuses_out_of_domain_captions():
    calls = []

    def hf_tokenizer(text, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(input_ids=[int(word) for word in text.split()])

    bound = SimpleNamespace(
        render=lambda *, system_prompt, user_text: SimpleNamespace(
            prompt_ids=(7, 8, 9), tokenizer_digest="sha256:" + "7" * 64, renderer_revision="r1"
        ),
        tokenizer=hf_tokenizer,
        verify_binding=lambda: None,
    )
    codec = engtest.u2_caption_codec(bound, prompt_vocab_size=60, special_ids=(50, 51))
    assert codec.prompt_ids == (7, 8, 9)
    assert codec.encode("4 5 6") == (4, 5, 6)
    assert calls[0]["add_special_tokens"] is False and calls[0]["truncation"] is False
    assert codec.identity["caption_encoding"] == engtest.CAPTION_ENCODING
    for caption in ("4 <answer> 5", "4 60", "4 50", "   "):
        with pytest.raises(engtest.EngtestRefused):
            codec.encode(caption)


def test_training_steps_are_finite_and_only_the_projector_moves(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    model = build_toy(torch.float64)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    forward = U2NativeForward(bind(model), SYNTHETIC)
    result = run(forward, features, tmp_path / "run", "solo")
    assert result["status"] == "completed" and result["end_step"] == 4
    assert result["frozen_check"] == "full_rehash_passed"
    assert result["scientific_claim"] == "none"
    steps = [json.loads(line) for line in (tmp_path / "run" / "steps-solo.jsonl").open()]
    assert [item["step"] for item in steps] == [1, 2, 3, 4]
    for item in steps:
        assert len(item["micros"]) == 2
        assert all(np.isfinite(micro["loss"]) for micro in item["micros"])
        assert np.isfinite(item["grad_norm"])
    forward.verify_frozen(full=True)
    after = model.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    payload, _ = engtest.read_state(tmp_path / "run")
    trained = payload["projector"]["state"]
    initial = engtest.initial_projector(0).state_dict()
    assert not torch.equal(trained["linear.weight"], initial["linear.weight"])
    assert set(payload["optimizer"]["state"]) == {0, 1}


def test_checkpoint_round_trip_under_weights_only(resumed_runs):
    payload, info = engtest.read_state(resumed_runs.base / "split")
    assert info["step"] == 4 and payload["cursor"] == 8
    forward = fresh_forward()
    manifest = projector_manifest(
        forward, feature_identity=FEATURES, objective_policy=engtest.REFERENCE_POLICY
    )
    loaded = load_projector_checkpoint(payload["projector"], expected_manifest=manifest)
    for name, value in loaded.state_dict().items():
        assert torch.equal(value, payload["projector"]["state"][name])
    seed_globals(5)
    state = engtest.capture_rng(torch.device("cpu"))
    expected = draw_globals()
    seed_globals(6)
    engtest.restore_rng(state, torch.device("cpu"))
    assert draw_globals() == expected


def test_resume_is_bitwise_equal_to_an_uninterrupted_run(resumed_runs):
    assert resumed_runs.first["status"] == "forced_stop"
    assert resumed_runs.first["end_step"] == 2
    assert resumed_runs.second["resumed_from"]["step"] == 2
    assert resumed_runs.second["status"] == "completed" and resumed_runs.second["end_step"] == 4
    report = engtest.verify_continuity(resumed_runs.base / "split", resumed_runs.base / "reference")
    assert report["passed"], report["failures"]
    assert report["schedule_equal"] and report["loss_bitwise"]
    assert report["projector"]["bitwise"] and report["projector"]["optimizer_bitwise"]
    assert report["projector"]["relative_l2"] == 0.0
    assert report["projector"]["relative_update_l2"] == 0.0
    assert resumed_runs.split_draw == resumed_runs.straight_draw


def test_continuity_fails_on_a_changed_loss(resumed_runs, tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    for path in (resumed_runs.base / "split").iterdir():
        if path.is_file():
            (split / path.name).write_bytes(path.read_bytes())
    (split / "checkpoints").mkdir()
    for path in (resumed_runs.base / "split" / "checkpoints").iterdir():
        (split / "checkpoints" / path.name).write_bytes(path.read_bytes())
    lines = (split / "steps-part-b.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    record["micros"][0]["loss"] *= 1.001
    lines[0] = json.dumps(record)
    (split / "steps-part-b.jsonl").write_text("\n".join(lines) + "\n")
    strict = engtest.verify_continuity(split, resumed_runs.base / "reference")
    assert not strict["passed"] and any("loss outside" in item for item in strict["failures"])
    loose = engtest.verify_continuity(split, resumed_runs.base / "reference", loss_rtol=0.01)
    assert loose["passed"] and not loose["loss_bitwise"]


def test_continuity_update_metric_catches_a_projector_that_moved_half_as_far(
    resumed_runs, tmp_path
):
    source = resumed_runs.base / "split"
    split = tmp_path / "split"
    split.mkdir()
    for path in source.iterdir():
        if path.is_file():
            (split / path.name).write_bytes(path.read_bytes())
    (split / "checkpoints").mkdir()
    for path in (source / "checkpoints").iterdir():
        if "step000004" not in path.name and path.name != "latest.json":
            (split / "checkpoints" / path.name).write_bytes(path.read_bytes())
    payload, _ = engtest.read_state(source, step=4)
    start = engtest.initial_projector(0).state_dict()
    final = payload["projector"]["state"]
    projector = engtest.initial_projector(0)
    projector.load_state_dict({k: start[k] + 0.5 * (final[k] - start[k]) for k in final})
    manifest = json.loads(payload["projector"]["manifest"])
    payload["projector"] = save_projector_checkpoint(projector, manifest)
    engtest.save_state(split, payload)
    report = engtest.verify_continuity(
        split, resumed_runs.base / "reference", projector_rtol=1.0, update_rtol=0.05
    )
    assert report["failures"] == ["final projector update outside tolerance"]
    assert report["projector"]["relative_update_l2"] == pytest.approx(0.5, rel=1e-4)
    assert report["projector"]["relative_l2"] < report["projector"]["relative_update_l2"]


def copy_run(source, target):
    target.mkdir()
    for path in source.iterdir():
        if path.is_file():
            (target / path.name).write_bytes(path.read_bytes())
    (target / "checkpoints").mkdir()
    for path in (source / "checkpoints").iterdir():
        (target / "checkpoints" / path.name).write_bytes(path.read_bytes())
    return target


@pytest.mark.parametrize(
    "change", ["config", "features", "checkpoint_bytes", "sidecar", "binding", "label_reuse"]
)
def test_resume_fails_closed(tmp_path, change):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    config = engtest.TrainConfig(steps=2, grad_accum=1, lr=1e-3, block_size=4)
    stop = engtest.RunControl(stop_after_step=1, final_full_verify=False)
    run(fresh_forward(), features, tmp_path / "run", "part-a", config=config, control=stop)
    checkpoints = tmp_path / "run" / "checkpoints"
    forward = fresh_forward()
    label = "part-b"
    if change == "config":
        config = engtest.TrainConfig(steps=2, grad_accum=1, lr=2e-3, block_size=4)
    elif change == "features":
        features = engtest.load_feature_set(write_features(tmp_path / "g", seed=1))
    elif change == "checkpoint_bytes":
        path = checkpoints / "state-step000001.pt"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(bytes(data))
    elif change == "sidecar":
        info = json.loads((checkpoints / "latest.json").read_text())
        info["sha256"] = "0" * 64
        (checkpoints / "latest.json").write_text(json.dumps(info))
    elif change == "binding":
        forward = fresh_forward(seed=1)
    elif change == "label_reuse":
        label = "part-a"
    with pytest.raises(engtest.EngtestRefused):
        run(forward, features, tmp_path / "run", label, resume=True, config=config)
    assert sorted(path.name for path in checkpoints.glob("*.pt")) == ["state-step000001.pt"]


def test_fresh_run_refuses_an_existing_directory(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    (tmp_path / "run").mkdir()
    with pytest.raises(engtest.EngtestRefused, match="new run directory"):
        run(fresh_forward(), features, tmp_path / "run", "solo")


def test_contract_mismatch_is_refused(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    contract = engtest.TextTokenContract(
        tokenizer_digest="sha256:" + "9" * 64,
        vocab_size=CONTRACT.vocab_size,
        mask_token_id=CONTRACT.mask_token_id,
        pad_token_id=CONTRACT.pad_token_id,
        boa_token_id=CONTRACT.boa_token_id,
        eoa_token_id=CONTRACT.eoa_token_id,
        think_open_token_id=CONTRACT.think_open_token_id,
        think_close_token_id=CONTRACT.think_close_token_id,
        tokenizer_special_ids=CONTRACT.tokenizer_special_ids,
    )
    with pytest.raises(engtest.EngtestRefused, match="contract"):
        engtest.train(
            forward=fresh_forward(),
            features=features,
            codec=fake_codec(),
            contract=contract,
            native_config=SYNTHETIC,
            config=engtest.TrainConfig(steps=1),
            control=engtest.RunControl(),
            run_dir=tmp_path / "run",
            label="solo",
            resume=False,
        )
    assert not (tmp_path / "run").exists()


def test_non_finite_loss_fails_closed_without_a_checkpoint(tmp_path, monkeypatch):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    real = engtest.native_objective

    def poisoned(output, *, policy):
        result = real(output, policy=policy)
        return SimpleNamespace(
            loss=result.loss * float("nan"),
            global_weight=result.global_weight,
            supervised_skip=result.supervised_skip,
        )

    monkeypatch.setattr(engtest, "native_objective", poisoned)
    with pytest.raises(engtest.EngtestFailed, match="non-finite loss"):
        run(fresh_forward(), features, tmp_path / "run", "solo")
    assert not (tmp_path / "run" / "checkpoints").exists()
    assert not (tmp_path / "run" / "run-solo.json").exists()


def test_forced_stop_at_zero_and_deadline_stop_then_resume(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    config = engtest.TrainConfig(steps=6, grad_accum=1, lr=1e-3, block_size=4)
    ticks = iter(range(0, 10_000, 40))
    control = engtest.RunControl(
        deadline_unix=300.0,
        deadline_margin_s=0.0,
        first_step_estimate_s=1.0,
        final_full_verify=False,
    )
    first = run(
        fresh_forward(),
        features,
        tmp_path / "run",
        "part-a",
        config=config,
        control=control,
        clock=lambda: float(next(ticks)),
    )
    assert first["status"] == "deadline_stop"
    assert 1 <= first["end_step"] < 6
    assert first["checkpoint"]["step"] == first["end_step"]
    rest = run(
        fresh_forward(),
        features,
        tmp_path / "run",
        "part-b",
        resume=True,
        config=config,
        control=engtest.RunControl(final_full_verify=False),
    )
    assert rest["status"] == "completed" and rest["end_step"] == 6
    stopped = run(
        fresh_forward(),
        features,
        tmp_path / "zero",
        "solo",
        config=config,
        control=engtest.RunControl(stop_after_step=0, final_full_verify=False),
    )
    assert stopped["status"] == "forced_stop" and stopped["end_step"] == 0
    assert (tmp_path / "zero" / "checkpoints" / "state-step000000.pt").is_file()


def test_full_aion_geometry_fits_the_native_limit(tmp_path):
    features = engtest.load_feature_set(write_features(tmp_path / "f", CAPTIONS[:2], rows=273))
    result = run(
        fresh_forward(torch.float32),
        features,
        tmp_path / "run",
        "solo",
        config=engtest.TrainConfig(steps=1, grad_accum=2, lr=1e-3, block_size=32),
        control=engtest.RunControl(final_full_verify=False),
    )
    assert result["status"] == "completed"
    step = json.loads((tmp_path / "run" / "steps-solo.jsonl").read_text().splitlines()[0])
    assert all(micro["native_rows"] > 273 for micro in step["micros"])
    assert PROMPT_VOCAB == 60
