"""Synthetic CPU tests for the projector-only U2 engineering test.

Everything runs on the PR4 toy ``BoundCheckpoint`` with a fake caption codec
and synthetic features; no real model, tokenizer or accelerator is involved.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src.backends import u2_native, u2_text_renderer
from src.backends.u2_native import (
    PROVENANCE_FIELDS,
    NativeConfigV1,
    U2NativeForward,
    load_projector_checkpoint,
    projector_manifest,
)
from src.modules.projector import U2ContinuousProjector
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
# The runtime identity train_projector.runtime_record() writes, in its order, with
# synthetic values.
SYNTHETIC_RUNTIME = {
    "python_version": "3.12.12",
    "platform": "synthetic-platform",
    "package_versions": {
        "torch": "2.9.1",
        "transformers": "4.57.3",
        "safetensors": "0.6.2",
        "numpy": "2.2.6",
        "intel-extension-for-pytorch": None,
    },
    "device": "cpu",
    "device_identity": "cpu",
    "deterministic_algorithms": False,
    "deterministic_warn_only": False,
    "mkldnn_deterministic": False,
    "fill_uninitialized_memory": True,
    "pbs_jobid": None,
}
# The identities the training CLI records, with synthetic values.
SYNTHETIC_IDENTITIES = {
    "u2_provenance_sha256": "1" * 64,
    "source_manifest_sha256": "2" * 64,
    "imported_source_manifest_sha256": "9" * 64,
    "asset_manifest_sha256": "3" * 64,
    "checkpoint_repository": "synthetic/u2-toy",
    "checkpoint_revision": "synthetic-revision-v1",
    "checkpoint_variant": None,
    "checkpoint_index_sha256": "4" * 64,
    "checkpoint_config_sha256": "5" * 64,
    "checkpoint_shard_sha256s": {"model-00001-of-00001.safetensors": "6" * 64},
    "tokenizer_digest": "sha256:" + "7" * 64,
    "renderer_revision": "synthetic-renderer-v1",
    "tokenizer_artifact_sha256s": {"tokenizer.json": "8" * 64},
    "special_token_ids": {"mask": 5},
    "runtime": SYNTHETIC_RUNTIME,
}
# The protocol of the resumed_runs fixture, and the CLI's engineering tolerances.
PROTOCOL = {"expected_steps": 4, "expected_stop_step": 2, "expected_grad_accum": 2}
LOOSE = {"loss_rtol": 0.02, "loss_atol": 1e-3, "projector_rtol": 0.01, "update_rtol": 0.1}


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_features(
    root, captions=CAPTIONS, *, rows=ROWS, seed=0, identity=None, split=None, offset=0
):
    """Write a synthetic step-1 feature directory; ``offset`` shifts its objects.

    ``split`` names the selected split in the manifest, as the extractor does;
    two sets with different offsets share no candidate or source digest.
    """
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
                "candidate_index": 100 + offset + index,
                "caption": caption,
                "caption_sha256": sha(caption),
                "source_digest": "sha256:" + sha(f"source-{offset + index}"),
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
    if split is not None:
        manifest["split"] = {"selected": split, "count": count}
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
    extra.setdefault("identities", SYNTHETIC_IDENTITIES)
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


def test_global_policy_refuses_gradient_accumulation(tmp_path):
    # Found in review (PR 12): accumulated GLOBAL micro-steps averaged per-micro-step
    # means; with weights 1 and 3 and losses 2 and 4 that is 3, not the weighted 3.5.
    with pytest.raises(engtest.EngtestRefused, match="needs grad_accum 1"):
        engtest.TrainConfig(steps=1, objective_policy=engtest.GLOBAL_POLICY)
    with pytest.raises(engtest.EngtestRefused, match="needs grad_accum 1"):
        engtest.TrainConfig(steps=1, grad_accum=2, objective_policy=engtest.GLOBAL_POLICY)
    config = engtest.TrainConfig(
        steps=1, grad_accum=1, lr=1e-3, block_size=4, objective_policy=engtest.GLOBAL_POLICY
    )
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    control = engtest.RunControl(final_full_verify=False)
    result = run(
        fresh_forward(), features, tmp_path / "run", "solo", config=config, control=control
    )
    assert result["status"] == "completed" and result["end_step"] == 1
    assert result["train_config"]["objective_policy"] == engtest.GLOBAL_POLICY


def test_initial_projector_seeds_only_the_cpu_generator(monkeypatch):
    # Found in review (PR 12): torch.manual_seed also reseeds every accelerator
    # generator, which fork_rng(devices=[]) does not restore, so scoring reference:0
    # changed the device RNG state before evaluate_projector() captured it.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected = U2ContinuousProjector().state_dict()
    calls = []

    def recorder(label):
        return lambda *args, **kwargs: calls.append(label)

    for module, name in (
        (torch, "manual_seed"),
        (torch.random, "manual_seed"),
        (torch.cuda, "manual_seed"),
        (torch.cuda, "manual_seed_all"),
        (torch.xpu, "manual_seed"),
        (torch.xpu, "manual_seed_all"),
        (torch.mps, "manual_seed"),
    ):
        monkeypatch.setattr(module, name, recorder(f"{module.__name__}.{name}"), raising=False)
    before = torch.get_rng_state()
    state = engtest.initial_projector(7).state_dict()
    assert calls == []
    assert torch.equal(torch.get_rng_state(), before)
    assert set(state) == set(expected)
    assert all(torch.equal(state[key], expected[key]) for key in expected)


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
    report = engtest.verify_continuity(
        resumed_runs.base / "split", resumed_runs.base / "reference", **PROTOCOL
    )
    assert report["passed"], report["failures"]
    assert report["schema"] == "prism_u2_engtest_continuity_v3"
    assert report["checks"] == dict.fromkeys(engtest.CONTINUITY_CHECKS, True)
    assert report["protocol"] == {"steps": 4, "stop_step": 2, "grad_accum": 2}
    # Outside PBS no run names a job, so no layout is claimed.
    assert report["jobs"] == dict.fromkeys(("part-a", "part-b", "reference"))
    assert report["layout"] is None
    assert report["schedule_equal"] and report["loss_bitwise"]
    assert report["projector"]["bitwise"] and report["projector"]["optimizer_bitwise"]
    assert report["projector"]["relative_l2"] == 0.0
    assert report["projector"]["relative_update_l2"] == 0.0
    assert resumed_runs.split_draw == resumed_runs.straight_draw
    # The check's field lists are the ones train() writes.
    assert set(engtest.CONTEXT_FIELDS) <= set(resumed_runs.second)
    assert resumed_runs.second["identities"] == SYNTHETIC_IDENTITIES
    line = (resumed_runs.base / "split" / "steps-part-b.jsonl").read_text().splitlines()[0]
    assert set(json.loads(line)["micros"][0]) == set(engtest.MICRO_FIELDS)


def test_run_identity_fields_are_the_ones_the_training_cli_records():
    tool = Path(__file__).resolve().parents[1] / "tools" / "u2_engtest" / "train_projector.py"
    found = [
        node.value
        for node in ast.walk(ast.parse(tool.read_text()))
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets] == ["identities"]
        and isinstance(node.value, ast.Dict)
    ]
    assert len(found) == 1
    assert tuple(key.value for key in found[0].keys) == engtest.RUN_IDENTITY_FIELDS
    assert tuple(SYNTHETIC_IDENTITIES) == engtest.RUN_IDENTITY_FIELDS


def test_the_synthetic_runtime_has_every_field_the_check_requires():
    # The CLI side of this pin is in test_u2_engtest_heldout.py.
    assert tuple(SYNTHETIC_RUNTIME) == engtest.RUNTIME_FIELDS
    assert tuple(SYNTHETIC_RUNTIME["package_versions"]) == engtest.RUNTIME_PACKAGES
    assert tuple(engtest.determinism_state()) == engtest.DETERMINISM_SWITCHES
    assert engtest._runtime_problems(SYNTHETIC_RUNTIME) == []
    for job in ("101.pbs-server.example", None):
        assert engtest._runtime_problems({**SYNTHETIC_RUNTIME, "pbs_jobid": job}) == []


def copy_run(source, target):
    target.mkdir()
    for path in source.iterdir():
        if path.is_file():
            (target / path.name).write_bytes(path.read_bytes())
    (target / "checkpoints").mkdir()
    for path in (source / "checkpoints").iterdir():
        (target / "checkpoints" / path.name).write_bytes(path.read_bytes())
    return target


def copy_runs(resumed_runs, tmp_path):
    """Return writable copies of the fixture's split and reference run directories."""
    split = copy_run(resumed_runs.base / "split", tmp_path / "split")
    return split, copy_run(resumed_runs.base / "reference", tmp_path / "reference")


def all_records(split, reference):
    return (split / "run-part-a.json", split / "run-part-b.json", reference / "run-reference.json")


def rewrite_json(path, change):
    record = json.loads(path.read_text())
    change(record)
    path.write_text(engtest.canonical(record) + "\n")


def rewrite_step(path, step, change):
    """Apply ``change`` to the record of ``step`` in one step log."""
    lines = path.read_text().splitlines()
    for number, line in enumerate(lines):
        record = json.loads(line)
        if record["step"] == step:
            change(record)
            lines[number] = engtest.canonical(record)
    path.write_text("\n".join(lines) + "\n")


def inject_loss(path, step, token):
    """Write the raw JSON ``token`` as the first loss of ``step``, bypassing any encoder."""
    lines = path.read_text().splitlines()
    for number, line in enumerate(lines):
        record = json.loads(line)
        if record["step"] == step:
            record["micros"][0]["loss"] = "__LOSS__"
            lines[number] = json.dumps(record).replace('"__LOSS__"', token)
    path.write_text("\n".join(lines) + "\n")


def rewrite_payload(run_dir, label, step, change, *, rebind=True):
    """Save the checkpoint of ``step`` again after ``change`` edits its payload in place.

    The new file gets its own sidecar and ``latest.json``, so only the payload
    checks can reject it; ``rebind`` also points the run record at it.
    """
    payload, _ = engtest.read_state(run_dir, step=step)
    change(payload)
    for name in (f"state-step{step:06d}.pt", f"state-step{step:06d}.pt.json"):
        (run_dir / "checkpoints" / name).unlink()
    info = engtest.save_state(run_dir, payload)
    if rebind:
        rewrite_json(run_dir / f"run-{label}.json", lambda record: record.update(checkpoint=info))


def forge_final(run_dir, label, step, state_of, *, rebind=True):
    """Replace a run's final checkpoint with a projector state that ``state_of`` builds.

    The forged state gets a matching state digest, so only the check's own
    validation can reject it; ``rebind`` also points the run record at it.
    """

    def forge(payload):
        text = payload["projector"]["manifest"]
        state = state_of(
            {key: value.clone() for key, value in payload["projector"]["state"].items()}
        )
        payload["projector"] = {
            "schema": payload["projector"]["schema"],
            "manifest": text,
            "state": state,
            "state_digest": u2_native._state_digest(text, state),
        }

    rewrite_payload(run_dir, label, step, forge, rebind=rebind)


def test_continuity_fails_on_a_changed_loss(resumed_runs, tmp_path):
    split, reference = copy_runs(resumed_runs, tmp_path)
    lines = (split / "steps-part-b.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    record["micros"][0]["loss"] *= 1.001
    lines[0] = json.dumps(record)
    (split / "steps-part-b.jsonl").write_text("\n".join(lines) + "\n")
    strict = engtest.verify_continuity(split, reference, **PROTOCOL)
    assert not strict["passed"] and any("loss outside" in item for item in strict["failures"])
    loose = engtest.verify_continuity(split, reference, **PROTOCOL, loss_rtol=0.01)
    assert loose["passed"] and not loose["loss_bitwise"]


def test_continuity_update_metric_catches_a_projector_that_moved_half_as_far(
    resumed_runs, tmp_path
):
    split, reference = copy_runs(resumed_runs, tmp_path)
    start = engtest.initial_projector(0).state_dict()

    def half_way(final):
        return {key: start[key] + 0.5 * (final[key] - start[key]) for key in final}

    forge_final(split, "part-b", 4, half_way)
    report = engtest.verify_continuity(
        split, reference, **PROTOCOL, projector_rtol=1.0, update_rtol=0.05
    )
    assert report["failures"] == ["final projector update outside tolerance"]
    assert report["projector"]["relative_update_l2"] == pytest.approx(0.5, rel=1e-4)
    assert report["projector"]["relative_l2"] < report["projector"]["relative_update_l2"]


@pytest.mark.parametrize(
    "token", ["NaN", "Infinity", "-Infinity", "1e999", '"0.5"', "true", "null"]
)
def test_continuity_fails_on_the_same_non_finite_loss_in_both_runs(resumed_runs, tmp_path, token):
    # Found in review (B1): v1 parsed NaN and Infinity and compared them as numbers.
    split, reference = copy_runs(resumed_runs, tmp_path)
    inject_loss(split / "steps-part-b.jsonl", 3, token)
    inject_loss(reference / "steps-reference.jsonl", 3, token)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"] and not report["checks"]["step_logs"]
    assert any(item.startswith("steps-part-b.jsonl: line 1 ") for item in report["failures"])
    assert any(item.startswith("steps-reference.jsonl: line 3 ") for item in report["failures"])
    assert not report["loss_bitwise"] and report["max_loss_relative_difference"] is None
    json.dumps(report, allow_nan=False)  # the report itself stays finite


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("nan_weight", "holds an invalid projector"),
        ("zero_norm", "reference final projector has zero norm"),
        ("unmoved", "reference final projector did not move from its initial one"),
    ],
)
def test_continuity_fails_on_the_same_degenerate_projector_in_both_runs(
    resumed_runs, tmp_path, case, expected
):
    # Found in review (B1): v1 floored a zero norm and compared NaN ratios as passing.
    split, reference = copy_runs(resumed_runs, tmp_path)
    start = engtest.initial_projector(0).state_dict()

    def degenerate(state):
        if case == "nan_weight":
            state["linear.weight"][0, 0] = float("nan")
            return state
        if case == "zero_norm":
            return {key: torch.zeros_like(value) for key, value in state.items()}
        return {key: value.clone() for key, value in start.items()}

    forge_final(split, "part-b", 4, degenerate)
    forge_final(reference, "reference", 4, degenerate)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"] and not report["checks"]["projector"]
    assert any(expected in item for item in report["failures"]), report["failures"]
    json.dumps(report, allow_nan=False)


def test_continuity_lists_projectors_of_another_layout_instead_of_raising(
    resumed_runs, monkeypatch
):
    class Other(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, 2))

    monkeypatch.setattr(engtest, "initial_projector", lambda seed: Other())
    report = engtest.verify_continuity(
        resumed_runs.base / "split", resumed_runs.base / "reference", **PROTOCOL, **LOOSE
    )
    assert report["failures"] == [
        "the final projectors and the seeded initial one differ in layout"
    ]
    assert report["checks"] == {
        "records": True,
        "step_logs": True,
        "checkpoints": True,
        "projector": False,
    }


def test_continuity_fails_on_a_checkpoint_its_run_record_does_not_name(resumed_runs, tmp_path):
    split, reference = copy_runs(resumed_runs, tmp_path)

    def nudged(state):
        state["linear.bias"][0] += 1e-6
        return state

    forge_final(split, "part-b", 4, nudged, rebind=False)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    expected = "part-b checkpoint at step 4 differs from the checkpoint its run record names"
    assert expected in report["failures"]
    assert not report["passed"] and not report["checks"]["checkpoints"]


def adam(payload, index):
    return payload["optimizer"]["state"][index]


def negative_second_moment(payload):
    adam(payload, 0)["exp_avg_sq"].view(-1)[0] = -1.0


# Each defect edits a checkpoint payload in place; the message is the check's.
PAYLOAD_DEFECTS = {
    "no-optimizer": (lambda p: p.pop("optimizer"), "has no optimizer state"),
    "cleared-optimizer-state": (
        lambda p: p["optimizer"]["state"].clear(),
        "has optimizer state that does not cover exactly the projector's two tensors",
    ),
    "foreign-optimizer-state": (
        lambda p: p["optimizer"]["state"].update({2: {}}),
        "has optimizer state that does not cover exactly the projector's two tensors",
    ),
    "extra-adam-field": (
        lambda p: adam(p, 0).update(max_exp_avg_sq=adam(p, 0)["exp_avg_sq"].clone()),
        "has optimizer state 0 with missing or extra fields",
    ),
    "step-count": (
        lambda p: adam(p, 1)["step"].add_(1),
        "has optimizer state 1 whose step count is not {step}",
    ),
    "non-finite-moment": (
        lambda p: adam(p, 1)["exp_avg"].fill_(float("nan")),
        "has optimizer state 1 with malformed or non-finite moments",
    ),
    "negative-second-moment": (
        negative_second_moment,
        "has optimizer state 0 with malformed or non-finite moments",
    ),
    "no-rng": (lambda p: p.pop("rng"), "has no complete RNG state"),
    "python-rng": (
        lambda p: p["rng"]["python"].update(internal=torch.zeros(624, dtype=torch.int64)),
        "has a malformed Python RNG state",
    ),
    "numpy-rng": (
        lambda p: p["rng"]["numpy"].update(pos=625),
        "has a malformed NumPy RNG state",
    ),
    "torch-rng": (
        lambda p: p["rng"].update(torch_cpu=p["rng"]["torch_cpu"].to(torch.int64)),
        "has a malformed torch CPU RNG state",
    ),
    "device-rng": (
        lambda p: p["rng"].update(device={"type": "cpu", "state": p["rng"]["torch_cpu"]}),
        "has a malformed accelerator RNG state",
    ),
}


@pytest.mark.parametrize("defect", tuple(PAYLOAD_DEFECTS))
def test_continuity_fails_on_the_same_incomplete_checkpoints_in_both_runs(
    resumed_runs, tmp_path, defect
):
    # Found in review (PR 12): two final checkpoints without optimizer or RNG state
    # passed, and their absent optimizer states even compared bitwise equal.
    change, message = PAYLOAD_DEFECTS[defect]
    split, reference = copy_runs(resumed_runs, tmp_path)
    rewrite_payload(split, "part-b", 4, change)
    rewrite_payload(reference, "reference", 4, change)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    message = message.format(step=4)
    assert report["failures"] == [
        f"part-b checkpoint at step 4 {message}",
        f"reference checkpoint at step 4 {message}",
    ]
    assert not report["passed"] and not report["checks"]["checkpoints"]
    assert not report["checks"]["projector"]


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("binding", "binding is missing or empty"),
        ("codec_identity", "codec_identity is missing or empty"),
        ("native_config_digest", "native_config_digest is missing or not a digest"),
        ("identities", "has no identities"),
        ("identities.runtime", "identities lack runtime"),
        ("identities.checkpoint_revision", "identities lack checkpoint_revision"),
    ],
)
def test_continuity_fails_on_a_field_missing_from_all_three_records(
    resumed_runs, tmp_path, field, expected
):
    # Found in review (B2): v1 compared fields with .get(), so absent everywhere passed.
    split, reference = copy_runs(resumed_runs, tmp_path)

    def drop(record):
        outer, _, inner = field.partition(".")
        del (record[outer] if inner else record)[inner or outer]

    for path in all_records(split, reference):
        rewrite_json(path, drop)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"] and not report["checks"]["records"]
    for path in all_records(split, reference):
        assert f"{path.name}: {expected}" in report["failures"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda identities: identities["runtime"].pop("package_versions"),
            "identity runtime lacks package_versions",
        ),
        (
            lambda identities: identities["runtime"].update(environment="x"),
            "identity runtime has unexpected environment",
        ),
        (
            lambda identities: identities["runtime"].update(deterministic_algorithms=0),
            "identity runtime has malformed deterministic_algorithms",
        ),
        (
            lambda identities: identities["runtime"].update(package_versions={"torch": "2.9.1"}),
            "identity runtime has malformed package_versions",
        ),
        (
            lambda identities: identities["runtime"].update(device_identity=""),
            "identity runtime has malformed device_identity",
        ),
        (
            lambda identities: identities["runtime"].update(pbs_jobid=101),
            "identity runtime has malformed pbs_jobid",
        ),
        (
            lambda identities: identities.update(runtime=[]),
            "identity runtime is empty or malformed",
        ),
    ],
    ids=["missing", "unexpected", "switch", "packages", "device", "job", "not-a-record"],
)
def test_continuity_fails_on_the_same_incomplete_runtime_in_all_three_records(
    resumed_runs, tmp_path, change, expected
):
    # Found in review (PR 12): any non-empty runtime record passed, so the same
    # incomplete one in all three records compared equal.
    split, reference = copy_runs(resumed_runs, tmp_path)
    for path in all_records(split, reference):
        rewrite_json(path, lambda record: change(record["identities"]))
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"] and not report["checks"]["records"]
    for path in all_records(split, reference):
        assert f"{path.name}: {expected}" in report["failures"]


def on_job(number, uuid, *, driver="1.6.0", **runtime):
    """Return a record change: the run ran in PBS job ``number`` on the device ``uuid``.

    The device string has the layout of torch.xpu's device properties; the
    server name is synthetic.
    """

    def change(record):
        record["identities"]["runtime"].update(
            pbs_jobid=f"{number}.pbs-server.example",
            device_identity=(
                f"_XpuDeviceProperties(name='toy', device_id=0xBD6, uuid={uuid}, "
                f"driver_version='{driver}', total_memory=65536MB)"
            ),
            **runtime,
        )

    return change


def test_cross_job_identities_drop_only_the_job_id_and_the_device_uuid():
    identities = dict(SYNTHETIC_IDENTITIES, runtime=dict(SYNTHETIC_IDENTITIES["runtime"]))
    record = {"identities": identities}
    on_job(101, "00000000-0000-0000-0aa1-0000000000b2", python_version="3.12.12")(record)
    kept = engtest._cross_job_identities(identities)
    expected = {key: value for key, value in SYNTHETIC_RUNTIME.items() if key != "pbs_jobid"}
    expected["device_identity"] = (
        "_XpuDeviceProperties(name='toy', device_id=0xBD6, uuid=*, "
        "driver_version='1.6.0', total_memory=65536MB)"
    )
    assert kept["runtime"] == expected
    assert {k: v for k, v in kept.items() if k != "runtime"} == {
        k: v for k, v in identities.items() if k != "runtime"
    }
    assert identities["runtime"]["pbs_jobid"] == "101.pbs-server.example"  # input unchanged
    assert engtest._job_number(record) == "101"
    for job in ("x101.pbs-server.example", "\u00b9\u00b2.pbs-server.example", "", None, 101):
        identities["runtime"]["pbs_jobid"] = job
        assert engtest._job_number(record) is None


def test_continuity_lets_only_the_resumed_part_run_in_another_job(resumed_runs, tmp_path):
    """The two-job layout: part-b runs in a later job, perhaps on another device."""
    split, reference = copy_runs(resumed_runs, tmp_path)
    for path in (split / "run-part-a.json", reference / "run-reference.json"):
        rewrite_json(path, on_job(101, "aaaa-1"))
    rewrite_json(split / "run-part-b.json", on_job(202, "bbbb-2"))
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert report["passed"], report["failures"]
    assert report["jobs"] == {"part-a": "101", "part-b": "202", "reference": "101"}
    assert report["layout"] == "two-job"
    assert "pbs-server" not in json.dumps(report)  # job numbers only, never the server


def test_continuity_reports_the_one_job_layout(resumed_runs, tmp_path):
    split, reference = copy_runs(resumed_runs, tmp_path)
    for path in all_records(split, reference):
        rewrite_json(path, on_job(101, "aaaa-1"))
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert report["passed"], report["failures"]
    assert report["jobs"] == dict.fromkeys(("part-a", "part-b", "reference"), "101")
    assert report["layout"] == "one-job"


SHARED = "part-a and reference differ in identities"
RESUMED = "part-b differs from part-a in identities other than its PBS job id and device uuid"


@pytest.mark.parametrize(
    ("target", "change", "expected"),
    [
        # part-a and the reference share one process, so every identity must agree.
        ("reference", on_job(202, "aaaa-1"), SHARED),
        ("reference", on_job(101, "bbbb-2"), SHARED),
        # part-b may differ only in its job id and device uuid.
        ("part-b", on_job(202, "bbbb-2", python_version="3.12.13"), RESUMED),
        ("part-b", on_job(202, "bbbb-2", driver="1.6.1"), RESUMED),
        (
            "part-b",
            on_job(
                202,
                "bbbb-2",
                package_versions={**SYNTHETIC_RUNTIME["package_versions"], "torch": "other"},
            ),
            RESUMED,
        ),
        ("part-b", on_job(202, "bbbb-2", mkldnn_deterministic=True), RESUMED),
        ("part-b", on_job(202, "bbbb-2", device="xpu:1"), RESUMED),
        ("part-b", lambda record: record["identities"].update(checkpoint_revision="x"), RESUMED),
    ],
)
def test_continuity_fails_on_identities_that_differ_between_the_runs(
    resumed_runs, tmp_path, target, change, expected
):
    split, reference = copy_runs(resumed_runs, tmp_path)
    for path in all_records(split, reference):
        rewrite_json(path, on_job(101, "aaaa-1"))
    path = reference / "run-reference.json" if target == "reference" else split / "run-part-b.json"
    rewrite_json(path, change)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert report["failures"] == [expected]
    assert not report["passed"]


@pytest.mark.parametrize(
    "case", ["missing_micro", "duplicate_micro", "micro_out_of_range", "extra_field", "blank_line"]
)
def test_continuity_fails_on_the_same_incomplete_step_record_in_both_logs(
    resumed_runs, tmp_path, case
):
    # Found in review (B2): v1 zipped micro-steps loosely and skipped blank lines.
    split, reference = copy_runs(resumed_runs, tmp_path)

    def change(record):
        micros = record["micros"]
        if case == "missing_micro":
            del micros[1]
        elif case == "duplicate_micro":
            micros[1] = dict(micros[0])
        elif case == "micro_out_of_range":
            micros[1]["micro"] = 999
        else:
            micros[1]["unexpected"] = 1

    for path in (split / "steps-part-b.jsonl", reference / "steps-reference.jsonl"):
        if case == "blank_line":
            lines = path.read_text().splitlines()
            path.write_text("\n".join([lines[0], "", *lines[1:]]) + "\n")
        else:
            rewrite_step(path, 3, change)
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"] and not report["checks"]["step_logs"]
    assert any(item.startswith("steps-part-b.jsonl: line ") for item in report["failures"])
    assert any(item.startswith("steps-reference.jsonl: line ") for item in report["failures"])


def test_continuity_fails_on_step_logs_truncated_alike(resumed_runs, tmp_path):
    split, reference = copy_runs(resumed_runs, tmp_path)
    for path in (split / "steps-part-b.jsonl", reference / "steps-reference.jsonl"):
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n")
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"]
    assert report["failures"] == [
        "steps-part-b.jsonl: does not hold steps 3 to 4 once each, in order",
        "steps-reference.jsonl: does not hold steps 1 to 4 once each, in order",
    ]


@pytest.mark.parametrize(
    ("pins", "expected"),
    [
        ({"expected_steps": 5}, "train_config does not match the pinned protocol"),
        ({"expected_grad_accum": 1}, "train_config does not match the pinned protocol"),
        ({"expected_stop_step": 3}, "part-a is not a fresh run force-stopped after step 3"),
    ],
)
def test_continuity_fails_when_the_runs_differ_from_the_pinned_protocol(
    resumed_runs, pins, expected
):
    report = engtest.verify_continuity(
        resumed_runs.base / "split", resumed_runs.base / "reference", **{**PROTOCOL, **pins}
    )
    assert not report["passed"]
    assert any(item.startswith(expected) for item in report["failures"]), report["failures"]


@pytest.mark.parametrize(
    "arguments",
    [
        {**PROTOCOL, "expected_stop_step": 4},
        {**PROTOCOL, "expected_stop_step": 0},
        {**PROTOCOL, "expected_grad_accum": 0},
        {**PROTOCOL, "expected_steps": 4.0},
        {**PROTOCOL, "expected_grad_accum": True},
        {**PROTOCOL, "loss_rtol": float("nan")},
        {**PROTOCOL, "update_rtol": -1.0},
        {**PROTOCOL, "reference_label": "part-a"},
    ],
)
def test_continuity_refuses_bad_arguments(resumed_runs, arguments):
    with pytest.raises(engtest.EngtestRefused):
        engtest.verify_continuity(
            resumed_runs.base / "split", resumed_runs.base / "reference", **arguments
        )


def test_continuity_needs_the_pinned_protocol_and_real_directories(resumed_runs, tmp_path):
    with pytest.raises(TypeError):
        engtest.verify_continuity(resumed_runs.base / "split", resumed_runs.base / "reference")
    with pytest.raises(engtest.EngtestRefused):
        engtest.verify_continuity(tmp_path / "absent", resumed_runs.base / "reference", **PROTOCOL)


def test_continuity_lists_a_missing_file_instead_of_raising(resumed_runs, tmp_path):
    split, reference = copy_runs(resumed_runs, tmp_path)
    (split / "run-part-a.json").unlink()
    (reference / "checkpoints" / "state-step000004.pt").unlink()
    report = engtest.verify_continuity(split, reference, **PROTOCOL, **LOOSE)
    assert not report["passed"]
    assert report["checks"] == {
        "records": False,
        "step_logs": True,
        "checkpoints": False,
        "projector": False,
    }
    assert report["failures"][0] == "run-part-a.json (run record) is missing or not a regular file"
    assert any(
        item.startswith("reference checkpoint at step 4 is unreadable")
        for item in report["failures"]
    )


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


SHORT = engtest.TrainConfig(steps=2, grad_accum=1, lr=1e-3, block_size=4)
QUICK = engtest.RunControl(final_full_verify=False)


def job_identities(number, uuid, **runtime):
    """SYNTHETIC_IDENTITIES as a run in PBS job ``number`` on the device ``uuid`` records them."""
    record = {"identities": json.loads(json.dumps(SYNTHETIC_IDENTITIES))}
    on_job(number, uuid, **runtime)(record)
    return record["identities"]


def stopped_after_one_step(tmp_path, *, identities=SYNTHETIC_IDENTITIES):
    """Run part-a of a 2-step run to its forced stop after step 1; return the features."""
    features = engtest.load_feature_set(write_features(tmp_path / "f"))
    stop = engtest.RunControl(stop_after_step=1, final_full_verify=False)
    run(
        fresh_forward(),
        features,
        tmp_path / "run",
        "part-a",
        config=SHORT,
        control=stop,
        identities=identities,
    )
    return features


@pytest.mark.parametrize(
    "change",
    ["python", "driver", "packages", "determinism", "device", "revision", "absent"],
)
def test_resume_refuses_identities_other_than_a_new_job_and_device(tmp_path, change):
    # Found in review (PR 12): resume compared the binding and the data context but not
    # the identities, so part-b could continue under another software or device stack.
    features = stopped_after_one_step(tmp_path, identities=job_identities(101, "aaaa-1"))
    identities = {
        "python": lambda: job_identities(202, "bbbb-2", python_version="3.12.13"),
        "driver": lambda: job_identities(202, "bbbb-2", driver="1.6.1"),
        "packages": lambda: job_identities(
            202,
            "bbbb-2",
            package_versions={**SYNTHETIC_RUNTIME["package_versions"], "torch": "other"},
        ),
        "determinism": lambda: job_identities(202, "bbbb-2", mkldnn_deterministic=True),
        "device": lambda: job_identities(202, "bbbb-2", device="xpu:1"),
        "revision": lambda: {**job_identities(202, "bbbb-2"), "checkpoint_revision": "x"},
        "absent": lambda: job_identities(202, "bbbb-2"),
    }[change]()
    if change == "absent":  # a checkpoint written before checkpoints held identities
        rewrite_payload(tmp_path / "run", "part-a", 1, lambda p: p.pop("identities"))
    with pytest.raises(engtest.EngtestRefused, match="identities differ from the checkpoint"):
        run(
            fresh_forward(),
            features,
            tmp_path / "run",
            "part-b",
            resume=True,
            config=SHORT,
            control=QUICK,
            identities=identities,
        )
    assert not (tmp_path / "run" / "steps-part-b.jsonl").exists()


def test_resume_may_change_only_the_job_and_the_device_uuid(tmp_path):
    first = job_identities(101, "aaaa-1")
    features = stopped_after_one_step(tmp_path, identities=first)
    payload, _ = engtest.read_state(tmp_path / "run")
    assert payload["identities"] == first
    second = job_identities(202, "bbbb-2")
    result = run(
        fresh_forward(),
        features,
        tmp_path / "run",
        "part-b",
        resume=True,
        config=SHORT,
        control=QUICK,
        identities=second,
    )
    assert result["status"] == "completed" and result["end_step"] == 2
    assert result["identities"] == second and result["set_aside_checkpoints"] == []
    payload, _ = engtest.read_state(tmp_path / "run")
    assert payload["identities"] == second


@pytest.mark.parametrize("defect", tuple(PAYLOAD_DEFECTS))
def test_resume_refuses_a_checkpoint_without_complete_optimizer_and_rng_state(tmp_path, defect):
    # Found in review (PR 12): resume loaded whatever optimizer and RNG state it found,
    # so a cleared optimizer state restarted AdamW's moments without an error.
    change, message = PAYLOAD_DEFECTS[defect]
    features = stopped_after_one_step(tmp_path)
    rewrite_payload(tmp_path / "run", "part-a", 1, change)
    with pytest.raises(engtest.EngtestRefused) as refused:
        run(
            fresh_forward(),
            features,
            tmp_path / "run",
            "part-b",
            resume=True,
            config=SHORT,
            control=QUICK,
        )
    assert str(refused.value) == "resume refused: the checkpoint " + message.format(step=1)
    assert not (tmp_path / "run" / "steps-part-b.jsonl").exists()


def test_resume_sets_aside_a_checkpoint_whose_commit_was_interrupted(tmp_path, monkeypatch):
    # Found in review (PR 12): a save interrupted after the checkpoint file but before
    # latest.json left files that made the resumed run's save of the same step fail.
    features = stopped_after_one_step(tmp_path)
    run(fresh_forward(), features, tmp_path / "straight", "solo", config=SHORT, control=QUICK)
    real = engtest.write_json

    def interrupted(path, value, **kwargs):
        if Path(path).name == "latest.json" and value["step"] == 2:
            raise OSError("simulated crash before the commit")
        real(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engtest, "write_json", interrupted)
        with pytest.raises(OSError, match="simulated crash"):
            run(
                fresh_forward(),
                features,
                tmp_path / "run",
                "part-b",
                resume=True,
                config=SHORT,
                control=QUICK,
            )
    checkpoints = tmp_path / "run" / "checkpoints"
    names = ("state-step000002.pt", "state-step000002.pt.json")
    orphans = {name: (checkpoints / name).read_bytes() for name in names}
    assert json.loads((checkpoints / "latest.json").read_text())["step"] == 1
    result = run(
        fresh_forward(),
        features,
        tmp_path / "run",
        "part-c",
        resume=True,
        config=SHORT,
        control=QUICK,
    )
    assert result["status"] == "completed" and result["end_step"] == 2
    assert result["set_aside_checkpoints"] == [f"uncommitted/{name}" for name in names]
    for name, data in orphans.items():
        assert (checkpoints / "uncommitted" / name).read_bytes() == data
    assert json.loads((checkpoints / "latest.json").read_text())["step"] == 2
    resumed, _ = engtest.read_state(tmp_path / "run")
    straight, _ = engtest.read_state(tmp_path / "straight")
    for key, value in straight["projector"]["state"].items():
        assert torch.equal(resumed["projector"]["state"][key], value)


def test_set_aside_moves_only_later_checkpoint_files_and_never_overwrites(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    (checkpoints / "uncommitted").mkdir(parents=True)
    kept = (
        "latest.json",
        "notes.txt",
        "state-step000001.pt",
        "state-step000001.pt.json",
        ".state-step000002.pt.tmp-123",
    )
    for name in (*kept, "state-step000002.pt", "state-step000003.pt.json"):
        (checkpoints / name).write_text(name)
    (checkpoints / "uncommitted" / "state-step000002.pt").write_text("set aside before")
    moved = engtest.set_aside_uncommitted(tmp_path, 1)
    assert moved == ["uncommitted/state-step000002.pt.1", "uncommitted/state-step000003.pt.json"]
    assert sorted(path.name for path in checkpoints.iterdir()) == sorted((*kept, "uncommitted"))
    aside = checkpoints / "uncommitted"
    assert (aside / "state-step000002.pt").read_text() == "set aside before"
    assert (aside / "state-step000002.pt.1").read_text() == "state-step000002.pt"
    assert (aside / "state-step000003.pt.json").read_text() == "state-step000003.pt.json"
    assert engtest.set_aside_uncommitted(tmp_path, 1) == []
    fresh = tmp_path / "fresh"
    (fresh / "checkpoints").mkdir(parents=True)
    (fresh / "checkpoints" / "state-step000001.pt").write_text("committed")
    assert engtest.set_aside_uncommitted(fresh, 1) == []
    assert not (fresh / "checkpoints" / "uncommitted").exists()


def test_set_aside_refuses_links_and_a_foreign_uncommitted_entry(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (tmp_path / "elsewhere.pt").write_text("not a checkpoint")
    (checkpoints / "state-step000002.pt").symlink_to(tmp_path / "elsewhere.pt")
    with pytest.raises(engtest.EngtestRefused, match="is not a regular file"):
        engtest.set_aside_uncommitted(tmp_path, 1)
    (checkpoints / "state-step000002.pt").unlink()
    (checkpoints / "state-step000002.pt").write_text("orphan")
    (checkpoints / "uncommitted").write_text("a file, not a directory")
    with pytest.raises(engtest.EngtestRefused, match="uncommitted is not a directory"):
        engtest.set_aside_uncommitted(tmp_path, 1)
    (checkpoints / "uncommitted").unlink()
    (tmp_path / "other").mkdir()
    (checkpoints / "uncommitted").symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(engtest.EngtestRefused, match="uncommitted is not a directory"):
        engtest.set_aside_uncommitted(tmp_path, 1)
    assert (checkpoints / "state-step000002.pt").read_text() == "orphan"
    assert not any((tmp_path / "other").iterdir())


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
