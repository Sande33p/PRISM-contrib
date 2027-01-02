"""CPU checks of the U2 example store, the text-route mixture and the production config."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml
from src.benchmark import plan as bplan
from src.data import replay_trace as rt
from src.data import split_manifest as sm
from src.data.hierarchical_mixture import resolve_hierarchical_preset
from src.modules.projector import U2_FEATURE_DIM, U2ContinuousProjector
from src.training import arm_toy
from src.training import arm_workflow as aw
from src.training import u2_arm_adapter as ua
from src.training import u2_example_store as store

from test_u2_backend_adapter import toy_backend

REPO = Path(__file__).resolve().parents[1]
TEXT = ("alm_core", "kegg_qa", "scits_qa", "text_lm")


def _digits(key: str, count: int) -> str:
    raw = hashlib.sha256(key.encode()).digest()
    return " ".join(str(1 + raw[i] % 38) for i in range(count))


def row_for(example_id: str, task: str, features: bool) -> dict:
    return {
        "example_id": example_id,
        "task": task,
        "system": None,
        "user": _digits(example_id + "u", 3),
        "answer": _digits(example_id + "a", 6),
        "features": features,
    }


def write_store(root: Path, manifest: sm.SplitManifest, *, skip: str | None = None) -> None:
    rows = root / "rows"
    feats = root / "features"
    rows.mkdir(parents=True)
    for task in TEXT:
        lines = []
        for index, record in enumerate(manifest.records_for(task, None)):
            if record.example_id == skip:
                continue
            has = index % 2 == 0
            lines.append(json.dumps(row_for(record.example_id, task, has)))
            if has:
                (feats / task).mkdir(parents=True, exist_ok=True)
                generator = torch.Generator().manual_seed(index)
                torch.save(
                    torch.randn(2, U2_FEATURE_DIM, generator=generator),
                    feats / task / f"{record.example_id.split(':')[1]}.pt",
                )
        (rows / f"{task}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture()
def manifest():
    return arm_toy.synthetic_manifest()


@pytest.fixture()
def root(tmp_path, manifest):
    write_store(tmp_path, manifest)
    return tmp_path


def make(root, manifest):
    return store.U2ExampleStore(manifest, root / "rows", root / "features")


def train_ids(manifest, task):
    return [r.example_id for r in manifest.records_for(task, "train")]


def test_loads_rows_and_optional_features(root, manifest):
    loader = make(root, manifest).load
    seen = set()
    for task in TEXT:
        for example_id in train_ids(manifest, task):
            example = ua.check_example(loader(example_id, task))
            assert example["example_id"] == example_id
            seen.add(example["features"] is None)
            if example["features"] is not None:
                assert example["features"].shape == (2, U2_FEATURE_DIM)
    assert seen == {True, False}


def test_refuses_ids_outside_the_training_text_partition(root, manifest):
    loader = make(root, manifest).load
    held = manifest.records_for("alm_core", "final_eval")[0].example_id
    with pytest.raises(store.ExampleStoreError, match="not a training ID"):
        loader(held, "alm_core")
    structured = train_ids(manifest, "alm_edit")[0]
    with pytest.raises(store.ExampleStoreError, match="not a training ID"):
        loader(structured, "alm_edit")
    with pytest.raises(store.ExampleStoreError, match="not a training ID"):
        loader("alm_core:" + "0" * 24, "alm_core")
    with pytest.raises(store.ExampleStoreError, match="belongs to task"):
        loader(train_ids(manifest, "alm_core")[0], "kegg_qa")


def test_a_missing_row_fails_at_construction(tmp_path, manifest):
    victim = train_ids(manifest, "scits_qa")[3]
    write_store(tmp_path, manifest, skip=victim)
    with pytest.raises(store.ExampleStoreError, match="no row"):
        make(tmp_path, manifest)


def test_a_missing_rows_file_and_duplicates_are_refused(root, manifest):
    (root / "rows" / "kegg_qa.jsonl").unlink()
    with pytest.raises(store.ExampleStoreError, match="rows file"):
        make(root, manifest)
    path = root / "rows" / "kegg_qa.jsonl"
    first = json.dumps(row_for(train_ids(manifest, "kegg_qa")[0], "kegg_qa", False))
    path.write_text(first + "\n" + first + "\n", encoding="utf-8")
    with pytest.raises(store.ExampleStoreError, match="duplicate"):
        make(root, manifest)


def test_feature_problems_are_refused(root, manifest):
    loader = make(root, manifest)
    example_id = next(
        i
        for i in train_ids(manifest, "alm_core")
        if loader.load(i, "alm_core")["features"] is not None
    )
    path = loader.feature_path(example_id, "alm_core")
    torch.save(torch.zeros(2, 5), path)
    with pytest.raises(store.ExampleStoreError, match="floating"):
        loader.load(example_id, "alm_core")
    path.unlink()
    with pytest.raises(store.ExampleStoreError, match="missing"):
        loader.load(example_id, "alm_core")
    with pytest.raises(store.ExampleStoreError, match="missing"):
        loader.verify_features()


def test_a_row_with_the_wrong_task_label_is_refused(root, manifest):
    example_id = train_ids(manifest, "kegg_qa")[0]
    path = root / "rows" / "kegg_qa.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["example_id"] == example_id:
            row["task"] = "alm_core"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(store.ExampleStoreError, match="not"):
        make(root, manifest).load(example_id, "kegg_qa")


def test_text_route_mixture_keeps_only_text_tasks_and_renormalizes():
    mixture = aw.load_arm_mixture()
    derived = store.text_route_mixture(mixture, bplan.MAIN_REGIME)
    weights = resolve_hierarchical_preset(derived, bplan.MAIN_REGIME, expand_buckets=True)
    assert set(weights) == {"text_lm", "alm_core", "scits_qa", "kegg_qa"}
    assert weights["text_lm"] == pytest.approx(0.10)
    assert weights["alm_core"] == pytest.approx(0.30)
    assert sum(weights.values()) == pytest.approx(1.0)
    original = resolve_hierarchical_preset(mixture, bplan.MAIN_REGIME, expand_buckets=True)
    assert "alm_edit/polymorph" in original  # the input mixture is not modified
    with pytest.raises(store.ExampleStoreError, match="no preset"):
        store.text_route_mixture(mixture, "nope")


def test_text_route_mixture_can_exclude_text_lm_and_renormalizes():
    mixture = aw.load_arm_mixture()
    plain = store.text_route_mixture(mixture, bplan.MAIN_REGIME)
    assert store.text_route_mixture(mixture, bplan.MAIN_REGIME, exclude=()) == plain
    derived = store.text_route_mixture(mixture, bplan.MAIN_REGIME, exclude=["text_lm"])
    weights = resolve_hierarchical_preset(derived, bplan.MAIN_REGIME, expand_buckets=True)
    # Tulu 3's 0.10 goes to the three modalities: a third each.
    assert set(weights) == {"alm_core", "scits_qa", "kegg_qa"}
    assert all(value == pytest.approx(1 / 3) for value in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0)
    # The other presets, and the input mixture, are left as they were.
    assert derived["presets"]["single_kegg_qa"] == mixture["presets"]["single_kegg_qa"]
    assert "text" in mixture["presets"][bplan.MAIN_REGIME]["modality_weights"]
    # A task the preset does not draw as a text-route task is refused, not ignored.
    for preset, exclude in (
        (bplan.MAIN_REGIME, ["text_llm"]),
        (bplan.MAIN_REGIME, ["alm_edit"]),
        ("single_kegg_qa", ["text_lm"]),
    ):
        with pytest.raises(store.ExampleStoreError, match="cannot exclude"):
            store.text_route_mixture(mixture, preset, exclude=exclude)
    with pytest.raises(store.ExampleStoreError, match="no text-route task once"):
        store.text_route_mixture(mixture, "single_kegg_qa", exclude=["kegg_qa"])


def test_the_text_route_plan_holds_only_text_tasks(manifest):
    config = aw.WorkflowConfig(arm=bplan.U2_ARM, windows=3, ranks=2, accumulation=2, dry_run=True)
    mixture = store.text_route_mixture(aw.load_arm_mixture(), config.regime)
    plan = aw.build_plan(config, manifest, mixture=mixture)
    assert {r.source for r in plan.records} <= set(TEXT)
    full = aw.build_plan(config, manifest)
    assert {r.source for r in full.records} - set(TEXT), "the full plan has structured tasks"
    assert full.digest != plan.digest


def test_the_production_config_is_valid_and_has_the_matched_budget():
    data = yaml.safe_load((REPO / "configs" / "u2_production.yaml").read_text(encoding="utf-8"))
    config = aw.WorkflowConfig.from_mapping(data)
    catalog = bplan.catalog_budget()
    assert config.windows == catalog["max_steps"] == 5000
    assert config.accumulation == catalog["gradient_accumulation_steps"]
    assert config.per_rank_batch == catalog["batch_size"]
    assert config.ranks == catalog["data_parallel_ranks"]
    assert config.learning_rate == catalog["learning_rate"]
    assert config.lr_connector == catalog["lr_connector"]
    assert config.weight_decay == catalog["weight_decay"]
    assert (config.save_every, config.eval_every) == (500, 250)
    assert config.options["device"] == "xpu:0" and config.options["text_route_only"] is True
    assert all(not str(v).startswith("/") for v in (config.output_dir, config.manifest_path))
    with pytest.raises(OSError):
        aw.load_manifest(config)  # the placeholder path and digest refuse to run


def test_the_environment_fills_unset_asset_options(monkeypatch):
    variable = ua.ASSET_ENV["checkpoint_root"]
    monkeypatch.setenv(variable, "ckpt")
    assert ua._with_environment({"checkpoint_root": None})["checkpoint_root"] == "ckpt"
    assert ua._with_environment({"checkpoint_root": "mine"})["checkpoint_root"] == "mine"


def write_config(root: Path, manifest: sm.SplitManifest, **changes) -> Path:
    sm.write_manifest(root / "manifest.json", manifest)
    config = {
        "arm": "u2_native",
        "windows": 2,
        "accumulation": 1,
        "ranks": 2,
        "save_every": 1,
        "eval_every": 1,
        "warmup_steps": 0,
        "output_dir": str(root / "run"),
        "manifest_path": str(root / "manifest.json"),
        "manifest_digest": manifest.digest,
        "adapter": "src.training.u2_arm_adapter:build_adapter",
        "provider": "src.training.u2_arm_adapter:build_provider",
        "options": {
            "text_route_only": True,
            "example_loader": "src.training.u2_example_store:make_loader",
            "example_store": {
                "rows_dir": str(root / "rows"),
                "features_dir": str(root / "features"),
            },
        },
        **changes,
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def use_toy_adapter(monkeypatch):
    toy = toy_backend(monkeypatch)
    monkeypatch.setattr(
        ua, "build_adapter", lambda config: ua.U2ArmAdapter(toy.backend, U2ContinuousProjector())
    )


def test_the_cli_plans_checks_and_runs_a_text_route_run(root, manifest, monkeypatch, capsys):
    path = write_config(root, manifest)
    assert aw.main(["plan", "--config", str(path)]) == 0
    plan = rt.SchedulePlan.from_json((root / "run" / aw.PLAN_FILE).read_text(encoding="utf-8"))
    assert {r.source for r in plan.records} <= set(TEXT)
    assert store.main(["--config", str(path), "--features"]) == 0
    assert '"feature_files_checked":' in capsys.readouterr().out

    use_toy_adapter(monkeypatch)
    assert aw.main(["run", "--config", str(path)]) == 0
    checkpoints = sorted((root / "run" / "checkpoints").iterdir())
    assert checkpoints
    aw.verify_trace_dir(checkpoints[-1], plan).raise_for_mismatch()
    assert aw.main(["run", "--config", str(path), "--resume", str(checkpoints[0])]) == 0


def test_a_structured_task_in_the_plan_is_refused_without_the_flag(root, manifest, monkeypatch):
    path = write_config(root, manifest)
    config = aw.load_config(path, windows=40)
    config = aw.copy_config(config, options={**config.options, "text_route_only": False})
    use_toy_adapter(monkeypatch)
    with pytest.raises(ua.U2ArmError, match="not a text-route task"):
        aw.train(config)
