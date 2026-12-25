"""Synthetic CPU tests for the engineering-test command lines.

The training CLI runs end to end with an injected loader that returns the PR4
toy ``BoundCheckpoint`` forward, so argument handling, refusal order, exit
codes, the in-process reference run and the continuity CLI are covered without
a real model, tokenizer or accelerator. The real loader's two source-manifest
checks also run, on six synthetic source files that are hashed and never
executed; its checkpoint half and the model load are stubbed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from src.backends import u2_checkpoint as checkpoint
from src.backends import u2_preflight as preflight
from src.training import u2_projector_engtest as engtest

from test_u2_engtest_train import (
    SYNTHETIC_IDENTITIES,
    fake_codec,
    fresh_forward,
    inject_loss,
    rewrite_json,
    rewrite_step,
    write_features,
)
from test_u2_native_contract import CONTRACT, SYNTHETIC

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "u2_engtest"
HEX = "a" * 64
PINS = ["--expected-steps", "4", "--expected-stop-step", "2", "--expected-grad-accum", "2"]


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def cli():
    modules = {}
    for name in ("train_projector", "verify_continuity"):
        spec = importlib.util.spec_from_file_location(
            f"u2_engtest_{name}_cli", TOOLS / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    yield SimpleNamespace(**modules)
    for module in modules.values():
        sys.modules.pop(module.__name__, None)


def toy_loader(cli, calls, *, job=None, uuid=None):
    """Return a loader of the PR4 toy forward; ``job`` and ``uuid`` stand in for PBS and XPU."""

    def loader(args):
        calls.append(args.label)
        identities = dict(SYNTHETIC_IDENTITIES)
        if job is not None:
            identities["runtime"] = {
                **identities["runtime"],
                "pbs_jobid": f"{job}.pbs-server.example",
                "device_identity": f"_XpuDeviceProperties(name='toy', uuid={uuid}, total_memory=1)",
            }
        return cli.train_projector.Runtime(
            fresh_forward(),
            SYNTHETIC,
            CONTRACT,
            fake_codec(),
            identities,
            {"toy": "x"},
            {"load.toy": 0.25},
        )

    return loader


def source_manifests(base):
    """The two source manifests where the Phase B inputs keep them; written once.

    The preflight list and the trust object only need the right shapes here;
    ``pinned_like_source`` writes contents the real checks accept.
    """
    inputs = base / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    listing = inputs / "source-manifest.json"
    trust = inputs / "imported-source-manifest.json"
    if not listing.exists():
        listing.write_text(json.dumps([{"path": "a.py", "sha256": HEX, "revision": "toy"}]))
    if not trust.exists():
        record = {"source_revision": "toy", "files": {"a.py": {"bytes": 1, "sha256": HEX}}}
        trust.write_text(json.dumps(record))
    return listing, trust


def argv(base, features, label, *extra):
    listing, trust = source_manifests(base)
    return [
        "--features-dir",
        str(features),
        "--features-manifest-sha256",
        engtest.sha256_file(features / "manifest.json"),
        "--source-root",
        str(base / "source"),
        "--source-manifest",
        str(listing),
        "--source-manifest-sha256",
        engtest.sha256_file(listing),
        "--imported-source-manifest",
        str(trust),
        "--imported-source-manifest-sha256",
        engtest.sha256_file(trust),
        "--checkpoint-root",
        str(base / "nvidia"),
        "--asset-manifest",
        str(base / "assets.json"),
        "--asset-manifest-sha256",
        HEX,
        "--device",
        "cpu",
        "--run-dir",
        str(base / "run"),
        "--label",
        label,
        "--steps",
        "4",
        "--grad-accum",
        "2",
        "--lr",
        "1e-3",
        "--block-size",
        "4",
        *extra,
    ]


def status(capsys):
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def test_split_run_resume_and_reference_pass_the_continuity_cli(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features")
    calls = []
    first = argv(tmp_path, features, "part-a", "--force-stop-after-step", "2")
    assert cli.train_projector.main(first, loader=toy_loader(cli, calls)) == 0
    part_a = status(capsys)
    assert part_a["status"] == "written"
    assert [(r["status"], r["end_step"]) for r in part_a["runs"]] == [("forced_stop", 2)]

    reference = tmp_path / "reference"
    second = argv(tmp_path, features, "part-b", "--resume", "--reference-dir", str(reference))
    assert cli.train_projector.main(second, loader=toy_loader(cli, calls)) == 0
    part_b = status(capsys)
    assert [(r["label"], r["status"], r["start_step"], r["end_step"]) for r in part_b["runs"]] == [
        ("part-b", "completed", 2, 4),
        ("reference", "completed", 0, 4),
    ]
    assert calls == ["part-a", "part-b"]  # one load per process; the reference reuses it
    for path in (
        tmp_path / "run" / "u2-provenance-part-b.json",
        reference / "u2-provenance-reference.json",
    ):
        assert json.loads(path.read_text()) == {"toy": "x"}

    output = tmp_path / "continuity.json"
    check = ["--run-dir", str(tmp_path / "run"), "--reference-dir", str(reference), *PINS]
    assert cli.verify_continuity.main([*check, "--output", str(output)]) == 0
    passed = status(capsys)
    assert passed["status"] == "passed" and passed["schema"] == "prism_u2_engtest_continuity_v3"
    assert passed["checks"] == dict.fromkeys(engtest.CONTINUITY_CHECKS, True)
    report = json.loads(output.read_text())
    assert report["passed"] and report["loss_bitwise"] and report["projector"]["bitwise"]
    assert report["checks"] == passed["checks"]
    assert report["layout"] is None  # no PBS job ids outside PBS
    assert report["tolerances"] == cli.verify_continuity.DEFAULT_TOLERANCES
    assert cli.verify_continuity.main([*check, "--output", str(output)]) == 2
    assert status(capsys)["status"] == "refused"
    nan = tmp_path / "nan.json"
    assert cli.verify_continuity.main([*check, "--output", str(nan), "--loss-rtol", "nan"]) == 2
    assert status(capsys)["status"] == "refused" and not nan.exists()
    unpinned = tmp_path / "unpinned.json"
    with pytest.raises(SystemExit) as info:
        cli.verify_continuity.main([*check[:4], "--output", str(unpinned)])
    assert info.value.code == 2 and not unpinned.exists()
    capsys.readouterr()


def at(args, flag, value):
    """Return ``args`` with the value after ``flag`` replaced."""
    changed = list(args)
    changed[changed.index(flag) + 1] = str(value)
    return changed


def test_the_two_job_layout_passes_the_continuity_cli(cli, tmp_path, capsys):
    """Job 1: part-a and the reference in one process. Job 2: part-b resumes a copy."""
    features = write_features(tmp_path / "features")
    job1, job2 = tmp_path / "u2-engtest-101", tmp_path / "u2-engtest-202"
    job1.mkdir()
    job2.mkdir()
    calls = []
    first = argv(
        tmp_path,
        features,
        "part-a",
        "--force-stop-after-step",
        "2",
        "--reference-dir",
        str(job1 / "reference"),
    )
    loader = toy_loader(cli, calls, job=101, uuid="aaaa-1")
    assert cli.train_projector.main(at(first, "--run-dir", job1 / "run"), loader=loader) == 0
    captured = capsys.readouterr()
    part_1 = json.loads(captured.out)
    assert part_1["status"] == "written"
    assert [(r["label"], r["status"], r["start_step"], r["end_step"]) for r in part_1["runs"]] == [
        ("part-a", "forced_stop", 0, 2),
        ("reference", "completed", 0, 4),
    ]
    assert calls == ["part-a"]  # one load; the reference reuses it
    phases = ["imports", "admission", "features", "load", "train.part-a", "train.reference"]
    printed = [line.split()[1] for line in captured.err.splitlines() if "engtest-phase" in line]
    assert printed == phases
    assert set(part_1["phase_s"]) == {*phases, "load.toy"}
    assert all(value >= 0 for value in part_1["phase_s"].values())
    assert json.loads((job1 / "reference" / "u2-provenance-reference.json").read_text()) == {
        "toy": "x"
    }

    shutil.copytree(job1 / "run", job2 / "run")  # what part 2 of the PBS script does
    second = argv(tmp_path, features, "part-b", "--resume")
    loader = toy_loader(cli, calls, job=202, uuid="bbbb-2")
    assert cli.train_projector.main(at(second, "--run-dir", job2 / "run"), loader=loader) == 0
    runs = status(capsys)["runs"]
    assert [(r["label"], r["status"], r["start_step"], r["end_step"]) for r in runs] == [
        ("part-b", "completed", 2, 4)
    ]
    assert calls == ["part-a", "part-b"]
    assert not (job1 / "run" / "run-part-b.json").exists()  # job 1's outputs stay as written

    output = job2 / "continuity.json"
    check = ["--run-dir", str(job2 / "run"), "--reference-dir", str(job1 / "reference"), *PINS]
    assert cli.verify_continuity.main([*check, "--output", str(output)]) == 0
    assert status(capsys)["status"] == "passed"
    report = json.loads(output.read_text())
    assert report["passed"] and report["loss_bitwise"] and report["projector"]["bitwise"]
    assert report["jobs"] == {"part-a": "101", "part-b": "202", "reference": "101"}
    assert report["layout"] == "two-job"
    assert "pbs-server" not in output.read_text()  # job numbers only, never the server


def test_no_reference_runs_after_a_deadline_stop(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features")
    now = [1000.0]

    def clock():
        now[0] += 40.0
        return now[0]

    reference = tmp_path / "reference"
    args = argv(
        tmp_path,
        features,
        "part-a",
        "--force-stop-after-step",
        "3",
        "--reference-dir",
        str(reference),
        "--deadline-unix",
        "1300",
        "--deadline-margin-s",
        "60",
        "--first-step-estimate-s",
        "60",
    )
    assert cli.train_projector.main(args, loader=toy_loader(cli, []), clock=clock) == 3
    stopped = status(capsys)
    assert stopped["status"] == "deadline_stop"
    assert [(r["label"], r["status"], r["end_step"]) for r in stopped["runs"]] == [
        ("part-a", "deadline_stop", 2)
    ]
    assert "train.reference" not in stopped["phase_s"] and not reference.exists()


def split_and_reference(cli, base, capsys):
    """Run part-a, then part-b plus the reference, through the training CLI."""
    features = write_features(base / "features")
    first = argv(base, features, "part-a", "--force-stop-after-step", "2")
    assert cli.train_projector.main(first, loader=toy_loader(cli, [])) == 0
    reference = base / "reference"
    second = argv(base, features, "part-b", "--resume", "--reference-dir", str(reference))
    assert cli.train_projector.main(second, loader=toy_loader(cli, [])) == 0
    capsys.readouterr()
    return base / "run", reference


@pytest.mark.parametrize("case", ["nan_loss", "missing_binding", "missing_micro"])
def test_bad_evidence_alike_in_both_runs_fails_the_continuity_cli(cli, tmp_path, capsys, case):
    run, reference = split_and_reference(cli, tmp_path, capsys)
    logs = (run / "steps-part-b.jsonl", reference / "steps-reference.jsonl")
    if case == "nan_loss":
        for path in logs:
            inject_loss(path, 3, "NaN")
    elif case == "missing_binding":
        for path in (run / "run-part-a.json", run / "run-part-b.json"):
            rewrite_json(path, lambda record: record.pop("binding"))
        rewrite_json(reference / "run-reference.json", lambda record: record.pop("binding"))
    else:
        for path in logs:
            rewrite_step(path, 3, lambda record: record["micros"].pop())
    output = tmp_path / "continuity.json"
    check = ["--run-dir", str(run), "--reference-dir", str(reference), *PINS]
    assert cli.verify_continuity.main([*check, "--output", str(output)]) == 1
    failed = status(capsys)
    assert failed["status"] == "failed" and failed["failures"]
    assert not all(failed["checks"].values())
    report = json.loads(output.read_text())
    assert not report["passed"] and report["failures"] == failed["failures"]


@pytest.mark.parametrize(
    "case",
    [
        "existing_run_dir",
        "reference_label",
        "bad_label",
        "reference_is_the_run_dir",
        "resume_without_checkpoint",
        "features_manifest_sha256",
        "steps",
    ],
)
def test_refusals_come_before_the_model_load(cli, tmp_path, capsys, case):
    features = write_features(tmp_path / "features")
    label, extra = "part-a", []
    if case in ("existing_run_dir", "resume_without_checkpoint"):
        (tmp_path / "run").mkdir()
        extra = ["--resume"] if case == "resume_without_checkpoint" else []
    elif case == "reference_label":
        label = "reference"
    elif case == "bad_label":
        label = "Part_A"
    elif case == "reference_is_the_run_dir":
        extra = ["--force-stop-after-step", "1", "--reference-dir", str(tmp_path / "run")]
    args = argv(tmp_path, features, label, *extra)
    if case == "features_manifest_sha256":
        args[args.index("--features-manifest-sha256") + 1] = HEX
    elif case == "steps":
        args[args.index("--steps") + 1] = "0"
    calls = []
    assert cli.train_projector.main(args, loader=toy_loader(cli, calls)) == 2
    refused = status(capsys)
    assert refused["status"] == "refused" and refused["phase"] == "admission"
    assert calls == []


def test_malformed_manifest_hash_is_a_usage_error(cli, tmp_path):
    features = write_features(tmp_path / "features")
    args = argv(tmp_path, features, "part-a")
    args[args.index("--asset-manifest-sha256") + 1] = "A" * 64
    with pytest.raises(SystemExit) as info:
        cli.train_projector.main(args, loader=toy_loader(cli, []))
    assert info.value.code == 2


@pytest.mark.parametrize(
    ("case", "message"),
    [
        # Job 9258197: the preflight list was given to the trust check as well.
        ("list_for_both", "--imported-source-manifest must be the imported-source trust manifest"),
        ("swapped", "--source-manifest must be the six-entry preflight list"),
        ("source_sha256", "--source-manifest does not match its pinned SHA256"),
        ("imported_sha256", "--imported-source-manifest does not match its pinned SHA256"),
        ("duplicate_key", "--imported-source-manifest is not strict JSON"),
        ("missing", "--imported-source-manifest must name a bounded regular file"),
    ],
)
def test_source_manifest_refusals_come_before_the_model_load(cli, tmp_path, capsys, case, message):
    features = write_features(tmp_path / "features")
    args = argv(tmp_path, features, "part-a")
    listing, trust = source_manifests(tmp_path)

    def give(flag, path, digest=None):
        args[args.index(flag) + 1] = str(path)
        args[args.index(f"{flag}-sha256") + 1] = digest or engtest.sha256_file(path)

    if case == "list_for_both":
        give("--imported-source-manifest", listing)
    elif case == "swapped":
        give("--source-manifest", trust)
        give("--imported-source-manifest", listing)
    elif case == "source_sha256":
        give("--source-manifest", listing, HEX)
    elif case == "imported_sha256":
        give("--imported-source-manifest", trust, HEX)
    elif case == "duplicate_key":
        duplicate = tmp_path / "duplicate.json"
        duplicate.write_text('{"files": {}, "files": {}}')
        give("--imported-source-manifest", duplicate)
    else:
        give("--imported-source-manifest", tmp_path / "absent.json", HEX)
    calls = []
    assert cli.train_projector.main(args, loader=toy_loader(cli, calls)) == 2
    refused = status(capsys)
    assert refused["status"] == "refused" and refused["phase"] == "admission"
    assert refused["error_type"] == "EngtestRefused" and refused["error"].startswith(message)
    assert calls == []


@pytest.fixture
def pinned_like_source(tmp_path, monkeypatch):
    """Six never-executed source files and both manifests in the formats Phase B admitted.

    Only the six content hashes are substituted, as in test_u2_preflight; the
    source revision and both manifest checks are the real ones.
    """
    source = tmp_path / "source"
    hashes = {}
    for name in preflight.SOURCE_HASHES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"raise RuntimeError('must never execute: {name}')\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(preflight, "SOURCE_HASHES", hashes)
    monkeypatch.setattr(checkpoint, "SOURCE_HASHES", hashes)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    revision = preflight.SOURCE_REVISION
    listing = [{"path": n, "sha256": d, "revision": revision} for n, d in hashes.items()]
    (inputs / "source-manifest.json").write_text(json.dumps(listing))
    files = {n: {"bytes": (source / n).stat().st_size, "sha256": d} for n, d in hashes.items()}
    trust = {"source_revision": revision, "files": files}
    (inputs / "imported-source-manifest.json").write_text(json.dumps(trust))
    (tmp_path / "nvidia").mkdir()
    return tmp_path


def test_each_source_check_refuses_the_other_manifest_format(pinned_like_source):
    """Why job 9258197 was refused, and why no one manifest can serve both checks."""
    base = pinned_like_source
    listing, trust = source_manifests(base)
    with pytest.raises(checkpoint.CheckpointError, match="^expected JSON object$"):
        checkpoint.verify_manifest(
            base / "source", listing, expected_sha256=engtest.sha256_file(listing), kind="source"
        )
    requirements = preflight.U2PreflightRequirements("sha256:" + "0" * 64, "llada2_moe")
    report = preflight.preflight_u2(
        base / "source", base / "nvidia", requirements, source_manifest=trust
    )
    assert "source manifest: source manifest must be a list" in report.incompatible
    assert not report.source_verified


class _ReachedLoad(Exception):
    pass


def test_the_real_loader_gives_each_source_check_its_own_manifest(
    cli, pinned_like_source, monkeypatch, capsys
):
    base = pinned_like_source
    listing, trust = source_manifests(base)
    module = cli.train_projector
    args = module.parse_args(argv(base, write_features(base / "features"), "part-a"))
    module.check_source_manifests(args)
    real_verify, real_preflight = module.verify_manifest, module.preflight_u2
    seen = {"verified": []}

    def verify(root, manifest, *, expected_sha256, kind, variant_prefix=None):
        seen["verified"].append((kind, manifest, expected_sha256))
        if kind == "source":  # the real trust check, on the synthetic source
            return real_verify(root, manifest, expected_sha256=expected_sha256, kind=kind)
        return SimpleNamespace(files={}, identity={}, read=lambda name: b"")  # no weights here

    def preflight_u2(*positional, **keywords):
        seen["report"] = real_preflight(*positional, **keywords)
        seen["preflight_manifest"] = keywords["source_manifest"]
        return seen["report"]

    def load(files, source, **keywords):
        seen["source"] = source
        raise _ReachedLoad

    monkeypatch.setattr(module, "verify_manifest", verify)
    monkeypatch.setattr(module, "preflight_u2", preflight_u2)
    monkeypatch.setattr(module, "require_import_runtime", lambda device: None)
    monkeypatch.setattr(module, "tokenizer_digest", lambda artifacts: "sha256:" + "0" * 64)
    monkeypatch.setattr(module, "load_checkpoint", load)
    with pytest.raises(_ReachedLoad):
        module.load_u2_runtime(args)
    assert seen["verified"] == [
        ("source", trust, engtest.sha256_file(trust)),
        ("checkpoint", base / "assets.json", HEX),
    ]
    assert seen["source"].manifest_sha256 == engtest.sha256_file(trust)
    assert dict(seen["source"].identity) == {"revision": preflight.SOURCE_REVISION}
    assert seen["preflight_manifest"] == listing
    assert seen["report"].source_verified
    assert not [item for item in seen["report"].incompatible if item.startswith("source")]
    # Each load phase is printed as it ends; the stubbed checkpoint load ended this one.
    printed = [line.split()[1] for line in capsys.readouterr().err.splitlines()]
    assert printed == [
        "load.source_manifest",
        "load.device",
        "load.asset_manifest",
        "load.preflight",
    ]


def test_deadline_stop_exits_3_and_the_run_resumes(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features")
    now = [1000.0]

    def clock():
        now[0] += 40.0
        return now[0]

    deadline = ["--deadline-unix", "1300", "--deadline-margin-s", "60"]
    args = argv(tmp_path, features, "part-a", *deadline, "--first-step-estimate-s", "60")
    assert cli.train_projector.main(args, loader=toy_loader(cli, []), clock=clock) == 3
    stopped = status(capsys)
    assert stopped["status"] == "deadline_stop"
    assert [(r["status"], r["end_step"]) for r in stopped["runs"]] == [("deadline_stop", 2)]
    resumed = argv(tmp_path, features, "part-b", "--resume")
    assert cli.train_projector.main(resumed, loader=toy_loader(cli, [])) == 0
    assert [(r["start_step"], r["end_step"]) for r in status(capsys)["runs"]] == [(2, 4)]


def test_a_loader_runtime_error_is_reported_as_failed(cli, tmp_path, capsys):
    features = write_features(tmp_path / "features")

    def broken(args):
        raise RuntimeError("device lost")

    assert cli.train_projector.main(argv(tmp_path, features, "part-a"), loader=broken) == 1
    failed = status(capsys)
    assert failed["status"] == "failed" and failed["error"] == "device lost"
    assert not (tmp_path / "run").exists()
    assert set(failed["phase_s"]) == {"imports", "admission", "features"}  # up to the failure
