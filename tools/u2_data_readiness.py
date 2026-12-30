"""Read-only data and asset readiness check for a U2 production run (login node).

Run it before submitting the job, on the node you will launch from::

    PRISM_ALM_ROOT=... PRISM_ALM_ORB_CACHE=... PRISM_SCITS_ROOT=... \\
    PRISM_KEGG_ROOT=... PRISM_DREAM_ROOT=... PRISM_TULU3_ROOT=... \\
    PRISM_DATA_ROOT=... PRISM_U2_<asset variables> ... \\
    python tools/u2_data_readiness.py --scope text-route \\
        --split-manifest RUN/split_manifest.json --split-manifest-digest HEX

It only lists directories and reads small JSON files. It never writes, never
hashes a data shard, never imports torch and never opens the network. The full
content check of the data is ``tools/build_split_manifest.py``; this tool
checks that the folders, layouts and pins the launcher and the loaders expect
are in place, and that a locked split manifest covers the tasks of the run.

``--scope text-route`` (default) checks the tasks the text-route production
variants train on (text_lm, alm_core, scits_qa, kegg_qa). ``--scope six-task``
checks all of them (adds alm_edit, scits_forecast, dream_expr).

Exit codes: 0 ready (warnings allowed), 1 at least one check failed,
2 usage error. ``--json`` prints one JSON object instead of the text report.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

SCOPES: Mapping[str, tuple[str, ...]] = {
    "text-route": ("text_lm", "alm_core", "scits_qa", "kegg_qa"),
    "six-task": (
        "text_lm",
        "alm_core",
        "alm_edit",
        "scits_qa",
        "scits_forecast",
        "kegg_qa",
        "dream_expr",
    ),
}
# Environment variable that holds each task family's root (task-level layout
# details come from src/data/split_resolvers.py).
ROOT_VARS = (
    "PRISM_ALM_ROOT",
    "PRISM_ALM_ORB_CACHE",
    "PRISM_SCITS_ROOT",
    "PRISM_KEGG_ROOT",
    "PRISM_DREAM_ROOT",
    "PRISM_TULU3_ROOT",
)
TASK_ROOT_VARS: Mapping[str, tuple[str, ...]] = {
    "text_lm": ("PRISM_TULU3_ROOT",),
    "alm_core": ("PRISM_ALM_ROOT", "PRISM_ALM_ORB_CACHE"),
    "alm_edit": ("PRISM_ALM_ROOT", "PRISM_ALM_ORB_CACHE"),
    "scits_qa": ("PRISM_SCITS_ROOT",),
    "scits_forecast": ("PRISM_SCITS_ROOT",),
    "kegg_qa": ("PRISM_KEGG_ROOT", "PRISM_DATA_ROOT"),
    "dream_expr": ("PRISM_DREAM_ROOT",),
}
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Report:
    """Collected check results."""

    checks: list[dict[str, str]] = field(default_factory=list)

    def add(self, status: str, check: str, detail: str) -> None:
        self.checks.append({"status": status, "check": check, "detail": detail})

    @property
    def failed(self) -> bool:
        return any(c["status"] == FAIL for c in self.checks)


def _load(module_name: str, rel: str) -> ModuleType:
    """Load a repo module by path (no package import, no torch)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _root(env: Mapping[str, str], var: str) -> Path | None:
    value = env.get(var, "").strip()
    return Path(value) if value else None


def check_roots(report: Report, env: Mapping[str, str], tasks: Sequence[str]) -> None:
    """Every root the scope needs is set, a readable directory, and not empty."""
    needed = sorted({var for task in tasks for var in TASK_ROOT_VARS[task]})
    for var in needed:
        root = _root(env, var)
        if root is None:
            report.add(FAIL, f"root:{var}", "not set")
        elif not root.is_dir():
            report.add(FAIL, f"root:{var}", "is not a directory on this host")
        elif not os.access(root, os.R_OK | os.X_OK):
            report.add(FAIL, f"root:{var}", "is not readable")
        elif not any(root.iterdir()):
            report.add(FAIL, f"root:{var}", "is empty")
        else:
            report.add(PASS, f"root:{var}", "present")
    for var in ROOT_VARS:
        if var not in needed and _root(env, var) is None:
            report.add(WARN, f"root:{var}", "not set (not needed for this scope)")


def _alm_bucket(report: Report, root: Path, family: str, bucket: str, check: str) -> None:
    bucket_dir = root / family / bucket
    data = _read_json(bucket_dir / "manifest.json")
    if not isinstance(data, dict):
        report.add(FAIL, check, f"{family}/{bucket}/manifest.json is missing or unreadable")
        return
    fmt = str(data.get("format", ""))
    if (
        not (fmt.startswith("alm-") and fmt.endswith("-records-v1"))
        or data.get("complete") is not True
    ):
        report.add(FAIL, check, f"{family}/{bucket}/manifest.json is not a complete release")
        return
    splits = data.get("splits")
    if not isinstance(splits, dict) or "train" not in splits:
        report.add(FAIL, check, f"{family}/{bucket}/manifest.json lists no train split")
        return
    missing = 0
    total = 0
    for split, info in splits.items():
        for entry in (info or {}).get("shards", []) if isinstance(info, dict) else []:
            total += 1
            name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not (bucket_dir / split / name).is_file():
                missing += 1
    if missing:
        report.add(FAIL, check, f"{missing} of {total} listed shard files are missing")
    else:
        report.add(PASS, check, f"{total} listed shard files present")


def check_alm(report: Report, env: Mapping[str, str], tasks: Sequence[str], resolvers: Any) -> None:
    root, cache = _root(env, "PRISM_ALM_ROOT"), _root(env, "PRISM_ALM_ORB_CACHE")
    if root is None or not root.is_dir():
        return
    wanted = [("understanding", "describe", "alm_core")]
    if "alm_edit" in tasks:
        wanted += [("generation", b, "alm_edit") for b in resolvers.ALM_EDIT_BUCKETS]
    for family, bucket, task in wanted:
        if task in tasks:
            _alm_bucket(report, root, family, bucket, f"alm:{family}/{bucket}")
    if cache is None or not cache.is_dir():
        return
    pin = resolvers.ORB_CHECKPOINT_SHA256
    cache_families = [("understanding", "describe")]
    if "alm_edit" in tasks:
        cache_families += [("generation", b) for b in sorted(resolvers.ALM_EDIT_INPUT_BUCKETS)]
    for family, bucket in cache_families:
        label = f"orb_cache:{family}/{bucket}"
        base = cache / family / bucket
        manifests = sorted(base.glob("*/*/manifest.json"))
        if not manifests:
            report.add(FAIL, label, "no cache manifest.json under <bucket>/<split>/<shard>/")
            continue
        bad = 0
        for path in manifests:
            data = _read_json(path)
            ok = (
                isinstance(data, dict)
                and data.get("complete") is True
                and data.get("checkpoint_sha256") == pin
                and (path.parent / "features.tar").is_file()
            )
            bad += 0 if ok else 1
        if bad:
            report.add(FAIL, label, f"{bad} of {len(manifests)} caches are incomplete or off-pin")
        else:
            report.add(PASS, label, f"{len(manifests)} caches complete, checkpoint pin matches")


def check_scits(report: Report, env: Mapping[str, str], tasks: Sequence[str]) -> None:
    root = _root(env, "PRISM_SCITS_ROOT")
    if root is None or not root.is_dir():
        return
    for task, sub in (("scits_qa", "text"), ("scits_forecast", "numerical")):
        if task not in tasks:
            continue
        label = f"scits:{sub}"
        data = _read_json(root / sub / "manifest.json")
        if not isinstance(data, dict):
            report.add(FAIL, label, f"{sub}/manifest.json is missing or unreadable")
            continue
        missing = total = 0
        for key, subdir in (("shards", "shards"), ("val_shards", "val_shards")):
            listed = data.get(key)
            if not isinstance(listed, list) or not listed:
                report.add(FAIL, label, f"{sub}/manifest.json lists no {key}")
                break
            for entry in listed:
                total += 1
                name = entry.get("name") if isinstance(entry, dict) else None
                if not isinstance(name, str) or not (root / sub / subdir / name).is_file():
                    missing += 1
        else:
            if missing:
                report.add(FAIL, label, f"{missing} of {total} listed shard files are missing")
            else:
                report.add(PASS, label, f"{total} listed shard files present")


def check_kegg(
    report: Report, env: Mapping[str, str], tasks: Sequence[str], resolvers: Any
) -> None:
    if "kegg_qa" not in tasks:
        return
    data_root, kegg = _root(env, "PRISM_DATA_ROOT"), _root(env, "PRISM_KEGG_ROOT")
    if data_root is None or kegg is None or not data_root.is_dir() or not kegg.is_dir():
        return
    stream = data_root / resolvers.KEGG_SPLIT_DIRS["train"]
    try:
        same = kegg.resolve() == stream.resolve()
    except OSError:
        same = False
    if same:
        report.add(PASS, "kegg:root", "PRISM_KEGG_ROOT is the training stream directory")
    else:
        report.add(
            FAIL,
            "kegg:root",
            "PRISM_KEGG_ROOT must be PRISM_DATA_ROOT/dna_local_shards/kegg (the stream reads that)",
        )
    for split, rel in resolvers.KEGG_SPLIT_DIRS.items():
        split_dir = data_root / rel
        state = _read_json(split_dir / "state.json")
        label = f"kegg:{split}"
        if not isinstance(state, dict):
            report.add(FAIL, label, f"{rel}/state.json is missing or unreadable")
            continue
        files = [e.get("filename") for e in state.get("_data_files", []) if isinstance(e, dict)]
        absent = [f for f in files if not isinstance(f, str) or not (split_dir / f).is_file()]
        if not files:
            report.add(FAIL, label, "state.json lists no data files")
        elif absent:
            report.add(FAIL, label, f"{len(absent)} of {len(files)} listed arrow files missing")
        else:
            report.add(PASS, label, f"{len(files)} arrow files present")


def check_dream(
    report: Report, env: Mapping[str, str], tasks: Sequence[str], resolvers: Any
) -> None:
    if "dream_expr" not in tasks:
        return
    root = _root(env, "PRISM_DREAM_ROOT")
    if root is None or not root.is_dir():
        return
    missing = [name for name in resolvers.DREAM_FILES.values() if not (root / name).is_file()]
    if missing:
        report.add(FAIL, "dream:files", f"missing: {', '.join(missing)}")
    else:
        report.add(PASS, "dream:files", "train, val and test files present")
    stats = resolvers.PINNED_STATISTICS["dream_expr"]["target_standardization"]
    report.add(
        PASS,
        "dream:pinned_statistics",
        f"target_mean {stats['target_mean']}, target_std {stats['target_std']} (pinned in code)",
    )


def check_tulu3(report: Report, env: Mapping[str, str], tasks: Sequence[str]) -> None:
    if "text_lm" not in tasks:
        return
    root = _root(env, "PRISM_TULU3_ROOT")
    if root is None or not root.is_dir():
        return
    files = sorted((root / "data").glob("*.parquet")) or sorted(root.glob("*.parquet"))
    if files:
        report.add(PASS, "tulu3:parquet", f"{len(files)} parquet files")
    else:
        report.add(FAIL, "tulu3:parquet", "no data/*.parquet or *.parquet files")


def _bare_pin(value: str) -> str:
    return value[len("sha256:") :] if value.startswith("sha256:") else value


def check_u2_assets(report: Report, env: Mapping[str, str]) -> None:
    """The PRISM_U2_* asset variables point at existing files and match their pins."""
    options = _load("_u2_options_probe", "src/backends/u2_options.py")
    asset_env: Mapping[str, str] = options.ASSET_ENV
    for option, var in asset_env.items():
        value = env.get(var, "").strip()
        if option == "tokenizer_digest":
            report.add(
                PASS if value else WARN, f"u2:{var}", "set" if value else "not set (optional)"
            )
            continue
        if not value:
            report.add(FAIL, f"u2:{var}", "not set")
            continue
        if option.endswith("_sha256"):
            continue
        path = Path(value)
        if not path.exists():
            report.add(FAIL, f"u2:{var}", "path does not exist on this host")
            continue
        pin_var = asset_env.get(f"{option}_sha256")
        pin = env.get(pin_var or "", "").strip()
        if pin_var is not None and path.is_file():
            if not pin:
                report.add(FAIL, f"u2:{pin_var}", "not set")
            elif _sha256(path) != _bare_pin(pin):
                report.add(FAIL, f"u2:{pin_var}", "does not match the digest of the file")
            else:
                report.add(PASS, f"u2:{pin_var}", "matches the file")
        elif path.is_dir() or pin_var is None:
            report.add(PASS, f"u2:{var}", "present")


def check_split_manifest(
    report: Report, tasks: Sequence[str], path: str | None, digest: str | None
) -> None:
    """A locked split manifest loads, matches its pin and covers the scope's tasks."""
    if not path:
        report.add(WARN, "split_manifest", "no --split-manifest given (coverage not checked)")
        return
    if not digest:
        report.add(FAIL, "split_manifest", "--split-manifest-digest is required with a manifest")
        return
    manifest_mod = _load("_split_manifest_probe", "src/data/split_manifest.py")
    try:
        manifest = manifest_mod.load_manifest(path, expected_digest=digest)
    except (OSError, ValueError) as exc:
        report.add(FAIL, "split_manifest", f"cannot load or verify: {type(exc).__name__}")
        return
    report.add(PASS, "split_manifest", "loaded and digest matches")
    for task in tasks:
        try:
            entry = manifest.task_entry(task)
        except ValueError:
            report.add(FAIL, f"manifest:{task}", "task is not covered")
            continue
        blocked = [f"{p.role}:{p.blocker.code}" for p in entry.partitions if p.blocker is not None]
        has_train = any(p.role == "train" and p.blocker is None for p in entry.partitions)
        if not has_train:
            report.add(FAIL, f"manifest:{task}", f"no ready train partition ({', '.join(blocked)})")
        elif blocked:
            report.add(WARN, f"manifest:{task}", f"train ready; blocked: {', '.join(blocked)}")
        else:
            report.add(PASS, f"manifest:{task}", "all partitions ready")


def run_checks(
    env: Mapping[str, str],
    scope: str,
    split_manifest: str | None = None,
    split_manifest_digest: str | None = None,
) -> Report:
    """Run every check for ``scope`` against ``env`` and return the report."""
    tasks = SCOPES[scope]
    resolvers = _load("_split_resolvers_probe", "src/data/split_resolvers.py")
    report = Report()
    check_roots(report, env, tasks)
    check_alm(report, env, tasks, resolvers)
    check_scits(report, env, tasks)
    check_kegg(report, env, tasks, resolvers)
    check_dream(report, env, tasks, resolvers)
    check_tulu3(report, env, tasks)
    check_u2_assets(report, env)
    check_split_manifest(report, tasks, split_manifest, split_manifest_digest)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scope", choices=sorted(SCOPES), default="text-route")
    parser.add_argument("--split-manifest", help="locked split manifest (JSON) to check coverage")
    parser.add_argument("--split-manifest-digest", help="expected digest of that manifest")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    report = run_checks(os.environ, args.scope, args.split_manifest, args.split_manifest_digest)
    if args.json:
        print(
            json.dumps(
                {"scope": args.scope, "ready": not report.failed, "checks": report.checks},
                indent=2,
            )
        )
    else:
        for item in report.checks:
            print(f"[{item['status']}] {item['check']}: {item['detail']}")
        print(f"U2 data readiness ({args.scope}): {'NOT READY' if report.failed else 'READY'}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
