#!/usr/bin/env python3
"""Step 2 of the U2 engineering test: train only U2ContinuousProjector on frozen features.

Run in the U2 parity environment; nothing is installed or downloaded. The
process checks its paths, its two source manifests and the feature set first,
then verifies the source and asset manifests, strict-loads U2 once through the
existing loader (the pinned imports allow one load per process), builds
``U2NativeForward`` and calls ``src.training.u2_projector_engtest.train``.
``--resume`` continues a run from its latest checkpoint. ``--reference-dir``
then trains an uninterrupted reference run in the same process once the main
run has finished as requested (completed, or the requested forced stop), so
continuity is checked without a third model load. In the two-job layout of
docs/experiments/u2_engtest_v1.md the first job runs the forced-stop part and
the reference in one process and a second job resumes the part. The targets
are stand-in captions: this is an engineering test with no scientific claim.

Prints one JSON status line, with the wall seconds of each start-up and
training phase in ``phase_s``; each phase is also printed to stderr as an
``engtest-phase`` line when it ends. Exit codes: 0 finished as requested
(completed, or the requested forced stop), 3 stopped at the deadline
(resumable), 2 refused, 1 failed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

# The heavy imports below (torch, and the accelerator extension through the backends)
# are the first start-up phase that ``phase_s`` reports.
_IMPORTS_T0 = time.monotonic()

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from src.backends.u2_checkpoint import (
    CheckpointError,
    UnsupportedRuntimeError,
    load_checkpoint,
    require_import_runtime,
    safe_path,
    verify_manifest,
)
from src.backends.u2_native import NativeConfigV1, U2NativeForward
from src.backends.u2_preflight import U2PreflightRequirements, preflight_u2
from src.backends.u2_text_renderer import TOKENIZER_ARTIFACT_NAMES, tokenizer_digest
from src.data.diffusion_batch import TextTokenContract
from src.objectives.masked_categorical import GLOBAL_POLICY, REFERENCE_POLICY
from src.training import u2_projector_engtest as engtest

_IMPORTS_S = round(time.monotonic() - _IMPORTS_T0, 3)

REFERENCE_LABEL = "reference"
_LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_HEX = re.compile(r"[0-9a-f]{64}")
_MANIFEST_LIMIT = 64 * 1024 * 1024  # the bound verify_manifest applies


@dataclass(frozen=True)
class Runtime:
    """What one model load provides to the training loop."""

    forward: U2NativeForward
    native_config: NativeConfigV1
    contract: TextTokenContract
    codec: engtest.CaptionCodec
    identities: Mapping[str, Any]
    provenance: Mapping[str, Any]
    startup_s: Mapping[str, float] = field(default_factory=dict)


class _Phases:
    """Wall seconds of consecutive phases; each is printed to stderr when it ends.

    The processes of job 9258684 spent 20-25 minutes before their first training
    step. These timings say where; they change nothing that runs.
    """

    def __init__(self, prefix: str = "") -> None:
        self._prefix = prefix
        self._last = time.monotonic()
        self.seconds: dict[str, float] = {}

    def record(self, name: str, seconds: float) -> None:
        key = self._prefix + name
        self.seconds[key] = round(seconds, 3)
        print(f"engtest-phase {key} {seconds:.1f}s", file=sys.stderr, flush=True)

    def mark(self, name: str) -> None:
        now = time.monotonic()
        self.record(name, now - self._last)
        self._last = now


def _hex(value: str) -> str:
    if not _HEX.fullmatch(value):
        raise argparse.ArgumentTypeError("expected 64 lowercase hex characters")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line; every identity is required, nothing is guessed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--features-manifest-sha256", type=_hex, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        required=True,
        help="the six-entry preflight list (source-manifest.json) that preflight_u2 reads",
    )
    parser.add_argument("--source-manifest-sha256", type=_hex, required=True)
    parser.add_argument(
        "--imported-source-manifest",
        type=Path,
        required=True,
        help="the imported-source trust manifest (a JSON object) that verify_manifest checks",
    )
    parser.add_argument("--imported-source-manifest-sha256", type=_hex, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--asset-manifest-sha256", type=_hex, required=True)
    parser.add_argument("--device", required=True, help="explicit indexed device, e.g. xpu:0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, required=True, help="target optimizer steps")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--objective-policy", default=REFERENCE_POLICY, choices=(REFERENCE_POLICY, GLOBAL_POLICY)
    )
    parser.add_argument("--min-admitted", type=int, default=1)
    parser.add_argument("--force-stop-after-step", type=int)
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--deadline-margin-s", type=float, default=300.0)
    parser.add_argument("--first-step-estimate-s", type=float, default=120.0)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--no-final-full-verify", action="store_true")
    return parser.parse_args(argv)


def build_controls(
    args: argparse.Namespace,
) -> tuple[engtest.TrainConfig, engtest.RunControl, engtest.RunControl | None]:
    """Return the training config, the main run control and the reference control."""
    config = engtest.TrainConfig(
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        block_size=args.block_size,
        seed=args.seed,
        objective_policy=args.objective_policy,
        min_admitted=args.min_admitted,
    )
    common = {
        "deadline_unix": args.deadline_unix,
        "deadline_margin_s": args.deadline_margin_s,
        "first_step_estimate_s": args.first_step_estimate_s,
        "checkpoint_every": args.checkpoint_every,
        "final_full_verify": not args.no_final_full_verify,
    }
    control = engtest.RunControl(stop_after_step=args.force_stop_after_step, **common)
    if args.reference_dir is None:
        return config, control, None
    # The reference is never force-stopped: it is the uninterrupted run. It may follow
    # a forced-stop main run (two-job layout) or a resumed one (one-job layout).
    return config, control, engtest.RunControl(**common)


def check_paths(args: argparse.Namespace) -> None:
    """Refuse unusable run directories before any expensive work starts."""
    if not _LABEL.fullmatch(args.label) or args.label == REFERENCE_LABEL:
        raise engtest.EngtestRefused("label must be 1-32 of [a-z0-9-] and not 'reference'")
    run_dir = args.run_dir
    if args.resume:
        if run_dir.is_symlink() or not (run_dir / "checkpoints" / "latest.json").is_file():
            raise engtest.EngtestRefused("--resume needs a run directory with a checkpoint")
    elif run_dir.exists() or run_dir.is_symlink() or not run_dir.parent.is_dir():
        raise engtest.EngtestRefused("a fresh run needs a new run directory in an existing parent")
    for name in (f"run-{args.label}.json", f"steps-{args.label}.jsonl"):
        if (run_dir / name).exists() or (run_dir / name).is_symlink():
            raise engtest.EngtestRefused(f"{name} already exists; use a new label")
    reference = args.reference_dir
    if reference is not None and (
        reference.exists()
        or reference.is_symlink()
        or not reference.parent.is_dir()
        or reference.resolve() == run_dir.resolve()
    ):
        raise engtest.EngtestRefused("--reference-dir must be a new directory beside the run")


def _unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _no_constant(value: str) -> Any:
    raise ValueError(f"nonfinite JSON: {value}")


def _pinned_json(path: Path, expected_sha256: str, flag: str) -> Any:
    """Read one bounded manifest, check its pinned SHA256 and parse it strictly."""
    try:
        local = safe_path(path.parent, path.name)
    except CheckpointError as exc:
        raise engtest.EngtestRefused(f"{flag}: {exc}") from exc
    if not local.is_file() or local.stat().st_size > _MANIFEST_LIMIT:
        raise engtest.EngtestRefused(f"{flag} must name a bounded regular file")
    raw = local.read_bytes()
    if engtest.sha256_hex(raw) != expected_sha256:
        raise engtest.EngtestRefused(f"{flag} does not match its pinned SHA256")
    try:
        return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_no_constant)
    except (UnicodeError, ValueError) as exc:
        raise engtest.EngtestRefused(f"{flag} is not strict JSON: {exc}") from exc


def check_source_manifests(args: argparse.Namespace) -> None:
    """Refuse unpinned or swapped source manifests before the features or the model load.

    U2 has two source manifests in different formats, and the parity runner
    takes them separately too. ``--source-manifest`` is the six-entry preflight
    list that ``preflight_u2`` reads. ``--imported-source-manifest`` is the
    trust manifest, an object with a ``files`` object, that
    ``verify_manifest(kind="source")`` checks. Each check needs its own file:
    job 9258197 gave the list to both and was refused with "expected JSON
    object". The loader still checks the contents; this only refuses a wrong
    file early, from its format.
    """
    preflight = _pinned_json(args.source_manifest, args.source_manifest_sha256, "--source-manifest")
    if not isinstance(preflight, list) or not all(isinstance(e, dict) for e in preflight):
        raise engtest.EngtestRefused(
            "--source-manifest must be the six-entry preflight list (a JSON list of file "
            "entries), not the imported-source trust manifest"
        )
    imported = _pinned_json(
        args.imported_source_manifest,
        args.imported_source_manifest_sha256,
        "--imported-source-manifest",
    )
    if not isinstance(imported, dict) or not isinstance(imported.get("files"), dict):
        raise engtest.EngtestRefused(
            "--imported-source-manifest must be the imported-source trust manifest (a JSON "
            "object with a files object), not the six-entry preflight list"
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if value == value and abs(value) != float("inf") else str(value)
    return str(value)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_record(device: torch.device, device_identity: str) -> dict[str, Any]:
    """Return the software and device identity of this process; no environment dump."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": {
            name: _version(name)
            for name in (
                "torch",
                "transformers",
                "safetensors",
                "numpy",
                "intel-extension-for-pytorch",
            )
        },
        "device": str(device),
        "device_identity": device_identity,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "pbs_jobid": os.environ.get("PBS_JOBID"),
    }


def load_u2_runtime(args: argparse.Namespace) -> Runtime:
    """Verify manifests and strict-load U2 exactly as the parity runner does."""
    phases = _Phases("load.")
    device = torch.device(args.device)
    # The trust manifest, not the preflight list; preflight_u2 below reads the list.
    source = verify_manifest(
        args.source_root,
        args.imported_source_manifest,
        expected_sha256=args.imported_source_manifest_sha256,
        kind="source",
    )
    phases.mark("source_manifest")
    require_import_runtime(device)
    if device.type == "cpu":
        device_identity = "cpu"
    else:
        backend = getattr(torch, device.type)
        if not backend.is_available() or device.index >= backend.device_count():
            raise UnsupportedRuntimeError("selected indexed device unavailable; no fallback")
        device_identity = str(backend.get_device_properties(device))
    phases.mark("device")
    files = verify_manifest(
        args.checkpoint_root,
        args.asset_manifest,
        expected_sha256=args.asset_manifest_sha256,
        kind="checkpoint",
        variant_prefix="nvidia/",
    )
    artifacts = {k: files.read(k) for k in TOKENIZER_ARTIFACT_NAMES if k in files.files}
    phases.mark("asset_manifest")
    report = preflight_u2(
        args.source_root,
        args.checkpoint_root,
        U2PreflightRequirements(
            tokenizer_digest(artifacts),
            "llada2_moe",
            dtype="bfloat16",
            artifact_hashes={k: v["sha256"] for k, v in files.files.items()},
        ),
        source_manifest=args.source_manifest,
    )
    phases.mark("preflight")
    bound, _generator = load_checkpoint(
        files, source, device=device, dtype=torch.bfloat16, preflight=report
    )
    phases.mark("checkpoint")
    native_config = NativeConfigV1()
    forward = U2NativeForward(bound, native_config)
    phases.mark("native_forward")
    contract = TextTokenContract(tokenizer_digest=forward.identity.tokenizer_digest)
    tokenizer = bound.tokenizer
    codec = engtest.u2_caption_codec(
        tokenizer,
        prompt_vocab_size=forward.tokens.prompt_vocab_size,
        special_ids=(*contract.tokenizer_special_ids, *tokenizer.special_token_ids.values()),
    )
    phases.mark("codec")
    provenance = _jsonable(bound.provenance)
    identities = {
        "u2_provenance_sha256": engtest.sha256_hex(engtest.canonical(provenance).encode()),
        "source_manifest_sha256": args.source_manifest_sha256,
        "imported_source_manifest_sha256": args.imported_source_manifest_sha256,
        "asset_manifest_sha256": args.asset_manifest_sha256,
        "checkpoint_repository": files.identity["repository"],
        "checkpoint_revision": files.identity["revision"],
        "checkpoint_variant": files.identity["variant"],
        "checkpoint_index_sha256": files.files["model.safetensors.index.json"]["sha256"],
        "checkpoint_config_sha256": files.files["config.json"]["sha256"],
        "checkpoint_shard_sha256s": {
            k: v["sha256"] for k, v in files.files.items() if k.endswith(".safetensors")
        },
        "tokenizer_digest": tokenizer.tokenizer_digest,
        "renderer_revision": tokenizer.renderer_revision,
        "tokenizer_artifact_sha256s": _jsonable(dict(tokenizer.artifact_hashes)),
        "special_token_ids": dict(tokenizer.special_token_ids),
        "runtime": runtime_record(device, device_identity),
    }
    return Runtime(
        forward, native_config, contract, codec, identities, provenance, dict(phases.seconds)
    )


def _brief(record: Mapping[str, Any]) -> dict[str, Any]:
    timing = record["timing"]["step_time_s"]
    return {
        "label": record["label"],
        "status": record["status"],
        "start_step": record["start_step"],
        "end_step": record["end_step"],
        "checkpoint_sha256": record["checkpoint"]["sha256"],
        "loss_mean": record["loss_mean"],
        "step_time_median_s": timing["median"],
        "peak_allocated_bytes": record["memory"]["peak_allocated_bytes"],
        "admitted": record["data_plan_counts"],
    }


def _write_provenance(run_dir: Path, label: str, provenance: Mapping[str, Any]) -> None:
    path = run_dir / f"u2-provenance-{label}.json"
    if run_dir.is_dir() and not path.exists():
        engtest.write_json(path, provenance)


def _emit(value: Mapping[str, Any]) -> None:
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    loader: Callable[[argparse.Namespace], Runtime] = load_u2_runtime,
    clock: Callable[[], float] = time.time,
) -> int:
    """Run one training invocation and print a JSON status line."""
    args = parse_args(argv)
    phase = "admission"
    runtime: Runtime | None = None
    phases = _Phases()
    phases.record("imports", _IMPORTS_S)

    def phase_s() -> dict[str, float]:
        startup = runtime.startup_s if runtime is not None else {}
        return {**phases.seconds, **startup}

    try:
        config, control, reference_control = build_controls(args)
        check_paths(args)
        check_source_manifests(args)
        phases.mark("admission")
        features = engtest.load_feature_set(
            args.features_dir, expected_manifest_sha256=args.features_manifest_sha256
        )
        phases.mark("features")
        runtime = loader(args)
        phases.mark("load")
        phase = "training"
        common = {
            "forward": runtime.forward,
            "features": features,
            "codec": runtime.codec,
            "contract": runtime.contract,
            "native_config": runtime.native_config,
            "config": config,
            "clock": clock,
            "identities": runtime.identities,
        }
        records = [
            engtest.train(
                **common,
                control=control,
                run_dir=args.run_dir,
                label=args.label,
                resume=args.resume,
            )
        ]
        phases.mark(f"train.{args.label}")
        _write_provenance(args.run_dir, args.label, runtime.provenance)
        # Only after the main run finished as requested: a deadline stop leaves no time.
        if reference_control is not None and records[0]["status"] in ("completed", "forced_stop"):
            records.append(
                engtest.train(
                    **common,
                    control=reference_control,
                    run_dir=args.reference_dir,
                    label=REFERENCE_LABEL,
                    resume=False,
                )
            )
            phases.mark(f"train.{REFERENCE_LABEL}")
            _write_provenance(args.reference_dir, REFERENCE_LABEL, runtime.provenance)
    except (engtest.EngtestRefused, CheckpointError, UnsupportedRuntimeError) as exc:
        _emit(
            {
                "status": "refused",
                "phase": phase,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "phase_s": phase_s(),
            }
        )
        return 2
    except Exception as exc:  # reported as one JSON line; the traceback goes to stderr
        traceback.print_exc(file=sys.stderr)
        if runtime is not None:
            _write_provenance(args.run_dir, args.label, runtime.provenance)
        refused = phase == "admission" and isinstance(exc, ValueError)
        _emit(
            {
                "status": "refused" if refused else "failed",
                "phase": phase,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "phase_s": phase_s(),
            }
        )
        return 2 if refused else 1
    statuses = [record["status"] for record in records]
    wanted_reference = reference_control is not None
    finished = statuses[0] in ("completed", "forced_stop") and (
        not wanted_reference or statuses[1:] == ["completed"]
    )
    code = 0 if finished else 3
    _emit(
        {
            "status": "written" if finished else "deadline_stop",
            "runs": [_brief(r) for r in records],
            "phase_s": phase_s(),
        }
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
