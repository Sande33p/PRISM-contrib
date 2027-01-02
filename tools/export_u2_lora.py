"""Export the U2 backbone adapters of a trainer checkpoint in PRISM's torchtune LoRA format.

    python tools/export_u2_lora.py <run-dir>/checkpoints/step-000010 --out <dir>/lora_adapter.pt

writes ``lora_adapter.pt`` and its sidecar ``lora_adapter.pt.meta.json`` as
``src/utils/lora_utils.py``'s ``save_lora_adapter`` does, keyed by the adapted linears' paths in
``LLaDA2MoeModelLM`` (``model.layers.<i>.attention.query_key_value.lora_a.weight``, ...). On a
module-calling U2 model, load it with ``apply_lora_torchtune`` (the sidecar's rank, alpha and
target_modules, dropout 0.0) and ``load_lora_adapter``, then move the wrapped model to its device
and its ``LoRALinear`` layers to its dtype (``apply_lora_torchtune`` builds them on the CPU in the
default dtype), or fold it into the weights with
``src.backends.u2_lora_export.merge_adapter(model, path)``, which merges on the model's device
(``merge_lora_into_base(model, path, alpha)`` merges a model on the CPU only); check the model
with ``src.backends.u2_lora_export.check_fits`` first.
``src/backends/u2_lora_export.py`` describes the format, the checks, these steps and the limits.

The adapter settings are the run's ``options.backbone_lora``. Without ``--rank`` and ``--alpha``
they are read from the ``run_manifest.json`` of the run that wrote the checkpoint (two levels above
the step directory, or ``--run-manifest``), which must carry the checkpoint's config digest. Either
way they must reproduce the adapter identity the checkpoint records (rank, alpha, dropout 0.0,
targets, linears, dtype and the ``u2_lora.py`` digest); ``--lora-code-digest`` gives the SHA-256 of
the ``u2_lora.py`` that trained the checkpoint when it differs from this tree's. ``--strip-prefix
model.`` keys the adapter for a model rooted at ``LLaDA2MoeModel``; ``--key-prefix`` puts a prefix
in front of every path.

``--out`` is a ``.pt`` file path or an existing directory (which gets ``lora_adapter.pt``);
existing files are kept unless ``--overwrite``. On success one JSON line is printed: the two
files without their directory, the counts, rank, alpha, dtype and digests.

Exit codes: 0 written, 1 refused or unreadable (nothing written), 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.backends import u2_lora_export as export


def make_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Export U2 backbone adapters to PRISM's torchtune LoRA adapter format.",
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="trainer checkpoint directory (<run>/checkpoints/step-NNNNNN) or its state.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            f"adapter .pt file to write (sidecar <out>.meta.json); an existing directory gets "
            f"{export.ADAPTER_FILE}"
        ),
    )
    parser.add_argument("--rank", type=int, help="options.backbone_lora.rank of the run")
    parser.add_argument("--alpha", type=float, help="options.backbone_lora.alpha of the run")
    parser.add_argument(
        "--target-modules",
        help="comma-separated options.backbone_lora.target_modules (default: all five targets)",
    )
    parser.add_argument(
        "--dropout", type=float, help="options.backbone_lora.dropout (must be 0.0, the default)"
    )
    parser.add_argument(
        "--run-manifest",
        type=Path,
        help="run_manifest.json to read the settings from (default: two levels above the step)",
    )
    parser.add_argument(
        "--lora-code-digest",
        help="SHA-256 of the u2_lora.py that trained the checkpoint (default: this tree's)",
    )
    parser.add_argument("--strip-prefix", default="", help="prefix removed from every path")
    parser.add_argument("--key-prefix", default="", help="prefix put in front of every path")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    return parser


def _settings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any] | None:
    explicit = args.rank is not None or args.alpha is not None
    if explicit and (args.rank is None or args.alpha is None):
        parser.error("--rank and --alpha go together")
    if not explicit:
        if args.target_modules is not None or args.dropout is not None:
            parser.error("--target-modules and --dropout need --rank and --alpha")
        return None
    if args.run_manifest is not None:
        parser.error("give --rank and --alpha or --run-manifest, not both")
    settings: dict[str, Any] = {"rank": args.rank, "alpha": args.alpha}
    if args.dropout is not None:
        settings["dropout"] = args.dropout
    if args.target_modules is not None:
        settings["target_modules"] = [item.strip() for item in args.target_modules.split(",")]
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    """Run the exporter; return the process exit code."""
    parser = make_parser()
    args = parser.parse_args(argv)
    settings = _settings(args, parser)
    try:
        adapter = export.adapter_from_checkpoint(
            args.checkpoint,
            settings,
            run_manifest=args.run_manifest,
            code_digest=args.lora_code_digest,
            strip_prefix=args.strip_prefix,
            key_prefix=args.key_prefix,
        )
        written = export.write_adapter(adapter, args.out, overwrite=args.overwrite)
    except (export.U2LoRAExportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    record = written.record
    checkpoint = record["checkpoint"]
    print(
        json.dumps(
            {
                "adapter": written.adapter.name,
                "meta": written.meta.name,
                "adapted_linears": len(adapter.paths),
                "tensors": len(adapter.state),
                "rank": adapter.rank,
                "alpha": adapter.alpha,
                "target_modules": record["target_modules"],
                "dtype": record["dtype"],
                "adapter_sha256": record["adapter_sha256"],
                "checkpoint_sha256": checkpoint["sha256"],
                "step_dir": checkpoint["step_dir"],
                "identity": record["u2_lora"]["identity"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
