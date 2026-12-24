#!/usr/bin/env python3
"""Check that a forced stop plus resume reproduces an uninterrupted engineering-test run.

Reads the ``part-a`` and ``part-b`` records, step logs and final checkpoints
in ``--run-dir`` and the ``reference`` run in ``--reference-dir``, compares them
with ``src.training.u2_projector_engtest.verify_continuity`` and writes the
report to ``--output``, which must be a new file. The protocol is pinned on the
command line (``--expected-steps``, ``--expected-stop-step`` and
``--expected-grad-accum``), never read from the evidence. Every record is parsed
strictly and validated before any comparison: every identity must be present
and equal, every step must hold a complete micro-step record and the schedule
must match exactly. Losses and the final projector must agree within tolerances
that are fixed before the job, because the U2 oracle was not bitwise repeatable
on XPU; bitwise flags are reported as well. This checks the engineering of stop
and resume only; it carries no scientific claim.

Prints one JSON status line. Exit codes: 0 passed; 1 failed, which includes
malformed, non-finite or incomplete evidence; 2 refused, meaning the check
could not run (a bad argument, a missing run directory or an existing output).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training import u2_projector_engtest as engtest

# Engineering thresholds for one BF16 XPU tile, fixed before any Aurora data.
DEFAULT_TOLERANCES = {
    "loss_rtol": 0.02,
    "loss_atol": 1e-3,
    "projector_rtol": 0.01,
    "update_rtol": 0.1,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Write the continuity report and print a JSON status line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-steps", type=int, required=True)
    parser.add_argument("--expected-stop-step", type=int, required=True)
    parser.add_argument("--expected-grad-accum", type=int, required=True)
    for name, value in DEFAULT_TOLERANCES.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = parser.parse_args(argv)
    tolerances = {name: getattr(args, name) for name in DEFAULT_TOLERANCES}
    try:
        if args.output.exists() or args.output.is_symlink():
            raise engtest.EngtestRefused("the output file already exists")
        if any(not 0.0 <= value < float("inf") for value in tolerances.values()):
            raise engtest.EngtestRefused("tolerances must be finite and non-negative")
        report = engtest.verify_continuity(
            args.run_dir,
            args.reference_dir,
            expected_steps=args.expected_steps,
            expected_stop_step=args.expected_stop_step,
            expected_grad_accum=args.expected_grad_accum,
            **tolerances,
        )
        engtest.write_json(args.output, report)
    except (engtest.EngtestRefused, OSError, KeyError, TypeError, ValueError) as exc:
        status = {"status": "refused", "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(status, sort_keys=True), flush=True)
        return 2
    status = {
        "status": "passed" if report["passed"] else "failed",
        "schema": report["schema"],
        "checks": report["checks"],
        "failures": report["failures"],
        "loss_bitwise": report["loss_bitwise"],
        "projector": report["projector"],
        "output": args.output.name,
    }
    print(json.dumps(status, sort_keys=True), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
