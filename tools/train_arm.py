#!/usr/bin/env python3
"""Train one benchmark arm from a config (dry run on CPU toy arms, or a real adapter)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.arm_workflow import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
