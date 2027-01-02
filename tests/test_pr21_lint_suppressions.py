"""Pin the per-file ruff suppressions of PR #21's lines to the findings they hide.

pyproject.toml suppresses, file by file, lint findings on lines PR #21 (AI-ModCon/PRISM)
wrote, instead of fixing them in files the next sync merges. An entry covers its whole
file, so it would also hide a new finding of the same code there, and it would outlive
PR #21's own fix. This test pins what the entries hide: with the per-file-ignores table
emptied, ruff must report exactly the findings recorded below.

When a sync brings PR #21's fix for a file, its count drops and this test fails: drop the
file's row here and its entry in pyproject.toml. When a new finding of a suppressed code
appears in one of these files, its count rises and this test fails instead of the entry
hiding it. A new entry of this kind needs its row here too.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import Counter

import pytest

pytestmark = [pytest.mark.unit]

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# File -> rule code -> count of findings on PR #21's lines (5dd4ee9) that its
# pyproject.toml entry suppresses. ruff 0.15.4 and CI's 0.16.9 report the same ones.
PR21_FINDINGS: dict[str, dict[str, int]] = {
    "applications/omnimodal/eval_alm_property.py": {"I001": 1},
    "applications/timeseries/qualify_scits_numerical.py": {"B905": 1, "I001": 1},
    "tests/test_eval_alm_property.py": {"E731": 1, "I001": 1},
    "tests/test_omnimodal_freeze_policy.py": {"B905": 2},
    "tests/test_omnimodal_length_audit.py": {"I001": 1},
    "tests/test_output_routing.py": {"I001": 1},
    "tests/test_scits_numerical_qualification.py": {"I001": 1},
    "tools/scan_alm_core_text_lengths.py": {"I001": 1},
    "tools/scan_omnimodal_text_lengths.py": {"I001": 1},
}


def _per_file_ignores() -> dict[str, set[str]]:
    """Read the per-file-ignores table of pyproject.toml (3.10 has no tomllib)."""
    with open(os.path.join(_ROOT, "pyproject.toml"), encoding="utf-8") as fh:
        text = fh.read()
    table = re.search(r"(?ms)^\[tool\.ruff\.lint\.per-file-ignores\]\n(.*?)^\[", text)
    assert table is not None, "pyproject.toml has no [tool.ruff.lint.per-file-ignores] table"
    return {
        path: set(re.findall(r'"([A-Z]+[0-9]*)"', codes))
        for path, codes in re.findall(r'(?m)^"([^"]+)"\s*=\s*\[([^\]]*)\]', table.group(1))
    }


def test_each_entry_lists_exactly_the_recorded_codes() -> None:
    entries = _per_file_ignores()
    for path, findings in PR21_FINDINGS.items():
        assert entries.get(path) == set(findings), path


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff not on PATH")
def test_the_entries_hide_exactly_the_recorded_findings() -> None:
    codes = sorted({code for findings in PR21_FINDINGS.values() for code in findings})
    # Emptying the whole table lifts only these entries for the selected codes: the wider
    # entries that also match these files (tests/**, tools/**, applications/**) exempt D1 alone.
    result = subprocess.run(
        [
            "ruff",
            "check",
            "--no-cache",
            "--exit-zero",
            "--output-format",
            "json",
            "--config",
            "lint.per-file-ignores = {}",
            "--select",
            ",".join(codes),
            *PR21_FINDINGS,
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    found = Counter(
        (os.path.relpath(item["filename"], _ROOT).replace(os.sep, "/"), item["code"])
        for item in json.loads(result.stdout)
    )
    recorded = Counter(
        {
            (path, code): count
            for path, rows in PR21_FINDINGS.items()
            for code, count in rows.items()
        }
    )
    assert found == recorded
