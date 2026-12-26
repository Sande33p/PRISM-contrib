"""U2 v2 first-step scorer as a pure function: thresholds, gates and verdict precedence.

No generator, model or accelerator is used. The archived-calibration regression runs
only when U2_PHASE_B_RESULT names the private archived Phase B result.json; that file
is read in place and never copied into the repository.
"""

import ast
import hashlib
import json
import math
import os
from pathlib import Path

import pytest
import torch
from src.backends import u2_text_runtime
from tools.parity import u2_text as v1
from tools.parity import u2_text_v2_score as scorer

FIXTURE = Path(__file__).parent / "fixtures/u2_aurora_text_parity_v1.json"
PHASE_B_SHA256 = "407dcd5012f37c9f5d81781c783bf67a4080d83b9c509cfe80af9354d14ff301"
GATED = ("H", "G:P0-O0", "G:P0-O1", "G:P1-O0", "G:P1-O1")


def t(*values):
    return torch.tensor([values], dtype=torch.float64)


def isolating(pair, s, magnitude):
    """FP64 values with S = s where only ``pair`` reaches ``magnitude`` (at column 1).

    Column 0 sets S = s. In column 1 the target pair differs by ``magnitude`` and every
    other pair by at most max(s, magnitude - s) or magnitude / 2, both below T.
    """
    values = {label: torch.zeros(1, 2, dtype=torch.float64) for label in scorer.LABELS}
    values["O1"][0, 0] = s
    if pair == "H":
        values["P0"][0, 1] = magnitude
        values["O0"][0, 1] = values["O1"][0, 1] = magnitude / 2
    else:
        p, o = pair.removeprefix("G:").split("-")
        values[p][0, 1] = magnitude
        values["P1" if p == "P0" else "P0"][0, 1] = s
        values["O1" if o == "O0" else "O0"][0, 1] = s
    return values


@pytest.mark.parametrize(
    ("case_id", "quantity", "s", "expected"),
    [
        ("short_final_block", "logits", 0.0, 0.04),
        ("short_final_block", "logits", 0.1, 0.2),
        ("short_final_block", "logits", 1.0, 1.5),
        ("empty_user", "logits", 0.25, 0.453125),
        ("empty_user", "confidence", 0.0, 0.004),
        ("empty_user", "confidence", 0.01, 0.02),
        ("short_final_block", "confidence", 0.05, 2 * 0.03577305730309277),
    ],
)
def test_threshold_takes_the_floor_proportional_or_cap_regime(case_id, quantity, s, expected):
    bound = scorer.CALIBRATION[case_id][quantity]
    assert scorer.threshold(s, scorer.FLOORS[quantity], bound) == expected


@pytest.mark.parametrize("pair", GATED)
@pytest.mark.parametrize("regime", ["floor", "S", "cap"])
@pytest.mark.parametrize("quantity", scorer.QUANTITIES)
@pytest.mark.parametrize("case_id", scorer.CASES)
def test_each_gated_pair_passes_at_exactly_T_and_fails_one_ulp_above(
    case_id, quantity, regime, pair
):
    floor, bound = scorer.FLOORS[quantity], scorer.CALIBRATION[case_id][quantity]
    s = {"floor": floor / 2, "S": 1.5 * floor, "cap": 1.5 * bound}[regime]
    limit = scorer.threshold(s, floor, bound)
    assert limit == {"floor": 2 * floor, "S": 2 * s, "cap": 2 * bound}[regime]
    at = scorer.gate(case_id, quantity, isolating(pair, s, limit))
    assert (at["S"], at["T"], at["limit_kind"], at["calibration_valid"]) == (s, limit, "T", True)
    assert at["pairs"][pair]["max_abs"] == limit and at["pairs"][pair]["location"] == [0, 1]
    assert at["violations"] == [] and at["missing"] == []
    above = scorer.gate(case_id, quantity, isolating(pair, s, math.nextafter(limit, math.inf)))
    assert [v["pair"] for v in above["violations"]] == [pair]
    assert above["violations"][0]["limit"] == limit


def test_S_itself_is_never_gated():
    record = scorer.gate("empty_user", "logits", {"O0": t(0.0), "O1": t(10.0)})
    assert record["S"] == 10.0 and record["violations"] == []
    assert record["calibration_valid"] is False


def test_without_S_only_the_2B_cap_applies():
    cap = 2 * scorer.CALIBRATION["short_final_block"]["logits"]

    def prism_at(m):
        return {"O0": t(0.0), "P0": t(m), "P1": t(m)}

    record = scorer.gate("short_final_block", "logits", prism_at(cap))
    assert (record["S"], record["T"], record["calibration_valid"]) == (None, None, None)
    assert record["limit_applied"] == cap and record["limit_kind"] == "cap 2B (S unavailable)"
    assert record["violations"] == []
    unavailable = ("S", "G:P0-O1", "G:P1-O1")
    assert record["missing"] == [f"logits pair {name} unavailable" for name in unavailable]
    above = scorer.gate("short_final_block", "logits", prism_at(math.nextafter(cap, math.inf)))
    assert [v["pair"] for v in above["violations"]] == ["G:P0-O0", "G:P1-O0"]
    assert {v["limit_kind"] for v in above["violations"]} == {"cap 2B (S unavailable)"}
    # Without S only the cap can prove a violation, so it rests on its own pair alone.
    assert [(v["proved_by"], v["rests_on"]) for v in above["violations"]] == [
        ("cap 2B", ["O0", "P0"]),
        ("cap 2B", ["O0", "P1"]),
    ]


def violation(record, pair):
    return {v["pair"]: v for v in record["violations"]}[pair]


@pytest.mark.parametrize("pair", GATED)
@pytest.mark.parametrize("quantity", scorer.QUANTITIES)
@pytest.mark.parametrize("case_id", scorer.CASES)
def test_a_violation_needing_T_rests_on_O0_and_O1_unless_the_cap_proves_it(case_id, quantity, pair):
    floor, bound = scorer.FLOORS[quantity], scorer.CALIBRATION[case_id][quantity]
    cap = 2 * bound
    between = ["P0", "P1"] if pair == "H" else pair.removeprefix("G:").split("-")
    own = sorted(between, key=scorer.LABELS.index)
    with_s = sorted({*between, "O0", "O1"}, key=scorer.LABELS.index)
    s = 1.5 * floor  # T = 2S, well below 2B
    limit = scorer.threshold(s, floor, bound)
    assert limit < cap
    # Above T but not 2B: it is a violation only because S, from O0 and O1, sets T.
    needs_t = violation(
        scorer.gate(case_id, quantity, isolating(pair, s, math.nextafter(limit, math.inf))), pair
    )
    assert (needs_t["proved_by"], needs_t["rests_on"]) == ("T from S", with_s)
    assert needs_t["between"] == between
    # Above 2B: a violation whatever S is (T = 2S or T = 2B), on the pair's own values.
    for s in (1.5 * floor, 1.5 * bound):
        magnitude = math.nextafter(cap, math.inf)
        by_cap = violation(scorer.gate(case_id, quantity, isolating(pair, s, magnitude)), pair)
        assert (by_cap["proved_by"], by_cap["rests_on"], by_cap["between"]) == (
            "cap 2B",
            own,
            between,
        ), s


def test_invalid_calibration_is_unresolved_unless_an_exceedance_is_observed():
    case_id, quantity, s = "empty_user", "logits", 0.75
    cap = 2 * scorer.CALIBRATION[case_id][quantity]
    midway = {"O0": t(0.0), "O1": t(s), "P0": t(s / 2), "P1": t(s / 2)}
    record = scorer.gate(case_id, quantity, midway)
    assert record["calibration_valid"] is False
    assert record["T"] == record["limit_applied"] == cap  # the cap never rises with S
    assert record["violations"] == []
    assert record["missing"] == [f"logits calibration invalid: S={s!r} > 2B={cap!r}"]
    record = scorer.gate(case_id, quantity, {**midway, "P0": t(0.0), "P1": t(0.0)})
    assert [v["pair"] for v in record["violations"]] == ["G:P0-O1", "G:P1-O1"]


def test_differences_are_taken_in_fp64_from_bf16_values_with_first_location():
    a = torch.zeros(2, 3, dtype=torch.bfloat16)
    b = a.clone()
    b[1, 0] = -0.1
    b[0, 2] = 0.1
    record = scorer.max_abs(a, b)
    assert record["max_abs"] == float(torch.tensor(0.1, dtype=torch.bfloat16)) == 0.10009765625
    assert record["location"] == [0, 2] and record["scalar_count"] == 6


CANDIDATE_FILE = "empty_user-O0-0-candidate-confidence.bin"


def boundary_findings(recorded, quota=2):
    """check_boundary on candidates 0.9, 0.5, 0.25, 0.1: (failures with files, missing).

    At quota 2 the boundary is kth 0.5, next 0.25, gap 0.25; at quota 0 or 4 there is none.
    """
    f = scorer.Findings()
    candidate = torch.tensor([0.9, 0.5, 0.25, 0.1], dtype=torch.float64)
    call = {"near_tie_margins": {"selection_boundary": recorded}}
    scorer.check_boundary("empty_user-O0", call, candidate, torch.arange(4), 0, quota, f)
    return [(message, sorted(files)) for message, files in f.fail], f.missing


def test_a_selection_boundary_needs_finite_values_equal_to_the_verified_ones():
    exact = {"kth": 0.5, "next": 0.25, "gap": 0.25}
    assert boundary_findings(exact) == ([], [])
    # Null or absent values are missing evidence, never FAIL.
    assert boundary_findings(None) == ([], ["empty_user-O0: selection boundary not recorded"])
    for recorded, unrecorded in (
        (dict.fromkeys(exact), ["kth", "next", "gap"]),
        ({**exact, "next": None}, ["next"]),
        ({"kth": 0.5, "next": None}, ["next", "gap"]),
    ):
        message = f"empty_user-O0: selection boundary values not recorded: {unrecorded}"
        assert boundary_findings(recorded) == ([], [message]), recorded
    # A value that is not a finite number is outside the protocol: FAIL on result.json.
    for value in ("0.5", True, math.nan, math.inf, [0.5], {"value": 0.5}):
        fail, missing = boundary_findings({**exact, "kth": value})
        message = "empty_user-O0: selection boundary values are not finite numbers: ['kth']"
        assert (fail, missing) == ([(message, ["result.json"])], []), value
    for recorded in ([0.5, 0.25, 0.25], "0.5", {**exact, "margin": 0.25}):
        fail, missing = boundary_findings(recorded)
        assert [m for m, _ in fail] == [
            f"empty_user-O0: recorded selection boundary is malformed: {recorded!r}"
        ]
    # A verified wrong number fails on the candidate file, beside any missing value.
    fail, missing = boundary_findings({"kth": None, "next": 0.3, "gap": 0.25})
    message = "empty_user-O0: recorded selection boundary differs from the candidate file"
    assert fail == [(f"{message}: ['next']", sorted(["result.json", CANDIDATE_FILE]))]
    assert missing == ["empty_user-O0: selection boundary values not recorded: ['kth']"]
    # No boundary at quota 0 or at every row: only an explicit null agrees.
    for quota in (0, 4):
        assert boundary_findings(None, quota) == ([], [])
        fail, _ = boundary_findings(exact, quota)
        assert fail == [(message, sorted(["result.json", CANDIDATE_FILE]))]


def bare(**fields):
    """A result with every field the driver writes recorded, and no captures."""
    result = {
        "protocol": dict(scorer.PROTOCOL),
        "evidence_level": "measured",
        "failure_reasons": [],
        "driver_failure": None,
        "identities": {},
        "runtime": {},
        "schedule": dict(scorer.SCHEDULE),
        "stage_times": [],
        "session": {"captures": [], "stopped_early": None},
        "session_boundary_verification": {"pre": "unobserved", "post": "unobserved"},
        "termination": None,
        "artifacts": [],
        "run_context": None,
        "allocation_observation": None,
    }
    assert set(result) == set(scorer.RESULT_FIELDS)
    return {**result, **fields}


def test_fail_takes_precedence_over_missing_evidence_only_when_the_evidence_verifies(tmp_path):
    empty = scorer.score(bare(), tmp_path)
    assert empty["status"] == scorer.UNRESOLVED and empty["fail"] == [] and empty["missing"]
    driver = scorer.score(bare(driver_failure="CheckpointError: overlap"), tmp_path)
    assert driver["status"] == scorer.FAIL and driver["missing"]
    assert driver["fail"] == ["driver identity/structure failure: CheckpointError: overlap"]
    boundary = {"pre": {"result": "failed: CheckpointError: changed"}, "post": "unobserved"}
    failed = scorer.score(bare(session_boundary_verification=boundary), tmp_path)
    assert failed["status"] == scorer.FAIL
    integrity = ["manifest integrity mismatch: result.json"]
    altered = scorer.score(bare(driver_failure="x"), tmp_path, integrity_problems=integrity)
    assert altered["status"] == scorer.UNRESOLVED and altered["fail"] == []
    assert altered["fail_findings_on_unverified_evidence"] == [
        "driver identity/structure failure: x"
    ]
    assert altered["integrity"] == integrity
    unrelated = ["unlisted file: pbs-job.log"]
    kept = scorer.score(bare(driver_failure="x"), tmp_path, integrity_problems=unrelated)
    assert kept["status"] == scorer.FAIL and kept["integrity"] == unrelated
    synthetic = scorer.score(bare(driver_failure="x", runtime={"device_type": "cpu"}), tmp_path)
    assert synthetic["status"] == scorer.SYNTHETIC
    assert synthetic["synthetic_outcome"] == scorer.FAIL
    assert synthetic["evidence_kind"] == "unadmitted runtime"


def test_a_failure_rests_only_on_the_files_it_names():
    logits = "short_final_block-O0-0-logits.bin"
    assert scorer.integrity_file(f"manifest integrity mismatch: {logits}") == logits
    assert scorer.integrity_file(f"manifest file unreadable: {logits}: OSError") == logits
    assert scorer.integrity_file("finalization receipt mismatch: result.json") == "result.json"
    assert scorer.integrity_file("unlisted file: pbs-job.log") == "pbs-job.log"
    # A manifest problem, or one of no known kind, puts every file in doubt.
    assert scorer.integrity_file(f"manifest integrity mismatch: {scorer.MANIFEST}") == "*"
    assert scorer.integrity_file("artifact manifest unreadable: OSError: x") == "*"
    fail = [
        ("on logits", frozenset({"result.json", logits})),
        ("on result", frozenset({"result.json"})),
    ]
    both = ["on logits", "on result"]
    assert scorer.split(fail, []) == (both, [])
    assert scorer.split(fail, ["unlisted file: pbs-job.log"]) == (both, [])
    altered = [f"manifest integrity mismatch: {logits}"]
    assert scorer.split(fail, altered) == (["on result"], ["on logits"])
    assert scorer.split(fail, ["finalization receipt mismatch: result.json"]) == ([], both)
    assert scorer.split(fail, ["artifact manifest unreadable: OSError: x"]) == ([], both)
    findings = scorer.Findings()
    assert scorer.verdict(findings) == (scorer.PASS_PENDING, [], [])
    findings.integrity.append("unlisted file: pbs-job.log")
    assert scorer.verdict(findings) == (scorer.UNRESOLVED, [], [])
    findings.failed("observed", logits)
    assert scorer.verdict(findings) == (scorer.FAIL, ["observed"], [])
    findings.integrity.extend(altered)
    assert scorer.verdict(findings) == (scorer.UNRESOLVED, [], ["observed"])


def test_each_failure_lists_the_files_it_rests_on(tmp_path):
    """Revision 4 (Copilot review of revision 3): fail_evidence beside the finding texts."""
    logits = "short_final_block-O0-0-logits.bin"
    fail = [
        ("on logits", frozenset({logits, "result.json"})),
        ("on result", frozenset({"result.json"})),
    ]
    assert scorer.fail_evidence(fail, []) == [
        {"finding": "on logits", "files": ["result.json", logits], "verified": True},
        {"finding": "on result", "files": ["result.json"], "verified": True},
    ]
    altered = [f"manifest integrity mismatch: {logits}"]
    assert [item["verified"] for item in scorer.fail_evidence(fail, altered)] == [False, True]
    doubt = ["artifact manifest unreadable: OSError: x"]
    assert [item["verified"] for item in scorer.fail_evidence(fail, doubt)] == [False, False]
    driver = scorer.score(bare(driver_failure="x"), tmp_path)
    finding = "driver identity/structure failure: x"
    assert driver["fail_evidence"] == [
        {"finding": finding, "files": ["result.json"], "verified": True}
    ]
    assert all(case["fail_evidence"] == [] for case in driver["cases"].values())
    integrity = ["finalization receipt mismatch: result.json"]
    held = scorer.score(bare(driver_failure="x"), tmp_path, integrity_problems=integrity)
    assert held["fail"] == [] and held["fail_evidence"] == [
        {"finding": finding, "files": ["result.json"], "verified": False}
    ]
    assert scorer.unscored("x")["fail_evidence"] == []


def evidence_entry(name, raw):
    return {
        "relative_path": name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_load_evidence_verifies_every_manifest_entry_and_names_strays(tmp_path):
    name, data = "short_final_block-O0-0-logits.bin", bytes(8)
    result = {"artifacts": [evidence_entry(name, data)]}
    raw = json.dumps(result).encode()
    (tmp_path / name).write_bytes(data)
    (tmp_path / "result.json").write_bytes(raw)
    manifest = {"schema_version": 1, "files": [evidence_entry(name, data)]}
    manifest["files"].append(evidence_entry("result.json", raw))
    (tmp_path / scorer.MANIFEST).write_text(json.dumps(manifest))
    (tmp_path / scorer.RECEIPT).write_text("{}")  # reserved, never a stray
    assert scorer.load_evidence(tmp_path) == (result, [], [])
    (tmp_path / "pbs-job.log").write_text("x")
    assert scorer.load_evidence(tmp_path) == (result, [], ["pbs-job.log"])
    (tmp_path / name).write_bytes(b"\x01" + data[1:])
    assert scorer.load_evidence(tmp_path)[1] == [f"manifest integrity mismatch: {name}"]
    (tmp_path / name).unlink()
    assert scorer.load_evidence(tmp_path)[1] == [
        f"manifest file unreadable: {name}: FileNotFoundError"
    ]
    (tmp_path / "result.json").write_bytes(json.dumps({"artifacts": []}).encode())
    manifest["files"][1] = evidence_entry("result.json", (tmp_path / "result.json").read_bytes())
    (tmp_path / scorer.MANIFEST).write_text(json.dumps(manifest))
    _, problems, _ = scorer.load_evidence(tmp_path)
    assert f"artifact list mismatch: {name}" in problems
    (tmp_path / scorer.MANIFEST).write_text("[]")
    loaded, problems, strays = scorer.load_evidence(tmp_path)
    assert loaded is None and strays == []
    assert problems[0].startswith("artifact manifest unreadable: TypeError")


def test_an_invalid_artifact_list_entry_is_an_integrity_problem_not_a_crash(tmp_path):
    """Revision 4: an entry that is not a record with a text name, once, is result.json's."""
    name, data = "short_final_block-O0-0-logits.bin", bytes(8)
    (tmp_path / name).write_bytes(data)
    entry = evidence_entry(name, data)
    invalid = "artifact list mismatch: result.json: invalid entry "
    for listed in (
        [entry, {**entry, "relative_path": ["x"]}],
        [entry, {**entry, "relative_path": {"x": 1}}],
        [entry, "x"],
        [entry, entry],
    ):
        result = {"artifacts": listed}
        raw = json.dumps(result).encode()
        (tmp_path / "result.json").write_bytes(raw)
        manifest = {"schema_version": 1, "files": [entry, evidence_entry("result.json", raw)]}
        (tmp_path / scorer.MANIFEST).write_text(json.dumps(manifest))
        loaded, problems, strays = scorer.load_evidence(tmp_path)
        assert loaded == result and strays == [] and len(problems) == 1, listed
        assert problems[0].startswith(invalid)
        assert scorer.integrity_file(problems[0]) == "result.json"
        held = scorer.score(bare(driver_failure="x"), tmp_path, integrity_problems=problems)
        assert held["status"] == scorer.UNRESOLVED and held["fail"] == []


DROP = object()


def recorded(start, scored, after=()):
    """result.json's finalization record, with finalize_start as its last stage mark."""
    return {
        "finalization": {"start_s": start, "scored_s": scored, "finalize_by_s": 3300},
        "stage_times": [
            {"stage": "admitted", "elapsed_s": 0.0},
            {"stage": "finalize_start", "elapsed_s": start},
            *after,
        ],
    }


def receipt_problems(root, result=None, **changes):
    """check_receipt on a confirmed receipt for result.json and the manifest, with changes.

    Unless one is given, result.json's record carries the receipt's own start and
    scoring times, so only the change under test can disagree.
    """
    for name in ("result.json", scorer.MANIFEST):
        (root / name).write_bytes(b"{}")
    digest = hashlib.sha256(b"{}").hexdigest()
    receipt = {
        "schema_version": 2,
        "result_sha256": digest,
        "manifest_sha256": digest,
        "finalize_start_s": 3000.0,
        "scored_s": 3000.5,
        "evidence_written_s": 3001.0,
        "finalize_by_s": 3300,
        "termination": None,
        "complete_within_deadline": True,
        "withdrawn": None,
        **changes,
    }
    receipt = {key: value for key, value in receipt.items() if value is not DROP}
    (root / scorer.RECEIPT).write_text(json.dumps(receipt))
    if result is None:
        result = recorded(receipt.get("finalize_start_s"), receipt.get("scored_s"))
    return scorer.check_receipt(root, result)


def test_the_receipt_shows_completion_in_time_and_without_a_signal(tmp_path):
    assert receipt_problems(tmp_path) == ([], [])
    exactly = receipt_problems(tmp_path, evidence_written_s=3300.0)
    assert exactly == ([], [])  # exactly the deadline
    late = ["finalization evidence written at 3300.5s, not by 3300s"]
    assert receipt_problems(tmp_path, evidence_written_s=3300.5) == ([], late)
    deadline = ["finalization receipt deadline 3400 is not finalize_by_s 3300s"]
    assert receipt_problems(tmp_path, finalize_by_s=3400) == ([], deadline)
    signalled = ["finalization receipt records termination 'SIGTERM'"]
    assert receipt_problems(tmp_path, termination="SIGTERM") == ([], signalled)
    reason = "termination SIGTERM recorded by the check after the receipt was written"
    withdrawn = [f"finalization receipt withdrawn: {reason!r}"]
    assert receipt_problems(tmp_path, withdrawn=reason) == ([], withdrawn)
    incomplete = ["finalization receipt does not show completion within the deadline"]
    assert receipt_problems(tmp_path, complete_within_deadline=False) == ([], incomplete)
    mismatch = ["finalization receipt mismatch: result.json"]
    assert receipt_problems(tmp_path, result_sha256="0" * 64) == (mismatch, [])
    # Only the schema-2 fields: a version or field set other than that is not a receipt.
    old = ["finalization receipt is not schema 2: version 1, absent or extra fields []"]
    assert receipt_problems(tmp_path, schema_version=1) == ([], old)
    fields = "finalization receipt is not schema 2: version 2, absent or extra fields "
    assert receipt_problems(tmp_path, completed_s=3001.0) == ([], [fields + "['completed_s']"])
    for key, also in (
        ("termination", ["finalization receipt does not record termination"]),
        ("complete_within_deadline", incomplete),
        ("withdrawn", []),
    ):
        expected = [f"{fields}[{key!r}]", *also]
        assert receipt_problems(tmp_path, **{key: DROP}) == ([], expected), key


def test_an_unrecorded_receipt_hash_is_incomplete_never_a_mismatch(tmp_path):
    """Revision 4: only a recorded hash that differs puts the file's bytes in doubt."""
    fields = "finalization receipt is not schema 2: version 2, absent or extra fields "
    for key in ("result_sha256", "manifest_sha256"):
        unrecorded = [f"finalization receipt does not record {key}"]
        assert receipt_problems(tmp_path, **{key: None}) == ([], unrecorded), key
        dropped = [*unrecorded, f"{fields}[{key!r}]"]
        assert receipt_problems(tmp_path, **{key: DROP}) == ([], dropped), key
    mismatch = [f"finalization receipt mismatch: {scorer.MANIFEST}"]
    assert receipt_problems(tmp_path, manifest_sha256="0" * 64) == (mismatch, [])
    # So a verified FAIL stands beside an incomplete receipt.
    root = tmp_path / "evidence"
    root.mkdir()
    failing_evidence(root)
    receipt = {"schema_version": 2, "result_sha256": None, "manifest_sha256": None}
    (root / scorer.RECEIPT).write_text(json.dumps(receipt))
    output = tmp_path / "report.json"
    assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 1
    report = json.loads(output.read_bytes())
    assert report["status"] == scorer.FAIL and report["integrity"] == []
    assert "finalization receipt does not record result_sha256" in report["missing"]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        # A time that is not seconds after the job start is not a completion record.
        (
            {"evidence_written_s": -1.0},
            "finalization receipt times are not seconds after the job start: "
            "['evidence_written_s']",
        ),
        (
            {"finalize_start_s": True, "scored_s": "3000.5"},
            "finalization receipt times are not seconds after the job start: "
            "['finalize_start_s', 'scored_s']",
        ),
        (
            {"evidence_written_s": math.inf},
            "finalization receipt times are not seconds after the job start: "
            "['evidence_written_s']",
        ),
        # Evidence written before finalization started, or before it was scored.
        (
            {"evidence_written_s": 2999.0},
            "finalization receipt chronology impossible: started 3000.0s, scored 3000.5s, "
            "evidence written 2999.0s",
        ),
        (
            {"scored_s": 2999.0},
            "finalization receipt chronology impossible: started 3000.0s, scored 2999.0s, "
            "evidence written 3001.0s",
        ),
    ],
)
def test_an_impossible_completion_record_is_unresolved(tmp_path, changes, problem):
    assert receipt_problems(tmp_path, **changes) == ([], [problem])


def test_the_receipt_times_are_those_result_json_records(tmp_path):
    differ = "finalization receipt times differ from result.json's record "
    scored = recorded(3000.0, 3000.25)
    assert receipt_problems(tmp_path, scored) == ([], [differ + repr(scored["finalization"])])
    assert receipt_problems(tmp_path, {}) == (
        [],
        [differ + "None", "finalization receipt start is not result.json's last stage mark"],
    )
    later = {"stage": "path_end", "elapsed_s": 3000.75}
    again = {"stage": "finalize_start", "elapsed_s": 3000.0}
    moved = {"stage": "finalize_start", "elapsed_s": 2999.5}
    stages = recorded(3000.0, 3000.5)["stage_times"]
    for marks in ([*stages, later], [*stages, again], [stages[0], moved]):
        result = {**recorded(3000.0, 3000.5), "stage_times": marks}
        last = ["finalization receipt start is not result.json's last stage mark"]
        assert receipt_problems(tmp_path, result) == ([], last), marks


def test_a_receipt_is_confirmed_only_once_the_marker_is_gone(tmp_path):
    marker = "finalization not confirmed: the in-progress marker remains"
    absent = "finalization receipt absent: finalization did not complete"
    assert receipt_problems(tmp_path) == ([], [])
    (tmp_path / scorer.FINALIZING).write_text("{}")
    assert receipt_problems(tmp_path) == ([], [marker])
    result = recorded(3000.0, 3000.5)
    (tmp_path / scorer.RECEIPT).write_text("[]")
    unreadable = [marker, "finalization receipt unreadable: TypeError"]
    assert scorer.check_receipt(tmp_path, result) == ([], unreadable)
    (tmp_path / scorer.RECEIPT).unlink()
    assert scorer.check_receipt(tmp_path, result) == ([], [marker, absent])
    (tmp_path / scorer.FINALIZING).unlink()
    assert scorer.check_receipt(tmp_path, result) == ([], [absent])


def failing_evidence(root):
    """A measured result.json with an observed driver failure, and its manifest."""
    raw = json.dumps(bare(driver_failure="CheckpointError: overlap")).encode()
    (root / "result.json").write_bytes(raw)
    manifest = {"schema_version": 1, "files": [evidence_entry("result.json", raw)]}
    (root / scorer.MANIFEST).write_text(json.dumps(manifest))


def test_a_report_that_is_not_delivered_is_an_error_never_a_failure(tmp_path, monkeypatch, capsys):
    root = tmp_path / "evidence"
    root.mkdir()
    failing_evidence(root)

    def scorer_cli(output):
        return scorer.main(["--evidence-dir", str(root), "--output", str(output)])

    output = tmp_path / "report.json"
    assert scorer_cli(output) == 1  # delivered, and FAIL
    delivered = output.read_bytes()
    assert json.loads(delivered)["status"] == scorer.FAIL
    assert json.loads(capsys.readouterr().out)["status"] == scorer.FAIL
    # An existing report is never replaced.
    assert scorer_cli(output) == 2 and output.read_bytes() == delivered
    error = capsys.readouterr().err
    assert error.startswith("scorer error: report not delivered: FileExistsError")

    def failing_fsync(descriptor):
        raise OSError("synthetic fsync failure")

    with monkeypatch.context() as patch:
        patch.setattr(scorer.os, "fsync", failing_fsync)
        failed = tmp_path / "failed.json"
        assert scorer_cli(failed) == 2 and not failed.exists()  # no partial report
    error = capsys.readouterr().err
    assert error == "scorer error: report not delivered: OSError: synthetic fsync failure\n"
    unplaced = tmp_path / "absent" / "report.json"
    assert scorer_cli(unplaced) == 2 and not unplaced.parent.exists()
    assert "report not delivered: FileNotFoundError" in capsys.readouterr().err


def test_a_report_is_delivered_only_once_its_directory_entry_is_synced(
    tmp_path, monkeypatch, capsys
):
    """Revision 4: the directory sync is part of delivery, inside its cleanup."""
    root = tmp_path / "evidence"
    root.mkdir()
    failing_evidence(root)
    synced = []
    real = scorer.sync_directory

    def recording(path):
        synced.append(path)
        real(path)

    def failing(path):
        raise OSError("synthetic directory sync failure")

    with monkeypatch.context() as patch:
        patch.setattr(scorer, "sync_directory", recording)
        output = tmp_path / "report.json"
        assert scorer.main(["--evidence-dir", str(root), "--output", str(output)]) == 1
    assert synced == [tmp_path] and json.loads(output.read_bytes())["status"] == scorer.FAIL
    with monkeypatch.context() as patch:
        patch.setattr(scorer, "sync_directory", failing)
        failed = tmp_path / "failed.json"
        assert scorer.main(["--evidence-dir", str(root), "--output", str(failed)]) == 2
    assert not failed.exists()  # no report left that was never durably delivered
    error = "scorer error: report not delivered: OSError: synthetic directory sync failure\n"
    assert capsys.readouterr().err == error


def test_an_unreadable_admission_record_is_unavailable_and_the_evidence_still_scored(
    tmp_path, capsys
):
    """Revision 4: the report is delivered; a verified FAIL stands and nothing can pass."""
    root = tmp_path / "evidence"
    root.mkdir()
    failing_evidence(root)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (8 * 1024 * 1024 + 1))
    (tmp_path / "directory").mkdir()
    for record, error in (
        (tmp_path / "absent.json", "FileNotFoundError"),
        (tmp_path / "directory", "IsADirectoryError"),
        (oversized, "ValueError"),
    ):
        output = tmp_path / f"{record.name}-report.json"
        argv = ["--evidence-dir", str(root), "--output", str(output)]
        assert scorer.main([*argv, "--admission-record", str(record)]) == 1, error
        report = json.loads(output.read_bytes())
        assert report["status"] == scorer.FAIL
        assert f"admission record unreadable: {error}" in report["missing"]
    capsys.readouterr()


def test_a_null_or_partial_run_context_copy_is_incomplete_never_a_match(tmp_path):
    """Revision 4: the copy is compared with its record field by field, null-aware."""
    record = {"authorized_job_id": "1.synthetic", "execution_allocation": {"nodes": 1}}
    raw = json.dumps(record).encode()

    def scored(**changes):
        values = {key: value for key, value in {**record, **changes}.items() if value is not DROP}
        context = {"sha256": hashlib.sha256(raw).hexdigest(), "source": "x", "values": values}
        return scorer.score(bare(run_context=context), tmp_path, admission=raw)

    exact = scored()
    assert not any(item.startswith("run_context") for item in exact["fail"] + exact["missing"])
    nodes = "execution_allocation.nodes"
    for changes, lacking in (
        ({"authorized_job_id": None}, ["authorized_job_id"]),
        ({"execution_allocation": DROP}, ["execution_allocation"]),
        ({"execution_allocation": {}}, [nodes]),
        ({"execution_allocation": {"nodes": None}}, [nodes]),
    ):
        report = scored(**changes)
        incomplete = f"run_context values incomplete: {lacking}"
        assert report["fail"] == [] and incomplete in report["missing"], changes
    for changes, differs in (
        ({"authorized_job_id": "2.other"}, ["authorized_job_id"]),
        ({"execution_allocation": {"nodes": 2}}, [nodes]),
        ({"execution_allocation": {"nodes": 1, "gpus": 6}}, ["execution_allocation.gpus"]),
        ({"unlisted": 1}, ["unlisted"]),
    ):
        differ = f"run_context values differ from the admission record they hash to: {differs}"
        assert scored(**changes)["fail"] == [differ], changes


def test_unmeasured_or_incomplete_results_are_never_a_pass_candidate(tmp_path):
    proposed = scorer.score(bare(evidence_level="proposed"), tmp_path)
    assert "evidence level is 'proposed', not measured" in proposed["missing"]
    result = bare()
    del result["termination"]
    absent = scorer.score(result, tmp_path)
    assert "result fields not recorded: ['termination']" in absent["missing"]
    assert scorer.PASS_PENDING.endswith("pending-independent-review")
    assert absent["acceptance"] == scorer.ACCEPTANCE_NOTE


def test_frozen_constants_match_the_fixture_runtime_and_v1_evaluator():
    raw = FIXTURE.read_bytes()
    fixture = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == v1.ACCEPTANCE_SHA256
    evaluator = Path(v1.__file__).read_bytes()
    assert hashlib.sha256(evaluator).hexdigest() == scorer.V1_EVALUATOR_SHA256
    assert list(scorer.REQUIRED_IDENTITY_FIELDS) == fixture["required_identity_fields"]
    assert list(scorer.REQUIRED_RUNTIME_FIELDS) == fixture["required_runtime_fields"]
    checkpoint = fixture["checkpoint"]
    assert scorer.CHECKPOINT == {
        "checkpoint_repository": checkpoint["repository"],
        "checkpoint_revision": checkpoint["revision"],
        "checkpoint_variant": checkpoint["variant"],
        "checkpoint_asset_manifest_sha256": checkpoint["operator_asset_manifest_sha256"],
    }
    assert scorer.MASK == u2_text_runtime.MASK
    cases = {case["id"]: case for case in fixture["cases"]}
    for case_id, settings in scorer.SETTINGS.items():
        frozen = cases[case_id]["settings"]
        assert {key: frozen[key] for key in settings} == settings
        assert (frozen["temperature"], frozen["cfg_scale"]) == (0.0, 0.0)
        n, steps = min(frozen["block_size"], frozen["max_new_tokens"]), frozen["steps_per_block"]
        # The runtime's step quota, n // steps + int(step < n % steps), at step 0.
        assert scorer.first_step_quota(case_id) == (n, n // steps + int(0 < n % steps))
    assert scorer.first_step_quota("short_final_block") == (4, 2)
    assert scorer.first_step_quota("empty_user") == (2, 1)


def test_every_required_field_is_checked_against_a_frozen_value_or_a_format():
    frozen, formats = set(scorer.FROZEN_IDENTITIES), set(scorer.IDENTITY_FORMATS)
    identities = {*scorer.REQUIRED_IDENTITY_FIELDS, *scorer.V2_IDENTITY_FIELDS}
    assert not frozen & formats and frozen | formats == identities
    checked_separately = {
        "attention_backend",
        "deterministic_settings",
        "seed_and_rng_state_hashes",
    }
    assert not checked_separately & set(scorer.RUNTIME_FORMATS)
    assert set(scorer.RUNTIME_FORMATS) | checked_separately == set(scorer.REQUIRED_RUNTIME_FIELDS)
    assert {*scorer.ADMITTED_IDENTITIES, *scorer.ADMITTED_RUNTIME} <= set(scorer.ADMISSION_FIELDS)
    assert set(scorer.ADMITTED_IDENTITIES) <= identities
    assert set(scorer.ADMITTED_RUNTIME) <= set(scorer.REQUIRED_RUNTIME_FIELDS)


def test_calibration_reproduces_from_the_archived_phase_b_result():
    location = os.environ.get("U2_PHASE_B_RESULT")
    if not location:
        pytest.skip("private archived Phase B result.json; set U2_PHASE_B_RESULT to run")
    raw = Path(location).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PHASE_B_SHA256
    archive = json.loads(raw)
    order = [case["id"] for case in archive["cases"]]
    marker = "oracle repeatability: "
    # One record per case in case order; each is a Python literal after the marker.
    records = [
        ast.literal_eval(reason.split(marker, 1)[1])
        for reason in archive["failure_reasons"]
        if reason.startswith(marker)
    ]
    assert len(records) == len(order)
    for case_id in scorer.CASES:
        index = order.index(case_id)
        first, second = (r["oracle"]["calls"][0] for r in archive["cases"][index]["repetitions"])
        pairs = zip(first["candidate_confidence"], second["candidate_confidence"], strict=True)
        confidence = max(abs(a - b) for a, b in pairs)
        call0 = {
            item["quantity"]: item["max_absolute_error"]
            for item in records[index]["numeric_summaries"]
            if item["call_index"] == 0
        }
        assert call0["candidate_confidence"] == confidence  # ties the record to this case
        assert scorer.CALIBRATION[case_id] == {
            "logits": call0["raw_logits"],
            "confidence": confidence,
        }
