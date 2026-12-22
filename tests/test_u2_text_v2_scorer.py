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


def bare(**fields):
    """A result with every required field recorded and no captures."""
    result = {
        "evidence_level": "measured",
        "failure_reasons": [],
        "driver_failure": None,
        "identities": {},
        "runtime": {},
        "session": {"captures": [], "stopped_early": None},
        "session_boundary_verification": {"pre": "unobserved", "post": "unobserved"},
        "termination": None,
    }
    return {**result, **fields}


def test_fail_takes_precedence_over_missing_evidence_only_when_the_evidence_verifies(tmp_path):
    empty = scorer.score(bare(), tmp_path)
    assert empty["status"] == scorer.UNRESOLVED and empty["fail"] == [] and empty["missing"]
    driver = scorer.score(bare(driver_failure="CheckpointError: overlap"), tmp_path)
    assert driver["status"] == scorer.FAIL and driver["missing"]
    boundary = {"pre": {"result": "failed: CheckpointError: changed"}, "post": "unobserved"}
    failed = scorer.score(bare(session_boundary_verification=boundary), tmp_path)
    assert failed["status"] == scorer.FAIL
    integrity = ("manifest integrity mismatch: result.json",)
    altered = scorer.score(bare(driver_failure="x"), tmp_path, integrity_problems=integrity)
    assert altered["status"] == scorer.UNRESOLVED and altered["fail"]
    assert altered["fail_findings_on_unverified_evidence"] is True
    synthetic = scorer.score(bare(driver_failure="x", runtime={"device_type": "cpu"}), tmp_path)
    assert synthetic["status"] == scorer.SYNTHETIC
    assert synthetic["synthetic_outcome"] == scorer.FAIL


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
