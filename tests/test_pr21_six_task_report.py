"""Offline 18-cell and 54-cell tests of the PR #21 three-arm benchmark report.

Every expected value is hand-computed from the synthetic fixture below or
replayed independently: the bootstrap stream with ``random.Random``, the
intervals with ``numpy.quantile``, the pinned scorer segments with a separate
AST slicer, and the forecast and regression metrics with PR #21's own torch
code. Nothing here downloads data or loads a model.
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from src.benchmark import costs as C
from src.benchmark import olmo_reference as ref
from src.benchmark import plan as P
from src.benchmark import report as R
from src.benchmark import scoring as S

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
REGIME = "joint_6task_tulu3"
SPLIT = "test"
OLMO, U2, NEMO = "olmo_pr21_ar", "u2_native", "nemotron_diffusion_14b"
ARMS = (OLMO, U2, NEMO)
CANDIDATES = (U2, NEMO)
TASKS = ("alm_core", "alm_edit", "scits_qa", "scits_forecast", "kegg_qa", "dream_expr")
SEEDS = (42, 43, 44)
OLMO_REVISION = "d7cbab742d80589e714b1a2d7f838dcd21cbe143"
PR21_COMMIT = "392444b86a4df301836d880d1e9e1fc7797e6cd2"
PLAN_SCHEMA = "prism.pr21_benchmark_plan.v1"
SCORING_SCHEMA = "prism.pr21_scoring.v1"
JUDGE = "fixture-structure-judge-v1"
DRAWS = 200
BOOTSTRAP_SEED = 2027
EXACT = 1e-12
SITE_ROOTS = ("/" + "flare/", "/" + "lus/", "/" + "home/", "/" + "Users/")
WIDTH = {OLMO: 2048, U2: 2048, NEMO: 5120}

# Five optimizer steps of batch 1, accumulation 4 and 6 ranks: 20 microbatch
# draws of 6 examples each, 24 examples per update.
BUDGET = {
    "max_steps": 5,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "data_parallel_ranks": 6,
    "global_examples_per_update": 24,
    "microbatch_draws": 20,
    "examples_per_draw": 6,
}
TRACE = (
    "alm_core/describe",
    "alm_edit/edit",
    "scits_qa/qa",
    "scits_forecast/forecast",
    "kegg_qa/kegg",
    "dream_expr/expression",
    "text_lm/tulu3",
    "alm_core/describe",
    "alm_edit/edit",
    "scits_qa/qa",
    "scits_forecast/forecast",
    "kegg_qa/kegg",
    "alm_core/describe",
    "alm_edit/edit",
    "scits_qa/qa",
    "scits_forecast/forecast",
    "kegg_qa/kegg",
    "dream_expr/expression",
    "text_lm/tulu3",
    "alm_core/describe",
)
SOURCE_COUNTS = {
    "alm_core/describe": 4,
    "alm_edit/edit": 3,
    "scits_qa/qa": 3,
    "scits_forecast/forecast": 3,
    "kegg_qa/kegg": 3,
    "dream_expr/expression": 2,
    "text_lm/tulu3": 2,
}
TASK_COUNTS = {
    "alm_core": 4,
    "alm_edit": 3,
    "scits_qa": 3,
    "scits_forecast": 3,
    "kegg_qa": 3,
    "dream_expr": 2,
    "text_lm": 2,
}
EXPECTED_EXAMPLES = {
    "alm_core": 24,
    "alm_edit": 18,
    "scits_qa": 18,
    "scits_forecast": 18,
    "kegg_qa": 18,
    "dream_expr": 12,
    "text_lm": 12,
}

# Which of the four held-out examples each arm answers correctly, per seed.
CORRECT = {
    OLMO: {42: {1, 2}, 43: {1, 2}, 44: {1, 2}},
    U2: {42: {1, 2, 3}, 43: {1, 2, 3, 4}, 44: {1, 2}},
    NEMO: {42: {1}, 43: {1}, 44: {1}},
}
SCITS_REFERENCES = {
    1: {"answer": "increasing", "type": "discrete"},
    2: {"answer": "decreasing", "type": "discrete"},
    3: {"answer": "3.5 K", "type": "numeric", "value": 3.5, "abs_tol": 0.1, "unit": "K"},
    4: {"answer": "10 K", "type": "numeric", "value": 10.0, "abs_tol": 0.5, "unit": "K"},
}
SCITS_RIGHT = {1: "Increasing.", 2: "decreasing", 3: "3.52 K", 4: "about 10.4 K"}
SCITS_WRONG = {1: "flat", 2: "flat", 3: "99 K", 4: "99 K"}
KEGG_REFERENCES = {1: "Glycolysis", 2: "TCA cycle", 3: "glycolysis", 4: "Urea cycle."}
FORECAST_OFFSETS = {OLMO: (-1.0, 0.0, 1.0), U2: (0.0, 1.0, 2.0), NEMO: (-2.0, 0.0, 2.0)}
U2_DREAM = {1: 2.0, 2: 1.0, 3: 3.0, 4: 4.0}

LOCK_BASE = {
    "kind": "mlp2",
    "activation": "gelu",
    "hidden_mult": 1,
    "norm": "after",
    "scale": 0.0055,
}
LOCK = {
    "crystal": {**LOCK_BASE, "crystal_overrides": "pr21-default"},
    "dna": dict(LOCK_BASE),
    "timeseries": dict(LOCK_BASE),
}
REVISION = {OLMO: OLMO_REVISION, U2: "fixture-u2-revision", NEMO: "fixture-nemotron-revision"}
HOURS = {OLMO: 1.0, U2: 2.0, NEMO: 3.0}
DEVICE_GIB = {OLMO: 20.0, U2: 24.0, NEMO: 64.0}
LATENCY_SCALE = {OLMO: 1.0, U2: 2.0, NEMO: 4.0}
EVAL_HOURS = {OLMO: 0.01, U2: 0.02, NEMO: 0.04}
WALL_S = {OLMO: 2.0, U2: 4.0, NEMO: 8.0}
BUDGETS = (0.75, 2.0)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SPLIT_SHA = _sha("frozen split manifest")
NO_LEAKAGE = {"train|validation": 0, "train|test": 0, "validation|test": 0}
CACHE = {
    task: {f"{task}-{n}": _sha(f"{task} row {n}") for n in range(1, 5)}
    for task in ("kegg_qa", "dream_expr")
}
DECLARED = R.DeclaredInputs(SPLIT_SHA, CACHE, LOCK, olmo_revision=OLMO_REVISION)
RATE = C.Rate("USD", "node_hour", 2.5, "fixture rate card", "2026-12-01")


def _run(arm: str, seed: int) -> str:
    return f"{REGIME}__{arm}__seed{seed}"


def _cell(arm: str, seed: int, task: str) -> str:
    return f"{_run(arm, seed)}__{task}"


def _contrast(arm: str, seed: int, task: str) -> str:
    return f"{REGIME}__{arm}_vs_{OLMO}__seed{seed}__{task}"


def _draws(seed: int) -> list[str]:
    shift = (seed - 42) % len(TRACE)
    return list(TRACE[shift:] + TRACE[:shift])


def _trace_sha(draws) -> str:
    return _sha("\n".join(draws))


def _config_sha(arm: str, seed: int) -> str:
    return _sha(f"composed config {arm} {seed}")


def _manifest(seeds=(42,)) -> dict:
    traces = {
        str(seed): {
            "regime": REGIME,
            "seed": seed,
            "draws": len(TRACE),
            "sha256": _trace_sha(_draws(seed)),
            "digest_rule": P.TRACE_DIGEST_RULE,
            "source_counts": dict(SOURCE_COUNTS),
            "task_counts": dict(TASK_COUNTS),
            "examples_per_draw": BUDGET["examples_per_draw"],
            "expected_examples": dict(EXPECTED_EXAMPLES),
        }
        for seed in seeds
    }
    runs = [
        {
            "run_id": _run(arm, seed),
            "regime": REGIME,
            "arm": arm,
            "seed": seed,
            "role": "reference" if arm == OLMO else "candidate",
            "status": "PLANNED",
            "reasons": [],
            "tasks": list(TASKS),
            "composed_config_sha256": _config_sha(arm, seed),
            "trace_sha256": traces[str(seed)]["sha256"],
        }
        for arm in ARMS
        for seed in seeds
    ]
    cells = [
        {
            "cell_id": _cell(arm, seed, task),
            "run_id": _run(arm, seed),
            "regime": REGIME,
            "arm": arm,
            "seed": seed,
            "task": task,
        }
        for arm in ARMS
        for seed in seeds
        for task in TASKS
    ]
    contrasts = [
        {
            "contrast_id": _contrast(arm, seed, task),
            "regime": REGIME,
            "seed": seed,
            "task": task,
            "arm": arm,
            "candidate_cell": _cell(arm, seed, task),
            "reference_cell": _cell(OLMO, seed, task),
        }
        for arm in CANDIDATES
        for seed in seeds
        for task in TASKS
    ]
    return {
        "schema": PLAN_SCHEMA,
        "regime": REGIME,
        "seeds": list(seeds),
        "preliminary": len(seeds) < len(SEEDS),
        "member_tasks": list(TASKS),
        "budget": dict(BUDGET),
        "traces": traces,
        "runs": runs,
        "cells": cells,
        "contrasts": contrasts,
    }


def _reference(task: str, n: int):
    if task == "alm_core":
        return {"text": f"the phase p{n} is cubic", "fields": {"phase": f"p{n}"}}
    if task == "alm_edit":
        return {"edit": f"edit {n}"}
    if task == "scits_qa":
        return dict(SCITS_REFERENCES[n])
    if task == "scits_forecast":
        return {"target": [float(n), float(n + 1)]}
    if task == "kegg_qa":
        return KEGG_REFERENCES[n]
    return float(n)


def _items() -> dict:
    return {
        task: [
            S.ExpectedItem(
                task,
                SPLIT,
                f"{task}-{n}",
                f"{task}-g{(n + 1) // 2}",
                _reference(task, n),
                family=("substitution" if n <= 2 else "vacancy") if task == "alm_edit" else "all",
            )
            for n in range(1, 5)
        ]
        for task in TASKS
    }


def _output(task: str, arm: str, seed: int, n: int):
    right = n in CORRECT[arm][seed]
    if task == "alm_core":
        return _reference(task, n)["text"] if right else "zzz"
    if task == "alm_edit":
        return "edited structure"
    if task == "scits_qa":
        return (SCITS_RIGHT if right else SCITS_WRONG)[n]
    if task == "scits_forecast":
        low, mid, high = FORECAST_OFFSETS[arm]
        target = [float(n), float(n + 1)]
        return {
            "q10": [y + low for y in target],
            "q50": [y + mid for y in target],
            "q90": [y + high for y in target],
        }
    if task == "kegg_qa":
        if right:
            return f"<think>pathway reasoning</think> <answer>{KEGG_REFERENCES[n]}</answer>"
        return "<answer>none</answer>"
    return U2_DREAM[n] if arm == U2 else float(n)


def _predictions(arm: str, seed: int, task: str) -> list:
    records = []
    for n in range(1, 5):
        example = f"{task}-{n}"
        if arm == NEMO and n == 4:
            records.append(S.PredictionRecord(task, SPLIT, example, arm, seed, 0, "timeout"))
            continue
        right = n in CORRECT[arm][seed]
        edit = task == "alm_edit"
        records.append(
            S.PredictionRecord(
                task,
                SPLIT,
                example,
                arm,
                seed,
                0,
                "ok",
                output=_output(task, arm, seed, n),
                judge=JUDGE if edit else None,
                judgments=(
                    {"success": right, "valid": True, "composition_match": right} if edit else None
                ),
                output_tokens=12,
                truncated=False,
            )
        )
    return records


def _projectors(arm: str, seed: int) -> dict:
    width = WIDTH[arm]
    return {
        modality: {
            **settings,
            "out_width": width,
            "start_sha256": _sha(f"{modality} {width} {seed}"),
        }
        for modality, settings in LOCK.items()
    }


def _evidence(arm: str, seed: int, **changes) -> R.RunEvidence:
    base = R.RunEvidence(
        run_id=_run(arm, seed),
        arm=arm,
        seed=seed,
        regime=REGIME,
        evidence="real",
        composed_config_sha256=_config_sha(arm, seed),
        backbone_revision=REVISION[arm],
        split_sha256=SPLIT_SHA,
        leakage=dict(NO_LEAKAGE),
        cache_rows=copy.deepcopy(CACHE),
        projectors=_projectors(arm, seed),
        completed_steps=BUDGET["max_steps"],
        task_examples=dict(EXPECTED_EXAMPLES),
        source_counts=dict(SOURCE_COUNTS),
        trace_sha256=_trace_sha(_draws(seed)),
        resumed=False,
    )
    return dataclasses.replace(base, **changes) if changes else base


def _segment(arm: str, seed: int) -> C.AllocationSegment:
    return C.AllocationSegment(
        run_id=_run(arm, seed),
        job_id=f"job-{arm}-{seed}",
        allocation_id=f"alloc-{arm}-{seed}",
        segment_id=f"seg-{arm}-{seed}",
        start_s=1000.0,
        end_s=1000.0 + 3600.0 * HOURS[arm],
        nodes=1,
        devices_per_node=6,
        tiles_per_device=2,
        ranks=12,
        queue_delay_s=30.0,
    )


def _costs(arm: str, seed: int, **changes) -> R.RunCosts:
    hours = HOURS[arm]
    base = R.RunCosts(
        run_id=_run(arm, seed),
        ledger=C.build_run_ledger(_run(arm, seed), [_segment(arm, seed)]),
        scheduler_node_hours=hours,
        peak_memory={
            "device_allocated_gib": DEVICE_GIB[arm],
            "device_reserved_gib": DEVICE_GIB[arm] + 2.0,
            "host_gib": 100.0,
        },
        ooms=0,
        checkpoints={
            task: (
                C.CheckpointPoint(2, hours / 2, True, 0.4),
                C.CheckpointPoint(5, hours, True, 0.5),
            )
            for task in TASKS
        },
    )
    return dataclasses.replace(base, **changes) if changes else base


def _inference(arm: str, **changes) -> dict:
    args = {
        "attempted": 4,
        "successes": 3 if arm == NEMO else 4,
        "latencies": [value * LATENCY_SCALE[arm] for value in (0.1, 0.2, 0.3, 0.4)],
        "eval_node_hours": EVAL_HOURS[arm],
        "wall_s": WALL_S[arm],
    }
    args.update(changes)
    return C.inference_summary(**args)


def _inputs(seeds=(42,)) -> dict:
    return {
        "plan": _manifest(seeds),
        "declared": DECLARED,
        "items": _items(),
        "predictions": {
            _cell(arm, seed, task): _predictions(arm, seed, task)
            for arm in ARMS
            for seed in seeds
            for task in TASKS
        },
        "evidence": {_run(arm, seed): _evidence(arm, seed) for arm in ARMS for seed in seeds},
        "costs": {_run(arm, seed): _costs(arm, seed) for arm in ARMS for seed in seeds},
        "inference": {
            _cell(arm, seed, task): _inference(arm)
            for arm in ARMS
            for seed in seeds
            for task in TASKS
        },
        "budgets": BUDGETS,
        "rate": RATE,
    }


def _report(inputs: dict, draws: int = DRAWS) -> R.BenchmarkReport:
    return R.build_report(
        inputs["plan"],
        declared=inputs["declared"],
        split=SPLIT,
        items=inputs["items"],
        predictions=inputs["predictions"],
        evidence=inputs["evidence"],
        costs=inputs["costs"],
        inference=inputs["inference"],
        budgets=inputs["budgets"],
        rate=inputs["rate"],
        draws=draws,
        bootstrap_seed=BOOTSTRAP_SEED,
    )


def _stream(task: str, draws: int) -> list[tuple[int, int]]:
    """Replay the shared two-group bootstrap stream of one task independently."""
    text = f"{SCORING_SCHEMA}|{BOOTSTRAP_SEED}|{task}|{SPLIT}"
    rng = random.Random(int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"))
    out = []
    for _ in range(draws):
        picks = rng.choices(range(2), k=2)
        out.append((picks.count(0), picks.count(1)))
    return out


@pytest.fixture(scope="module")
def report18() -> R.BenchmarkReport:
    return _report(_inputs((42,)))


@pytest.fixture(scope="module")
def report54() -> R.BenchmarkReport:
    return _report(_inputs(SEEDS))


def test_fixture_premises_match_the_plan_the_pin_and_the_spec():
    assert P.SCIENTIFIC_TASKS == TASKS
    assert P.ARMS == ARMS
    assert P.SEEDS == SEEDS
    assert P.MAIN_REGIME == REGIME
    assert P.PLAN_SCHEMA == PLAN_SCHEMA
    assert S.SCORING_SCHEMA == SCORING_SCHEMA
    assert P.PR21_REFERENCE_COMMIT == PR21_COMMIT
    assert ref.OLMO_CHECKPOINT_PIN.revision == OLMO_REVISION
    assert dict(R.DESTINATION_WIDTHS) == WIDTH
    assert P.run_id(REGIME, U2, 42) == _run(U2, 42)
    assert P.cell_id(REGIME, U2, 42, "kegg_qa") == _cell(U2, 42, "kegg_qa")
    assert P.contrast_id(REGIME, U2, 42, "kegg_qa") == _contrast(U2, 42, "kegg_qa")
    assert P.trace_digest(TRACE) == _trace_sha(TRACE)
    assert sum(SOURCE_COUNTS.values()) == len(TRACE) == BUDGET["microbatch_draws"]
    assert sum(EXPECTED_EXAMPLES.values()) == (
        BUDGET["max_steps"] * BUDGET["global_examples_per_update"]
    )
    # Equal destination widths start from equal tensors; Nemotron's differ.
    assert (
        _projectors(OLMO, 42)["dna"]["start_sha256"] == _projectors(U2, 42)["dna"]["start_sha256"]
    )
    assert (
        _projectors(NEMO, 42)["dna"]["start_sha256"] != _projectors(OLMO, 42)["dna"]["start_sha256"]
    )


def test_clean_18_cell_report_passes_and_is_labeled_preliminary(report18):
    data = report18.data
    assert report18.status == {
        "integrity": "PASS",
        "quality": "PASS",
        "cost": "PASS",
        "overall": "PASS",
    }
    assert data["reasons"] == {"integrity": [], "quality": [], "cost": []}
    assert report18.strict_problems() == []
    R.check_strict(report18)
    assert data["coverage"]["planned_cells"] == 18
    assert data["coverage"]["scored_cells"] == 18
    assert data["coverage"]["passing_cells"] == 18
    assert data["coverage"]["complete"] is True
    assert data["coverage"]["missing_cells"] == []
    assert {
        task: item["examples"] for task, item in data["coverage"]["items"].items()
    } == dict.fromkeys(TASKS, 4)
    assert data["plan"]["preliminary"] is True
    assert data["plan"]["scope"] == "preliminary: 1 of the plan's 3 seeds"
    assert data["plan"]["cells_per_seed"] == 18
    assert data["evidence"] == {"kinds": ["real"], "fixture_runs": []}
    assert len(data["contrasts"]) == 12
    assert all(item["status"] == "PASS" for item in data["contrasts"].values())
    assert data["scoring"]["draws"] == DRAWS
    assert data["scoring"]["bootstrap_seed"] == BOOTSTRAP_SEED
    assert data["plots"]["rendered"] is False
    assert any(note.startswith("One training run per arm") for note in data["limitations"])
    spread = data["seed_spread"][f"kegg_qa|{U2}"]["metrics"]["accuracy"]
    assert spread["n_seeds"] == 1
    assert spread["sd"] is None
    assert spread["note"] == (
        "one training run per arm: intervals cover example sampling only, not seed variation"
    )
    assert json.loads(report18.json())["status"] == report18.status
    text = report18.markdown()
    assert "full coverage established" in text
    assert "## Primary results, seed 42 (18 cells)" in text


CELL_ORACLES = {
    "alm_core": {
        "rouge_l_f1": (0.5, 0.75, 0.25),
        "field_match": (0.5, 0.75, 0.25),
        "failure_rate": (0.0, 0.0, 0.25),
    },
    "alm_edit": {
        "success_macro": (0.5, 0.75, 0.25),
        "success_weighted": (0.5, 0.75, 0.25),
        "validity_rate": (1.0, 1.0, 0.75),
        "composition_agreement": (0.5, 0.75, 0.25),
        "failure_rate": (0.0, 0.0, 0.25),
    },
    "scits_qa": {
        "accuracy": (0.5, 0.75, 0.25),
        "exact_match_discrete": (1.0, 1.0, 0.5),
        "token_f1_discrete": (1.0, 1.0, 0.5),
        "tolerance_accuracy_numeric": (0.0, 0.5, 0.0),
        "numeric_mae": (92.25, 44.51, 95.5),
        "numeric_parse_failure_rate": (0.0, 0.0, 0.5),
        "failure_rate": (0.0, 0.0, 0.25),
    },
    "scits_forecast": {
        "pinball": (0.2 / 3, 0.7 / 3, 0.4 / 3),
        "median_mae": (0.0, 1.0, 0.0),
        "rmse": (0.0, 1.0, 0.0),
        "coverage_10_90": (1.0, 1.0, 1.0),
        "interval_width": (2.0, 2.0, 4.0),
        "failure_rate": (0.0, 0.0, 0.25),
    },
    "kegg_qa": {
        "accuracy": (0.5, 0.75, 0.25),
        "f1_macro": (5 / 9, 2 / 3, 2 / 9),
        "f1_weighted": (7 / 12, 0.75, 1 / 3),
        "precision_macro": (2 / 3, 2 / 3, 1 / 3),
        "recall_macro": (0.5, 2 / 3, 1 / 6),
        "token_f1": (0.5, 0.75, 0.25),
        "unparseable_rate": (0.0, 0.0, 0.25),
        "format_rate": (1.0, 1.0, 0.75),
        "forced_answer_rate": (0.0, 0.0, 0.0),
        "failure_rate": (0.0, 0.0, 0.25),
    },
    "dream_expr": {
        "pearson": (1.0, 0.8, 1.0),
        "mse": (0.0, 0.5, 0.0),
        "rmse": (0.0, math.sqrt(0.5), 0.0),
        "failure_rate": (0.0, 0.0, 0.25),
    },
}


@pytest.mark.parametrize("task", TASKS)
def test_seed42_cells_match_hand_computed_metrics(report18, task):
    oracle = CELL_ORACLES[task]
    assert set(oracle) == {spec.name for spec in S.task_scorer(task).metrics}
    for position, arm in enumerate(ARMS):
        score = report18.cells[_cell(arm, 42, task)]
        assert score.status == "PASS", score.reasons
        for name, values in oracle.items():
            assert score.metrics[name] == pytest.approx(values[position], rel=0, abs=EXACT), (
                arm,
                name,
            )


def test_failed_samples_stay_in_the_denominators(report18):
    score = report18.cells[_cell(NEMO, 42, "kegg_qa")]
    support = score.support
    assert (support["examples"], support["samples"], support["failed_samples"]) == (4, 4, 1)
    assert support["outcomes"] == {"ok": 3, "timeout": 1}
    # One right answer of four samples: 1/4, not 1/3 of the answered ones.
    assert score.metrics["accuracy"] == pytest.approx(0.25, rel=0, abs=EXACT)
    assert report18.cells[_cell(NEMO, 42, "scits_qa")].metrics["accuracy"] == pytest.approx(
        0.25, rel=0, abs=EXACT
    )


# Delta of each arm per two-group draw pattern (times group 1, times group 2).
U2_PROPORTION = {(2, 0): 0.0, (1, 1): 0.25, (0, 2): 0.5}
NEMO_PROPORTION = {(2, 0): -0.5, (1, 1): -0.25, (0, 2): 0.0}
U2_PEARSON = {(2, 0): -2.0, (1, 1): -0.2, (0, 2): 0.0}
U2_MSE = {(2, 0): 1.0, (1, 1): 0.5, (0, 2): 0.0}
NEMO_PEARSON = {(2, 0): 0.0, (1, 1): 0.0, (0, 2): None}
PROPORTION_CONTRASTS = (
    ("alm_core", "rouge_l_f1"),
    ("alm_edit", "success_macro"),
    ("scits_qa", "accuracy"),
    ("kegg_qa", "accuracy"),
)
REPLAYED = (
    *((task, metric, U2, U2_PROPORTION) for task, metric in PROPORTION_CONTRASTS),
    *((task, metric, NEMO, NEMO_PROPORTION) for task, metric in PROPORTION_CONTRASTS),
    ("dream_expr", "pearson", U2, U2_PEARSON),
    ("dream_expr", "mse", U2, U2_MSE),
    ("dream_expr", "pearson", NEMO, NEMO_PEARSON),
)


def _approx_pair(pair):
    return pytest.approx(pair, rel=0, abs=EXACT)


@pytest.mark.parametrize("task,metric", PROPORTION_CONTRASTS)
def test_proportion_contrasts_are_candidate_minus_olmo_with_paired_intervals(
    report18, task, metric
):
    u2 = report18.contrasts[_contrast(U2, 42, task)].metric(metric)
    assert u2.delta == pytest.approx(0.25, rel=0, abs=EXACT)
    assert u2.delta_pp == pytest.approx(25.0, rel=0, abs=1e-9)
    assert u2.ci == _approx_pair((0.0, 0.5))
    assert u2.ci_pp == pytest.approx((0.0, 50.0), rel=0, abs=1e-9)
    assert u2.favours == "inconclusive"
    nemo = report18.contrasts[_contrast(NEMO, 42, task)].metric(metric)
    assert nemo.delta == pytest.approx(-0.25, rel=0, abs=EXACT)
    assert nemo.ci == _approx_pair((-0.5, 0.0))
    assert nemo.favours == "inconclusive"
    for arm in CANDIDATES:
        contrast = report18.contrasts[_contrast(arm, 42, task)]
        assert contrast.status == "PASS"
        assert contrast.clusters == 2
        assert (contrast.draws, contrast.bootstrap_seed) == (DRAWS, BOOTSTRAP_SEED)


def test_continuous_contrasts_use_the_common_support_and_their_direction(report18):
    u2 = report18.contrasts[_contrast(U2, 42, "scits_forecast")]
    pinball = u2.metric("pinball")
    assert pinball.delta == pytest.approx(1 / 6, rel=0, abs=EXACT)
    assert pinball.ci == _approx_pair((1 / 6, 1 / 6))
    # Lower pinball is better, so a positive delta favours OLMo.
    assert pinball.favours == "reference"
    assert pinball.common_examples == 4
    nemo = report18.contrasts[_contrast(NEMO, 42, "scits_forecast")]
    assert nemo.metric("pinball").delta == pytest.approx(1 / 15, rel=0, abs=EXACT)
    assert nemo.metric("pinball").ci == _approx_pair((1 / 15, 1 / 15))
    assert nemo.metric("pinball").favours == "reference"
    assert nemo.metric("pinball").common_examples == 3
    expected = {"examples": 4, f"valid_{NEMO}": 3, f"valid_{OLMO}": 4, "valid_both": 3}
    assert dict(nemo.common_support) == expected
    dream_u2 = report18.contrasts[_contrast(U2, 42, "dream_expr")]
    assert dream_u2.metric("pearson").delta == pytest.approx(-0.2, rel=0, abs=EXACT)
    assert dream_u2.metric("pearson").ci == _approx_pair((-2.0, 0.0))
    assert dream_u2.metric("mse").delta == pytest.approx(0.5, rel=0, abs=EXACT)
    assert dream_u2.metric("mse").ci == _approx_pair((0.0, 1.0))
    dream_nemo = report18.contrasts[_contrast(NEMO, 42, "dream_expr")]
    assert dict(dream_nemo.common_support) == expected
    pearson = dream_nemo.metric("pearson")
    undefined = sum(pattern == (0, 2) for pattern in _stream("dream_expr", DRAWS))
    assert 0 < undefined < DRAWS
    assert pearson.delta == 0.0
    assert pearson.ci is None
    assert pearson.ci_reason == f"undefined in {undefined} of {DRAWS} draws"
    assert pearson.favours is None


@pytest.mark.parametrize("draws", (9, DRAWS))
@pytest.mark.parametrize("task,metric,arm,deltas", REPLAYED)
def test_intervals_replay_the_shared_stream_for_every_arm(
    report18, draws, task, metric, arm, deltas
):
    import numpy as np

    stream = _stream(task, draws)
    produced = list(
        S.bootstrap_multiplicities(2, draws, task=task, split=SPLIT, seed=BOOTSTRAP_SEED)
    )
    assert [tuple(counts) for counts in produced] == stream
    contrast = S.paired_contrast(
        report18.cells[_cell(arm, 42, task)],
        report18.cells[_cell(OLMO, 42, task)],
        draws=draws,
        seed=BOOTSTRAP_SEED,
    ).metric(metric)
    values = [deltas[pattern] for pattern in stream]
    if any(value is None for value in values):
        missing = sum(value is None for value in values)
        assert contrast.ci is None
        assert contrast.ci_reason == f"undefined in {missing} of {draws} draws"
        return
    expected = (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)))
    assert contrast.ci == _approx_pair(expected)
    if draws == DRAWS:
        assert report18.contrasts[_contrast(arm, 42, task)].metric(metric).ci == _approx_pair(
            expected
        )


def _same_source(function, segment: str) -> bool:
    import inspect
    import textwrap

    produced = textwrap.dedent(inspect.getsource(function)).rstrip("\n")
    pinned = textwrap.dedent(
        " " * 4 + segment if function.__qualname__ != function.__name__ else segment
    )
    return produced == pinned.rstrip("\n")


def test_pr21_torch_code_reproduces_the_forecast_and_regression_cells(report18):
    import torch
    from src.decoders.regression import regression_metrics
    from src.decoders.time_series import TimeSeriesDecoder

    segments = S.pinned_segments(REPO)
    # The functions called here are the pinned PR #21 segments, not lookalikes.
    assert _same_source(TimeSeriesDecoder.pinball_loss, segments["pinball_loss"])
    assert _same_source(regression_metrics, segments["regression_metrics"])
    head = types.SimpleNamespace(_q=torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
    for arm in ARMS:
        valid = [n for n in range(1, 5) if not (arm == NEMO and n == 4)]
        pred = torch.tensor(
            [
                [[[n + h + offset for offset in FORECAST_OFFSETS[arm]]] for h in range(2)]
                for n in valid
            ],
            dtype=torch.float64,
        )
        target = torch.tensor(
            [[[float(n + h)] for h in range(2)] for n in valid], dtype=torch.float64
        )
        loss = float(TimeSeriesDecoder.pinball_loss(head, pred, target))
        cell = report18.cells[_cell(arm, 42, "scits_forecast")]
        assert cell.metrics["pinball"] == pytest.approx(loss, rel=0, abs=EXACT), arm
        outputs = torch.tensor(
            [_output("dream_expr", arm, 42, n) for n in valid], dtype=torch.float64
        )
        truth = torch.tensor([float(n) for n in valid], dtype=torch.float64)
        produced = regression_metrics(outputs, truth)
        dream = report18.cells[_cell(arm, 42, "dream_expr")]
        assert dream.metrics["mse"] == pytest.approx(produced["mse"], rel=0, abs=EXACT), arm
        assert dream.metrics["pearson"] == pytest.approx(produced["pearson_r"], rel=0, abs=EXACT), (
            arm
        )
    assert produced["pearson_r"] == pytest.approx(1.0, rel=0, abs=EXACT)


def test_masked_forecast_cells_are_left_out_like_pr21(report18):
    import torch
    from src.decoders.time_series import TimeSeriesDecoder

    items = [
        S.ExpectedItem(
            "scits_forecast", SPLIT, "f-a", "g-a", {"target": [1.0, 2.0], "mask": [True, False]}
        ),
        S.ExpectedItem("scits_forecast", SPLIT, "f-b", "g-b", {"target": [3.0, 4.0]}),
    ]
    outputs = {
        "f-a": {"q10": [0.0, 5.0], "q50": [1.5, 5.0], "q90": [2.0, 9.0]},
        "f-b": {"q10": [2.0, 3.5], "q50": [3.0, 4.5], "q90": [4.5, 6.0]},
    }
    records = [
        S.PredictionRecord("scits_forecast", SPLIT, key, OLMO, 42, 0, "ok", output=value)
        for key, value in outputs.items()
    ]
    score = S.score_cell("scits_forecast", items, records, split=SPLIT, arm=OLMO, seed=42)
    assert score.status == "PASS", score.reasons
    # Three evaluated cells; the masked one (target 2, outside [5, 9]) is left out.
    assert score.metrics["pinball"] == pytest.approx(0.4 / 3, rel=0, abs=EXACT)
    assert score.metrics["median_mae"] == pytest.approx(1 / 3, rel=0, abs=EXACT)
    assert score.metrics["rmse"] == pytest.approx(math.sqrt(1 / 6), rel=0, abs=EXACT)
    assert score.metrics["coverage_10_90"] == pytest.approx(1.0, rel=0, abs=EXACT)
    assert score.metrics["interval_width"] == pytest.approx(7 / 3, rel=0, abs=EXACT)
    head = types.SimpleNamespace(_q=torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
    pred = torch.tensor(
        [[[[0.0, 1.5, 2.0]], [[5.0, 5.0, 9.0]]], [[[2.0, 3.0, 4.5]], [[3.5, 4.5, 6.0]]]],
        dtype=torch.float64,
    )
    target = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=torch.float64)
    mask = torch.tensor([[[True], [False]], [[True], [True]]])
    masked = float(TimeSeriesDecoder.pinball_loss(head, pred, target, mask))
    unmasked = float(TimeSeriesDecoder.pinball_loss(head, pred, target))
    assert score.metrics["pinball"] == pytest.approx(masked, rel=0, abs=EXACT)
    assert abs(unmasked - masked) > 0.1


def test_costs_ratios_and_matched_compute_of_the_18_cell_report(report18):
    costs = report18.data["costs"]
    for arm in ARMS:
        run = costs["runs"][_run(arm, 42)]
        assert run["status"] == "PASS", run["reasons"]
        hours = HOURS[arm]
        assert run["totals"]["node_hours"] == pytest.approx(hours, rel=0, abs=EXACT)
        assert run["totals"]["accelerator_hours"] == pytest.approx(6 * hours, rel=0, abs=EXACT)
        assert run["totals"]["tile_hours"] == pytest.approx(12 * hours, rel=0, abs=EXACT)
        assert run["totals"]["queue_delay_s"] == pytest.approx(30.0, rel=0, abs=EXACT)
        assert run["scheduler"] == {
            "status": "PASS",
            "reason": "measured node-hours match scheduler accounting",
            "node_hours": hours,
        }
    for arm, factor in ((U2, 2.0), (NEMO, 3.0)):
        ratio = costs["ratios"][_run(arm, 42)]
        assert ratio["reference_run"] == _run(OLMO, 42)
        for name in ("node_hours", "accelerator_hours"):
            assert ratio[name]["value"] == pytest.approx(factor, rel=0, abs=EXACT)
            assert (ratio[name]["status"], ratio[name]["reason"]) == ("defined", "candidate / OLMo")
    assert _run(OLMO, 42) not in costs["ratios"]
    olmo_cell = costs["inference"][_cell(OLMO, 42, "kegg_qa")]
    assert olmo_cell["p50_s"] == pytest.approx(0.2, rel=0, abs=EXACT)
    assert olmo_cell["p95_s"] == pytest.approx(0.4, rel=0, abs=EXACT)
    assert olmo_cell["examples_per_s"] == pytest.approx(2.0, rel=0, abs=EXACT)
    assert olmo_cell["cost_per_1000_attempted"] == pytest.approx(2.5, rel=0, abs=EXACT)
    for arm, (latency, throughput, cost) in ((U2, (2.0, 0.5, 2.0)), (NEMO, (4.0, 0.25, 4.0))):
        ratios = costs["inference_ratios"][_cell(arm, 42, "dream_expr")]
        expected = {"p50_s": latency, "p95_s": latency, "examples_per_s": throughput}
        expected["cost_per_1000_attempted"] = cost
        for name, value in expected.items():
            assert ratios[name]["value"] == pytest.approx(value, rel=0, abs=EXACT), (arm, name)
    assert costs["combined"]["node_hours"] == pytest.approx(6.0, rel=0, abs=EXACT)
    assert costs["money"]["amount"] == pytest.approx(15.0, rel=0, abs=EXACT)
    assert costs["money"]["status"] == "available"
    assert costs["money"]["reason"] == "measured node_hours times the documented rate"
    assert (costs["money"]["currency"], costs["money"]["source"]) == ("USD", "fixture rate card")
    assert costs["budgets"] == [0.75, 2.0]
    matched = {arm: costs["runs"][_run(arm, 42)]["matched_compute"] for arm in ARMS}
    assert matched[OLMO]["0.75"]["kegg_qa"] == {
        "reached": True,
        "step": 2,
        "node_hours": 0.5,
        "examples": 48,
        "quality": 0.4,
    }
    for arm in CANDIDATES:
        assert matched[arm]["0.75"]["kegg_qa"] == {
            "reached": False,
            "reason": "no evaluated checkpoint at or below the budget",
        }
    # A budget between two checkpoints takes the later one at or below it.
    assert matched[NEMO]["2.0"]["dream_expr"] == {
        "reached": True,
        "step": 2,
        "node_hours": 1.5,
        "examples": 48,
        "quality": 0.4,
    }
    for arm in (OLMO, U2):
        assert matched[arm]["2.0"]["dream_expr"]["step"] == 5
        assert matched[arm]["2.0"]["dream_expr"]["examples"] == 120
    pareto = costs["pareto"]
    for task in ("alm_core", "alm_edit", "scits_qa", "kegg_qa"):
        assert pareto[f"42|{task}"]["front"] == [OLMO, U2], task
    assert pareto["42|scits_forecast"]["direction"] == "lower"
    assert pareto["42|scits_forecast"]["front"] == [OLMO]
    assert pareto["42|dream_expr"]["front"] == [OLMO]
    assert [point["arm"] for point in pareto["42|kegg_qa"]["points"]] == list(ARMS)
    assert costs["ratio_direction"] == "candidate / OLMo; a throughput ratio above one is a speedup"


def test_markdown_rows_show_units_arrows_deltas_and_costs(report18):
    text = report18.markdown()
    rows = set(text.splitlines())
    assert (
        "| kegg_qa | accuracy ↑ | 50.0% | 75.0% | 25.0% | +25.0 pp [+0.0, +50.0] "
        "| -25.0 pp [-50.0, +0.0] | PASS/PASS/PASS |"
    ) in rows
    assert (
        "| scits_forecast | pinball ↓ | 0.06667 | 0.2333 | 0.1333 | +0.1667 [+0.1667, +0.1667] "
        "| +0.06667 [+0.06667, +0.06667] | PASS/PASS/PASS |"
    ) in rows
    assert f"| {_run(OLMO, 42)} | 1 | 6 | 12 | PASS | 20 | - | PASS |" in rows
    assert f"| {_run(U2, 42)} | 2 | 12 | 24 | PASS | 24 | 2 | PASS |" in rows
    assert f"| {_cell(U2, 42, 'kegg_qa')} | 0.4 | 0.8 | 1 | 5 | 2 | 0.5 | PASS |" in rows
    assert (
        "Money: available (measured node_hours times the documented rate). Ratios are "
        "candidate / OLMo; a throughput ratio above one is a speedup."
    ) in rows
    assert "| kegg_qa | U2 | 1 | +0.25 | - | +0.25 | +0.25 |" in rows


def test_54_cell_form_reports_every_seed_and_the_seed_spread(report54):
    data = report54.data
    assert report54.status["overall"] == "PASS", data["reasons"]
    R.check_strict(report54)
    coverage = data["coverage"]
    assert (coverage["planned_cells"], coverage["scored_cells"], coverage["passing_cells"]) == (
        54,
        54,
        54,
    )
    assert coverage["complete"] is True
    assert data["plan"]["preliminary"] is False
    assert data["plan"]["scope"] == "all 3 planned seeds"
    assert data["plan"]["cells_per_seed"] == 18
    assert len(data["contrasts"]) == 36
    assert len(data["primary"]) == 18
    assert not any(note.startswith("One training run per arm") for note in data["limitations"])
    u2 = data["seed_spread"][f"kegg_qa|{U2}"]["metrics"]["accuracy"]
    assert u2["n_seeds"] == 3
    assert u2["deltas"] == pytest.approx({"42": 0.25, "43": 0.5, "44": 0.0}, rel=0, abs=EXACT)
    assert u2["mean"] == pytest.approx(0.25, rel=0, abs=EXACT)
    assert u2["sd"] == pytest.approx(0.25, rel=0, abs=EXACT)
    assert (u2["min"], u2["max"]) == pytest.approx((0.0, 0.5), rel=0, abs=EXACT)
    nemo = data["seed_spread"][f"kegg_qa|{NEMO}"]["metrics"]["accuracy"]
    assert nemo["mean"] == pytest.approx(-0.25, rel=0, abs=EXACT)
    assert nemo["sd"] == pytest.approx(0.0, rel=0, abs=EXACT)
    same = report54.contrasts[_contrast(U2, 44, "kegg_qa")].metric("accuracy")
    assert same.delta == 0.0
    assert same.ci == _approx_pair((0.0, 0.0))
    # Every training seed reuses the same example-level draws.
    seed43 = report54.contrasts[_contrast(U2, 43, "kegg_qa")].metric("accuracy")
    assert seed43.delta == pytest.approx(0.5, rel=0, abs=EXACT)
    assert seed43.ci == _approx_pair((0.0, 1.0))
    text = report54.markdown()
    for seed in SEEDS:
        assert f"## Primary results, seed {seed} (18 cells)" in text
    assert "| kegg_qa | U2 | 3 | +0.25 | +0.25 | +0 | +0.5 |" in set(text.splitlines())


def _swapped_cache() -> dict:
    rows = copy.deepcopy(CACHE)
    rows["kegg_qa"]["kegg_qa-1"] = CACHE["kegg_qa"]["kegg_qa-2"]
    rows["kegg_qa"]["kegg_qa-2"] = CACHE["kegg_qa"]["kegg_qa-1"]
    return rows


def _changed_cache() -> dict:
    rows = copy.deepcopy(CACHE)
    rows["dream_expr"]["dream_expr-3"] = _sha("tampered row")
    return rows


def _projector_change(arm: str, modality: str, **settings) -> dict:
    out = _projectors(arm, 42)
    out[modality] = {**out[modality], **settings}
    return out


def _exposure(draws) -> dict:
    counts = collections.Counter(draws)
    return {
        "source_counts": dict(counts),
        "task_examples": {
            source.split("/")[0]: count * BUDGET["examples_per_draw"]
            for source, count in counts.items()
        },
        "trace_sha256": _trace_sha(draws),
    }


SWAPPED_DRAWS = [TRACE[1], TRACE[0], *TRACE[2:]]
SKIPPED_DRAWS = ["alm_core/describe" if draw == "text_lm/tulu3" else draw for draw in TRACE]
INTEGRITY_FAILS = (
    (
        "wrong_olmo_revision",
        OLMO,
        {"backbone_revision": "0" * 40},
        (f"wrong OLMo revision {'0' * 40}, pinned {OLMO_REVISION}",),
    ),
    (
        "changed_splits",
        U2,
        {"split_sha256": _sha("another split manifest")},
        ("changed splits: the split manifest differs from the declared one",),
    ),
    (
        "cross_split_leakage",
        NEMO,
        {"leakage": {**NO_LEAKAGE, "train|test": 3}},
        ("cross-split leakage: train|test shares 3 examples",),
    ),
    (
        "one_swapped_cache_row_pair",
        U2,
        {"cache_rows": _swapped_cache()},
        (
            "cache rows of kegg_qa differ from the declared cache: swapped rows "
            "kegg_qa-1, kegg_qa-2",
        ),
    ),
    (
        "changed_cache_row",
        OLMO,
        {"cache_rows": _changed_cache()},
        ("cache rows of dream_expr differ from the declared cache: changed rows dream_expr-3",),
    ),
    (
        "projector_setting_drift",
        NEMO,
        {"projectors": _projector_change(NEMO, "dna", scale=0.01)},
        ("projector drift: dna differs from the lock in ['scale']",),
    ),
    (
        "projector_width_drift",
        U2,
        {"projectors": _projector_change(U2, "timeseries", out_width=5120)},
        ("projector drift: timeseries projects to 5120, u2_native needs 2048",),
    ),
    (
        "projector_start_missing",
        NEMO,
        {"projectors": _projector_change(NEMO, "crystal", start_sha256=None)},
        ("projector drift: crystal has no starting-tensor hash",),
    ),
    (
        "unequal_steps",
        U2,
        {"completed_steps": 4},
        ("unequal exposure: completed 4 of 5 steps",),
    ),
    (
        "unequal_task_examples",
        NEMO,
        {"task_examples": {**EXPECTED_EXAMPLES, "alm_core": 23}},
        ("unequal exposure: alm_core supplied 23 examples, the plan 24",),
    ),
    (
        "resume_order_drift",
        U2,
        {"trace_sha256": _trace_sha(SWAPPED_DRAWS), "resumed": True},
        ("resume-order drift: the same draws in another order than the planned trace",),
    ),
    (
        "draw_order_drift",
        OLMO,
        {"trace_sha256": _trace_sha(SWAPPED_DRAWS)},
        ("draw-order drift: the same draws in another order than the planned trace",),
    ),
    (
        "skipped_replay_source",
        NEMO,
        _exposure(SKIPPED_DRAWS),
        (
            "unequal exposure: alm_core supplied 36 examples, the plan 24",
            "unequal exposure: text_lm supplied 0 examples, the plan 12",
            "source alm_core/describe drew 6 times, the plan 4",
            "skipped replay source text_lm/tulu3: 0 of 2 planned draws",
            "the drawn trace differs from the planned trace",
        ),
    ),
    (
        "unmatched_config",
        U2,
        {"composed_config_sha256": _sha("edited config")},
        ("unmatched configuration: the composed config differs from the plan",),
    ),
    (
        "evidence_of_another_run",
        U2,
        {"run_id": _run(U2, 43), "seed": 43},
        (f"the evidence names {(_run(U2, 43), U2, 43, REGIME)}, not this run",),
    ),
)


def _cells_of(arm: str, seed: int = 42) -> list[str]:
    return [_cell(arm, seed, task) for task in TASKS]


@pytest.mark.parametrize(
    "arm,changes,reasons",
    [case[1:] for case in INTEGRITY_FAILS],
    ids=[c[0] for c in INTEGRITY_FAILS],
)
def test_offline_report_rejects_tampered_run_evidence(arm, changes, reasons):
    inputs = _inputs()
    inputs["evidence"][_run(arm, 42)] = dataclasses.replace(_evidence(arm, 42), **changes)
    report = _report(inputs, draws=20)
    run = _run(arm, 42)
    assert report.runs[run].status == "FAIL"
    assert report.runs[run].reasons == reasons
    assert [f"{run}: {why}" for why in reasons] == report.data["reasons"]["integrity"]
    for other in ARMS:
        if other != arm:
            assert report.runs[_run(other, 42)].status == "PASS"
    for key, cell in report.data["cells"].items():
        if key in _cells_of(arm):
            assert cell["status"] == "FAIL"
            assert "the run failed its integrity checks" in cell["reasons"]
        else:
            assert cell["status"] == "PASS", key
    for task in TASKS:
        for candidate in CANDIDATES:
            item = report.data["contrasts"][_contrast(candidate, 42, task)]
            involved = arm in (OLMO, candidate)
            assert item["status"] == ("FAIL" if involved else "PASS")
            if involved:
                assert f"cell {_cell(arm, 42, task)} failed" in item["reasons"]
    assert report.status == {
        "integrity": "FAIL",
        "quality": "FAIL",
        "cost": "PASS",
        "overall": "FAIL",
    }
    assert report.data["coverage"]["complete"] is False
    assert report.data["coverage"]["passing_cells"] == 12
    assert "full coverage NOT established" in report.markdown()
    with pytest.raises(
        R.ReportError, match="strict reporting refused the report: integrity is FAIL"
    ):
        R.check_strict(report)


def test_equal_width_arms_must_start_from_the_same_projector_tensors():
    inputs = _inputs()
    projectors = _projector_change(U2, "crystal", start_sha256=_sha("a fresh crystal tensor"))
    inputs["evidence"][_run(U2, 42)] = _evidence(U2, 42, projectors=projectors)
    report = _report(inputs, draws=20)
    reason = f"projector drift: crystal starts from different tensors in {[OLMO, U2]} at width 2048"
    for arm in (OLMO, U2):
        assert report.runs[_run(arm, 42)].status == "FAIL"
        assert report.runs[_run(arm, 42)].reasons == (reason,)
    # Nemotron's 5,120-wide projectors start fresh by design.
    assert report.runs[_run(NEMO, 42)].status == "PASS"
    assert report.status["integrity"] == "FAIL"


INTEGRITY_BLOCKS = (
    ("leakage_unmeasured", NEMO, {"leakage": None}, "cross-split overlap was not measured"),
    ("trace_unrecorded", U2, {"trace_sha256": None}, "the drawn trace digest was not recorded"),
    (
        "olmo_revision_unrecorded",
        OLMO,
        {"backbone_revision": None},
        "the loaded OLMo revision was not recorded",
    ),
    ("projectors_unrecorded", U2, {"projectors": None}, "the projector settings were not recorded"),
    (
        "cache_task_unrecorded",
        NEMO,
        {"cache_rows": {"kegg_qa": dict(CACHE["kegg_qa"])}},
        "the cache rows of dream_expr were not recorded",
    ),
    ("steps_unrecorded", OLMO, {"completed_steps": None}, "completed steps were not recorded"),
    ("draw_counts_unrecorded", U2, {"source_counts": None}, "source draw counts were not recorded"),
    (
        "config_unrecorded",
        NEMO,
        {"composed_config_sha256": None},
        "the composed configuration digest was not recorded",
    ),
)


@pytest.mark.parametrize(
    "arm,changes,reason",
    [case[1:] for case in INTEGRITY_BLOCKS],
    ids=[c[0] for c in INTEGRITY_BLOCKS],
)
def test_unrecorded_evidence_blocks_the_run_and_its_cells(arm, changes, reason):
    inputs = _inputs()
    inputs["evidence"][_run(arm, 42)] = dataclasses.replace(_evidence(arm, 42), **changes)
    report = _report(inputs, draws=20)
    run = _run(arm, 42)
    assert report.runs[run].status == "BLOCKED"
    assert report.runs[run].reasons == (reason,)
    assert report.data["reasons"]["integrity"] == [f"{run}: {reason}"]
    for key in _cells_of(arm):
        assert report.data["cells"][key]["status"] == "BLOCKED"
        assert report.data["cells"][key]["reasons"] == ["the run's integrity is not established"]
    assert report.status["integrity"] == "BLOCKED"
    assert report.status["quality"] == "BLOCKED"
    assert report.status["overall"] == "BLOCKED"
    assert report.data["coverage"]["complete"] is False
    with pytest.raises(R.ReportError, match="integrity is BLOCKED"):
        R.check_strict(report)


def test_missing_run_evidence_blocks_and_strict_mode_refuses():
    inputs = _inputs()
    del inputs["evidence"][_run(U2, 42)]
    report = _report(inputs, draws=20)
    assert report.runs[_run(U2, 42)].reasons == ("no run evidence was recorded",)
    assert report.status["integrity"] == "BLOCKED"
    problems = report.strict_problems()
    assert problems[0] == f"integrity is BLOCKED: {_run(U2, 42)}: no run evidence was recorded"
    assert problems[1].startswith(f"quality is BLOCKED: {_cell(U2, 42, 'alm_core')}: ")


def _quality(inputs: dict) -> R.BenchmarkReport:
    report = _report(inputs, draws=20)
    assert report.status["integrity"] == "PASS", report.data["reasons"]["integrity"]
    assert report.status["cost"] == "PASS", report.data["reasons"]["cost"]
    return report


def test_duplicate_predictions_fail_the_cell_and_its_contrast():
    inputs = _inputs()
    key = _cell(U2, 42, "kegg_qa")
    inputs["predictions"][key] = [*inputs["predictions"][key], inputs["predictions"][key][0]]
    report = _quality(inputs)
    assert report.data["cells"][key]["status"] == "FAIL"
    assert report.data["cells"][key]["reasons"] == ["1 duplicate prediction keys"]
    contrast = report.data["contrasts"][_contrast(U2, 42, "kegg_qa")]
    assert contrast["status"] == "FAIL"
    assert contrast["contrast"]["metrics"] == []
    assert f"{U2}: 1 duplicate prediction keys" in contrast["reasons"]
    assert f"cell {key} failed" in contrast["reasons"]
    assert report.status["quality"] == "FAIL"
    assert report.data["coverage"]["passing_cells"] == 17


def test_a_missing_task_blocks_its_cell_and_is_never_dropped():
    inputs = _inputs()
    key = _cell(NEMO, 42, "dream_expr")
    del inputs["predictions"][key]
    report = _quality(inputs)
    assert report.cells[key] is None
    assert report.data["cells"][key] == {
        "status": "BLOCKED",
        "reasons": ["no prediction records (missing task)"],
        "score": None,
    }
    contrast = report.data["contrasts"][_contrast(NEMO, 42, "dream_expr")]
    assert contrast == {
        "status": "BLOCKED",
        "reasons": ["a paired cell has no score"],
        "contrast": None,
    }
    coverage = report.data["coverage"]
    assert (coverage["planned_cells"], coverage["scored_cells"], coverage["passing_cells"]) == (
        18,
        17,
        17,
    )
    assert coverage["missing_cells"] == [key]
    assert coverage["complete"] is False
    assert report.status["quality"] == "BLOCKED"
    lines = report.markdown().splitlines()
    assert (
        "- Coverage: 17 of 18 planned cells scored, 17 PASS; full coverage NOT established."
        in lines
    )
    row = next(line for line in lines if line.startswith("| dream_expr | pearson ↑ |"))
    assert row.startswith("| dream_expr | pearson ↑ | 1 | 0.8 | BLOCKED | ")
    assert row.endswith(" | BLOCKED | PASS/PASS/BLOCKED |")


def test_one_missing_row_blocks_the_cell_instead_of_shrinking_its_denominator():
    inputs = _inputs()
    key = _cell(OLMO, 42, "scits_qa")
    inputs["predictions"][key] = [
        record for record in inputs["predictions"][key] if record.example_id != "scits_qa-3"
    ]
    report = _quality(inputs)
    cell = report.cells[key]
    assert cell.status == "BLOCKED"
    assert cell.metrics == {}
    assert report.data["cells"][key]["reasons"] == ["1 of 4 expected predictions are missing"]
    for arm in CANDIDATES:
        contrast = report.data["contrasts"][_contrast(arm, 42, "scits_qa")]
        assert contrast["status"] == "BLOCKED"
        assert f"{OLMO}: 1 of 4 expected predictions are missing" in contrast["reasons"]
        assert f"cell {key} is blocked" in contrast["reasons"]
    coverage = report.data["coverage"]
    assert (coverage["scored_cells"], coverage["passing_cells"], coverage["complete"]) == (
        18,
        17,
        False,
    )
    assert report.status["quality"] == "BLOCKED"


def test_missing_expected_examples_block_every_cell_of_the_task():
    inputs = _inputs()
    del inputs["items"]["alm_edit"]
    report = _quality(inputs)
    for arm in ARMS:
        key = _cell(arm, 42, "alm_edit")
        assert report.data["cells"][key]["status"] == "BLOCKED"
        assert report.data["cells"][key]["reasons"] == [
            "no expected examples were supplied for alm_edit"
        ]
    assert "alm_edit" not in report.data["coverage"]["items"]
    assert report.data["coverage"]["scored_cells"] == 15
    assert report.status["quality"] == "BLOCKED"


def test_records_of_another_arm_or_an_unknown_outcome_fail_the_cell():
    inputs = _inputs()
    key = _cell(U2, 42, "kegg_qa")
    records = list(inputs["predictions"][key])
    records[3] = dataclasses.replace(records[3], arm=OLMO)
    inputs["predictions"][key] = records
    nemo = _cell(NEMO, 42, "kegg_qa")
    crashed = list(inputs["predictions"][nemo])
    crashed[3] = dataclasses.replace(crashed[3], outcome="crashed")
    inputs["predictions"][nemo] = crashed
    report = _quality(inputs)
    assert report.data["cells"][key]["status"] == "FAIL"
    assert report.data["cells"][key]["reasons"] == [
        "1 predictions outside the expected keys",
        "1 of 4 expected predictions are missing",
    ]
    assert report.data["cells"][nemo]["status"] == "FAIL"
    assert report.data["cells"][nemo]["reasons"] == ["unknown outcomes ['crashed']"]
    assert report.status["quality"] == "FAIL"


def test_arms_judged_by_different_judges_are_not_contrasted():
    inputs = _inputs()
    key = _cell(U2, 42, "alm_edit")
    inputs["predictions"][key] = [
        dataclasses.replace(record, judge="another-structure-judge")
        for record in inputs["predictions"][key]
    ]
    report = _quality(inputs)
    assert report.data["cells"][key]["status"] == "PASS"
    contrast = report.data["contrasts"][_contrast(U2, 42, "alm_edit")]
    assert contrast["status"] == "FAIL"
    assert contrast["reasons"] == [
        "the arms were judged by different judges "
        "['another-structure-judge', 'fixture-structure-judge-v1']"
    ]
    assert report.data["contrasts"][_contrast(NEMO, 42, "alm_edit")]["status"] == "PASS"
    assert report.status["quality"] == "FAIL"


def _drop_cost(arm: str):
    def change(inputs):
        del inputs["costs"][_run(arm, 42)]

    return change


def _cost_change(arm: str, **changes):
    def change(inputs):
        inputs["costs"][_run(arm, 42)] = dataclasses.replace(
            inputs["costs"][_run(arm, 42)], **changes
        )

    return change


def _no_inference(inputs):
    del inputs["inference"][_cell(U2, 42, "kegg_qa")]


def _no_budgets(inputs):
    inputs["budgets"] = ()


def _no_kegg_checkpoints(inputs):
    costs = inputs["costs"][_run(NEMO, 42)]
    points = {task: value for task, value in costs.checkpoints.items() if task != "kegg_qa"}
    inputs["costs"][_run(NEMO, 42)] = dataclasses.replace(costs, checkpoints=points)


COST_CASES = (
    (
        "missing_inference_interval",
        _no_inference,
        "BLOCKED",
        f"{_cell(U2, 42, 'kegg_qa')}: inference: no dedicated evaluation interval was recorded",
    ),
    (
        "scheduler_disagrees",
        _cost_change(U2, scheduler_node_hours=2.5),
        "FAIL",
        f"{_run(U2, 42)}: measured node-hours fall short of scheduler accounting",
    ),
    (
        "scheduler_unavailable",
        _cost_change(NEMO, scheduler_node_hours=None),
        "BLOCKED",
        f"{_run(NEMO, 42)}: scheduler accounting is unavailable",
    ),
    (
        "no_budgets",
        _no_budgets,
        "BLOCKED",
        "no matched-compute budgets were declared before evaluation",
    ),
    (
        "peak_memory_incomplete",
        _cost_change(OLMO, peak_memory={"device_allocated_gib": 20.0, "device_reserved_gib": 22.0}),
        "BLOCKED",
        f"{_run(OLMO, 42)}: peak memory lacks ['host_gib']",
    ),
    (
        "oom_count_unrecorded",
        _cost_change(NEMO, ooms=None),
        "BLOCKED",
        f"{_run(NEMO, 42)}: the OOM count was not recorded",
    ),
    (
        "candidate_costs_missing",
        _drop_cost(U2),
        "BLOCKED",
        f"{_run(U2, 42)}: no cost evidence was recorded",
    ),
    (
        "olmo_costs_missing",
        _drop_cost(OLMO),
        "BLOCKED",
        f"{_run(OLMO, 42)}: no cost evidence was recorded",
    ),
    (
        "checkpoints_missing",
        _no_kegg_checkpoints,
        "BLOCKED",
        f"{_run(NEMO, 42)}: no evaluated checkpoints were recorded for kegg_qa",
    ),
    (
        "ledger_of_another_run",
        _cost_change(U2, ledger=C.build_run_ledger(_run(U2, 43), [_segment(U2, 43)])),
        "FAIL",
        f"{_run(U2, 42)}: the ledger names run {_run(U2, 43)!r}",
    ),
)


@pytest.mark.parametrize(
    "change,status,reason", [case[1:] for case in COST_CASES], ids=[c[0] for c in COST_CASES]
)
def test_cost_evidence_problems_fail_or_block_the_cost_axis_only(change, status, reason):
    inputs = _inputs()
    change(inputs)
    report = _report(inputs, draws=20)
    assert report.status["integrity"] == "PASS"
    assert report.status["quality"] == "PASS"
    assert report.status["cost"] == status
    assert reason in report.data["reasons"]["cost"]
    with pytest.raises(R.ReportError, match=f"cost is {status}"):
        R.check_strict(report)


def test_missing_or_zero_denominators_leave_ratios_undefined():
    inputs = _inputs()
    del inputs["costs"][_run(U2, 42)]
    del inputs["inference"][_cell(NEMO, 42, "alm_core")]
    report = _report(inputs, draws=20)
    ratios = report.data["costs"]["ratios"]
    assert ratios[_run(U2, 42)]["node_hours"] == {
        "value": None,
        "status": "undefined",
        "reason": "missing candidate value",
    }
    assert ratios[_run(NEMO, 42)]["node_hours"]["value"] == pytest.approx(3.0, rel=0, abs=EXACT)
    cell = report.data["costs"]["inference_ratios"][_cell(NEMO, 42, "alm_core")]
    assert cell["p50_s"]["reason"] == "missing candidate value"
    inputs = _inputs()
    del inputs["costs"][_run(OLMO, 42)]
    for task in TASKS:
        inputs["inference"][_cell(OLMO, 42, task)] = _inference(OLMO, eval_node_hours=0.0)
    report = _report(inputs, draws=20)
    for arm in CANDIDATES:
        ratio = report.data["costs"]["ratios"][_run(arm, 42)]
        assert ratio["node_hours"]["reason"] == "missing OLMo denominator"
        assert ratio["accelerator_hours"]["value"] is None
        cost = report.data["costs"]["inference_ratios"][_cell(arm, 42, "kegg_qa")]
        assert cost["cost_per_1000_attempted"] == {
            "value": None,
            "status": "undefined",
            "reason": "zero OLMo denominator",
        }
        assert cost["p50_s"]["status"] == "defined"
    assert _ratio_cells(report) == {"undefined (missing OLMo denominator)"}
    # Without the OLMo ledger the combined hours cover the two candidates only.
    assert report.data["costs"]["combined"]["node_hours"] == pytest.approx(5.0, rel=0, abs=EXACT)


def _ratio_cells(report: R.BenchmarkReport) -> set[str]:
    """Return the node-hour ratio column of the candidates' cost-table rows."""
    cells = set()
    for line in report.markdown().splitlines():
        parts = line.split(" | ")
        if len(parts) == 8 and parts[0] in {f"| {_run(arm, 42)}" for arm in CANDIDATES}:
            cells.add(parts[6])
    return cells


def test_money_needs_a_documented_rate_and_never_blocks():
    inputs = _inputs()
    inputs["rate"] = None
    report = _report(inputs, draws=20)
    assert report.status["cost"] == "PASS"
    money = report.data["costs"]["money"]
    assert (money["amount"], money["status"], money["reason"]) == (
        None,
        "unavailable",
        "no documented rate was supplied",
    )


# ------------------------------------------------- strictness and manifest


def test_fixture_evidence_passes_its_checks_but_strict_reporting_refuses_it():
    inputs = _inputs()
    inputs["evidence"][_run(U2, 42)] = _evidence(U2, 42, evidence="fixture")
    report = _report(inputs, draws=20)
    assert report.status["overall"] == "PASS"
    assert report.data["evidence"] == {"kinds": ["fixture", "real"], "fixture_runs": [_run(U2, 42)]}
    assert report.strict_problems() == [
        f"fixture substitution: {_run(U2, 42)} used fixture evidence"
    ]
    assert "- Evidence: fixture, real; fixture runs: 1." in report.markdown().splitlines()
    with pytest.raises(
        R.ReportError, match="strict reporting refused the report: fixture substitution"
    ):
        R.check_strict(report)


def test_inputs_for_unplanned_keys_fail_integrity():
    inputs = _inputs()
    run, cell = _run(U2, 43), _cell(U2, 43, "kegg_qa")
    inputs["evidence"][run] = _evidence(U2, 43)
    inputs["costs"][run] = _costs(U2, 43)
    inputs["predictions"][cell] = _predictions(U2, 43, "kegg_qa")
    inputs["inference"][cell] = _inference(U2)
    inputs["items"]["text_lm"] = []
    report = _report(inputs, draws=20)
    assert report.data["reasons"]["integrity"] == [
        f"evidence for unplanned keys {run}",
        f"cost evidence for unplanned keys {run}",
        f"predictions for unplanned keys {cell}",
        f"inference intervals for unplanned keys {cell}",
        "expected examples for unplanned tasks text_lm",
    ]
    assert report.status["integrity"] == "FAIL"
    assert report.status["overall"] == "FAIL"
    # The planned runs and cells are still checked on their own evidence.
    assert {check.status for check in report.runs.values()} == {"PASS"}
    assert report.status["quality"] == "PASS"
    assert cell not in report.data["cells"]


def _plan_runs(manifest: dict, arm: str, seed: int = 42) -> list[dict]:
    return [item for item in manifest["runs"] if item["run_id"] == _run(arm, seed)]


def _drop_cell(manifest):
    manifest["cells"] = [
        c for c in manifest["cells"] if c["cell_id"] != _cell(NEMO, 42, "dream_expr")
    ]


def _drop_contrast(manifest):
    drop = _contrast(U2, 42, "kegg_qa")
    manifest["contrasts"] = [c for c in manifest["contrasts"] if c["contrast_id"] != drop]


def _duplicate_run(manifest):
    manifest["runs"].append(copy.deepcopy(manifest["runs"][0]))


def _mislabel_cell(manifest):
    cell = next(c for c in manifest["cells"] if c["cell_id"] == _cell(OLMO, 42, "alm_core"))
    cell["task"] = "alm_edit"


def _relabel_preliminary(manifest):
    manifest["preliminary"] = False


def _drop_trace(manifest):
    del manifest["traces"]["42"]


def _five_tasks(manifest):
    manifest["member_tasks"] = list(TASKS[:5])


MANIFEST_CASES = (
    (
        "dropped_cell",
        _drop_cell,
        [
            "manifest: the manifest's cells differ from the declared keys: missing "
            f"{_cell(NEMO, 42, 'dream_expr')}, unexpected none, listed 17 for 18",
            f"predictions for unplanned keys {_cell(NEMO, 42, 'dream_expr')}",
            f"inference intervals for unplanned keys {_cell(NEMO, 42, 'dream_expr')}",
        ],
    ),
    (
        "dropped_contrast",
        _drop_contrast,
        [
            "manifest: the manifest's contrasts differ from the declared keys: missing "
            f"{_contrast(U2, 42, 'kegg_qa')}, unexpected none, listed 11 for 12",
        ],
    ),
    (
        "duplicated_run",
        _duplicate_run,
        [
            "manifest: the manifest's runs differ from the declared keys: missing none, "
            "unexpected none, listed 4 for 3",
        ],
    ),
    (
        "mislabelled_cell_task",
        _mislabel_cell,
        [
            "manifest: the manifest's cells differ from the declared keys: missing none, "
            "unexpected none, listed 18 for 18",
        ],
    ),
    (
        "preliminary_label",
        _relabel_preliminary,
        ["manifest: the manifest's preliminary label disagrees with its seeds"],
    ),
    (
        "missing_trace",
        _drop_trace,
        [
            "manifest: the manifest has no trace for seeds [42]",
            *(f"{_run(arm, 42)}: the seed has no planned trace" for arm in ARMS),
        ],
    ),
    (
        "main_regime_without_a_task",
        _five_tasks,
        [
            f"manifest: regime {REGIME!r} scores tasks {list(TASKS[:5])}, "
            f"not its mixture's {list(TASKS)}",
            "expected examples for unplanned tasks dream_expr",
        ],
    ),
)


@pytest.mark.parametrize(
    "change,reasons", [case[1:] for case in MANIFEST_CASES], ids=[c[0] for c in MANIFEST_CASES]
)
def test_the_manifest_is_reconciled_with_the_declared_run_cell_and_contrast_keys(change, reasons):
    inputs = _inputs()
    change(inputs["plan"])
    report = _report(inputs, draws=20)
    assert report.data["reasons"]["integrity"] == reasons
    assert report.status["integrity"] == "FAIL"
    assert report.status["overall"] == "FAIL"
    assert report.data["coverage"]["complete"] is False
    with pytest.raises(R.ReportError, match="integrity is FAIL: manifest: "):
        R.check_strict(report)


def test_a_secondary_regime_is_reconciled_against_its_mixture():
    inputs = _inputs()
    inputs["plan"]["regime"] = "pair_dna"
    report = _report(inputs, draws=20)
    reasons = report.data["reasons"]["integrity"]
    assert reasons[0] == (
        f"manifest: regime 'pair_dna' scores tasks {list(TASKS)}, "
        "not its mixture's ['kegg_qa', 'dream_expr']"
    )
    missing = ", ".join(sorted(P.run_id("pair_dna", arm, 42) for arm in ARMS))
    unexpected = ", ".join(sorted(_run(arm, 42) for arm in ARMS))
    assert reasons[1] == (
        "manifest: the manifest's runs differ from the declared keys: "
        f"missing {missing}, unexpected {unexpected}, listed 3 for 3"
    )
    inputs["plan"]["regime"] = "joint_7task_tulu3"
    report = _report(inputs, draws=20)
    assert report.data["reasons"]["integrity"][0].startswith(
        "manifest: regime 'joint_7task_tulu3' cannot be resolved: "
        "regime 'joint_7task_tulu3' is not a PR #21 benchmark regime"
    )


def test_a_mislabelled_cell_is_scored_as_its_listed_task_and_never_paired():
    inputs = _inputs()
    _mislabel_cell(inputs["plan"])
    report = _report(inputs, draws=20)
    key = _cell(OLMO, 42, "alm_core")
    assert report.data["cells"][key]["status"] == "FAIL"
    assert report.data["cells"][key]["reasons"] == [
        "4 predictions outside the expected keys",
        "4 of 4 expected predictions are missing",
    ]
    for arm in CANDIDATES:
        assert report.data["contrasts"][_contrast(arm, 42, "alm_core")] == {
            "status": "FAIL",
            "reasons": ["the contrast pairs cells of other arms, seeds or tasks"],
            "contrast": None,
        }
    assert report.data["coverage"]["passing_cells"] == 17


def test_a_dropped_cell_still_counts_against_coverage():
    inputs = _inputs()
    _drop_cell(inputs["plan"])
    report = _report(inputs, draws=20)
    key = _cell(NEMO, 42, "dream_expr")
    coverage = report.data["coverage"]
    assert (coverage["planned_cells"], coverage["listed_cells"], coverage["scored_cells"]) == (
        18,
        17,
        17,
    )
    assert coverage["missing_cells"] == [key]
    assert coverage["complete"] is False
    assert report.data["contrasts"][_contrast(NEMO, 42, "dream_expr")] == {
        "status": "FAIL",
        "reasons": ["a paired cell is not in the manifest"],
        "contrast": None,
    }
    assert "- Coverage: 17 of 18 planned cells scored, 17 PASS; full coverage NOT established." in (
        report.markdown().splitlines()
    )


BLOCK_REASON = "fixture: the production entry point refuses this backend"


def _plan_blocks(inputs: dict, arm: str) -> None:
    for run in _plan_runs(inputs["plan"], arm):
        run["status"] = "BLOCKED"
        run["reasons"] = [BLOCK_REASON]


def test_a_run_the_plan_blocks_stays_blocked_without_evidence():
    inputs = _inputs()
    _plan_blocks(inputs, NEMO)
    run = _run(NEMO, 42)
    del inputs["evidence"][run], inputs["costs"][run]
    for task in TASKS:
        del inputs["predictions"][_cell(NEMO, 42, task)], inputs["inference"][_cell(NEMO, 42, task)]
    report = _report(inputs, draws=20)
    assert report.runs[run].status == "BLOCKED"
    assert report.runs[run].reasons == (f"the plan blocks this run: {BLOCK_REASON}",)
    assert report.data["reasons"]["integrity"] == [
        f"{run}: the plan blocks this run: {BLOCK_REASON}"
    ]
    assert f"{run}: the plan blocks this run" in report.data["reasons"]["cost"]
    for key in _cells_of(NEMO):
        assert report.data["cells"][key]["status"] == "BLOCKED"
    for key in _cells_of(U2):
        assert report.data["cells"][key]["status"] == "PASS"
    assert report.data["costs"]["ratios"][run]["node_hours"]["reason"] == "missing candidate value"
    assert report.status == {
        "integrity": "BLOCKED",
        "quality": "BLOCKED",
        "cost": "BLOCKED",
        "overall": "BLOCKED",
    }


def test_evidence_for_a_run_the_plan_blocks_is_unmatched_and_fails():
    inputs = _inputs()
    _plan_blocks(inputs, NEMO)
    report = _report(inputs, draws=20)
    run = _run(NEMO, 42)
    assert report.runs[run].status == "FAIL"
    assert report.runs[run].reasons == (
        "evidence was supplied for a run the plan blocks (unmatched plan)",
        f"the plan blocks this run: {BLOCK_REASON}",
    )
    cost = report.data["costs"]["runs"][run]
    assert cost["status"] == "FAIL"
    assert cost["reasons"] == [
        "cost evidence was supplied for a run the plan blocks",
        "the plan blocks this run",
    ]
    for key in _cells_of(NEMO):
        cell = report.data["cells"][key]
        assert cell["status"] == "FAIL"
        assert (
            cell["reasons"][0]
            == "predictions were supplied for a run the plan blocks (unmatched plan)"
        )
        assert (
            f"{key}: inference: an interval was supplied for a run the plan blocks"
            in report.data["reasons"]["cost"]
        )
    assert report.status == {
        "integrity": "FAIL",
        "quality": "FAIL",
        "cost": "FAIL",
        "overall": "FAIL",
    }


def test_a_cell_of_an_unlisted_run_fails_instead_of_crashing():
    inputs = _inputs()
    key = _cell(U2, 42, "kegg_qa")
    cell = next(c for c in inputs["plan"]["cells"] if c["cell_id"] == key)
    cell["run_id"] = _run(U2, 43)
    report = _report(inputs, draws=20)
    assert report.data["reasons"]["integrity"][0] == (
        "manifest: the manifest's cells differ from the declared keys: missing none, "
        "unexpected none, listed 18 for 18"
    )
    assert report.data["cells"][key]["status"] == "FAIL"
    assert report.data["cells"][key]["reasons"][0] == (
        f"the cell names run {_run(U2, 43)!r}, which the manifest does not list"
    )


def _edited(change) -> dict:
    manifest = _manifest()
    change(manifest)
    return manifest


@pytest.mark.parametrize(
    "plan,message",
    [
        ([], "the report needs a BenchmarkPlan or its manifest"),
        ({**_manifest(), "schema": "prism.other_plan.v1"}, "has schema 'prism.other_plan.v1'"),
        (
            {key: value for key, value in _manifest().items() if key != "traces"},
            "the plan manifest lacks ['traces']",
        ),
        (
            _edited(lambda m: m["cells"][0].update(task="text_lm")),
            "the plan manifest lists unscorable tasks text_lm",
        ),
        (
            _edited(lambda m: m["runs"][1].update(arm="another_arm")),
            "the plan manifest names unknown arms another_arm",
        ),
        (
            _edited(lambda m: m["cells"][2].pop("task")),
            "the plan manifest's cells[2] lacks ['task']",
        ),
        (
            _edited(lambda m: m["budget"].pop("max_steps")),
            "the plan manifest's budget has no integer max_steps",
        ),
        (
            _edited(lambda m: m.update(seeds=["42"])),
            "the plan manifest's seeds must be a list of integers",
        ),
    ],
    ids=[
        "not_a_mapping",
        "wrong_schema",
        "missing_key",
        "unscorable_task",
        "unknown_arm",
        "cell_without_task",
        "budget_without_steps",
        "text_seed",
    ],
)
def test_malformed_plans_are_refused_before_scoring(plan, message):
    inputs = _inputs()
    inputs["plan"] = plan
    with pytest.raises(R.ReportError, match=re.escape(message)):
        _report(inputs, draws=20)


@pytest.mark.parametrize(
    "budgets,message",
    [
        ((1.0, 1.0), "matched-compute budgets must be distinct"),
        ((1, 1.0), "matched-compute budgets must be distinct"),
        ((-0.5,), "a matched-compute budget cannot be negative"),
        ((math.nan,), "a matched-compute budget must be a finite number of node-hours"),
        ((math.inf,), "a matched-compute budget must be a finite number of node-hours"),
        ((True,), "a matched-compute budget must be a finite number of node-hours"),
        (("2.0",), "a matched-compute budget must be a finite number of node-hours"),
    ],
    ids=["duplicate", "duplicate_int", "negative", "nan", "inf", "bool", "text"],
)
def test_matched_compute_budgets_are_validated(budgets, message):
    inputs = _inputs()
    inputs["budgets"] = budgets
    with pytest.raises(R.ReportError, match=re.escape(message)):
        _report(inputs, draws=20)


def test_reports_never_publish_local_paths(report18):
    text = report18.json() + report18.markdown()
    assert str(REPO) not in text
    assert str(Path.home()) not in text
    for root in SITE_ROOTS:
        assert root not in text
    inputs = _inputs()
    key = _cell(U2, 42, "alm_edit")
    judge = str(REPO / "tools" / "judge")
    inputs["predictions"][key] = [
        dataclasses.replace(record, judge=judge) for record in inputs["predictions"][key]
    ]
    with pytest.raises(ref.OlmoPr21PublicationError):
        _report(inputs, draws=20)


# ------------------------------------------------------------ the real plan

SNAPSHOT_ENV = "PRISM_OLMO_SNAPSHOT"


def _real_plan(seeds):
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    try:
        with mock.patch.dict(os.environ):
            os.environ.pop(SNAPSHOT_ENV, None)
            return P.build_plan(seeds=seeds)
    finally:
        GlobalHydra.instance().clear()


def test_the_real_plan_reconciles_and_blocks_what_it_cannot_train():
    plan = _real_plan((42,))
    report = R.build_report(
        plan,
        declared=DECLARED,
        split=SPLIT,
        items=_items(),
        predictions={},
        budgets=BUDGETS,
        draws=20,
        bootstrap_seed=BOOTSTRAP_SEED,
    )
    reasons = report.data["reasons"]["integrity"]
    assert not [why for why in reasons if why.startswith("manifest: ")]
    assert report.runs[_run(OLMO, 42)].reasons == ("no run evidence was recorded",)
    for arm in CANDIDATES:
        check = report.runs[_run(arm, 42)]
        assert check.status == "BLOCKED"
        assert check.reasons
        assert all(why.startswith("the plan blocks this run: ") for why in check.reasons)
        assert "_require_ar_training_backend" in " ".join(check.reasons)
    assert report.status == {
        "integrity": "BLOCKED",
        "quality": "BLOCKED",
        "cost": "BLOCKED",
        "overall": "BLOCKED",
    }
    coverage = report.data["coverage"]
    assert (coverage["planned_cells"], coverage["scored_cells"], coverage["complete"]) == (
        18,
        0,
        False,
    )
    assert report.data["plan"]["sha256"] == plan.manifest_sha256()
    assert report.data["plan"]["preliminary"] is True


def test_importing_the_report_modules_stays_light():
    code = (
        "import sys\n"
        "import src.benchmark.costs, src.benchmark.plan, src.benchmark.report, src.benchmark.scoring\n"
        "heavy = ('torch', 'numpy', 'transformers', 'hydra', 'omegaconf', 'yaml', 'scipy', "
        "'pandas', 'src.model', 'src.train', 'src.config', 'src.decoders', 'src.training')\n"
        "print(sorted(name for name in heavy if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# ----------------------------------------------------- pinned PR #21 source


def _slice(text: str, qualname: str) -> str:
    """Cut one definition out of ``text`` by UTF-8 byte offsets, one match per level."""
    data = text.encode("utf-8")
    starts = [0]
    for line in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    body = ast.parse(data).body
    node = None
    for part in qualname.split("."):
        found = [
            item
            for item in body
            if getattr(item, "name", None) == part
            or any(getattr(target, "id", None) == part for target in getattr(item, "targets", ()))
        ]
        assert len(found) == 1, (qualname, part, len(found))
        node = found[0]
        body = getattr(node, "body", [])
    begin = starts[node.lineno - 1] + node.col_offset
    end = starts[node.end_lineno - 1] + node.end_col_offset
    return data[begin:end].decode("utf-8")


def _digest_of(segment: str) -> str:
    return hashlib.sha256(segment.encode("utf-8")).hexdigest()


def test_the_pins_match_the_scorer_sources_in_this_checkout():
    assert len(S.PINNED_SOURCES) == 9
    segments = S.pinned_segments()
    for item in S.PINNED_SOURCES:
        segment = _slice((REPO / item.path).read_text(encoding="utf-8"), item.qualname)
        assert _digest_of(segment) == item.sha256, item.name
        assert segments[item.name] == segment


def test_the_pins_match_the_pr21_commit():
    for item in S.PINNED_SOURCES:
        try:
            shown = subprocess.run(
                ["git", "-C", str(REPO), "show", f"{PR21_COMMIT}:{item.path}"],
                capture_output=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            pytest.skip(f"BLOCKED: git is unavailable ({type(exc).__name__})")
        if shown.returncode != 0:
            pytest.skip(f"BLOCKED: PR #21 commit {PR21_COMMIT[:12]} is not in this clone")
        segment = _slice(shown.stdout.decode("utf-8"), item.qualname)
        assert _digest_of(segment) == item.sha256, item.name


def _pinned_copy(root: Path) -> Path:
    for item in S.PINNED_SOURCES:
        target = root / item.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / item.path).read_bytes())
    return root


def test_a_copy_of_the_pinned_files_loads_and_an_edit_outside_a_segment_is_ignored(tmp_path):
    root = _pinned_copy(tmp_path)
    rouge = root / "applications/timeseries/scits_f1.py"
    rouge.write_text(rouge.read_text(encoding="utf-8") + "\n# a trailing note\n", encoding="utf-8")
    assert S.pinned_segments(root) == S.pinned_segments()
    scorers = S.pr21_scorers(root)
    assert scorers.rouge_l("a b c", "a b c") == pytest.approx(1.0, rel=0, abs=EXACT)


def test_an_edited_scorer_fails_closed(tmp_path):
    root = _pinned_copy(tmp_path)
    rouge = root / "applications/timeseries/scits_f1.py"
    text = rouge.read_text(encoding="utf-8")
    assert text.count("lcs_length = sum(block.size") == 1
    rouge.write_text(
        text.replace("lcs_length = sum(block.size", "lcs_length = 0 + sum(block.size"),
        encoding="utf-8",
    )
    message = "PR #21 applications/timeseries/scits_f1.py:compute_rouge_l differs from its pin"
    with pytest.raises(S.ScoringError, match=re.escape(message)):
        S.pinned_segments(root)
    with pytest.raises(S.ScoringError, match=re.escape(message)):
        S.pr21_scorers(root)


def test_a_missing_scorer_source_fails_closed(tmp_path):
    root = _pinned_copy(tmp_path)
    (root / "src/decoders/regression.py").unlink()
    with pytest.raises(
        S.ScoringError,
        match=re.escape("PR #21 scorer source src/decoders/regression.py is missing"),
    ):
        S.pinned_segments(root)


def test_pinned_scorers_import_only_what_they_are_handed():
    guarded = S._guarded_builtins({})["__import__"]
    with pytest.raises(S.ScoringError, match=re.escape("a pinned PR #21 scorer imported 'os'")):
        guarded("os")
    with pytest.raises(S.ScoringError, match=re.escape("a pinned PR #21 scorer imported 'os'")):
        S._run_segment("rouge_l", "import os\n", {})
    fake = types.SimpleNamespace(clean_kegg_answer=str.strip)
    allowed = S._guarded_builtins({"src.data.multimodal": fake})["__import__"]
    assert allowed("src.data.multimodal", fromlist=("clean_kegg_answer",)) is fake
    with pytest.raises(S.ScoringError, match="imported 'src.data.multimodal'"):
        allowed("src.data.multimodal", fromlist=("load_everything",))
    with pytest.raises(S.ScoringError, match="imported 'src.data.multimodal'"):
        allowed("src.data.multimodal", level=1)


# ----------------------------------------------------------- record formats


def test_run_evidence_round_trips_and_refuses_unknown_fields():
    evidence = _evidence(U2, 42, resumed=True)
    record = json.loads(json.dumps(evidence.record()))
    assert record["schema"] == R.EVIDENCE_SCHEMA == "prism.pr21_run_evidence.v1"
    assert R.RunEvidence.from_record(record) == evidence
    with pytest.raises(R.ReportError, match=re.escape("run evidence has unknown fields ['notes']")):
        R.RunEvidence.from_record({**record, "notes": "hand-edited"})
    with pytest.raises(R.ReportError, match="run evidence has schema 'prism.other.v1'"):
        R.RunEvidence.from_record({**record, "schema": "prism.other.v1"})
    with pytest.raises(R.ReportError, match="evidence must be one of"):
        R.RunEvidence.from_record({**record, "evidence": "simulated"})
    with pytest.raises(R.ReportError, match="completed_steps must be a nonnegative integer"):
        R.RunEvidence.from_record({**record, "completed_steps": 4.0})


def test_prediction_records_round_trip_and_refuse_unknown_fields():
    prediction = _predictions(U2, 42, "alm_edit")[0]
    record = json.loads(json.dumps(dataclasses.asdict(prediction)))
    assert S.PredictionRecord.from_record(record) == prediction
    with pytest.raises(
        S.ScoringError, match=re.escape("prediction record has unknown fields ['score']")
    ):
        S.PredictionRecord.from_record({**record, "score": 1.0})
    with pytest.raises(S.ScoringError, match="prediction record is incomplete"):
        S.PredictionRecord.from_record({k: v for k, v in record.items() if k != "outcome"})
