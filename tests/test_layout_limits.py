"""Tests for the v2 layout limits preflight (``src.layout.limits``).

Expected values are hand arithmetic written as literals, the reviewed U2 v1
compiler (``src.data.diffusion_batch``) or torch's own element sizes; none is
produced by the module under test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from src.layout.limits import (
    V1_MAX_PACK_ROWS,
    V1_MAX_PREFIX_ROWS,
    V1_MAX_REQUEST_PREFIX_BYTES,
    AnswerBudget,
    DecoderShape,
    GenerationBudget,
    InstanceBudget,
    LayoutLimitError,
    ReservationCeilings,
    SampleBudget,
    dense_mask_bytes,
    dtype_bytes,
    nemotron_reservations,
    pack_shape,
    preflight_generation,
    preflight_nemotron,
    preflight_pack,
    projection_bytes,
)
from src.layout.plan import LayoutLimitsV2

if TYPE_CHECKING:
    from src.data.diffusion_batch import TextTokenContract

REPO_ROOT = Path(__file__).resolve().parents[1]


def limits(**overrides: int) -> LayoutLimitsV2:
    """Return generous v2 limits with some fields overridden."""
    values = {
        "max_samples": 64,
        "max_instances": 64,
        "max_prompt_rows": 4096,
        "max_logical_positions": 8192,
        "max_physical_rows": 16384,
        "max_projected_bytes": 64 * 1024 * 1024,
        "max_generation_blocks": 64,
        "max_denoising_calls": 4096,
        "max_committed_tokens": 2048,
    }
    values.update(overrides)
    return LayoutLimitsV2(**values)


def assert_over(
    excinfo: pytest.ExceptionInfo[LayoutLimitError],
    limit: str,
    scope: str,
    calculated: int,
    allowed: int,
) -> None:
    """Check that the first failure names the limit, its values and the excess."""
    error = excinfo.value
    assert (error.limit, error.scope, error.calculated, error.allowed) == (
        limit,
        scope,
        calculated,
        allowed,
    )
    assert error.excess == calculated - allowed
    message = str(error)
    assert "refused before allocation" in message
    assert f"{scope}: {limit} {calculated:,} of {allowed:,} allowed" in message
    assert f"over by {calculated - allowed:,}" in message


def u2_answer(tokens: int, block_size: int) -> AnswerBudget:
    """Return a U2 v1 training answer: noisy (tailed) and clean copies, one BOA each."""
    return AnswerBudget(tokens, block_size=block_size, copies=2, tailed_copies=1, marker_rows=1)


# ----------------------------------------------------------------------------
# Arithmetic facts
# ----------------------------------------------------------------------------


def test_spec_arithmetic_facts() -> None:
    # 273 rows of width 2,048 in FP32: above U2 v1's 2 MiB request cap.
    assert projection_bytes(273, 2048, 4) == 2_236_416
    assert 2_236_416 > 2_097_152 == V1_MAX_REQUEST_PREFIX_BYTES
    budget = InstanceBudget(rows=273, valid_rows=273, width=2048, itemsize=4)
    assert budget.projected_bytes == 2_236_416
    # A dense bool mask of 16,384 x 16,384 positions: 256 MiB.
    assert dense_mask_bytes(16384) == 268_435_456 == 256 * 1024 * 1024
    # 1,792 FP32 rows at width 5,120: 35 MiB.
    assert projection_bytes(1792, 5120, 4) == 36_700_160 == 35 * 1024 * 1024


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("float32", 4),
        ("torch.float32", 4),
        ("fp32", 4),
        ("bfloat16", 2),
        ("bf16", 2),
        ("float16", 2),
        ("float64", 8),
        ("int64", 8),
        ("bool", 1),
    ],
)
def test_dtype_bytes_names(name: str, size: int) -> None:
    assert dtype_bytes(name) == size


def test_dtype_bytes_agree_with_torch() -> None:
    import torch

    for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.int64):
        assert dtype_bytes(dtype) == torch.empty(0, dtype=dtype).element_size()
    with pytest.raises(ValueError, match="unknown dtype"):
        dtype_bytes("float8")


def test_v1_constants_match_reviewed_sources() -> None:
    from src.backends import u2_native, u2_options
    from src.data import diffusion_batch

    assert V1_MAX_PREFIX_ROWS == u2_native.MAX_PREFIX_ROWS == 273
    assert V1_MAX_PACK_ROWS == u2_native.MAX_PACK_PREFIX_ROWS == 768
    assert V1_MAX_PACK_ROWS == diffusion_batch.MAX_COMPILED_POSITIONS == u2_options.MAX_POSITIONS
    assert V1_MAX_REQUEST_PREFIX_BYTES == u2_native.MAX_REQUEST_PREFIX_BYTES


def test_answer_budget_rows_by_hand() -> None:
    # U2 v1: 5 core tokens at block 4 -> a 3-row tail on the noisy copy and a
    # BOA on each copy: (5 + 1) + 3 noisy rows, (5 + 1) clean rows.
    answer = u2_answer(5, 4)
    assert (answer.tail_rows, answer.extent) == (3, 8)
    assert answer.physical_rows == 15
    assert answer.logical_positions == 9
    # Nemotron joint SFT: clean and noisy copies, no tail, no marker.
    joint = AnswerBudget(5, block_size=4, copies=2)
    assert (joint.physical_rows, joint.logical_positions) == (10, 5)
    # A whole block needs no tail.
    assert u2_answer(8, 4).physical_rows == 18
    for tokens, tail in ((1, 31), (31, 1), (32, 0), (33, 31)):
        assert AnswerBudget(tokens, block_size=32).tail_rows == tail


def test_invalid_rows_count_toward_bytes_but_not_prompt_rows() -> None:
    instance = InstanceBudget(rows=10, valid_rows=7, width=8, itemsize=4)
    sample = SampleBudget(0, prompt_tokens=5, instances=(instance,))
    assert sample.prompt_rows == 12
    assert sample.projected_bytes == 320


def test_instance_budget_from_observation_record() -> None:
    import torch
    from src.frontend.observation import ObservationRecord

    record = ObservationRecord(
        sample_id=0,
        turn_id=1,
        slot=0,
        modality="time_series",
        instance_id="ts_0",
        role="user",
        values=torch.zeros(5, 3, dtype=torch.float32),
        valid=torch.tensor([True, True, False, True, False]),
        projected_rows=torch.tensor([0, 1, -1, 2, -1], dtype=torch.int64),
        provenance={},
    )
    budget = InstanceBudget.from_record(record)
    assert (budget.rows, budget.valid_rows, budget.width, budget.itemsize) == (5, 3, 3, 4)
    assert budget.modality == "time_series"
    assert budget.projected_bytes == 60


@pytest.mark.parametrize(
    "build",
    [
        lambda: InstanceBudget(rows=0, valid_rows=0, width=4, itemsize=4),
        lambda: InstanceBudget(rows=3, valid_rows=4, width=4, itemsize=4),
        lambda: InstanceBudget(rows=3, valid_rows=True, width=4, itemsize=4),
        lambda: AnswerBudget(-1),
        lambda: AnswerBudget(4, copies=1, tailed_copies=2),
        lambda: SampleBudget(0, prompt_tokens=1, instances=[]),  # type: ignore[arg-type]
        lambda: GenerationBudget(4, block_size=0, steps_per_block=1),
        lambda: DecoderShape(0, 8, 128, 5120, 131072, 2),
    ],
)
def test_invalid_budgets_refused(build: object) -> None:
    with pytest.raises(ValueError):
        build()  # type: ignore[operator]


# ----------------------------------------------------------------------------
# Exact limits pass, one over fails
# ----------------------------------------------------------------------------


def crystal(atoms: int) -> InstanceBudget:
    """Return a crystal instance with one row per atom."""
    return InstanceBudget(rows=atoms, valid_rows=atoms, width=16, itemsize=4, modality="crystal")


def series(patches: int) -> InstanceBudget:
    """Return a time-series instance with one row per patch."""
    return InstanceBudget(
        rows=patches, valid_rows=patches, width=16, itemsize=4, modality="time_series"
    )


def test_atoms_fill_prompt_rows_exactly_and_one_more_atom_fails() -> None:
    ceiling = limits(max_prompt_rows=52)
    report = preflight_pack([SampleBudget(0, prompt_tokens=12, instances=(crystal(40),))], ceiling)
    check = report.check("max_prompt_rows", "sample 0")
    assert (check.calculated, check.allowed, check.ok, check.excess) == (52, 52, True, 0)
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack([SampleBudget(0, prompt_tokens=12, instances=(crystal(41),))], ceiling)
    assert_over(excinfo, "max_prompt_rows", "sample 0", 53, 52)


def test_patches_fill_the_pack_exactly_and_one_more_patch_fails() -> None:
    # Sample 0: 8 text + n patches + a 4-token answer; sample 1: 10 + 5 rows.
    def pack(patches: int) -> list[SampleBudget]:
        return [
            SampleBudget(
                0, prompt_tokens=8, instances=(series(patches),), answers=(AnswerBudget(4),)
            ),
            SampleBudget(1, prompt_tokens=10, answers=(AnswerBudget(5),)),
        ]

    ceiling = limits(max_physical_rows=51)
    report = preflight_pack(pack(24), ceiling)
    assert report.check("max_physical_rows").calculated == 51
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(pack(25), ceiling)
    assert_over(excinfo, "max_physical_rows", "pack", 52, 51)


def test_instances_exact_and_one_more() -> None:
    ceiling = limits(max_instances=3)
    three = [SampleBudget(i, prompt_tokens=2, instances=(crystal(1),)) for i in range(3)]
    assert preflight_pack(three, ceiling).check("max_instances").calculated == 3
    four = [*three, SampleBudget(3, prompt_tokens=2, instances=(series(1),))]
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(four, ceiling)
    assert_over(excinfo, "max_instances", "pack", 4, 3)


def test_samples_exact_and_one_more() -> None:
    ceiling = limits(max_samples=2)
    assert preflight_pack([SampleBudget(0, 1), SampleBudget(1, 1)], ceiling).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack([SampleBudget(0, 1), SampleBudget(1, 1), SampleBudget(2, 1)], ceiling)
    assert_over(excinfo, "max_samples", "pack", 3, 2)


def test_prompt_rows_exact_and_one_more() -> None:
    # Text tokens, prompt markers and valid observation rows all count.
    ceiling = limits(max_prompt_rows=100)
    exact = SampleBudget(7, prompt_tokens=90, prompt_marker_rows=2, instances=(series(8),))
    assert preflight_pack([exact], ceiling).check("max_prompt_rows").calculated == 100
    over = SampleBudget(7, prompt_tokens=91, prompt_marker_rows=2, instances=(series(8),))
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack([over], ceiling)
    assert_over(excinfo, "max_prompt_rows", "sample 7", 101, 100)


def test_logical_positions_exact_and_one_more() -> None:
    # 10 prompt rows + 5 answer tokens + BOA + a 3-row tail = 19 positions.
    samples = [SampleBudget(0, prompt_tokens=10, answers=(u2_answer(5, 4),))]
    assert preflight_pack(samples, limits(max_logical_positions=19)).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(samples, limits(max_logical_positions=18))
    assert_over(excinfo, "max_logical_positions", "sample 0", 19, 18)


def test_physical_pack_size_counts_copies_and_markers() -> None:
    # 10 prompt rows + (5 + 1) noisy + 3 tail + (5 + 1) clean = 25 rows.
    samples = [SampleBudget(0, prompt_tokens=10, answers=(u2_answer(5, 4),))]
    report = preflight_pack(samples, limits(max_physical_rows=25))
    usage = report.usage
    assert usage["physical_rows"] == 25
    assert (usage["text_rows"], usage["answer_copy_rows"], usage["marker_rows"]) == (10, 10, 2)
    assert (usage["tail_rows"], usage["padding_rows"]) == (3, 0)
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(samples, limits(max_physical_rows=24))
    assert_over(excinfo, "max_physical_rows", "pack", 25, 24)


def test_projected_bytes_exact_and_one_byte_over() -> None:
    # 10 allocated rows (7 valid) x 8 wide x 4 bytes = 320 bytes.
    samples = [SampleBudget(0, 3, instances=(InstanceBudget(10, 7, 8, 4),))]
    assert preflight_pack(samples, limits(max_projected_bytes=320)).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(samples, limits(max_projected_bytes=319))
    assert_over(excinfo, "max_projected_bytes", "pack", 320, 319)


def test_denoising_calls_exact_and_one_more() -> None:
    ceiling = limits(max_denoising_calls=16)
    assert preflight_generation(GenerationBudget(32, 32, 16), ceiling).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(GenerationBudget(32, 32, 17), ceiling)
    assert_over(excinfo, "max_denoising_calls", "request", 17, 16)
    # Three blocks of 8 calls each.
    assert GenerationBudget(65, 32, 8).denoising_calls == 24


def test_committed_tokens_exact_and_one_more() -> None:
    ceiling = limits(max_committed_tokens=100)
    assert preflight_generation(GenerationBudget(100, 32, 4), ceiling).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(GenerationBudget(101, 32, 4), ceiling)
    assert_over(excinfo, "max_committed_tokens", "request", 101, 100)


def test_generation_blocks_exact_and_one_more() -> None:
    ceiling = limits(max_generation_blocks=2)
    assert preflight_generation(GenerationBudget(64, 32, 4), ceiling).ok
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(GenerationBudget(65, 32, 4), ceiling)
    assert_over(excinfo, "max_generation_blocks", "request", 3, 2)


def test_generation_positions_use_the_rounded_extent() -> None:
    # 100 prompt rows + 33 tokens rounded up to two blocks of 32 = 164 positions.
    request = GenerationBudget(33, 32, 4)
    report = preflight_generation(request, limits(max_logical_positions=164), prompt_rows=100)
    assert report.usage["logical_positions"] == 164
    assert report.usage["extent_rows"] == 64
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(request, limits(max_logical_positions=163), prompt_rows=100)
    assert_over(excinfo, "max_logical_positions", "request", 164, 163)
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(request, limits(), prompt_rows=100, model_position_limit=163)
    assert_over(excinfo, "model_position_limit", "request", 164, 163)
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_generation(request, limits(max_prompt_rows=99), prompt_rows=100)
    assert_over(excinfo, "max_prompt_rows", "request", 100, 99)


@pytest.mark.parametrize(
    ("tokens", "blocks", "extent"),
    [
        (0, 0, 0),
        (1, 1, 32),
        (31, 1, 32),
        (32, 1, 32),
        (33, 2, 64),
        (63, 2, 64),
        (64, 2, 64),
        (65, 3, 96),
    ],
)
def test_generation_blocks_round_up(tokens: int, blocks: int, extent: int) -> None:
    request = GenerationBudget(tokens, block_size=32, steps_per_block=4)
    assert (request.blocks, request.extent_rows) == (blocks, extent)
    assert request.denoising_calls == 4 * blocks
    assert request.committed_tokens == tokens
    report = preflight_generation(request, limits(max_generation_blocks=3))
    assert report.usage["blocks"] == blocks


def test_legal_v2_pack_exceeds_v1_ceilings() -> None:
    # Two samples of 20 text + 280 series rows = 300 prompt rows (v1 allows
    # 273), each with a 95-token answer at block 32: 2 x 96 + 1 tail = 193
    # rows. 2 x 493 = 986 content rows, padded to 1,024 (v1 allows 768).
    observation = InstanceBudget(280, 280, 2048, 4, modality="time_series")
    samples = [
        SampleBudget(i, prompt_tokens=20, instances=(observation,), answers=(u2_answer(95, 32),))
        for i in range(2)
    ]
    ceiling = limits(max_prompt_rows=512, max_physical_rows=1024, max_projected_bytes=8 << 20)
    report = preflight_pack(samples, ceiling, pad_to=1024)
    assert report.ok
    usage = report.usage
    assert usage["max_sample_prompt_rows"] == 300 > V1_MAX_PREFIX_ROWS
    assert usage["physical_rows"] == 1024 > V1_MAX_PACK_ROWS
    assert (usage["content_rows"], usage["padding_rows"]) == (986, 38)
    assert usage["max_sample_logical_positions"] == 397
    # 280 x 2,048 x 4 = 2,293,760 bytes per sample, above v1's 2 MiB.
    assert usage["projected_bytes"] == 4_587_520
    assert samples[0].projected_bytes == 2_293_760 > V1_MAX_REQUEST_PREFIX_BYTES


# ----------------------------------------------------------------------------
# Padding and masks
# ----------------------------------------------------------------------------


def test_padding_counts_toward_physical_rows() -> None:
    a, b = SampleBudget(0, prompt_tokens=10), SampleBudget(1, prompt_tokens=7)

    def dims(shape: object) -> tuple[int, ...]:
        names = ("batch_rows", "row_length", "content_rows", "padding_rows", "physical_rows")
        return tuple(getattr(shape, name) for name in names)

    assert dims(pack_shape([a, b], packing="padded")) == (2, 10, 17, 3, 20)
    assert dims(pack_shape([a, b], packing="padded", pad_multiple=8)) == (2, 16, 17, 15, 32)
    assert dims(pack_shape([a, b], packing="packed", pad_multiple=8)) == (1, 24, 17, 7, 24)
    assert dims(pack_shape([a, b], pad_to=20)) == (1, 20, 17, 3, 20)
    report = preflight_pack([a, b], limits(max_physical_rows=32), packing="padded", pad_multiple=8)
    assert report.usage["padding_rows"] == 15
    # The 17 content rows alone would fit 31 rows: the padding fails it.
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack([a, b], limits(max_physical_rows=31), packing="padded", pad_multiple=8)
    assert_over(excinfo, "max_physical_rows", "pack", 32, 31)


def test_pad_to_never_truncates() -> None:
    samples = [SampleBudget(0, prompt_tokens=10), SampleBudget(1, prompt_tokens=7)]
    with pytest.raises(LayoutLimitError) as excinfo:
        pack_shape(samples, pad_to=16)
    assert_over(excinfo, "pad_to", "pack", 17, 16)


def test_dense_mask_is_sized_by_the_pack_not_the_model_limit() -> None:
    samples = [SampleBudget(0, prompt_tokens=60), SampleBudget(1, prompt_tokens=40)]
    report = preflight_pack(samples, limits(), model_position_limit=262144, max_mask_bytes=10_000)
    # One packed row of 100 positions: 100 x 100 bool.
    assert report.usage["mask_bytes"] == 10_000
    assert report.check("max_mask_bytes").calculated == 10_000
    assert report.check("model_position_limit", "sample 0").calculated == 60
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(samples, limits(), max_mask_bytes=9_999)
    assert_over(excinfo, "max_mask_bytes", "pack", 10_000, 9_999)
    # A padded batch: two rows of 60, each with its own 60 x 60 mask.
    padded = preflight_pack(samples, limits(), packing="padded")
    assert padded.usage["mask_bytes"] == 7_200
    wide = preflight_pack(samples, limits(), packing="padded", mask_itemsize=4)
    assert wide.usage["mask_bytes"] == 28_800


def test_model_position_limit_is_a_separate_ceiling() -> None:
    samples = [SampleBudget(0, prompt_tokens=60)]
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(samples, limits(), model_position_limit=59)
    assert_over(excinfo, "model_position_limit", "sample 0", 60, 59)


def test_report_mode_lists_every_failure() -> None:
    samples = [SampleBudget(0, prompt_tokens=10), SampleBudget(1, prompt_tokens=20)]
    report = preflight_pack(
        samples, limits(max_samples=1, max_prompt_rows=15), raise_on_overflow=False
    )
    found = [(c.limit, c.scope, c.calculated, c.allowed) for c in report.failures]
    assert found == [("max_samples", "pack", 2, 1), ("max_prompt_rows", "sample 1", 20, 15)]
    assert not report.ok
    with pytest.raises(LayoutLimitError) as excinfo:
        report.raise_for_overflow()
    assert excinfo.value.failures == report.failures
    assert "sample 1: max_prompt_rows 20 of 15 allowed (over by 5)" in str(excinfo.value)
    assert "pack: max_samples 2 of 1 allowed (over by 1)" in report.describe()


def test_duplicate_samples_refused() -> None:
    with pytest.raises(ValueError, match="appears twice"):
        preflight_pack([SampleBudget(0, 1), SampleBudget(0, 2)], limits())


# ----------------------------------------------------------------------------
# U2 v1 cross-check against the reviewed compiler
# ----------------------------------------------------------------------------


def _v1_contract() -> TextTokenContract:
    from src.data.diffusion_batch import TextTokenContract

    return TextTokenContract(
        tokenizer_digest="fixture-v1",
        vocab_size=64,
        mask_token_id=60,
        pad_token_id=61,
        boa_token_id=62,
        eoa_token_id=63,
        think_open_token_id=58,
        think_close_token_id=59,
        tokenizer_special_ids=(),
    )


@pytest.mark.parametrize(
    ("shapes", "block_size", "pad_to"),
    [
        ([[3, 0]], 4, None),
        ([[5, 3]], 4, None),
        ([[5, 4]], 4, None),
        ([[7, 9], [2, 31]], 8, 112),
        ([[4, 2, 3, 6], [6]], 4, None),
        ([[2, 31], [5, 1]], 32, 128),
    ],
)
def test_u2_v1_layout_matches_reviewed_compiler(
    shapes: list[list[int]], block_size: int, pad_to: int | None
) -> None:
    """Each shape lists turn lengths: context, answer, context, answer, ..."""
    from src.data.diffusion_batch import DenoiseSample, TextTurn, compile_text_batch

    samples, budgets = [], []
    for sample_id, lengths in enumerate(shapes):
        turns, prompt_tokens, answers = [], 0, []
        for index, length in enumerate(lengths):
            ids = tuple(1 + (i % 50) for i in range(length))
            if index % 2 == 0:
                turns.append(TextTurn(ids, "context"))
                prompt_tokens += length
            else:
                turns.append(TextTurn(ids, "answer", add_boa=True))
                answers.append(u2_answer(length + 1, block_size))  # the compiler adds EOA
        samples.append(DenoiseSample(sample_id, tuple(turns)))
        budgets.append(SampleBudget(sample_id, prompt_tokens, answers=tuple(answers)))

    batch = compile_text_batch(
        samples, contract=_v1_contract(), seed=0, block_size=block_size, pad_to_length=pad_to
    )
    report = preflight_pack(budgets, limits(max_physical_rows=768), pad_to=pad_to)
    assert report.usage["physical_rows"] == batch.input_ids.numel()
    assert report.usage["padding_rows"] == int((~batch.valid_mask).sum())
    for budget in budgets:
        rows = batch.sample_ids == budget.sample_id
        assert int(rows.sum()) == budget.physical_rows
        assert int(batch.position_ids[rows].max()) + 1 == budget.logical_positions


def test_u2_v1_cap_agrees_at_768_rows() -> None:
    from src.data.diffusion_batch import DenoiseSample, TextTurn, compile_text_batch

    # A 31-token answer plus EOA fills one block of 32: 2 x 33 = 66 rows.
    def build(context: int) -> tuple[list[DenoiseSample], list[SampleBudget]]:
        turns = (
            TextTurn(tuple([1] * context), "context"),
            TextTurn(tuple([2] * 31), "answer", add_boa=True),
        )
        return [DenoiseSample(0, turns)], [SampleBudget(0, context, answers=(u2_answer(32, 32),))]

    ceiling = limits(max_physical_rows=768)
    samples, budgets = build(702)
    batch = compile_text_batch(samples, contract=_v1_contract(), seed=0, block_size=32)
    assert batch.input_ids.numel() == 768
    assert preflight_pack(budgets, ceiling).usage["physical_rows"] == 768
    samples, budgets = build(703)
    with pytest.raises(ValueError, match="exceeds max_positions=768"):
        compile_text_batch(samples, contract=_v1_contract(), seed=0, block_size=32)
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_pack(budgets, ceiling)
    assert_over(excinfo, "max_physical_rows", "pack", 769, 768)


# ----------------------------------------------------------------------------
# Nemotron reservations
# ----------------------------------------------------------------------------

NEMOTRON_LIKE = DecoderShape(
    layers=40, kv_heads=8, head_dim=128, hidden_size=5120, vocab_size=131072, itemsize=2
)


def test_nemotron_reservations_by_hand() -> None:
    assert NEMOTRON_LIKE.kv_bytes_per_row == 163_840  # 2 x 40 x 8 x 128 x 2
    reserved = nemotron_reservations(
        NEMOTRON_LIKE, prompt_rows=1000, response_tokens=33, block_size=32, dual_stream_rows=64
    )
    assert reserved.extent_rows == 64
    assert reserved.prefill_kv_bytes == 163_840_000
    assert reserved.extent_kv_bytes == 10_485_760  # 64 x 163,840
    assert reserved.block_logits_bytes == 16_777_216  # 32 x 131,072 x 4
    assert reserved.dual_stream_bytes == 11_141_120  # 64 x (5,120 x 2 + 163,840)
    assert reserved.total_bytes == 202_244_096
    doubled = nemotron_reservations(
        NEMOTRON_LIKE,
        prompt_rows=1000,
        response_tokens=33,
        block_size=32,
        dual_stream_rows=64,
        batch=2,
    )
    assert doubled.total_bytes == 404_488_192
    idle = nemotron_reservations(NEMOTRON_LIKE, prompt_rows=10, response_tokens=0, block_size=32)
    assert (idle.extent_rows, idle.extent_kv_bytes, idle.block_logits_bytes) == (0, 0, 0)
    assert idle.prefill_kv_bytes == 1_638_400


def test_decoder_shape_from_config_defaults() -> None:
    shape = DecoderShape.from_config(
        {
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 64,
            "vocab_size": 100,
            "torch_dtype": "float32",
        }
    )
    # KV heads default to the attention heads, head_dim to 64 / 4.
    assert (shape.kv_heads, shape.head_dim, shape.itemsize) == (4, 16, 4)
    assert shape.kv_bytes_per_row == 1_024  # 2 x 2 x 4 x 16 x 4
    with pytest.raises(ValueError, match="torch_dtype"):
        DecoderShape.from_config(
            {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 64, "vocab_size": 100}
        )


CEILING_NAMES = (
    "max_extent_rows",
    "max_prefill_kv_bytes",
    "max_extent_kv_bytes",
    "max_block_logits_bytes",
    "max_dual_stream_bytes",
    "max_total_bytes",
)
EXACT = {
    "max_extent_rows": 64,
    "max_prefill_kv_bytes": 163_840_000,
    "max_extent_kv_bytes": 10_485_760,
    "max_block_logits_bytes": 16_777_216,
    "max_dual_stream_bytes": 11_141_120,
    "max_total_bytes": 202_244_096,
}


@pytest.mark.parametrize("name", CEILING_NAMES)
def test_nemotron_reservations_are_separate_items(name: str) -> None:
    reserved = nemotron_reservations(
        NEMOTRON_LIKE, prompt_rows=1000, response_tokens=33, block_size=32, dual_stream_rows=64
    )
    assert preflight_nemotron(reserved, ReservationCeilings(**EXACT)).ok
    tight = dict(EXACT, **{name: EXACT[name] - 1})
    with pytest.raises(LayoutLimitError) as excinfo:
        preflight_nemotron(reserved, ReservationCeilings(**tight))
    assert [failure.limit for failure in excinfo.value.failures] == [name]
    assert_over(excinfo, name, "request", EXACT[name], EXACT[name] - 1)


def test_released_nemotron_config_reservations() -> None:
    code_dir = os.environ.get("PRISM_NEMOTRON_CODE_DIR")
    if not code_dir:
        if os.environ.get("PRISM_REQUIRE_NEMOTRON_NATIVE") == "1":
            pytest.fail("PRISM_REQUIRE_NEMOTRON_NATIVE=1 but PRISM_NEMOTRON_CODE_DIR is not set")
        pytest.skip("BLOCKED: PRISM_NEMOTRON_CODE_DIR is not set; the released config is needed")
    config = json.loads((Path(code_dir) / "config.json").read_text(encoding="utf-8"))
    itemsize = {"bfloat16": 2, "float16": 2, "float32": 4}[config["torch_dtype"]]
    shape = DecoderShape.from_released_code(code_dir)
    assert shape.layers == config["num_hidden_layers"]
    assert shape.kv_heads == config["num_key_value_heads"]
    assert shape.head_dim == config["head_dim"]
    assert shape.vocab_size == config["vocab_size"]
    kv_row = (
        2
        * config["num_hidden_layers"]
        * config["num_key_value_heads"]
        * config["head_dim"]
        * itemsize
    )
    block = config["block_size"]
    reserved = nemotron_reservations(
        shape, prompt_rows=512, response_tokens=block + 1, block_size=block
    )
    assert reserved.extent_rows == 2 * block
    assert reserved.prefill_kv_bytes == 512 * kv_row
    assert reserved.extent_kv_bytes == 2 * block * kv_row
    assert reserved.block_logits_bytes == block * config["vocab_size"] * 4
    if (config["num_hidden_layers"], config["num_key_value_heads"], config["head_dim"]) == (
        40,
        8,
        128,
    ):
        assert kv_row == 163_840


def test_limits_import_is_light() -> None:
    code = (
        "import sys\n"
        "import src.layout.limits\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'transformers', 'numpy', 'scipy'})\n"
        "print(heavy)\n"
        "raise SystemExit(1 if heavy else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
