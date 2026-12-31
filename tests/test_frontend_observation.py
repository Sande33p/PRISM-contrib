"""Tests for the M14 frontend observation record and its M13 converter."""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import pytest
import torch
import yaml
from src.backends import execution
from src.frontend.observation import (
    DNA_SEQUENCE_ROLES,
    OBSERVATION_MODALITIES,
    SUPPORTED_VALUE_DTYPES,
    AbsentObservationError,
    ObservationRecord,
    encoder_key,
    to_backend_observation,
)
from src.modalities import Modality

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
OMNIMODAL_PRESET = ROOT / "src" / "conf" / "model" / "prism_olmo_1b_omnimodal.yaml"


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _fields(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "sample_id": 0,
        "turn_id": 1,
        "slot": 0,
        "modality": "image",
        "instance_id": "img-a",
        "role": "user",
        "values": torch.randn(4, 3, generator=_generator()),
        "valid": torch.tensor([True, True, False, True]),
        "projected_rows": torch.tensor([0, 1, -1, 2]),
        "provenance": {"encoder": "fixture"},
    }
    fields.update(overrides)
    return fields


def _record(**overrides: object) -> ObservationRecord:
    return ObservationRecord(**_fields(**overrides))  # type: ignore[arg-type]


def test_record_keeps_identity_and_reports_shape() -> None:
    values = torch.randn(4, 3, generator=_generator(1), requires_grad=True)
    record = _record(values=values, modality="dna_variant", slot=2)
    assert record.values is values
    assert record.values.requires_grad
    assert (record.num_rows, record.width, record.valid_count) == (4, 3, 3)
    assert not record.is_absent
    assert record.key == (0, 1, 2, "img-a")
    assert record.encoder_key == "dna"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_record_never_casts_or_clones(dtype: torch.dtype) -> None:
    values = torch.randn(4, 3, generator=_generator(2)).to(dtype)
    record = _record(values=values)
    assert record.values is values
    assert record.values.dtype == dtype


def test_gradient_flows_through_record_to_upstream_leaf() -> None:
    gen = _generator(3)
    x = torch.randn(4, 5, generator=gen)
    weight = torch.randn(5, 3, generator=gen, requires_grad=True)
    upstream = torch.randn(4, 3, generator=gen)
    record = _record(values=x @ weight)
    loss = (record.values[record.valid] * upstream[record.valid]).sum()
    loss.backward()
    # Hand oracle: d/dW sum_valid(c * (x @ W)) = x_valid^T @ c_valid.
    rows = [0, 1, 3]
    expected = torch.zeros(5, 3)
    for r in rows:
        expected += torch.outer(x[r], upstream[r])
    torch.testing.assert_close(weight.grad, expected, rtol=1e-5, atol=1e-6)


def test_all_valid_conversion_passes_values_through() -> None:
    gen = _generator(4)
    x = torch.randn(3, 5, generator=gen)
    weight = torch.randn(5, 2, generator=gen, requires_grad=True)
    upstream = torch.randn(3, 2, generator=gen)
    values = x @ weight
    record = _record(
        values=values,
        valid=torch.ones(3, dtype=torch.bool),
        projected_rows=torch.arange(3),
        instance_id="ts-0",
        modality="time_series",
    )
    obs = to_backend_observation(record, turn=5, input_width=2)
    assert isinstance(obs, execution.Observation)
    assert obs.rows is values
    assert (obs.turn, obs.source) == (5, "ts-0")
    (obs.rows * upstream).sum().backward()
    torch.testing.assert_close(weight.grad, x.T @ upstream, rtol=1e-5, atol=1e-6)


def test_mixed_conversion_keeps_valid_rows_in_order_with_gradients() -> None:
    gen = _generator(5)
    leaf = torch.randn(5, 3, generator=gen)
    leaf[1] = float("nan")  # invalid row: may hold anything
    leaf[3] = float("inf")
    leaf.requires_grad_(True)
    valid = torch.tensor([True, False, True, False, True])
    record = _record(values=leaf, valid=valid, projected_rows=torch.tensor([0, -1, 4, -1, 7]))
    obs = to_backend_observation(record, turn=0, input_width=3)
    expected_rows = torch.stack([leaf[0], leaf[2], leaf[4]]).detach()
    torch.testing.assert_close(obs.rows.detach(), expected_rows, rtol=0, atol=0)
    assert obs.rows.dtype == leaf.dtype
    upstream = torch.randn(3, 3, generator=gen)
    (obs.rows * upstream).sum().backward()
    expected_grad = torch.zeros(5, 3)
    expected_grad[0], expected_grad[2], expected_grad[4] = upstream[0], upstream[1], upstream[2]
    assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all())
    torch.testing.assert_close(leaf.grad, expected_grad, rtol=1e-5, atol=1e-6)


def test_conversion_keeps_float64() -> None:
    record = _record(values=torch.randn(4, 3, generator=_generator(6), dtype=torch.float64))
    assert to_backend_observation(record, turn=1, input_width=3).rows.dtype == torch.float64


def test_conversion_rejects_wrong_width_and_bad_arguments() -> None:
    record = _record()
    with pytest.raises(ValueError, match="width 3; the backend input width is 4"):
        to_backend_observation(record, turn=0, input_width=4)
    for turn in (-1, True, 1.0):
        with pytest.raises(ValueError, match="turn"):
            to_backend_observation(record, turn=turn, input_width=3)  # type: ignore[arg-type]
    for width in (0, True, 3.0):
        with pytest.raises(ValueError, match="input_width"):
            to_backend_observation(record, turn=0, input_width=width)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ObservationRecord"):
        to_backend_observation(object(), turn=0, input_width=3)  # type: ignore[arg-type]


def test_zero_valid_rows_is_an_absent_record_that_cannot_convert() -> None:
    values = torch.full((2, 3), float("nan"))
    record = _record(
        values=values,
        valid=torch.zeros(2, dtype=torch.bool),
        projected_rows=torch.full((2,), -1),
    )
    assert record.is_absent and record.valid_count == 0
    with pytest.raises(AbsentObservationError, match="no valid rows"):
        to_backend_observation(record, turn=0, input_width=3)
    assert issubclass(AbsentObservationError, ValueError)


def test_nonfinite_values_on_invalid_rows_are_allowed() -> None:
    values = torch.randn(4, 3, generator=_generator(7))
    values[2, 1] = float("nan")
    assert _record(values=values).valid_count == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_values_on_valid_rows_are_rejected(bad: float) -> None:
    values = torch.randn(4, 3, generator=_generator(8))
    values[3, 0] = bad
    with pytest.raises(ValueError, match="row 3 is not"):
        _record(values=values)


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("sample_id", -1, "sample_id"),
        ("sample_id", True, "sample_id"),
        ("turn_id", -2, "turn_id"),
        ("turn_id", 1.0, "turn_id"),
        ("slot", -1, "slot"),
        ("slot", None, "slot"),
        ("modality", "text", "modality"),
        ("modality", "audio", "modality"),
        ("modality", "DNA", "modality"),
        ("modality", "", "modality"),
        ("instance_id", "", "instance_id"),
        ("instance_id", " img", "instance_id"),
        ("instance_id", "x" * 257, "instance_id"),
        ("instance_id", 7, "instance_id"),
        ("role", "tool", "role"),
        ("role", "User", "role"),
        ("role", "", "role"),
        ("values", [[1.0, 2.0]], "values must be a torch.Tensor"),
        ("values", torch.zeros(4), r"shape \[M, W\]"),
        ("values", torch.zeros(1, 4, 3), r"shape \[M, W\]"),
        ("values", torch.zeros(0, 3), r"shape \[M, W\]"),
        ("values", torch.zeros(4, 0), r"shape \[M, W\]"),
        ("values", torch.zeros(4, 3, dtype=torch.int64), "floating point"),
        ("values", torch.zeros(4, 3, dtype=torch.complex64), "floating point"),
        ("values", torch.zeros(4, 3, device="meta"), "meta tensor"),
        ("valid", [True, True, False, True], "valid must be a torch.Tensor"),
        ("valid", torch.tensor([1, 1, 0, 1], dtype=torch.uint8), "valid must have dtype"),
        ("valid", torch.ones(3, dtype=torch.bool), r"valid must have shape \[4\]"),
        ("valid", torch.ones(4, 1, dtype=torch.bool), r"valid must have shape \[4\]"),
        ("valid", torch.ones(4, dtype=torch.bool, device="meta"), "one device"),
        ("projected_rows", torch.tensor([0, 1, -1, 2], dtype=torch.int32), "dtype"),
        ("projected_rows", torch.tensor([0, 1, -1]), r"shape \[4\]"),
        ("projected_rows", torch.tensor([0, 1, 5, 2]), "-1 exactly on invalid rows"),
        ("projected_rows", torch.tensor([0, -1, -1, 2]), ">= 0 on valid rows"),
        ("projected_rows", torch.tensor([0, 2, -1, 1]), "strictly increase"),
        ("projected_rows", torch.tensor([0, 1, -1, 1]), "strictly increase"),
        ("provenance", [("encoder", "fixture")], "provenance"),
        ("provenance", {"encoder": 3}, "provenance"),
        ("provenance", {"": "x"}, "provenance"),
        ("provenance", {1: "x"}, "provenance"),
    ],
)
def test_record_rejects_each_invalid_field(name: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _record(**{name: value})


def test_projected_rows_may_have_gaps() -> None:
    record = _record(projected_rows=torch.tensor([0, 5, -1, 9]))
    assert record.valid_count == 3


def test_provenance_is_copied_and_read_only() -> None:
    source = {"encoder": "fixture", "snapshot": "abc"}
    record = _record(provenance=source)
    source["encoder"] = "changed"
    source["extra"] = "x"
    assert dict(record.provenance) == {"encoder": "fixture", "snapshot": "abc"}
    with pytest.raises(TypeError):
        record.provenance["encoder"] = "y"  # type: ignore[index]


def test_record_is_frozen() -> None:
    record = _record()
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.slot = 3  # type: ignore[misc]


def test_modality_enum_member_is_normalized_to_its_name() -> None:
    record = _record(modality=Modality.TIME_SERIES)
    assert record.modality == "time_series" and type(record.modality) is str


def test_role_vocabulary_is_m13_roles() -> None:
    for role in get_args(execution.Role):
        assert _record(role=role).role == role


def test_observation_modalities_come_from_existing_names() -> None:
    # Independent sources: the Modality enum and PR #21's omnimodal preset markers.
    preset = yaml.safe_load(OMNIMODAL_PRESET.read_text())
    marker_keys = set(preset["modality_start_end_token_indices"]) - {"text"}
    enum_names = {m.value for m in Modality} - {"text"}
    assert {"dna_reference", "dna_variant"} <= marker_keys
    assert set(OBSERVATION_MODALITIES) == enum_names | marker_keys
    assert len(OBSERVATION_MODALITIES) == len(set(OBSERVATION_MODALITIES))
    assert set(DNA_SEQUENCE_ROLES) == marker_keys - enum_names


def test_encoder_key_shares_the_parent_dna_encoder() -> None:
    # Oracle: PR #21 compile_inputs keys both DNA roles to the "dna" encoder.
    expected = {name: name for name in OBSERVATION_MODALITIES}
    expected.update({"dna_reference": "dna", "dna_variant": "dna"})
    assert {name: encoder_key(name) for name in OBSERVATION_MODALITIES} == expected
    with pytest.raises(ValueError, match="modality"):
        encoder_key("text")


# Validity ownership (SF-184-1). Each check runs in normal mode, under
# torch.no_grad() (version counters) and under torch.inference_mode(), whose
# inference tensors track no version counter (a construction-time snapshot).
_MODES: dict[str, Callable[[], contextlib.AbstractContextManager[object]]] = {
    "normal": contextlib.nullcontext,
    "no_grad": torch.no_grad,
    "inference_mode": torch.inference_mode,
}

#: Caller buffer reuse: (valid, projected_rows) at construction, then later.
_CALLER_CHANGES = {
    "valid_to_invalid": (([True, True, True], [0, 1, 2]), ([True, False, True], [0, -1, 2])),
    "invalid_to_valid": (([True, False, True], [0, -1, 2]), ([True, True, True], [0, 1, 2])),
    "all_invalid": (([True, True, True], [0, 1, 2]), ([False, False, False], [-1, -1, -1])),
}

#: In-place change to a record's own copy, which starts as valid [True, False,
#: True] and projected_rows [0, -1, 2]: (field, change) -> (row or None for
#: every row, new value).
_RECORD_CHANGES = {
    ("valid", "valid_to_invalid"): (0, False),
    ("valid", "invalid_to_valid"): (1, True),
    ("valid", "all_invalid"): (None, False),
    ("projected_rows", "valid_to_invalid"): (0, -1),
    ("projected_rows", "invalid_to_valid"): (1, 1),
    ("projected_rows", "all_invalid"): (None, -1),
}


def test_review_reproduction_keeps_the_record_copies() -> None:
    # SF-184-1 as reported: an all-valid record, then the caller reuses its
    # buffers to mark row 1 invalid. The record keeps its own copies.
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    valid = torch.tensor([True, True])
    projected = torch.tensor([0, 1])
    record = ObservationRecord(0, 0, 0, "image", "image-0", "user", values, valid, projected, {})
    valid[1] = False
    projected[1] = -1
    obs = to_backend_observation(record, turn=0, input_width=2)
    assert record.valid_count == int(record.valid.sum()) == obs.rows.shape[0] == 2
    assert record.valid.tolist() == [True, True] and record.projected_rows.tolist() == [0, 1]
    assert obs.rows is values


@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("change", sorted(_CALLER_CHANGES))
def test_caller_buffer_changes_never_reach_the_record(mode: str, change: str) -> None:
    # The review's reproduction, both directions and the all-invalid case: the
    # caller reuses its mask and index buffers after construction.
    (start_valid, start_rows), (later_valid, later_rows) = _CALLER_CHANGES[change]
    kept = [row for row, ok in enumerate(start_valid) if ok]
    leaf = torch.randn(3, 2, generator=_generator(10))
    for row, ok in enumerate(start_valid):
        if not ok:
            leaf[row] = float("nan")  # invalid row: may hold anything
    leaf.requires_grad_(mode == "normal")
    with _MODES[mode]():
        valid, rows = torch.tensor(start_valid), torch.tensor(start_rows)
        record = _record(values=leaf, valid=valid, projected_rows=rows)
        assert record.valid is not valid and record.projected_rows is not rows
        valid.copy_(torch.tensor(later_valid))
        rows.copy_(torch.tensor(later_rows))
        obs = to_backend_observation(record, turn=0, input_width=2)
        assert record.valid_count == int(record.valid.sum()) == obs.rows.shape[0] == len(kept)
        assert not record.is_absent
        assert record.valid.tolist() == start_valid
        assert record.projected_rows.tolist() == start_rows
    assert record.values is leaf
    assert (obs.rows is leaf) == (len(kept) == len(start_valid))
    torch.testing.assert_close(obs.rows.detach(), leaf.detach()[kept], rtol=0, atol=0)
    if mode == "normal":
        upstream = torch.randn(len(kept), 2, generator=_generator(11))
        (obs.rows * upstream).sum().backward()
        expected = torch.zeros(3, 2)
        expected[kept] = upstream
        torch.testing.assert_close(leaf.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize(("name", "change"), sorted(_RECORD_CHANGES))
def test_in_place_changes_to_the_record_copies_are_refused(
    mode: str, name: str, change: str
) -> None:
    row, value = _RECORD_CHANGES[(name, change)]
    with _MODES[mode]():
        record = _record(
            values=torch.randn(3, 2, generator=_generator(12)),
            valid=torch.tensor([True, False, True]),
            projected_rows=torch.tensor([0, -1, 2]),
        )
        assert record.valid.is_inference() == (mode == "inference_mode")
        checks: dict[str, Callable[[], object]] = {
            "valid_count": lambda: record.valid_count,
            "is_absent": lambda: record.is_absent,
            "conversion": lambda: to_backend_observation(record, turn=0, input_width=2),
        }
        # No false alarm before the change; reading the copies changes nothing.
        assert (record.valid_count, record.is_absent) == (2, False)
        assert to_backend_observation(record, turn=0, input_width=2).rows.shape == (2, 2)
        assert record.valid.tolist() == [True, False, True]
        assert int(record.projected_rows.sum()) == 1
        copy = getattr(record, name)
        if row is None:
            copy.fill_(value)
        else:
            copy[row] = value
        message = rf"validity metadata changed after construction \({name} was modified in place\)"
        for check in checks.values():
            with pytest.raises(ValueError, match=message):
                check()


def test_supported_value_dtypes_are_the_four_ordinary_precisions() -> None:
    assert SUPPORTED_VALUE_DTYPES == (torch.float16, torch.bfloat16, torch.float32, torch.float64)


#: Every FP8 dtype of the installed torch, plus the known names (absent ones skip).
_FLOAT8_NAMES = sorted(
    {"float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz", "float8_e8m0fnu"}
    | {name for name in dir(torch) if name.startswith("float8_")}
)


@pytest.mark.parametrize("name", _FLOAT8_NAMES)
def test_float8_values_are_refused_never_cast(name: str) -> None:
    # SF-184-2: FP8 passes the floating check but breaks the filtered backward.
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        pytest.skip(f"torch {torch.__version__} has no {name}")
    values = torch.ones(4, 3).to(dtype).requires_grad_()
    message = (
        f"values dtype {dtype} is not supported; supported dtypes are "
        "torch.float16, torch.bfloat16, torch.float32, torch.float64"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _record(values=values)


@pytest.mark.parametrize("path", ["all_valid", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_supported_dtypes_convert_on_both_paths_with_exact_gradients(
    dtype: torch.dtype, path: str
) -> None:
    gen = _generator(13)
    leaf = torch.randn(4, 3, generator=gen).to(dtype)
    if path == "all_valid":
        valid, rows, kept = [True, True, True, True], [0, 1, 2, 3], [0, 1, 2, 3]
    else:
        valid, rows, kept = [True, False, True, True], [0, -1, 1, 2], [0, 2, 3]
        leaf[1] = float("nan")
    leaf.requires_grad_(True)
    record = _record(values=leaf, valid=torch.tensor(valid), projected_rows=torch.tensor(rows))
    obs = to_backend_observation(record, turn=0, input_width=3)
    assert record.values is leaf
    assert (obs.rows is leaf) == (path == "all_valid")
    assert obs.rows.dtype == dtype
    torch.testing.assert_close(obs.rows.detach(), leaf.detach()[kept], rtol=0, atol=0)
    upstream = torch.randn(len(kept), 3, generator=gen).to(dtype)
    (obs.rows * upstream).sum().backward()
    # Hand oracle: the gradient is upstream on the kept rows and zero elsewhere.
    expected = torch.zeros(4, 3, dtype=dtype)
    expected[kept] = upstream
    torch.testing.assert_close(leaf.grad, expected, rtol=0, atol=0)
