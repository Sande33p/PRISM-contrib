"""U2 v2 batches: observation rows as a simple prefix before each sample's text.

Expected values come from v1 (``compile_text_batch`` and
``u2_native.prepare_native_batch``), literal tables or naive recomputation
from the text batch, never from the module under test. Rows are small
synthetic tensors: this is layout coverage, not model or checkpoint parity.
"""

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from src.backends.execution import Observation
from src.backends.u2_native import prepare_native_batch
from src.data.diffusion_batch import IGNORE_INDEX, compile_text_batch
from src.data.diffusion_batch_v2 import (
    ObservationSpan,
    check_observation,
    compile_observation_batch,
    insert_observations,
)

from test_diffusion_mask_topology import literal_two_block_visibility
from test_u2_native_contract import (
    CONTRACT,
    EOA,
    SYNTHETIC,
    THINK_CLOSE,
    multi_turn_sample,
    noisy_text_rows,
    sample,
    text_pack,
    think_sample,
    topology_pack,
    two_block_sample,
)

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 8
TEXT_NAMES = (
    "input_ids",
    "labels",
    "valid_mask",
    "sample_ids",
    "turn_ids",
    "type_ids",
    "block_ids",
    "position_ids",
    "is_clean",
    "corruption_mask",
    "supervision_mask",
    "loss_weights",
    "original_position_ids",
)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def rows(count, *, seed, width=WIDTH, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((count, width), generator=generator, dtype=torch.float64).to(dtype)


def observation(count, *, seed, source="spectrum", turn=0, **changes):
    return Observation(turn, rows(count, seed=seed, **changes), source)


def clean_tokens(batch):
    """Each row's clean token: the label where supervised, the input otherwise."""
    return torch.where(batch.labels != IGNORE_INDEX, batch.labels, batch.input_ids)


# Without observations the batch is v1's batch.

NO_OBSERVATION_CASES = {
    "one sample": lambda: text_pack(sample(0)),
    "padded pair": lambda: text_pack(sample(0), sample(1, context=(3,), answer=(8, 9)), pad=3),
    "two blocks": lambda: text_pack(two_block_sample(10), two_block_sample(20), pad=2),
    "think and multi-turn": lambda: text_pack(think_sample(0), multi_turn_sample(1), block_size=4),
}


@pytest.mark.parametrize("case", tuple(NO_OBSERVATION_CASES))
def test_without_observations_the_batch_is_v1s_batch(case):
    text = NO_OBSERVATION_CASES[case]()
    native = prepare_native_batch(text, {}, SYNTHETIC)
    ids = sorted({span.sample_id for span in text.spans})
    natural = int(text.input_ids.shape[0])
    for given in ({}, {ids[0]: ()}, {sample_id: [] for sample_id in ids}):
        batch = insert_observations(text, given, width=WIDTH)
        assert batch.length == natural == native.length
        for name in TEXT_NAMES:
            value = getattr(batch, name)
            assert torch.equal(value, getattr(text, name)), name
            assert torch.equal(value, getattr(native, name)), name
            assert value.dtype == getattr(native, name).dtype, name
            assert value.data_ptr() != getattr(text, name).data_ptr(), name  # owned copies
        assert torch.equal(batch.observation_mask, native.prefix_mask)
        assert not bool(batch.observation_mask.any())
        assert batch.text_rows.tolist() == native.text_rows.tolist() == list(range(natural))
        assert batch.observation_rows.tolist() == native.prefix_rows.tolist() == []
        assert torch.equal(batch.allowed, text.attention_allowed())
        assert torch.equal(batch.allowed, native.allowed)
        assert batch.spans == text.spans == native.spans
        assert batch.original_to_batch == text.original_to_merged == native.original_to_native
        assert (batch.contract, batch.block_size, batch.seed) == (
            text.contract,
            text.block_size,
            text.seed,
        )
        assert batch.contract == CONTRACT
        assert batch.observations == () and batch.observation_spans == ()
        assert torch.equal(batch.target_rows, noisy_text_rows(text))
        labeled = noisy_text_rows(text)[text.labels[noisy_text_rows(text)] != IGNORE_INDEX]
        assert torch.equal(batch.supervised_rows, labeled)
        batch.verify(full=True)


def test_compiling_with_observations_compiles_v1s_text_first():
    samples = (sample(0), sample(1, context=(3,), answer=(8, 9)))
    given = {1: (observation(2, seed=4),)}
    text = compile_text_batch(samples, contract=CONTRACT, seed=7, block_size=2, pad_to_length=24)
    compiled = compile_observation_batch(
        samples, given, contract=CONTRACT, width=WIDTH, seed=7, block_size=2, pad_to_length=24
    )
    inserted = insert_observations(text, given, width=WIDTH)
    assert compiled.length == 26
    for name in (*TEXT_NAMES, "observation_mask", "text_rows", "observation_rows", "allowed"):
        assert torch.equal(getattr(compiled, name), getattr(inserted, name)), name
    for name in TEXT_NAMES:  # the corruption draws are v1's, whatever the observations
        if name != "position_ids":
            moved = getattr(compiled, name)[compiled.text_rows]
            assert torch.equal(moved, getattr(text, name)), name
    shift = torch.where(text.valid_mask & (text.sample_ids == 1), 2, 0)  # sample 1's two rows
    assert torch.equal(compiled.position_ids[compiled.text_rows], text.position_ids + shift)
    assert compiled.digest == inserted.digest
    assert compiled.observations[0] is given[1][0]


# With observations the metadata is v1's continuous-prefix layout.


@pytest.mark.parametrize("split", (False, True), ids=("one observation each", "two in a prefix"))
def test_observation_rows_take_v1s_prefix_layout(split):
    text, prefixes, native = topology_pack()  # v1: 2 valid prefix rows for 10, one for 20
    if split:
        given = {
            10: (observation(1, seed=1), observation(1, seed=3, source="image")),
            20: [observation(1, seed=2)],
        }
        spans = [(10, 0, "spectrum", 0, 1), (10, 1, "image", 1, 2), (20, 0, "spectrum", 11, 12)]
    else:
        given = {10: (observation(2, seed=1),), 20: (observation(1, seed=2),)}
        spans = [(10, 0, "spectrum", 0, 2), (20, 0, "spectrum", 11, 12)]
    batch = insert_observations(text, given, width=WIDTH)
    assert batch.length == native.length == 23
    for name in TEXT_NAMES:
        assert torch.equal(getattr(batch, name), getattr(native, name)), name
    assert torch.equal(batch.observation_mask, native.prefix_mask)
    assert batch.observation_rows.tolist() == native.prefix_rows.tolist() == [0, 1, 11]
    assert torch.equal(batch.text_rows, native.text_rows)
    assert torch.equal(batch.allowed, native.allowed)
    assert batch.spans == native.spans
    assert batch.original_to_batch == native.original_to_native
    assert [dataclasses.astuple(span) for span in batch.observation_spans] == spans
    assert all(type(span) is ObservationSpan for span in batch.observation_spans)
    flat = [item for key in (10, 20) for item in given[key]]
    assert len(batch.observations) == len(flat)
    for kept, item in zip(batch.observations, flat, strict=True):
        assert kept is item and kept.rows is item.rows  # referenced, never copied
    noisy = native.valid_mask & (native.type_ids == 3) & ~native.is_clean & ~native.prefix_mask
    assert torch.equal(batch.target_rows, noisy.nonzero().flatten())  # v1's logit rows
    batch.verify(full=True)


def test_row_maps_shift_each_sample_and_keep_copies_delimiters_and_tails():
    text = text_pack(think_sample(0), multi_turn_sample(1), sample(2), block_size=4, pad=2)
    given = {
        0: (observation(3, seed=1),),
        2: (observation(2, seed=2, source="image"), observation(1, seed=3)),
    }
    batch = insert_observations(text, given, width=WIDTH)
    natural = int(text.input_ids.shape[0])
    assert batch.length == natural + 6
    # Naive row map and positions from the text batch and the row counts alone.
    counts, seen, offset = {0: 3, 1: 0, 2: 3}, set(), 0
    expected_rows, expected_positions = [], []
    for i in range(natural):
        valid, sample_id = bool(text.valid_mask[i]), int(text.sample_ids[i])
        if valid and sample_id not in seen:
            seen.add(sample_id)
            offset += counts[sample_id]
        expected_rows.append(i + offset)
        position = int(text.position_ids[i])
        expected_positions.append(position + counts[sample_id] if valid else position)
    assert batch.text_rows.tolist() == expected_rows
    lengths = [int((text.sample_ids == s).sum()) for s in (0, 1)]
    second = 3 + lengths[0] + lengths[1]
    observed = [0, 1, 2, second, second + 1, second + 2]
    assert batch.observation_rows.tolist() == observed
    assert batch.observation_mask.nonzero().flatten().tolist() == observed
    assert sorted(expected_rows + observed) == list(range(batch.length))
    spans = [(0, 0, "spectrum", 0, 3), (2, 0, "image", second, second + 2)]
    spans.append((2, 1, "spectrum", second + 2, second + 3))
    assert [dataclasses.astuple(span) for span in batch.observation_spans] == spans
    index = torch.tensor(expected_rows)
    for name in TEXT_NAMES:
        if name != "position_ids":
            assert torch.equal(getattr(batch, name)[index], getattr(text, name)), name
    assert batch.position_ids[index].tolist() == expected_positions
    # Observation rows: valid clean context rows of their sample at positions 0..M-1.
    obs = batch.observation_rows
    assert batch.position_ids[obs].tolist() == [0, 1, 2, 0, 1, 2]
    assert batch.sample_ids[obs].tolist() == [0, 0, 0, 2, 2, 2]
    assert batch.input_ids[obs].tolist() == [-1] * 6
    assert batch.labels[obs].tolist() == [IGNORE_INDEX] * 6
    assert batch.turn_ids[obs].tolist() == batch.block_ids[obs].tolist() == [-1] * 6
    assert batch.type_ids[obs].tolist() == [1] * 6
    assert batch.loss_weights[obs].tolist() == [0.0] * 6
    assert batch.original_position_ids[obs].tolist() == [-1] * 6
    assert bool(batch.valid_mask[obs].all()) and bool(batch.is_clean[obs].all())
    assert not bool((batch.corruption_mask[obs] | batch.supervision_mask[obs]).any())
    # Logit rows are v1's noisy rows through the row map; supervised ones carry labels.
    noisy = noisy_text_rows(text)
    assert torch.equal(batch.target_rows, index[noisy])
    assert torch.equal(batch.supervised_rows, index[noisy[text.labels[noisy] != IGNORE_INDEX]])
    # Clean copies keep their noisy turn's positions and tokens; tails stay absorbing.
    tokens = clean_tokens(batch)
    noisy_spans = {(s.sample_id, s.turn_id): s for s in batch.spans if s.stream == "noisy"}
    clean_spans = [s for s in batch.spans if s.stream == "clean"]
    tails = 0
    assert clean_spans
    for clean in clean_spans:
        source = noisy_spans[(clean.sample_id, clean.turn_id)]
        width = clean.stop - clean.start
        assert batch.position_ids[clean.start : clean.stop].tolist() == (
            batch.position_ids[source.start : source.start + width].tolist()
        )
        assert torch.equal(
            batch.input_ids[clean.start : clean.stop],
            tokens[source.start : source.start + width],
        )
    for span in noisy_spans.values():
        tail = range(span.start + span.natural_length, span.stop)
        absorbing = EOA if span.kind == "answer" else THINK_CLOSE
        assert all(int(tokens[r]) == absorbing for r in tail), span
        tails += len(tail)
    assert tails > 0  # at least one absorbing tail was checked
    batch.verify(full=True)


# Visibility: no path to the current block's clean copy or to later blocks.


def test_no_path_reaches_the_current_blocks_clean_copy_or_later_blocks():
    text = text_pack(two_block_sample(10), two_block_sample(20), pad=2)
    given = {
        10: (observation(2, seed=1),),
        20: (observation(1, seed=2, source="image"), observation(1, seed=3)),
    }
    batch = insert_observations(text, given, width=WIDTH)
    # [obs A (2) | P N1a N1b N2a N2b C1a C1b C2a C2b | obs B (2) | text B (9) | padding (2)]
    assert batch.length == 24
    literal = literal_two_block_visibility()
    expected = torch.zeros((24, 24), dtype=torch.bool)
    expected[2:11, 2:11] = literal
    expected[13:22, 13:22] = literal
    expected[0:11, 0:2] = True  # every valid row of A, its observation rows included
    expected[11:22, 11:13] = True
    assert torch.equal(batch.allowed, expected)
    reachable = batch.allowed | torch.eye(24, dtype=torch.bool)  # residual paths
    for intermediate in range(24):  # boolean transitive closure: any number of layers
        reachable |= reachable[:, intermediate, None] & reachable[intermediate, None, :]
    for obs, text_start, other in ((0, 2, range(11, 24)), (11, 13, [*range(0, 11), 22, 23])):
        first, second = text_start + 1, text_start + 3  # N1 and N2
        clean_first, clean_second = text_start + 5, text_start + 7  # C1 and C2
        assert not reachable[first : first + 2, second : text_start + 9].any()
        assert not reachable[second : second + 2, clean_second : clean_second + 2].any()
        assert not reachable[clean_first : text_start + 9, first:clean_first].any()
        assert reachable[second : second + 2, clean_first : clean_first + 2].all()  # positive
        observation_rows = slice(obs, obs + 2)
        sample_rows = slice(obs, text_start + 9)
        assert reachable[sample_rows, observation_rows].all()  # evidence reaches every row
        own = reachable[observation_rows, sample_rows]  # evidence reads only evidence
        assert own[:, 2:].sum() == 0 and own[:, :2].all()
        assert not reachable[sample_rows][:, list(other)].any()  # no other sample, no padding
    assert not reachable[22:, :22].any() and not reachable[:22, 22:].any()


# Invalid inputs are refused with named errors.


def inference_rows():
    with torch.inference_mode():
        return rows(2, seed=1)


def with_value(count, column, value, source="s"):
    """An observation whose ``column`` holds ``value`` in every row."""
    return Observation(0, rows(count, seed=1).index_fill(1, torch.tensor([column]), value), source)


INVALID = {
    "a later turn": (
        lambda: {0: (Observation(1, rows(2, seed=1), "spectrum"),)},
        {},
        r"'spectrum' is attached to turn 1; U2 v2 places observations only as a simple prefix",
    ),
    "the wrong width": (
        lambda: {0: (observation(2, seed=1, width=WIDTH + 1),)},
        {},
        rf"'spectrum' has width {WIDTH + 1}; the backend input width is {WIDTH}",
    ),
    "an FP8 dtype": (
        lambda: {0: (Observation(0, rows(2, seed=1).to(torch.float8_e4m3fn), "spectrum"),)},
        {},
        "rows have dtype torch.float8_e4m3fn; expected FP16, BF16, FP32 or FP64",
    ),
    "a NaN": (
        lambda: {0: (with_value(2, 3, torch.nan),)},
        {},
        "observation 's' rows are not finite",
    ),
    "an infinity": (
        lambda: {0: (observation(1, seed=2),), 1: (with_value(1, 0, -torch.inf),)},
        {},
        "observation 's' rows are not finite",
    ),
    "unmaterialized rows": (
        lambda: {0: (Observation(0, torch.empty((2, WIDTH), device="meta"), "spectrum"),)},
        {},
        r"rows are not materialized \(meta device\)",
    ),
    "an inference tensor": (
        lambda: {0: (Observation(0, inference_rows(), "spectrum"),)},
        {},
        "rows are an inference tensor: they carry no autograd history",
    ),
    "a foreign sample": (
        lambda: {7: (observation(2, seed=1),)},
        {},
        "observations for sample 7, which is not in the batch",
    ),
    "a bool key": (lambda: {True: (observation(2, seed=1),)}, {}, "integer sample IDs"),
    "a string key": (lambda: {"0": (observation(2, seed=1),)}, {}, "integer sample IDs"),
    "a bare observation": (
        lambda: {0: observation(2, seed=1)},
        {},
        "observations for sample 0 must be a tuple or list",
    ),
    "a bare tensor": (
        lambda: {0: (rows(2, seed=1),)},
        {},
        "observations must be Observation instances",
    ),
    "a non-mapping": (
        lambda: [(0, (observation(2, seed=1),))],
        {},
        "observations_by_sample must be a mapping",
    ),
    "too many rows": (
        lambda: {0: (observation(3, seed=1),), 1: (observation(2, seed=2),)},
        {"max_positions": 30},
        "observation batch length 31 exceeds max_positions=30",
    ),
    "a zero width": (lambda: {}, {"width": 0}, "width must be an integer of at least 1"),
    "a bool width": (lambda: {}, {"width": True}, "width must be an integer of at least 1"),
    "a bound over 768": (
        lambda: {},
        {"max_positions": 769},
        r"max_positions must be an integer in \[1, 768\]",
    ),
}


@pytest.mark.parametrize("case", tuple(INVALID))
def test_invalid_observations_and_arguments_are_refused(case):
    text = text_pack(sample(0), sample(1), pad=2)
    assert int(text.input_ids.shape[0]) == 26
    build, changes, message = INVALID[case]
    with pytest.raises(ValueError, match=message):
        insert_observations(text, build(), **{"width": WIDTH, **changes})


def test_invalid_text_batches_and_modes_are_refused():
    text = text_pack(sample(0))
    given = {0: (observation(2, seed=1),)}
    with pytest.raises(ValueError, match="text_batch must be a DenoiseBatch"):
        insert_observations(dataclasses.asdict(text), given, width=WIDTH)
    padded = text_pack(sample(0), pad=1)
    leading = dataclasses.replace(padded, valid_mask=padded.valid_mask.flip(0).contiguous())
    with pytest.raises(ValueError, match="valid text rows must precede padding"):
        insert_observations(leading, given, width=WIDTH)
    interleaved = text_pack(sample(0), sample(1))
    ids = interleaved.sample_ids.clone()
    ids[1], ids[-1] = 1, 0
    with pytest.raises(ValueError, match="sample rows must be contiguous"):
        insert_observations(dataclasses.replace(interleaved, sample_ids=ids), given, width=WIDTH)
    grad = dataclasses.replace(text, loss_weights=text.loss_weights.clone().requires_grad_())
    with pytest.raises(ValueError, match="text batch loss_weights must be a 1-D CPU"):
        insert_observations(grad, given, width=WIDTH)
    with torch.inference_mode(), pytest.raises(ValueError, match="outside inference mode"):
        insert_observations(text, given, width=WIDTH)


def test_checks_run_in_order_metadata_then_size_then_values():
    text = text_pack(sample(0), sample(1), pad=2)  # 26 rows
    bad_values = Observation(0, torch.full((5, WIDTH), torch.nan), "s")
    with pytest.raises(ValueError, match="length 31 exceeds max_positions=30"):
        insert_observations(text, {0: (bad_values,)}, width=WIDTH, max_positions=30)
    with pytest.raises(ValueError, match="rows are not finite"):
        insert_observations(text, {0: (bad_values,)}, width=WIDTH, max_positions=31)
    wide = Observation(0, torch.full((5, WIDTH + 1), torch.nan), "s")
    with pytest.raises(ValueError, match="has width 9"):
        insert_observations(text, {0: (wide,)}, width=WIDTH, max_positions=30)


def test_check_observation_refuses_inference_tensors_only_for_training():
    frozen = Observation(0, inference_rows(), "spectrum")
    assert check_observation(frozen, WIDTH, training=False) is frozen
    with pytest.raises(ValueError, match="inference tensor"):
        check_observation(frozen, WIDTH, training=True)
    live = observation(2, seed=1, dtype=torch.bfloat16)
    assert check_observation(live, WIDTH, training=True) is live


# Bindings, bytes and digests.


def test_verify_rejects_replaced_or_changed_rows_and_metadata():
    text = text_pack(sample(0), sample(1))
    first = observation(2, seed=1)
    batch = insert_observations(text, {0: (first,)}, width=WIDTH)
    batch.verify(full=True)
    with torch.no_grad():
        first.rows.add_(1.0)  # in place: the live rows' version counter moves
    with pytest.raises(ValueError, match="observation batch storage changed"):
        batch.verify()
    batch = insert_observations(text, {0: (first,)}, width=WIDTH)
    swapped = dataclasses.replace(batch, observations=(observation(2, seed=1),))
    with pytest.raises(ValueError, match="observation batch storage changed"):
        swapped.verify()
    batch.allowed[0, 5] = True
    with pytest.raises(ValueError, match="observation batch storage changed"):
        batch.verify()
    batch = insert_observations(text, {0: (first,)}, width=WIDTH)
    batch.position_ids.numpy()[3] += 1  # a write that bypasses the version counter
    batch.verify()
    with pytest.raises(ValueError, match="observation batch bytes changed"):
        batch.verify(full=True)
    relabeled = insert_observations(text, {0: (first,)}, width=WIDTH)
    relabeled = dataclasses.replace(relabeled, schema_version="prism_u2_observation_batch_v1")
    with pytest.raises(ValueError, match="observation batch storage changed"):
        relabeled.verify()


def test_digest_binds_layout_and_shapes_but_not_live_row_values():
    text = text_pack(sample(0), sample(1))
    digest = insert_observations(text, {0: (observation(2, seed=1),)}, width=WIDTH).digest
    same = insert_observations(text, {0: (observation(2, seed=9),)}, width=WIDTH).digest
    assert same == digest  # values are live: bindings and the forward check them
    for changed in (
        {0: (observation(2, seed=1, source="image"),)},
        {0: (observation(3, seed=1),)},
        {1: (observation(2, seed=1),)},
        {0: (observation(2, seed=1, dtype=torch.float64),)},
        {0: (observation(1, seed=1), observation(1, seed=2))},
    ):
        assert insert_observations(text, changed, width=WIDTH).digest != digest
    wider = {0: (observation(2, seed=1, width=WIDTH + 1),)}
    assert insert_observations(text, wider, width=WIDTH + 1).digest != digest


# Imports stay light.


def test_importing_the_batch_module_loads_no_backend_adapter_or_model_code():
    script = """
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        import src.data.diffusion_batch_v2  # noqa: F401

        print(json.dumps(sorted(sys.modules)))
    """
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(script), str(ROOT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout.splitlines()[-1]))
    assert {"src.data.diffusion_batch", "src.backends.execution"} <= loaded  # the probe sees
    for heavy in (
        "transformers",
        "src.backends.u2_native",
        "src.backends.u2_adapter",
        "src.backends.u2_observations",
        "src.model",
        "src.config",
        "src.train",
    ):
        assert heavy not in loaded, heavy
    assert not any(
        name.startswith(("src.backends.nemotron", "src.backends.olmo")) for name in loaded
    )
