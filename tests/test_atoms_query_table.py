"""Tests for the PRISM-owned crystal query table (PR 15)."""

from __future__ import annotations

import pytest
import torch
from src.connectors.query_table import (
    ATOMS_QUERY_COUNT,
    OLMO_ATOMS_TOKEN_IDS,
    QUERY_TABLE_BACKENDS,
    AtomsQueryTable,
    QueryMarkerError,
    allocate_query_ids,
    validate_query_ids,
)
from src.connectors.sequence import TokenIdReadout
from src.decoders.task_routes import BACKEND_REGISTRY_NAMES

pytestmark = pytest.mark.unit

VOCAB = 100
WIDTH = 6


def _table(vocab: int = VOCAB, backend: str = "u2_native", **kw) -> AtomsQueryTable:
    return AtomsQueryTable(
        backend=backend,
        vocab_size=vocab,
        width=WIDTH,
        generator=torch.Generator().manual_seed(0),
        **kw,
    )


def _tokens(table: AtomsQueryTable, prefix: int = 3, pad: int = 0):
    ids = [1] * prefix + list(table.ids) + [-1] * pad
    valid = [True] * (prefix + 8) + [False] * pad
    return (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([valid], dtype=torch.bool),
    )


def test_backends_match_task_routes() -> None:
    assert set(QUERY_TABLE_BACKENDS) == set(BACKEND_REGISTRY_NAMES.values())


def test_ids_distinct_outside_vocab_and_olmo() -> None:
    table = _table(VOCAB)
    assert len(set(table.ids)) == 8
    assert min(table.ids) >= VOCAB
    assert not set(table.ids) & set(OLMO_ATOMS_TOKEN_IDS)
    # A vocabulary that would collide with OLMo's range skips past it.
    skipped = allocate_query_ids(50290)
    assert not set(skipped) & set(OLMO_ATOMS_TOKEN_IDS)
    assert table.num_queries == ATOMS_QUERY_COUNT == 8
    assert tuple(table.weight.shape) == (8, WIDTH)


def test_olmo_ids_refused_on_another_backbone() -> None:
    with pytest.raises(QueryMarkerError, match="OLMo"):
        validate_query_ids(list(OLMO_ATOMS_TOKEN_IDS), vocab_size=10)
    with pytest.raises(QueryMarkerError):
        _table(10, ids=list(OLMO_ATOMS_TOKEN_IDS))
    with pytest.raises(ValueError, match="backend"):
        AtomsQueryTable(backend="olmo", vocab_size=VOCAB, width=WIDTH)


@pytest.mark.parametrize(
    "ids",
    [
        list(range(100, 107)),  # truncated
        [100] * 8,  # duplicate
        [99, *range(101, 108)],  # inside the vocabulary
        [True, *range(101, 108)],  # bool is not an ID
        [-1, *range(101, 108)],
    ],
)
def test_bad_explicit_ids_refused(ids) -> None:
    with pytest.raises(QueryMarkerError):
        validate_query_ids(ids, vocab_size=VOCAB)


def test_locate_accepts_valid_markers_and_padding() -> None:
    table = _table()
    ids, valid = _tokens(table, prefix=5, pad=3)
    assert table.locate(ids, valid).tolist() == [list(range(5, 13))]


def test_locate_refuses_bad_markers() -> None:
    table = _table()
    ids, valid = _tokens(table)
    missing = ids.clone()
    missing[0, 4] = 1
    with pytest.raises(QueryMarkerError, match="missing"):
        table.locate(missing, valid)
    dup = ids.clone()
    dup[0, 0] = dup[0, 5]
    with pytest.raises(QueryMarkerError, match="repeats"):
        table.locate(dup, valid)
    swapped = ids.clone()
    swapped[0, 3], swapped[0, 4] = int(ids[0, 4]), int(ids[0, 3])
    with pytest.raises(QueryMarkerError, match="reordered"):
        table.locate(swapped, valid)
    forged = ids.clone()
    forged[0, 0] = max(table.ids) + 5
    with pytest.raises(QueryMarkerError, match="forged"):
        table.locate(forged, valid)
    truncated_ids, truncated_valid = ids[:, :-1], valid[:, :-1]
    with pytest.raises(QueryMarkerError, match="missing"):
        table.locate(truncated_ids, truncated_valid)
    gap = torch.cat((ids[:, :5], torch.tensor([[1]]), ids[:, 5:]), dim=1)
    gap_valid = torch.ones_like(gap, dtype=torch.bool)
    with pytest.raises(QueryMarkerError, match="consecutive"):
        table.locate(gap, gap_valid)
    trailing = torch.cat((ids, torch.tensor([[1]])), dim=1)
    with pytest.raises(QueryMarkerError, match="last valid"):
        table.locate(trailing, torch.ones_like(trailing, dtype=torch.bool))
    invalid_row = valid.clone()
    invalid_row[0, 5] = False
    with pytest.raises(QueryMarkerError, match="invalid or padded"):
        table.locate(ids, invalid_row)


def test_metadata_ids_never_reach_vocabulary_consumers() -> None:
    table = _table()
    calls: list[int] = []

    def lookup(ids: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return torch.zeros(ids.shape[0], WIDTH)

    guarded = table.guard_embedding(lookup)
    guarded(torch.tensor([0, 5, VOCAB - 1]))
    assert len(calls) == 1
    with pytest.raises(QueryMarkerError, match="metadata ID"):
        guarded(torch.tensor([3, table.ids[2]]))
    with pytest.raises(QueryMarkerError, match="outside the vocabulary"):
        guarded(torch.tensor([VOCAB + 40]))
    with pytest.raises(QueryMarkerError):
        guarded(torch.tensor([-1]))
    assert len(calls) == 1  # refusals never reached the lookup
    table.check_vocabulary_ids(torch.tensor([-100, 3]), where="loss", sentinels=(-100,))
    with pytest.raises(QueryMarkerError):
        table.check_vocabulary_ids(torch.tensor(list(table.ids)), where="sampler")
    with pytest.raises(IndexError):
        torch.nn.Embedding(VOCAB, WIDTH)(torch.tensor(table.ids))


def test_state_dict_round_trip_and_refusals() -> None:
    table = _table()
    with torch.no_grad():
        table.weight.add_(1.0)
    saved = {k: v.clone() for k, v in table.state_dict().items()}
    assert {"weight", "query_ids", "vocab_bound", "backend_index"} <= set(saved)
    fresh = _table()
    fresh.load_state_dict(saved)
    assert torch.equal(fresh.weight, table.weight)
    assert fresh.ids == table.ids

    other_vocab = _table(VOCAB + 7)
    before = other_vocab.weight.detach().clone()
    with pytest.raises(RuntimeError, match="vocabulary"):
        other_vocab.load_state_dict(saved)
    assert torch.equal(other_vocab.weight, before)
    with pytest.raises(RuntimeError, match="backend"):
        _table(backend="nemotron_diffusion").load_state_dict(saved)
    forged = {k: v.clone() for k, v in saved.items()}
    forged["query_ids"][3] = forged["query_ids"][2]
    with pytest.raises(RuntimeError, match="distinct"):
        _table().load_state_dict(forged)
    olmo = {k: v.clone() for k, v in saved.items()}
    olmo["query_ids"] = torch.tensor(OLMO_ATOMS_TOKEN_IDS)
    with pytest.raises(RuntimeError, match="OLMo"):
        _table(10).load_state_dict({**olmo, "vocab_bound": torch.tensor(10)})


def test_readout_is_the_pinned_token_id_readout() -> None:
    table = _table()
    readout = table.readout()
    assert isinstance(readout, TokenIdReadout)
    assert readout.token_ids == table.ids
    assert readout.context_tokens == 128
    assert table.readout_config()["token_ids"] == list(table.ids)


def test_gradients_reach_the_table_without_detach() -> None:
    table = _table()
    rows = table.embeddings()
    assert rows is table.weight
    (rows * 2).sum().backward()
    assert table.weight.grad is not None
    assert bool((table.weight.grad == 2).all())
    cast = table.embeddings(torch.float64)
    assert cast.requires_grad and cast.dtype == torch.float64
