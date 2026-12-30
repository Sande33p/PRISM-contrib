"""PRISM-owned crystal readout queries for one diffusion backbone (PR 15).

PR #21's OLMo route reads the ALM Edit conditioning from eight tokenizer rows,
``[atoms_0]`` .. ``[atoms_7]`` (IDs 50298-50305), appended after the prompt.
The diffusion backbones keep their vocabularies: no tokenizer rows are added
and no embedding table is resized. Instead an :class:`AtomsQueryTable` owns a
trainable ``[8, W]`` table, one per selected backbone, whose rows are inserted
directly as input embeddings at the eight readout positions.

Each query row has a *metadata ID*: an integer outside the backbone's
vocabulary that marks the row in ``DecoderCondition.token_ids`` only, so the
pinned :class:`~src.connectors.sequence.TokenIdReadout` can find it. Metadata
IDs never reach a tokenizer, an embedding lookup, a language loss or a
sampler. Because every metadata ID is at least the backbone's embedding row
count, an embedding lookup of one fails loudly, and
:meth:`AtomsQueryTable.check_vocabulary_ids` and
:meth:`AtomsQueryTable.guard_embedding` make the rule checkable before a
lookup, a loss or a decode. OLMo's IDs 50298-50305 stay local to the existing
route: a table refuses them even where they would lie outside a small
vocabulary.

The mapping (backend, vocabulary bound and the eight IDs) and the query
weights live in the module's state dict and are validated when loaded.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Final

import torch
from torch import Tensor, nn

from .sequence import TokenIdReadout

#: Number of crystal readout queries (PR #21's ``[atoms_0..7]``).
ATOMS_QUERY_COUNT: Final = 8

#: PR #21's labels for the eight queries, in readout order.
ATOMS_QUERY_NAMES: Final = tuple(f"[atoms_{index}]" for index in range(ATOMS_QUERY_COUNT))

#: OLMo tokenizer IDs of ``[atoms_0..7]`` on the PR #21 AR route; never reused.
OLMO_ATOMS_TOKEN_IDS: Final = tuple(range(50298, 50298 + ATOMS_QUERY_COUNT))

#: Valid states read before the first query (the pinned ``context_tokens``).
CRYSTAL_CONTEXT_ROWS: Final = 128

#: Registered backends a query table serves; mirrors the values of
#: :data:`src.decoders.task_routes.BACKEND_REGISTRY_NAMES` (checked by tests)
#: without importing the decoder package.
QUERY_TABLE_BACKENDS: Final = ("u2_native", "nemotron_diffusion")

_INT64_MAX = 2**63 - 1


class QueryMarkerError(ValueError):
    """Raised for malformed query markers or a metadata ID outside its rows."""


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}")
    return value


def allocate_query_ids(vocab_size: int) -> tuple[int, ...]:
    """Return the default eight metadata IDs for a vocabulary of ``vocab_size`` rows.

    The IDs are the eight consecutive integers from ``vocab_size``, moved past
    OLMo's reserved range when they would overlap it.
    """
    start = _positive_int(vocab_size, "vocab_size")
    low, high = OLMO_ATOMS_TOKEN_IDS[0], OLMO_ATOMS_TOKEN_IDS[-1] + 1
    if start < high and start + ATOMS_QUERY_COUNT > low:
        start = high
    return tuple(range(start, start + ATOMS_QUERY_COUNT))


def validate_query_ids(ids: Sequence[int], *, vocab_size: int) -> tuple[int, ...]:
    """Check a metadata ID mapping and return it as a tuple.

    Raises:
        QueryMarkerError: unless ``ids`` holds eight distinct integers, each
            at least ``vocab_size``, representable in int64 and outside OLMo's
            reserved IDs.
    """
    vocab_size = _positive_int(vocab_size, "vocab_size")
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
        raise QueryMarkerError("query IDs must be a sequence of integers")
    values = tuple(ids)
    if len(values) != ATOMS_QUERY_COUNT:
        raise QueryMarkerError(
            f"a query table needs exactly {ATOMS_QUERY_COUNT} IDs; got {len(values)}"
        )
    for value in values:
        if type(value) is not int or not vocab_size <= value <= _INT64_MAX:
            raise QueryMarkerError(
                f"query ID {value!r} must be an integer outside the vocabulary "
                f"(>= {vocab_size}) and within int64"
            )
        if value in OLMO_ATOMS_TOKEN_IDS:
            raise QueryMarkerError(
                f"query ID {value} is one of OLMo's [atoms_k] IDs "
                f"{OLMO_ATOMS_TOKEN_IDS[0]}-{OLMO_ATOMS_TOKEN_IDS[-1]}, which stay local "
                "to the PR #21 route"
            )
    if len(set(values)) != len(values):
        raise QueryMarkerError(f"query IDs must be distinct; got {list(values)}")
    return values


class AtomsQueryTable(nn.Module):
    """Trainable ``[8, W]`` crystal readout queries for one backbone.

    Args:
        backend: Registered backend name (:data:`QUERY_TABLE_BACKENDS`).
        vocab_size: The backbone's embedding row count; every metadata ID is
            at least this, so no ID can index the embedding table.
        width: Query width ``W``, the backbone's input embedding width.
        ids: Optional explicit metadata IDs (validated); defaults to
            :func:`allocate_query_ids`.
        init_std: Standard deviation of the normal initialization.
        generator: Optional seeded generator for the initialization.
        dtype: Parameter dtype.
        device: Parameter device.

    The state dict holds ``weight`` and three integer buffers, ``query_ids``,
    ``vocab_bound`` and ``backend_index``, so the mapping is saved and
    restored with the weights. Loading refuses a mapping for another backend
    or vocabulary, or a malformed one, before anything is copied.
    """

    query_ids: Tensor
    vocab_bound: Tensor
    backend_index: Tensor

    def __init__(
        self,
        *,
        backend: str,
        vocab_size: int,
        width: int,
        ids: Sequence[int] | None = None,
        init_std: float = 0.02,
        generator: torch.Generator | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if backend not in QUERY_TABLE_BACKENDS:
            raise ValueError(
                f"backend must be one of {list(QUERY_TABLE_BACKENDS)}; got {backend!r} "
                "(the OLMo AR route keeps its own [atoms_k] tokenizer rows)"
            )
        vocab_size = _positive_int(vocab_size, "vocab_size")
        width = _positive_int(width, "width")
        if (
            isinstance(init_std, bool)
            or not isinstance(init_std, (int, float))
            or not math.isfinite(init_std)
            or init_std <= 0
        ):
            raise ValueError(f"init_std must be a finite positive number; got {init_std!r}")
        mapping = (
            allocate_query_ids(vocab_size)
            if ids is None
            else validate_query_ids(ids, vocab_size=vocab_size)
        )
        self.backend = backend
        self.width = width
        self.weight = nn.Parameter(
            torch.empty(ATOMS_QUERY_COUNT, width, dtype=dtype, device=device)
        )
        with torch.no_grad():
            self.weight.normal_(0.0, float(init_std), generator=generator)
        self.register_buffer("query_ids", torch.tensor(mapping, dtype=torch.long, device=device))
        self.register_buffer(
            "vocab_bound", torch.tensor(vocab_size, dtype=torch.long, device=device)
        )
        self.register_buffer(
            "backend_index",
            torch.tensor(QUERY_TABLE_BACKENDS.index(backend), dtype=torch.long, device=device),
        )

    # -- mapping -----------------------------------------------------------

    @property
    def ids(self) -> tuple[int, ...]:
        """Return the eight metadata IDs in readout order."""
        return tuple(int(value) for value in self.query_ids.tolist())

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary bound the IDs lie outside of."""
        return int(self.vocab_bound)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return PR #21's labels of the eight queries, in readout order."""
        return ATOMS_QUERY_NAMES

    @property
    def num_queries(self) -> int:
        """Return the number of query rows an admission check must count (8)."""
        return ATOMS_QUERY_COUNT

    def extra_repr(self) -> str:
        """Describe the backend, vocabulary bound and mapping."""
        return f"backend={self.backend!r}, vocab_size={self.vocab_size}, ids={list(self.ids)}"

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        problem = self._loaded_mapping_problem(state_dict, prefix)
        if problem is not None:
            # Copy nothing of this module, so a refused load leaves it intact.
            error_msgs.append(f"{type(self).__name__}: {problem}")
            return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _loaded_mapping_problem(self, state_dict: dict[str, Any], prefix: str) -> str | None:
        backend = state_dict.get(prefix + "backend_index")
        if backend is not None:
            if not isinstance(backend, Tensor) or backend.numel() != 1:
                return "backend_index must be a one-element tensor"
            if int(backend) != int(self.backend_index):
                return (
                    f"the saved mapping belongs to backend index {int(backend)}; this table "
                    f"serves {self.backend!r}"
                )
        bound = state_dict.get(prefix + "vocab_bound")
        if bound is not None:
            if not isinstance(bound, Tensor) or bound.numel() != 1:
                return "vocab_bound must be a one-element tensor"
            if int(bound) != self.vocab_size:
                return (
                    f"the saved mapping is for a vocabulary of {int(bound)} rows; this "
                    f"backbone has {self.vocab_size}"
                )
        ids = state_dict.get(prefix + "query_ids")
        if ids is not None:
            if not isinstance(ids, Tensor) or ids.dtype != torch.long or ids.ndim != 1:
                return "query_ids must be a one-dimensional int64 tensor"
            try:
                validate_query_ids(ids.tolist(), vocab_size=self.vocab_size)
            except QueryMarkerError as error:
                return f"refusing the saved query IDs: {error}"
        return None

    # -- embeddings and readout ---------------------------------------------

    def embeddings(self, dtype: torch.dtype | None = None) -> Tensor:
        """Return the live ``[8, W]`` query rows to insert (cast, never detached)."""
        return self.weight if dtype is None or dtype == self.weight.dtype else self.weight.to(dtype)

    def readout_config(self, context_tokens: int = CRYSTAL_CONTEXT_ROWS) -> dict[str, Any]:
        """Return the ``readout`` mapping for ``CrystalDecoder(readout=...)``."""
        return {
            "positions": "token_ids",
            "token_ids": list(self.ids),
            "context_tokens": context_tokens,
        }

    def readout(
        self, context_tokens: int = CRYSTAL_CONTEXT_ROWS, *, d_model: int | None = None
    ) -> TokenIdReadout:
        """Return the pinned ``TokenIdReadout`` configured with this mapping."""
        return TokenIdReadout(
            self.width if d_model is None else d_model, list(self.ids), context_tokens
        )

    # -- metadata ID checks -------------------------------------------------

    def is_metadata(self, token_ids: Tensor) -> Tensor:
        """Return a bool mask of the positions holding one of the eight metadata IDs."""
        wanted = self.query_ids.to(token_ids.device)
        return token_ids.unsqueeze(-1).eq(wanted).any(dim=-1)

    def check_vocabulary_ids(
        self, token_ids: Tensor, *, where: str, sentinels: Sequence[int] = ()
    ) -> None:
        """Refuse any ID outside ``[0, vocab_size)`` other than the given sentinels.

        Call this on every tensor bound for a tokenizer decode, an embedding
        lookup, a language-loss label or a sampler. Metadata IDs always fail.

        Raises:
            QueryMarkerError: if an ID is a metadata ID or otherwise out of range.
        """
        if not isinstance(token_ids, Tensor) or token_ids.dtype != torch.long:
            raise QueryMarkerError(f"{where}: token IDs must be an int64 tensor")
        if not token_ids.numel():
            return
        if bool(self.is_metadata(token_ids).any()):
            raise QueryMarkerError(
                f"{where}: a crystal query metadata ID would reach a vocabulary consumer"
            )
        allowed = (token_ids >= 0) & (token_ids < self.vocab_size)
        for sentinel in sentinels:
            allowed |= token_ids == sentinel
        if not bool(allowed.all()):
            bad = int(token_ids[~allowed].flatten()[0])
            raise QueryMarkerError(f"{where}: token ID {bad} is outside the vocabulary")

    def guard_embedding(
        self, embed_tokens: Callable[[Tensor], Tensor]
    ) -> Callable[[Tensor], Tensor]:
        """Wrap an embedding lookup so a metadata or out-of-vocabulary ID never reaches it."""

        def guarded(token_ids: Tensor) -> Tensor:
            self.check_vocabulary_ids(token_ids, where="embedding lookup")
            return embed_tokens(token_ids)

        return guarded

    def locate(self, token_ids: Tensor, valid: Tensor, *, final: bool = True) -> Tensor:
        """Return the ``[B, 8]`` query positions after checking every marker.

        Each example must hold each metadata ID exactly once, on a valid row,
        in readout order and on consecutive rows; with ``final`` (the default)
        the eight rows must also be the example's last valid rows. Padding and
        invalid rows must not carry a metadata ID.

        Raises:
            QueryMarkerError: for a missing, duplicate, reordered, forged,
                truncated or displaced marker.
        """
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise QueryMarkerError("token_ids must be an int64 [B, L] tensor")
        if valid.shape != token_ids.shape or valid.dtype != torch.bool:
            raise QueryMarkerError("valid must be a bool [B, L] tensor matching token_ids")
        wanted = self.query_ids.to(token_ids.device)
        hits = token_ids.unsqueeze(-1).eq(wanted)
        if bool((hits.any(dim=-1) & ~valid).any()):
            raise QueryMarkerError("a metadata ID sits on an invalid or padded row")
        outside = (token_ids >= self.vocab_size) & ~hits.any(dim=-1) & valid
        if bool(outside.any()):
            bad = int(token_ids[outside][0])
            raise QueryMarkerError(
                f"forged marker: ID {bad} is outside the vocabulary but is not one of "
                f"this table's IDs {list(self.ids)}"
            )
        counts = hits.sum(dim=1)
        if bool((counts == 0).any()):
            row, query = (int(i) for i in torch.nonzero(counts == 0)[0])
            raise QueryMarkerError(
                f"example {row} is missing query {ATOMS_QUERY_NAMES[query]} (missing or truncated)"
            )
        if bool((counts > 1).any()):
            row, query = (int(i) for i in torch.nonzero(counts > 1)[0])
            raise QueryMarkerError(f"example {row} repeats query {ATOMS_QUERY_NAMES[query]}")
        positions = hits.long().argmax(dim=1)
        steps = positions[:, 1:] - positions[:, :-1]
        if bool((steps <= 0).any()):
            raise QueryMarkerError("queries are reordered: they must follow readout order")
        if bool((steps != 1).any()):
            raise QueryMarkerError("queries must occupy consecutive rows")
        if final:
            index = torch.arange(token_ids.shape[1], device=token_ids.device).expand_as(valid)
            last = index.masked_fill(~valid, -1).max(dim=1).values
            if bool((positions[:, -1] != last).any()):
                raise QueryMarkerError(
                    "the eight queries must be the last valid rows, appended after the prompt"
                )
        return positions


__all__ = (
    "ATOMS_QUERY_COUNT",
    "ATOMS_QUERY_NAMES",
    "CRYSTAL_CONTEXT_ROWS",
    "OLMO_ATOMS_TOKEN_IDS",
    "QUERY_TABLE_BACKENDS",
    "AtomsQueryTable",
    "QueryMarkerError",
    "allocate_query_ids",
    "validate_query_ids",
)
