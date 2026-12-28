"""Native continuous-prefix U2 text backend: admission, forward and sampling.

Nothing here loads checkpoints, imports encoders, extracts data, selects a
backend or registers a factory. Callers inject a :class:`BoundCheckpoint`
(strictly loaded by ``u2_checkpoint``), a :class:`U2ContinuousProjector` and
frozen-encoder features; this module validates, composes and records.

The gradient path is a separate functional composition over the bound
model's own parameters. It never calls the bound modules' ``forward``, never
switches them to training mode, installs no hooks and replaces no modules, so
``BoundCheckpoint.verify_binding`` stays meaningful around every operation.
Source map (InternLumina-U2 ``70f21c1df8fa26e514df26ba31bc061be8d3d018``,
``models/internluminau2/modeling_internluminau2.py``):

* ``_rms_norm``: ``LLaDA2MoeRMSNorm.forward``, lines 179-184.
* ``_rotary``: ``LLaDA2MoeRotaryEmbedding.forward``, lines 208-221 (``default``
  rope only; the source's ``no_grad`` is moot because no input needs grad).
* ``_rotate_half`` and ``_apply_rotary``: lines 225 and 233.
* ``_mlp``: ``LLaDA2MoeMLP.forward``, lines 283-288 (no Liger branch).
* ``_route``: ``LLaDA2MoeGate.group_limited_topk`` and ``forward``, lines
  313-353. Only the integer top-k indices are taken from selection; no
  derivative passes through it. Derivatives flow through the gathered scores
  (the routing weights) and the expert outputs, with no ``detach`` or
  ``no_grad`` anywhere after projection.
* ``_moe``: ``LLaDA2MoeSparseMoeBlock._forward``, lines 459-479, with the
  ``moe_infer`` grouping of lines 488-519 rewritten out of place and outside
  ``no_grad``. Diagnostic expert-count tracking is omitted.
* ``_repeat_kv``: line 523.
* ``_attention``: ``LLaDA2MoeSdpaAttention.forward``, lines 794-890 (no
  segmented path, dropout zero, ``is_causal`` false with an explicit mask).
* ``_decoder_layer``: ``LLaDA2MoeDecoderLayer.forward``, lines 1034-1057.
* ``_run_backbone``: ``LLaDA2MoeModel.forward`` text embedding (line 1327),
  rotary (line 1577), layer loop and final norm (line 1624).
* Selected logits: ``LLaDA2MoeModelLM.forward`` ``infer_mmu`` branch, lines
  2011-2024: type-3 rows that are not clean, with no causal shift.

Not used: the hidden-state returns (lines 1640-1642 and 2064-2068), the
permissive position padding (lines 1360-1377), packed or fused experts,
MoE training mode and the segmented attention path.
"""

import copy
import dataclasses
import functools
import hashlib
import json
import math
import sys
import threading
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.diffusion_batch import (
    IGNORE_INDEX,
    MAX_COMPILED_POSITIONS,
    SCHEDULE_VERSION,
    BatchSpan,
    DenoiseBatch,
    OriginalPosition,
    TextTokenContract,
    TextTurn,
    _prepare_turn,
)
from ..data.diffusion_batch import SCHEMA_VERSION as TEXT_BATCH_SCHEMA
from ..modules import projector as _projector_module
from ..modules.projector import (
    U2_FEATURE_DIM,
    U2_HIDDEN_SIZE,
    U2_PROJECTOR_SCHEMA,
    U2ContinuousProjector,
    autocast_off,
    check_u2_projector,
)
from ..objectives.masked_categorical import (
    GLOBAL_POLICY,
    REFERENCE_POLICY,
    ReductionResult,
    masked_categorical_sums,
    reduce_masked_categorical,
)
from ..sampling import block_diffusion as _sampler_module
from ..sampling.block_diffusion import SamplerTokens, StepInputs, generate_blocks
from .text_contracts import RuntimeIdentity, TextRequest, TextResult
from .u2_checkpoint import BoundCheckpoint, tensor_hash, validate_split_model
from .u2_reference import (
    ExecutionControl,
    LedgerCapacityError,
    RequestConflictError,
    RequestInProgressError,
    U2ReferenceAdapter,
)
from .u2_text_renderer import EXPECTED_SPECIAL_TOKEN_IDS, SOURCE_REVISION

PREFIX_SCHEMA = "prism_u2_continuous_prefix_v1"
NATIVE_CONFIG_SCHEMA = "prism_u2_native_config_v1"
NATIVE_BATCH_SCHEMA = "prism_u2_native_batch_v1"
NATIVE_LOGITS_SCHEMA = "prism_u2_native_logits_v1"
NATIVE_REQUEST_SCHEMA = "prism_u2_native_request_v1"
NATIVE_IMPLEMENTATION = "prism_u2_native_functional_v1"
MASK_VERSION = "u2_text_observation_prefix_v1"
LAYOUT_VERSION = "u2_prefix_before_sample_text_v1"
FORK_BASE_REVISION = "be18440a0737fd72ca44107c504a6c8e0e900f89"
PINNED_MODEL_CLASS = "models.internluminau2.modeling_internluminau2.LLaDA2MoeModelLM"
PINNED_RUNTIME_ID = "strict-local-u2-v1"
MAX_PREFIX_ROWS = 273
MAX_PACK_PREFIX_ROWS = 768
MAX_PROVENANCE_BYTES = 64 * 1024
MAX_REQUEST_PREFIX_BYTES = 2 * 1024 * 1024
MAX_ADAPTER_PREFIX_BYTES = 128 * 1024 * 1024
MAX_ENTRIES = 128
_HASH_ROWS = 16
PROFILES = ("u2_split_v1", "synthetic")
PROVENANCE_FIELDS = (
    "modality",
    "source_revision",
    "source_digest",
    "encoder_revision",
    "encoder_digest",
    "codec_revision",
    "codec_digest",
)
FEATURE_IDENTITY_FIELDS = (
    "modality",
    "encoder_revision",
    "encoder_digest",
    "codec_revision",
    "codec_digest",
)
FEATURE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
SYNTHETIC_DTYPES = (torch.float32, torch.float64, torch.bfloat16)
_SPLIT_DIMENSIONS = {
    "num_hidden_layers": 20,
    "hidden_size": 2048,
    "intermediate_size": 5120,
    "moe_intermediate_size": 512,
    "num_experts": 256,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
    "max_position_embeddings": 16384,
    "vocab_size": 157184,
    "num_codebooks": 8,
}
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_TEXT_FIELDS: dict[str, torch.dtype] = {
    "input_ids": torch.long,
    "labels": torch.long,
    "valid_mask": torch.bool,
    "sample_ids": torch.long,
    "turn_ids": torch.long,
    "type_ids": torch.long,
    "block_ids": torch.long,
    "position_ids": torch.long,
    "is_clean": torch.bool,
    "corruption_mask": torch.bool,
    "supervision_mask": torch.bool,
    "loss_weights": torch.float32,
    "original_position_ids": torch.long,
}
_NATIVE_FIELDS: dict[str, torch.dtype] = {**_TEXT_FIELDS, "prefix_mask": torch.bool}


def _check_int(value: object, name: str, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _json_default(value: object) -> object:
    if isinstance(value, Path | torch.dtype | torch.device):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, set | frozenset):
        return sorted(value, key=repr)
    raise TypeError(f"{type(value).__name__} is not canonical JSON")


def _canonical(value: object) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=_json_default,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("value is not canonical JSON") from exc


def _json_string_size(text: str) -> int:
    r"""Return ``len(_canonical(text))`` for a string, without building any of it.

    ASCII-only JSON keeps printable ASCII other than ``"`` and ``\`` (1 byte),
    escapes those two and ``\b \f \n \r \t`` in 2 bytes, every other character
    below U+10000 in 6 (``\uXXXX``) and every other one in 12 (a surrogate
    pair), plus 2 quotes. Only one character is read at a time.
    """
    size = len(text) + 2
    if text.isascii() and text.isprintable():
        return size + text.count('"') + text.count("\\")
    for char in text:
        if char in '"\\\b\f\n\r\t':
            size += 1
        elif not " " <= char <= "~":
            size += 5 if ord(char) < 0x10000 else 11
    return size


def _canonical_size(record: Mapping[str, str]) -> int:
    """Return ``len(_canonical(record))`` for a string mapping, without building it."""
    pairs = sum(_json_string_size(k) + _json_string_size(v) + 2 for k, v in record.items())
    return pairs + 1 if record else 2


def _sha256(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return "sha256:" + digest.hexdigest()


def _tensor_bytes(tensor: Tensor) -> bytes:
    data = tensor.detach().to("cpu").contiguous().reshape(-1)
    header = f"{data.dtype}:{tuple(tensor.shape)}:".encode()
    return header + data.view(torch.uint8).numpy().tobytes()


def _bindings(*tensors: Tensor) -> tuple[Any, ...]:
    return tuple(
        (id(t), t.data_ptr(), t._version, tuple(t.shape), t.dtype, t.device) for t in tensors
    )


@functools.cache
def implementation_digest() -> str:
    """Return the digest of the native, sampler and projector source bytes."""
    paths = (Path(__file__), Path(_sampler_module.__file__), Path(_projector_module.__file__))
    return _sha256(*(p.name.encode() + b"\0" + p.read_bytes() for p in paths))


@dataclass(frozen=True)
class NativeConfigV1:
    """Native profile, admitted modalities and resource bounds.

    Bounds default to the native-path ceilings and may only be lowered, for tests.
    ``u2_split_v1`` pins the strict-loaded U2 split model; ``synthetic``
    admits source-named CPU toys for synthetic acceptance only.
    """

    profile: str = "u2_split_v1"
    admitted_modalities: tuple[str, ...] = ("spectrum",)
    max_positions: int = MAX_COMPILED_POSITIONS
    max_prefix_rows: int = MAX_PREFIX_ROWS
    max_pack_prefix_rows: int = MAX_PACK_PREFIX_ROWS
    max_request_prefix_bytes: int = MAX_REQUEST_PREFIX_BYTES
    max_adapter_prefix_bytes: int = MAX_ADAPTER_PREFIX_BYTES
    max_entries: int = MAX_ENTRIES
    schema_version: str = NATIVE_CONFIG_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != NATIVE_CONFIG_SCHEMA:
            raise ValueError("unsupported native config schema")
        if not isinstance(self.profile, str) or self.profile not in PROFILES:
            raise ValueError("profile must be u2_split_v1 or synthetic")
        modalities = self.admitted_modalities
        if (
            not isinstance(modalities, tuple)
            or not modalities
            or len(set(modalities)) != len(modalities)
        ):
            raise ValueError("admitted_modalities must be a nonempty tuple of distinct names")
        for name in modalities:
            if (
                type(name) is not str
                or not name
                or name != name.strip()
                or len(name) > 64
                or "hidden" in name.lower()
            ):
                raise ValueError(
                    "modalities must be short trimmed names; hidden states are excluded"
                )
        for name, ceiling in (
            ("max_positions", MAX_COMPILED_POSITIONS),
            ("max_prefix_rows", MAX_PREFIX_ROWS),
            ("max_pack_prefix_rows", MAX_PACK_PREFIX_ROWS),
            ("max_request_prefix_bytes", MAX_REQUEST_PREFIX_BYTES),
            ("max_adapter_prefix_bytes", MAX_ADAPTER_PREFIX_BYTES),
            ("max_entries", MAX_ENTRIES),
        ):
            _check_int(getattr(self, name), name, 1, ceiling)

    def digest(self) -> str:
        """Return a digest of every configuration field."""
        return _sha256(_canonical(dataclasses.asdict(self)).encode())


@dataclass(frozen=True, eq=False)
class ContinuousPrefixV1:
    """Unprojected frozen-encoder features for one sample; tensors stay caller-owned.

    ``features`` is ``[P, 768]`` FP16/BF16/FP32/FP64 and ``valid`` is bool
    ``[P]``, True for real feature rows (convert encoder pad masks with
    ``~pad``). Nothing is copied until admission. Pass ``None`` instead of a
    prefix to declare a missing modality; an all-invalid prefix is rejected.
    """

    sample_id: int
    features: Tensor
    valid: Tensor
    provenance: Mapping[str, str]
    schema_version: str = PREFIX_SCHEMA


@dataclass(frozen=True, eq=False)
class AdmittedPrefix:
    """Owned, validated CPU snapshot of one prefix's valid rows, in source order."""

    sample_id: int
    features: Tensor
    source_positions: Tensor
    physical_rows: int
    provenance_json: str
    digest: str
    _binding: tuple[Any, ...] = field(repr=False)

    @property
    def rows(self) -> int:
        """Return the number of admitted (valid) rows."""
        return int(self.features.shape[0])

    @property
    def nbytes(self) -> int:
        """Return the stored bytes: features, source map and provenance."""
        return _prefix_nbytes(self.rows, self.features.element_size(), len(self.provenance_json))

    def verify(self, *, full: bool = False) -> None:
        """Reject in-place changes to the owned snapshot; ``full`` re-hashes bytes."""
        if _bindings(self.features, self.source_positions) != self._binding:
            raise ValueError("admitted prefix storage changed")
        if full and self.digest != _prefix_digest(
            self.sample_id,
            self.physical_rows,
            self.features,
            self.source_positions,
            self.provenance_json,
        ):
            raise ValueError("admitted prefix bytes changed")


def _prefix_nbytes(rows: int, element_size: int, provenance_bytes: int) -> int:
    return rows * U2_FEATURE_DIM * element_size + rows * 8 + provenance_bytes


def _scratch_nbytes(physical_rows: int, element_size: int) -> int:
    """Bound the transient storage that admitting one prefix creates, from metadata.

    Per physical row it covers the validity copy (1 byte), a source map (8)
    and 8 more for a copy made to hash it (a CPU map is hashed in place). It
    covers two gathered 16-row feature chunks (a device gather and its CPU
    transfer; the owner's copy moves each gathered chunk straight into its
    charged destination) and one 16-row finiteness mask. It covers four 64 KiB
    provenance payloads: the exact canonical size is checked before any value
    is inspected or serialized, so the encoder's escaped pieces and growing
    output (two to three times a text of at most 64 KiB), and later the text
    with its hashed bytes, fit. The validated record only references the
    caller's strings, and no content check copies a value: the hidden-state
    check lowers 261 characters at a time, and the feature-identity comparison
    re-encodes at most 512. 1 KiB covers headers and index chunks. Retained
    snapshot bytes are charged separately. Interpreter objects (headers, the
    record's table) are not counted.
    """
    chunk = _HASH_ROWS * U2_FEATURE_DIM
    return physical_rows * 17 + 2 * chunk * element_size + chunk + 4 * MAX_PROVENANCE_BYTES + 1024


def _clear_frames(exc: BaseException) -> None:
    """Drop locals of finished frames an escaping exception and its chain keep alive.

    Messages, types and line numbers stay; snapshot tensors and views held
    by helper frames are released before their storage charge is.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


def _prefix_digest(
    sample_id: int,
    physical_rows: int,
    features: Tensor,
    source: Tensor,
    provenance: str,
    *,
    gather: bool = False,
) -> str:
    """Digest compacted rows; with ``gather``, the rows ``features[source]``.

    Rows are hashed in chunks of ``_HASH_ROWS``. The gathered form allocates
    one chunk of rows at a time (plus a CPU copy of it for device features),
    never a whole snapshot; the compacted form reads views of a CPU snapshot.
    Both hash the bytes of one contiguous ``[rows, 768]`` snapshot, so a
    caller's prefix can be compared with an owned one without a full copy;
    :func:`_scratch_nbytes` bounds the chunks the adapter charges for.
    """
    rows = int(source.numel()) if gather else int(features.shape[0])
    header = f"{features.dtype}:{(rows, *features.shape[1:])}:".encode()
    size = len(header) + rows * math.prod(features.shape[1:]) * features.element_size()
    digest = hashlib.sha256()
    for part in (PREFIX_SCHEMA.encode(), str(sample_id).encode(), str(physical_rows).encode()):
        digest.update(len(part).to_bytes(8, "big") + part)
    digest.update(size.to_bytes(8, "big") + header)
    data = features.detach()
    for start in range(0, rows, _HASH_ROWS):
        if gather:
            index = source[start : start + _HASH_ROWS].to(data.device)
            chunk = data.index_select(0, index)
        else:
            chunk = data[start : start + _HASH_ROWS]
        digest.update(chunk.to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().data)
    # The length-prefixed source map and provenance are streamed, not joined
    # into new bytes; a CPU source map is hashed in place.
    positions = source.detach().to("cpu").contiguous().reshape(-1)
    label = f"{positions.dtype}:{tuple(source.shape)}:".encode()
    digest.update((len(label) + positions.numel() * positions.element_size()).to_bytes(8, "big"))
    digest.update(label)
    digest.update(positions.view(torch.uint8).numpy().data)
    encoded = provenance.encode()
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    return "sha256:" + digest.hexdigest()


def _provenance_json(provenance: object, config: NativeConfigV1) -> tuple[str, dict[str, str]]:
    """Validate a provenance mapping; return its canonical JSON and validated record.

    The record only references the caller's strings. Size is checked first:
    the raw count stops the copy loop early, and the exact canonical size
    (escapes take up to 12 bytes per character) is checked before any value
    is inspected or serialized. The content checks copy no value, only short
    windows of one, so an oversized record allocates no text and an admitted
    one allocates only what the scratch allowance covers.
    """
    if not isinstance(provenance, Mapping):
        raise ValueError("prefix provenance must be a mapping of strings")
    record: dict[str, str] = {}
    total = 0
    for key, value in provenance.items():
        if type(key) is not str or type(value) is not str:
            raise ValueError("prefix provenance keys and values must be strings")
        total += len(key) + len(value) + 6
        if total > MAX_PROVENANCE_BYTES:
            raise ValueError("prefix provenance exceeds 64 KiB")
        record[key] = value
    if _canonical_size(record) > MAX_PROVENANCE_BYTES:
        raise ValueError("prefix provenance exceeds 64 KiB")
    # ``isspace`` tells what ``strip`` would leave, without copying the value.
    missing = [name for name in PROVENANCE_FIELDS if not record.get(name) or record[name].isspace()]
    if missing:
        raise ValueError(f"prefix provenance lacks {', '.join(missing)}")
    modality = record["modality"]
    if _mentions_hidden(modality):
        raise ValueError("caller-provided hidden states are not continuous prefixes")
    if modality not in config.admitted_modalities:
        # Admitted names are at most 64 characters; a kept error quotes no more.
        shown = repr(modality[:64]) + ("..." if len(modality) > 64 else "")
        raise ValueError(f"prefix modality {shown} is not admitted")
    return _canonical(record), record


def _mentions_hidden(text: str) -> bool:
    """Return ``"hidden" in text.lower()`` without lowering more than 261 characters at once.

    ``str.lower`` takes 12 scratch bytes per character of a non-ASCII string.
    Only ASCII letters lower to the letters of "hidden" (U+0130 lowers to an
    "i" and a combining dot, which no match can use; a capital sigma looks at
    its neighbours but lowers to a Greek letter), so a match comes from six
    consecutive characters, and windows that overlap by five find every one.
    """
    return any(
        "hidden" in text[start : start + 261].lower() for start in range(0, len(text) or 1, 256)
    )


def _round_trips_to(provided: str, expected: str) -> bool:
    """Return ``json.loads(_canonical(provided)) == expected`` within a few KiB.

    The round trip changes a string only by merging surrogate code-point
    pairs, so it keeps at least half of the characters: a ``provided`` longer
    than twice ``expected`` differs without being encoded, and a shorter one
    is encoded and parsed at no more than 12 bytes per character.
    """
    if len(provided) > 2 * len(expected):
        return False
    return json.loads(_canonical(provided)) == expected


def _prefix_metadata(prefix: object, config: NativeConfigV1) -> tuple[ContinuousPrefixV1, int, int]:
    """Validate type, layout, shape, dtype and devices; allocate nothing.

    Returns the prefix, its physical row count and the feature element size,
    which bound admission scratch before any mask or provenance is created.
    """
    if type(prefix) is not ContinuousPrefixV1 or prefix.schema_version != PREFIX_SCHEMA:
        raise ValueError("prefix must be a ContinuousPrefixV1")
    _check_int(prefix.sample_id, "prefix sample_id")
    features, valid = prefix.features, prefix.valid
    if type(features) is not Tensor or type(valid) is not Tensor:
        raise ValueError("prefix features and validity must be plain tensors")
    if features.layout != torch.strided or valid.layout != torch.strided:
        raise ValueError("prefix tensors must be dense")
    if features.dim() != 2 or features.shape[1] != U2_FEATURE_DIM:
        raise ValueError("prefix features must have shape [P, 768]")
    if features.dtype not in FEATURE_DTYPES:
        raise ValueError("prefix features must be FP16, BF16, FP32 or FP64")
    rows = int(features.shape[0])
    if not 1 <= rows <= config.max_prefix_rows:
        raise ValueError(f"a prefix must have 1 to {config.max_prefix_rows} physical rows")
    if (
        valid.dtype != torch.bool
        or tuple(valid.shape) != (rows,)
        or valid.device != features.device
    ):
        raise ValueError("prefix validity must be a bool [P] tensor on the feature device")
    if features.requires_grad or features.device.type == "meta":
        raise ValueError("prefix features must be materialized frozen-encoder outputs")
    return prefix, rows, features.element_size()


def _precheck_prefix(
    prefix: object, config: NativeConfigV1
) -> tuple[int, Tensor, int, str, dict[str, str]]:
    """Validate metadata, then mask and provenance, without copying features.

    Returns the physical rows, the validity copy, the valid rows, the
    canonical provenance and its validated record (the caller's strings).
    """
    checked, rows, _ = _prefix_metadata(prefix, config)
    provenance, record = _provenance_json(checked.provenance, config)
    mask = checked.valid.detach().to("cpu", copy=True)
    count = int(mask.sum())
    if count == 0:
        raise ValueError("a supplied prefix with no valid rows is rejected; pass None instead")
    return rows, mask, count, provenance, record


def _snapshot_prefix(
    prefix: ContinuousPrefixV1, rows: int, mask: Tensor, provenance: str
) -> AdmittedPrefix:
    """Copy the valid rows into one owned CPU destination, 16 rows at a time.

    Besides the destination and the source map, which the snapshot charge
    covers, at most one gathered 16-row chunk on the feature device (with its
    index) or one 16-row finiteness mask is live at once, so a device gather
    never coexists with a full CPU copy. On failure the partial destination
    and chunk stay in this frame, for the caller's frame cleanup.
    """
    source = mask.nonzero().flatten().contiguous()
    features = prefix.features.detach()
    count = int(source.numel())
    owned = torch.empty((count, U2_FEATURE_DIM), dtype=features.dtype, device="cpu")
    for start in range(0, count, _HASH_ROWS):
        index = source[start : start + _HASH_ROWS].to(features.device)
        owned[start : start + _HASH_ROWS].copy_(features.index_select(0, index))
    # Finiteness is checked a chunk at a time, so its scratch stays bounded.
    for start in range(0, count, _HASH_ROWS):
        if not bool(torch.isfinite(owned[start : start + _HASH_ROWS]).all()):
            raise ValueError("valid prefix features must be finite")
    digest = _prefix_digest(prefix.sample_id, rows, owned, source, provenance)
    return AdmittedPrefix(
        prefix.sample_id, owned, source, rows, provenance, digest, _bindings(owned, source)
    )


def admit_prefix(
    prefix: ContinuousPrefixV1, config: NativeConfigV1, *, byte_limit: int | None = None
) -> AdmittedPrefix:
    """Validate a prefix, then copy only its valid rows into an owned snapshot.

    Physical rows and provenance size are bounded before any copy or hash.
    ``byte_limit`` bounds the stored snapshot (the adapter passes the
    per-request bound); training packs are bounded by row counts instead.
    """
    if type(config) is not NativeConfigV1:
        raise ValueError("config must be a NativeConfigV1")
    rows, mask, count, provenance, _ = _precheck_prefix(prefix, config)
    if byte_limit is not None and byte_limit < _prefix_nbytes(
        count, prefix.features.element_size(), len(provenance)
    ):
        raise ValueError("prefix exceeds the per-request storage bound")
    return _snapshot_prefix(prefix, rows, mask, provenance)


def split_prefix_batch(
    features: Tensor,
    valid: Tensor,
    sample_ids: Sequence[int],
    provenance: Sequence[Mapping[str, str]],
) -> dict[int, ContinuousPrefixV1]:
    """Split batched ``[B, P, 768]`` encoder output into per-sample prefixes.

    The returned prefixes are views; admission copies only their valid rows.
    """
    if type(features) is not Tensor or features.dim() != 3:
        raise ValueError("batched prefix features must have shape [B, P, 768]")
    if type(valid) is not Tensor or tuple(valid.shape) != tuple(features.shape[:2]):
        raise ValueError("batched prefix validity must have shape [B, P]")
    ids, records = tuple(sample_ids), tuple(provenance)
    if len(ids) != features.shape[0] or len(records) != len(ids):
        raise ValueError("one sample ID and provenance record are needed per batch row")
    if len(set(ids)) != len(ids):
        raise ValueError("batched prefix sample IDs must be unique")
    for sample_id in ids:
        _check_int(sample_id, "prefix sample_id")
    return {
        sample_id: ContinuousPrefixV1(sample_id, features[i], valid[i], records[i])
        for i, sample_id in enumerate(ids)
    }


@dataclass(frozen=True)
class PrefixSpan:
    """Native rows ``[start, stop)`` holding one sample's compacted prefix."""

    sample_id: int
    start: int
    stop: int
    physical_rows: int
    digest: str


@dataclass(frozen=True, eq=False)
class NativeBatchV1:
    """Owned native pack: per sample, its compacted prefix rows, then its text rows.

    Metadata tensors are 1-D over ``S`` native rows (CPU). Prefix rows carry
    input ``-1``, label ``IGNORE_INDEX``, weight zero, type 1, block and turn
    ``-1`` and positions ``0..P_s-1``; they are clean and never corrupted or
    supervised. Text rows keep their text-batch values except positions, shifted
    once by ``P_s``; padding rows are unchanged and last. ``allowed`` is the bool
    attention relation: its text submatrix is the text batch's
    ``attention_allowed()``, valid rows may also read their own sample's prefix,
    and prefix rows never read text. ``text_rows`` maps each text-batch row to
    its native row.
    """

    input_ids: Tensor
    labels: Tensor
    valid_mask: Tensor
    sample_ids: Tensor
    turn_ids: Tensor
    type_ids: Tensor
    block_ids: Tensor
    position_ids: Tensor
    is_clean: Tensor
    corruption_mask: Tensor
    supervision_mask: Tensor
    loss_weights: Tensor
    original_position_ids: Tensor
    prefix_mask: Tensor
    text_rows: Tensor
    prefix_rows: Tensor
    prefix_features: Tensor
    allowed: Tensor
    spans: tuple[BatchSpan, ...]
    prefix_spans: tuple[PrefixSpan, ...]
    original_to_native: tuple[OriginalPosition, ...]
    contract: TextTokenContract
    block_size: int
    seed: int
    text_digest: str
    config_digest: str
    digest: str
    _binding: tuple[Any, ...] = field(repr=False)
    schema_version: str = NATIVE_BATCH_SCHEMA
    mask_version: str = MASK_VERSION
    layout_version: str = LAYOUT_VERSION

    @property
    def length(self) -> int:
        """Return the number of native rows, including prefix and padding rows."""
        return int(self.input_ids.shape[0])

    def tensors(self) -> tuple[Tensor, ...]:
        """Return every owned tensor in digest order."""
        return (
            *(getattr(self, name) for name in _NATIVE_FIELDS),
            self.text_rows,
            self.prefix_rows,
            self.prefix_features,
            self.allowed,
        )

    def verify(self, *, full: bool = False) -> None:
        """Reject replaced or in-place mutated tensors; ``full`` re-hashes bytes."""
        if (
            self.schema_version != NATIVE_BATCH_SCHEMA
            or self.mask_version != MASK_VERSION
            or self.layout_version != LAYOUT_VERSION
            or _bindings(*self.tensors()) != self._binding
        ):
            raise ValueError("native batch storage changed")
        if full and _native_batch_digest(self) != self.digest:
            raise ValueError("native batch bytes changed")


def _native_batch_digest(batch: NativeBatchV1) -> str:
    tensors = batch.tensors()
    record = {
        "schema": NATIVE_BATCH_SCHEMA,
        "mask": MASK_VERSION,
        "layout": LAYOUT_VERSION,
        "spans": [dataclasses.astuple(span) for span in batch.spans],
        "prefix_spans": [dataclasses.astuple(span) for span in batch.prefix_spans],
        "original": [dataclasses.astuple(item) for item in batch.original_to_native],
        "contract": dataclasses.asdict(batch.contract),
        "block_size": batch.block_size,
        "seed": batch.seed,
        "text_digest": batch.text_digest,
        "config_digest": batch.config_digest,
    }
    return _sha256(_canonical(record).encode(), *(_tensor_bytes(t) for t in tensors))


def _text_digest(batch: DenoiseBatch) -> str:
    record = {
        "schema": TEXT_BATCH_SCHEMA,
        "schedule": SCHEDULE_VERSION,
        "spans": [dataclasses.astuple(span) for span in batch.spans],
        "original": [dataclasses.astuple(item) for item in batch.original_to_merged],
        "contract": dataclasses.asdict(batch.contract),
        "block_size": batch.block_size,
        "seed": batch.seed,
    }
    return _sha256(
        _canonical(record).encode(), *(_tensor_bytes(getattr(batch, n)) for n in _TEXT_FIELDS)
    )


def _own_text_batch(batch: object, capacity: int) -> DenoiseBatch:
    """Check tensor types and lengths, then clone every text-batch tensor."""
    if type(batch) is not DenoiseBatch:
        raise ValueError("text_batch must be a DenoiseBatch")
    if batch.schema_version != TEXT_BATCH_SCHEMA or batch.schedule_version != SCHEDULE_VERSION:
        raise ValueError("unsupported text batch schema or schedule")
    if type(batch.contract) is not TextTokenContract:
        raise ValueError("text batch contract must be a TextTokenContract")
    _check_int(batch.block_size, "block_size", 1, MAX_COMPILED_POSITIONS)
    if type(batch.seed) is not int:
        raise ValueError("text batch seed must be an integer")
    length: int | None = None
    for name, dtype in _TEXT_FIELDS.items():
        value = getattr(batch, name)
        if (
            type(value) is not Tensor
            or value.layout != torch.strided
            or value.dtype != dtype
            or value.dim() != 1
            or value.device.type != "cpu"
            or value.requires_grad
        ):
            raise ValueError(f"text batch {name} must be a 1-D CPU {dtype} tensor")
        if length is None:
            length = int(value.shape[0])
        elif int(value.shape[0]) != length:
            raise ValueError("text batch metadata lengths differ")
    if length is None or not 1 <= length <= capacity:
        raise ValueError("text batch length exceeds the native position bound")
    owned = {
        name: getattr(batch, name).detach().clone(memory_format=torch.contiguous_format)
        for name in _TEXT_FIELDS
    }
    return dataclasses.replace(batch, **owned)


def _check_rows(b: DenoiseBatch, col: dict[str, list[Any]]) -> int:
    c = b.contract
    size = len(col["input_ids"])
    valid = col["valid_mask"]
    count = sum(valid)
    if count == 0 or any(valid[i] != (i < count) for i in range(size)):
        raise ValueError("valid text rows must precede padding")
    padding = (c.pad_token_id, IGNORE_INDEX, -1, -1, -1, -1, -1, -1, False, False, False, 0.0)
    names = (
        "input_ids",
        "labels",
        "sample_ids",
        "turn_ids",
        "type_ids",
        "block_ids",
        "position_ids",
        "original_position_ids",
        "is_clean",
        "corruption_mask",
        "supervision_mask",
        "loss_weights",
    )
    for i in range(count, size):
        if tuple(col[name][i] for name in names) != padding:
            raise ValueError("text batch padding rows are malformed")
    for i in range(count):
        token, label, row_type = col["input_ids"][i], col["labels"][i], col["type_ids"][i]
        clean, weight = col["is_clean"][i], col["loss_weights"][i]
        supervised = label != IGNORE_INDEX
        if not 0 <= token < c.vocab_size or (supervised and not 0 <= label < c.vocab_size):
            raise ValueError("text IDs and labels must be within the vocabulary")
        if row_type not in (1, 3):
            raise ValueError("native text rows must have type 1 or 3")
        if col["corruption_mask"][i] != supervised or col["supervision_mask"][i] != supervised:
            raise ValueError("corruption and supervision must equal label presence")
        if (token == c.mask_token_id) != supervised:
            raise ValueError("exactly the supervised rows carry the mask token")
        if supervised and (clean or row_type != 3):
            raise ValueError("supervised rows must be noisy type-3 rows")
        if (
            col["sample_ids"][i] < 0
            or col["turn_ids"][i] < 0
            or col["original_position_ids"][i] < -1
        ):
            raise ValueError("valid rows need sample and turn IDs")
        if not math.isfinite(weight) or weight <= 0 or (clean and weight != 1.0):
            raise ValueError("valid rows need positive finite weights; clean rows use 1")
    return count


def _check_spans(b: DenoiseBatch, col: dict[str, list[Any]], count: int) -> None:
    spans = b.spans
    if not isinstance(spans, tuple) or any(type(s) is not BatchSpan for s in spans):
        raise ValueError("text batch spans must be a tuple of BatchSpan")
    ids, labels, positions = col["input_ids"], col["labels"], col["position_ids"]
    types, blocks, clean = col["type_ids"], col["block_ids"], col["is_clean"]
    cursor = 0
    starts: dict[int, int] = {}
    noisy: dict[tuple[int, int], BatchSpan] = {}
    copies: set[tuple[int, int]] = set()
    for span in spans:
        if span.start != cursor or not span.start < span.stop <= count:
            raise ValueError("text spans must tile the valid rows in order")
        cursor = span.stop
        rows = range(span.start, span.stop)
        key = (span.sample_id, span.turn_id)
        if any(col["sample_ids"][i] != key[0] or col["turn_ids"][i] != key[1] for i in rows):
            raise ValueError("span metadata differs from its rows")
        starts.setdefault(span.sample_id, span.start)
        natural = span.natural_length
        if type(natural) is not int or not 1 <= natural <= len(rows):
            raise ValueError("span natural length is malformed")
        if span.stream == "context":
            if (
                span.kind != "context"
                or natural != len(rows)
                or any(not clean[i] or types[i] != 1 or blocks[i] != -1 for i in rows)
            ):
                raise ValueError("malformed context span")
        elif span.stream == "noisy":
            if (
                span.kind not in ("answer", "think")
                or key in noisy
                or any(clean[i] or blocks[i] < 0 for i in rows)
            ):
                raise ValueError("malformed noisy span")
            noisy[key] = span
        elif span.stream == "clean":
            source = noisy.get(key)
            if (
                source is None
                or key in copies
                or source.kind != span.kind
                or natural != len(rows)
                or source.natural_length != natural
                or any(not clean[i] for i in rows)
            ):
                raise ValueError("malformed clean-copy span")
            copies.add(key)
            for j in range(natural):
                q, r = span.start + j, source.start + j
                expected = labels[r] if labels[r] != IGNORE_INDEX else ids[r]
                if (ids[q], positions[q], types[q], blocks[q]) != (
                    expected,
                    positions[r],
                    types[r],
                    blocks[r],
                ):
                    raise ValueError("clean copy differs from its noisy turn")
        else:
            raise ValueError("unknown span stream")
        if span.stream != "clean" and any(positions[i] != i - starts[span.sample_id] for i in rows):
            raise ValueError("text positions must count from the sample start")
    if cursor != count or set(noisy) != copies:
        raise ValueError("spans must cover all rows; each noisy turn needs one clean copy")


def _check_original(b: DenoiseBatch, col: dict[str, list[Any]], count: int) -> None:
    mapping = b.original_to_merged
    if not isinstance(mapping, tuple) or any(type(m) is not OriginalPosition for m in mapping):
        raise ValueError("original-position map must be a tuple of OriginalPosition")
    origins = col["original_position_ids"]
    seen: set[int] = set()
    for index, item in enumerate(mapping):
        if item.original_index != index or not isinstance(item.merged_positions, tuple):
            raise ValueError("original-position map is inconsistent")
        for row in item.merged_positions:
            if (
                type(row) is not int
                or not 0 <= row < count
                or row in seen
                or origins[row] != index
                or col["sample_ids"][row] != item.sample_id
                or col["turn_ids"][row] != item.turn_id
            ):
                raise ValueError("original-position map is inconsistent")
            seen.add(row)
    if any((origins[i] >= 0) != (i in seen) for i in range(count)):
        raise ValueError("original-position map is inconsistent")


def _check_schedule(b: DenoiseBatch, col: dict[str, list[Any]]) -> None:
    """Require the compiler's own schedule for every noisy turn and turn order per sample.

    A noisy turn's uncorrupted tokens (labels on masked rows), natural length
    and the batch block size fix its block, type and loss-weight rows through
    the compiler's BOA, think-marker and tail rules. The turn is recompiled
    without corruption and compared row by row; clean copies were already
    matched to their noisy turns. Nothing is repaired and no RNG is drawn.
    """
    c = b.contract
    ids, labels, types = col["input_ids"], col["labels"], col["type_ids"]
    for span in b.spans:
        if span.stream != "noisy":
            continue
        rows = slice(span.start, span.stop)
        tokens = [
            t if y == IGNORE_INDEX else y for t, y in zip(ids[rows], labels[rows], strict=True)
        ]
        boa = tokens[0] == c.boa_token_id and types[span.start] == 1
        try:
            if c.mask_token_id in tokens:
                raise ValueError("uncorrupted text contains the mask token")
            turn = TextTurn(tuple(tokens[int(boa) : span.natural_length]), span.kind, boa)
            compiled = _prepare_turn(turn, c, b.block_size, 0)
        except ValueError as exc:
            raise ValueError("noisy turn schedule differs from the canonical compiler") from exc
        weights = torch.tensor(compiled.weights, dtype=torch.float32).tolist()
        if (
            compiled.natural_length != span.natural_length
            or compiled.clean_ids != tokens
            or compiled.blocks != col["block_ids"][rows]
            or compiled.types != types[rows]
            or weights != col["loss_weights"][rows]
        ):
            raise ValueError("noisy turn schedule differs from the canonical compiler")
    by_sample: dict[int, list[BatchSpan]] = {}
    for span in b.spans:
        by_sample.setdefault(span.sample_id, []).append(span)
    for spans in by_sample.values():
        primary = [s for s in spans if s.stream != "clean"]
        copies = [s for s in spans if s.stream == "clean"]
        if (
            spans != primary + copies
            or [s.turn_id for s in primary] != list(range(len(primary)))
            or [s.turn_id for s in copies] != [s.turn_id for s in primary if s.stream == "noisy"]
        ):
            raise ValueError("turn order differs from the canonical layout")


def _check_text_batch(b: DenoiseBatch) -> list[tuple[int, int, int]]:
    """Revalidate an owned text batch; return ``(sample_id, start, stop)`` per sample."""
    col = {name: getattr(b, name).tolist() for name in _TEXT_FIELDS}
    count = _check_rows(b, col)
    _check_spans(b, col, count)
    _check_original(b, col, count)
    samples: list[tuple[int, int, int]] = []
    for i in range(count):
        sample_id = col["sample_ids"][i]
        if samples and samples[-1][0] == sample_id:
            samples[-1] = (sample_id, samples[-1][1], i + 1)
        elif any(s[0] == sample_id for s in samples):
            raise ValueError("sample rows must be contiguous")
        else:
            samples.append((sample_id, i, i + 1))
    _check_schedule(b, col)
    return samples


def prepare_native_batch(
    text_batch: DenoiseBatch,
    prefixes_by_sample: Mapping[int, ContinuousPrefixV1 | None],
    config: NativeConfigV1,
) -> NativeBatchV1:
    """Revalidate a text batch and insert each sample's compacted prefix before its text.

    Admission order: physical prefix rows (per prefix and per pack) before any
    copy; owned text-batch snapshot and revalidation, including each noisy
    turn's compiler schedule (blocks, types and loss weights recompiled from
    its uncorrupted tokens) and each sample's turn order; prefix metadata and
    provenance; native length ``S_text + sum(valid rows) <= config.max_positions``;
    only then feature snapshots and the native mask. A missing key or ``None``
    value is an explicit absent prefix: that sample keeps the exact text path.
    No truncation, padding or schedule repair is attempted.
    """
    if type(config) is not NativeConfigV1:
        raise ValueError("config must be a NativeConfigV1")
    if torch.is_inference_mode_enabled():
        raise ValueError("native training batches must be prepared outside inference mode")
    if not isinstance(prefixes_by_sample, Mapping):
        raise ValueError("prefixes_by_sample must be a mapping")
    if len(prefixes_by_sample) > config.max_positions:
        raise ValueError("more prefixes than native positions")
    entries = list(prefixes_by_sample.items())
    physical = 0
    for key, prefix in entries:
        if type(key) is not int:
            raise ValueError("prefix keys must be integer sample IDs")
        if prefix is None:
            continue
        if type(prefix) is not ContinuousPrefixV1:
            raise ValueError("prefix values must be ContinuousPrefixV1 or None")
        if prefix.sample_id != key:
            raise ValueError("prefix sample ID differs from its key")
        if type(prefix.features) is not Tensor or prefix.features.dim() != 2:
            raise ValueError("prefix features must have shape [P, 768]")
        rows = int(prefix.features.shape[0])
        if rows > config.max_prefix_rows:
            raise ValueError(f"a prefix must have 1 to {config.max_prefix_rows} physical rows")
        physical += rows
    if physical > config.max_pack_prefix_rows:
        raise ValueError("pack exceeds the physical prefix-row bound")
    owned = _own_text_batch(text_batch, config.max_positions)
    samples = _check_text_batch(owned)
    known = {sample_id for sample_id, _, _ in samples}
    if any(key not in known for key, _ in entries):
        raise ValueError("prefix for a sample that is not in the batch")
    checked = {
        key: (prefix, *_precheck_prefix(prefix, config))
        for key, prefix in entries
        if prefix is not None
    }
    size = int(owned.input_ids.shape[0]) + sum(item[3] for item in checked.values())
    if size > config.max_positions:
        raise ValueError(f"native sequence length {size} exceeds {config.max_positions}")
    admitted = {
        key: _snapshot_prefix(prefix, rows, mask, provenance)
        for key, (prefix, rows, mask, _count, provenance, _record) in checked.items()
    }
    return _assemble(owned, samples, admitted, config)


def _assemble(
    owned: DenoiseBatch,
    samples: list[tuple[int, int, int]],
    admitted: dict[int, AdmittedPrefix],
    config: NativeConfigV1,
) -> NativeBatchV1:
    text = {name: getattr(owned, name).tolist() for name in _TEXT_FIELDS}
    text_length = len(text["input_ids"])
    columns: dict[str, list[Any]] = {name: [] for name in _NATIVE_FIELDS}
    text_rows = [0] * text_length
    prefix_rows: list[int] = []
    prefix_spans: list[PrefixSpan] = []
    features: list[Tensor] = []

    def add_text(i: int, shift: int) -> None:
        text_rows[i] = len(columns["input_ids"])
        for name in _TEXT_FIELDS:
            value = text[name][i]
            if name == "position_ids" and text["valid_mask"][i]:
                value += shift
            columns[name].append(value)
        columns["prefix_mask"].append(False)

    for sample_id, start, stop in samples:
        prefix = admitted.get(sample_id)
        shift = 0
        if prefix is not None:
            first = len(columns["input_ids"])
            for j in range(prefix.rows):
                prefix_rows.append(first + j)
                row = {
                    "input_ids": -1,
                    "labels": IGNORE_INDEX,
                    "valid_mask": True,
                    "sample_ids": sample_id,
                    "turn_ids": -1,
                    "type_ids": 1,
                    "block_ids": -1,
                    "position_ids": j,
                    "is_clean": True,
                    "corruption_mask": False,
                    "supervision_mask": False,
                    "loss_weights": 0.0,
                    "original_position_ids": -1,
                    "prefix_mask": True,
                }
                for name, value in row.items():
                    columns[name].append(value)
            prefix_spans.append(
                PrefixSpan(
                    sample_id, first, first + prefix.rows, prefix.physical_rows, prefix.digest
                )
            )
            features.append(prefix.features.to(torch.float32))
            shift = prefix.rows
        for i in range(start, stop):
            add_text(i, shift)
    for i in range(samples[-1][2], text_length):
        add_text(i, 0)

    tensors = {name: torch.tensor(columns[name], dtype=_NATIVE_FIELDS[name]) for name in columns}
    size = len(columns["input_ids"])
    index = torch.tensor(text_rows, dtype=torch.long)
    allowed = torch.zeros((size, size), dtype=torch.bool)
    allowed[index[:, None], index[None, :]] = owned.attention_allowed()
    valid, is_prefix, sample = tensors["valid_mask"], tensors["prefix_mask"], tensors["sample_ids"]
    allowed |= valid[:, None] & is_prefix[None, :] & (sample[:, None] == sample[None, :])
    prefix_features = (
        torch.cat(features) if features else torch.zeros((0, U2_FEATURE_DIM), dtype=torch.float32)
    )
    values: dict[str, Any] = {
        **tensors,
        "text_rows": index,
        "prefix_rows": torch.tensor(prefix_rows, dtype=torch.long),
        "prefix_features": prefix_features.contiguous(),
        "allowed": allowed,
        "spans": tuple(
            dataclasses.replace(
                s, start=text_rows[s.start], stop=text_rows[s.start] + s.stop - s.start
            )
            for s in owned.spans
        ),
        "prefix_spans": tuple(prefix_spans),
        "original_to_native": tuple(
            dataclasses.replace(m, merged_positions=tuple(text_rows[r] for r in m.merged_positions))
            for m in owned.original_to_merged
        ),
        "contract": owned.contract,
        "block_size": owned.block_size,
        "seed": owned.seed,
        "text_digest": _text_digest(owned),
        "config_digest": config.digest(),
    }
    binding = _bindings(
        *(values[name] for name in _NATIVE_FIELDS),
        values["text_rows"],
        values["prefix_rows"],
        values["prefix_features"],
        values["allowed"],
    )
    draft = NativeBatchV1(**values, digest="", _binding=binding)
    return dataclasses.replace(draft, digest=_native_batch_digest(draft))


# Modules of the pinned remote-code LLaDA2-MoE source classes have no static types:
# torch's ``Module.__getattr__`` stub types each of their attributes ``Tensor | Module``,
# and ``_require`` cannot narrow. ``_build_plan`` and the ``_check_*`` gates admit their
# structure at load time, so names holding them, or values read off them, are ``Any``.
_SourceModule = Any


def _linear(module: nn.Linear, hidden: Tensor) -> Tensor:
    return F.linear(hidden, module.weight, module.bias)


def _rms_norm(module: _SourceModule, hidden: Tensor) -> Tensor:
    dtype = hidden.dtype
    value = hidden.to(torch.float32)
    variance = value.pow(2).mean(-1, keepdim=True)
    value = value * torch.rsqrt(variance + module.variance_epsilon)
    return module.weight * value.to(dtype)


def _rotary(rotary: _SourceModule, hidden: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    inv_freq = rotary.inv_freq[None, :, None].float().expand(positions.shape[0], -1, 1)
    inv_freq = inv_freq.to(hidden.device)
    device_type = hidden.device.type if hidden.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = (inv_freq.float() @ positions[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * rotary.attention_scaling
        sin = emb.sin() * rotary.attention_scaling
    return cos.to(dtype=hidden.dtype), sin.to(dtype=hidden.dtype)


def _rotate_half(value: Tensor) -> Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def _apply_rotary(query: Tensor, key: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    dim = cos.shape[-1]
    q_rot, q_pass = query[..., :dim], query[..., dim:]
    k_rot, k_pass = key[..., :dim], key[..., dim:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def _repeat_kv(hidden: Tensor, repeats: int) -> Tensor:
    batch, heads, length, dim = hidden.shape
    if repeats == 1:
        return hidden
    hidden = hidden[:, :, None, :, :].expand(batch, heads, repeats, length, dim)
    return hidden.reshape(batch, heads * repeats, length, dim)


def _mlp(module: _SourceModule, hidden: Tensor) -> Tensor:
    gate = F.silu(_linear(module.gate_proj, hidden))
    return _linear(module.down_proj, gate * _linear(module.up_proj, hidden))


def _route(gate: _SourceModule, hidden: Tensor) -> tuple[Tensor, Tensor]:
    """Source routing: FP32 gating, group-limited discrete top-k, scaled weights.

    Only the integer top-k indices are taken from the routing branch, so no
    derivative passes through selection; the selected weights are gathered from
    the live scores and keep their derivatives. Autocast is off for the gate,
    which an enclosing autocast region would otherwise run in BF16 or FP16
    before the top-k.
    """
    flat = hidden.view(-1, hidden.shape[-1])
    with autocast_off(flat.device):
        logits = F.linear(flat.type(torch.float32), gate.weight.type(torch.float32))
    scores = torch.sigmoid(logits.float()).type_as(logits)
    routing = scores + gate.expert_bias
    tokens = routing.shape[0]
    group_scores = routing.view(tokens, gate.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=gate.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores).scatter(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(tokens, gate.n_group, gate.num_experts // gate.n_group)
        .reshape(tokens, -1)
    )
    masked = routing.masked_fill(~score_mask.bool(), float("-inf"))
    topk_idx = torch.topk(masked, k=gate.top_k, dim=-1)[1]
    selected = torch.gather(scores, dim=1, index=topk_idx).type_as(logits)
    if gate.top_k > 1:
        selected = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_idx, selected * gate.routed_scaling_factor


def _moe(layer: "_Layer", hidden: Tensor, observe: list[Tensor] | None) -> Tensor:
    """Source split dispatch with autograd: sorted grouping, gather back, weighted sum."""
    batch, length, width = hidden.shape
    topk_idx, topk_weight = _route(layer.gate, hidden)
    if observe is not None:
        observe.append(topk_idx.view(batch, length, -1).to("cpu"))
    flat = hidden.view(-1, width)
    order = topk_idx.view(-1).argsort()
    counts = torch.bincount(topk_idx.view(-1), minlength=len(layer.experts)).tolist()
    sorted_tokens = flat[order // topk_idx.shape[1]]
    outputs, start = [], 0
    for expert, count in zip(layer.experts, counts, strict=True):
        if count == 0:
            continue
        outputs.append(_mlp(expert, sorted_tokens[start : start + count]))
        start += count
    outs = torch.cat(outputs, dim=0)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    mixed = outs.index_select(0, inverse)
    weighted = mixed.view(*topk_idx.shape, -1).type(topk_weight.dtype) * topk_weight.unsqueeze(-1)
    routed = weighted.sum(dim=1).type(mixed.dtype).view(batch, length, width)
    if layer.shared is not None:
        routed = routed + _mlp(layer.shared, hidden)
    return routed


def _attention(
    module: _SourceModule, hidden: Tensor, mask: Tensor, cos: Tensor, sin: Tensor
) -> Tensor:
    batch, length, _ = hidden.shape
    heads, kv_heads = module.num_heads, module.num_key_value_heads
    qkv = _linear(module.query_key_value, hidden)
    qkv = qkv.view(batch, length, heads + 2 * kv_heads, module.head_dim)
    query, key, value = qkv.split([heads, kv_heads, kv_heads], dim=-2)
    query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    query = _rms_norm(module.query_layernorm, query)
    key = _rms_norm(module.key_layernorm, key)
    query, key = _apply_rotary(query, key, cos, sin)
    key = _repeat_kv(key, module.num_key_value_groups)
    value = _repeat_kv(value, module.num_key_value_groups)
    if mask.size() != (batch, 1, length, key.shape[-2]):
        raise ValueError("attention mask does not match the sequence")
    if query.device.type == "cuda":
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False
    )
    output = output.transpose(1, 2).contiguous().reshape(batch, length, -1)
    return _linear(module.dense, output)


def _decoder_layer(
    layer: "_Layer",
    hidden: Tensor,
    mask: Tensor,
    cos: Tensor,
    sin: Tensor,
    observe: list[Tensor] | None,
) -> Tensor:
    module = layer.module
    residual = hidden
    hidden = _attention(module.attention, _rms_norm(module.input_layernorm, hidden), mask, cos, sin)
    hidden = residual + hidden
    residual = hidden
    hidden = _rms_norm(module.post_attention_layernorm, hidden)
    hidden = _moe(layer, hidden, observe) if layer.moe else _mlp(module.mlp, hidden)
    return residual + hidden


def _run_backbone(
    plan: "_Plan",
    embeds: Tensor,
    positions: Tensor,
    mask: Tensor,
    observe: list[Tensor] | None = None,
) -> Tensor:
    cos, sin = _rotary(plan.rotary, embeds, positions)
    hidden = embeds
    for layer in plan.layers:
        hidden = _decoder_layer(layer, hidden, mask, cos, sin, observe)
    return _rms_norm(plan.norm, hidden)


def _additive_mask(allowed: Tensor, dtype: torch.dtype, device: torch.device) -> Tensor:
    size = allowed.shape[0]
    mask = torch.zeros((1, 1, size, size), dtype=dtype, device=device)
    return mask.masked_fill_(~allowed.to(device)[None, None], torch.finfo(dtype).min)


@dataclass(frozen=True, eq=False)
class _Layer:
    module: nn.Module
    moe: bool
    gate: nn.Module | None = None
    experts: tuple[nn.Module, ...] = ()
    shared: nn.Module | None = None


@dataclass(frozen=True, eq=False)
class _Plan:
    model: nn.Module
    embeddings: nn.Embedding
    layers: tuple[_Layer, ...]
    rotary: nn.Module
    norm: nn.Module
    lm_head: nn.Linear
    dtype: torch.dtype
    device: torch.device
    vocab_size: int
    boa_token_id: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"unsupported native model: {message}")


def _named(module: object, name: str) -> bool:
    return isinstance(module, nn.Module) and type(module).__name__ == name


def _check_linear(
    module: _SourceModule, out_features: int, in_features: int, bias: bool, name: str
) -> None:
    _require(type(module) is nn.Linear, f"{name} must be nn.Linear")
    _require(tuple(module.weight.shape) == (out_features, in_features), f"{name} shape")
    _require((module.bias is not None) == bias, f"{name} bias")


def _check_rms(module: _SourceModule, width: int, name: str) -> None:
    _require(_named(module, "LLaDA2MoeRMSNorm"), f"{name} must be the source RMSNorm")
    _require(tuple(module.weight.shape) == (width,), f"{name} shape")
    eps = module.variance_epsilon
    _require(type(eps) is float and math.isfinite(eps) and eps > 0, f"{name} epsilon")


def _check_mlp(module: _SourceModule, hidden: int, intermediate: int, name: str) -> None:
    _require(_named(module, "LLaDA2MoeMLP"), f"{name} must be the source MLP")
    _check_linear(module.gate_proj, intermediate, hidden, False, f"{name}.gate_proj")
    _check_linear(module.up_proj, intermediate, hidden, False, f"{name}.up_proj")
    _check_linear(module.down_proj, hidden, intermediate, False, f"{name}.down_proj")
    kind = type(module.act_fn)
    silu = (kind is nn.SiLU and not module.act_fn.inplace) or (
        kind.__name__ == "SiLUActivation" and kind.__module__ == "transformers.activations"
    )
    _require(silu, f"{name} activation must be SiLU")


def _check_attention(
    module: _SourceModule, cfg: Any, hidden: int, rope_dim: int, name: str
) -> None:
    _require(_named(module, "LLaDA2MoeSdpaAttention"), f"{name} must be the source SDPA attention")
    heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or hidden // heads
    _require(
        (module.num_heads, module.num_key_value_heads, module.head_dim)
        == (heads, kv_heads, head_dim)
        and heads % kv_heads == 0
        and module.num_key_value_groups == heads // kv_heads
        and module.rope_dim == rope_dim
        and module.is_causal is False,
        f"{name} head layout",
    )
    _check_linear(
        module.query_key_value,
        (heads + 2 * kv_heads) * head_dim,
        hidden,
        bool(cfg.use_qkv_bias),
        f"{name}.query_key_value",
    )
    _check_linear(module.dense, hidden, heads * head_dim, bool(cfg.use_bias), f"{name}.dense")
    _check_rms(module.query_layernorm, head_dim, f"{name}.query_layernorm")
    _check_rms(module.key_layernorm, head_dim, f"{name}.key_layernorm")


def _check_moe(module: nn.Module, block: _SourceModule, cfg: Any, hidden: int, name: str) -> _Layer:
    _require(_named(block, "LLaDA2MoeSparseMoeBlock"), f"{name} must be the split MoE block")
    experts, gate, count = block.experts, block.gate, cfg.num_experts
    _require(type(experts) is nn.ModuleList and len(experts) == count, f"{name} experts")
    for index, expert in enumerate(experts):
        _check_mlp(expert, hidden, cfg.moe_intermediate_size, f"{name}.experts.{index}")
    _require(_named(gate, "LLaDA2MoeGate"), f"{name}.gate must be the source gate")
    groups, top_k, topk_group = gate.n_group, gate.top_k, gate.topk_group
    _require(
        (gate.num_experts, top_k, groups, topk_group)
        == (count, cfg.num_experts_per_tok, cfg.n_group, cfg.topk_group)
        and block.num_experts_per_tok == top_k
        and groups >= 1
        and count % groups == 0
        and count // groups >= 2
        and 1 <= topk_group <= groups
        and 1 <= top_k <= topk_group * (count // groups),
        f"{name} routing layout",
    )
    _require(
        type(gate.weight) is nn.Parameter and tuple(gate.weight.shape) == (count, hidden),
        f"{name}.gate weight",
    )
    bias = gate.expert_bias
    _require(
        type(bias) is Tensor and bias.is_floating_point() and tuple(bias.shape) == (count,),
        f"{name}.gate expert_bias",
    )
    factor = gate.routed_scaling_factor
    _require(type(factor) in (int, float) and math.isfinite(factor), f"{name} scaling")
    shared = None
    if cfg.num_shared_experts is not None:
        shared = block.shared_experts
        _check_mlp(
            shared, hidden, cfg.moe_intermediate_size * cfg.num_shared_experts, f"{name}.shared"
        )
    return _Layer(module, True, gate, tuple(experts), shared)


def _check_profile(bound: BoundCheckpoint, config: NativeConfigV1) -> None:
    model, spec, identity = bound.model, bound.spec, bound.spec.identity
    cfg = model.config
    specials = dict(spec.special_token_ids)
    if config.profile == "synthetic":
        _require("synthetic" in identity.runtime_id, "synthetic profile needs a synthetic runtime")
        _require(
            specials.get("</answer>") == identity.eoa_token_id
            and specials.get("<|mask|>") == identity.mask_token_id
            and type(specials.get("<answer>")) is int
            and type(spec.prompt_vocab_size) is int
            and spec.dtype in SYNTHETIC_DTYPES,
            "synthetic special tokens, prompt vocabulary or dtype",
        )
        return
    _require(
        all(getattr(cfg, name, None) == value for name, value in _SPLIT_DIMENSIONS.items()),
        "configuration differs from the pinned split model",
    )
    _require(
        identity.runtime_id == PINNED_RUNTIME_ID
        and identity.source_revision == SOURCE_REVISION
        and specials == dict(EXPECTED_SPECIAL_TOKEN_IDS)
        and identity.eoa_token_id == EXPECTED_SPECIAL_TOKEN_IDS["</answer>"]
        and identity.mask_token_id == EXPECTED_SPECIAL_TOKEN_IDS["<|mask|>"]
        and spec.dtype == torch.bfloat16
        and spec.max_position_embeddings == 16384
        and spec.prompt_vocab_size == 157177,
        "identity differs from the strict-loaded split model",
    )
    path = f"{type(model).__module__}.{type(model).__qualname__}"
    _require(
        path == PINNED_MODEL_CLASS and bound.provenance.get("constructed_class") == path,
        "model class is not the pinned source class",
    )
    validate_split_model(model, sys.modules[type(model).__module__], cfg)


def _build_plan(bound: BoundCheckpoint, config: NativeConfigV1) -> _Plan:
    """Admit only the source split layout this functional composition reproduces."""
    _require(type(bound) is BoundCheckpoint, "a strict BoundCheckpoint is required")
    model: _SourceModule
    model, spec = bound.model, bound.spec
    identity, cfg = spec.identity, model.config
    _require(_named(model, "LLaDA2MoeModelLM"), "model must be LLaDA2MoeModelLM")
    backbone = model.model
    _require(_named(backbone, "LLaDA2MoeModel"), "backbone must be LLaDA2MoeModel")
    _require(
        cfg.model_type == "llada2_moe"
        and cfg._attn_implementation == "sdpa"
        and not getattr(cfg, "use_segmented_attention", False)
        and getattr(cfg, "rope_scaling", None) is None
        and cfg.hidden_act == "silu"
        and getattr(cfg, "num_codebooks", None) == 8
        and spec.num_codebooks == 8
        and spec.layout == "split",
        "configuration outside the native subset",
    )
    hidden = cfg.hidden_size
    _require(hidden == U2_HIDDEN_SIZE, "hidden size must match the projector output")
    _check_profile(bound, config)
    vocab = identity.vocab_size
    embeddings = backbone.word_embeddings
    _require(
        type(embeddings) is nn.Embedding
        and tuple(embeddings.weight.shape) == (vocab, hidden)
        and embeddings.max_norm is None
        and not embeddings.scale_grad_by_freq
        and not embeddings.sparse,
        "text embedding table",
    )
    _check_linear(model.lm_head, vocab, hidden, False, "lm_head")
    _check_rms(backbone.norm, hidden, "norm")
    rotary = backbone.rotary_emb
    heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or hidden // heads
    rope_dim = int(head_dim * getattr(cfg, "partial_rotary_factor", 1.0))
    inv_freq: _SourceModule = getattr(rotary, "inv_freq", None)
    _require(
        _named(rotary, "LLaDA2MoeRotaryEmbedding")
        and rotary.rope_type == "default"
        and rotary.attention_scaling == 1.0
        and 0 < rope_dim <= head_dim
        and rope_dim % 2 == 0
        and type(inv_freq) is Tensor
        and tuple(inv_freq.shape) == (rope_dim // 2,),
        "rotary embedding",
    )
    expected = 1.0 / (
        cfg.rope_theta
        ** (torch.arange(0, rope_dim, 2, dtype=torch.int64).to(dtype=torch.float) / rope_dim)
    )
    _require(torch.equal(inv_freq.cpu(), expected.to(inv_freq.dtype)), "rotary frequencies")
    layers = backbone.layers
    _require(
        type(layers) is nn.ModuleList and len(layers) == cfg.num_hidden_layers,
        "decoder layer list",
    )
    planned: list[_Layer] = []
    for index, layer in enumerate(layers):
        name = f"layers.{index}"
        _require(_named(layer, "LLaDA2MoeDecoderLayer"), f"{name} must be the source layer")
        _check_attention(layer.attention, cfg, hidden, rope_dim, f"{name}.attention")
        _check_rms(layer.input_layernorm, hidden, f"{name}.input_layernorm")
        _check_rms(layer.post_attention_layernorm, hidden, f"{name}.post_attention_layernorm")
        if cfg.num_experts is not None and index >= cfg.first_k_dense_replace:
            planned.append(_check_moe(layer, layer.mlp, cfg, hidden, f"{name}.mlp"))
        else:
            _check_mlp(layer.mlp, hidden, cfg.intermediate_size, f"{name}.mlp")
            planned.append(_Layer(layer, False))
    for name, module in model.named_modules():
        _require(not any(getattr(module, h, None) for h in _HOOKS), f"{name or 'model'} has hooks")
    for name, parameter in model.named_parameters():
        _require(
            parameter.dtype == spec.dtype and parameter.device == spec.device,
            f"{name} dtype or device differs from the bound specification",
        )
        _require(parameter.grad is None, f"{name} already carries a gradient")
    boa: Any = spec.special_token_ids.get("<answer>")  # an int once the gate below admits it
    _require(type(boa) is int and 0 <= boa < vocab, "BOA token")
    return _Plan(
        model,
        embeddings,
        tuple(planned),
        rotary,
        backbone.norm,
        model.lm_head,
        spec.dtype,
        spec.device,
        vocab,
        boa,
    )


SOURCE_MAP = (
    ("rms_norm", "LLaDA2MoeRMSNorm.forward", "179-184"),
    ("rotary", "LLaDA2MoeRotaryEmbedding.forward", "208-221"),
    ("rotate_half", "rotate_half", "225"),
    ("apply_rotary", "apply_rotary_pos_emb", "233"),
    ("mlp", "LLaDA2MoeMLP.forward", "283-288"),
    ("route", "LLaDA2MoeGate.group_limited_topk+forward", "313-353"),
    ("moe", "LLaDA2MoeSparseMoeBlock._forward+moe_infer", "459-479,488-519"),
    ("repeat_kv", "repeat_kv", "523"),
    ("attention", "LLaDA2MoeSdpaAttention.forward", "794-890"),
    ("decoder_layer", "LLaDA2MoeDecoderLayer.forward", "1034-1057"),
    ("backbone", "LLaDA2MoeModel.forward", "1327,1577,1624"),
    ("selected_logits", "LLaDA2MoeModelLM.forward infer_mmu", "2011-2024"),
)


def _optional_digest(value: object) -> str:
    return "absent" if value is None else _sha256(_canonical(value).encode())


def _frozen_records(model: nn.Module) -> tuple[tuple[Any, ...], ...]:
    records = [
        ("parameter", name, tuple(t.shape), str(t.dtype), t.requires_grad, tensor_hash(t))
        for name, t in model.named_parameters()
    ]
    records += [
        ("buffer", name, tuple(t.shape), str(t.dtype), t.requires_grad, tensor_hash(t))
        for name, t in model.named_buffers()
    ]
    return tuple(sorted(records))


@dataclass(frozen=True, eq=False)
class NativeLogitsV1:
    """Dense finite logits for every valid noisy type-3 row, with no causal shift.

    ``rows`` are native row indices; ``labels`` and ``weights`` are gathered at
    the same rows (unmasked rows carry ``IGNORE_INDEX``). Router selections,
    when requested, are observation-only ``[1, S, top_k]`` CPU index tensors.
    """

    logits: Tensor
    rows: Tensor
    labels: Tensor
    weights: Tensor
    batch_digest: str
    binding: Mapping[str, str]
    router_selections: tuple[Tensor, ...] | None = None
    schema_version: str = NATIVE_LOGITS_SCHEMA


class U2NativeForward:
    """Separately identified functional forward over one strict-loaded, frozen U2 model.

    Construction admits only the source split layout reproduced here, sets
    ``requires_grad=False`` on the bound parameters (the only change native
    ownership makes), records names, shapes, dtypes, flags and byte digests and
    re-verifies full binding bytes. Do not share the bound object with another
    mutable runtime.
    """

    def __init__(self, bound_checkpoint: BoundCheckpoint, config: NativeConfigV1) -> None:
        if type(config) is not NativeConfigV1:
            raise ValueError("config must be a NativeConfigV1")
        if type(bound_checkpoint) is not BoundCheckpoint:
            raise ValueError("a strict BoundCheckpoint is required")
        bound_checkpoint.verify_binding()
        self._plan = _build_plan(bound_checkpoint, config)
        model: _SourceModule
        model, spec = bound_checkpoint.model, bound_checkpoint.spec
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        bound_checkpoint.verify_binding(full=True)
        self._bound = bound_checkpoint
        self._config_digest = config.digest()
        self._flags = tuple((name, False, True) for name, _ in model.named_parameters())
        records = _frozen_records(model)
        self._frozen_digest = _sha256(_canonical(records).encode())
        self.identity: RuntimeIdentity = spec.identity
        self.capacity = min(config.max_positions, spec.max_position_embeddings)
        prompt_vocab: Any = spec.prompt_vocab_size  # typed optional; _check_profile checked it
        self.tokens = SamplerTokens(
            boa=self._plan.boa_token_id,
            eoa=self.identity.eoa_token_id,
            mask=self.identity.mask_token_id,
            vocab_size=self.identity.vocab_size,
            prompt_vocab_size=prompt_vocab,
        )
        provenance = bound_checkpoint.provenance
        self.binding: Mapping[str, str] = MappingProxyType(
            {
                "implementation": NATIVE_IMPLEMENTATION,
                "implementation_digest": implementation_digest(),
                "fork_base_revision": FORK_BASE_REVISION,
                "profile": config.profile,
                "native_config_digest": self._config_digest,
                "runtime_id": self.identity.runtime_id,
                "source_revision": self.identity.source_revision,
                "tokenizer_digest": self.identity.tokenizer_digest,
                "token_ids": _canonical(dataclasses.astuple(self.tokens)),
                "model_config_digest": _sha256(
                    json.dumps(model.config.to_dict(), sort_keys=True, default=str).encode()
                ),
                "checkpoint_digest": _optional_digest(provenance.get("checkpoint")),
                "config_file_digest": str(provenance.get("config_sha256", "absent")),
                "frozen_state_digest": self._frozen_digest,
                "trainable_frozen_parameters": "0",
                "dtype": str(spec.dtype),
                "mask_version": MASK_VERSION,
                "layout_version": LAYOUT_VERSION,
            }
        )

    @property
    def dtype(self) -> torch.dtype:
        """Return the bound model dtype."""
        return self._plan.dtype

    @property
    def device(self) -> torch.device:
        """Return the bound model device."""
        return self._plan.device

    def verify_frozen(self, *, full: bool = False) -> None:
        """Check binding, frozen flags and gradients; ``full`` re-hashes every byte."""
        self._bound.verify_binding(full=full)
        model = self._bound.model
        flags = tuple(
            (name, p.requires_grad, p.grad is None) for name, p in model.named_parameters()
        )
        if flags != self._flags or any(b.requires_grad for b in model.buffers()):
            raise ValueError("frozen trainability flags or gradients changed")
        if full and _sha256(_canonical(_frozen_records(model)).encode()) != self._frozen_digest:
            raise ValueError("frozen model state changed")

    def _check_contract(self, contract: TextTokenContract) -> None:
        expected = (
            self.identity.tokenizer_digest,
            self.identity.vocab_size,
            self.identity.mask_token_id,
            self.identity.eoa_token_id,
            self._plan.boa_token_id,
        )
        actual = (
            contract.tokenizer_digest,
            contract.vocab_size,
            contract.mask_token_id,
            contract.eoa_token_id,
            contract.boa_token_id,
        )
        if actual != expected:
            raise ValueError("batch token contract differs from the bound model")

    def forward(
        self,
        batch: NativeBatchV1,
        projector: U2ContinuousProjector,
        *,
        observe_routing: bool = False,
    ) -> NativeLogitsV1:
        """Differentiable native forward; only the projector may receive gradients."""
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            raise RuntimeError("the native gradient forward requires grad mode, not inference")
        if type(batch) is not NativeBatchV1 or type(observe_routing) is not bool:
            raise ValueError("forward needs a NativeBatchV1 and a boolean observe_routing")
        check_u2_projector(projector, trainable=True)
        plan = self._plan
        if projector.linear.weight.device != plan.device:
            raise ValueError("projector and model must share a device")
        batch.verify(full=True)
        if batch.config_digest != self._config_digest:
            raise ValueError("batch was prepared under a different native config")
        self._check_contract(batch.contract)
        if batch.length > self.capacity:
            raise ValueError("native batch exceeds the bound context capacity")
        self.verify_frozen()
        device, dtype = plan.device, plan.dtype
        text_index = (~batch.prefix_mask).nonzero().flatten()
        embeds = torch.zeros((batch.length, U2_HIDDEN_SIZE), dtype=dtype, device=device)
        text = F.embedding(
            batch.input_ids[text_index].to(device),
            plan.embeddings.weight,
            plan.embeddings.padding_idx,
        )
        embeds = embeds.index_copy(0, text_index.to(device), text)
        # Always project, even the [0, 768] features of a text-only batch: the loss
        # then stays connected to the projector and backward() gives zero gradients.
        projected = projector(batch.prefix_features.to(device)).to(dtype)
        embeds = embeds.index_copy(0, batch.prefix_rows.to(device), projected)
        observe: list[Tensor] | None = [] if observe_routing else None
        hidden = _run_backbone(
            plan,
            embeds[None],
            batch.position_ids[None].to(device),
            _additive_mask(batch.allowed, dtype, device),
            observe,
        )
        selected = batch.valid_mask & (batch.type_ids == 3) & ~batch.is_clean & ~batch.prefix_mask
        rows = selected.nonzero().flatten()
        logits = F.linear(hidden[0, rows.to(device)], plan.lm_head.weight)
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("native logits are not finite")
        self.verify_frozen()
        batch.verify()
        check_u2_projector(projector, trainable=True)
        return NativeLogitsV1(
            logits=logits,
            rows=rows,
            labels=batch.labels[rows].to(device),
            weights=batch.loss_weights[rows].to(device),
            batch_digest=batch.digest,
            binding=self.binding,
            router_selections=None if observe is None else tuple(observe),
        )

    def _step(self, projected: Tensor, inputs: StepInputs) -> Tensor:
        """One inference forward over ``projected`` prefix rows plus the step's text rows."""
        plan = self._plan
        ids = inputs.text_ids
        if (
            ids.dim() != 3
            or ids.shape[0] != 1
            or ids.shape[2] != 8
            or not bool((ids == ids[..., :1]).all())
        ):
            raise ValueError("text channels must carry identical IDs")
        if projected.shape[0] != inputs.prefix_rows:
            raise ValueError("step prefix rows differ from the admitted prefix")
        text = F.embedding(ids[0, :, 0], plan.embeddings.weight, plan.embeddings.padding_idx)
        embeds = torch.cat([projected, text])[None]
        size = embeds.shape[1]
        types, clean = inputs.type_ids, inputs.is_clean
        if (
            types.shape != (1, size)
            or clean.shape != (1, size)
            or inputs.position_ids.shape != (1, size)
            or inputs.attention_mask.shape != (1, 1, size, size)
            or inputs.attention_mask.dtype != plan.dtype
        ):
            raise ValueError("step metadata does not match the sequence")
        # The sampler appends the current block last: exactly its rows are selected.
        rows = ((types[0] == 3) & (clean[0] == 0)).nonzero().flatten()
        block = torch.arange(size - inputs.block_rows, size, device=rows.device)
        if inputs.block_rows < 1 or not torch.equal(rows, block):
            raise ValueError("selected rows differ from the current block")
        hidden = _run_backbone(plan, embeds, inputs.position_ids, inputs.attention_mask)
        return F.linear(hidden[0, rows], plan.lm_head.weight)


def native_objective(output: NativeLogitsV1, *, policy: str) -> ReductionResult:
    """Same-position masked CE under an explicitly named reduction policy."""
    if type(output) is not NativeLogitsV1 or output.schema_version != NATIVE_LOGITS_SCHEMA:
        raise ValueError("output must be NativeLogitsV1")
    sums = masked_categorical_sums(output.logits, output.labels, output.weights)
    return reduce_masked_categorical([[sums]], policy=policy)


def _feature_identity(value: object, config: NativeConfigV1 | None) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != set(FEATURE_IDENTITY_FIELDS):
        raise ValueError("feature identity needs exactly the modality/encoder/codec fields")
    record = {}
    for key in FEATURE_IDENTITY_FIELDS:
        item = value[key]
        if type(item) is not str or not item.strip() or item != item.strip() or len(item) > 256:
            raise ValueError("feature identity values must be short trimmed strings")
        record[key] = item
    if "hidden" in record["modality"].lower() or (
        config is not None and record["modality"] not in config.admitted_modalities
    ):
        raise ValueError("feature modality is not admitted")
    return record


def projector_manifest(
    forward: U2NativeForward,
    *,
    feature_identity: Mapping[str, str],
    objective_policy: str,
) -> dict[str, Any]:
    """Return the ``prism_u2_projector_v1`` manifest binding a projector to ``forward``."""
    if type(forward) is not U2NativeForward:
        raise ValueError("forward must be a U2NativeForward")
    if objective_policy not in (REFERENCE_POLICY, GLOBAL_POLICY):
        raise ValueError("objective policy must be explicitly named")
    manifest = {
        "schema": U2_PROJECTOR_SCHEMA,
        "projector": {
            "class": "U2ContinuousProjector",
            "dtype": "torch.float32",
            "parameters": {
                "linear.weight": [U2_HIDDEN_SIZE, U2_FEATURE_DIM],
                "linear.bias": [U2_HIDDEN_SIZE],
            },
        },
        "feature_identity": _feature_identity(feature_identity, None),
        "binding": dict(forward.binding),
        "source_map": [list(entry) for entry in SOURCE_MAP],
        "objective_policy": objective_policy,
        "schemas": {
            "prefix": PREFIX_SCHEMA,
            "native_config": NATIVE_CONFIG_SCHEMA,
            "native_batch": NATIVE_BATCH_SCHEMA,
            "native_logits": NATIVE_LOGITS_SCHEMA,
            "native_request": NATIVE_REQUEST_SCHEMA,
            "text_batch": TEXT_BATCH_SCHEMA,
            "text_schedule": SCHEDULE_VERSION,
        },
    }
    return json.loads(_canonical(manifest))


def _state_digest(manifest_text: str, state: Mapping[str, Tensor]) -> str:
    return _sha256(
        manifest_text.encode(),
        *(name.encode() + _tensor_bytes(state[name]) for name in sorted(state)),
    )


def save_projector_checkpoint(
    projector: U2ContinuousProjector, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Return an owned checkpoint payload: canonical manifest, FP32 state and digest."""
    check_u2_projector(projector)
    text = _canonical(manifest)
    if json.loads(text).get("schema") != U2_PROJECTOR_SCHEMA:
        raise ValueError("manifest is not a prism_u2_projector_v1 manifest")
    state = {
        name: value.detach().to("cpu", copy=True).contiguous()
        for name, value in projector.state_dict().items()
    }
    if not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise ValueError("projector state is not finite")
    return {
        "schema": U2_PROJECTOR_SCHEMA,
        "manifest": text,
        "state": state,
        "state_digest": _state_digest(text, state),
    }


def load_projector_checkpoint(
    payload: Mapping[str, Any], *, expected_manifest: Mapping[str, Any]
) -> U2ContinuousProjector:
    """Load a payload only if its manifest equals the expected binding exactly."""
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema",
        "manifest",
        "state",
        "state_digest",
    }:
        raise ValueError("projector checkpoint keys differ")
    if payload["schema"] != U2_PROJECTOR_SCHEMA:
        raise ValueError("unsupported projector checkpoint schema")
    text = payload["manifest"]
    if type(text) is not str or text != _canonical(expected_manifest):
        raise ValueError("projector manifest differs from the expected binding")
    state = payload["state"]
    shapes = {"linear.weight": (U2_HIDDEN_SIZE, U2_FEATURE_DIM), "linear.bias": (U2_HIDDEN_SIZE,)}
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("projector state must hold exactly linear.weight and linear.bias")
    for name, shape in shapes.items():
        value = state[name]
        if (
            type(value) is not Tensor
            or value.layout != torch.strided
            or value.dtype != torch.float32
            or tuple(value.shape) != shape
            or value.device.type != "cpu"
            or value.requires_grad
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"projector {name} must be a finite FP32 CPU tensor of {shape}")
    if payload["state_digest"] != _state_digest(text, state):
        raise ValueError("projector state digest differs")
    with torch.random.fork_rng(devices=[]):
        projector = U2ContinuousProjector()
    projector.load_state_dict({name: state[name].clone() for name in shapes}, strict=True)
    check_u2_projector(projector)
    return projector


@dataclass(frozen=True, eq=False)
class NativeRequestV1:
    """One canonical :class:`TextRequest` plus an optional caller-owned prefix.

    ``prefix=None`` is a text-only request. The prefix provenance carries the
    conditioning identity (modality, source, encoder, codec); admission
    snapshots it and recomputes every digest from owned bytes.
    """

    request: TextRequest
    prefix: ContinuousPrefixV1 | None = None
    schema_version: str = NATIVE_REQUEST_SCHEMA


@dataclass(frozen=True, eq=False)
class _PrefixPlan:
    """A prechecked request prefix: bounded metadata and exact stored size, no copy yet."""

    prefix: ContinuousPrefixV1
    physical_rows: int
    mask: Tensor
    rows: int
    provenance: str
    nbytes: int

    def digest(self) -> str:
        """Stream the digest an owned snapshot of these rows would have.

        It gathers one chunk of rows at a time and builds the source map, all
        inside the caller's charged scratch allowance; it makes no full copy.
        """
        source = self.mask.nonzero().flatten().contiguous()
        features = self.prefix.features
        return _prefix_digest(
            self.prefix.sample_id,
            self.physical_rows,
            features,
            source,
            self.provenance,
            gather=True,
        )


@dataclass(eq=False)
class _Binding:
    request: TextRequest
    conditioned: bool
    nbytes: int
    prefix: AdmittedPrefix | None = None
    in_flight: int = 1
    accepted: bool = False
    entered: bool = False
    ambiguous: bool = False
    # Set once the owned snapshot exists (text-only bindings start set); a
    # failed snapshot removes the binding before setting it.
    ready: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def held(self) -> bool:
        return self.accepted or self.entered or self.ambiguous


class _NativeRuntime:
    """Driver given to the canonical adapter; it runs only admitted bindings."""

    def __init__(
        self, identity: RuntimeIdentity, run: Callable[[TextRequest, ExecutionControl], str]
    ) -> None:
        self.identity = identity
        self._run = run

    def generate(self, request: TextRequest, control: ExecutionControl) -> str:
        """Run one admitted request through the native sampler."""
        return self._run(request, control)


def _complete(check: Callable[..., None], exc: BaseException) -> None:
    """Run the full completion check while ``exc`` propagates from the runtime.

    A failed check replaces an ordinary exception, so the canonical adapter
    records a runtime error. A non-``Exception`` interruption is never
    replaced or swallowed: the caller re-raises it unchanged, with a note
    naming the failed check, and the canonical adapter caches its receipt.
    """
    try:
        check(full=True)
    except Exception as failure:
        if isinstance(exc, Exception):
            raise failure from exc
        note = f"native completion check failed: {failure}"
        if hasattr(exc, "add_note"):  # Python 3.11+
            exc.add_note(note)
        else:  # Python 3.10: the same PEP 678 attribute, without display
            vars(exc)["__notes__"] = [*getattr(exc, "__notes__", ()), note]


def _project(projector: U2ContinuousProjector, features: Tensor) -> Tensor:
    # U2ContinuousProjector.forward without module dispatch, so no hook can run;
    # autocast is off as there, so the output is FP32.
    linear = projector.linear
    with autocast_off(features.device):
        return F.linear(features.to(torch.float32), linear.weight, linear.bias)


class U2NativeAdapter:
    """Native binding guard around one canonical :class:`U2ReferenceAdapter`.

    Admission checks, before any feature copy, snapshot charge, binding or
    canonical work: the request and prefix metadata, the per-request storage
    bound, the projector feature identity and the conservative native length
    ``P + len(prompt_ids) + 1 + max_new_tokens`` (``P`` valid prefix rows)
    against the bound context capacity. A new binding then charges its exact
    snapshot size under the guard's lock; the snapshot is copied outside the
    lock and either becomes the binding's owned prefix or releases that charge
    exactly once, after the failed copy's tensors are dropped. A duplicate
    caller makes no full copy: it waits for a pending snapshot, then compares
    a digest streamed from its own valid rows one chunk at a time.

    One aggregate bound covers adapter-created prefix storage. Before a
    prefix-carrying call allocates its validity copy or provenance record, it
    charges a scratch allowance (:func:`_scratch_nbytes`, from shape and dtype
    alone) for its mask, source map, provenance, digest and conversion
    chunks, released exactly once when admission ends, on every exit and
    after its scratch is dropped. At every charge, retained and pending
    snapshots plus live scratch allowances stay within
    ``config.max_adapter_prefix_bytes``, so retained prefixes are bounded by
    it minus live scratch. A charge that does not fit raises
    ``LedgerCapacityError`` at once and never waits, so duplicates and
    replays of conditioned requests are refused while the bound is full. The
    lock is held only to compare and update bindings and counters, never
    across copies, hashing, model work or cancellation. Bindings and records
    share ``config.max_entries`` and are never evicted.

    Binding lifetime around the canonical adapter:

    1. The guard compares the full request and prefix digest under its lock:
       identical callers share one binding, and a different text or
       conditioning payload raises ``RequestConflictError`` before canonical
       work.
    2. The canonical adapter rejects a tokenizer digest, an out-of-vocabulary
       prompt or a full ledger before inserting a record; the guard requires
       the exact ``TextRequest`` type first.
    3. Replay returns the cached receipt and a live duplicate raises
       ``RequestInProgressError``; both keep the binding.
    4. The runtime marks the binding entered before any check or projection.
       Runtime exceptions become cached terminal receipts, a ``BaseException``
       is re-raised after caching, and outcomes the guard cannot classify are
       kept as ambiguous.
    5. Cancellation before entry gives the canonical cancelled receipt without
       running the runtime; after entry it is cooperative.
    6. A rejection raised by the canonical adapter releases the charge only when
       the last caller exits and no accepted, entered or ambiguous outcome
       holds the binding; the snapshot is dropped before the charge and ID.

    These are scoped invariants of the supported paths, not a rule about
    exception types: the canonical adapter can raise a ``ValueError`` about an
    existing record (``RequestConflictError`` subclasses it), and its terminal
    receipt construction validates too. The guard keeps conflicting payloads
    from reaching it, valid execution controls make normal finalization valid,
    and runtime entry marks the binding held before anything later can fail.
    A rejection added between record insertion and runtime entry, or a broader
    fault model, would need invariant 6 revisited.

    Inference re-hashes the full model, projector and prefix bytes when it
    consumes a binding, and everything after that check (prefix transfer,
    projection, casting and the sampler) runs under completion cleanup that
    re-hashes them again on every exit: a return, a budget, cancellation or
    error exit, or a ``BaseException``. A failed completion check replaces an
    ordinary exception or terminal and becomes a cached error receipt; an
    interruption propagates unchanged, with a note naming the failed check,
    and the canonical adapter caches its error receipt.

    The projector is copied and frozen at construction and its digest is part
    of the runtime identity: a new projector needs a new adapter, and old
    request IDs never replay with new weights.
    """

    def __init__(
        self,
        bound_checkpoint: BoundCheckpoint,
        projector: U2ContinuousProjector,
        config: NativeConfigV1,
        *,
        feature_identity: Mapping[str, str],
    ) -> None:
        self._forward = U2NativeForward(bound_checkpoint, config)
        self._config = config
        self._feature_identity = _feature_identity(feature_identity, config)
        check_u2_projector(projector)
        owned = copy.deepcopy(projector).to(self._forward.device).requires_grad_(False).eval()
        check_u2_projector(owned, trainable=False)
        for module in owned.modules():
            if any(getattr(module, h, None) for h in _HOOKS):
                raise ValueError("projector modules must not carry hooks")
        state = owned.state_dict()
        if not all(bool(torch.isfinite(value).all()) for value in state.values()):
            raise ValueError("projector state is not finite")
        self._projector = owned
        self._projector_binding = _bindings(owned.linear.weight, owned.linear.bias)
        self._projector_digest = _sha256(
            *(name.encode() + _tensor_bytes(state[name]) for name in sorted(state))
        )
        base = self._forward.identity
        self.identity: RuntimeIdentity = dataclasses.replace(
            base,
            runtime_id=f"{base.runtime_id}+{NATIVE_IMPLEMENTATION}+projector-{self._projector_digest}",
        )
        self._binding_digest = _sha256(
            _canonical(
                {
                    "binding": dict(self._forward.binding),
                    "feature_identity": self._feature_identity,
                    "projector_digest": self._projector_digest,
                    "runtime_id": self.identity.runtime_id,
                }
            ).encode()
        )
        self._lock = threading.Lock()
        self._bindings: dict[str, _Binding] = {}
        self._reserved_bytes = 0  # retained and pending snapshots
        self._scratch_bytes = 0  # live admission scratch allowances
        self._reference = U2ReferenceAdapter(
            _NativeRuntime(self.identity, self._run_admitted), max_entries=config.max_entries
        )

    @property
    def binding_digest(self) -> str:
        """Return the digest of native, model, feature and projector identity."""
        return self._binding_digest

    def _fits(self, nbytes: int) -> bool:
        # Called under the lock: snapshots and live scratch share one bound.
        total = self._reserved_bytes + self._scratch_bytes + nbytes
        return total <= self._config.max_adapter_prefix_bytes

    def _charge_scratch(self, prefix: ContinuousPrefixV1 | None) -> int:
        """Charge one call's admission scratch before it allocates anything."""
        if prefix is None:
            return 0
        _, rows, element_size = _prefix_metadata(prefix, self._config)
        nbytes = _scratch_nbytes(rows, element_size)
        with self._lock:
            if not self._fits(nbytes):
                raise LedgerCapacityError("native prefix storage is full")
            self._scratch_bytes += nbytes
        return nbytes

    def _release_scratch(self, nbytes: int) -> None:
        with self._lock:
            self._scratch_bytes -= nbytes

    def _verify_projector(self, *, full: bool = False) -> None:
        owned = self._projector
        if _bindings(owned.linear.weight, owned.linear.bias) != self._projector_binding:
            raise ValueError("adapter projector storage changed")
        if any(p.requires_grad for p in owned.parameters()) or any(
            getattr(m, h, None) for m in owned.modules() for h in _HOOKS
        ):
            raise ValueError("adapter projector must stay frozen and hook-free")
        if full:
            state = owned.state_dict()
            digest = _sha256(
                *(name.encode() + _tensor_bytes(state[name]) for name in sorted(state))
            )
            if digest != self._projector_digest:
                raise ValueError("adapter projector bytes changed")

    def _admit(self, request: TextRequest, prefix: ContinuousPrefixV1 | None) -> _PrefixPlan | None:
        """Check everything that needs no feature copy, inside the charged scratch."""
        plan = None
        if prefix is not None:
            physical, mask, rows, provenance, record = _precheck_prefix(prefix, self._config)
            nbytes = _prefix_nbytes(rows, prefix.features.element_size(), len(provenance))
            if nbytes > self._config.max_request_prefix_bytes:
                raise ValueError("prefix exceeds the per-request storage bound")
            # Compared as the canonical text would parse, without parsing all of
            # it: each check encodes at most twice the adapter's 256 characters.
            if any(
                not _round_trips_to(record[key], value)
                for key, value in self._feature_identity.items()
            ):
                raise ValueError("prefix feature identity differs from the adapter projector")
            plan = _PrefixPlan(prefix, physical, mask, rows, provenance, nbytes)
        rows = 0 if plan is None else plan.rows
        total = rows + len(request.prompt_ids) + 1 + request.max_new_tokens
        if total > self._forward.capacity:
            raise ValueError(
                f"requested sequence of {total} positions exceeds the admitted context "
                f"capacity of {self._forward.capacity}"
            )
        return plan

    def _reserve(self, request: TextRequest, plan: _PrefixPlan | None) -> tuple[_Binding, bool]:
        """Create or join the request's binding; True means this caller fills it.

        A new conditioned binding is charged its exact snapshot size before
        any feature byte is copied, so pending snapshots count against the
        aggregate bound together with live scratch. A duplicate waits for a
        pending binding outside the lock, then joins only if the digest
        streamed from its own rows, inside its charged scratch, matches.
        """
        candidate: str | None = None
        while True:
            with self._lock:
                binding = self._bindings.get(request.request_id)
                if binding is None:
                    nbytes = 0 if plan is None else plan.nbytes
                    if len(self._bindings) >= self._config.max_entries:
                        raise LedgerCapacityError("native binding ledger is full")
                    if not self._fits(nbytes):
                        raise LedgerCapacityError("native prefix storage is full")
                    binding = _Binding(request, plan is not None, nbytes)
                    if plan is None:
                        binding.ready.set()
                    self._bindings[request.request_id] = binding
                    self._reserved_bytes += nbytes
                    return binding, plan is not None
                if binding.request != request or binding.conditioned != (plan is not None):
                    raise RequestConflictError(
                        "request ID already has a different text or conditioning payload"
                    )
                ready = binding.ready.is_set()
                if ready and (plan is None or candidate is not None):
                    held = None if binding.prefix is None else binding.prefix.digest
                    if held != candidate:
                        raise RequestConflictError(
                            "request ID already has a different text or conditioning payload"
                        )
                    binding.in_flight += 1
                    return binding, False
            if not ready:
                binding.ready.wait()
            elif plan is not None:
                candidate = plan.digest()

    def _fill(self, binding: _Binding, plan: _PrefixPlan) -> None:
        """Copy a reserved prefix outside the lock; a failure releases the charge once.

        On any failure or interruption, including a size mismatch after the
        copy, the snapshot and every finished helper frame's tensors and views
        are dropped before the charge and request ID are released, so a kept
        exception (for example in a failed Future) holds no uncharged copy.
        """
        snapshot: AdmittedPrefix | None = None
        try:
            snapshot = _snapshot_prefix(plan.prefix, plan.physical_rows, plan.mask, plan.provenance)
            if snapshot.nbytes != binding.nbytes:
                raise ValueError("prefix storage changed during admission")
        except BaseException as exc:
            snapshot = None
            _clear_frames(exc)
            with self._lock:
                del self._bindings[binding.request.request_id]
                self._reserved_bytes -= binding.nbytes
                binding.ready.set()
            raise
        with self._lock:
            binding.prefix = snapshot
            binding.ready.set()

    def generate(self, native_request: NativeRequestV1) -> TextResult:
        """Admit, reserve and delegate one native request; replay identical ones."""
        if (
            type(native_request) is not NativeRequestV1
            or native_request.schema_version != NATIVE_REQUEST_SCHEMA
        ):
            raise ValueError("request must be a NativeRequestV1")
        request, prefix = native_request.request, native_request.prefix
        if type(request) is not TextRequest:
            raise ValueError("a native request carries one canonical TextRequest")
        scratch = self._charge_scratch(prefix)
        plan: _PrefixPlan | None = None
        try:
            plan = self._admit(request, prefix)
            binding, owner = self._reserve(request, plan)
            if owner and plan is not None:
                self._fill(binding, plan)
        except BaseException as exc:
            _clear_frames(exc)
            raise
        finally:
            # Admission scratch (mask, provenance, digest chunks) ends here.
            plan = None
            self._release_scratch(scratch)
        outcome = "ambiguous"
        try:
            result = self._reference.generate(request)
            outcome = "accepted"
            return result
        except RequestInProgressError:
            outcome = "accepted"
            raise
        except (ValueError, LedgerCapacityError):
            outcome = "rejected"
            raise
        finally:
            with self._lock:
                binding.in_flight -= 1
                if outcome == "accepted":
                    binding.accepted = True
                elif outcome == "ambiguous":
                    binding.ambiguous = True
                if binding.in_flight == 0 and not binding.held:
                    # The snapshot ends before its charge and ID are released:
                    # a kept exception, or a joined caller's frame, still
                    # references the binding, but no longer its feature copy.
                    binding.prefix = None
                    del self._bindings[request.request_id]
                    self._reserved_bytes -= binding.nbytes

    def cancel(self, request_id: str) -> bool:
        """Delegate a cooperative cancellation signal to the canonical adapter."""
        return self._reference.cancel(request_id)

    def _run_admitted(self, request: TextRequest, control: ExecutionControl) -> str:
        with self._lock:
            binding = self._bindings.get(request.request_id)
            if binding is None or binding.request != request or not binding.ready.is_set():
                raise RuntimeError("request reached the native runtime without its binding")
            binding.entered = True
            prefix = binding.prefix
        forward = self._forward

        def check(*, full: bool = False) -> None:
            forward.verify_frozen(full=full)
            self._verify_projector(full=full)
            if prefix is not None:
                prefix.verify(full=full)

        # Acceptance boundary: every model, projector and prefix byte is
        # re-hashed before inference consumes the binding.
        check(full=True)
        try:
            with torch.inference_mode():
                if prefix is None:
                    projected = torch.zeros(
                        (0, U2_HIDDEN_SIZE), dtype=forward.dtype, device=forward.device
                    )
                else:
                    projected = _project(self._projector, prefix.features.to(forward.device))
                    projected = projected.to(forward.dtype)
            rows = 0 if prefix is None else prefix.rows

            def step(inputs: StepInputs) -> Tensor:
                check()
                logits = forward._step(projected, inputs)
                check()
                return logits

            terminal = generate_blocks(
                request,
                control,
                step,
                tokens=forward.tokens,
                prefix_rows=rows,
                capacity=forward.capacity,
                dtype=forward.dtype,
                device=forward.device,
            )
        except BaseException as exc:
            # Completion boundary for every entered exit after the entry
            # check: projection or casting failures, budget, cancellation and
            # error stops, and interruptions.
            _complete(check, exc)
            raise
        check(full=True)
        return terminal

    def native_provenance(self, request_id: str) -> dict[str, Any] | None:
        """Return the linked native request provenance, or None for an unknown ID.

        It records the prefix row count and content identity; the canonical
        receipt keeps counting only submitted text IDs as prompt tokens. A
        binding whose prefix snapshot is still being copied has no provenance.
        """
        with self._lock:
            binding = self._bindings.get(request_id)
            if binding is None or not binding.ready.is_set():
                return None
            prefix = binding.prefix
            return {
                "schema": NATIVE_REQUEST_SCHEMA,
                "request_id": request_id,
                "request_digest": _sha256(_canonical(dataclasses.asdict(binding.request)).encode()),
                "runtime_id": self.identity.runtime_id,
                "binding_digest": self._binding_digest,
                "projector_digest": self._projector_digest,
                "prefix_sample_id": None if prefix is None else prefix.sample_id,
                "prefix_rows": 0 if prefix is None else prefix.rows,
                "prefix_physical_rows": 0 if prefix is None else prefix.physical_rows,
                "prefix_digest": None if prefix is None else prefix.digest,
                "prefix_provenance": None if prefix is None else json.loads(prefix.provenance_json),
                "accepted": binding.accepted or binding.entered,
                "ambiguous": binding.ambiguous,
            }
