"""Execution adapter of the ``u2_native`` backend: PR #12's v1 text path, wrapped.

Nothing here reimplements the v1 model, objective or sampler, or M14's
observation path (``u2_observations``). This module only connects them to the
``LanguageBackend`` protocol:

* Loading follows the v1 engtest and parity runners: the pinned imported-source
  and checkpoint manifests, the explicit-device runtime check, the tokenizer
  identity, the strict preflight and the strict split loader, then one
  ``U2NativeForward``.
* ``compile`` checks each example's observations
  (``check_example_observations``), renders it with the bound first-turn
  renderer, encodes its target answer as plain text and compiles one v1
  denoising sample per pack with ``compile_text_batch``, as the v1 engtest
  does. ``prepare_pack`` then gives v1's ``prepare_native_batch`` pack when
  the example has no observations and a v2 ``ObservationBatch``, with the rows
  as a prefix before the text, when it has some.
* ``training_terms`` runs ``pack_logits`` (v1's ``U2NativeForward.forward``
  for a v1 pack, the differentiable observation forward for a v2 pack) and
  ``masked_categorical_sums`` per pack and keeps the global weighted CE as one
  term, so ``combine_terms`` is the v1 ``native_objective(...).loss``.
  Observation rows carry no label and no weight; gradients reach their values.
* ``generate`` runs ``generate_blocks`` through a request-local
  ``U2ReferenceAdapter`` over ``U2NativeForward._step``, as
  ``U2NativeAdapter`` does for text-only requests; a prompt with observations
  goes through ``run_prompt``, which passes its rows as the prefix.
* ``encode_context`` makes one ``_run_backbone`` call and returns its final
  ``_rms_norm(plan.norm, hidden)`` states. No vocabulary projection,
  sampling, corruption or text loss runs.
* Opt-in, for a separate experiment: ``attach_backbone_lora`` adds low-rank
  adapters (``src.backends.u2_lora``) to the backbone's attention and dense or
  shared-expert MLP linears. They live outside the bound model, whose weights
  stay frozen and checked; while one is attached, ``training_terms``,
  ``generate`` and ``encode_context`` run with it, and ``training_terms``
  refuses a forward in which an adapted linear was left unchanged
  (``U2BackboneLoRA.check_applied``). Without one nothing changes.

The three digest-covered v1 files are used unchanged. Observations are U2 v2's
simple prefix: ``turn == 0`` rows already projected to the input width (2048),
placed before the first turn's text and counted against the context capacity.
Examples and prompts without observations take exactly the v1 text path.
Nothing is downloaded.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.diffusion_batch import (
    IGNORE_INDEX,
    DenoiseSample,
    TextTokenContract,
    TextTurn,
    compile_text_batch,
)
from ..modules.projector import U2_HIDDEN_SIZE, U2ContinuousProjector
from ..objectives.masked_categorical import masked_categorical_sums
from ..sampling.block_diffusion import generate_blocks
from . import u2_native, u2_observations
from .capabilities import describe_backend
from .execution import (
    BackendBatch,
    BackendCapabilities,
    BackendIdentity,
    CleanContext,
    CompileMode,
    Completion,
    ContextStates,
    Example,
    GenerationOptions,
    LossTerm,
    Observation,
    PositionBudgetError,
    Prompt,
    Turn,
)
from .text_contracts import TextRequest
from .u2_checkpoint import (
    CheckpointError,
    UnsupportedRuntimeError,
    VerifiedFiles,
    json_object,
    load_checkpoint,
    require_import_runtime,
    safe_path,
    verify_manifest,
)
from .u2_lora import U2BackboneLoRA, U2LoRASettings
from .u2_options import (
    ASSET_ENV,
    BACKEND,
    GLOBAL_POLICY,
    MAX_GENERATION_SETTING,
    SAMPLER_FLAGS,
    SAMPLER_MESSAGE,
    U2NativeOptions,
)
from .u2_preflight import U2PreflightRequirements, preflight_u2
from .u2_reference import U2ReferenceAdapter
from .u2_text_renderer import (
    EXPECTED_SPECIAL_TOKEN_IDS,
    MAX_PROMPT_TOKENS,
    TOKENIZER_ARTIFACT_NAMES,
    tokenizer_digest,
)

# The renderer's reserved markers (``u2_text_renderer._INPUT_MARKERS``; a test
# pins the copy). Answer text may not contain them, as engtest captions may not.
_INPUT_MARKERS = (*EXPECTED_SPECIAL_TOKEN_IDS, "<think>", "</think>")
_MANIFEST_LIMIT = 64 * 1024 * 1024  # the bound verify_manifest applies
_CACHE_LIMIT = 4096  # accepted encodings kept per codec; later ones are not cached
_NATIVE_GENERATION = ("block_size", "steps_per_block", "max_model_calls")
# The phrase of every length refusal of v1's ``compile_text_batch`` and v2's
# ``insert_observations`` (and of no other refusal of theirs): ``compile`` raises those as
# ``PositionBudgetError``.
_OVER_POSITIONS = "exceeds max_positions"


class U2AssetError(ValueError):
    """A missing, unreadable, corrupt or mismatched ``u2_native`` asset."""


@contextmanager
def _stage(label: str) -> Iterator[None]:
    """Name the loading stage of an asset failure; runtime and import errors pass."""
    try:
        yield
    except U2AssetError:
        raise
    except (OSError, ValueError) as exc:
        raise U2AssetError(f"u2_native {label} failed: {exc}") from exc


def _given(value: str | None, name: str) -> str:
    """Return one configured asset option; ``create_backend`` names all unset ones first."""
    if value is None:
        raise U2AssetError(
            f"u2_native asset {name} (${ASSET_ENV[name]}) is not configured; nothing is downloaded"
        )
    return value


# Pinned manifest checks, as the v1 engtest applies them before loading.


def _unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _no_constant(value: str) -> Any:
    raise ValueError(f"nonfinite JSON: {value}")


def _strict_json(raw: bytes) -> Any:
    """Parse JSON with no duplicate keys and no NaN or infinite constants."""
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_no_constant)


def _pinned_bytes(path: Path, expected_sha256: str, name: str) -> bytes:
    """Read one bounded manifest and check its pinned SHA256."""
    label = f"u2_native option {name!r}"
    try:
        local = safe_path(path.parent, path.name)
    except CheckpointError as exc:
        raise U2AssetError(f"{label}: {exc}") from exc
    try:
        if not local.is_file() or local.stat().st_size > _MANIFEST_LIMIT:
            raise U2AssetError(f"{label} must name a bounded regular file")
        raw = local.read_bytes()
    except OSError as exc:
        raise U2AssetError(f"{label} could not be read: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise U2AssetError(f"{label} does not match its pinned SHA256")
    return raw


def _pinned_json(path: Path, expected_sha256: str, name: str) -> Any:
    """Read one bounded manifest, check its pinned SHA256 and parse it strictly."""
    raw = _pinned_bytes(path, expected_sha256, name)
    try:
        return _strict_json(raw)
    except (UnicodeError, ValueError, RecursionError) as exc:
        # RecursionError: nesting deeper than the JSON parser's recursion limit.
        # Like every source-option refusal, this names the option, not a stage:
        # no stage has started yet (see _check_source_manifests).
        raise U2AssetError(f"u2_native option {name!r} is not strict JSON: {exc}") from exc


# The JSON type names of parsed values, for refusals of malformed entries.
_JSON_KINDS = {
    type(None): "null",
    bool: "a boolean",
    int: "a number",
    float: "a number",
    str: "a string",
    list: "an array",
}


def _require_objects(entries: Iterable[tuple[object, object]], where: str) -> None:
    """Raise ValueError naming the first manifest entry that is not a JSON object."""
    for key, entry in entries:
        if not isinstance(entry, dict):
            kind = _JSON_KINDS.get(type(entry), type(entry).__name__)
            raise ValueError(f"{where}[{key!r}] is {kind}, not a JSON object")


def _check_source_manifests(options: U2NativeOptions) -> None:
    """Refuse unpinned, swapped or malformed source manifests before anything loads.

    ``source_manifest`` is the six-entry preflight list that ``preflight_u2``
    reads; ``imported_source_manifest`` is the trust manifest (an object with
    a ``files`` object) that ``verify_manifest(kind="source")`` checks.
    """
    # The option checks here (unreadable, unpinned, not strict JSON, wrong shape)
    # run before any loading stage starts, so they name the offending option
    # instead of a stage. That is the deliberate exception to stage naming: the
    # option is what the user has to fix. Only the entry check at the end runs
    # under a stage, the stage of the verifier it guards.
    preflight = _pinned_json(
        Path(_given(options.source_manifest, "source_manifest")),
        _given(options.source_manifest_sha256, "source_manifest_sha256"),
        "source_manifest",
    )
    if not isinstance(preflight, list) or not all(isinstance(e, dict) for e in preflight):
        raise U2AssetError(
            "u2_native option 'source_manifest' must be the six-entry preflight list (a JSON "
            "list of file entries), not the imported-source trust manifest"
        )
    imported = _pinned_json(
        Path(_given(options.imported_source_manifest, "imported_source_manifest")),
        _given(options.imported_source_manifest_sha256, "imported_source_manifest_sha256"),
        "imported_source_manifest",
    )
    if not isinstance(imported, dict) or not isinstance(imported.get("files"), dict):
        raise U2AssetError(
            "u2_native option 'imported_source_manifest' must be the imported-source trust "
            "manifest (a JSON object with a files object), not the six-entry preflight list"
        )
    # verify_manifest(kind="source") calls ``.get`` on the entries it reads, so an
    # entry that is not a JSON object would escape it as AttributeError instead of
    # a named refusal. It accepts no such entry, and it still verifies the rest.
    with _stage("imported-source verification"):
        _require_objects(imported["files"].items(), "imported-source manifest files")


def _check_checkpoint_items(options: U2NativeOptions) -> None:
    """Refuse the checkpoint-manifest shapes that the v1 verifier cannot name.

    ``verify_manifest(kind="checkpoint")`` calls ``.get`` on every ``files``
    item, so an item that is not a JSON object escapes it as AttributeError,
    and JSON nested past the parser's recursion limit escapes as
    RecursionError. This reads the manifest with ``_pinned_json``'s bound and
    pin and refuses those two shapes with a ValueError, which the caller's
    stage names. Everything else is left to ``verify_manifest``, which keeps
    the final say: if this read, the pin or the strict parse fails, it refuses
    the file with its own message.

    Both reads are pinned to the same SHA256, so v1 parses exactly the bytes
    checked here, and a file swapped between the reads fails v1's own pin
    check with a named error. Only a file that fails this read and is then
    replaced by a pinned one before v1 reads it reaches v1 unchecked.
    """
    path = Path(_given(options.asset_manifest, "asset_manifest"))
    expected_sha256 = _given(options.asset_manifest_sha256, "asset_manifest_sha256")
    try:
        raw = _pinned_bytes(path, expected_sha256, "asset_manifest")
    except U2AssetError:
        return
    try:
        data = _strict_json(raw)
    except RecursionError as exc:
        raise ValueError(f"asset manifest is not strict JSON: {exc}") from exc
    except (UnicodeError, ValueError):
        return
    if isinstance(data, dict) and isinstance(data.get("files"), list):
        _require_objects(enumerate(data["files"]), "asset manifest files")


def _verified_vocab_size(files: VerifiedFiles) -> int | None:
    """Return the root ``vocab_size`` of the verified ``config.json``, or None.

    ``files.read`` rechecks the size and SHA256 of the bytes against the
    verified asset manifest, and v1's ``json_object`` parses them, as the
    strict loader does before it validates the config and builds the model
    from it. A failed read raises, for the caller's stage to name. A config
    that the manifest does not list, that does not parse to a JSON object, or
    whose ``vocab_size`` is missing or not an int (``bool`` excluded) gives
    None: preflight, the strict loader and ``validate_split_config`` refuse
    those with their own messages.
    """
    if "config.json" not in files.files:
        return None
    raw = files.read("config.json")
    try:
        config = json_object(raw)
    except (ValueError, RecursionError):
        # CheckpointError (a ValueError) for malformed JSON or a non-object root,
        # a plain ValueError past the int-digit limit, RecursionError past the
        # nesting limit: v1 refuses each of these itself.
        return None
    value = config.get("vocab_size")
    return value if type(value) is int else None


@dataclass(frozen=True, eq=False)
class _Loaded:
    """A strict-loaded checkpoint with its token contract and recorded identity."""

    bound: Any
    contract: TextTokenContract
    profile: str
    model_id: str
    revision: str


def _load_assets(options: U2NativeOptions, device: torch.device) -> _Loaded:
    """Verify and strict-load the pinned assets in the v1 engtest and parity order.

    Malformed manifest entries, and a ``vocab_size`` option that contradicts
    the verified ``config.json`` bytes, are refused before any weight loads.
    """
    _check_source_manifests(options)
    source_root = Path(_given(options.source_root, "source_root"))
    checkpoint_root = Path(_given(options.checkpoint_root, "checkpoint_root"))
    with _stage("imported-source verification"):
        source = verify_manifest(
            source_root,
            Path(_given(options.imported_source_manifest, "imported_source_manifest")),
            expected_sha256=_given(
                options.imported_source_manifest_sha256, "imported_source_manifest_sha256"
            ),
            kind="source",
        )
    require_import_runtime(device)
    if device.type != "cpu":
        backend = getattr(torch, device.type)
        if not backend.is_available() or device.index >= backend.device_count():
            raise UnsupportedRuntimeError("selected indexed device unavailable; no fallback")
    with _stage("asset verification"):
        _check_checkpoint_items(options)
        files = verify_manifest(
            checkpoint_root,
            Path(_given(options.asset_manifest, "asset_manifest")),
            expected_sha256=_given(options.asset_manifest_sha256, "asset_manifest_sha256"),
            kind="checkpoint",
            variant_prefix="nvidia/",
        )
        artifacts = {k: files.read(k) for k in TOKENIZER_ARTIFACT_NAMES if k in files.files}
        config_vocab = _verified_vocab_size(files)
    with _stage("tokenizer identity"):
        digest = tokenizer_digest(artifacts)
    if options.tokenizer_digest is not None and digest != options.tokenizer_digest:
        raise U2AssetError(
            f"u2_native tokenizer identity mismatch: the asset manifest gives {digest}, "
            f"option 'tokenizer_digest' pins {options.tokenizer_digest}"
        )
    with _stage("preflight"):
        report = preflight_u2(
            source_root,
            checkpoint_root,
            U2PreflightRequirements(
                digest,
                "llada2_moe",
                dtype="bfloat16",
                artifact_hashes={k: v["sha256"] for k, v in files.files.items()},
            ),
            source_manifest=Path(_given(options.source_manifest, "source_manifest")),
        )
        report.require_metadata()
    # The vocabulary is known before any weight loads: config_vocab comes from
    # the verified config.json bytes, read and parsed in the asset verification
    # stage with the same verified read and parser as the strict loader, which
    # builds the model from that config. Preflight's own read of config.json is
    # not consulted. So a contradictory option is refused here; U2Backend still
    # checks the loaded identity. A config with no parseable int vocab_size is
    # left to preflight and the loader. The mask, BOA and EOA IDs are compared
    # only after loading: v1 takes them from the loaded runtime identity and
    # tokenizer, not from config.json.
    if config_vocab is not None and options.vocab_size != config_vocab:
        raise U2AssetError(
            f"u2_native options differ from the verified checkpoint metadata: option "
            f"'vocab_size' is {options.vocab_size}, its config.json has {config_vocab}"
        )
    with _stage("checkpoint load"):
        bound, _generator = load_checkpoint(
            files, source, device=device, dtype=torch.bfloat16, preflight=report
        )
    identity = files.identity
    return _Loaded(
        bound=bound,
        contract=TextTokenContract(tokenizer_digest=bound.spec.identity.tokenizer_digest),
        profile="u2_split_v1",
        model_id=f"{identity['repository']}:{identity['variant']}",
        revision=str(identity["revision"]),
    )


def _device(device: object) -> torch.device:
    """Return the explicit placement; there is no default device."""
    if device is None:
        raise ValueError(
            "u2_native requires an explicit device (cpu, cuda:<index> or xpu:<index>); "
            "pass backend_device. The v1 loader has no default placement, and its weights "
            "cannot move after load"
        )
    if not isinstance(device, str | torch.device):
        raise ValueError(f"u2_native device {device!r} is not a torch device")
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"u2_native device {device!r} is not a torch device") from exc
    if resolved.type not in ("cpu", "cuda", "xpu") or (resolved.type == "cpu") != (
        resolved.index is None
    ):
        raise ValueError(
            f"u2_native device must be cpu, cuda:<index> or xpu:<index>; got {str(resolved)!r}"
        )
    return resolved


def create_backend(
    options: U2NativeOptions, *, preset: str, device: Any = None, dtype: Any = None
) -> U2Backend:
    """Build the ``u2_native`` backend from local, pinned assets; nothing is downloaded.

    Args:
        options: Parsed options (:func:`src.backends.u2_options.parse_options`).
        preset: The preset id recorded in the identity.
        device: Required placement: ``cpu``, ``cuda:<index>`` or ``xpu:<index>``.
            The weights load there and stay there.
        dtype: None or ``torch.bfloat16``; the pinned loader fixes BF16.

    Returns:
        The backend over one strict-loaded ``U2NativeForward``.

    Raises:
        U2AssetError: If an asset is unset, unreadable, corrupt or mismatched.
        UnsupportedRuntimeError: If the device or the runtime is unsupported.
    """
    if type(options) is not U2NativeOptions:
        raise TypeError(f"options must be U2NativeOptions; got {type(options).__name__}")
    if not isinstance(preset, str) or not preset or preset != preset.strip():
        raise ValueError("preset must be a trimmed nonempty string")
    if dtype is not None and dtype != torch.bfloat16:
        raise ValueError(
            f"u2_native runs in torch.bfloat16 only (the pinned v1 loader has no "
            f"conversion); got dtype {dtype!r}"
        )
    placement = _device(device)
    missing = options.missing_assets()
    if missing:
        names = ", ".join(f"{name} (${ASSET_ENV[name]})" for name in missing)
        raise U2AssetError(
            f"u2_native assets are not configured: {names}. Set them in backend_options or "
            f"through the preset's environment variables; nothing is downloaded"
        )
    loaded = _load_assets(options, placement)
    config = u2_native.NativeConfigV1(profile=loaded.profile, max_positions=options.max_positions)
    with _stage("native binding"):
        forward = u2_native.U2NativeForward(loaded.bound, config)
    if forward.device != placement:
        raise U2AssetError(
            f"u2_native loaded its model on {forward.device}, not on the requested {placement}"
        )
    if dtype is not None and forward.dtype != dtype:
        raise U2AssetError(
            f"u2_native loaded its model in {forward.dtype}, not in the requested {dtype}"
        )
    return U2Backend(forward, loaded, config, options, preset)


def _remember(cache: dict[Any, tuple[int, ...]], key: Any, value: tuple[int, ...]) -> None:
    if len(cache) < _CACHE_LIMIT:
        cache[key] = value


class U2TextCodec:
    """The v1 first-turn renderer and plain-text answer codec of one bound tokenizer.

    Prompts go through the bound renderer (``BoundTextTokenizer.render``).
    Answers are encoded as the v1 engtest encodes captions: plain text without
    special tokens, refusing reserved markers, special IDs and IDs outside the
    prompt vocabulary. The empty answer is v1's EOA-only target (``TextTurn``).
    Accepted results are cached up to a bound; refusals are not cached.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        prompt_vocab_size: int,
        special_ids: Sequence[int],
        tokenizer_digest: str,
    ) -> None:
        self._tokenizer = tokenizer
        self._prompt_vocab_size = prompt_vocab_size
        self._forbidden = frozenset(EXPECTED_SPECIAL_TOKEN_IDS.values()) | frozenset(
            int(value) for value in special_ids
        )
        self._digest = tokenizer_digest
        self._prompts: dict[tuple[str, str], tuple[int, ...]] = {}
        self._answers: dict[str, tuple[int, ...]] = {}

    def render(self, system: str, user: str) -> tuple[int, ...]:
        """Return the first-turn prompt IDs (BOA excluded) of one system and user text."""
        cached = self._prompts.get((system, user))
        if cached is not None:
            return cached
        rendered = self._tokenizer.render(system_prompt=system, user_text=user)
        if rendered.tokenizer_digest != self._digest:
            raise ValueError("the bound renderer's tokenizer digest differs from the model's")
        ids = tuple(rendered.prompt_ids)
        _remember(self._prompts, (system, user), ids)
        return ids

    def encode_answer(self, text: str) -> tuple[int, ...]:
        """Return the plain-text IDs of one target answer (EOA excluded)."""
        if not isinstance(text, str):
            raise ValueError("the target answer must be a string")
        if not text:
            return ()
        cached = self._answers.get(text)
        if cached is not None:
            return cached
        if any(marker in text for marker in _INPUT_MARKERS):
            raise ValueError("the target answer contains a reserved U2 marker")
        encoded = self._tokenizer.tokenizer(
            text,
            truncation=False,
            max_length=MAX_PROMPT_TOKENS,
            padding=False,
            add_special_tokens=False,
        )
        self._tokenizer.verify_binding()
        ids = tuple(encoded.input_ids)
        if not ids:
            raise ValueError("the target answer encodes to no tokens")
        if any(
            type(value) is not int
            or not 0 <= value < self._prompt_vocab_size
            or value in self._forbidden
            for value in ids
        ):
            raise ValueError("the target answer's tokens fall outside the plain-text prompt domain")
        _remember(self._answers, text, ids)
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode committed answer IDs as plain text, skipping special tokens."""
        text = self._tokenizer.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        self._tokenizer.verify_binding()
        if not isinstance(text, str):
            raise ValueError("the bound tokenizer decoded a non-string")
        return text


class _U2Module(nn.Module):
    """Owns the bound U2 model as ``model``; its placement, dtypes and flags are fixed.

    ``train`` sets only this shell's flag, because the v1 binding requires every
    bound module to stay in eval mode. ``to``, ``cuda``, ``half`` and every other
    ``_apply`` pass only when they would change nothing: the binding records
    tensor identities, devices and dtypes. The shell itself is not callable.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.training = False

    def train(self, mode: bool = True) -> _U2Module:
        """Set this shell's flag only; the bound model stays in eval mode."""
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        return self

    def requires_grad_(self, requires_grad: bool = True) -> _U2Module:
        """Refuse to unfreeze; ``False`` is already the state."""
        if requires_grad:
            raise ValueError("u2_native weights are frozen; the v1 binding has no trainable weight")
        return self

    def _apply(self, fn: Any, recurse: bool = True) -> _U2Module:
        kinds = {(t.dtype, t.device) for t in (*self.model.parameters(), *self.model.buffers())}
        for dtype, device in sorted(kinds, key=str):
            result = fn(torch.empty(0, dtype=dtype, device=device))
            if not isinstance(result, Tensor) or (result.dtype, result.device) != (dtype, device):
                held = ", ".join(sorted({f"{d} on {v}" for d, v in kinds}))
                raise ValueError(
                    f"u2_native weights are fixed where they loaded ({held}); moves and casts "
                    f"are rejected. Pass backend_device to place them, and leave the backend "
                    f"module out of model-wide casts"
                )
        return self

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse direct calls."""
        raise RuntimeError(
            "the u2_native module is not callable; use the backend's compile, "
            "training_terms, generate and encode_context"
        )


@dataclass(frozen=True, eq=False)
class _U2Payload:
    """One compiled pack per example (v1, or v2 with observations) and the seed it drew."""

    packs: tuple[Any, ...]
    seeds: tuple[int, ...]


def _sequence_of(values: object, kind: type) -> bool:
    return (
        isinstance(values, Sequence)
        and not isinstance(values, str | bytes)
        and bool(values)
        and all(isinstance(value, kind) for value in values)
    )


def _split_turns(turns: tuple[Turn, ...], label: str, *, target: bool) -> tuple[str, str, str]:
    """Return (system, user, answer) of v1's one first turn; the answer may be empty."""
    roles = [turn.role for turn in turns]
    rest, answer = turns, ""
    if target:
        if not turns[-1].target:
            raise ValueError(
                f"{label}: u2_native v1 text-only denoising needs a final target answer turn"
            )
        rest, answer = turns[:-1], turns[-1].text
    shape = tuple(turn.role for turn in rest)
    if shape == ("user",):
        return "", rest[0].text, answer
    if shape == ("system", "user"):
        return rest[0].text, rest[1].text, answer
    raise ValueError(
        f"{label}: u2_native v1 renders one first turn: an optional system turn, one user turn"
        f"{' and the final target answer' if target else ''}; got roles {roles}"
    )


def _unused_head(device: torch.device) -> U2ContinuousProjector:
    """Return a zero, unregistered v1 projector for text-only packs.

    ``U2NativeForward.forward`` always takes a trainable projector and projects
    the prefix rows. A text-only pack has none, so this head shapes no logit and
    gets zero gradients. It is built on the meta device (no RNG draw) and never
    registered, so no optimizer parameter is invented.
    """
    with torch.device("meta"):
        head = U2ContinuousProjector()
    head = head.to_empty(device=device)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
    return head


def _run_text(forward: Any, request: TextRequest, control: Any) -> str:
    """``U2NativeAdapter._run_admitted`` for a text-only request, check for check."""
    check = forward.verify_frozen
    check(full=True)
    try:
        with torch.inference_mode():
            projected = torch.zeros((0, U2_HIDDEN_SIZE), dtype=forward.dtype, device=forward.device)

        def step(inputs: Any) -> Tensor:
            check()
            logits = forward._step(projected, inputs)
            check()
            return logits

        terminal = generate_blocks(
            request,
            control,
            step,
            tokens=forward.tokens,
            prefix_rows=0,
            capacity=forward.capacity,
            dtype=forward.dtype,
            device=forward.device,
        )
    except BaseException as exc:
        u2_native._complete(check, exc)
        raise
    check(full=True)
    return terminal


class U2Backend:
    """The ``u2_native`` ``LanguageBackend`` over one strict-loaded ``U2NativeForward``.

    One caller at a time: there is no lock and no cancellation. Every
    generation call keeps its own request ledger, so repeated prompts neither
    replay nor exhaust a shared one.
    """

    def __init__(
        self,
        forward: Any,
        loaded: _Loaded,
        config: Any,
        options: U2NativeOptions,
        preset: str,
    ) -> None:
        tokens = forward.tokens
        expected = (
            ("vocab_size", tokens.vocab_size),
            ("mask_token_id", tokens.mask),
            ("boa_token_id", tokens.boa),
            ("eoa_token_id", tokens.eoa),
        )
        for name, actual in expected:
            if getattr(options, name) != actual:
                raise U2AssetError(
                    f"u2_native options differ from the loaded model's identity: option "
                    f"{name!r} is {getattr(options, name)}, the model has {actual}"
                )
        digest = forward.identity.tokenizer_digest
        if options.tokenizer_digest is not None and options.tokenizer_digest != digest:
            raise U2AssetError(
                f"u2_native tokenizer identity mismatch: the model has {digest}, option "
                f"'tokenizer_digest' pins {options.tokenizer_digest}"
            )
        with _stage("token contract check"):
            forward._check_contract(loaded.contract)
        bound = loaded.bound
        self._forward = forward
        self._contract = loaded.contract
        self._config = config
        self._options = options
        self._codec = U2TextCodec(
            bound.tokenizer,
            prompt_vocab_size=tokens.prompt_vocab_size,
            special_ids=(
                *loaded.contract.tokenizer_special_ids,
                *bound.tokenizer.special_token_ids.values(),
            ),
            tokenizer_digest=digest,
        )
        self.module = _U2Module(bound.model)
        self._lora: U2BackboneLoRA | None = None
        self.input_width = U2_HIDDEN_SIZE
        self.capabilities = BackendCapabilities(describe_backend(BACKEND).capabilities)
        self.identity = BackendIdentity(
            backend=BACKEND,
            preset=preset,
            model_id=loaded.model_id,
            revision=loaded.revision,
            tokenizer_digest=digest,
            implementation_digest=u2_native.implementation_digest(),
            vocab_size=tokens.vocab_size,
            hidden_size=U2_HIDDEN_SIZE,
            mask_token_id=tokens.mask,
            eos_token_ids=(tokens.eoa,),
        )

    @property
    def binding(self) -> Mapping[str, str]:
        """Return the v1 forward's binding record (digests of code, config and weights)."""
        return self._forward.binding

    @property
    def backbone_lora(self) -> U2BackboneLoRA | None:
        """Return the attached backbone adapters, or None (the default: no adapter)."""
        return self._lora

    def attach_backbone_lora(self, settings: U2LoRASettings, *, seed: int) -> U2BackboneLoRA:
        """Attach low-rank adapters to the frozen backbone and return them.

        ``settings`` get the checks and the normal form of ``options.backbone_lora``
        (``src.backends.u2_lora.check_settings``) before any adapter tensor is allocated.
        The adapters (``src.backends.u2_lora.U2BackboneLoRA``) start as a zero change and are
        the only new trainable tensors; the bound model, its flags and its bytes stay as they
        are and are still checked. Until ``detach_backbone_lora``, ``training_terms``,
        ``generate`` and ``encode_context`` add them to the adapted linears. One at a time.
        """
        if self._lora is not None:
            raise ValueError("a backbone LoRA is already attached to this u2_native backend")
        lora = U2BackboneLoRA(self._forward, settings, seed=seed)
        self._lora = lora
        return lora

    def detach_backbone_lora(self, lora: U2BackboneLoRA) -> None:
        """Detach ``lora`` (the attached adapters); the backend runs unadapted again."""
        if lora is not self._lora:
            raise ValueError("these adapters are not the ones attached to this backend")
        self._lora = None

    def _adapted(self) -> AbstractContextManager[dict[str, int] | None]:
        """Apply the attached adapters in this block; with none attached, do nothing.

        With adapters the block gets their changed-call counts (``U2BackboneLoRA.applied``);
        without, None.
        """
        return nullcontext() if self._lora is None else self._lora.applied()

    def embed_tokens(self, token_ids: Tensor) -> Tensor:
        """Embed token IDs with U2's frozen word embeddings, on the model device."""
        if not isinstance(token_ids, Tensor) or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a long tensor")
        vocab = self.identity.vocab_size
        if token_ids.numel() and (int(token_ids.min()) < 0 or int(token_ids.max()) >= vocab):
            raise ValueError(f"token_ids must lie in [0, {vocab})")
        self._forward.verify_frozen()
        plan = self._forward._plan
        return F.embedding(
            token_ids.to(plan.device), plan.embeddings.weight, plan.embeddings.padding_idx
        )

    def compile(
        self, examples: Sequence[Example], *, mode: CompileMode, rng: torch.Generator
    ) -> BackendBatch:
        """Compile one denoising pack per example: v1's, or v2's with observation rows.

        Each example is an optional system turn, one user turn and the final
        target answer, with optional turn-0 observations of ``[N, 2048]`` rows
        (``check_example_observations``; every example is checked before any
        draw). ``rng`` draws one compile seed per example, which fixes that
        pack's corruption exactly as ``compile_text_batch(seed=...)``. Without
        observations the pack is v1's ``prepare_native_batch`` pack; with them
        it is a v2 ``ObservationBatch`` whose rows precede the text, keep their
        autograd graph and count against the context capacity.
        ``target_tokens`` counts the supervised (masked) answer rows;
        observation rows are never supervised. A pack over ``max_positions`` or
        the bound context capacity raises ``PositionBudgetError`` (a
        ``ValueError``), so a training loop can replace that example.
        """
        if not isinstance(rng, torch.Generator):
            raise TypeError("rng must be a torch.Generator")
        if mode not in ("train", "eval"):
            raise ValueError(f"mode must be one of ['eval', 'train']; got {mode!r}")
        if not _sequence_of(examples, Example):
            raise ValueError("compile needs a nonempty sequence of Example")
        example_ids = tuple(example.example_id for example in examples)
        if len(set(example_ids)) != len(example_ids):
            raise ValueError("example_ids must be distinct")
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "u2_native compile cannot run in inference mode (v1 prepares native batches "
                "outside it); use torch.no_grad() for evaluation"
            )
        encoded = []
        for example in examples:
            label = f"example {example.example_id!r}"
            u2_observations.check_example_observations(example.observations, label, self._forward)
            system, user, answer = _split_turns(example.turns, label, target=True)
            try:
                encoded.append(
                    (self._codec.render(system, user), self._codec.encode_answer(answer))
                )
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
        seeds = torch.randint(
            0, 2**63 - 1, (len(encoded),), generator=rng, dtype=torch.int64, device=rng.device
        ).tolist()
        packs = []
        target_tokens = 0
        for index, ((prompt_ids, answer_ids), seed) in enumerate(zip(encoded, seeds, strict=True)):
            label = f"example {example_ids[index]!r}"
            sample = DenoiseSample(
                index,
                (
                    TextTurn(prompt_ids, kind="context"),
                    TextTurn(answer_ids, kind="answer", add_boa=True),
                ),
            )
            try:
                text = compile_text_batch(
                    [sample],
                    contract=self._contract,
                    seed=seed,
                    block_size=self._options.train_block_size,
                    max_positions=self._config.max_positions,
                )
                # The sample ID is ``index``: its observations become the v2 prefix.
                observations = {index: examples[index].observations}
                pack = u2_observations.prepare_pack(text, observations, self._config)
            except ValueError as exc:
                error = PositionBudgetError if _OVER_POSITIONS in str(exc) else ValueError
                raise error(f"{label}: {exc}") from exc
            # ``length`` counts every pack row, the observation rows included.
            if pack.length > self._forward.capacity:
                raise PositionBudgetError(
                    f"{label}: the compiled pack has {pack.length} positions; the bound "
                    f"context capacity is {self._forward.capacity}"
                )
            packs.append(pack)
            target_tokens += int((pack.labels != IGNORE_INDEX).sum())
        return BackendBatch(
            backend=BACKEND,
            mode=mode,
            example_ids=example_ids,
            payload=_U2Payload(tuple(packs), tuple(seeds)),
            target_tokens=target_tokens,
        )

    def training_terms(self, batch: BackendBatch, *, rng: torch.Generator) -> Sequence[LossTerm]:
        """Return the v1 global weighted masked CE as one term.

        ``loss_sum`` is the summed weighted CE of the selected noisy answer rows
        (same position, no shift) and ``effective_weight`` their summed weight,
        so ``combine_terms`` equals ``native_objective(...).loss`` under
        ``prism_global_weighted_masked_ce_v1``. Each pack runs through
        ``pack_logits``: a v2 pack's observation rows get no logit, label or
        weight, and the loss's gradients reach their values. With backbone
        adapters attached (``attach_backbone_lora``) they reach the adapters
        too, for text-only packs as well, and every pack's backbone pass must
        have changed every adapted linear: otherwise
        ``U2LoRANotAppliedError`` lists the ones left out, before the term is
        returned (``U2BackboneLoRA.check_applied``). Under ``torch.no_grad()``
        the term is detached; both forwards always run in grad mode.
        """
        if not isinstance(rng, torch.Generator):
            raise TypeError("rng must be a torch.Generator")
        if (
            not isinstance(batch, BackendBatch)
            or batch.backend != BACKEND
            or not isinstance(batch.payload, _U2Payload)
            or len(batch.payload.packs) != len(batch.example_ids)
        ):
            raise ValueError(f"training_terms needs a {BACKEND} batch")
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "u2_native training_terms cannot run in inference mode; use torch.no_grad() "
                "for evaluation"
            )
        keep_graph = torch.is_grad_enabled()
        forward = self._forward
        lora = self._lora
        numerators, weights, rows = [], [], []
        with torch.enable_grad(), self._adapted() as calls:
            head = _unused_head(forward.device)
            for index, pack in enumerate(batch.payload.packs):
                output = u2_observations.pack_logits(forward, pack, head)
                sums = masked_categorical_sums(output.logits, output.labels, output.weights)
                numerators.append(sums.numerator)
                weights.append(sums.effective_weight)
                supervised = output.rows[
                    (output.labels != IGNORE_INDEX).to(output.rows.device)
                ].cpu()
                rows.append(torch.stack((torch.full_like(supervised, index), supervised), dim=1))
            numerator = numerators[0]
            for value in numerators[1:]:
                numerator = numerator + value
        if lora is not None:
            # One backbone pass per pack (pack_logits), each applying every adapted linear once.
            lora.check_applied(calls or {}, len(batch.payload.packs))
        weight = weights[0]
        for value in weights[1:]:
            weight = weight + value
        if bool(weight > 0) and float(weight) < 1.0 / torch.finfo(weight.dtype).max:
            raise ValueError(
                "global effective weight is too small for finite per-rank backward scaling; "
                "use float64 logits and weights or rescale the weights"
            )
        if not keep_graph:
            numerator = numerator.detach()
        return (
            LossTerm(
                name=GLOBAL_POLICY,
                loss_sum=numerator,
                effective_weight=weight.detach(),
                coefficient=1.0,
                rows=torch.cat(rows),
            ),
        )

    def _sampler_settings(self, native: Mapping[str, Any]) -> dict[str, int]:
        flags = sorted(key for key in native if key in SAMPLER_FLAGS)
        if flags:
            raise ValueError(f"{SAMPLER_MESSAGE}; unsupported sampler option(s): {flags}")
        unknown = sorted(key for key in native if key not in _NATIVE_GENERATION)
        if unknown:
            raise ValueError(
                f"unknown u2_native generation option(s): {unknown}; known options: "
                f"{list(_NATIVE_GENERATION)}"
            )
        options = self._options
        defaults = {
            "block_size": options.sample_block_size,
            "steps_per_block": options.steps_per_block,
            "max_model_calls": options.max_model_calls,
        }
        settings = {}
        for name in _NATIVE_GENERATION:
            value = native.get(name, defaults[name])
            if type(value) is not int or not 1 <= value <= MAX_GENERATION_SETTING:
                raise ValueError(
                    f"u2_native generation option {name!r} must be an integer in "
                    f"[1, {MAX_GENERATION_SETTING}]; got {value!r}"
                )
            settings[name] = value
        if settings["max_model_calls"] > options.max_model_calls:
            raise ValueError(
                f"max_model_calls {settings['max_model_calls']} exceeds the backend budget "
                f"{options.max_model_calls}"
            )
        return settings

    def generate(
        self, prompts: Sequence[Prompt], options: GenerationOptions, *, rng: torch.Generator
    ) -> Sequence[Completion]:
        """Decode each prompt with v1's greedy block-diffusion sampler.

        Native options are ``block_size``, ``steps_per_block`` and
        ``max_model_calls``; the preset gives their defaults. A prompt's turn-0
        observations (``check_prompt_observations``; inference tensors are
        accepted) are decoded as its prefix rows through ``run_prompt`` and
        count against the context capacity; a prompt without observations
        takes v1's text path. Every prompt is checked before any model call.
        Decoding is deterministic, so ``rng`` is not drawn. A runtime failure
        becomes an ``error`` completion, as in v1, with the failure in its
        diagnostics.
        """
        if not isinstance(rng, torch.Generator):
            raise TypeError("rng must be a torch.Generator")
        if not isinstance(options, GenerationOptions):
            raise TypeError("options must be GenerationOptions")
        if not _sequence_of(prompts, Prompt):
            raise ValueError("generation needs a nonempty sequence of Prompt")
        request_ids = [prompt.request_id for prompt in prompts]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("prompt request_ids must be distinct")
        budget = self._options.max_new_tokens
        if options.max_new_tokens > budget:
            raise ValueError(
                f"max_new_tokens {options.max_new_tokens} exceeds the backend budget {budget}"
            )
        if options.max_new_tokens < 1:
            raise ValueError(
                "u2_native max_new_tokens must be at least 1 (a v1 request always decodes)"
            )
        settings = self._sampler_settings(options.native)
        capacity = self._forward.capacity
        requests = []
        observed: dict[str, tuple[Observation, ...]] = {}  # internal request ID -> observations
        for index, prompt in enumerate(prompts):
            label = f"prompt {prompt.request_id!r}"
            rows = u2_observations.check_prompt_observations(
                prompt.observations, label, self._forward
            )
            system, user, _ = _split_turns(prompt.turns, label, target=False)
            try:
                prompt_ids = self._codec.render(system, user)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            # v1's reference adapter refuses these too; here no prompt has run yet.
            vocab = self._forward.identity.vocab_size
            if any(token >= vocab for token in prompt_ids):
                raise ValueError(f"{label}: the rendered prompt has IDs outside the vocabulary")
            # run_prompt places the observation rows at the first positions.
            total = rows + len(prompt_ids) + 1 + options.max_new_tokens
            if total > capacity:
                raise ValueError(
                    f"{label}: requested sequence of {total} positions exceeds the admitted "
                    f"context capacity of {capacity}"
                )
            request_id = f"prompt-{index}"
            if rows:
                observed[request_id] = prompt.observations
            requests.append(
                TextRequest(
                    request_id=request_id,
                    prompt_ids=prompt_ids,
                    tokenizer_digest=self.identity.tokenizer_digest,
                    max_new_tokens=options.max_new_tokens,
                    seed=0,
                    **settings,
                )
            )
        forward = self._forward
        failures: dict[str, str] = {}

        def run(request: TextRequest, control: Any) -> str:
            try:
                if request.request_id in observed:
                    observations = observed[request.request_id]
                    return u2_observations.run_prompt(forward, request, control, observations)
                return _run_text(forward, request, control)
            except Exception as exc:
                failures[request.request_id] = f"{type(exc).__name__}: {exc}"
                raise

        reference = U2ReferenceAdapter(
            u2_native._NativeRuntime(forward.identity, run), max_entries=len(requests)
        )
        completions = []
        for prompt, request in zip(prompts, requests, strict=True):
            with self._adapted():
                result = reference.generate(request)
            usage = result.usage
            completions.append(
                Completion(
                    request_id=prompt.request_id,
                    token_ids=tuple(result.output_ids),
                    text=self._codec.decode(result.output_ids),
                    stop_reason=result.finish_reason,
                    diagnostics={
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "model_calls": usage.model_calls,
                        "observed_model_calls": usage.observed_model_calls,
                        "processed_positions": usage.processed_positions,
                        "observed_processed_positions": usage.observed_processed_positions,
                        "usage_complete": usage.complete,
                        "committed_block_ends": tuple(result.committed_block_ends),
                        "eoa_observed": result.eoa_observed,
                        "error_code": result.error_code,
                        "error": (
                            failures.get(request.request_id)
                            if result.finish_reason == "error"
                            else None
                        ),
                    },
                )
            )
        return tuple(completions)

    def encode_context(self, context: CleanContext) -> ContextStates:
        """Return the final normalized U2 states of a clean context, aligned with its rows.

        One ``_run_backbone`` call over the given embeddings, positions and
        visibility returns ``_rms_norm(plan.norm, hidden)``; that tensor is the
        output, with zeros on invalid rows. Invalid rows get a zero input and
        see only themselves, so no valid row reads them. No vocabulary
        projection, sampling, corruption or text loss runs, and autograd
        reaches ``context.embeds`` when grad mode is on.
        """
        if not isinstance(context, CleanContext):
            raise TypeError("encode_context needs a CleanContext")
        batch, length, width = context.embeds.shape
        if width != self.input_width:
            raise ValueError(
                f"context width {width} differs from the input width {self.input_width}"
            )
        capacity = self._forward.capacity
        if length > capacity:
            raise ValueError(f"context length {length} exceeds the context capacity {capacity}")
        forward = self._forward
        plan = forward._plan
        device, dtype = plan.device, plan.dtype
        valid = context.valid.to(device)
        positions = context.positions.to(device)
        visibility = context.visibility.to(device)
        if bool((positions[valid] >= capacity).any()):
            raise ValueError(f"context positions must lie in [0, {capacity})")
        if bool((valid & ~visibility.any(dim=-1)).any()):
            raise ValueError("every valid context row must see at least one row")
        forward.verify_frozen()
        embeds = torch.where(valid[..., None], context.embeds.to(device=device, dtype=dtype), 0)
        alone = torch.eye(length, dtype=torch.bool, device=device) & ~valid[:, :, None]
        allowed = visibility | alone
        mask = torch.zeros((batch, 1, length, length), dtype=dtype, device=device)
        mask = mask.masked_fill(~allowed[:, None], torch.finfo(dtype).min)
        with self._adapted():
            hidden = u2_native._run_backbone(plan, embeds, torch.where(valid, positions, 0), mask)
        hidden = torch.where(valid[..., None], hidden, 0)
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("context states are not finite")
        forward.verify_frozen()
        rows = torch.arange(length, device=device).expand(batch, length)
        index_map = torch.where(valid, rows, -1)
        return ContextStates(hidden=hidden, valid=valid, index_map=index_map)


__all__ = ("U2AssetError", "U2Backend", "U2TextCodec", "create_backend")
