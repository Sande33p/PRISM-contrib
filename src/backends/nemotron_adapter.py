"""Nemotron-Labs-Diffusion-14B as a PRISM language backend.

:func:`create_backend` builds the pinned bidirectional text checkpoint
(``NemotronLabsDiffusionModel``) from local folders only: the released code
and configuration come from the hash-checked code folder, the weights and
tokenizer from the weights folder. Nothing is downloaded and the
vision-language checkpoint is never selected.

Every row the model sees enters as an input embedding: text through the
native token table (masked rows through the mask token's row) and projected
PRISM observations as continuous rows, followed by
``model.encoder(inputs_embeds=...)``.

The backend renders and tokenizes each conversation, checks it, and hands it
to the Nemotron layout compilers (:mod:`src.layout.nemotron`) as an S0
conversation plan with its token runs. Their layouts are the ones that run:
``compile_alignment`` and ``compile_joint_sft`` for training,
``compile_generation`` for the sampler's prompt rows and ``compile_structured``
for :meth:`NemotronDiffusionBackend.encode_context`. Every task runs alone
(``split_by_task``), one encoder call per example, prompt or context segment,
because the released diffusion branch passes no attention mask. Corruption is
drawn at compile time: one batch seed from the caller's generator, then one
generator per answer seeded by the batch seed, the example ID and the answer
turn (:func:`src.layout.nemotron.draw_corruption` with ``keys``), so an
example's corruption does not depend on its batch, its position or the other
examples.

All attention-mode changes go through
:func:`~src.backends.nemotron_modes.attention_mode`, so a request never
inherits another request's mode, including after a failure.

Generation and the joint SFT objective are separate modules
(``nemotron_generation`` and ``nemotron_joint_sft``) imported on first use.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..layout import nemotron as layouts
from ..layout.plan import ConversationPlan, ObservationSlot, TextSegment, TurnPlan
from . import nemotron_code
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
    Prompt,
    Turn,
)
from .nemotron_modes import attention_mode
from .nemotron_options import (
    BACKEND,
    CODE_DIR_ENV,
    JOINT_SFT,
    MASKED_ALIGNMENT,
    WEIGHTS_DIR_ENV,
    NemotronOptions,
)

ARCHITECTURE = "NemotronLabsDiffusionModel"
MODEL_TYPE = "nemotron_labs_diffusion"
DLM_PARADIGM = "bidirectional"
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 11
MASK_TOKEN_ID = 100
IGNORE_INDEX = -100
WEIGHTS_FILE = "model.safetensors"
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"
SPECIAL_TOKENS_MAP_FILE = "special_tokens_map.json"

# Shape of the released 14B text checkpoint.
RELEASED_SHAPE = MappingProxyType(
    {"num_hidden_layers": 40, "hidden_size": 5120, "block_size": 32, "vocab_size": 131072}
)
RELEASED_TOKENS = MappingProxyType(
    {"bos_token_id": BOS_TOKEN_ID, "eos_token_id": EOS_TOKEN_ID, "mask_token_id": MASK_TOKEN_ID}
)
# Control tokens of the released tokenizer (tokenizer_config.json).
CONTROL_TOKENS = MappingProxyType(
    {"<s>": BOS_TOKEN_ID, "<|im_start|>": 10, "<|im_end|>": EOS_TOKEN_ID, "<SPECIAL_100>": 100}
)
# Tokenizer files of the pinned revision. tokenizer.json is a Git LFS file, so
# its SHA-256 is the revision's LFS object ID. The two settings files hash to
# these values and match the revision's Git blob IDs. For chat_template.jinja
# the revision listing gives only a Git blob ID, so that ID is the pin.
RELEASED_TOKENIZER_SHA256 = MappingProxyType(
    {
        TOKENIZER_FILE: "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
        TOKENIZER_CONFIG_FILE: "50d5c40a1e06a86e8d0fc2d4c6a9bf73ed0ffca7bdad3c9b42cedca48baa25dc",
        SPECIAL_TOKENS_MAP_FILE: "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53",
    }
)
RELEASED_CHAT_TEMPLATE_GIT_BLOB = "a79f5c1cff8be56fa416c5fb55940cfcc8c5fbfe"
_DTYPES = MappingProxyType({"bfloat16": torch.bfloat16, "float32": torch.float32})
# PRISM sources that define this backend's behavior (hashed into the identity).
_IMPLEMENTATION_FILES = (
    "nemotron_adapter.py",
    "nemotron_code.py",
    "nemotron_generation.py",
    "nemotron_joint_sft.py",
    "nemotron_modes.py",
    "nemotron_options.py",
)
# Private-use characters: they mark each turn's content while the chat
# template is split into fixed parts, and never occur in a turn's text.
_MARK_OPEN = "\ue000"
_MARK_CLOSE = "\ue001"
# Exclusive upper bound of the batch seed drawn per compile (int64 range).
_SEED_BOUND = (1 << 63) - 1


class TextCodec(Protocol):
    """Tokenizer and chat template of the backend (no network, no implicit specials).

    ``encode`` never adds BOS or EOS on its own and maps every control-token
    string to its ID. ``render`` applies the native chat template.
    """

    digest: str
    special_ids: frozenset[int]

    def token_id(self, token: str) -> int | None:
        """Return the ID of one vocabulary entry, or None."""
        ...

    def encode(self, text: str) -> list[int]:
        """Return token IDs of ``text`` without added special tokens."""
        ...

    def decode(self, token_ids: Sequence[int], *, skip_special: bool) -> str:
        """Return the text of ``token_ids``."""
        ...

    def render(self, messages: Sequence[Mapping[str, str]], *, add_generation_prompt: bool) -> str:
        """Render ``messages`` with the native chat template."""
        ...


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest_of(mapping: Mapping[str, Any]) -> str:
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + _sha256(payload)


def _git_blob_id(data: bytes) -> str:
    """Return the Git blob ID of ``data``, which the Hub lists for non-LFS files."""
    header = b"blob %d\0" % len(data)
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


# The tokenizer files a codec is built from; the first two are required.
_TOKENIZER_FILES = (
    TOKENIZER_FILE,
    TOKENIZER_CONFIG_FILE,
    CHAT_TEMPLATE_FILE,
    SPECIAL_TOKENS_MAP_FILE,
)


def _read_tokenizer_files(folder: str | os.PathLike[str]) -> dict[str, bytes]:
    """Read each tokenizer file present in ``folder``, once."""
    root = Path(folder)
    found: dict[str, bytes] = {}
    for name in _TOKENIZER_FILES:
        path = root / name
        if path.is_file():
            found[name] = path.read_bytes()
    return found


def verify_released_tokenizer_files(folder: str | os.PathLike[str]) -> Mapping[str, bytes]:
    """Read the tokenizer files in ``folder`` once and check them against the pins.

    Build the codec from the returned bytes (:func:`codec_from_files`), never
    by reading the folder again: a file replaced after this check is then
    never used.

    Args:
        folder: The weights folder.

    Returns:
        The checked bytes of the four files, by file name (read-only).

    Raises:
        FileNotFoundError: If one of the four files is missing.
        ValueError: If a file differs from the pinned revision's.
    """
    found = _read_tokenizer_files(folder)
    for name in (*RELEASED_TOKENIZER_SHA256, CHAT_TEMPLATE_FILE):
        if name not in found:
            raise FileNotFoundError(
                f"{BACKEND} tokenizer file {name} is missing from the weights folder; stage "
                f"the files of {nemotron_code.NEMOTRON_REPO_ID}@{nemotron_code.NEMOTRON_REVISION} "
                "there first (nothing is downloaded)"
            )
    changed = [
        name
        for name, expected in RELEASED_TOKENIZER_SHA256.items()
        if _sha256(found[name]) != expected
    ]
    if _git_blob_id(found[CHAT_TEMPLATE_FILE]) != RELEASED_CHAT_TEMPLATE_GIT_BLOB:
        changed.append(CHAT_TEMPLATE_FILE)
    if changed:
        raise ValueError(
            f"{BACKEND} tokenizer files differ from revision "
            f"{nemotron_code.NEMOTRON_REVISION}: {', '.join(changed)}"
        )
    return MappingProxyType(found)


class LocalTokenizerCodec:
    """Native tokenizer and chat template read from a local folder.

    Built by :func:`codec_from_files` or :func:`load_local_codec`. ``digest``
    covers every file used.
    """

    def __init__(
        self,
        tokenizer: Any,
        chat_template: str,
        template_variables: Mapping[str, str],
        digest: str,
    ) -> None:
        """Wrap a ``tokenizers.Tokenizer`` and its chat template."""
        self._tokenizer = tokenizer
        self._template = chat_template
        self._variables = dict(template_variables)
        self.digest = digest
        self.special_ids = frozenset(
            int(index)
            for index, token in tokenizer.get_added_tokens_decoder().items()
            if token.special
        )

    def token_id(self, token: str) -> int | None:
        """Return the ID of ``token`` or None."""
        return self._tokenizer.token_to_id(token)

    def encode(self, text: str) -> list[int]:
        """Return the IDs of ``text``; no special tokens are added."""
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, token_ids: Sequence[int], *, skip_special: bool) -> str:
        """Return the text of ``token_ids``."""
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=skip_special)

    def render(self, messages: Sequence[Mapping[str, str]], *, add_generation_prompt: bool) -> str:
        """Render ``messages`` with the native template (transformers' sandbox)."""
        from transformers.utils.chat_template_utils import render_jinja_template

        # Any: transformers annotates the returned (texts, indices) pair as str.
        render: Any = render_jinja_template
        rendered, _ = render(
            conversations=[[dict(message) for message in messages]],
            chat_template=self._template,
            add_generation_prompt=add_generation_prompt,
            **self._variables,
        )
        return rendered[0]


def _token_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("content")
    if not isinstance(value, str) or not value:
        raise ValueError(f"tokenizer setting {name!r} must be a token string; got {value!r}")
    return value


def load_local_codec(
    folder: str | os.PathLike[str], *, expected_digest: str | None = None
) -> LocalTokenizerCodec:
    """Load the native tokenizer and chat template from ``folder``.

    Reads ``tokenizer.json``, ``tokenizer_config.json`` and the chat template
    (``chat_template.jinja`` or the ``chat_template`` setting), plus
    ``special_tokens_map.json`` when present, each once, and builds the codec
    from those bytes with :func:`codec_from_files`. Nothing is fetched.

    Args:
        folder: Local folder holding the tokenizer files.
        expected_digest: ``sha256:<hex>`` the files must hash to, or None.

    Returns:
        The codec; its ``digest`` covers every file read.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If the files are inconsistent, add BOS or EOS on their
            own, or do not match ``expected_digest``.
    """
    return codec_from_files(_read_tokenizer_files(folder), expected_digest=expected_digest)


def codec_from_files(
    files: Mapping[str, bytes], *, expected_digest: str | None = None
) -> LocalTokenizerCodec:
    """Build the native tokenizer and chat template from file contents.

    Nothing is read from disk: the digest, the optional ``expected_digest``
    check and the codec all use the given bytes, for example the snapshot
    :func:`verify_released_tokenizer_files` returns.

    Args:
        files: Tokenizer file name to contents; ``tokenizer.json`` and
            ``tokenizer_config.json`` are required.
        expected_digest: ``sha256:<hex>`` the files must hash to, or None.

    Returns:
        The codec; its ``digest`` covers every file given.

    Raises:
        FileNotFoundError: If a required file is missing.
        TypeError: If a file's contents are not ``bytes``.
        ValueError: If a name is not a tokenizer file, the files are
            inconsistent, add BOS or EOS on their own, or do not match
            ``expected_digest``.
    """
    from importlib import import_module

    # By name, as u2_text_tokenizer does: mypy takes the repository's
    # tokenizers/ folder for the package.
    Tokenizer = import_module("tokenizers").Tokenizer

    unknown = sorted(str(name) for name in files if name not in _TOKENIZER_FILES)
    if unknown:
        raise ValueError(f"not {BACKEND} tokenizer files: {', '.join(unknown)}")
    blobs: dict[str, bytes] = {}
    for name in _TOKENIZER_FILES:
        if name in files:
            data = files[name]
            # Immutable bytes: the digest and the codec see the same contents.
            if not isinstance(data, bytes):
                raise TypeError(f"{BACKEND} tokenizer file {name} must be given as bytes")
            blobs[name] = data
        elif name in (TOKENIZER_FILE, TOKENIZER_CONFIG_FILE):
            raise FileNotFoundError(
                f"{BACKEND} tokenizer file {name} is missing from the weights folder; "
                "stage the pinned tokenizer files there (nothing is downloaded)"
            )
    digest = _digest_of({name: _sha256(data) for name, data in blobs.items()})
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(
            f"{BACKEND} tokenizer files hash to {digest}, not the expected {expected_digest}"
        )
    settings = json.loads(blobs[TOKENIZER_CONFIG_FILE].decode("utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"{TOKENIZER_CONFIG_FILE} must hold a JSON object")
    for flag in ("add_bos_token", "add_eos_token"):
        if settings.get(flag):
            raise ValueError(
                f"{TOKENIZER_CONFIG_FILE} sets {flag}; the chat template alone must place "
                "BOS and end-of-turn tokens"
            )
    template = settings.get("chat_template")
    if CHAT_TEMPLATE_FILE in blobs:
        from_file = blobs[CHAT_TEMPLATE_FILE].decode("utf-8")
        if template is not None and template != from_file:
            raise ValueError(
                f"{CHAT_TEMPLATE_FILE} and the chat_template setting disagree; keep one template"
            )
        template = from_file
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"no chat template: expected {CHAT_TEMPLATE_FILE} in the weights folder")
    mapped: dict[str, Any] = {}
    if SPECIAL_TOKENS_MAP_FILE in blobs:
        mapped = json.loads(blobs[SPECIAL_TOKENS_MAP_FILE].decode("utf-8"))
    variables: dict[str, str] = {}
    for name in ("bos_token", "eos_token", "unk_token", "pad_token"):
        primary = _token_text(settings.get(name), name)
        secondary = _token_text(mapped.get(name), name)
        if primary is not None and secondary is not None and primary != secondary:
            raise ValueError(
                f"{name} differs between {TOKENIZER_CONFIG_FILE} and {SPECIAL_TOKENS_MAP_FILE}"
            )
        value = primary if primary is not None else secondary
        if value is not None:
            variables[name] = value
    tokenizer = Tokenizer.from_str(blobs[TOKENIZER_FILE].decode("utf-8"))
    return LocalTokenizerCodec(tokenizer, template, variables, digest)


def verify_codec(codec: TextCodec, *, vocab_size: int) -> None:
    """Check that ``codec`` uses the released control-token IDs.

    Args:
        codec: The tokenizer and template wrapper.
        vocab_size: The model's vocabulary size.

    Raises:
        ValueError: If a control token is missing, maps elsewhere, is not
            special, or an ID is outside the vocabulary.
    """
    if not isinstance(codec.digest, str) or not codec.digest.startswith("sha256:"):
        raise ValueError("the tokenizer digest must be a 'sha256:<hex>' string")
    for token, expected in CONTROL_TOKENS.items():
        found = codec.token_id(token)
        if found != expected:
            raise ValueError(
                f"tokenizer maps {token!r} to {found!r}; the released ID is {expected}"
            )
        if expected not in codec.special_ids:
            raise ValueError(f"tokenizer does not treat {token!r} as a special token")
    if any(index < 0 or index >= vocab_size for index in codec.special_ids):
        raise ValueError(f"a special token ID is outside the model vocabulary ({vocab_size})")


def verify_released_config(
    config: Mapping[str, Any], generation_config: Mapping[str, Any] | None = None
) -> None:
    """Reject any configuration but the pinned bidirectional text checkpoint.

    Args:
        config: The checkpoint's ``config.json`` contents.
        generation_config: Its ``generation_config.json`` contents, if any.

    Raises:
        ValueError: Naming every mismatch (architecture, model type, shape,
            special IDs, paradigm, or vision-language fields).
    """
    problems: list[str] = []
    if config.get("architectures") != [ARCHITECTURE]:
        problems.append(f"architectures is {config.get('architectures')!r}, not [{ARCHITECTURE!r}]")
    if config.get("model_type") != MODEL_TYPE:
        problems.append(f"model_type is {config.get('model_type')!r}, not {MODEL_TYPE!r}")
    auto_map = config.get("auto_map")
    target = auto_map.get("AutoModel") if isinstance(auto_map, Mapping) else None
    if not isinstance(target, str) or target.rsplit(".", 1)[-1] != ARCHITECTURE:
        problems.append(f"auto_map.AutoModel is {target!r}, not the {ARCHITECTURE} class")
    vision = sorted(
        key for key in config if "vision" in key or key in ("text_config", "image_token_id")
    )
    if vision:
        problems.append(f"vision-language fields present ({', '.join(vision)})")
    for key, expected in {**RELEASED_SHAPE, **RELEASED_TOKENS}.items():
        value = config.get(key)
        if type(value) is not int or value != expected:
            problems.append(f"{key} is {value!r}, not {expected}")
    if config.get("dlm_paradigm") != DLM_PARADIGM:
        problems.append(f"dlm_paradigm is {config.get('dlm_paradigm')!r}, not {DLM_PARADIGM!r}")
    if generation_config is not None:
        eos = generation_config.get("eos_token_id")
        if eos not in (EOS_TOKEN_ID, [EOS_TOKEN_ID]):
            problems.append(f"generation eos_token_id is {eos!r}, not {EOS_TOKEN_ID}")
        if generation_config.get("bos_token_id", BOS_TOKEN_ID) != BOS_TOKEN_ID:
            problems.append(f"generation bos_token_id is {generation_config.get('bos_token_id')!r}")
    if problems:
        raise ValueError(
            "not the pinned Nemotron-Labs-Diffusion-14B text checkpoint: " + "; ".join(problems)
        )


def _verify_model(
    model: Any, code: nemotron_code.ReleasedNemotronCode, *, released_shape: bool
) -> None:
    # Any: a check against the bare ``type`` would narrow ``model`` to object.
    released_class: Any = code.model_class
    if not isinstance(model, released_class):
        raise TypeError(
            f"the model must be the released {ARCHITECTURE}; got {type(model).__name__}"
        )
    config = model.config
    problems: list[str] = []
    if getattr(config, "model_type", None) != MODEL_TYPE:
        problems.append(f"model_type is {getattr(config, 'model_type', None)!r}")
    if getattr(config, "dlm_paradigm", None) != DLM_PARADIGM:
        problems.append(f"dlm_paradigm is {getattr(config, 'dlm_paradigm', None)!r}")
    for key, expected in RELEASED_TOKENS.items():
        if getattr(config, key, None) != expected:
            problems.append(f"{key} is {getattr(config, key, None)!r}, not {expected}")
    if released_shape:
        for key, expected in RELEASED_SHAPE.items():
            if getattr(config, key, None) != expected:
                problems.append(f"{key} is {getattr(config, key, None)!r}, not {expected}")
    vocab, width = int(config.vocab_size), int(config.hidden_size)
    if len(model.encoder.layers) != int(config.num_hidden_layers):
        problems.append("the encoder layer count differs from num_hidden_layers")
    if tuple(model.encoder.embed_tokens.weight.shape) != (vocab, width):
        problems.append("the input embedding table does not match vocab_size x hidden_size")
    if tuple(model.diffusion_head.weight.shape) != (vocab, width):
        problems.append("the diffusion head does not match vocab_size x hidden_size")
    if MASK_TOKEN_ID >= vocab:
        problems.append(f"vocab_size {vocab} does not contain the mask ID")
    if problems:
        raise ValueError("unsupported Nemotron model: " + "; ".join(problems))


def implementation_digest() -> str:
    """Return the digest of the pinned released files and this backend's PRISM sources."""
    here = Path(__file__).resolve().parent
    record = {
        "revision": nemotron_code.NEMOTRON_REVISION,
        "released_code": dict(nemotron_code.PINNED_CODE_SHA256),
        "released_config": dict(nemotron_code.PINNED_CONFIG_SHA256),
        "prism": {name: _sha256((here / name).read_bytes()) for name in _IMPLEMENTATION_FILES},
    }
    return _digest_of(record)


# Version of the run record's field set: bump it when a field is added,
# removed or changes meaning.
RUN_IDENTITY_VERSION = 1
# Distributions whose installed versions the run record names.
ENVIRONMENT_PACKAGES = (
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "jinja2",
)
# The transformers-5 overlay, relative to the repository root.
OVERLAY_REQUIREMENTS = "requirements/nemotron-tf5.nodeps.txt"
_REPOSITORY = Path(__file__).resolve().parents[2]
_PRESET_FOLDER = _REPOSITORY / "src" / "conf" / "model"


def _canonical_json(value: Any) -> str:
    """Sorted keys, no spaces, ASCII only, finite numbers only."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_digest(value: Any) -> str:
    return "sha256:" + _sha256(_canonical_json(value).encode("ascii"))


def _file_digest(path: Path) -> str | None:
    return "sha256:" + _sha256(path.read_bytes()) if path.is_file() else None


def effective_options(options: NemotronOptions) -> dict[str, Any]:
    """Return the resolved settings that change what a run computes.

    Each value is coerced to its JSON type, so equal settings compare equal
    however they were written. The two folders and the ``tokenizer_digest``
    pin are left out: a path names a machine, not a setting, and the backend
    identity records what they hold (the code, configuration and tokenizer
    files by hash, the weights by revision and shape).

    Args:
        options: Parsed ``backend_options``.

    Returns:
        A JSON-ready mapping.
    """
    sampling = options.sampling
    return {
        "policy": str(options.policy),
        "precision": str(options.precision),
        "eps": float(options.eps),
        "diffusion_coefficient": float(options.diffusion_coefficient),
        "sampling": {
            "block_length": int(sampling.block_length),
            "threshold": float(sampling.threshold),
            "temperature": float(sampling.temperature),
            "causal_context": bool(sampling.causal_context),
            "use_cache": bool(sampling.use_cache),
        },
        "max_sequence_rows": int(options.max_sequence_rows),
        "max_new_tokens": int(options.max_new_tokens),
    }


def _package_version(name: str) -> str | None:
    """Return the installed version of distribution ``name``, or None."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_manifest() -> dict[str, Any]:
    """Return this process's Python and package versions and the overlay file's digest.

    Versions come from package metadata, so nothing is imported. A missing
    package or overlay file is recorded as None.

    Returns:
        A JSON-ready mapping.
    """
    import platform

    return {
        "python": platform.python_version(),
        "packages": {name: _package_version(name) for name in ENVIRONMENT_PACKAGES},
        "overlay": {
            "path": OVERLAY_REQUIREMENTS,
            "digest": _file_digest(_REPOSITORY / OVERLAY_REQUIREMENTS),
        },
    }


def preset_digest(preset: str) -> str | None:
    """Return ``sha256:<hex>`` of the preset file ``src/conf/model/<preset>.yaml``.

    Returns None if ``preset`` is not a plain file stem or names no file.
    """
    if not preset or preset.startswith(".") or Path(preset).name != preset:
        return None
    return _file_digest(_PRESET_FOLDER / f"{preset}.yaml")


@dataclass(frozen=True)
class NemotronRunIdentity:
    """Versioned run record that links to a backend identity.

    :class:`~src.backends.execution.BackendIdentity` names the revision and
    hashes the code, configuration and tokenizer files. This record embeds
    that identity and its digest and adds what it leaves out: the resolved
    options (:func:`effective_options`), the preset file's digest and the
    environment manifest (:func:`environment_manifest`). Build it with
    :func:`run_identity`. Per-request sampler overrides
    (``GenerationOptions.native``) are not part of a run; record them with
    each request.

    Attributes:
        payload: The record as canonical JSON (sorted keys, no spaces).
    """

    payload: str

    def __post_init__(self) -> None:
        """Reject a payload that is not a canonical record of this version."""
        try:
            record = json.loads(self.payload)
        except (TypeError, ValueError) as error:
            raise ValueError("a run identity payload must be JSON text") from error
        if not isinstance(record, dict) or _canonical_json(record) != self.payload:
            raise ValueError("a run identity payload must be one canonical JSON object")
        version = record.get("run_identity_version")
        if type(version) is not int or version != RUN_IDENTITY_VERSION:
            raise ValueError(f"a run identity payload must be version {RUN_IDENTITY_VERSION}")

    @property
    def digest(self) -> str:
        """``sha256:<hex>`` of ``payload``."""
        return "sha256:" + _sha256(self.payload.encode("ascii"))

    def as_dict(self) -> dict[str, Any]:
        """Return a new copy of the record."""
        record: dict[str, Any] = json.loads(self.payload)
        return record


def run_identity(
    identity: BackendIdentity,
    options: NemotronOptions,
    *,
    environment: Mapping[str, Any] | None = None,
) -> NemotronRunIdentity:
    """Return the run record of a backend with ``identity`` and ``options``.

    Args:
        identity: The backend identity the record links to; its ``preset``
            names the preset file whose digest is recorded.
        options: The backend's parsed options.
        environment: The manifest to record, or None for this process's
            (:func:`environment_manifest`).

    Returns:
        The record; equal inputs give the same payload and digest.

    Raises:
        TypeError: If ``environment`` holds a value JSON cannot represent.
        ValueError: If a value is not finite.
    """
    linked = asdict(identity)
    manifest = environment_manifest() if environment is None else dict(environment)
    record = {
        "run_identity_version": RUN_IDENTITY_VERSION,
        "backend_identity": linked,
        "backend_identity_digest": _json_digest(linked),
        "options": effective_options(options),
        "preset_digest": preset_digest(identity.preset),
        "environment": manifest,
        "environment_digest": _json_digest(manifest),
    }
    return NemotronRunIdentity(_canonical_json(record))


def _param_dtype(options: NemotronOptions, dtype: torch.dtype | None) -> torch.dtype:
    wanted = _DTYPES[options.precision]
    if dtype is not None and dtype != wanted:
        raise ValueError(
            f"dtype {dtype} contradicts backend_options.precision {options.precision!r}"
        )
    return wanted


def _required_folder(value: str | None, key: str, env: str) -> Path:
    if value is None:
        raise ValueError(
            f"{BACKEND} needs backend_options.{key}; set {env} to the local folder "
            "(nothing is downloaded)"
        )
    path = Path(value)
    if not path.is_dir():
        raise FileNotFoundError(f"{BACKEND} backend_options.{key} is not a folder ({env})")
    return path


def _place(model: nn.Module, *, dtype: torch.dtype, device: torch.device | None) -> nn.Module:
    """Cast parameters, rebuild the rotary tables in FP32, move and freeze."""
    model.to(dtype=dtype)
    encoder: Any = model.encoder  # released code: its submodules are untyped
    rotary = encoder.rotary_emb
    # inv_freq is a non-persistent buffer: rebuild it from the config in FP32,
    # as native construction does, instead of keeping a cast or meta copy.
    encoder.rotary_emb = type(rotary)(config=encoder.config)
    if device is not None:
        model.to(device=device)
    leftover = [
        name
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
        if tensor.is_meta
    ]
    if leftover:
        raise RuntimeError(f"tensors left unloaded on the meta device: {', '.join(leftover[:5])}")
    model.requires_grad_(False)
    return model.eval()


def load_local_model(
    code: nemotron_code.ReleasedNemotronCode,
    config: Mapping[str, Any],
    weights_dir: str | os.PathLike[str],
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> nn.Module:
    """Build the released model and load ``model.safetensors`` from a local folder.

    The model is built on the meta device and the weights are assigned
    strictly (every key, nothing extra). Nothing is fetched and no code from
    the weights folder is executed.

    Args:
        code: The verified released modules.
        config: The pinned ``config.json`` contents.
        weights_dir: Local folder holding ``model.safetensors``.
        dtype: Parameter dtype.
        device: Target device, or None for CPU.

    Returns:
        The frozen model in eval mode.

    Raises:
        FileNotFoundError: If the weights file is missing.
        ValueError: If the folder's ``config.json`` differs from the pin.
        RuntimeError: If the checkpoint keys do not match the model.
    """
    from safetensors.torch import load_file

    root = Path(weights_dir)
    local_config = root / nemotron_code.CONFIG_FILE
    if local_config.is_file():
        found = _sha256(local_config.read_bytes())
        if found != nemotron_code.PINNED_CONFIG_SHA256[nemotron_code.CONFIG_FILE]:
            raise ValueError(
                f"the weights folder's {nemotron_code.CONFIG_FILE} is not the pinned revision's"
            )
    weights = root / WEIGHTS_FILE
    if not weights.is_file():
        raise FileNotFoundError(
            f"{BACKEND} weights file {WEIGHTS_FILE} is missing from the weights folder; stage "
            f"{nemotron_code.NEMOTRON_REPO_ID}@{nemotron_code.NEMOTRON_REVISION} there first "
            "(nothing is downloaded)"
        )
    config_class: Any = code.config_class  # a PretrainedConfig subclass from the released code
    settings = config_class.from_dict(dict(config))
    with torch.device("meta"):
        model = code.model_class(settings)
    model.load_state_dict(load_file(str(weights)), strict=True, assign=True)
    return _place(model, dtype=dtype, device=device)


@dataclass(frozen=True, eq=False)
class CompactSequence:
    """One example or prompt laid out as a compact, unpadded row sequence.

    A compiled batch holds one per example as a read-only view of the clean
    rows the layout compiler laid out for it. :meth:`NemotronDiffusionBackend._layout`
    builds the same rows the way M13 did; the tests use it as the M13 reference.

    Attributes:
        token_ids: ``[L]`` long; the clean token ID of each text row and
            ``IGNORE_INDEX`` on observation rows (never an input ID).
        is_token: ``[L]`` bool; True on text rows.
        answer: ``[L]`` bool; True on the target answer's tokens and its
            end-of-turn token, the only rows a loss may supervise.
        segments: ``(start, stop, rows)`` spans in order; ``rows`` is None for
            a text span and the observation tensor for a continuous span.
    """

    token_ids: Tensor
    is_token: Tensor
    answer: Tensor
    segments: tuple[tuple[int, int, Tensor | None], ...]

    @property
    def length(self) -> int:
        """Return the number of rows."""
        return int(self.token_ids.shape[0])


@dataclass(frozen=True, eq=False)
class MaskDraw:
    """Corruption of one example's answer under ``nemotron_masked_alignment``.

    A compiled batch holds it as a view of the layout corruption, on the
    rows of the example's :class:`CompactSequence`.

    Attributes:
        t: 0-d FP32 time drawn uniformly from [0, 1).
        p: 0-d FP32 masking probability ``(1 - eps) * t + eps``.
        masked: ``[L]`` bool; selected answer rows (always inside ``answer``).
    """

    t: Tensor
    p: Tensor
    masked: Tensor


@dataclass(frozen=True, eq=False)
class NemotronPayload:
    """Compiled batch contents owned by this backend.

    Attributes:
        policy: The training policy the batch was compiled for.
        sequences: One compact sequence per example, in order (a view of
            the clean rows of ``layout``, or of the example's full prompt
            when it has no target).
        draws: Under ``nemotron_masked_alignment`` the view of each example's
            corruption (None for an example without a target); None under
            ``nemotron_joint_sft``.
        layout: The compiled training layout of the examples with a target
            (sample ID = position in the batch), or None if none has one.
        corruption: The layout corruption per ``(sample ID, answer turn)``,
            drawn at compile time; None means the batch was never drawn.
        observations: ``(sample ID, slot)`` to the slot's projected rows on
            the model device and dtype.
        seed: The batch seed drawn from the compile generator.
    """

    policy: str
    sequences: tuple[CompactSequence, ...]
    draws: tuple[MaskDraw | None, ...] | None
    layout: layouts.NemotronLayout | None = None
    corruption: Mapping[tuple[int, int], layouts.AnswerCorruption] | None = None
    observations: Mapping[tuple[int, int], Tensor] | None = None
    seed: int | None = None


@dataclass(frozen=True, eq=False)
class _Rendered:
    """One conversation rendered, tokenized and checked (M13's checks), before layout."""

    label: str
    roles: tuple[str, ...]
    texts: tuple[str, ...]
    headers: tuple[tuple[int, ...], ...]
    contents: tuple[tuple[int, ...], ...]
    observations: tuple[tuple[Observation, ...], ...]
    answer: tuple[tuple[int, ...], str, tuple[int, ...]] | None
    closing: tuple[int, ...]

    def pieces(self) -> list[tuple[list[int] | Tensor, bool]]:
        """Return M13's pieces: token runs and observation rows, and whether each is answer."""
        found: list[tuple[list[int] | Tensor, bool]] = []
        for header, observations, content in zip(
            self.headers, self.observations, self.contents, strict=True
        ):
            found.append((list(header), False))
            found.extend((obs.rows, False) for obs in observations)
            found.append((list(content), False))
        if self.answer is not None:
            header, _, ids = self.answer
            found.append((list(header), False))
            found.append(([*ids, EOS_TOKEN_ID], True))
        elif self.closing:
            found.append((list(self.closing), False))
        return found


@dataclass(frozen=True, eq=False)
class _Conversation:
    """A conversation in the layout compilers' input form, with its observation rows."""

    tokens: layouts.ConversationTokens
    rows: dict[tuple[int, int], Tensor]
    originals: dict[tuple[int, int], Tensor]


def _marker(index: int) -> str:
    return f"{_MARK_OPEN}{index}{_MARK_CLOSE}"


def _sequence_view(
    conversation: _Conversation, layout: layouts.NemotronLayout | None
) -> CompactSequence:
    """Return the clean rows laid out for one conversation as a compact sequence.

    A conversation with a target is read from the training layout (its
    clean stream; noisy copies are left out). One without a target is laid
    out as a structured request (every turn and the closing text), the rows
    M13 laid out for it.
    """
    tokens = conversation.tokens
    if tokens.plan.target_turns:
        assert layout is not None
        (task,) = (task for task in layout.tasks if task.sample_id == tokens.sample_id)
        rows = layout.rows[task.start : task.stop]
    else:
        rows = layouts.compile_structured([tokens]).rows
    clean = [row for row in rows if row.kind in (layouts.TEXT, layouts.OBSERVATION)]
    ids: list[int] = []
    answer: list[bool] = []
    segments: list[tuple[int, int, Tensor | None]] = []
    start = 0
    while start < len(clean):
        first = clean[start]
        stop = start + 1
        while stop < len(clean) and (clean[stop].kind, clean[stop].slot) == (
            first.kind,
            first.slot,
        ):
            stop += 1
        if first.kind == layouts.OBSERVATION:
            segments.append((start, stop, conversation.originals[(first.sample_id, first.slot)]))
            ids.extend([IGNORE_INDEX] * (stop - start))
            answer.extend([False] * (stop - start))
        else:
            segments.append((start, stop, None))
            ids.extend(row.token for row in clean[start:stop])
            answer.extend(row.offset >= 0 for row in clean[start:stop])
        start = stop
    token_ids = torch.tensor(ids, dtype=torch.long)
    return CompactSequence(
        token_ids=token_ids,
        is_token=token_ids != IGNORE_INDEX,
        answer=torch.tensor(answer, dtype=torch.bool),
        segments=tuple(segments),
    )


def _draw_view(
    tokens: layouts.ConversationTokens,
    sequence: CompactSequence,
    corruption: Mapping[tuple[int, int], layouts.AnswerCorruption],
) -> MaskDraw | None:
    """Return one example's alignment corruption on its compact sequence's rows."""
    if not tokens.plan.target_turns:
        return None
    (turn_id,) = tokens.plan.target_turns
    record = corruption[(tokens.sample_id, turn_id)]
    masked = torch.zeros(sequence.length, dtype=torch.bool)
    masked[sequence.answer] = torch.tensor(record.masked, dtype=torch.bool)
    return MaskDraw(
        t=torch.tensor(record.t, dtype=torch.float32),
        p=torch.tensor(record.p, dtype=torch.float32),
        masked=masked,
    )


def _context_request(sample_id: int, rows: int) -> layouts.ConversationTokens:
    """One clean-context segment as a structured request for ``compile_structured``.

    The segment's rows are one observation slot of a turn with no template
    text. The request is a placeholder answer turn with no header: the
    compiler lays out the turns before a requested answer and its header,
    never the answer itself, so the task holds the segment's rows alone at
    positions 0, 1, ...
    """
    slot = ObservationSlot(sample_id, 0, 0, "context")
    plan = ConversationPlan(
        sample_id,
        (
            TurnPlan("user", (slot,)),
            TurnPlan("assistant", (TextSegment("request"),), target=True),
        ),
    )
    tokens = (layouts.TurnTokens((), ()), layouts.TurnTokens((), ((EOS_TOKEN_ID,),)))
    return layouts.ConversationTokens(plan, tokens, {slot.key: rows})


class NemotronDiffusionBackend:
    """The ``nemotron_diffusion`` LanguageBackend (built by :func:`create_backend`)."""

    def __init__(
        self,
        *,
        options: NemotronOptions,
        preset: str,
        code: nemotron_code.ReleasedNemotronCode,
        model: nn.Module,
        codec: TextCodec,
        model_id: str,
        released_shape: bool,
    ) -> None:
        """Verify the model and codec and record the identity."""
        _verify_model(model, code, released_shape=released_shape)
        config: Any = model.config
        verify_codec(codec, vocab_size=int(config.vocab_size))
        self.options = options
        # Any: the released model's submodules (encoder, diffusion_head, config)
        # come from its own code, so nn.Module typing cannot see them.
        self.module: Any = model
        self._codec = codec
        self._eos_text = codec.decode([EOS_TOKEN_ID], skip_special=False)
        self.input_width = int(config.hidden_size)
        self.identity = BackendIdentity(
            backend=BACKEND,
            preset=preset,
            model_id=model_id,
            revision=nemotron_code.NEMOTRON_REVISION,
            tokenizer_digest=codec.digest,
            implementation_digest=implementation_digest(),
            vocab_size=int(config.vocab_size),
            hidden_size=int(config.hidden_size),
            mask_token_id=MASK_TOKEN_ID,
            eos_token_ids=(EOS_TOKEN_ID,),
        )
        # Links to the identity and adds the options, preset and environment.
        self.run_identity = run_identity(self.identity, options)
        self.capabilities = BackendCapabilities(describe_backend(BACKEND).capabilities)

    # ------------------------------------------------------------------ text

    def _template_turns(
        self, turns: tuple[Turn, ...], *, target: bool, label: str
    ) -> tuple[Turn, ...]:
        """Apply the pinned chat template's assistant-turn rules before rendering.

        The template runs without thinking (its default). It writes an empty
        ``<think></think>`` block before each assistant turn that has no
        thinking tag and trims the turn. A tagged turn keeps its own tags
        instead, and loses its reasoning when a user turn follows. So an
        assistant turn may not contain a thinking tag: then the empty block
        always ends the assistant header, as it ends the generation prompt.
        The trailing whitespace that the template trims is stripped here, so
        the answer is laid out as rendered. System and user text stays verbatim.

        Raises:
            ValueError: If an assistant turn contains ``<think>`` or ``</think>``.
        """
        prepared: list[Turn] = []
        for index, turn in enumerate(turns):
            if turn.role != "assistant":
                prepared.append(turn)
                continue
            answer = target and index == len(turns) - 1
            where = f"{label} answer" if answer else f"{label} turn {index}"
            for tag in ("<think>", "</think>"):
                if tag in turn.text:
                    raise ValueError(
                        f"{where} contains {tag!r}; assistant turn text may not carry "
                        "thinking tags (the chat template runs without thinking)"
                    )
            prepared.append(Turn(turn.role, turn.text.rstrip(), turn.target))
        return tuple(prepared)

    def _fixed_parts(
        self, turns: Sequence[Turn], *, add_generation_prompt: bool, label: str
    ) -> list[str]:
        """Split the rendered template into the fixed text around each turn's content.

        The turns come from :meth:`_template_turns`, so the pinned template
        renders their text verbatim; any other rewrite is refused.
        """
        markers = [_marker(index) for index in range(len(turns))]
        rendered = self._codec.render(
            [
                {"role": turn.role, "content": marker}
                for turn, marker in zip(turns, markers, strict=True)
            ],
            add_generation_prompt=add_generation_prompt,
        )
        parts: list[str] = []
        cursor = 0
        for index, marker in enumerate(markers):
            at = rendered.find(marker, cursor)
            if at < 0 or rendered.count(marker) != 1:
                raise ValueError(
                    f"{label}: the chat template must render turn {index}'s content exactly "
                    "once, in order"
                )
            parts.append(rendered[cursor:at])
            cursor = at + len(marker)
        parts.append(rendered[cursor:])
        if any(_MARK_OPEN in part or _MARK_CLOSE in part for part in parts):
            raise ValueError(f"{label}: the chat template rendered turn content outside its turn")
        actual = self._codec.render(
            [{"role": turn.role, "content": turn.text} for turn in turns],
            add_generation_prompt=add_generation_prompt,
        )
        assembled = parts[0] + "".join(t.text + p for t, p in zip(turns, parts[1:], strict=True))
        if actual != assembled:
            raise ValueError(
                f"{label}: the chat template rewrites turn text; PRISM needs it verbatim"
            )
        return parts

    def _content_ids(self, text: str, where: str) -> list[int]:
        if _MARK_OPEN in text or _MARK_CLOSE in text:
            raise ValueError(f"{where} contains a reserved private-use character")
        ids = self._codec.encode(text)
        control = sorted({token for token in ids if token in self._codec.special_ids})
        if control:
            raise ValueError(
                f"{where} contains special token IDs {control}; turn text may not carry "
                "BOS, role, end-of-turn, mask or unknown tokens"
            )
        return ids

    def _render(
        self,
        turns: tuple[Turn, ...],
        observations: tuple[Observation, ...],
        *,
        target: bool,
        add_generation_prompt: bool,
        label: str,
    ) -> _Rendered:
        """Render and tokenize one conversation and check it (M13's checks, in M13's order)."""
        turns = self._template_turns(turns, target=target, label=label)
        if target:
            history = turns[:-1]
            if not history:
                raise ValueError(f"{label}: a target answer needs at least one prompt turn")
            prompt_parts = self._fixed_parts(history, add_generation_prompt=True, label=label)
            full_parts = self._fixed_parts(turns, add_generation_prompt=False, label=label)
            if full_parts[: len(history)] != prompt_parts[: len(history)]:
                raise ValueError(
                    f"{label}: the template renders the history differently with the answer"
                )
            if full_parts[len(history)] != prompt_parts[len(history)]:
                raise ValueError(f"{label}: the answer header differs from the generation prompt")
            if not full_parts[-1].startswith(self._eos_text):
                raise ValueError(
                    f"{label}: the template must close the answer with {self._eos_text!r}"
                )
            parts = prompt_parts
            closing = ""
            body = history
        else:
            parts = self._fixed_parts(
                turns, add_generation_prompt=add_generation_prompt, label=label
            )
            closing = parts[-1]
            body = turns
        width = self.input_width
        headers: list[tuple[int, ...]] = []
        contents: list[tuple[int, ...]] = []
        placed: list[tuple[Observation, ...]] = []
        texts: list[str] = []
        for index, turn in enumerate(body):
            headers.append(tuple(self._codec.encode(parts[index])))
            texts.append(parts[index])
            here = tuple(obs for obs in observations if obs.turn == index)
            for obs in here:
                if int(obs.rows.shape[1]) != width:
                    raise ValueError(
                        f"{label}: observation {obs.source!r} has width {obs.rows.shape[1]}; "
                        f"the backend input width is {width}"
                    )
            placed.append(here)
            contents.append(tuple(self._content_ids(turn.text, f"{label} turn {index}")))
            texts.append(turn.text)
        answer = None
        closing_ids: tuple[int, ...] = ()
        if target:
            header = parts[len(body)]
            text = turns[-1].text
            answer = (
                tuple(self._codec.encode(header)),
                text,
                tuple(self._content_ids(text, f"{label} answer")),
            )
            texts.extend((header, text, self._eos_text))
        elif closing:
            closing_ids = tuple(self._codec.encode(closing))
            texts.append(closing)
        rendered = _Rendered(
            label=label,
            roles=tuple(turn.role for turn in body),
            texts=tuple(turn.text for turn in body),
            headers=tuple(headers),
            contents=tuple(contents),
            observations=tuple(placed),
            answer=answer,
            closing=closing_ids,
        )
        pieces = rendered.pieces()
        joint = self._codec.encode("".join(texts))
        separate = [token for piece, _ in pieces if isinstance(piece, list) for token in piece]
        if joint != separate:
            raise ValueError(f"{label}: tokenization changes across a template boundary")
        rows = 0
        bos: list[int] = []
        for piece, _ in pieces:
            if isinstance(piece, list):
                bos.extend(rows + i for i, token in enumerate(piece) if token == BOS_TOKEN_ID)
                rows += len(piece)
            else:
                rows += int(piece.shape[0])
        if not rows:
            raise ValueError(f"{label} renders to no rows")
        if rows > self.options.max_sequence_rows:
            raise ValueError(
                f"{label} needs {rows} rows; max_sequence_rows is {self.options.max_sequence_rows}"
            )
        if bos not in ([], [0]):
            raise ValueError(f"{label}: BOS may appear once, as the first row; found rows {bos}")
        return rendered

    def _layout(
        self,
        turns: tuple[Turn, ...],
        observations: tuple[Observation, ...],
        *,
        target: bool,
        add_generation_prompt: bool,
        label: str,
    ) -> CompactSequence:
        """Lay out one conversation as M13 did: one compact sequence of its pieces.

        Training, generation and :meth:`encode_context` run the layout
        compilers' rows instead; this is M13's reference layout, which the
        tests compare them with.
        """
        rendered = self._render(
            turns,
            observations,
            target=target,
            add_generation_prompt=add_generation_prompt,
            label=label,
        )
        token_ids: list[Tensor] = []
        answer_rows: list[Tensor] = []
        segments: list[tuple[int, int, Tensor | None]] = []
        start = 0
        for piece, is_answer in rendered.pieces():
            if isinstance(piece, list):
                if not piece:
                    continue
                ids = torch.tensor(piece, dtype=torch.long)
                rows = None
            else:
                ids = torch.full((int(piece.shape[0]),), IGNORE_INDEX, dtype=torch.long)
                rows = piece
            stop = start + int(ids.shape[0])
            token_ids.append(ids)
            answer_rows.append(torch.full_like(ids, is_answer, dtype=torch.bool))
            segments.append((start, stop, rows))
            start = stop
        sequence = torch.cat(token_ids)
        return CompactSequence(
            token_ids=sequence,
            is_token=sequence != IGNORE_INDEX,
            answer=torch.cat(answer_rows),
            segments=tuple(segments),
        )

    def _segment(self, text: str, where: str) -> TextSegment:
        try:
            return TextSegment(text)
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from error

    def _conversation(self, rendered: _Rendered, sample_id: int) -> _Conversation:
        """Return a rendered conversation as an S0 plan with its token runs and rows.

        A turn's observations become its slots, in order, before its text, as
        M13 placed them. A target answer is its text run plus the EOS run.
        """
        label = rendered.label
        device, dtype = self._device, self._dtype
        plans: list[TurnPlan] = []
        tokens: list[layouts.TurnTokens] = []
        slot_rows: dict[layouts.SlotKey, int] = {}
        rows: dict[tuple[int, int], Tensor] = {}
        originals: dict[tuple[int, int], Tensor] = {}
        for turn_id, (role, text, header, content, observations) in enumerate(
            zip(
                rendered.roles,
                rendered.texts,
                rendered.headers,
                rendered.contents,
                rendered.observations,
                strict=True,
            )
        ):
            items: list[TextSegment | ObservationSlot] = []
            for obs in observations:
                slot = ObservationSlot(sample_id, turn_id, len(rows), f"observation-{len(rows)}")
                items.append(slot)
                slot_rows[slot.key] = int(obs.rows.shape[0])
                rows[(sample_id, slot.slot)] = obs.rows.to(device=device, dtype=dtype)
                originals[(sample_id, slot.slot)] = obs.rows
            if content:
                items.append(self._segment(text, f"{label} turn {turn_id}"))
            plans.append(TurnPlan(role, tuple(items)))  # type: ignore[arg-type]
            tokens.append(layouts.TurnTokens(header, (content,) if content else ()))
        if rendered.answer is not None:
            header, text, ids = rendered.answer
            if not ids or not text.strip():
                raise ValueError(
                    f"{label}: the target answer is blank; a layout plan needs answer text"
                )
            where = f"{label} answer"
            plans.append(TurnPlan("assistant", (self._segment(text, where),), target=True))
            tokens.append(layouts.TurnTokens(header, (ids,), (EOS_TOKEN_ID,)))
        conversation = layouts.ConversationTokens(
            ConversationPlan(sample_id, tuple(plans)),
            tuple(tokens),
            slot_rows,
            closing=rendered.closing,
        )
        return _Conversation(conversation, rows, originals)

    # ------------------------------------------------------------- embeddings

    @property
    def _device(self) -> torch.device:
        return self.module.encoder.embed_tokens.weight.device

    @property
    def _dtype(self) -> torch.dtype:
        return self.module.encoder.embed_tokens.weight.dtype

    def embed_tokens(self, token_ids: Tensor) -> Tensor:
        """Embed token IDs with the native input embedding table.

        Args:
            token_ids: Long tensor of IDs inside the vocabulary.

        Returns:
            Embeddings on the model device, ``[*token_ids.shape, hidden]``.
        """
        if not isinstance(token_ids, Tensor) or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a long tensor")
        vocab = self.identity.vocab_size
        if token_ids.numel() and (int(token_ids.min()) < 0 or int(token_ids.max()) >= vocab):
            raise ValueError(f"token_ids must lie in [0, {vocab})")
        return self.module.encoder.embed_tokens(token_ids.to(self._device))

    def _embed_sequence(self, sequence: CompactSequence, masked: Tensor | None = None) -> Tensor:
        """Return ``[L, D]`` input rows: native embeddings and continuous rows."""
        device, dtype = self._device, self._dtype
        table = self.module.encoder.embed_tokens
        ids = sequence.token_ids.to(device)
        rows: list[Tensor] = []
        for start, stop, continuous in sequence.segments:
            if continuous is not None:
                rows.append(continuous.to(device=device, dtype=dtype))
                continue
            piece = ids[start:stop]
            if masked is not None:
                piece = torch.where(masked[start:stop].to(device), MASK_TOKEN_ID, piece)
            rows.append(table(piece))
        return torch.cat(rows, dim=0)

    def _encode(self, rows: Tensor, *, causal: bool) -> Tensor:
        """Run the encoder on one compact ``[n, D]`` sequence; return final normed states."""
        encoder = self.module.encoder
        self._check_checkpointing()
        positions = torch.arange(rows.shape[0], device=rows.device)
        extra = {"use_causal_mask": True} if causal else {}
        output = encoder(
            inputs_embeds=rows[None],
            position_ids=positions[None],
            cache_position=positions,
            use_cache=False,
            **extra,
        )
        return output.last_hidden_state[0]

    # --------------------------------------------------------------- compile

    def compile(
        self, examples: Sequence[Example], *, mode: CompileMode, rng: torch.Generator
    ) -> BackendBatch:
        """Lay out the examples with the policy's layout compiler and draw their corruption.

        The examples with a target answer go to
        :func:`~src.layout.nemotron.compile_alignment`
        (``nemotron_masked_alignment``) or
        :func:`~src.layout.nemotron.compile_joint_sft` (``nemotron_joint_sft``,
        answer blocks of the model's ``block_size``), with their position in
        the batch as the sample ID. One batch seed is drawn from ``rng``; each
        answer's corruption comes from its own generator, seeded by the batch
        seed, the example ID and the answer turn
        (:func:`~src.layout.nemotron.draw_corruption` with ``keys``): ``t`` is
        uniform on [0, 1), ``p = (1 - eps) * t + eps`` and each answer row is
        corrupted with probability ``p``. So a freshly seeded generator gives
        an example the same corruption alone, in any batch and at any
        position.

        Args:
            examples: Examples with at most one target turn (the last).
            mode: ``"train"`` or ``"eval"``.
            rng: Seeded generator; exactly one batch seed is drawn from it.

        Returns:
            The batch; ``target_tokens`` counts the eligible answer rows.
        """
        if not isinstance(rng, torch.Generator):
            raise TypeError("rng must be a torch.Generator")
        if not examples or not all(isinstance(example, Example) for example in examples):
            raise ValueError("compile needs a nonempty sequence of Example")
        rendered = [
            self._render(
                example.turns,
                example.observations,
                target=example.target_index is not None,
                add_generation_prompt=False,
                label=f"example {example.example_id!r}",
            )
            for example in examples
        ]
        conversations = [self._conversation(item, index) for index, item in enumerate(rendered)]
        trained = [item.tokens for item in conversations if item.tokens.plan.target_turns]
        policy = self.options.policy
        layout = None
        if trained:
            if policy == JOINT_SFT:
                layout = layouts.compile_joint_sft(
                    trained,
                    block_length=int(self.module.config.block_size),
                    strategy=layouts.SPLIT_BY_TASK,
                )
            else:
                layout = layouts.compile_alignment(trained)
        example_ids = tuple(example.example_id for example in examples)
        if len(set(example_ids)) != len(example_ids):
            # The batch contract's own message; checked here because the IDs key the corruption.
            raise ValueError("example_ids must be distinct")
        seed = int(torch.randint(0, _SEED_BOUND, (), generator=rng, device=rng.device))
        corruption: dict[tuple[int, int], layouts.AnswerCorruption] = {}
        if layout is not None:
            keys = {item.sample_id: examples[item.sample_id].example_id for item in trained}
            corruption = layouts.draw_corruption(layout, seed=seed, eps=self.options.eps, keys=keys)
        sequences = tuple(_sequence_view(item, layout) for item in conversations)
        draws = None
        if policy == MASKED_ALIGNMENT:
            draws = tuple(
                _draw_view(item.tokens, sequence, corruption)
                for item, sequence in zip(conversations, sequences, strict=True)
            )
        observations = {key: rows for item in conversations for key, rows in item.rows.items()}
        payload = NemotronPayload(
            policy,
            sequences,
            draws,
            layout=layout,
            corruption=MappingProxyType(corruption),
            observations=MappingProxyType(observations),
            seed=seed,
        )
        answers = () if layout is None else [s for task in layout.tasks for s in task.answers]
        return BackendBatch(
            backend=BACKEND,
            mode=mode,
            example_ids=example_ids,
            payload=payload,
            target_tokens=sum(span.length for span in answers),
        )

    # -------------------------------------------------------------- training

    def _check_checkpointing(self) -> None:
        if (
            getattr(self.module.encoder, "gradient_checkpointing", False)
            and torch.is_grad_enabled()
        ):
            raise RuntimeError(
                "gradient checkpointing would recompute layers outside the request's attention mode"
            )

    def _embed_ids(self, token_ids: Tensor) -> Tensor:
        """Embed layout token runs (CPU long IDs) with the native table on the model device."""
        return self.module.encoder.embed_tokens(token_ids.to(self._device))

    def _inputs(self, part: layouts.NemotronLayout, payload: NemotronPayload) -> Tensor:
        assert payload.observations is not None
        return layouts.input_rows(
            part,
            embed=self._embed_ids,
            observations=payload.observations,
            mask_token_id=MASK_TOKEN_ID,
            corruption=payload.corruption,
        )

    def training_terms(self, batch: BackendBatch, *, rng: torch.Generator) -> Sequence[LossTerm]:
        """Return the objective terms of a compiled batch.

        Every task of the batch's layout runs alone through
        :func:`~src.layout.nemotron.encode_layout` with the corruption drawn at
        compile time. ``nemotron_masked_alignment`` returns one term: the
        numerator is ``sum(CE_i / p_i)`` over corrupted answer rows and the
        denominator is their number. ``nemotron_joint_sft`` returns the causal
        term (every answer row, predicted from the clean row before it) and
        the block-diffusion term (``sum(CE_i / p)`` over corrupted noisy rows),
        reduced as ``nemotron_joint_sft.joint_sft_terms`` reduces them.

        Args:
            batch: A batch from :meth:`compile` of this backend.
            rng: Unused; the corruption was drawn by :meth:`compile`.

        Returns:
            The named, unreduced loss terms.
        """
        if not isinstance(batch, BackendBatch) or batch.backend != BACKEND:
            raise ValueError(f"training_terms needs a {BACKEND} batch")
        payload = batch.payload
        if not isinstance(payload, NemotronPayload) or payload.policy != self.options.policy:
            raise ValueError(f"the batch was not compiled for policy {self.options.policy!r}")
        if payload.policy == JOINT_SFT:
            return self._joint_sft_terms(payload, batch.example_ids)
        return (self._alignment_term(payload),)

    def _alignment_term(self, payload: NemotronPayload) -> LossTerm:
        """The masked-alignment term over the layout compiler's alignment tasks."""
        if payload.corruption is None or payload.observations is None:
            raise ValueError("the batch has no masked-alignment corruption")
        model = self.module
        device = self._device
        total: Tensor | None = None
        count = 0
        rows: list[Tensor] = []
        if payload.layout is not None:
            self._check_checkpointing()
            with attention_mode(model, diffusion_lm=True):
                for part, _ in payload.layout.split():
                    ((span,),) = (task.answers for task in part.tasks)
                    record = payload.corruption[(span.sample_id, span.turn_id)]
                    scored = [target for target in part.targets if record.masked[target.offset]]
                    if not scored:
                        continue
                    states = layouts.encode_layout(model, part, self._inputs(part, payload))
                    selected = torch.tensor([target.row for target in scored], dtype=torch.long)
                    logits = model.diffusion_head(states[selected.to(device)])
                    labels = torch.tensor(
                        [target.token for target in scored], dtype=torch.long, device=device
                    )
                    p = torch.tensor(record.p, dtype=torch.float32, device=device)
                    # FP32 cross entropy keeps a bf16 backbone's sum and count exact
                    # enough to reduce across ranks; FP32 backbones are unchanged.
                    token_loss = F.cross_entropy(logits.float(), labels, reduction="none") / p
                    total = token_loss.sum() if total is None else total + token_loss.sum()
                    count += int(selected.numel())
                    rows.append(
                        torch.stack([torch.full_like(selected, span.sample_id), selected], dim=1)
                    )
        if total is None:
            # Nothing selected: an exact zero that still reaches the projector.
            total = torch.zeros((), device=device, dtype=torch.float32)
            for continuous in payload.observations.values():
                total = total + continuous.sum().to(device=device, dtype=torch.float32) * 0.0
        return LossTerm(
            name=MASKED_ALIGNMENT,
            loss_sum=total,
            effective_weight=torch.tensor(float(count), device=total.device, dtype=torch.float32),
            coefficient=1.0,
            rows=torch.cat(rows) if rows else torch.zeros((0, 2), dtype=torch.long),
        )

    def _masked_alignment_term(self, payload: NemotronPayload) -> LossTerm:
        """M13's masked-alignment term over compact sequences and whole-sequence draws.

        :meth:`training_terms` runs :meth:`_alignment_term`; this is M13's
        reference, which the tests compare the layout path with.
        """
        model = self.module
        device = self._device
        if payload.draws is None or len(payload.draws) != len(payload.sequences):
            raise ValueError("the batch has no masked-alignment corruption")
        total: Tensor | None = None
        count = 0
        rows: list[Tensor] = []
        with attention_mode(model, diffusion_lm=True):
            for index, (sequence, draw) in enumerate(
                zip(payload.sequences, payload.draws, strict=True)
            ):
                if draw is None:
                    continue
                selected = draw.masked.nonzero().flatten()
                if selected.numel() == 0:
                    continue
                hidden = self._encode(self._embed_sequence(sequence, draw.masked), causal=False)
                logits = model.diffusion_head(hidden[selected.to(device)])
                labels = sequence.token_ids[selected].to(device)
                token_loss = F.cross_entropy(logits.float(), labels, reduction="none") / draw.p.to(
                    device
                )
                total = token_loss.sum() if total is None else total + token_loss.sum()
                count += int(selected.numel())
                rows.append(torch.stack([torch.full_like(selected, index), selected], dim=1))
        if total is None:
            total = torch.zeros((), device=device, dtype=torch.float32)
            for sequence in payload.sequences:
                for _, _, continuous in sequence.segments:
                    if continuous is not None:
                        total = (
                            total + continuous.sum().to(device=device, dtype=torch.float32) * 0.0
                        )
        return LossTerm(
            name=MASKED_ALIGNMENT,
            loss_sum=total,
            effective_weight=torch.tensor(float(count), device=total.device, dtype=torch.float32),
            coefficient=1.0,
            rows=torch.cat(rows) if rows else torch.zeros((0, 2), dtype=torch.long),
        )

    def _joint_sft_terms(
        self, payload: NemotronPayload, example_ids: Sequence[str]
    ) -> tuple[LossTerm, ...]:
        """The joint SFT terms over the layout compiler's joint SFT tasks."""
        for example_id, sequence in zip(example_ids, payload.sequences, strict=True):
            if not bool(sequence.answer.any()):
                raise ValueError(
                    f"example {example_id!r} has no target answer; {JOINT_SFT} needs one"
                )
        if payload.layout is None or payload.corruption is None or payload.observations is None:
            raise ValueError("the batch has no joint SFT corruption")
        from .nemotron_joint_sft import JointSftSequence, _check_model, _rows, _token_ce

        model = self.module
        device = self._device
        head = model.diffusion_head
        parts = [(part, self._inputs(part, payload)) for part, _ in payload.layout.split()]
        checked = []
        for part, inputs in parts:
            clean = [row for row in part.rows if row.kind != layouts.NOISY]
            checked.append(
                JointSftSequence(
                    clean_embeds=inputs[: len(clean)],
                    target_ids=torch.tensor(
                        [row.token if row.kind == layouts.TEXT else IGNORE_INDEX for row in clean],
                        dtype=torch.long,
                        device=inputs.device,
                    ),
                    answer=torch.tensor(
                        [row.kind == layouts.TEXT and row.offset >= 0 for row in clean],
                        dtype=torch.bool,
                        device=inputs.device,
                    ),
                    positions=torch.tensor(
                        [row.position for row in clean], dtype=torch.long, device=inputs.device
                    ),
                )
            )
        # The objective's model checks: paradigm, sliding window, attention,
        # checkpointing, mask ID, input dtype and device, targets, positions.
        _check_model(model, checked, MASK_TOKEN_ID)
        causal_sums, causal_rows, diffusion_sums, diffusion_rows = [], [], [], []
        for part, inputs in parts:
            ((span,),) = (task.answers for task in part.tasks)
            record = payload.corruption[(span.sample_id, span.turn_id)]
            states = layouts.encode_layout(model, part, inputs)
            causal = [target for target in part.targets if target.term == layouts.CAUSAL_TERM]
            targets = torch.tensor(
                [target.token for target in causal], dtype=torch.long, device=device
            )
            predictors = torch.tensor([target.row for target in causal], dtype=torch.long)
            causal_logits = head(states[predictors.to(device)])
            causal_sums.append(_token_ce(causal_logits, targets).sum())
            answer = torch.arange(span.clean_start, span.clean_start + span.length)
            causal_rows.append(_rows(span.sample_id, answer))
            masked = torch.tensor(record.masked, dtype=torch.bool)
            noisy = torch.tensor(
                [
                    target.row
                    for target in part.targets
                    if target.term == layouts.DIFFUSION_TERM and record.masked[target.offset]
                ],
                dtype=torch.long,
            )
            noisy_logits = head(states[noisy.to(device)])
            losses = _token_ce(noisy_logits, targets[masked.to(device)])
            probability = torch.tensor(record.p, dtype=torch.float32, device=losses.device)
            diffusion_sums.append((losses / probability).sum())
            diffusion_rows.append(_rows(span.sample_id, answer[masked]))
        causal_rows_all = torch.cat(causal_rows)
        diffusion_rows_all = torch.cat(diffusion_rows)
        causal_sum = torch.stack(causal_sums).sum()
        diffusion_sum = torch.stack(diffusion_sums).sum()

        def weight(rows: Tensor, like: Tensor) -> Tensor:
            return torch.tensor(float(rows.shape[0]), dtype=like.dtype, device=like.device)

        return (
            LossTerm(
                name=layouts.CAUSAL_TERM,
                loss_sum=causal_sum,
                effective_weight=weight(causal_rows_all, causal_sum),
                coefficient=1.0,
                rows=causal_rows_all,
            ),
            LossTerm(
                name=layouts.DIFFUSION_TERM,
                loss_sum=diffusion_sum,
                effective_weight=weight(diffusion_rows_all, diffusion_sum),
                coefficient=float(self.options.diffusion_coefficient),
                rows=diffusion_rows_all,
            ),
        )

    # ------------------------------------------------------------ generation

    def _prompt_layouts(
        self, prompts: Sequence[Prompt], options: GenerationOptions, *, block_length: int, note: str
    ) -> list[tuple[layouts.NemotronLayout, _Conversation]]:
        """Compile each prompt with :func:`~src.layout.nemotron.compile_generation`.

        A prompt is an open request: every turn, then the generation header.
        The row budget covers the prompt rows and the whole answer blocks.
        """
        if not isinstance(options, GenerationOptions):
            raise TypeError("options must be GenerationOptions")
        if not prompts or not all(isinstance(prompt, Prompt) for prompt in prompts):
            raise ValueError("generation needs a nonempty sequence of Prompt")
        budget = self.options.max_new_tokens
        if options.max_new_tokens > budget:
            raise ValueError(
                f"max_new_tokens {options.max_new_tokens} exceeds the backend budget {budget}"
            )
        compiled = []
        for prompt in prompts:
            label = f"prompt {prompt.request_id!r}"
            rendered = self._render(
                prompt.turns,
                prompt.observations,
                target=False,
                add_generation_prompt=True,
                label=label,
            )
            conversation = self._conversation(rendered, 0)
            layout = layouts.compile_generation(
                [conversation.tokens],
                max_new_tokens=options.max_new_tokens,
                block_length=block_length,
            )
            (task,) = layout.tasks
            assert layout.extent is not None
            decoded = layout.extent.rows
            if task.prompt_rows + decoded > self.options.max_sequence_rows:
                raise ValueError(
                    f"{label} needs {task.prompt_rows} + {decoded} rows{note}; "
                    f"max_sequence_rows is {self.options.max_sequence_rows}"
                )
            compiled.append((layout, conversation))
        return compiled

    def _prompt_rows(self, layout: layouts.NemotronLayout, conversation: _Conversation) -> Tensor:
        """Return the ``[prompt rows, D]`` inputs of a generation layout.

        Only the permitted prompt reaches the sampler, which appends and
        refines the answer blocks itself; a prompt holds no reference answer.
        """
        (task,) = layout.tasks
        prompt = layout.rows[: task.prompt_rows]
        if any(row.kind == layouts.BLOCK for row in prompt) or any(
            row.kind != layouts.BLOCK for row in layout.rows[task.prompt_rows :]
        ):
            raise RuntimeError("a generation layout must hold its prompt rows before its blocks")
        rows = layouts.input_rows(
            layout,
            embed=self._embed_ids,
            observations=conversation.rows,
            mask_token_id=MASK_TOKEN_ID,
        )
        return rows[: task.prompt_rows]

    def _completions(
        self, prompts: Sequence[Prompt], traces: Sequence[Any], *, route: str
    ) -> tuple[Completion, ...]:
        """Turn sampler traces into completions, refusing anything off the route."""
        if len(traces) != len(prompts):
            raise RuntimeError(
                f"the sampler returned {len(traces)} traces for {len(prompts)} prompts"
            )
        completions = []
        for prompt, trace in zip(prompts, traces, strict=True):
            if trace.route != route:
                raise RuntimeError(
                    f"prompt {prompt.request_id!r}: expected a {route!r} trace, got {trace.route!r}"
                )
            ids = tuple(int(token) for token in trace.committed_ids)
            if MASK_TOKEN_ID in ids:
                raise RuntimeError(f"prompt {prompt.request_id!r}: a mask ID was committed as text")
            completions.append(
                Completion(
                    request_id=prompt.request_id,
                    token_ids=ids,
                    text=self._codec.decode(ids, skip_special=True),
                    stop_reason=trace.stop_reason,
                    diagnostics={
                        "route": trace.route,
                        "nfe": int(trace.nfe),
                        "total_forwards": int(trace.total_forwards),
                        "error": trace.error,
                    },
                )
            )
        return tuple(completions)

    def generate(
        self, prompts: Sequence[Prompt], options: GenerationOptions, *, rng: torch.Generator
    ) -> Sequence[Completion]:
        """Decode one completion per prompt with the native block sampler.

        Settings come from ``backend_options.sampling`` with per-request
        ``options.native`` overrides; ``nemotron_generation.diffusion_generate``
        does the decoding.

        Args:
            prompts: Generation requests (no target turns).
            options: Budget and native sampler overrides.
            rng: Seeded generator for sampling.

        Returns:
            One completion per prompt, in order; ``diagnostics["route"]`` is
            ``"diffusion"``.
        """
        if not isinstance(rng, torch.Generator):
            raise TypeError("rng must be a torch.Generator")
        if not isinstance(options, GenerationOptions):
            raise TypeError("options must be GenerationOptions")
        sampling = self.options.sampling_with(options.native)
        # The sampler decodes whole blocks and cuts the answer afterwards.
        block = sampling.block_length
        compiled = self._prompt_layouts(
            prompts, options, block_length=block, note=f" (whole blocks of {block})"
        )
        from .nemotron_generation import DiffusionSampling, diffusion_generate

        with torch.no_grad():
            embeds = [self._prompt_rows(layout, conversation) for layout, conversation in compiled]
            traces = diffusion_generate(
                self.module,
                embeds,
                max_new_tokens=options.max_new_tokens,
                sampling=DiffusionSampling(**asdict(sampling)),
                mask_token_id=MASK_TOKEN_ID,
                eos_token_ids=(EOS_TOKEN_ID,),
                generator=rng,
            )
        return self._completions(prompts, traces, route="diffusion")

    def generate_causal_diagnostic(
        self, prompts: Sequence[Prompt], options: GenerationOptions
    ) -> Sequence[Completion]:
        """Greedy causal decoding with the same weights: a labelled diagnostic only.

        ``nemotron_generation.causal_generate_diagnostic`` adapts the released
        ``ar_generate`` loop to the same prompt rows. Its completions carry
        ``diagnostics["route"] == "causal_diagnostic"`` and never count as a
        diffusion run.

        Args:
            prompts: Generation requests (no target turns).
            options: Budget; native sampler settings do not apply.

        Returns:
            One completion per prompt, in order.
        """
        if not isinstance(options, GenerationOptions):
            raise TypeError("options must be GenerationOptions")
        if options.native:
            raise ValueError(
                "the causal diagnostic is greedy and takes no native sampler settings; "
                f"got {sorted(options.native)}"
            )
        # Token by token: the extent is max_new_tokens blocks of one row.
        compiled = self._prompt_layouts(prompts, options, block_length=1, note="")
        from .nemotron_generation import causal_generate_diagnostic

        with torch.no_grad():
            embeds = [self._prompt_rows(layout, conversation) for layout, conversation in compiled]
            traces = causal_generate_diagnostic(
                self.module,
                embeds,
                max_new_tokens=options.max_new_tokens,
                eos_token_ids=(EOS_TOKEN_ID,),
            )
        return self._completions(prompts, traces, route="causal_diagnostic")

    # --------------------------------------------------------- clean context

    def encode_context(self, context: CleanContext) -> ContextStates:
        """Return final normalized states of a clean context (no vocabulary projection).

        Each sample's valid rows are compacted and split into the causal
        segments its visibility describes. Each segment is one structured
        request (its rows as one slot, no text and no answer) compiled by
        :func:`~src.layout.nemotron.compile_structured`, and each task runs
        alone through the encoder's causal branch (``use_causal_mask=True``,
        no cache) in :func:`~src.layout.nemotron.encode_layout`. The states
        stay differentiable with respect to ``context.embeds``.

        Args:
            context: Allowed context rows. Over each sample's valid rows the
                visibility must be causal within contiguous segments with no
                attention across segments, and positions must count 0, 1, ...
                within each segment.

        Returns:
            States ``[B, L, D]`` aligned with the context rows (zeros on
            invalid rows); ``index_map`` is each valid row's own index and -1
            on invalid rows.
        """
        if not isinstance(context, CleanContext):
            raise TypeError("encode_context needs a CleanContext")
        embeds = context.embeds
        batch, length, width = embeds.shape
        if width != self.input_width:
            raise ValueError(
                f"context width {width} differs from the input width {self.input_width}"
            )
        device, dtype = self._device, self._dtype
        samples = [torch.zeros((length, width), device=device, dtype=dtype) for _ in range(batch)]
        with attention_mode(self.module, diffusion_lm=False):
            requests: list[layouts.ConversationTokens] = []
            rows_of: dict[tuple[int, int], Tensor] = {}
            owners: list[tuple[int, Tensor]] = []
            for b in range(batch):
                valid = context.valid[b].nonzero().flatten()
                if not valid.numel():
                    continue
                segments = _causal_segments(
                    context.visibility[b][valid][:, valid], context.positions[b, valid], b
                )
                rows = embeds[b, valid].to(device=device, dtype=dtype)
                for start, stop in segments:
                    rows_of[(len(requests), 0)] = rows[start:stop]
                    requests.append(_context_request(len(requests), stop - start))
                owners.append((b, valid))
            if requests:
                self._check_checkpointing()
                layout = layouts.compile_structured(requests)
                inputs = layouts.input_rows(
                    layout,
                    embed=self._embed_ids,
                    observations=rows_of,
                    mask_token_id=MASK_TOKEN_ID,
                )
                states = layouts.encode_layout(self.module, layout, inputs)
                offset = 0
                for b, valid in owners:
                    count = int(valid.numel())
                    samples[b] = samples[b].index_copy(
                        0, valid.to(device), states[offset : offset + count]
                    )
                    offset += count
        valid_mask = context.valid.to(device)
        # The states stay aligned with the context, so each valid row's
        # merged-context row is its own index.
        rows = torch.arange(length, device=device).expand(batch, length)
        index_map = torch.where(valid_mask, rows, -1)
        return ContextStates(hidden=torch.stack(samples), valid=valid_mask, index_map=index_map)


def _causal_segments(visibility: Tensor, positions: Tensor, sample: int) -> list[tuple[int, int]]:
    """Split compact rows into causal segments; reject any other visibility."""
    count = int(visibility.shape[0])
    breaks = (~visibility.diagonal(-1)).nonzero().flatten().add(1).tolist()
    bounds = [0, *breaks, count]
    expected = torch.zeros((count, count), dtype=torch.bool, device=visibility.device)
    for start, stop in zip(bounds, bounds[1:], strict=False):
        size = stop - start
        expected[start:stop, start:stop] = torch.ones((size, size), dtype=torch.bool).tril()
        offsets = positions[start:stop].cpu()
        if not torch.equal(offsets, torch.arange(size)):
            raise ValueError(
                f"sample {sample}: positions must count 0, 1, 2, ... over each causal segment"
            )
    if not torch.equal(visibility, expected):
        raise ValueError(
            f"sample {sample}: visibility over valid rows must be causal within contiguous "
            "segments, with no attention across segments"
        )
    return list(zip(bounds, bounds[1:], strict=False))


def _build(
    options: NemotronOptions,
    *,
    preset: str,
    dtype: torch.dtype | None,
) -> tuple[nemotron_code.ReleasedNemotronCode, dict[str, Any], torch.dtype]:
    nemotron_code.require_transformers()
    if not isinstance(options, NemotronOptions):
        raise TypeError(f"options must be NemotronOptions; got {type(options).__name__}")
    if not isinstance(preset, str) or not preset:
        raise ValueError("preset must be a nonempty string")
    param_dtype = _param_dtype(options, dtype)
    code_dir = _required_folder(options.code_dir, "code_dir", CODE_DIR_ENV)
    code = nemotron_code.load_released_code(code_dir)
    config = nemotron_code.read_pinned_json(code_dir, nemotron_code.CONFIG_FILE)
    generation = nemotron_code.read_pinned_json(code_dir, nemotron_code.GENERATION_CONFIG_FILE)
    verify_released_config(config, generation)
    return code, config, param_dtype


def create_backend(
    options: NemotronOptions,
    *,
    preset: str,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> NemotronDiffusionBackend:
    """Build the backend from the local code and weights folders.

    Args:
        options: Parsed ``backend_options``.
        preset: Preset name recorded in the identity.
        device: Target device, or None for CPU.
        dtype: Optional dtype; must agree with ``options.precision``.

    Returns:
        The backend with a frozen backbone.

    Raises:
        ImportError: If transformers is not the supported 5.0 release.
        ValueError: If an option, the configuration or the tokenizer is not
            the pinned text checkpoint's.
        FileNotFoundError: If a local folder or file is missing.
    """
    code, config, param_dtype = _build(options, preset=preset, dtype=dtype)
    weights_dir = _required_folder(options.weights_dir, "weights_dir", WEIGHTS_DIR_ENV)
    # One read: the pins, the optional digest and the codec use the same bytes.
    files = verify_released_tokenizer_files(weights_dir)
    codec = codec_from_files(files, expected_digest=options.tokenizer_digest)
    target = torch.device(device) if device is not None else None
    model = load_local_model(code, config, weights_dir, dtype=param_dtype, device=target)
    return NemotronDiffusionBackend(
        options=options,
        preset=preset,
        code=code,
        model=model,
        codec=codec,
        model_id=nemotron_code.NEMOTRON_REPO_ID,
        released_shape=True,
    )


def _create_backend_from_model(
    options: NemotronOptions,
    *,
    preset: str,
    model: nn.Module,
    codec: TextCodec,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> NemotronDiffusionBackend:
    """Test-only: wrap an in-memory released-class model (for example a tiny one).

    No option, preset or factory path reaches this function. It runs the same
    version, code and configuration checks as :func:`create_backend`, but the
    model shape is the given model's and the identity names a test model.
    """
    code, _, param_dtype = _build(options, preset=preset, dtype=dtype)
    target = torch.device(device) if device is not None else None
    _verify_model(model, code, released_shape=False)
    placed = _place(model, dtype=param_dtype, device=target)
    return NemotronDiffusionBackend(
        options=options,
        preset=preset,
        code=code,
        model=placed,
        codec=codec,
        model_id=f"{nemotron_code.NEMOTRON_REPO_ID}:test-model",
        released_shape=False,
    )


__all__ = (
    "ARCHITECTURE",
    "BOS_TOKEN_ID",
    "CONTROL_TOKENS",
    "ENVIRONMENT_PACKAGES",
    "EOS_TOKEN_ID",
    "IGNORE_INDEX",
    "MASK_TOKEN_ID",
    "MODEL_TYPE",
    "OVERLAY_REQUIREMENTS",
    "RELEASED_CHAT_TEMPLATE_GIT_BLOB",
    "RELEASED_SHAPE",
    "RELEASED_TOKENIZER_SHA256",
    "RELEASED_TOKENS",
    "RUN_IDENTITY_VERSION",
    "CompactSequence",
    "LocalTokenizerCodec",
    "MaskDraw",
    "NemotronDiffusionBackend",
    "NemotronPayload",
    "NemotronRunIdentity",
    "TextCodec",
    "codec_from_files",
    "create_backend",
    "effective_options",
    "environment_manifest",
    "implementation_digest",
    "load_local_codec",
    "load_local_model",
    "preset_digest",
    "run_identity",
    "verify_codec",
    "verify_released_config",
    "verify_released_tokenizer_files",
)
