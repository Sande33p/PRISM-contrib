"""Offline tokenizer fixture and tiny backend for the Nemotron backend tests.

The released ``tokenizer.json`` and chat template are not staged on test
machines and are never downloaded. These tests write a character-level
tokenizer with the released control-token IDs and a ChatML template instead.
:func:`expected_ids` is a separate table lookup, so expected IDs never come
from the tokenizer under test.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SPECIAL_TOKENS = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "<|im_start|>": 10,
    "<|im_end|>": 11,
    "<SPECIAL_100>": 100,
}
# Added tokens that the released tokenizer does not mark as special.
PLAIN_TOKENS = {"<think>": 12, "</think>": 13}
CHARACTERS = "abcdefghijklmnopqrstuvwxyz \n.,?!0123456789"
FIRST_CHARACTER_ID = 20
MERGE_FIRST_ID = FIRST_CHARACTER_ID + len(CHARACTERS)
VOCAB_SIZE = 128
CHATML_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
)
TOKENIZER_CONFIG = {
    "add_bos_token": False,
    "add_eos_token": False,
    "bos_token": "<s>",
    "eos_token": "<|im_end|>",
    "unk_token": "<unk>",
    "tokenizer_class": "PreTrainedTokenizerFast",
}
SPECIAL_TOKENS_MAP = {
    "bos_token": {"content": "<s>"},
    "eos_token": {"content": "<|im_end|>"},
    "unk_token": {"content": "<unk>"},
}
PRESET = "nemotron_diffusion_14b"


def character_id(character: str) -> int:
    """Return the fixture ID of one plain character."""
    return FIRST_CHARACTER_ID + CHARACTERS.index(character)


def expected_ids(*pieces: str) -> list[int]:
    """Return fixture IDs; a piece naming a control token maps to its ID, others per character."""
    ids: list[int] = []
    for piece in pieces:
        if piece in SPECIAL_TOKENS:
            ids.append(SPECIAL_TOKENS[piece])
        elif piece in PLAIN_TOKENS:
            ids.append(PLAIN_TOKENS[piece])
        else:
            ids.extend(character_id(character) for character in piece)
    return ids


def write_tokenizer_files(
    folder: Path,
    *,
    template: str | None = CHATML_TEMPLATE,
    settings: dict[str, Any] | None = None,
    special_tokens_map: dict[str, Any] | None = SPECIAL_TOKENS_MAP,
    special: dict[str, int] | None = None,
    plain: dict[str, int] | None = None,
    merges: Sequence[tuple[str, str]] = (),
) -> Path:
    """Write the fixture tokenizer files into ``folder`` and return it.

    ``special`` and ``plain`` replace the added special and non-special
    tokens; each pair in ``merges`` becomes one merged token with the next
    free ID from :data:`MERGE_FIRST_ID`.
    """
    from tokenizers import AddedToken, Tokenizer, decoders, models

    folder.mkdir(parents=True, exist_ok=True)
    special = SPECIAL_TOKENS if special is None else special
    plain = PLAIN_TOKENS if plain is None else plain
    vocab = {**special, **plain}
    vocab.update({character: character_id(character) for character in CHARACTERS})
    for index, (left, right) in enumerate(merges):
        vocab[left + right] = MERGE_FIRST_ID + index
    used = set(vocab.values())
    vocab.update({f"<unused_{index}>": index for index in range(VOCAB_SIZE) if index not in used})
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=list(merges), unk_token="<unk>"))
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(
        [AddedToken(token, special=True, normalized=False) for token in special]
    )
    tokenizer.add_tokens([AddedToken(token, special=False, normalized=False) for token in plain])
    (folder / "tokenizer.json").write_text(tokenizer.to_str(), encoding="utf-8")
    config = dict(TOKENIZER_CONFIG if settings is None else settings)
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    if template is not None:
        (folder / "chat_template.jinja").write_text(template, encoding="utf-8")
    if special_tokens_map is not None:
        (folder / "special_tokens_map.json").write_text(
            json.dumps(special_tokens_map), encoding="utf-8"
        )
    return folder


def fixture_codec(folder: Path, **files: Any) -> Any:
    """Write the fixture files into ``folder`` and load them as the backend codec."""
    from src.backends.nemotron_adapter import load_local_codec

    return load_local_codec(write_tokenizer_files(folder, **files))


def tiny_backend(
    folder: Path,
    *,
    seed: int = 0,
    precision: str = "float32",
    files: dict[str, Any] | None = None,
    **options: Any,
):
    """Return the backend around a seeded tiny released model and the fixture codec.

    Uses the test-only hook; no preset or factory path can select it. ``files``
    go to :func:`write_tokenizer_files`; ``options`` are backend options.
    """
    from src.backends.nemotron_adapter import _create_backend_from_model
    from src.backends.nemotron_options import parse_options
    from tests.nemotron_tiny import code_dir_or_skip, released_code_or_skip, tiny_model

    code = released_code_or_skip()
    parsed = parse_options({"code_dir": code_dir_or_skip(), "precision": precision, **options})
    return _create_backend_from_model(
        parsed,
        preset=PRESET,
        model=tiny_model(code, seed=seed),
        codec=fixture_codec(folder, **(files or {})),
    )


def pristine_model(seed: int = 0) -> Any:
    """Return a separately built tiny model with the same weights (the native oracle)."""
    from tests.nemotron_tiny import released_code_or_skip, tiny_model

    return tiny_model(released_code_or_skip(), seed=seed)


def embed_rows(model: Any, *pieces: Any) -> Any:
    """Concatenate native embeddings of ID lists and continuous row tensors, in order.

    The oracle for the backend's input rows: ``model.encoder.embed_tokens``
    of each ID list, and each tensor as given.
    """
    import torch

    rows = []
    for piece in pieces:
        if isinstance(piece, torch.Tensor):
            rows.append(piece)
        else:
            rows.append(model.encoder.embed_tokens(torch.tensor(piece, dtype=torch.long)))
    return torch.cat(rows, dim=0)


def set_attention_flags(model: Any, value: bool) -> None:
    """Set every layer's ``self_attn.diffusion_lm`` directly (oracle side only)."""
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = value
