"""Synthetic CPU checks of the ``u2_native`` backend adapter against PR #12's v1 code.

Every model is the module-form toy of ``test_u2_native_contract``. The backend is
built by the real ``create_backend``; only ``u2_adapter._load_assets`` is replaced
by a recorder that returns the toy, bound as the strict loader binds it, with a
test-owned tokenizer. The loader itself is checked stage by stage with recorders
and real manifest files. The oracles are the v1 code called directly (the engtest
codec, ``compile_text_batch``, ``prepare_native_batch``, ``native_objective`` and
``U2NativeAdapter``), the module toy driven through ``U2ReferenceAdapter``, the
documented v1 layout rules and hand computations. Results are wiring evidence,
not checkpoint parity.
"""

import copy
import dataclasses
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from src.backends import (
    u2_adapter,
    u2_checkpoint,
    u2_native,
    u2_options,
    u2_preflight,
    u2_text_renderer,
)
from src.backends.capabilities import describe_backend, resolve_backend
from src.backends.execution import (
    BackendBatch,
    BackendIdentity,
    Completion,
    Example,
    GenerationOptions,
    LanguageBackend,
    Observation,
    Prompt,
    Turn,
    combine_terms,
)
from src.backends.factory import create_language_backend, parse_backend_options
from src.backends.text_contracts import RuntimeIdentity, TextRequest
from src.backends.u2_adapter import U2AssetError, create_backend
from src.backends.u2_checkpoint import BoundCheckpoint, UnsupportedRuntimeError
from src.backends.u2_native import (
    NativeConfigV1,
    NativeRequestV1,
    U2NativeAdapter,
    U2NativeForward,
    native_objective,
    prepare_native_batch,
)
from src.backends.u2_options import ASSET_ENV, ASSET_OPTIONS, OPTION_NAMES, U2NativeOptions
from src.backends.u2_preflight import U2PreflightReport, U2PreflightRequirements
from src.backends.u2_reference import U2ReferenceAdapter
from src.backends.u2_text_renderer import RenderedTextPrompt
from src.backends.u2_text_runtime import LocalModelSpec
from src.data.diffusion_batch import (
    IGNORE_INDEX,
    MAX_COMPILED_POSITIONS,
    TextTokenContract,
    compile_text_batch,
)
from src.objectives import masked_categorical
from src.training import u2_projector_engtest as engtest

from test_u2_native_contract import (
    BOA,
    CONTRACT,
    DIGEST,
    DTYPES,
    EOA,
    FEATURES,
    MASK,
    PIN,
    PROMPT_VOCAB,
    RUNTIME_ID,
    SPECIALS,
    SYNTHETIC,
    VOCAB,
    OracleRuntime,
    Steps,
    build_toy,
    oracle_logits,
    projector,
)

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "src" / "conf"
PRESET = CONF / "model" / "u2_native.yaml"

# Computed from base 2214077 ("M13 base: request-local attention modes for the
# released Nemotron model"); the three digest-covered v1 files are unchanged here.
V1_DIGEST = "sha256:92915c3be4309366acaf4b8e974aaed465ae586206907e65744e35e8791ec057"

FRAME = (40, 41, 42)  # the fake renderer's system, user and closing frame IDs
SPECIAL_IDS = frozenset((*CONTRACT.tokenizer_special_ids, *SPECIALS.values()))
MODEL_ID = "fixture/u2-toy:nvidia"
REVISION = "fixture-revision"
OTHER_DIGEST = "sha256:" + "8" * 64
GLOBAL = masked_categorical.GLOBAL_POLICY


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def words(text):
    return tuple(int(word) for word in text.split())


class FakeHFTokenizer:
    """Plain-text codec: whitespace-separated integer IDs; records every call."""

    def __init__(self):
        self.encodes, self.decodes = [], []

    def __call__(self, text, **kwargs):
        self.encodes.append((text, kwargs))
        return SimpleNamespace(input_ids=list(words(text)))

    def decode(self, ids, **kwargs):
        self.decodes.append((list(ids), kwargs))
        skip = kwargs.get("skip_special_tokens", False)
        return " ".join(str(i) for i in ids if not (skip and i in SPECIAL_IDS))


class FakeTokenizer:
    """The bound-tokenizer surface the adapter uses, with recorded calls."""

    def __init__(self, digest=DIGEST):
        self.vocab_size = PROMPT_VOCAB
        self.special_token_ids = MappingProxyType(dict(SPECIALS))
        self.tokenizer = FakeHFTokenizer()
        self.digest = digest
        self.renders = []
        self.checks = [0]

    def verify_binding(self):
        self.checks[0] += 1

    def render(self, *, system_prompt, user_text):
        self.renders.append((system_prompt, user_text))
        ids = (FRAME[0], *words(system_prompt), FRAME[1], *words(user_text), FRAME[2])
        return RenderedTextPrompt(ids, self.digest, "synthetic-renderer-v1")


def rendered(system, user):
    """The fake renderer's prompt IDs, written out from its frame."""
    return (40, *words(system or ""), 41, *words(user), 42)


def fake_bind(model, tokenizer=None, *, max_positions=768):
    """Bind a toy as the strict loader would, with a test-owned tokenizer."""
    spec = LocalModelSpec(
        identity=RuntimeIdentity(RUNTIME_ID, PIN, DIGEST, VOCAB, EOA, MASK),
        special_token_ids=dict(SPECIALS),
        dtype=next(model.parameters()).dtype,
        device=torch.device("cpu"),
        max_position_embeddings=max_positions,
        prompt_vocab_size=PROMPT_VOCAB,
    )
    return BoundCheckpoint(
        model, spec, FakeTokenizer() if tokenizer is None else tokenizer, {"synthetic": "true"}
    )


TOY_FIELDS = {
    "source_root": "fixture/source",
    "source_manifest": "fixture/source-preflight.json",
    "source_manifest_sha256": "a" * 64,
    "imported_source_manifest": "fixture/source-trust.json",
    "imported_source_manifest_sha256": "b" * 64,
    "checkpoint_root": "fixture/checkpoint/nvidia",
    "asset_manifest": "fixture/checkpoint-manifest.json",
    "asset_manifest_sha256": "c" * 64,
    "tokenizer_digest": DIGEST,
    "vocab_size": VOCAB,
    "mask_token_id": MASK,
    "boa_token_id": BOA,
    "eoa_token_id": EOA,
    "train_block_size": 3,
    "sample_block_size": 3,
    "steps_per_block": 2,
    "max_new_tokens": 8,
    "max_model_calls": 16,
}


def toy_options(**changes):
    return U2NativeOptions(**{**TOY_FIELDS, **changes})


class LoadRecorder:
    """Stand-in for ``_load_assets``: records each call and returns one loaded toy."""

    def __init__(self, loaded):
        self.loaded = loaded
        self.calls = []

    def __call__(self, options, device):
        self.calls.append((options, device))
        return self.loaded


@dataclasses.dataclass
class Toy:
    backend: object
    oracle: object
    bound: object
    loads: LoadRecorder


def toy_backend(
    monkeypatch,
    dtype=torch.float64,
    *,
    options=None,
    tokenizer=None,
    contract=CONTRACT,
    profile="synthetic",
    max_positions=768,
    preset="u2_native",
    requested=None,
):
    """Build the backend over a fresh toy; the oracle is an unbound deep copy."""
    model = build_toy(dtype)
    oracle = copy.deepcopy(model)
    bound = fake_bind(model, tokenizer, max_positions=max_positions)
    recorder = LoadRecorder(u2_adapter._Loaded(bound, contract, profile, MODEL_ID, REVISION))
    monkeypatch.setattr(u2_adapter, "_load_assets", recorder)
    opts = toy_options() if options is None else options
    backend = create_backend(opts, preset=preset, device="cpu", dtype=requested)
    assert recorder.calls == [(opts, torch.device("cpu"))] and recorder.calls[0][0] is opts
    return Toy(backend, oracle, bound, recorder)


def example(example_id, system, user, answer, observations=()):
    turns = () if system is None else (Turn("system", system),)
    turns += (Turn("user", user), Turn("assistant", answer, target=True))
    return Example(example_id, turns, observations)


def prompt(request_id, system, user, observations=()):
    turns = () if system is None else (Turn("system", system),)
    return Prompt(request_id, (*turns, Turn("user", user)), observations)


def generator(seed):
    return torch.Generator().manual_seed(seed)


def compile_seeds(seed, count):
    """The documented seed rule: one int64 draw in [0, 2**63 - 1) per example."""
    draws = torch.randint(0, 2**63 - 1, (count,), generator=generator(seed), dtype=torch.int64)
    return draws.tolist()


def v1_codec(system, user):
    """The v1 engtest codec over a fresh fake tokenizer."""
    return engtest.u2_caption_codec(
        FakeTokenizer(),
        prompt_vocab_size=PROMPT_VOCAB,
        special_ids=sorted(SPECIAL_IDS),
        system_prompt=system or "",
        user_prompt=user,
    )


def v1_answer(codec, answer):
    # The engtest refuses blank captions; v1's TextTurn makes "" the EOA-only target.
    return () if answer == "" else codec.encode(answer)


def v1_pack(prompt_ids, answer_ids, *, sample_id, seed, block_size=3):
    """The v1 engtest pack: denoise_sample, compile_text_batch, prepare_native_batch."""
    text = compile_text_batch(
        [engtest.denoise_sample(sample_id, prompt_ids, answer_ids)],
        contract=CONTRACT,
        seed=seed,
        block_size=block_size,
        max_positions=768,
    )
    return prepare_native_batch(text, {}, SYNTHETIC)


def same_pack(actual, expected):
    return actual.digest == expected.digest and all(
        torch.equal(a, b) for a, b in zip(actual.tensors(), expected.tensors(), strict=True)
    )


class SumsRecorder:
    """Wraps the adapter's ``masked_categorical_sums``: records inputs and results."""

    def __init__(self, monkeypatch, *, retain=False):
        self.calls = []
        self._retain = retain
        monkeypatch.setattr(u2_adapter, "masked_categorical_sums", self)

    def __call__(self, logits, labels, weights):
        if self._retain and logits.requires_grad:
            logits.retain_grad()
        result = masked_categorical.masked_categorical_sums(logits, labels, weights)
        self.calls.append((logits, labels, weights, result))
        return result


class BackboneLeaves:
    """Adds a zero leaf to the embeddings of each ``_run_backbone`` call."""

    def __init__(self, monkeypatch):
        self.leaves = []
        self._run = u2_native._run_backbone
        monkeypatch.setattr(u2_native, "_run_backbone", self)

    def __call__(self, plan, embeds, positions, mask, observe=None):
        leaf = torch.zeros_like(embeds, requires_grad=True)
        self.leaves.append(leaf)
        return self._run(plan, embeds + leaf, positions, mask, observe)


def check_v1_layout(pack, prompt_ids, answer_ids, block):
    """Check one pack against the documented v1 text-only layout rules."""
    p, a = len(prompt_ids), len(answer_ids)
    tail = -(a + 1) % block
    noisy = (BOA, *answer_ids, EOA, *[EOA] * tail)
    clean = (BOA, *answer_ids, EOA)
    n, c = len(noisy), len(clean)
    assert pack.length == p + n + c
    ids, labels = pack.input_ids.tolist(), pack.labels.tolist()
    ctx, cl = slice(0, p), slice(p + n, p + n + c)
    assert tuple(ids[ctx]) == tuple(prompt_ids) and tuple(ids[cl]) == clean
    assert pack.position_ids.tolist() == [*range(p), *range(p, p + n), *range(p, p + c)]
    assert pack.is_clean.tolist() == [True] * p + [False] * n + [True] * c
    assert pack.type_ids.tolist() == [1] * p + [1] + [3] * (n - 1) + [1] + [3] * (c - 1)
    blocks = [0, *(i // block for i in range(n - 1))]
    assert pack.block_ids.tolist() == [-1] * p + blocks + blocks[:c]
    # v1 spreads one unit of weight over a nonempty final-block tail.
    weights = [1.0] * (1 + a + 1) + ([1.0 / tail] * tail if tail else [])
    assert pack.loss_weights.tolist() == [1.0] * p + weights + [1.0] * c
    assert all(label == IGNORE_INDEX for label in labels[ctx] + labels[cl])
    assert labels[p] == IGNORE_INDEX and ids[p] == BOA  # BOA is never masked
    supervised = set()
    for row, token in enumerate(noisy):
        if labels[p + row] == IGNORE_INDEX:
            assert ids[p + row] == token
        else:
            assert (ids[p + row], labels[p + row]) == (MASK, token)
            supervised.add(blocks[row])
    assert supervised == set(blocks)  # at least one masked row per block
    assert pack.valid_mask.all() and not pack.prefix_mask.any()


def assert_completion_matches(completion, result, request_id, *, error=None):
    """Compare a Completion with a v1 TextResult, field by field."""
    usage = result.usage
    assert completion == Completion(
        request_id=request_id,
        token_ids=tuple(result.output_ids),
        text=" ".join(str(i) for i in result.output_ids if i not in SPECIAL_IDS),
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
            "error": error,
        },
    )


# Pinned identities and literal copies.


def test_v1_implementation_digest_is_pinned():
    # Hard-coded from base 2214077: the v1 identity files must stay byte-identical.
    assert u2_native.implementation_digest() == V1_DIGEST


def test_copied_literals_match_their_v1_sources():
    assert u2_options.GLOBAL_POLICY == masked_categorical.GLOBAL_POLICY
    assert u2_options.REFERENCE_POLICY == masked_categorical.REFERENCE_POLICY
    assert u2_adapter._INPUT_MARKERS == u2_text_renderer._INPUT_MARKERS == engtest.INPUT_MARKERS
    assert u2_options.MAX_POSITIONS == MAX_COMPILED_POSITIONS == NativeConfigV1().max_positions
    defaults = U2NativeOptions()
    contract = TextTokenContract(tokenizer_digest=DIGEST)
    assert (
        defaults.vocab_size,
        defaults.mask_token_id,
        defaults.boa_token_id,
        defaults.eoa_token_id,
    ) == (contract.vocab_size, contract.mask_token_id, contract.boa_token_id, contract.eoa_token_id)
    block = inspect.signature(compile_text_batch).parameters["block_size"].default
    assert defaults.train_block_size == block
    request = {field.name: field.default for field in dataclasses.fields(TextRequest)}
    assert (
        defaults.sample_block_size,
        defaults.steps_per_block,
        defaults.max_new_tokens,
        defaults.max_model_calls,
    ) == tuple(
        request[name]
        for name in ("block_size", "steps_per_block", "max_new_tokens", "max_model_calls")
    )
    assert defaults.dtype == "bfloat16" and defaults.objective_policy == GLOBAL
    assert defaults.missing_assets() == ASSET_OPTIONS and defaults.tokenizer_digest is None
    assert u2_adapter.U2_HIDDEN_SIZE == 2048


# The preset and its options.

ENV = {
    "source_root": "PRISM_U2_SOURCE_ROOT",
    "source_manifest": "PRISM_U2_SOURCE_MANIFEST",
    "source_manifest_sha256": "PRISM_U2_SOURCE_MANIFEST_SHA256",
    "imported_source_manifest": "PRISM_U2_IMPORTED_SOURCE_MANIFEST",
    "imported_source_manifest_sha256": "PRISM_U2_IMPORTED_SOURCE_MANIFEST_SHA256",
    "checkpoint_root": "PRISM_U2_CHECKPOINT_ROOT",
    "asset_manifest": "PRISM_U2_ASSET_MANIFEST",
    "asset_manifest_sha256": "PRISM_U2_ASSET_MANIFEST_SHA256",
    "tokenizer_digest": "PRISM_U2_TOKENIZER_DIGEST",
}


def test_preset_file_reads_assets_from_the_environment_and_pins_every_option():
    text = PRESET.read_text()
    raw = OmegaConf.to_container(OmegaConf.load(PRESET), resolve=False)
    assert dict(ASSET_ENV) == ENV
    options = raw["backend_options"]
    assert sorted(options) == sorted(OPTION_NAMES) and len(options) == len(OPTION_NAMES)
    defaults = U2NativeOptions()
    for name in OPTION_NAMES:
        if name in ENV:
            assert options[name] == "${oc.env:" + ENV[name] + ",null}"
            assert ENV[name] in text  # documented in the header
        else:
            assert options[name] == getattr(defaults, name), name
    assert raw["preset"] == PRESET.stem == "u2_native" and raw["backend"] == "u2_native"
    assert raw["backbone_id"] is None and raw["tokenizer_id"] is None
    assert raw["d_text"] == 2048 and raw["modalities"] == ["text"]


SAMPLER_FLAGS = (
    "alg",
    "alg_temp",
    "cfg_scale",
    "confidence_threshold",
    "do_sample",
    "guidance_scale",
    "num_beams",
    "remasking",
    "seed",
    "temperature",
    "threshold",
    "top_k",
    "top_p",
)
SAMPLER = (
    "u2_native's v1 sampler is greedy block diffusion (argmax with low-confidence "
    "remasking, no temperature, guidance or thresholds); unsupported sampler option(s): "
)


def test_sampler_refusal_names_the_v1_decoder():
    assert sorted(u2_options.SAMPLER_FLAGS) == list(SAMPLER_FLAGS)
    assert f"{u2_options.SAMPLER_MESSAGE}; unsupported sampler option(s): " == SAMPLER


@pytest.mark.parametrize("flag", SAMPLER_FLAGS)
def test_every_sampler_flag_is_rejected_by_name(flag):
    with pytest.raises(ValueError, match=re.escape(f"{SAMPLER}['{flag}']")):
        u2_options.parse_options({**TOY_FIELDS, flag: 1})
    with pytest.raises(ValueError, match=re.escape(f"{SAMPLER}['{flag}']")):
        parse_backend_options("u2_native", {flag: 1})


OPTION_ERRORS = {
    "bool-vocab": (
        {"vocab_size": True},
        "option 'vocab_size' must be an integer in [2, 2147483647]",
    ),
    "tiny-vocab": ({"vocab_size": 1}, "option 'vocab_size' must be an integer in [2, 2147483647]"),
    "mask-range": (
        {"mask_token_id": 157184},
        "option 'mask_token_id' must be an integer in [0, 157183]",
    ),
    "boa-range": ({"boa_token_id": -1}, "option 'boa_token_id' must be an integer in [0, 157183]"),
    "eoa-float": (
        {"eoa_token_id": 157166.0},
        "option 'eoa_token_id' must be an integer in [0, 157183]",
    ),
    "ids-distinct": (
        {"eoa_token_id": 156895},
        "options mask_token_id, boa_token_id and eoa_token_id must be distinct",
    ),
    "dtype": (
        {"dtype": "float32"},
        "option 'dtype' must be 'bfloat16': the pinned v1 loader fixes BF16 and has no "
        "conversion; got 'float32'",
    ),
    "reference-policy": (
        {"objective_policy": "u2_reference_rank_mean_v1"},
        "option 'objective_policy' 'u2_reference_rank_mean_v1' is not supported: its rank-mean "
        "reduction cannot be expressed as one LossTerm; use 'prism_global_weighted_masked_ce_v1'",
    ),
    "unknown-policy": (
        {"objective_policy": "mean"},
        "option 'objective_policy' must be 'prism_global_weighted_masked_ce_v1'; got 'mean'",
    ),
    "block-over-positions": (
        {"train_block_size": 64, "max_positions": 32},
        "option 'train_block_size' (64) exceeds 'max_positions' (32)",
    ),
    "positions": ({"max_positions": 769}, "option 'max_positions' must be an integer in [1, 768]"),
    "train-block": (
        {"train_block_size": 0},
        "option 'train_block_size' must be an integer in [1, 768]",
    ),
    "sample-block": (
        {"sample_block_size": 0},
        "option 'sample_block_size' must be an integer in [1, 128]",
    ),
    "new-tokens": (
        {"max_new_tokens": 129},
        "option 'max_new_tokens' must be an integer in [1, 128]",
    ),
    "steps-float": (
        {"steps_per_block": 1.0},
        "option 'steps_per_block' must be an integer in [1, 128]",
    ),
    "calls-str": (
        {"max_model_calls": "8"},
        "option 'max_model_calls' must be an integer in [1, 128]",
    ),
    "empty-root": (
        {"source_root": ""},
        "option 'source_root' must be null or a trimmed nonempty path",
    ),
    "untrimmed": (
        {"checkpoint_root": " fixture"},
        "option 'checkpoint_root' must be null or a trimmed nonempty path",
    ),
    "nul": (
        {"asset_manifest": "a\x00b"},
        "option 'asset_manifest' must be null or a trimmed nonempty path",
    ),
    "not-a-path": (
        {"source_root": 7},
        "option 'source_root' must be null or a trimmed nonempty path",
    ),
    "upper-pin": (
        {"source_manifest_sha256": "A" * 64},
        "option 'source_manifest_sha256' must be null or a bare lowercase 64-hex SHA256",
    ),
    "prefixed-pin": (
        {"asset_manifest_sha256": "sha256:" + "c" * 64},
        "option 'asset_manifest_sha256' must be null or a bare lowercase 64-hex SHA256",
    ),
    "bare-digest": (
        {"tokenizer_digest": "7" * 64},
        "option 'tokenizer_digest' must be null or 'sha256:' plus 64 hex",
    ),
    "unknown": ({"backbone": "x"}, "unknown u2_native option(s): ['backbone']; known options: ["),
}


@pytest.mark.parametrize("case", tuple(OPTION_ERRORS))
def test_bad_or_contradictory_options_fail_precisely(case):
    changes, message = OPTION_ERRORS[case]
    if not message.startswith("unknown"):
        message = "u2_native " + message
    with pytest.raises(ValueError, match=re.escape(message)):
        u2_options.parse_options(changes)
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_backend_options("u2_native", changes)


def test_token_id_ranges_follow_the_configured_vocabulary():
    with pytest.raises(
        ValueError, match=re.escape("'mask_token_id' must be an integer in [0, 63]")
    ):
        u2_options.parse_options({**TOY_FIELDS, "mask_token_id": 64})


def test_option_parsing_accepts_the_toy_and_the_defaults_and_rejects_bad_mappings():
    assert u2_options.parse_options(TOY_FIELDS) == toy_options()
    assert parse_backend_options("u2_native", None) == U2NativeOptions()
    assert parse_backend_options("u2_native", {}) == U2NativeOptions()
    assert parse_backend_options("u2_native", TOY_FIELDS).missing_assets() == ()
    partial = parse_backend_options("u2_native", {"source_root": "fixture/source"})
    assert partial.missing_assets() == ASSET_OPTIONS[1:]
    with pytest.raises(ValueError, match="^u2_native backend_options must be a mapping$"):
        u2_options.parse_options(["source_root"])
    with pytest.raises(ValueError, match="^backend_options must be a mapping$"):
        parse_backend_options("u2_native", ["source_root"])
    with pytest.raises(ValueError, match=re.escape("keys must be nonempty strings; got 1")):
        parse_backend_options("u2_native", {1: 2})
    with pytest.raises(ValueError, match=re.escape("keys must be nonempty strings; got ''")):
        parse_backend_options("u2_native", {"": 2})


# Hydra composition, ModelConfig construction and import isolation.


def compose_preset(*overrides):
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name="config", overrides=["model=u2_native", *overrides])


def set_asset_env(monkeypatch):
    for name, variable in ENV.items():
        monkeypatch.setenv(variable, TOY_FIELDS[name])


def clear_asset_env(monkeypatch):
    for variable in ENV.values():
        monkeypatch.delenv(variable, raising=False)


def test_hydra_composes_the_preset_into_a_factory_model_config(monkeypatch):
    from src.train import build_model_config

    set_asset_env(monkeypatch)
    cfg = compose_preset()
    assert cfg.model.preset == "u2_native" and cfg.model.backend == "u2_native"
    assert cfg.model.backend_contract_version == 1
    resolved = OmegaConf.to_container(cfg.model.backend_options, resolve=True)
    assets = {name: TOY_FIELDS[name] for name in ENV}
    assert resolved == {**dataclasses.asdict(U2NativeOptions()), **assets}
    config = build_model_config(cfg)
    assert (config.backend, config.backend_contract_version) == ("u2_native", 1)
    assert config.llm_backbone_id is None and config.llm_tokenizer_id is None
    assert config.backend_options == resolved and config.modalities == ["text"]
    parsed = parse_backend_options("u2_native", config.backend_options)
    assert parsed == U2NativeOptions(**assets) and parsed.missing_assets() == ()


MISSING_ASSETS = (
    "u2_native assets are not configured: source_root ($PRISM_U2_SOURCE_ROOT), "
    "source_manifest ($PRISM_U2_SOURCE_MANIFEST), source_manifest_sha256 "
    "($PRISM_U2_SOURCE_MANIFEST_SHA256), imported_source_manifest "
    "($PRISM_U2_IMPORTED_SOURCE_MANIFEST), imported_source_manifest_sha256 "
    "($PRISM_U2_IMPORTED_SOURCE_MANIFEST_SHA256), checkpoint_root ($PRISM_U2_CHECKPOINT_ROOT), "
    "asset_manifest ($PRISM_U2_ASSET_MANIFEST), asset_manifest_sha256 "
    "($PRISM_U2_ASSET_MANIFEST_SHA256). Set them in backend_options or through the preset's "
    "environment variables; nothing is downloaded"
)


def test_an_unset_environment_fails_at_construction_before_any_load(monkeypatch):
    from src.train import build_model_config

    clear_asset_env(monkeypatch)
    config = build_model_config(compose_preset())
    parsed = parse_backend_options("u2_native", config.backend_options)
    assert parsed == U2NativeOptions() and parsed.missing_assets() == ASSET_OPTIONS
    recorder = LoadRecorder(None)
    monkeypatch.setattr(u2_adapter, "_load_assets", recorder)
    with pytest.raises(U2AssetError, match=f"^{re.escape(MISSING_ASSETS)}$"):
        create_language_backend(
            "u2_native", config.backend_options, preset="u2_native", device="cpu"
        )
    monkeypatch.setenv("PRISM_U2_SOURCE_ROOT", "fixture/source")
    partial = build_model_config(compose_preset()).backend_options
    rest = "u2_native assets are not configured: source_manifest ($PRISM_U2_SOURCE_MANIFEST), "
    with pytest.raises(U2AssetError, match=f"^{re.escape(rest)}"):
        create_language_backend("u2_native", partial, preset="u2_native", device="cpu")
    assert recorder.calls == []


OVERRIDE_ERRORS = {
    "sampler-flag": (
        ["+model.backend_options.temperature=0.7"],
        f"{SAMPLER}['temperature']",
    ),
    "out-of-range": (
        ["model.backend_options.sample_block_size=129"],
        "u2_native option 'sample_block_size' must be an integer in [1, 128]",
    ),
    "unknown-option": (
        ["+model.backend_options.backbone=x"],
        "unknown u2_native option(s): ['backbone']; known options: [",
    ),
    "reference-policy": (
        ["model.backend_options.objective_policy=u2_reference_rank_mean_v1"],
        "u2_native option 'objective_policy' 'u2_reference_rank_mean_v1' is not supported",
    ),
    "ar-backbone": (
        ["model.backbone_id=fixture/model"],
        "backend 'u2_native' conflicts with a nonempty llm_backbone_id; its assets come from "
        "backend_options",
    ),
    "hf-selector": (["model.backend=hf_ar"], "backend 'hf_ar' requires a nonempty llm_backbone_id"),
    # No accidental fallback: a null or local selector would build the local AR
    # transformer, and the preset's backend_options refuse it.
    "local-selector": (
        ["model.backend=local_ar"],
        "backend_options are only accepted by adapter-built backends; backend 'local_ar' takes "
        "none",
    ),
    "null-selector": (
        ["model.backend=null"],
        "backend_options are only accepted by adapter-built backends; backend 'local_ar' takes "
        "none",
    ),
    "contract-version": (
        ["model.backend_contract_version=2"],
        "Unsupported contract_version 2; expected integer 1",
    ),
}


@pytest.mark.parametrize("case", tuple(OVERRIDE_ERRORS))
def test_hydra_overrides_fail_at_model_config_construction(case, monkeypatch):
    from src.train import build_model_config

    set_asset_env(monkeypatch)
    overrides, message = OVERRIDE_ERRORS[case]
    cfg = compose_preset(*overrides)
    with pytest.raises(ValueError, match=re.escape(message)):
        build_model_config(cfg)


def run_probe(script, cwd):
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(script), str(ROOT)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_parsing_and_selection_import_no_adapter_and_construction_only_the_selected_one(tmp_path):
    loaded = run_probe(
        """
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        heavy = ("torch", "transformers", "src.backends.execution", "src.backends.u2_adapter",
                 "src.backends.u2_native", "src.model", "src.train")
        from src.backends.factory import create_language_backend, parse_backend_options
        from src.config import ModelConfig

        parse_backend_options("u2_native", {"source_root": "fixture/source"})
        ModelConfig(backend="u2_native", backend_options={"max_new_tokens": 8},
                    modalities=["text"])
        parsed = sorted(name for name in heavy if name in sys.modules)
        try:
            create_language_backend("u2_native", {}, preset="u2_native", device="cpu")
        except ValueError as exc:
            refusal = type(exc).__name__ + ": " + str(exc).split(":")[0]
        built = sorted(name for name in sys.modules
                       if name in heavy or name.startswith(("src.backends.nemotron",
                                                            "transformers", "safetensors")))
        print(json.dumps([parsed, refusal, built]))
        """,
        tmp_path,
    )
    assert list(tmp_path.iterdir()) == []
    assert loaded == [
        [],
        "U2AssetError: u2_native assets are not configured",
        ["src.backends.execution", "src.backends.u2_adapter", "src.backends.u2_native", "torch"],
    ]


# create_backend: argument checks, placement and dtype.


def test_create_backend_checks_its_arguments_in_order_before_loading(monkeypatch):
    recorder = LoadRecorder(None)
    monkeypatch.setattr(u2_adapter, "_load_assets", recorder)
    good = toy_options()
    with pytest.raises(TypeError, match="^options must be U2NativeOptions; got dict$"):
        create_backend(dict(TOY_FIELDS), preset="u2_native", device="cpu")
    for preset in ("", " u2_native", "u2_native\n", None, 7):
        with pytest.raises(ValueError, match="^preset must be a trimmed nonempty string$"):
            create_backend(good, preset=preset, device="cpu")
    for dtype in (torch.float32, torch.float64, "bfloat16"):
        message = (
            "u2_native runs in torch.bfloat16 only (the pinned v1 loader has no conversion); "
            f"got dtype {dtype!r}"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            create_backend(good, preset="u2_native", device="cpu", dtype=dtype)
    explicit = (
        "u2_native requires an explicit device (cpu, cuda:<index> or xpu:<index>); pass "
        "backend_device. The v1 loader has no default placement, and its weights cannot move "
        "after load"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(explicit)}$"):
        create_backend(good, preset="u2_native")
    for device in (0, 1.5, ["cpu"], "gpu"):
        message = f"u2_native device {device!r} is not a torch device"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            create_backend(good, preset="u2_native", device=device)
    for device, shown in (
        ("cpu:0", "cpu:0"),
        ("cuda", "cuda"),
        ("xpu", "xpu"),
        ("meta", "meta"),
        (torch.device("mps", 0), "mps:0"),
    ):
        message = f"u2_native device must be cpu, cuda:<index> or xpu:<index>; got {shown!r}"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            create_backend(good, preset="u2_native", device=device)
    # The order: dtype, then device, then the assets, all before any load.
    bare = U2NativeOptions()
    with pytest.raises(ValueError, match="bfloat16 only"):
        create_backend(bare, preset="u2_native", dtype=torch.float32)
    with pytest.raises(ValueError, match="explicit device"):
        create_backend(bare, preset="u2_native")
    with pytest.raises(U2AssetError, match=f"^{re.escape(MISSING_ASSETS)}$"):
        create_backend(bare, preset="u2_native", device="cpu", dtype=torch.bfloat16)
    assert recorder.calls == []


def test_the_loaded_dtype_must_be_the_requested_one(monkeypatch):
    message = "u2_native loaded its model in torch.float64, not in the requested torch.bfloat16"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        toy_backend(monkeypatch, torch.float64, requested=torch.bfloat16)
    toy = toy_backend(monkeypatch, torch.bfloat16, requested=torch.bfloat16)
    assert toy.backend._forward.dtype == torch.bfloat16
    assert toy_backend(monkeypatch, torch.float32).backend._forward.dtype == torch.float32


def test_the_loaded_device_must_be_the_requested_one(monkeypatch):
    class Elsewhere(U2NativeForward):
        @property
        def device(self):
            return torch.device("meta")

    monkeypatch.setattr(u2_native, "U2NativeForward", Elsewhere)
    message = "u2_native loaded its model on meta, not on the requested cpu"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        toy_backend(monkeypatch)


# The loader, stage by stage: recorders, real manifest files and real verifiers.

PREFLIGHT_LIST = [{"path": "models/u2.py", "sha256": "1" * 64}]
TRUST_OBJECT = {"files": {"models/u2.py": {"sha256": "1" * 64}}}
CHECKPOINT_FILES = {
    "tokenizer.json": {"sha256": "d" * 64},
    "model.safetensors": {"sha256": "e" * 64},
}


def pinned(path, payload):
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    path.write_bytes(raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def manifest_options(tmp_path, *, preflight=PREFLIGHT_LIST, trust=TRUST_OBJECT, **changes):
    """Toy options over real, pinned source manifests in ``tmp_path``."""
    source_manifest, source_sha = pinned(tmp_path / "preflight.json", preflight)
    imported, imported_sha = pinned(tmp_path / "trust.json", trust)
    fields = {
        "source_root": str(tmp_path / "source"),
        "source_manifest": source_manifest,
        "source_manifest_sha256": source_sha,
        "imported_source_manifest": imported,
        "imported_source_manifest_sha256": imported_sha,
        "checkpoint_root": str(tmp_path / "nvidia"),
        "asset_manifest": str(tmp_path / "assets.json"),
    }
    return toy_options(**{**fields, **changes})


class LoaderStages:
    """Records every loader stage with its whole call; ``fail`` makes one stage raise.

    ``real`` lists the manifest kinds that go to the real ``verify_manifest``.
    """

    def __init__(self, monkeypatch, *, fail=None, error=ValueError, digest=DIGEST, real=()):
        self.events = []
        self.fail, self.error, self.digest, self.real = fail, error, digest, real
        self.source = SimpleNamespace(kind="verified-source")
        self.files = SimpleNamespace(
            files=MappingProxyType(CHECKPOINT_FILES),
            identity=MappingProxyType(
                {"repository": "fixture/u2", "variant": "nvidia", "revision": "fixture-revision"}
            ),
            read=self.read,
        )
        self.report = SimpleNamespace(require_metadata=self.require_metadata, vocab_size=VOCAB)
        identity = SimpleNamespace(tokenizer_digest=OTHER_DIGEST)
        self.bound = SimpleNamespace(spec=SimpleNamespace(identity=identity))
        for name in (
            "verify_manifest",
            "require_import_runtime",
            "tokenizer_digest",
            "preflight_u2",
            "load_checkpoint",
        ):
            monkeypatch.setattr(u2_adapter, name, getattr(self, name))

    def _maybe_fail(self, stage):
        if stage == self.fail:
            raise self.error(f"synthetic {stage} failure")

    def verify_manifest(self, root, manifest, *, expected_sha256, kind, variant_prefix=None):
        self.events.append(
            ("verify_manifest", root, manifest, expected_sha256, kind, variant_prefix)
        )
        if kind in self.real:
            return u2_checkpoint.verify_manifest(
                root,
                manifest,
                expected_sha256=expected_sha256,
                kind=kind,
                variant_prefix=variant_prefix,
            )
        self._maybe_fail(f"verify_manifest:{kind}")
        return self.source if kind == "source" else self.files

    def require_import_runtime(self, device):
        self.events.append(("require_import_runtime", device))
        u2_checkpoint.require_import_runtime(device)

    def read(self, name):
        self.events.append(("read", name))
        self._maybe_fail("read")
        return b"tokenizer bytes"

    def tokenizer_digest(self, artifacts):
        self.events.append(("tokenizer_digest", dict(artifacts)))
        self._maybe_fail("tokenizer_digest")
        return self.digest

    def preflight_u2(self, source_root, checkpoint_root, requirements, *, source_manifest):
        self.events.append(
            ("preflight_u2", source_root, checkpoint_root, requirements, source_manifest)
        )
        self._maybe_fail("preflight_u2")
        return self.report

    def require_metadata(self):
        self.events.append(("require_metadata",))
        self._maybe_fail("require_metadata")

    def load_checkpoint(self, files, source, *, device, dtype, preflight):
        self.events.append(("load_checkpoint", files, source, device, dtype, preflight))
        self._maybe_fail("load_checkpoint")
        return self.bound, object()

    def names(self):
        return [
            f"{event[0]}:{event[4]}" if event[0] == "verify_manifest" else event[0]
            for event in self.events
        ]


CPU = torch.device("cpu")


def test_the_loader_runs_every_stage_in_the_v1_order_with_whole_calls(tmp_path, monkeypatch):
    options = manifest_options(tmp_path)
    stages = LoaderStages(monkeypatch)
    loaded = u2_adapter._load_assets(options, CPU)
    source_root, checkpoint_root = tmp_path / "source", tmp_path / "nvidia"
    requirements = U2PreflightRequirements(
        DIGEST,
        "llada2_moe",
        dtype="bfloat16",
        artifact_hashes={"tokenizer.json": "d" * 64, "model.safetensors": "e" * 64},
    )
    assert stages.events == [
        (
            "verify_manifest",
            source_root,
            tmp_path / "trust.json",
            options.imported_source_manifest_sha256,
            "source",
            None,
        ),
        ("require_import_runtime", CPU),
        (
            "verify_manifest",
            checkpoint_root,
            tmp_path / "assets.json",
            "c" * 64,
            "checkpoint",
            "nvidia/",
        ),
        ("read", "tokenizer.json"),
        ("tokenizer_digest", {"tokenizer.json": b"tokenizer bytes"}),
        ("preflight_u2", source_root, checkpoint_root, requirements, tmp_path / "preflight.json"),
        ("require_metadata",),
        ("load_checkpoint", stages.files, stages.source, CPU, torch.bfloat16, stages.report),
    ]
    assert type(loaded) is u2_adapter._Loaded and loaded.bound is stages.bound
    # The contract carries the bound model's digest, not the manifest's.
    assert loaded.contract == TextTokenContract(tokenizer_digest=OTHER_DIGEST)
    assert (loaded.profile, loaded.model_id, loaded.revision) == (
        "u2_split_v1",
        "fixture/u2:nvidia",
        "fixture-revision",
    )


def test_the_tokenizer_pin_is_checked_before_preflight(tmp_path, monkeypatch):
    stages = LoaderStages(monkeypatch, digest=OTHER_DIGEST)
    message = (
        f"u2_native tokenizer identity mismatch: the asset manifest gives {OTHER_DIGEST}, "
        f"option 'tokenizer_digest' pins {DIGEST}"
    )
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(manifest_options(tmp_path), CPU)
    assert stages.names()[-1] == "tokenizer_digest" and len(stages.events) == 5
    stages = LoaderStages(monkeypatch, digest=OTHER_DIGEST)
    u2_adapter._load_assets(manifest_options(tmp_path, tokenizer_digest=None), CPU)
    (requirements,) = [event[3] for event in stages.events if event[0] == "preflight_u2"]
    assert requirements.tokenizer_digest == OTHER_DIGEST


def test_devices_are_checked_after_source_verification_and_never_fall_back(tmp_path, monkeypatch):
    options = manifest_options(tmp_path)
    stages = LoaderStages(monkeypatch)
    with pytest.raises(u2_checkpoint.UnsupportedRuntimeError, match="^explicit supported device"):
        u2_adapter._load_assets(options, torch.device("cpu", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    unavailable = "^selected indexed device unavailable; no fallback$"
    with pytest.raises(UnsupportedRuntimeError, match=unavailable):
        u2_adapter._load_assets(options, torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(UnsupportedRuntimeError, match=unavailable):
        u2_adapter._load_assets(options, torch.device("cuda", 1))
    assert stages.names() == ["verify_manifest:source", "require_import_runtime"] * 3


STAGE_LABELS = {
    "verify_manifest:source": "imported-source verification",
    "verify_manifest:checkpoint": "asset verification",
    "read": "asset verification",
    "tokenizer_digest": "tokenizer identity",
    "preflight_u2": "preflight",
    "require_metadata": "preflight",
    "load_checkpoint": "checkpoint load",
}


@pytest.mark.parametrize("error", (ValueError, OSError), ids=("value", "os"))
@pytest.mark.parametrize("stage", tuple(STAGE_LABELS))
def test_each_loader_stage_failure_names_its_stage(stage, error, tmp_path, monkeypatch):
    stages = LoaderStages(monkeypatch, fail=stage, error=error)
    message = f"u2_native {STAGE_LABELS[stage]} failed: synthetic {stage} failure"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$") as info:
        u2_adapter._load_assets(manifest_options(tmp_path), CPU)
    assert type(info.value.__cause__) is error
    assert str(info.value.__cause__) == f"synthetic {stage} failure"
    assert stages.names()[-1] == stage


def test_runtime_failures_pass_through_unrenamed(tmp_path, monkeypatch):
    LoaderStages(monkeypatch, fail="load_checkpoint", error=RuntimeError)
    with pytest.raises(RuntimeError, match="^synthetic load_checkpoint failure$") as info:
        u2_adapter._load_assets(manifest_options(tmp_path), CPU)
    assert type(info.value) is RuntimeError


def test_the_real_verifiers_refuse_unverifiable_sources_and_checkpoints(tmp_path, monkeypatch):
    stages = LoaderStages(monkeypatch, real=("source",))
    options = manifest_options(tmp_path)
    message = "u2_native imported-source verification failed: artifact root must be a directory"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    (tmp_path / "source").mkdir()
    message = (
        "u2_native imported-source verification failed: source manifest revision or files mismatch"
    )
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    (tmp_path / "nvidia").mkdir()
    message = "u2_native asset verification failed: manifest must be a bounded regular file"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    assets, assets_sha = pinned(tmp_path / "assets.json", {"schema": 1, "files": []})
    message = "u2_native asset verification failed: trusted manifest SHA256 mismatch"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    message = (
        "u2_native asset verification failed: checkpoint identity or exact variant-prefix "
        "mapping mismatch"
    )
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(dataclasses.replace(options, asset_manifest_sha256=assets_sha), CPU)
    assert stages.names()[-1] == "verify_manifest:checkpoint"


def manifest_refusals(tmp_path):
    """Pinned-manifest refusals: (option changes, exact message or prefix)."""
    trust_path, trust_sha = pinned(tmp_path / "trust.json", TRUST_OBJECT)
    preflight_path, preflight_sha = pinned(tmp_path / "preflight.json", PREFLIGHT_LIST)
    cases = {
        "missing": (
            {"source_manifest": str(tmp_path / "absent.json")},
            "u2_native option 'source_manifest' must name a bounded regular file",
        ),
        "directory": (
            {"imported_source_manifest": str(tmp_path)},
            "u2_native option 'imported_source_manifest' must name a bounded regular file",
        ),
        "source-pin": (
            {"source_manifest_sha256": "0" * 64},
            "u2_native option 'source_manifest' does not match its pinned SHA256",
        ),
        "imported-pin": (
            {"imported_source_manifest_sha256": "0" * 64},
            "u2_native option 'imported_source_manifest' does not match its pinned SHA256",
        ),
        "swapped-source": (
            {"source_manifest": trust_path, "source_manifest_sha256": trust_sha},
            "u2_native option 'source_manifest' must be the six-entry preflight list (a JSON "
            "list of file entries), not the imported-source trust manifest",
        ),
        "swapped-imported": (
            {
                "imported_source_manifest": preflight_path,
                "imported_source_manifest_sha256": preflight_sha,
            },
            "u2_native option 'imported_source_manifest' must be the imported-source trust "
            "manifest (a JSON object with a files object), not the six-entry preflight list",
        ),
    }
    for name, raw, message in (
        (
            "duplicate",
            b'[{"path": "a", "path": "b"}]',
            "is not strict JSON: duplicate JSON key: path",
        ),
        ("nan", b'[{"size": NaN}]', "is not strict JSON: nonfinite JSON: NaN"),
        ("utf8", b"[\xff]", "is not strict JSON: "),
        ("truncated", b'[{"path": "a"}', "is not strict JSON: "),
        ("entries", b'["models/u2.py"]', "must be the six-entry preflight list"),
    ):
        path, sha = pinned(tmp_path / f"{name}.json", raw)
        changes = {"source_manifest": path, "source_manifest_sha256": sha}
        cases[name] = (changes, f"u2_native option 'source_manifest' {message}")
    return cases


REFUSAL_NAMES = (
    "missing",
    "directory",
    "source-pin",
    "imported-pin",
    "swapped-source",
    "swapped-imported",
    "duplicate",
    "nan",
    "utf8",
    "truncated",
    "entries",
)


@pytest.mark.parametrize("case", REFUSAL_NAMES)
def test_pinned_source_manifests_are_strict_and_refused_before_any_stage(
    case, tmp_path, monkeypatch
):
    options = manifest_options(tmp_path)
    changes, message = manifest_refusals(tmp_path)[case]
    stages = LoaderStages(monkeypatch)
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}"):
        u2_adapter._load_assets(dataclasses.replace(options, **changes), CPU)
    assert stages.events == []


def test_manifest_symlinks_are_refused(tmp_path, monkeypatch):
    options = manifest_options(tmp_path)
    link = tmp_path / "linked.json"
    link.symlink_to(tmp_path / "preflight.json")
    stages = LoaderStages(monkeypatch)
    prefix = "u2_native option 'source_manifest': symlink input: "
    with pytest.raises(U2AssetError, match=f"^{re.escape(prefix)}"):
        u2_adapter._load_assets(dataclasses.replace(options, source_manifest=str(link)), CPU)
    assert stages.events == []


# Malformed manifest entries against the real v1 verifiers: each is refused with
# its stage named and no weight load, never as an escaping AttributeError.

ASSET_STAGE = "u2_native asset verification failed: "
IMPORTED_STAGE = "u2_native imported-source verification failed: "
SYNTHETIC_TOKENIZER = b'{"model": {"vocab": {}}}\n'
FIRST_SOURCE, *_, LAST_SOURCE = u2_checkpoint.SOURCE_HASHES


def tokenizer_item(**changes):
    """The checkpoint-manifest item of the synthetic ``nvidia/tokenizer.json``."""
    item = {
        "path": "nvidia/tokenizer.json",
        "bytes": len(SYNTHETIC_TOKENIZER),
        "sha256": hashlib.sha256(SYNTHETIC_TOKENIZER).hexdigest(),
    }
    return {**item, **changes}


def checkpoint_assets(tmp_path, files, **fields):
    """Pin a checkpoint manifest that passes v1's identity gate over ``tmp_path/nvidia``."""
    (tmp_path / "nvidia").mkdir()
    (tmp_path / "nvidia" / "tokenizer.json").write_bytes(SYNTHETIC_TOKENIZER)
    payload = {
        "schema": 1,
        "repository": "internlm/InternLumina-U2",
        "revision": u2_checkpoint.CHECKPOINT_REVISION,
        "files": files,
        **fields,
    }
    return pinned(tmp_path / "assets.json", payload)


def trust_manifest(changes=None, *, first=None):
    """The source trust manifest: the six pinned entries in v1's order, some replaced.

    ``first`` holds extra entries placed before the pinned ones.
    """
    files = dict(first or {})
    for name, digest in u2_checkpoint.SOURCE_HASHES.items():
        files[name] = (changes or {}).get(name, {"sha256": digest})
    return {"source_revision": u2_checkpoint.SOURCE_REVISION, "files": files}


def not_an_object(where, key, kind):
    return f"{where}[{key!r}] is {kind}, not a JSON object"


def causes(error):
    """The types of a refusal and of every exception behind it."""
    kinds = []
    while error is not None:
        kinds.append(type(error))
        error = error.__cause__ or error.__context__
    return kinds


def escapes(error):
    """True if an AttributeError, TypeError or KeyError is behind a refusal."""
    return any(issubclass(kind, (AttributeError, TypeError, KeyError)) for kind in causes(error))


CHECKPOINT_ENTRIES = {
    # v1 calls .get on each item (u2_checkpoint.py:265): these escaped it.
    "null": ([None], not_an_object("asset manifest files", 0, "null")),
    "string": (["nvidia/tokenizer.json"], not_an_object("asset manifest files", 0, "a string")),
    "number": ([7], not_an_object("asset manifest files", 0, "a number")),
    "boolean": ([True], not_an_object("asset manifest files", 0, "a boolean")),
    "array": ([[]], not_an_object("asset manifest files", 0, "an array")),
    "after-a-good-item": (
        [tokenizer_item(), None],
        not_an_object("asset manifest files", 1, "null"),
    ),
    # v1 names these itself; the adapter leaves them to it.
    "path-not-a-string": ([tokenizer_item(path=7)], "manifest path lacks exact variant prefix"),
    "sha256-not-a-string": (
        [tokenizer_item(sha256=7)],
        "original artifact identity mismatch: tokenizer.json",
    ),
    "bytes-a-string": (
        [tokenizer_item(bytes=str(len(SYNTHETIC_TOKENIZER)))],
        "missing or invalid artifact: tokenizer.json",
    ),
    "bytes-a-boolean": (
        [tokenizer_item(bytes=True)],
        "missing or invalid artifact: tokenizer.json",
    ),
}


@pytest.mark.parametrize("case", tuple(CHECKPOINT_ENTRIES))
def test_malformed_checkpoint_entries_are_refused_by_stage_with_the_real_verifier(
    case, tmp_path, monkeypatch
):
    files, message = CHECKPOINT_ENTRIES[case]
    _, assets_sha = checkpoint_assets(tmp_path, files)
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    options = manifest_options(tmp_path, asset_manifest_sha256=assets_sha)
    with pytest.raises(U2AssetError, match=f"^{re.escape(ASSET_STAGE + message)}$") as info:
        u2_adapter._load_assets(options, CPU)
    assert stages.names()[:2] == ["verify_manifest:source", "require_import_runtime"]
    assert stages.names().count("load_checkpoint") == 0
    assert not escapes(info.value)


SOURCE_ENTRIES = {
    # v1 calls .get on the six pinned entries in order, then on each entry whose
    # file exists (u2_checkpoint.py:296, :308): these escaped it.
    "first-null": (
        trust_manifest({FIRST_SOURCE: None}),
        not_an_object("imported-source manifest files", FIRST_SOURCE, "null"),
    ),
    "first-string": (
        trust_manifest({FIRST_SOURCE: u2_checkpoint.SOURCE_HASHES[FIRST_SOURCE]}),
        not_an_object("imported-source manifest files", FIRST_SOURCE, "a string"),
    ),
    "last-number": (
        trust_manifest({LAST_SOURCE: 7}),
        not_an_object("imported-source manifest files", LAST_SOURCE, "a number"),
    ),
    "last-array": (
        trust_manifest({LAST_SOURCE: []}),
        not_an_object("imported-source manifest files", LAST_SOURCE, "an array"),
    ),
    "extra-null": (
        trust_manifest(first={"notes.txt": None}),
        not_an_object("imported-source manifest files", "notes.txt", "null"),
    ),
    # v1 names a digest that is not a string itself.
    "sha256-not-a-string": (
        trust_manifest({FIRST_SOURCE: {"sha256": 7}}),
        "source manifest does not preserve six pinned files",
    ),
}


@pytest.mark.parametrize("case", tuple(SOURCE_ENTRIES))
def test_malformed_source_entries_are_refused_by_stage_with_the_real_verifier(
    case, tmp_path, monkeypatch
):
    trust, message = SOURCE_ENTRIES[case]
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "notes.txt").write_bytes(b"synthetic notes\n")
    stages = LoaderStages(monkeypatch, real=("source",))
    with pytest.raises(U2AssetError, match=f"^{re.escape(IMPORTED_STAGE + message)}$") as info:
        u2_adapter._load_assets(manifest_options(tmp_path, trust=trust), CPU)
    assert stages.names() in ([], ["verify_manifest:source"])
    assert stages.names().count("load_checkpoint") == 0
    assert not escapes(info.value)


DEEP_JSON = b"[" * 100_000 + b"]" * 100_000
DEEP_REFUSALS = {
    "source_manifest": "u2_native option 'source_manifest' is not strict JSON: ",
    "imported_source_manifest": "u2_native option 'imported_source_manifest' is not strict JSON: ",
    "asset_manifest": ASSET_STAGE + "asset manifest is not strict JSON: ",
}


@pytest.mark.parametrize("name", tuple(DEEP_REFUSALS))
def test_manifests_nested_past_the_parser_limit_are_refused_by_name(name, tmp_path, monkeypatch):
    # JSON nesting past the recursion limit: v1's parser (u2_checkpoint.py:152)
    # and the adapter's strict parser raise RecursionError, not ValueError.
    path, sha = pinned(tmp_path / "deep.json", DEEP_JSON)
    (tmp_path / "nvidia").mkdir()
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    options = manifest_options(tmp_path, **{name: path, f"{name}_sha256": sha})
    with pytest.raises(U2AssetError, match=f"^{re.escape(DEEP_REFUSALS[name])}") as info:
        u2_adapter._load_assets(options, CPU)
    assert RecursionError in causes(info.value) and not escapes(info.value)
    assert stages.names().count("load_checkpoint") == 0


def test_well_formed_manifests_pass_the_real_verifiers_and_load_once(tmp_path, monkeypatch):
    code = b"# synthetic pinned source\n"
    (tmp_path / "source" / "models").mkdir(parents=True)
    (tmp_path / "source" / "models" / "u2.py").write_bytes(code)
    code_sha = hashlib.sha256(code).hexdigest()
    # One synthetic pinned source file stands in for the six real ones.
    monkeypatch.setattr(u2_checkpoint, "SOURCE_HASHES", {"models/u2.py": code_sha})
    trust = {
        "source_revision": u2_checkpoint.SOURCE_REVISION,
        "files": {"models/u2.py": {"sha256": code_sha, "bytes": len(code)}},
    }
    config = b'{"vocab_size": 64}\n'
    git_blob = hashlib.sha1(b"blob %d\0" % len(config) + config).hexdigest()
    # v1 accepts a null sha256 beside a matching git blob, so the adapter must too.
    config_item = {
        "path": "nvidia/config.json",
        "bytes": len(config),
        "sha256": None,
        "git_blob_sha1": git_blob,
    }
    total = len(SYNTHETIC_TOKENIZER) + len(config)
    _, assets_sha = checkpoint_assets(tmp_path, [tokenizer_item(), config_item], total_bytes=total)
    (tmp_path / "nvidia" / "config.json").write_bytes(config)
    stages = LoaderStages(monkeypatch, real=("source", "checkpoint"))
    options = manifest_options(tmp_path, trust=trust, asset_manifest_sha256=assets_sha)
    loaded = u2_adapter._load_assets(options, CPU)
    assert stages.names() == [
        "verify_manifest:source",
        "require_import_runtime",
        "verify_manifest:checkpoint",
        "tokenizer_digest",
        "preflight_u2",
        "require_metadata",
        "load_checkpoint",
    ]
    assert stages.events[3] == ("tokenizer_digest", {"tokenizer.json": SYNTHETIC_TOKENIZER})
    assert stages.events[4][3].artifact_hashes == {
        "tokenizer.json": hashlib.sha256(SYNTHETIC_TOKENIZER).hexdigest(),
        "config.json": hashlib.sha256(config).hexdigest(),
    }
    _, files, source, *_ = stages.events[6]
    assert type(files) is type(source) is u2_checkpoint.VerifiedFiles
    assert dict(files.files["config.json"]) == {
        "bytes": len(config),
        "sha256": hashlib.sha256(config).hexdigest(),
        "git_blob_sha1": git_blob,
        "verified_original": "git_blob_sha1",
    }
    assert source.files["models/u2.py"]["sha256"] == code_sha
    assert (loaded.bound, loaded.model_id, loaded.revision) == (
        stages.bound,
        "internlm/InternLumina-U2:nvidia",
        u2_checkpoint.CHECKPOINT_REVISION,
    )


# The vocabulary the verified config gives is compared before any weight loads.

VOCAB_REFUSAL = (
    "u2_native options differ from the verified checkpoint metadata: option 'vocab_size' is "
)


def complete_report(vocab_size):
    """A complete preflight report whose verified config.json gives ``vocab_size``."""
    return U2PreflightReport(
        source_revision=u2_checkpoint.SOURCE_REVISION,
        source_verified=True,
        files=(),
        required_artifacts=(),
        available_artifacts=(),
        missing=(),
        incompatible=(),
        tokenizer_digest=DIGEST,
        vocab_size=vocab_size,
        max_position_embeddings=768,
        dtype="bfloat16",
        split_layout="split_candidate",
        package_versions=(),
        metadata_complete=True,
    )


def pin_checkpoint(tmp_path, files):
    """Write ``files`` to ``tmp_path/nvidia`` and pin a manifest that v1's verifier admits.

    Returns the manifest's SHA256.
    """
    (tmp_path / "nvidia").mkdir()
    items = []
    for name, raw in files.items():
        (tmp_path / "nvidia" / name).write_bytes(raw)
        sha256 = hashlib.sha256(raw).hexdigest()
        items.append({"path": f"nvidia/{name}", "bytes": len(raw), "sha256": sha256})
    payload = {
        "schema": 1,
        "repository": "internlm/InternLumina-U2",
        "revision": u2_checkpoint.CHECKPOINT_REVISION,
        "files": items,
        "total_bytes": sum(len(raw) for raw in files.values()),
    }
    return pinned(tmp_path / "assets.json", payload)[1]


TOY_CONFIG = b'{"vocab_size": 64}\n'


def verified_config(tmp_path, config):
    """Pin a checkpoint of the synthetic tokenizer and ``config``; return the manifest pin."""
    return pin_checkpoint(tmp_path, {"tokenizer.json": SYNTHETIC_TOKENIZER, "config.json": config})


def test_a_vocabulary_option_the_verified_config_contradicts_is_refused_before_loading(
    tmp_path, monkeypatch
):
    sha = verified_config(tmp_path, TOY_CONFIG)
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    message = VOCAB_REFUSAL + "65, its config.json has 64"
    options = manifest_options(tmp_path, asset_manifest_sha256=sha, vocab_size=65)
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    assert stages.names()[-2:] == ["preflight_u2", "require_metadata"]
    assert stages.names().count("load_checkpoint") == 0
    # The verified toy config gives 64; the stubbed complete report says 157184.
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    stages.report = complete_report(157184)
    u2_adapter._load_assets(manifest_options(tmp_path, asset_manifest_sha256=sha), CPU)
    assert stages.names().count("load_checkpoint") == 1
    stages = LoaderStages(monkeypatch, real=("checkpoint",))
    stages.report = complete_report(157184)
    message = VOCAB_REFUSAL + "157184, its config.json has 64"
    options = manifest_options(tmp_path, asset_manifest_sha256=sha, vocab_size=157184)
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        u2_adapter._load_assets(options, CPU)
    assert stages.names()[-1] == "preflight_u2"
    assert stages.names().count("load_checkpoint") == 0


def test_a_vocabulary_option_the_verified_config_confirms_loads_once(tmp_path, monkeypatch):
    stages = LoaderStages(monkeypatch)
    stages.report = complete_report(VOCAB)
    loaded = u2_adapter._load_assets(manifest_options(tmp_path), CPU)
    assert stages.names()[-2:] == ["preflight_u2", "load_checkpoint"]
    assert stages.names().count("load_checkpoint") == 1
    assert stages.events[-1][-1] is stages.report and loaded.bound is stages.bound


# v1's split config: the required keys of validate_split_config (u2_checkpoint.py:794-816).
U2_CONFIG = {
    "model_type": "llada2_moe",
    "num_codebooks": 8,
    "torch_dtype": "bfloat16",
    "vocab_size": 157184,
    "num_hidden_layers": 20,
    "first_k_dense_replace": 1,
    "num_experts": 256,
    "num_shared_experts": 1,
    "hidden_size": 2048,
    "intermediate_size": 5120,
    "moe_intermediate_size": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
    "max_position_embeddings": 16384,
    "_moe_implementation": "fused",
    "use_cache": False,
    "use_sliding_window": False,
}
SPLIT_REFUSAL = "incompatible split/eight-channel/model-dimension config"


def u2_config(**changes):
    """``U2_CONFIG`` with ``changes`` as JSON bytes; a change to None drops the key."""
    config = {**U2_CONFIG, **changes}
    return json.dumps({key: value for key, value in config.items() if value is not None}).encode()


def u2_checkpoint_files(config):
    """Synthetic metadata around ``config`` that the real preflight reports complete.

    As in ``test_u2_preflight``'s bundle: no weights; the shard is a placeholder
    that preflight hashes and never parses, and the code files never run.
    """
    tokenizer = {
        "model": {"vocab": {"hello": 1}},
        "added_tokens": [
            {"content": token, "id": token_id}
            for token, token_id in u2_preflight.SPECIAL_TOKEN_IDS.items()
        ],
    }
    index = {"weight_map": {"model.layers.0.mlp.experts.0.gate_proj.weight": "part.safetensors"}}
    code = b"raise RuntimeError('must never import')\n"
    return {
        "config.json": config,
        "tokenizer.json": json.dumps(tokenizer).encode(),
        "tokenizer_config.json": b'{"tokenizer_class": "FixtureTokenizer"}',
        "model.safetensors.index.json": json.dumps(index).encode(),
        "part.safetensors": b"not real weights",
        "configuration_internluminau2.py": code,
        "modeling_internluminau2.py": code,
        "tokenbridge.py": code,
        "parallel_plan.py": code,
    }


def preflight_sources(tmp_path, monkeypatch):
    """Stand-ins for the pinned sources under ``tmp_path/source``; returns their list.

    As in ``test_u2_preflight``'s bundle, only the expected content hashes change.
    """
    hashes = {}
    for name in u2_preflight.SOURCE_HASHES:
        path = tmp_path / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"raise RuntimeError('must never execute')\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(u2_preflight, "SOURCE_HASHES", hashes)
    return [
        {"path": name, "sha256": sha256, "revision": u2_preflight.SOURCE_REVISION}
        for name, sha256 in hashes.items()
    ]


class StrictLoadStages(LoaderStages):
    """``LoaderStages`` whose load stub runs v1's strict config path on the verified files.

    ``refused_by`` names the v1 step that was running when the load stub raised;
    it is None, and ``config`` holds the parsed config, when both steps passed.
    """

    refused_by = config = None

    def load_checkpoint(self, files, source, *, device, dtype, preflight):
        loaded = super().load_checkpoint(
            files, source, device=device, dtype=dtype, preflight=preflight
        )
        # The strict loader's own config steps (u2_checkpoint.py:886-887).
        self.refused_by = "json_object"
        config = u2_checkpoint.json_object(files.read("config.json"))
        self.refused_by = "validate_split_config"
        u2_checkpoint.validate_split_config(config)
        self.refused_by, self.config = None, config
        return loaded


class RealPreflightStages(StrictLoadStages):
    """``StrictLoadStages`` that also runs the real ``preflight_u2`` and keeps its report."""

    def preflight_u2(self, source_root, checkpoint_root, requirements, *, source_manifest):
        super().preflight_u2(
            source_root, checkpoint_root, requirements, source_manifest=source_manifest
        )
        self.report = u2_preflight.preflight_u2(
            source_root, checkpoint_root, requirements, source_manifest=source_manifest
        )
        return self.report


@pytest.mark.parametrize("option", (157184, 157185))
def test_the_early_vocabulary_check_reads_the_verified_config_not_preflights_read(
    option, tmp_path, monkeypatch
):
    # PRI-173's schedule: preflight hashes the pinned config (157184), the file
    # holds 157185 only while preflight's own JSON read runs, and the pinned
    # bytes are back before the strict loader's verified read.
    config = u2_config()
    transient = u2_config(vocab_size=157185)
    files = u2_checkpoint_files(config)
    sha = pin_checkpoint(tmp_path, files)
    digest = u2_text_renderer.tokenizer_digest(
        {name: files[name] for name in u2_adapter.TOKENIZER_ARTIFACT_NAMES if name in files}
    )
    config_path = (tmp_path / "nvidia" / "config.json").resolve()
    read_metadata, reads = u2_preflight._metadata_bytes, []

    def parse_during_update(path):
        if Path(path).resolve() != config_path:
            return read_metadata(path)
        config_path.write_bytes(transient)
        try:
            reads.append(read_metadata(path))
            return reads[-1]
        finally:
            config_path.write_bytes(config)

    monkeypatch.setattr(u2_preflight, "_metadata_bytes", parse_during_update)
    stages = RealPreflightStages(monkeypatch, digest=digest, real=("checkpoint",))
    options = manifest_options(
        tmp_path,
        preflight=preflight_sources(tmp_path, monkeypatch),
        asset_manifest_sha256=sha,
        tokenizer_digest=digest,
        vocab_size=option,
    )
    if option == 157184:  # the verified config's value: not refused early, loaded once
        u2_adapter._load_assets(options, CPU)
        assert stages.refused_by is None and stages.config["vocab_size"] == 157184
    else:  # only preflight's own read agrees: refused before loading
        message = VOCAB_REFUSAL + "157185, its config.json has 157184"
        with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
            u2_adapter._load_assets(options, CPU)
        assert stages.names()[-1] == "preflight_u2"
    assert stages.names().count("load_checkpoint") == int(option == 157184)
    # The schedule ran: preflight matched the pinned hash, parsed the transient
    # bytes once and reported complete metadata with their vocabulary.
    assert reads == [transient] and config_path.read_bytes() == config
    (evidence,) = [
        item
        for item in stages.report.files
        if (item.area, item.path) == ("checkpoint", "config.json")
    ]
    assert evidence.matches_expected is True
    assert evidence.sha256 == hashlib.sha256(config).hexdigest()
    assert stages.report.metadata_complete is True and stages.report.vocab_size == 157185


# Verified configs the early check leaves to v1, with the strict step that
# refuses each and its message. The stubbed report says 157184 and the option is
# the toy's 64, so a check that read the report, or refused these configs
# itself, would refuse them before loading.
LOADER_REFUSALS = {
    "vocab-missing": (u2_config(vocab_size=None), "validate_split_config", SPLIT_REFUSAL),
    "vocab-boolean": (u2_config(vocab_size=True), "validate_split_config", SPLIT_REFUSAL),
    "vocab-string": (u2_config(vocab_size="157184"), "validate_split_config", SPLIT_REFUSAL),
    "vocab-float": (u2_config(vocab_size=157184.0), "validate_split_config", SPLIT_REFUSAL),
    "array-root": (b"[" + u2_config() + b"]", "json_object", "expected JSON object"),
    "truncated": (u2_config()[:-1], "json_object", "malformed JSON input"),
    # A lenient parser would keep the last value, 157184.
    "duplicate-vocab": (
        b'{"vocab_size": 64, ' + u2_config()[1:],
        "json_object",
        "duplicate JSON key: vocab_size",
    ),
}


@pytest.mark.parametrize("case", tuple(LOADER_REFUSALS))
def test_a_config_the_strict_loader_refuses_is_not_refused_early(case, tmp_path, monkeypatch):
    config, step, message = LOADER_REFUSALS[case]
    sha = verified_config(tmp_path, config)
    stages = StrictLoadStages(monkeypatch, real=("checkpoint",))
    stages.report = complete_report(157184)
    load = "u2_native checkpoint load failed: "
    with pytest.raises(U2AssetError, match=f"^{re.escape(load + message)}$") as info:
        u2_adapter._load_assets(manifest_options(tmp_path, asset_manifest_sha256=sha), CPU)
    assert type(info.value.__cause__) is u2_checkpoint.CheckpointError
    assert stages.names()[-1] == "load_checkpoint"
    assert stages.names().count("load_checkpoint") == 1 and stages.refused_by == step


@pytest.mark.parametrize("case", ("int-digits", "nesting"))
def test_a_config_past_the_parser_limits_is_not_refused_early(case, tmp_path, monkeypatch):
    # json_object lets these escape as they are: a plain ValueError past the
    # int-digit limit and a RecursionError past the nesting limit.
    config = b'{"vocab_size": ' + b"1" * 5000 + b"}" if case == "int-digits" else DEEP_JSON
    with pytest.raises((ValueError, RecursionError)) as parser:  # the stdlib parser's refusal
        json.loads(config)
    sha = verified_config(tmp_path, config)
    stages = StrictLoadStages(monkeypatch, real=("checkpoint",))
    stages.report = complete_report(157184)
    with pytest.raises(parser.type) as info:
        u2_adapter._load_assets(manifest_options(tmp_path, asset_manifest_sha256=sha), CPU)
    if case == "int-digits":
        assert type(info.value) is U2AssetError and type(info.value.__cause__) is ValueError
        assert str(info.value) == "u2_native checkpoint load failed: " + str(parser.value)
    else:  # a RuntimeError, so the stage passes it through unrenamed
        assert type(info.value) is RecursionError
    assert stages.names().count("load_checkpoint") == 1 and stages.refused_by == "json_object"


# The verified config.json changed (same size, other bytes) or removed after
# verification, with v1's refusal of the verified read.
READ_FAILURES = {
    "changed": (lambda path: path.write_bytes(b'{"vocab_size": 65}\n'), "artifact changed"),
    "removed": (lambda path: path.unlink(), "required regular artifact missing"),
}


class ChangedAfterVerification(LoaderStages):
    """``LoaderStages`` that applies ``change`` to ``config.json`` after checkpoint verification."""

    change = None

    def verify_manifest(self, root, manifest, *, expected_sha256, kind, variant_prefix=None):
        files = super().verify_manifest(
            root,
            manifest,
            expected_sha256=expected_sha256,
            kind=kind,
            variant_prefix=variant_prefix,
        )
        if kind == "checkpoint":
            self.change(Path(root) / "config.json")
        return files


@pytest.mark.parametrize("case", tuple(READ_FAILURES))
def test_a_config_read_failure_is_refused_in_asset_verification_before_loading(
    case, tmp_path, monkeypatch
):
    change, reason = READ_FAILURES[case]
    sha = verified_config(tmp_path, TOY_CONFIG)
    stages = ChangedAfterVerification(monkeypatch, real=("checkpoint",))
    stages.change = change
    message = f"{ASSET_STAGE}{reason}: config.json"
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$") as info:
        u2_adapter._load_assets(manifest_options(tmp_path, asset_manifest_sha256=sha), CPU)
    assert type(info.value.__cause__) is u2_checkpoint.CheckpointError
    assert stages.names() == [
        "verify_manifest:source",
        "require_import_runtime",
        "verify_manifest:checkpoint",
    ]


# The backend: identity checks, identity record, module shell and codec.

MISMATCH = "u2_native options differ from the loaded model's identity: option "
INIT_MISMATCHES = {
    "vocab": ({"vocab_size": 65}, MISMATCH + "'vocab_size' is 65, the model has 64"),
    "mask": ({"mask_token_id": 49}, MISMATCH + "'mask_token_id' is 49, the model has 50"),
    "boa": ({"boa_token_id": 49}, MISMATCH + "'boa_token_id' is 49, the model has 51"),
    "eoa": ({"eoa_token_id": 49}, MISMATCH + "'eoa_token_id' is 49, the model has 52"),
    "u2-defaults": (
        {
            "vocab_size": 157184,
            "mask_token_id": 156895,
            "boa_token_id": 157165,
            "eoa_token_id": 157166,
        },
        MISMATCH + "'vocab_size' is 157184, the model has 64",
    ),
    "tokenizer": (
        {"tokenizer_digest": OTHER_DIGEST},
        f"u2_native tokenizer identity mismatch: the model has {DIGEST}, option "
        f"'tokenizer_digest' pins {OTHER_DIGEST}",
    ),
}


@pytest.mark.parametrize("case", tuple(INIT_MISMATCHES))
def test_options_that_contradict_the_loaded_model_are_refused(case, monkeypatch):
    changes, message = INIT_MISMATCHES[case]
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        toy_backend(monkeypatch, options=toy_options(**changes))


def test_contract_and_profile_mismatches_are_refused(monkeypatch):
    contract = dataclasses.replace(CONTRACT, tokenizer_digest=OTHER_DIGEST)
    message = (
        "u2_native token contract check failed: batch token contract differs from the bound model"
    )
    with pytest.raises(U2AssetError, match=f"^{re.escape(message)}$"):
        toy_backend(monkeypatch, contract=contract)
    # The strict split profile refuses the synthetic toy: no silent profile switch.
    with pytest.raises(U2AssetError, match="^u2_native native binding failed: "):
        toy_backend(monkeypatch, profile="u2_split_v1")
    # An unpinned tokenizer identity is taken from the model.
    toy = toy_backend(monkeypatch, options=toy_options(tokenizer_digest=None))
    assert toy.backend.identity.tokenizer_digest == DIGEST


def test_identity_capabilities_and_binding_record_the_v1_model(monkeypatch):
    toy = toy_backend(monkeypatch, preset="fixture-preset")
    backend = toy.backend
    assert isinstance(backend, LanguageBackend)
    assert backend.identity == BackendIdentity(
        backend="u2_native",
        preset="fixture-preset",
        model_id=MODEL_ID,
        revision=REVISION,
        tokenizer_digest=DIGEST,
        implementation_digest=V1_DIGEST,
        vocab_size=64,
        hidden_size=2048,
        mask_token_id=50,
        eos_token_ids=(52,),
    )
    names = frozenset({"masked_diffusion_loss", "block_diffusion_generate", "clean_context_states"})
    assert backend.capabilities.names == describe_backend("u2_native").capabilities == names
    assert backend.input_width == 2048
    binding = backend.binding
    assert binding is backend._forward.binding
    assert (binding["implementation_digest"], binding["profile"]) == (V1_DIGEST, "synthetic")
    assert (binding["runtime_id"], binding["tokenizer_digest"]) == (RUNTIME_ID, DIGEST)
    assert binding["trainable_frozen_parameters"] == "0"


def test_the_global_registry_resolves_the_activated_u2_native():
    # The positive u2_native checks the v1 registry tests carried while it was planned.
    descriptor = describe_backend("u2_native")
    assert (descriptor.name, descriptor.status) == ("u2_native", "existing")
    assert resolve_backend(backend="u2_native") == descriptor


def test_the_factory_builds_the_backend_end_to_end(monkeypatch):
    recorder = LoadRecorder(
        u2_adapter._Loaded(fake_bind(build_toy()), CONTRACT, "synthetic", MODEL_ID, REVISION)
    )
    monkeypatch.setattr(u2_adapter, "_load_assets", recorder)
    built = create_language_backend(
        "u2_native", TOY_FIELDS, preset="fixture-preset", device=torch.device("cpu")
    )
    assert type(built) is u2_adapter.U2Backend and built.identity.preset == "fixture-preset"
    assert recorder.calls == [(toy_options(), CPU)]
    message = "u2_native requires an explicit device (cpu, cuda:<index> or xpu:<index>)"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        create_language_backend("u2_native", TOY_FIELDS, preset="fixture-preset")
    assert len(recorder.calls) == 1


def test_the_module_shell_owns_the_frozen_model_and_refuses_moves_and_casts(monkeypatch):
    toy = toy_backend(monkeypatch)
    module, model = toy.backend.module, toy.bound.model
    assert module.model is model
    assert [id(p) for p in module.parameters()] == [id(p) for p in model.parameters()]
    assert not any(p.requires_grad for p in module.parameters())
    assert module.train() is module and module.training
    assert not any(m.training for m in model.modules())
    assert module.eval() is module and not module.training
    with pytest.raises(ValueError, match="^training mode is expected to be boolean$"):
        module.train(1)
    frozen = "^u2_native weights are frozen; the v1 binding has no trainable weight$"
    with pytest.raises(ValueError, match=frozen):
        module.requires_grad_()
    assert module.requires_grad_(False) is module
    assert module.to("cpu") is module and module.to(CPU) is module and module.cpu() is module
    held = ", ".join(
        sorted({f"{t.dtype} on {t.device}" for t in (*model.parameters(), *model.buffers())})
    )
    assert held == "torch.float32 on cpu, torch.float64 on cpu"  # v1 keeps FP32 buffers
    refusal = (
        f"u2_native weights are fixed where they loaded ({held}); moves and casts are rejected. "
        "Pass backend_device to place them, and leave the backend module out of model-wide "
        "casts"
    )
    for move in (
        lambda: module.to(torch.float32),
        lambda: module.to(torch.float64),
        lambda: module.double(),
        lambda: module.half(),
        lambda: module.bfloat16(),
        lambda: module.to("meta"),
    ):
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
            move()
    message = (
        "the u2_native module is not callable; use the backend's compile, training_terms, "
        "generate and encode_context"
    )
    with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
        module(torch.zeros(1))
    toy.backend._forward.verify_frozen(full=True)


def test_embed_tokens_uses_the_frozen_word_embeddings(monkeypatch):
    toy = toy_backend(monkeypatch)
    ids = torch.tensor([[1, 53, 63], [0, 50, 2]])
    with torch.no_grad():
        expected = toy.oracle.model.word_embeddings(ids)
    actual = toy.backend.embed_tokens(ids)
    assert torch.equal(actual, expected) and actual.dtype == torch.float64
    assert not actual.requires_grad
    assert toy.backend.embed_tokens(torch.zeros(0, dtype=torch.long)).shape == (0, 2048)
    for bad in (torch.tensor([1.0]), torch.tensor([1], dtype=torch.int32), [1]):
        with pytest.raises(ValueError, match="^token_ids must be a long tensor$"):
            toy.backend.embed_tokens(bad)
    for bad in ([64], [-1], [[0, 70]]):
        with pytest.raises(ValueError, match=re.escape("token_ids must lie in [0, 64)")):
            toy.backend.embed_tokens(torch.tensor(bad))


ENCODE_CALL = {
    "truncation": False,
    "max_length": 4096,
    "padding": False,
    "add_special_tokens": False,
}


def reference_codec(system, user):
    tokenizer = FakeTokenizer()
    codec = engtest.u2_caption_codec(
        tokenizer,
        prompt_vocab_size=PROMPT_VOCAB,
        special_ids=sorted(SPECIAL_IDS),
        system_prompt=system,
        user_prompt=user,
    )
    return codec, tokenizer


def test_the_codec_matches_the_v1_engtest_codec_call_for_call(monkeypatch):
    tokenizer = FakeTokenizer()
    codec = toy_backend(monkeypatch, tokenizer=tokenizer).backend._codec
    for system, user, answer in (("3 4", "5 6", "7 8 9"), ("", "1", "2"), ("", "10", "56 57 59")):
        reference, reference_tokenizer = reference_codec(system, user)
        assert codec.render(system, user) == reference.prompt_ids == rendered(system, user)
        assert tokenizer.renders[-1] == reference_tokenizer.renders[-1] == (system, user)
        checks = tokenizer.checks[0]
        assert codec.encode_answer(answer) == reference.encode(answer) == words(answer)
        expected_call = (answer, ENCODE_CALL)
        assert tokenizer.tokenizer.encodes[-1] == reference_tokenizer.tokenizer.encodes[-1]
        assert tokenizer.tokenizer.encodes[-1] == expected_call
        assert tokenizer.checks[0] == checks + 1 == reference_tokenizer.checks[0] + checks
    # Accepted results are cached: neither the renderer nor the tokenizer runs again.
    renders, encodes, checks = (
        len(tokenizer.renders),
        len(tokenizer.tokenizer.encodes),
        tokenizer.checks[0],
    )
    assert codec.render("3 4", "5 6") == rendered("3 4", "5 6")
    assert codec.encode_answer("7 8 9") == (7, 8, 9)
    assert (len(tokenizer.renders), len(tokenizer.tokenizer.encodes)) == (renders, encodes)
    assert tokenizer.checks[0] == checks
    # The empty answer is v1's EOA-only target; the engtest refuses blank captions.
    assert codec.encode_answer("") == ()
    assert len(tokenizer.tokenizer.encodes) == encodes


DOMAIN = (
    "the target answer's tokens fall outside the plain-text prompt domain",
    "caption tokens fall outside the plain-text prompt domain",
)
MARKER = (
    "the target answer contains a reserved U2 marker",
    "caption contains a reserved U2 marker",
)
CODEC_REFUSALS = {
    "mask-marker": ("1 <|mask|> 2", *MARKER, False),
    "role-marker": ("1 <user>", *MARKER, False),
    "think-marker": ("</think> 3", *MARKER, False),
    "mask-id": ("1 50", *DOMAIN, True),
    "pad-id": ("53", *DOMAIN, True),
    "think-id": ("55 1", *DOMAIN, True),
    "prompt-vocab": ("60", *DOMAIN, True),
    "negative": ("-1", *DOMAIN, True),
    "blank": (
        "   ",
        "the target answer encodes to no tokens",
        "caption must be a nonempty string",
        True,
    ),
    "not-text": (
        7,
        "the target answer must be a string",
        "caption must be a nonempty string",
        False,
    ),
}


@pytest.mark.parametrize("case", tuple(CODEC_REFUSALS))
def test_the_codec_refuses_what_the_engtest_refuses(case, monkeypatch):
    answer, message, engtest_message, encoded = CODEC_REFUSALS[case]
    tokenizer = FakeTokenizer()
    codec = toy_backend(monkeypatch, tokenizer=tokenizer).backend._codec
    reference, _ = reference_codec("", "1")
    with pytest.raises(engtest.EngtestRefused, match=f"^{re.escape(engtest_message)}$"):
        reference.encode(answer)
    for attempt in (1, 2):  # refusals are not cached
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            codec.encode_answer(answer)
        assert len(tokenizer.tokenizer.encodes) == (attempt if encoded else 0)


def test_the_codec_decodes_without_special_tokens_and_checks_the_renderer(monkeypatch):
    tokenizer = FakeTokenizer()
    codec = toy_backend(monkeypatch, tokenizer=tokenizer).backend._codec
    checks = tokenizer.checks[0]  # binding checks during construction
    assert codec.decode((5, 50, 6, 52, 52)) == "5 6"
    assert tokenizer.tokenizer.decodes == [([5, 50, 6, 52, 52], {"skip_special_tokens": True})]
    assert tokenizer.checks[0] == checks + 1
    tokenizer.tokenizer.decode = lambda ids, **kwargs: None
    with pytest.raises(ValueError, match="^the bound tokenizer decoded a non-string$"):
        codec.decode((5,))
    other = FakeTokenizer(digest=OTHER_DIGEST)
    codec = toy_backend(monkeypatch, tokenizer=other).backend._codec
    with pytest.raises(
        ValueError, match="^the bound renderer's tokenizer digest differs from the model's$"
    ):
        codec.render("", "1")


# Training: the adapter against the v1 engtest objective, with fixed seeds.

CASES = {
    "one-block": (None, "5 6", "7 8"),
    "tail-of-two": ("3 4", "5 6 7", "8 9 10"),
    "tail-of-one": ("3", "5", "8 9 10 11"),
    "eoa-only": (None, "9", ""),
    "long-answer": ("1 2", "3", "4 5 6 7 8 9"),
    "longer-answer": (None, "2 3", "4 5 6 7 8 9 10 11 12 13"),
}
# FP64 terms are reduced in FP64; FP32 and BF16 logits are reduced in FP32.
LOSS_TOL = {
    torch.float64: {"rtol": 1e-12, "atol": 1e-15},
    torch.float32: {"rtol": 1e-5, "atol": 1e-6},
    torch.bfloat16: {"rtol": 1e-5, "atol": 1e-6},
}
GRAD_TOL = {
    torch.float64: {"rtol": 1e-12, "atol": 1e-15},
    torch.float32: {"rtol": 1e-5, "atol": 1e-6},
}


def v1_forward(toy):
    """A separate v1 forward over a second bound copy of the toy."""
    return U2NativeForward(fake_bind(copy.deepcopy(toy.oracle)), SYNTHETIC)


def hand_sums(out, dtype):
    """N and C written out: weighted same-position CE over the masked noisy rows."""
    keep = out.labels != IGNORE_INDEX
    ce_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    logp = torch.log_softmax(out.logits.detach()[keep].to(ce_dtype), dim=-1)
    weights = out.weights[keep].to(ce_dtype)
    return -(logp.gather(1, out.labels[keep][:, None])[:, 0] * weights).sum(), weights.sum()


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("case", tuple(CASES))
def test_training_terms_equal_the_v1_engtest_objective(case, dtype, monkeypatch):
    system, user, answer = CASES[case]
    toy = toy_backend(monkeypatch, dtype)
    batch = toy.backend.compile(
        [example("e0", system, user, answer)], mode="train", rng=generator(5)
    )
    (seed,) = compile_seeds(5, 1)
    codec = v1_codec(system, user)
    expected = v1_pack(codec.prompt_ids, v1_answer(codec, answer), sample_id=0, seed=seed)
    (pack,) = batch.payload.packs
    assert batch.payload.seeds == (seed,) and same_pack(pack, expected)
    check_v1_layout(pack, rendered(system, user), words(answer), 3)
    assert (batch.backend, batch.mode, batch.example_ids) == ("u2_native", "train", ("e0",))
    assert batch.target_tokens == int((expected.labels != IGNORE_INDEX).sum()) > 0
    sums = SumsRecorder(monkeypatch)
    (term,) = toy.backend.training_terms(batch, rng=generator(6))
    ((logits, labels, weights, result),) = sums.calls
    # Bitwise: the module-form oracle and a separate v1 forward on the v1 pack.
    assert torch.equal(logits.detach(), oracle_logits(toy.oracle, pack, dtype))
    out = v1_forward(toy).forward(expected, projector())
    assert torch.equal(logits.detach(), out.logits.detach())
    assert torch.equal(labels, out.labels) and torch.equal(weights, out.weights)
    assert term.name == GLOBAL and term.coefficient == 1.0
    assert torch.equal(term.loss_sum.detach(), result.numerator.detach())
    assert torch.equal(term.effective_weight, result.effective_weight)
    assert not term.effective_weight.requires_grad
    supervised = out.rows[out.labels != IGNORE_INDEX]
    assert torch.equal(term.rows, torch.stack((torch.zeros_like(supervised), supervised), dim=1))
    assert term.rows.shape[0] == batch.target_tokens
    hand_n, hand_c = hand_sums(out, dtype)
    torch.testing.assert_close(term.loss_sum.detach(), hand_n, **LOSS_TOL[dtype])
    assert float(term.effective_weight) == float(hand_c)  # sums of 1 and 1/tail
    reference = native_objective(out, policy=GLOBAL)
    loss = combine_terms([term])
    assert loss.dtype == reference.loss.dtype
    torch.testing.assert_close(loss.detach(), reference.loss.detach(), **LOSS_TOL[dtype])
    toy.backend._forward.verify_frozen(full=True)


def test_a_multi_example_batch_is_the_global_reduction_over_its_packs(monkeypatch):
    toy = toy_backend(monkeypatch)
    names = ("tail-of-two", "eoa-only", "longer-answer")
    examples = [example(f"e{i}", *CASES[name]) for i, name in enumerate(names)]
    batch = toy.backend.compile(examples, mode="eval", rng=generator(11))
    seeds = compile_seeds(11, len(names))
    assert batch.payload.seeds == tuple(seeds) and batch.mode == "eval"
    v1, head = v1_forward(toy), projector()
    sums, rows = [], []
    for index, name in enumerate(names):
        system, user, answer = CASES[name]
        codec = v1_codec(system, user)
        answer_ids = v1_answer(codec, answer)
        expected = v1_pack(codec.prompt_ids, answer_ids, sample_id=index, seed=seeds[index])
        assert same_pack(batch.payload.packs[index], expected)
        out = v1.forward(expected, head)
        sums.append(masked_categorical.masked_categorical_sums(out.logits, out.labels, out.weights))
        supervised = out.rows[out.labels != IGNORE_INDEX]
        rows.append(torch.stack((torch.full_like(supervised, index), supervised), dim=1))
    reference = masked_categorical.reduce_masked_categorical([sums], policy=GLOBAL)
    (term,) = toy.backend.training_terms(batch, rng=generator(0))
    assert torch.equal(term.rows, torch.cat(rows))
    assert batch.target_tokens == sum(s.supervised_tokens for s in sums) == term.rows.shape[0]
    assert float(term.effective_weight) == sum(float(s.effective_weight) for s in sums)
    numerator = sum(float(s.numerator.detach()) for s in sums)
    total = numerator / sum(float(s.effective_weight) for s in sums)
    torch.testing.assert_close(
        combine_terms([term]).detach(), reference.loss.detach(), rtol=1e-12, atol=1e-15
    )
    assert float(reference.loss.detach()) == pytest.approx(total, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("dtype", (torch.float64, torch.float32), ids=str)
def test_loss_gradients_reach_the_backbone_inputs_exactly_as_in_v1(dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    examples = [example("e0", *CASES["tail-of-two"]), example("e1", *CASES["long-answer"])]
    batch = toy.backend.compile(examples, mode="train", rng=generator(21))
    leaves = BackboneLeaves(monkeypatch)
    sums = SumsRecorder(monkeypatch, retain=True)
    terms = toy.backend.training_terms(batch, rng=generator(0))
    combine_terms(terms).backward()
    v1, head = v1_forward(toy), projector()
    outs = [v1.forward(pack, head) for pack in batch.payload.packs]
    v1_sums = [
        masked_categorical.masked_categorical_sums(o.logits, o.labels, o.weights) for o in outs
    ]
    masked_categorical.reduce_masked_categorical([v1_sums], policy=GLOBAL).loss.backward()
    assert len(leaves.leaves) == 4
    for mine, theirs in zip(leaves.leaves[:2], leaves.leaves[2:], strict=True):
        assert mine.grad is not None and bool(mine.grad.abs().max() > 0)
        torch.testing.assert_close(mine.grad, theirs.grad, **GRAD_TOL[dtype])
    # Hand oracle at the logits: (softmax - onehot) * weight / C on the masked rows.
    total = sum(float(call[3].effective_weight) for call in sums.calls)
    for logits, labels, weights, _ in sums.calls:
        keep = labels != IGNORE_INDEX
        probs = torch.softmax(logits.detach()[keep], dim=-1)
        onehot = F.one_hot(labels[keep], logits.shape[-1]).to(probs.dtype)
        expected = torch.zeros_like(logits)
        expected[keep] = (probs - onehot) * weights[keep][:, None].to(probs.dtype) / total
        tol = {"rtol": 1e-10, "atol": 1e-14} if dtype == torch.float64 else GRAD_TOL[dtype]
        torch.testing.assert_close(logits.grad, expected, **tol)
    # Every parameter stays frozen and gradient-free; no optimizer parameter is invented.
    assert all(p.grad is None and not p.requires_grad for p in toy.backend.module.parameters())
    assert [p for p in toy.backend.module.parameters() if p.requires_grad] == []
    toy.backend._forward.verify_frozen(full=True)


def test_no_grad_evaluation_matches_and_inference_mode_is_refused(monkeypatch):
    toy = toy_backend(monkeypatch)
    batch = toy.backend.compile(
        [example("e0", *CASES["tail-of-two"])], mode="eval", rng=generator(3)
    )
    (graph,) = toy.backend.training_terms(batch, rng=generator(0))
    with torch.no_grad():
        (detached,) = toy.backend.training_terms(batch, rng=generator(0))
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
    assert graph.loss_sum.requires_grad and not detached.loss_sum.requires_grad
    assert torch.equal(graph.loss_sum.detach(), detached.loss_sum)
    assert torch.equal(graph.effective_weight, detached.effective_weight)
    assert torch.equal(graph.rows, detached.rows)
    with torch.inference_mode():
        message = (
            "u2_native training_terms cannot run in inference mode; use torch.no_grad() for "
            "evaluation"
        )
        with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
            toy.backend.training_terms(batch, rng=generator(0))
        message = (
            "u2_native compile cannot run in inference mode (v1 prepares native batches outside "
            "it); use torch.no_grad() for evaluation"
        )
        with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
            toy.backend.compile([example("e0", *CASES["one-block"])], mode="eval", rng=generator(3))
    toy.backend._forward.verify_frozen(full=True)


def test_compile_draws_one_seed_per_example_from_the_caller_rng_only(monkeypatch):
    toy = toy_backend(monkeypatch)
    examples = [example("a", *CASES["longer-answer"]), example("b", *CASES["long-answer"])]
    rng, mirror = generator(7), generator(7)
    global_state = torch.random.get_rng_state()
    batch = toy.backend.compile(examples, mode="train", rng=rng)
    torch.randint(0, 2**63 - 1, (2,), generator=mirror, dtype=torch.int64)
    assert torch.equal(rng.get_state(), mirror.get_state())
    assert torch.equal(torch.random.get_rng_state(), global_state)
    assert batch.payload.seeds == tuple(compile_seeds(7, 2))
    # The seed fixes the corruption: the same draw gives the same pack.
    again = toy.backend.compile(examples, mode="train", rng=generator(7))
    assert all(map(same_pack, again.payload.packs, batch.payload.packs))
    other = toy.backend.compile(examples, mode="train", rng=generator(8))
    assert not same_pack(other.payload.packs[0], batch.payload.packs[0])
    # A refused compile draws nothing.
    state = rng.get_state()
    with pytest.raises(ValueError, match="outside the plain-text prompt domain"):
        toy.backend.compile([examples[0], example("c", None, "1", "2 50")], mode="train", rng=rng)
    assert torch.equal(rng.get_state(), state)


def turns(*pairs):
    return tuple(Turn(role, text, target=target) for role, text, target in pairs)


ROLES = "u2_native v1 renders one first turn: an optional system turn, one user turn and the final target answer; got roles "
COMPILE_REFUSALS = {
    "observations": (
        Example(
            "e",
            turns(("user", "1", False), ("assistant", "2", True)),
            (Observation(0, torch.zeros(2, 2048), "spectrum"),),
        ),
        "example 'e' carries observations; the u2_native v1 adapter is text-only and has no "
        "observation path (structured inputs arrive in M14)",
    ),
    "no-target": (
        Example("e", turns(("user", "1", False), ("assistant", "2", False))),
        "example 'e': u2_native v1 text-only denoising needs a final target answer turn",
    ),
    "two-users": (
        Example("e", turns(("user", "1", False), ("user", "2", False), ("assistant", "3", True))),
        f"example 'e': {ROLES}['user', 'user', 'assistant']",
    ),
    "no-user": (
        Example("e", turns(("system", "1", False), ("assistant", "2", True))),
        f"example 'e': {ROLES}['system', 'assistant']",
    ),
    "multi-turn": (
        Example(
            "e",
            turns(
                ("user", "1", False),
                ("assistant", "2", False),
                ("user", "3", False),
                ("assistant", "4", True),
            ),
        ),
        f"example 'e': {ROLES}['user', 'assistant', 'user', 'assistant']",
    ),
    "marker": (example("e", None, "1", "2 <think> 3"), "example 'e': " + MARKER[0]),
    "special-id": (example("e", None, "1", "2 52"), "example 'e': " + DOMAIN[0]),
    "outside-vocab": (example("e", None, "1", "61"), "example 'e': " + DOMAIN[0]),
    "blank": (example("e", None, "1", "  "), "example 'e': the target answer encodes to no tokens"),
    "too-long": (
        example("e", None, "1", " ".join(["7"] * 400)),
        "example 'e': expanded batch length 809 exceeds max_positions=768",
    ),
}


@pytest.mark.parametrize("case", tuple(COMPILE_REFUSALS))
def test_compile_refuses_what_v1_text_denoising_cannot_express(case, monkeypatch):
    item, message = COMPILE_REFUSALS[case]
    toy = toy_backend(monkeypatch)
    rng = generator(1)
    state = rng.get_state()
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.compile([example("ok", *CASES["one-block"]), item], mode="train", rng=rng)
    assert torch.equal(rng.get_state(), state) or case == "too-long"
    toy.backend._forward.verify_frozen(full=True)


def test_compile_and_training_terms_check_their_arguments(monkeypatch):
    toy = toy_backend(monkeypatch)
    good = [example("a", *CASES["one-block"])]
    with pytest.raises(TypeError, match="^rng must be a torch.Generator$"):
        toy.backend.compile(good, mode="train", rng=None)
    with pytest.raises(
        ValueError, match=re.escape("mode must be one of ['eval', 'train']; got 'test'")
    ):
        toy.backend.compile(good, mode="test", rng=generator(0))
    for bad in ([], (), good[0], [prompt("a", None, "1")], "a"):
        with pytest.raises(ValueError, match="^compile needs a nonempty sequence of Example$"):
            toy.backend.compile(bad, mode="train", rng=generator(0))
    with pytest.raises(ValueError, match="^example_ids must be distinct$"):
        toy.backend.compile(good * 2, mode="train", rng=generator(0))
    batch = toy.backend.compile(good, mode="train", rng=generator(0))
    with pytest.raises(TypeError, match="^rng must be a torch.Generator$"):
        toy.backend.training_terms(batch, rng=0)
    foreign = BackendBatch(
        "nemotron_diffusion", "train", ("a",), batch.payload, batch.target_tokens
    )
    short = BackendBatch("u2_native", "train", ("a", "b"), batch.payload, batch.target_tokens)
    for bad in (foreign, short, BackendBatch("u2_native", "train", ("a",), object(), 1), None):
        with pytest.raises(ValueError, match="^training_terms needs a u2_native batch$"):
            toy.backend.training_terms(bad, rng=generator(0))
    # A lowered context capacity is enforced on the compiled pack.
    small = toy_backend(monkeypatch, max_positions=16)
    message = "example 'e': the compiled pack has 20 positions; the bound context capacity is 16"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        small.backend.compile([example("e", *CASES["tail-of-two"])], mode="train", rng=generator(0))
    # A renderer bound to another tokenizer identity is refused.
    other = toy_backend(monkeypatch, tokenizer=FakeTokenizer(digest=OTHER_DIGEST))
    message = "example 'e': the bound renderer's tokenizer digest differs from the model's"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        other.backend.compile([example("e", *CASES["one-block"])], mode="train", rng=generator(0))


# Generation: the adapter against v1's U2NativeAdapter and the module oracle.

GEN_CASES = {
    "one-block": (None, "5 6", 3, {"block_size": 3, "steps_per_block": 3}),
    "block-tail": ("3", "5 6 7", 5, {"block_size": 3, "steps_per_block": 2}),
    "two-per-step": (None, "9 8 7", 4, {"block_size": 4, "steps_per_block": 2}),
    "budget": (None, "5", 8, {"block_size": 2, "steps_per_block": 2, "max_model_calls": 3}),
    "preset-defaults": ("1 2", "3 4", 5, {}),
}
TOY_SAMPLING = {"block_size": 3, "steps_per_block": 2, "max_model_calls": 16}


def v1_adapter(toy, *, max_positions=768):
    """v1's native adapter over a second bound copy of the toy, text-only."""
    bound = fake_bind(copy.deepcopy(toy.oracle), max_positions=max_positions)
    return U2NativeAdapter(bound, projector(), SYNTHETIC, feature_identity=FEATURES)


def v1_request(index, system, user, max_new_tokens, native):
    """The TextRequest v1 would serve: rendered prompt, preset defaults, seed 0."""
    return TextRequest(
        request_id=f"prompt-{index}",
        prompt_ids=rendered(system, user),
        tokenizer_digest=DIGEST,
        max_new_tokens=max_new_tokens,
        seed=0,
        **{**TOY_SAMPLING, **native},
    )


def module_oracle_result(adapter, oracle, request):
    """The same request through U2ReferenceAdapter over the unbound FP64 module."""
    runtime = OracleRuntime(adapter.identity, oracle, torch.zeros((0, 2048), dtype=torch.float64))
    return U2ReferenceAdapter(runtime).generate(request)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("case", tuple(GEN_CASES))
def test_generation_equals_the_v1_native_adapter(case, dtype, monkeypatch):
    system, user, max_new, native = GEN_CASES[case]
    toy = toy_backend(monkeypatch, dtype)
    steps = Steps(monkeypatch, toy.backend)
    rng, global_state = generator(4), torch.random.get_rng_state()
    state = rng.get_state()
    options = GenerationOptions(max_new, native)
    (completion,) = toy.backend.generate([prompt("p", system, user)], options, rng=rng)
    # Greedy decoding draws from no generator.
    assert torch.equal(rng.get_state(), state)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    request = v1_request(0, system, user, max_new, native)
    adapter = v1_adapter(toy)
    v1_steps = Steps(monkeypatch, adapter)
    result = adapter.generate(NativeRequestV1(request))
    if dtype == torch.float64:
        assert result == module_oracle_result(adapter, toy.oracle, request)
    assert_completion_matches(completion, result, "p")
    assert steps.calls == v1_steps.calls == result.usage.observed_model_calls > 0
    assert toy.bound.tokenizer.renders[-1] == (system or "", user)
    assert toy.bound.tokenizer.tokenizer.decodes[-1] == (
        list(result.output_ids),
        {"skip_special_tokens": True},
    )
    if case == "budget":
        assert completion.stop_reason == "budget" and steps.calls == 3
    else:
        assert completion.stop_reason in ("length", "eoa") and result.error_code is None
    toy.backend._forward.verify_frozen(full=True)


class BoostedSteps:
    """A native step that lifts EOA on the current block's second row."""

    def __init__(self, monkeypatch, owner):
        self._forward = owner._forward
        self.calls = 0
        monkeypatch.setattr(owner._forward, "_step", self)

    def __call__(self, projected, inputs):
        self.calls += 1
        logits = U2NativeForward._step(self._forward, projected, inputs).clone()
        logits[1, EOA] = logits.max() + 8
        return logits


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_an_eoa_stops_generation_after_its_block_as_in_v1(dtype, monkeypatch):
    toy = toy_backend(monkeypatch, dtype)
    steps = BoostedSteps(monkeypatch, toy.backend)
    options = GenerationOptions(8, {"block_size": 3, "steps_per_block": 3})
    (completion,) = toy.backend.generate([prompt("p", None, "5 6")], options, rng=generator(0))
    adapter = v1_adapter(toy)
    v1_steps = BoostedSteps(monkeypatch, adapter)
    result = adapter.generate(NativeRequestV1(v1_request(0, None, "5 6", 8, options.native)))
    assert_completion_matches(completion, result, "p")
    # The first block ends in EOA after one answer token; only that token is kept.
    assert completion.stop_reason == "eoa" and result.eoa_observed
    assert len(completion.token_ids) == 1 and EOA not in completion.token_ids
    assert result.committed_block_ends == (1,)
    assert steps.calls == v1_steps.calls == 3


def test_a_failed_model_call_becomes_the_v1_error_completion(monkeypatch):
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend, fail=3)
    options = GenerationOptions(5, {"block_size": 3, "steps_per_block": 2})
    request = v1_request(0, None, "5 6", 5, options.native)
    (failed,) = toy.backend.generate([prompt("p", None, "5 6")], options, rng=generator(0))
    adapter = v1_adapter(toy)
    Steps(monkeypatch, adapter, fail=3)
    result = adapter.generate(NativeRequestV1(request))
    assert result.finish_reason == "error" and result.error_code == "model_call_failed"
    assert_completion_matches(
        failed, result, "p", error="RuntimeError: synthetic native step failure"
    )
    # Only the block committed before the failure is kept, as in v1.
    clean = module_oracle_result(adapter, toy.oracle, request)
    assert failed.token_ids == clean.output_ids[: clean.committed_block_ends[0]]
    assert steps.calls == 3 and failed.diagnostics["usage_complete"] is False
    toy.backend._forward.verify_frozen(full=True)
    # The next call decodes normally: no state outlives a call.
    (again,) = toy.backend.generate([prompt("p", None, "5 6")], options, rng=generator(0))
    assert_completion_matches(again, clean, "p")


def test_prompts_outside_the_sampler_domain_are_v1_error_receipts(monkeypatch):
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    adapter = v1_adapter(toy)
    options = GenerationOptions(3)
    cases = (
        ("5 51", "ValueError: prompt must precede BOA and contain no answer or mask IDs"),
        ("5 50", "ValueError: prompt must precede BOA and contain no answer or mask IDs"),
        ("5 60", "ValueError: request does not match the bound tokenizer"),
    )
    prompts = [prompt(f"p{i}", None, user) for i, (user, _) in enumerate(cases)]
    completions = toy.backend.generate(prompts, options, rng=generator(0))
    for index, ((user, error), completion) in enumerate(zip(cases, completions, strict=True)):
        result = adapter.generate(NativeRequestV1(v1_request(index, None, user, 3, {})))
        assert result.finish_reason == "error" and result.error_code == "runtime_error"
        assert_completion_matches(completion, result, f"p{index}", error=error)
    assert steps.calls == 0


def test_each_call_keeps_its_own_request_ledger(monkeypatch):
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    texts = ((None, "5 6"), (None, "5 6"), ("1", "7"))
    prompts = [prompt(name, *text) for name, text in zip("abc", texts, strict=True)]
    options = GenerationOptions(4, {"block_size": 2, "steps_per_block": 2})
    first = toy.backend.generate(prompts, options, rng=generator(0))
    calls = steps.calls
    # Identical prompts and repeated calls decode again; nothing is replayed.
    again = toy.backend.generate(prompts, options, rng=generator(1))
    assert again == first and steps.calls == 2 * calls
    assert [c.request_id for c in first] == ["a", "b", "c"]
    adapter = v1_adapter(toy)
    for index, (text, completion) in enumerate(zip(texts, first, strict=True)):
        result = adapter.generate(NativeRequestV1(v1_request(index, *text, 4, options.native)))
        assert_completion_matches(completion, result, "abc"[index])
    assert first[0].token_ids == first[1].token_ids


GEN_REFUSALS = {
    "budget": (GenerationOptions(9), "max_new_tokens 9 exceeds the backend budget 8"),
    "zero": (
        GenerationOptions(0),
        "u2_native max_new_tokens must be at least 1 (a v1 request always decodes)",
    ),
    "sampler": (
        GenerationOptions(4, {"top_k": 3, "temperature": 0.7}),
        f"{SAMPLER}['temperature', 'top_k']",
    ),
    "unknown": (
        GenerationOptions(4, {"beams": 2, "block_size": 2}),
        "unknown u2_native generation option(s): ['beams']; known options: ['block_size', "
        "'steps_per_block', 'max_model_calls']",
    ),
    "zero-block": (
        GenerationOptions(4, {"block_size": 0}),
        "u2_native generation option 'block_size' must be an integer in [1, 128]; got 0",
    ),
    "wide-block": (
        GenerationOptions(4, {"block_size": 129}),
        "u2_native generation option 'block_size' must be an integer in [1, 128]; got 129",
    ),
    "bool-steps": (
        GenerationOptions(4, {"steps_per_block": True}),
        "u2_native generation option 'steps_per_block' must be an integer in [1, 128]; got True",
    ),
    "float-calls": (
        GenerationOptions(4, {"max_model_calls": 2.0}),
        "u2_native generation option 'max_model_calls' must be an integer in [1, 128]; got 2.0",
    ),
    "call-budget": (
        GenerationOptions(4, {"max_model_calls": 17}),
        "max_model_calls 17 exceeds the backend budget 16",
    ),
}


@pytest.mark.parametrize("case", tuple(GEN_REFUSALS))
def test_generation_options_are_refused_before_any_model_call(case, monkeypatch):
    options, message = GEN_REFUSALS[case]
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.generate([prompt("p", None, "5")], options, rng=generator(0))
    assert steps.calls == 0 and toy.bound.tokenizer.renders == []


PROMPT_REFUSALS = {
    "observations": (
        prompt("q", None, "5", (Observation(0, torch.zeros(1, 2048), "spectrum"),)),
        "prompt 'q' carries observations; the u2_native v1 adapter is text-only and has no "
        "observation path (structured inputs arrive in M14)",
    ),
    "multi-turn": (
        Prompt("q", (Turn("user", "1"), Turn("assistant", "2"), Turn("user", "3"))),
        "prompt 'q': u2_native v1 renders one first turn: an optional system turn, one user "
        "turn; got roles ['user', 'assistant', 'user']",
    ),
    "system-only": (
        Prompt("q", (Turn("system", "1"),)),
        "prompt 'q': u2_native v1 renders one first turn: an optional system turn, one user "
        "turn; got roles ['system']",
    ),
    "outside-vocab": (
        prompt("q", None, "5 64"),
        "prompt 'q': the rendered prompt has IDs outside the vocabulary",
    ),
}


@pytest.mark.parametrize("case", tuple(PROMPT_REFUSALS))
def test_prompts_v1_cannot_serve_are_refused_before_any_model_call(case, monkeypatch):
    bad, message = PROMPT_REFUSALS[case]
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        toy.backend.generate([prompt("p", None, "5"), bad], GenerationOptions(4), rng=generator(0))
    assert steps.calls == 0


def test_generation_checks_its_arguments_and_the_context_capacity(monkeypatch):
    toy = toy_backend(monkeypatch)
    steps = Steps(monkeypatch, toy.backend)
    good = [prompt("p", None, "5")]
    with pytest.raises(TypeError, match="^rng must be a torch.Generator$"):
        toy.backend.generate(good, GenerationOptions(4), rng=None)
    with pytest.raises(TypeError, match="^options must be GenerationOptions$"):
        toy.backend.generate(good, {"max_new_tokens": 4}, rng=generator(0))
    for bad in ([], (), good[0], [example("p", None, "5", "6")], "p"):
        with pytest.raises(ValueError, match="^generation needs a nonempty sequence of Prompt$"):
            toy.backend.generate(bad, GenerationOptions(4), rng=generator(0))
    with pytest.raises(ValueError, match="^prompt request_ids must be distinct$"):
        toy.backend.generate(good * 2, GenerationOptions(4), rng=generator(0))
    other = toy_backend(monkeypatch, tokenizer=FakeTokenizer(digest=OTHER_DIGEST))
    Steps(monkeypatch, other.backend)
    message = "prompt 'p': the bound renderer's tokenizer digest differs from the model's"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        other.backend.generate(good, GenerationOptions(4), rng=generator(0))
    assert steps.calls == 0
    # 11 prompt IDs + BOA + max_new_tokens must fit the 16-position capacity.
    small = toy_backend(monkeypatch, max_positions=16)
    small_steps = Steps(monkeypatch, small.backend)
    long = [prompt("p", None, "5 6 7 8 9 10 11 12")]
    message = (
        "prompt 'p': requested sequence of 20 positions exceeds the admitted context capacity of 16"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        small.backend.generate(long, GenerationOptions(8), rng=generator(0))
    assert small_steps.calls == 0
    (fits,) = small.backend.generate(long, GenerationOptions(4), rng=generator(0))
    adapter = v1_adapter(small, max_positions=16)
    request = v1_request(0, None, "5 6 7 8 9 10 11 12", 4, {})
    assert_completion_matches(fits, adapter.generate(NativeRequestV1(request)), "p")


def test_the_backend_has_no_cancellation_and_no_shared_generation_state(monkeypatch):
    toy = toy_backend(monkeypatch)
    # One caller at a time by contract: no cancel entry point and no lock to hold.
    assert not hasattr(toy.backend, "cancel")
    assert not any(
        isinstance(value, type(u2_native.threading.Lock())) for value in vars(toy.backend).values()
    )
    assert isinstance(toy.backend, LanguageBackend)


REAL_ASSETS = (*(ASSET_ENV[name] for name in ASSET_OPTIONS), "PRISM_U2_TEST_DEVICE")


@pytest.mark.skipif(
    not all(os.environ.get(name) for name in REAL_ASSETS),
    reason="BLOCKED: real U2 assets are not configured (set the PRISM_U2_* asset variables "
    "and PRISM_U2_TEST_DEVICE on a host that holds them)",
)
def test_real_assets_build_the_backend_and_decode():
    fields = {name: os.environ[ASSET_ENV[name]] for name in ASSET_OPTIONS}
    pin = os.environ.get(ASSET_ENV["tokenizer_digest"])
    options = parse_backend_options("u2_native", {**fields, "tokenizer_digest": pin})
    device = torch.device(os.environ["PRISM_U2_TEST_DEVICE"])
    backend = create_backend(options, preset="u2_native", device=device)
    assert backend.identity.implementation_digest == V1_DIGEST
    assert backend.identity.vocab_size == 157184 and backend.input_width == 2048
    batch = backend.compile(
        [example("e", None, "Name a color.", "Blue.")], mode="eval", rng=generator(0)
    )
    with torch.no_grad():
        (term,) = backend.training_terms(batch, rng=generator(0))
    assert bool(torch.isfinite(term.loss_sum)) and float(term.effective_weight) > 0
    options = GenerationOptions(4, {"block_size": 4, "steps_per_block": 4})
    (completion,) = backend.generate(
        [prompt("p", None, "Name a color.")], options, rng=generator(0)
    )
    assert completion.stop_reason in ("eoa", "length") and completion.diagnostics["error"] is None
