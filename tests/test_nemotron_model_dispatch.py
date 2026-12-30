"""``UnifiedTransformer`` running ``nemotron_diffusion`` end to end on a tiny model.

The model is built the way training builds it: the ``nemotron_diffusion_14b``
Hydra preset, ``src.train.build_model_config`` and the factory dispatch in
``UnifiedTransformer``. Only the assets are swapped. The 14B weights and the
pinned tokenizer are never staged on test machines and are never downloaded,
so the adapter's ``create_backend`` is replaced by a stand-in that wraps a
seeded tiny released-class model and the offline fixture tokenizer with the
adapter's test-only hook, which runs the same version, code and configuration
checks. Everything after that is the merged path: ``forward`` under both
training policies (loss, gradients and ``last_loss_components``),
``_output_condition`` and the structured route (clean context states), and
``generate``.

Expected values never come from the code under test. A separately built tiny
model with the same weights is the native oracle, the corruption is re-derived
from the documented keyed per-answer rule (``tests/nemotron_corruption_oracle.py``),
the block sampler and the joint objective
run on hand-built rows (each is checked against the released reference by its
own tests), and expected IDs come from the fixture tables. The tests need the
released code under transformers 5; elsewhere they skip with a ``BLOCKED:``
reason, or fail when ``PRISM_REQUIRE_NEMOTRON_NATIVE=1``.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import Mock

import pytest
import src.model as model_module
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from src.backends import nemotron_adapter, nemotron_code
from src.backends.execution import Example, Observation, Prompt, Turn
from src.backends.nemotron_options import NemotronOptions, SamplingOptions
from src.decoders.base import OutputDecoder
from tests import nemotron_corruption_oracle as keyed
from tests.nemotron_text_fixture import (
    CHARACTERS,
    FIRST_CHARACTER_ID,
    PLAIN_TOKENS,
    PRESET,
    SPECIAL_TOKENS,
    embed_rows,
    expected_ids,
    fixture_codec,
    pristine_model,
    set_attention_flags,
)
from tests.nemotron_tiny import code_dir_or_skip, released_code_or_skip, tiny_model

pytestmark = pytest.mark.unit

CONF = Path(__file__).resolve().parents[1] / "src" / "conf"
TOL = {"rtol": 1e-5, "atol": 1e-6}
HIDDEN = 64
MASK = 100
EOS = 11
UNSCORED = -100
BLOCK = 4
BUDGET = 8
ROWS = 64
TEST_MODEL_ID = f"{nemotron_code.NEMOTRON_REPO_ID}:test-model"
# FP32 on CPU, and sampler limits small enough for the tiny model.
TINY_OVERRIDES = (
    "model.backend_options.precision=float32",
    f"model.backend_options.sampling.block_length={BLOCK}",
    f"model.backend_options.max_new_tokens={BUDGET}",
    f"model.backend_options.max_sequence_rows={ROWS}",
)
SYSTEM_PROMPT_PIECES = [
    expected_ids("<s>", "<|im_start|>", "system\n", "be brief", "<|im_end|>", "\n")
    + expected_ids("<|im_start|>", "user\n", "go", "<|im_end|>", "\n")
    + expected_ids("<|im_start|>", "assistant\n")
]


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")


@pytest.fixture
def ar_guards(monkeypatch):
    """Fail if any AR-only construction, tokenizer or HF load runs.

    Cross entropy is not guarded, unlike in the dispatch tests: the backend's
    own objectives use it.
    """
    import transformers

    guards = {}

    def guard(owner, attribute, label):
        mock = Mock(side_effect=AssertionError(f"{label} must not run for nemotron_diffusion"))
        monkeypatch.setattr(owner, attribute, mock)
        guards[label] = mock

    guard(model_module, "TextEncoder", "external text encoder")
    guard(model_module, "TransformerBlock", "local transformer block")
    guard(model_module, "CausalLMHead", "causal LM head")
    guard(model_module, "RotaryEmbedding", "rotary embedding")
    guard(model_module, "load_cached_tokenizer", "tokenizer load")
    guard(transformers.AutoModelForCausalLM, "from_pretrained", "HF causal LM load")
    guard(transformers.AutoModel, "from_pretrained", "HF model load")
    guard(transformers.AutoTokenizer, "from_pretrained", "HF tokenizer load")
    yield guards
    for label, mock in guards.items():
        assert mock.call_count == 0, label


class _Assets:
    """Stand-in for the adapter's asset loading: a seeded tiny model and the fixture codec."""

    def __init__(self, code, code_dir, folder):
        self.code = code
        self.code_dir = code_dir
        self.folder = folder
        self.seed = 0
        self.calls = []
        self.backends = []

    def create_backend(self, options, *, preset, device=None, dtype=None):
        """Record the factory call and build through the adapter's test-only hook."""
        self.calls.append({"options": options, "preset": preset, "device": device, "dtype": dtype})
        backend = nemotron_adapter._create_backend_from_model(
            options,
            preset=preset,
            model=tiny_model(self.code, seed=self.seed),
            codec=fixture_codec(self.folder / f"tokenizer-{len(self.calls)}"),
            device=device,
            dtype=dtype,
        )
        self.backends.append(backend)
        return backend


@pytest.fixture
def assets(monkeypatch, tmp_path, ar_guards):
    code = released_code_or_skip()
    monkeypatch.delenv("PRISM_NEMOTRON_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("MAX_SEQ_LENGTH", raising=False)
    stand_in = _Assets(code, code_dir_or_skip(), tmp_path)
    monkeypatch.setattr(nemotron_adapter, "create_backend", stand_in.create_backend)
    return stand_in


def _model(assets, *overrides, seed=0, **kwargs):
    """Build ``UnifiedTransformer`` from the preset as ``src/train.py`` does."""
    from src.train import build_model_config

    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        cfg = compose(
            config_name="config",
            overrides=["model=nemotron_diffusion_14b", *TINY_OVERRIDES, *overrides],
        )
    assets.seed = seed
    return model_module.UnifiedTransformer(build_model_config(cfg), **kwargs)


def _rows(count, seed):
    return torch.randn(count, HIDDEN, generator=torch.Generator().manual_seed(seed))


def _size(piece):
    return int(piece.shape[0]) if isinstance(piece, torch.Tensor) else len(piece)


def _chat_pieces(rows=None, *, prompt="hi", answer="yo"):
    """Expected pieces of a user turn (rows after its header) and the target answer (last)."""
    pieces = [expected_ids("<s>", "<|im_start|>", "user\n")]
    if rows is not None:
        pieces.append(rows)
    pieces.append(expected_ids(prompt, "<|im_end|>", "\n", "<|im_start|>", "assistant\n"))
    pieces.append(expected_ids(answer, "<|im_end|>"))
    return pieces


def _chat_example(example_id, rows=None, *, prompt, answer):
    observations = () if rows is None else (Observation(0, rows, "image"),)
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return Example(example_id, turns, observations)


def _labels_and_answer(pieces):
    """Clean IDs (``UNSCORED`` on continuous rows) and the mask of the last (answer) piece."""
    labels, answer = [], []
    for index, piece in enumerate(pieces):
        size = _size(piece)
        labels.extend([UNSCORED] * size if isinstance(piece, torch.Tensor) else piece)
        answer.extend([index == len(pieces) - 1] * size)
    return torch.tensor(labels, dtype=torch.long), torch.tensor(answer, dtype=torch.bool)


def _redraw(seed, names, answers, eps):
    """Re-derive the corruption with the documented keyed rule.

    ``names`` holds one ``(example_id, target turn)`` per example; returns
    ``(keep, selected)`` per example with ``selected`` over the whole sequence.
    """
    batch_seed, _ = keyed.batch_seed(seed)
    found = []
    for (key, turn), answer in zip(names, answers, strict=True):
        draw = keyed.answer_draw(batch_seed, key, turn, int(answer.sum()), eps)
        found.append((draw.p, keyed.sequence_mask(answer.tolist(), draw)))
    return found


def _first_seed(names, answers, eps, accept):
    for seed in range(200):
        if accept(_redraw(seed, names, answers, eps)):
            return seed
    raise AssertionError("no seed in range(200) gives the corruption this test needs")


def _naive_score(model, pieces, labels, selected, keep):
    """Sum over selected rows of FP32 cross entropy over ``keep``, computed natively."""
    noisy, start = [], 0
    for piece in pieces:
        if not isinstance(piece, torch.Tensor):
            piece = [MASK if bool(selected[start + i]) else token for i, token in enumerate(piece)]
        noisy.append(piece)
        start += _size(piece)
    set_attention_flags(model, True)
    hidden = model.encoder(inputs_embeds=embed_rows(model, *noisy)[None]).last_hidden_state[0]
    logits = model.diffusion_head(hidden[selected])
    return (F.cross_entropy(logits.float(), labels[selected], reduction="none") / keep).sum()


def _native_states(model, rows):
    """Final normed states of one compact segment from the released causal branch."""
    set_attention_flags(model, False)
    output = model.encoder(inputs_embeds=rows[None], use_causal_mask=True, use_cache=False)
    return output.last_hidden_state[0]


def _fixture_text(token_ids):
    """Decode fixture IDs without special tokens, from the fixture tables alone."""
    names = {value: key for key, value in PLAIN_TOKENS.items()}
    names.update({FIRST_CHARACTER_ID + i: c for i, c in enumerate(CHARACTERS)})
    special = set(SPECIAL_TOKENS.values())
    return "".join(names.get(t, f"<unused_{t}>") for t in token_ids if t not in special)


def _assert_frozen_without_gradients(model):
    for name, parameter in model.named_parameters():
        assert not parameter.requires_grad, name
        assert parameter.grad is None, name


class _Probe(OutputDecoder):
    """Plumbing only: records each condition; the prediction is the hidden states."""

    def __init__(self):
        super().__init__()
        self.conditions = []

    def forward_condition(self, condition, targets=None, **kwargs):
        self.conditions.append(condition)
        return super().forward_condition(condition, targets=targets, **kwargs)

    def generate_condition(self, condition, **kwargs):
        self.conditions.append(condition)
        return super().generate_condition(condition, **kwargs)

    def forward(self, hidden_states, targets=None, attention_mask=None):
        return hidden_states, None


def test_the_preset_builds_the_adapter_backend_and_registers_its_module_once(assets):
    torch_state = torch.get_rng_state()
    model = _model(assets)

    assert torch.equal(torch.get_rng_state(), torch_state)
    options = NemotronOptions(
        code_dir=assets.code_dir,
        precision="float32",
        sampling=SamplingOptions(block_length=BLOCK),
        max_sequence_rows=ROWS,
        max_new_tokens=BUDGET,
    )
    assert assets.calls == [{"options": options, "preset": PRESET, "device": None, "dtype": None}]
    (backend,) = assets.backends
    assert isinstance(backend, nemotron_adapter.NemotronDiffusionBackend)
    identity = backend.identity
    assert (identity.backend, identity.preset, identity.model_id) == (
        "nemotron_diffusion",
        PRESET,
        TEST_MODEL_ID,
    )
    assert model.execution_backend is backend
    assert model._modules["language_backend"] is backend.module
    assert "_execution_backend" not in model._modules
    holders = [
        path
        for path, module in model.named_modules(remove_duplicate=False)
        if module is backend.module
    ]
    assert holders == ["language_backend"]
    assert model.backbone is None
    assert model.backbone_dim == HIDDEN
    for attribute in ("blocks", "ln_f", "rope", "head", "backbone_tokenizer"):
        assert not hasattr(model, attribute), attribute
    assert len(model.encoders) == 0 and len(model.projectors) == 0
    keys = [f"language_backend.{key}" for key in backend.module.state_dict()]
    assert list(model.state_dict()) == keys
    assert [parameter for parameter in model.parameters() if parameter.requires_grad] == []
    # The wrapped weights are the oracle's: the premise of every later comparison.
    oracle = pristine_model().state_dict()
    found = backend.module.state_dict()
    assert list(found) == list(oracle)
    for key, tensor in found.items():
        assert torch.equal(tensor, oracle[key]), key

    # Device and dtype reach the adapter whole; a checkpoint round-trips strictly.
    twin = _model(assets, seed=1, backend_device="cpu", backend_dtype=torch.float32)
    assert assets.calls[-1]["device"] == torch.device("cpu")
    assert assets.calls[-1]["dtype"] is torch.float32
    result = twin.load_state_dict(model.state_dict(), strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []
    for key, tensor in twin.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[key]), key

    # The adapter's own checks still run, and their errors reach the caller unchanged.
    message = "dtype torch.bfloat16 contradicts backend_options.precision 'float32'"
    with pytest.raises(ValueError, match=re.escape(message)):
        _model(assets, backend_dtype=torch.bfloat16)


def test_masked_alignment_forward_matches_a_naive_native_oracle(assets):
    eps = 0.3
    model = _model(assets, f"model.backend_options.eps={eps}")
    oracle = pristine_model().requires_grad_(False)
    base = _rows(3, 21)
    rows = base.clone().requires_grad_()
    leaf = base.clone().requires_grad_()
    examples = [
        _chat_example("obs", rows, prompt="see", answer="a red cup."),
        _chat_example("txt", prompt="hi", answer="yo"),
    ]
    layouts = [
        _chat_pieces(leaf, prompt="see", answer="a red cup."),
        _chat_pieces(prompt="hi", answer="yo"),
    ]
    targets = [_labels_and_answer(pieces) for pieces in layouts]
    answers = [answer for _, answer in targets]
    names = [("obs", 1), ("txt", 1)]
    seed = _first_seed(names, answers, eps, lambda draws: all(int(s.sum()) >= 2 for _, s in draws))
    redrawn = _redraw(seed, names, answers, eps)

    model.train()
    torch_state = torch.get_rng_state()
    logits, loss = model({"_examples": examples, "_rng": torch.Generator().manual_seed(seed)})

    assert torch.equal(torch.get_rng_state(), torch_state)
    assert logits is None
    count = sum(int(selected.sum()) for _, selected in redrawn)
    total = sum(
        _naive_score(oracle, pieces, labels, selected, keep)
        for pieces, (labels, _), (keep, selected) in zip(layouts, targets, redrawn, strict=True)
    )
    expected = total / count
    torch.testing.assert_close(loss.detach(), expected.detach(), **TOL)
    assert list(model.last_loss_components) == ["nemotron_masked_alignment"]
    value, weight = model.last_loss_components["nemotron_masked_alignment"]
    torch.testing.assert_close(value, expected.detach(), **TOL)
    assert weight.dtype == torch.float32 and weight.item() == count

    loss.backward()
    expected.backward()
    assert rows.grad is not None and float(rows.grad.abs().sum()) > 0.0
    torch.testing.assert_close(rows.grad, leaf.grad, **TOL)
    _assert_frozen_without_gradients(model)

    # Evaluation compiles an "eval" batch; the same seed selects the same rows.
    model.eval()
    with torch.no_grad():
        _, evaluated = model({"_examples": examples, "_rng": torch.Generator().manual_seed(seed)})
    torch.testing.assert_close(evaluated, expected.detach(), **TOL)


def test_joint_sft_forward_matches_the_objective_on_native_rows(assets):
    from src.backends.nemotron_joint_sft import BlockCorruption, JointSftSequence, joint_sft_terms

    model = _model(
        assets,
        "model.backend_options.policy=nemotron_joint_sft",
        "+model.backend_options.diffusion_coefficient=0.25",
        "model.backend_options.eps=0.002",
    )
    oracle = pristine_model().requires_grad_(False)
    base = _rows(2, 8)
    rows = base.clone().requires_grad_()
    leaf = base.clone().requires_grad_()
    examples = [
        _chat_example("obs", rows, prompt="see", answer="a red cup."),
        _chat_example("txt", prompt="hi", answer="yo"),
    ]
    sequences, records = [], []
    batch_seed, _ = keyed.batch_seed(5)
    for key, pieces in (
        ("obs", _chat_pieces(leaf, prompt="see", answer="a red cup.")),
        ("txt", _chat_pieces(prompt="hi", answer="yo")),
    ):
        labels, answer = _labels_and_answer(pieces)
        draw = keyed.answer_draw(batch_seed, key, 1, int(answer.sum()), 0.002)
        records.append(BlockCorruption(draw.t, keyed.sequence_mask(answer.tolist(), draw)))
        sequences.append(
            JointSftSequence(
                clean_embeds=embed_rows(oracle, *pieces),
                target_ids=labels,
                answer=answer,
                positions=torch.arange(int(labels.shape[0])),
            )
        )
    # compile draws one batch seed; each answer's corruption follows from it by the keyed rule.
    expected = joint_sft_terms(
        oracle,
        sequences,
        block_length=BLOCK,
        mask_token_id=MASK,
        diffusion_coefficient=0.25,
        eps=0.002,
        corruption=records,
    )
    names = [term.name for term in expected]
    assert names == ["nemotron_causal_ce", "nemotron_block_diffusion"]
    assert all(float(term.effective_weight) > 0 for term in expected)
    objective = sum(term.coefficient * term.loss_sum / term.effective_weight for term in expected)

    model.train()
    torch_state = torch.get_rng_state()
    logits, loss = model({"_examples": examples, "_rng": torch.Generator().manual_seed(5)})

    assert torch.equal(torch.get_rng_state(), torch_state)
    assert logits is None
    torch.testing.assert_close(loss.detach(), objective.detach(), **TOL)
    assert list(model.last_loss_components) == names
    for term in expected:
        value, weight = model.last_loss_components[term.name]
        torch.testing.assert_close(value, (term.loss_sum / term.effective_weight).detach(), **TOL)
        assert torch.equal(weight, term.effective_weight)

    loss.backward()
    objective.backward()
    assert rows.grad is not None and float(rows.grad.abs().sum()) > 0.0
    torch.testing.assert_close(rows.grad, leaf.grad, **TOL)
    _assert_frozen_without_gradients(model)


def test_output_condition_carries_native_clean_context_states(assets):
    model = _model(assets).eval()
    model.decoders["probe"] = _Probe()
    oracle = pristine_model().requires_grad_(False)
    first = expected_ids("<s>", "<|im_start|>", "user\n", "what is it?")
    second = expected_ids("<s>", "<|im_start|>", "user\n", "hi")
    width, pad = len(first), len(first) - len(second)
    text = torch.tensor([first, [0] * pad + second])
    attention = torch.tensor([[1] * width, [0] * pad + [1] * len(second)])
    inputs = {"text": text, "text_attention_mask": attention}

    condition, logits, text_positions, merged = model._output_condition(inputs)

    # Oracle: valid tokens compacted to the front, each sample alone through the
    # released causal branch, zeros on padding rows.
    embeds = torch.zeros(2, width, HIDDEN)
    states = torch.zeros(2, width, HIDDEN)
    with torch.no_grad():
        for sample, ids in enumerate((first, second)):
            native = embed_rows(oracle, ids)
            embeds[sample, : len(ids)] = native
            states[sample, : len(ids)] = _native_states(oracle, native)
    valid = torch.tensor([[True] * width, [True] * len(second) + [False] * pad])
    provenance = {
        "backend": "nemotron_diffusion",
        "preset": PRESET,
        "model_id": TEST_MODEL_ID,
        "fusion": "prefix",
    }
    assert logits is None
    torch.testing.assert_close(merged, embeds, **TOL)
    torch.testing.assert_close(condition.hidden_states, states, **TOL)
    assert torch.equal(condition.hidden_states[1, len(second) :], torch.zeros(pad, HIDDEN))
    assert torch.equal(condition.attention_mask, valid)
    assert condition.token_ids.tolist() == [first, second + [-1] * pad]
    assert text_positions.tolist() == [list(range(width)), [-1] * pad + list(range(len(second)))]
    assert condition.modality_spans == {
        "text": [[(i, i + 1) for i in range(width)], [(i, i + 1) for i in range(len(second))]]
    }
    assert dict(condition.provenance) == provenance

    # The public structured route hands the same states to a non-text decoder.
    predicted = model.predict(inputs, requested_outputs=["probe"])
    (seen,) = model.decoders["probe"].conditions
    torch.testing.assert_close(predicted.predictions["probe"], states, **TOL)
    assert torch.equal(seen.attention_mask, valid)
    assert seen.token_ids.tolist() == [first, second + [-1] * pad]
    assert dict(predicted.provenance) == provenance
    refusal = "decodes text through forward() and generate(), not the structured output route"
    with pytest.raises(ValueError, match=re.escape(refusal)):
        model.predict(inputs, requested_outputs=["text"])
    with pytest.raises(ValueError, match="needs an explicit text_attention_mask"):
        model._output_condition({"text": text})


def test_generate_matches_the_native_block_sampler(assets):
    from src.backends.nemotron_generation import DiffusionSampling, diffusion_generate

    model = _model(assets).eval()
    oracle = pristine_model()
    rows = _rows(2, 7)
    prompts = [
        Prompt("r1", (Turn("user", "hi"),), (Observation(0, rows, "cam"),)),
        Prompt("r2", (Turn("system", "be brief"), Turn("user", "go"))),
    ]
    with torch.no_grad():
        embeds = [
            embed_rows(oracle, *_chat_pieces(rows)[:-1]),
            embed_rows(oracle, *SYSTEM_PROMPT_PIECES),
        ]

    for native, seed in (({}, 11), ({"temperature": 0.7}, 12)):
        torch_state = torch.get_rng_state()
        completions = model.generate(
            {"_prompts": prompts, "_rng": torch.Generator().manual_seed(seed)},
            max_new_tokens=6,
            native=native,
        )
        assert torch.equal(torch.get_rng_state(), torch_state)
        traces = diffusion_generate(
            oracle,
            embeds,
            max_new_tokens=6,
            sampling=DiffusionSampling(
                block_length=BLOCK,
                threshold=0.9,
                temperature=native.get("temperature", 0.0),
                causal_context=True,
                use_cache=True,
            ),
            mask_token_id=MASK,
            eos_token_ids=(EOS,),
            generator=torch.Generator().manual_seed(seed),
        )
        assert [completion.request_id for completion in completions] == ["r1", "r2"]
        for completion, trace in zip(completions, traces, strict=True):
            assert trace.route == "diffusion"
            assert completion.token_ids == tuple(trace.committed_ids)
            assert len(completion.token_ids) <= 6
            assert MASK not in completion.token_ids
            assert completion.stop_reason == trace.stop_reason
            assert completion.text == _fixture_text(completion.token_ids)
            assert dict(completion.diagnostics) == {
                "route": "diffusion",
                "nfe": trace.nfe,
                "total_forwards": trace.total_forwards,
                "error": None,
            }

    request = {"_prompts": prompts, "_rng": torch.Generator().manual_seed(0)}
    with pytest.raises(ValueError, match="max_new_tokens 9 exceeds the backend budget 8"):
        model.generate(request, max_new_tokens=9)
    # generate() does not switch modes, and the released sampler refuses a
    # module left in training mode: callers evaluate in eval mode.
    model.train()
    with pytest.raises(ValueError, match=re.escape("call model.eval() first")):
        model.generate(request, max_new_tokens=4)
