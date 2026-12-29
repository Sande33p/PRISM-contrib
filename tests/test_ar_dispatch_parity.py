"""AR parity for the four AR selections next to the adapter-built backend dispatch.

Implicit local AR (no selector, no backbone), explicit ``local_ar``, implicit
HF (``llm_backbone_id`` only) and explicit ``hf_ar`` must build, run, save and
draw random numbers exactly as before. Expected values come from independent
oracles: a hand-assembled local stack under the same seed, the tiny HF model
resized and called directly, a manual shifted cross-entropy and a naive
greedy loop. Nothing here asks the model under test for its expected values.

The HF backbone is a genuinely causal tiny ``Qwen3ForCausalLM`` built locally
from a config (``tests/offline_hf.py``) and the tokenizer is the offline
``StubTokenizer``; nothing is downloaded.
"""

import copy
import json
import os
import random
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import src.model as model_module
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from hydra import compose, initialize_config_dir
from src.config import ModelConfig
from src.model import TransformerBlock, UnifiedTransformer
from src.modules import CausalLMHead, ModalityProjector
from src.modules.attention import RotaryEmbedding
from src.training.trainer_native import _build_source_optimizer_for_resume
from tests.offline_hf import STUB_VOCAB_SIZE, StubTokenizer, build_tiny_causal_lm

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
TOL = {"rtol": 1e-5, "atol": 1e-6}
BACKBONE_ID = "fixture/backbone"
SELECTIONS = {
    "implicit_local": {},
    "local_ar": {"backend": "local_ar"},
    "implicit_hf": {"llm_backbone_id": BACKBONE_ID},
    "hf_ar": {"backend": "hf_ar", "llm_backbone_id": BACKBONE_ID},
}
LOCAL = ("implicit_local", "local_ar")
HF = ("implicit_hf", "hf_ar")
# Token 0 is the StubTokenizer pad id, so the HF loss must ignore that target.
TOKENS = torch.tensor([[5, 6, 7, 8, 9], [10, 0, 12, 13, 14]])
PROMPT = torch.tensor([[5, 6, 7], [10, 11, 12]])
TINY_HF_WIDTH = 64
TINY_HF_EOS = 2


class _TinyTextEncoder(nn.Module):
    def __init__(self, d_text):
        super().__init__()
        self.embedding = nn.Embedding(32, d_text)

    def forward(self, input_ids):
        return self.embedding(input_ids)


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


@pytest.fixture(autouse=True)
def _restore_global_rng():
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    yield
    random.setstate(python_state)
    torch.set_rng_state(torch_state)


@pytest.fixture
def loaders(monkeypatch):
    """Patch the importing sites with the tiny causal LM and offline tokenizer."""
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip(
            "BLOCKED: this transformers release has no Qwen3ForCausalLM for the tiny local HF model"
        )
    backbone = Mock(side_effect=lambda *args, **kwargs: build_tiny_causal_lm(transformers))
    tokenizer = Mock(side_effect=lambda *args, **kwargs: StubTokenizer())
    encoder = Mock(side_effect=_TinyTextEncoder)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", backbone)
    monkeypatch.setattr(model_module, "load_cached_tokenizer", tokenizer)
    monkeypatch.setattr(model_module, "TextEncoder", encoder)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    return SimpleNamespace(backbone=backbone, tokenizer=tokenizer, encoder=encoder)


def _config(selection, **overrides):
    fields = {
        "vocab_size": 32,
        "d_model": 16,
        "d_text": 16,
        "num_layers": 2,
        "num_heads": 2,
        "num_experts": 2,
        "num_experts_per_token": 1,
        "dropout": 0.0,
        "max_seq_len": 16,
        "modalities": ["text"],
    }
    fields.update(SELECTIONS[selection])
    fields.update(overrides)
    return ModelConfig(**fields)


def _build(selection, seed=41, **overrides):
    torch.manual_seed(seed)
    return UnifiedTransformer(_config(selection, **overrides))


def _assert_states_equal(actual, expected):
    assert list(actual) == list(expected)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        assert torch.equal(actual[name], value), name


def _projector_kwargs(config):
    return {
        "hidden_mult": config.projector_hidden_mult,
        "num_layers": config.projector_num_layers,
        "norm_mode": config.projector_norm_mode,
        "target_norm": config.projector_target_norm,
        "modality_embed_pos": config.projector_modality_embed_pos,
        "modality_embed_scale": config.projector_modality_embed_scale,
        "text_norm_mean": config.projector_text_norm_mean,
        "text_norm_std": config.projector_text_norm_std,
        "text_elem_mean": config.projector_text_elem_mean,
        "text_elem_std": config.projector_text_elem_std,
        "norm_clip_min": config.projector_norm_clip_min,
        "norm_clip_max": config.projector_norm_clip_max,
    }


def _hand_assembled_local_state(config, seed):
    """The local AR stack built piece by piece in its documented order."""
    torch.manual_seed(seed)
    parts = [
        ("encoders.text.", _TinyTextEncoder(config.d_text)),
        (
            "projectors.text.",
            ModalityProjector(config.d_text, config.d_model, **_projector_kwargs(config)),
        ),
    ]
    parts += [(f"blocks.{index}.", TransformerBlock(config)) for index in range(config.num_layers)]
    parts += [
        ("ln_f.", nn.LayerNorm(config.d_model)),
        ("rope.", RotaryEmbedding(config.d_model // config.num_heads)),
        ("head.", CausalLMHead(config.d_model, config.vocab_size)),
    ]
    state = {}
    parameters = []
    for prefix, module in parts:
        state.update({prefix + name: value for name, value in module.state_dict().items()})
        parameters += [prefix + name for name, _ in module.named_parameters()]
    return state, parameters, torch.get_rng_state()


def _resized_fixture_backbone():
    """The tiny LM grown to the stub tokenizer's length under seed 0."""
    backbone = build_tiny_causal_lm(transformers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        backbone.resize_token_embeddings(STUB_VOCAB_SIZE)
    return backbone


def _hf_load_dtype():
    accelerated = (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) or (
        hasattr(torch, "xpu") and torch.xpu.is_available()
    )
    return torch.bfloat16 if accelerated else torch.float16


def _local_reference(model, tokens):
    """Path B recomposed by hand: projected text, causal mask, blocks, shifted CE."""
    x = model.projectors["text"](model.encoders["text"](tokens).detach())
    length = x.shape[1]
    mask = torch.triu(torch.full((length, length), -1e9), diagonal=1)[None, None]
    freqs = model.rope(x, seq_len=length)
    aux = 0.0
    for block in model.blocks:
        x, block_aux = block(x, mask=mask, freqs_cis=freqs)
        aux = aux + block_aux
    logits = model.head(model.ln_f(x))
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
    return logits, aux + ce


def _hf_reference(backbone, tokens, pad_id):
    """The backbone called on token ids, then CE over non-pad shifted targets."""
    logits = backbone(input_ids=tokens, use_cache=False).logits
    targets = tokens.masked_fill(tokens == pad_id, -100)[:, 1:]
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100
    )
    return logits, loss, int((targets != -100).sum())


def _greedy_reference(backbone, prompt, max_new_tokens, eos):
    """Full-recompute greedy decoding with finished rows padded by EOS."""
    embed = backbone.get_input_embeddings()
    generated = torch.empty(prompt.shape[0], 0, dtype=torch.long)
    finished = torch.zeros(prompt.shape[0], dtype=torch.bool)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            embeds = embed(torch.cat([prompt, generated], dim=1))
            logits = backbone(
                inputs_embeds=embeds,
                attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long),
                use_cache=False,
            ).logits[:, -1]
            step = torch.where(
                finished, torch.full_like(logits[:, 0], eos).long(), logits.argmax(-1)
            )
            generated = torch.cat([generated, step[:, None]], dim=1)
            finished |= step == eos
            if finished.all():
                break
    return generated


def _trainable(model):
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def _tie_groups(model):
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups.setdefault(parameter.data_ptr(), []).append(name)
    return sorted(group for group in groups.values() if len(group) > 1)


def _optimizer_groups(model):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    settings = SimpleNamespace(
        freeze_llm=False,
        freeze_vit=False,
        lr_connector=None,
        lr_vit=None,
        lr_llm=None,
        learning_rate=1e-3,
        weight_decay=0.0,
    )
    optimizer = _build_source_optimizer_for_resume(model, settings)
    groups = [
        (group["name"], group["lr"], [names[id(parameter)] for parameter in group["params"]])
        for group in optimizer.param_groups
    ]
    return optimizer, groups


def test_tiny_hf_backbone_is_a_genuinely_causal_qwen3(loaders):
    backbone = build_tiny_causal_lm(transformers)
    assert type(backbone) is transformers.Qwen3ForCausalLM
    assert backbone.config.hidden_size == TINY_HF_WIDTH
    assert backbone.config._attn_implementation == "eager"
    assert not backbone.config.tie_word_embeddings
    changed = TOKENS[:1].clone()
    changed[0, -1] = 30
    with torch.no_grad():
        logits = backbone(input_ids=TOKENS[:1]).logits
        perturbed = backbone(input_ids=changed).logits
    torch.testing.assert_close(perturbed[:, :-1], logits[:, :-1], rtol=0, atol=0)
    assert not torch.allclose(perturbed[:, -1], logits[:, -1], **TOL)


@pytest.mark.parametrize("selection", LOCAL)
def test_local_construction_matches_a_hand_assembled_stack(loaders, selection):
    model = _build(selection, seed=41)
    after_model = torch.get_rng_state()
    expected, parameters, after_oracle = _hand_assembled_local_state(_config(selection), seed=41)

    _assert_states_equal(model.state_dict(), expected)
    assert torch.equal(after_model, after_oracle)
    assert "projectors.text.fc1.weight" in expected
    assert "projectors.text.fc2.weight" in expected
    assert model.backbone is None and model.backbone_dim == 16
    assert [name for name, _ in model.named_parameters()] == parameters
    # freeze_encoders defaults to True; everything else on the local stack trains.
    assert _trainable(model) == [name for name in parameters if not name.startswith("encoders.")]
    assert loaders.encoder.call_args_list == [call(d_text=16)]
    loaders.backbone.assert_not_called()
    loaders.tokenizer.assert_not_called()


@pytest.mark.parametrize("selection", HF)
@pytest.mark.parametrize("freeze", [True, False])
def test_hf_construction_matches_the_resized_fixture_backbone(loaders, selection, freeze):
    torch.manual_seed(41)
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    model = UnifiedTransformer(_config(selection, freeze_backbone=freeze))

    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert type(model.backbone) is transformers.Qwen3ForCausalLM
    assert model.backbone_dim == TINY_HF_WIDTH
    expected = {
        "backbone." + name: value
        for name, value in _resized_fixture_backbone().state_dict().items()
    }
    _assert_states_equal(model.state_dict(), expected)
    assert model.backbone.get_input_embeddings().weight.shape == (STUB_VOCAB_SIZE, TINY_HF_WIDTH)
    assert _trainable(model) == (list(expected) if not freeze else [])
    assert loaders.backbone.call_args_list == [
        call(
            BACKBONE_ID,
            trust_remote_code=True,
            torch_dtype=_hf_load_dtype(),
            low_cpu_mem_usage=True,
            local_files_only=True,
            attn_implementation="sdpa",
        )
    ]
    assert loaders.tokenizer.call_args_list == [call(BACKBONE_ID, trust_remote_code=True)]
    loaders.encoder.assert_not_called()


@pytest.mark.parametrize(
    "implicit, explicit, freeze",
    [
        pytest.param(*LOCAL, True, id="local"),
        pytest.param(*HF, True, id="hf-frozen"),
        pytest.param(*HF, False, id="hf-unfrozen"),
    ],
)
def test_explicit_selector_matches_implicit_selection_exactly(loaders, implicit, explicit, freeze):
    models = {}
    rng_after = {}
    for selection in (implicit, explicit):
        models[selection] = _build(selection, seed=41, freeze_backbone=freeze)
        rng_after[selection] = torch.get_rng_state()
    first, second = models[implicit], models[explicit]
    assert torch.equal(rng_after[implicit], rng_after[explicit])

    _assert_states_equal(second.state_dict(), first.state_dict())
    for (name_a, a), (name_b, b) in zip(
        first.named_parameters(), second.named_parameters(), strict=True
    ):
        assert (name_a, a.shape, a.dtype, a.requires_grad) == (
            name_b,
            b.shape,
            b.dtype,
            b.requires_grad,
        )
    assert [name for name, _ in first.named_buffers()] == [
        name for name, _ in second.named_buffers()
    ]
    assert _tie_groups(first) == _tie_groups(second) == []

    outputs = {}
    for selection, model in models.items():
        model.train()
        random.seed(7)
        torch.manual_seed(8)
        logits, loss = model({"text": TOKENS}, labels=TOKENS)
        outputs[selection] = (logits, loss, random.getstate(), torch.get_rng_state())
    (logits_a, loss_a, py_a, torch_a), (logits_b, loss_b, py_b, torch_b) = outputs.values()
    assert torch.equal(logits_a, logits_b)
    assert torch.equal(loss_a, loss_b)
    assert py_a == py_b and torch.equal(torch_a, torch_b)
    assert first.last_loss_components.keys() == second.last_loss_components.keys()
    for name, (value, count) in first.last_loss_components.items():
        other_value, other_count = second.last_loss_components[name]
        assert torch.equal(value, other_value) and torch.equal(count, other_count)

    if not _trainable(first):
        # A frozen HF backbone with text only has nothing to update.
        assert _trainable(second) == []
        assert not loss_a.requires_grad and not loss_b.requires_grad
        return

    _, groups_a = _optimizer_groups(first)
    _, groups_b = _optimizer_groups(second)
    assert groups_a == groups_b
    if implicit == "implicit_local":
        trainable = _trainable(first)
        assert groups_a == [
            ("projector", 2e-4, [n for n in trainable if n.startswith("projectors.")]),
            ("other", 1e-3, [n for n in trainable if not n.startswith("projectors.")]),
        ]
    else:
        assert groups_a == [("llm", 2e-5, _trainable(first))]

    loss_a.backward()
    loss_b.backward()
    for (name, a), (_, b) in zip(first.named_parameters(), second.named_parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.equal(a.grad, b.grad), name
    for model in (first, second):
        torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-2
        ).step()
    _assert_states_equal(second.state_dict(), first.state_dict())


@pytest.mark.parametrize("selection", LOCAL)
def test_local_forward_loss_and_gradients_match_a_naive_recomposition(loaders, selection):
    model = _build(selection).eval()
    oracle = copy.deepcopy(model)

    logits, loss = model({"text": TOKENS}, labels=TOKENS)
    expected_logits, expected_loss = _local_reference(oracle, TOKENS)
    torch.testing.assert_close(logits, expected_logits, **TOL)
    torch.testing.assert_close(loss, expected_loss, **TOL)
    assert logits.shape == (2, 5, 32)

    loss.backward()
    expected_loss.backward()
    graded = 0
    for (name, parameter), (_, reference) in zip(
        model.named_parameters(), oracle.named_parameters(), strict=True
    ):
        if name.startswith("encoders."):
            assert parameter.grad is None and reference.grad is None
            continue
        assert parameter.grad is not None and reference.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, **TOL)
        graded += 1
    assert graded == len(_trainable(model))
    assert model.projectors["text"].fc1.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("selection", HF)
def test_hf_forward_loss_and_gradients_match_the_backbone_called_directly(loaders, selection):
    model = _build(selection, freeze_backbone=False).eval()
    oracle = copy.deepcopy(model.backbone)

    logits, loss = model({"text": TOKENS}, labels=TOKENS)
    expected_logits, expected_loss, count = _hf_reference(oracle, TOKENS, pad_id=0)
    torch.testing.assert_close(logits, expected_logits, **TOL)
    torch.testing.assert_close(loss, expected_loss, **TOL)
    assert logits.shape == (2, 5, STUB_VOCAB_SIZE)
    assert count == 7
    value, supervised = model.last_loss_components["text"]
    torch.testing.assert_close(value, expected_loss.detach(), **TOL)
    assert int(supervised) == count

    loss.backward()
    expected_loss.backward()
    for (name, parameter), (_, reference) in zip(
        model.backbone.named_parameters(), oracle.named_parameters(), strict=True
    ):
        assert parameter.grad is not None and reference.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, **TOL)
    assert model.backbone.get_input_embeddings().weight.grad[5].abs().sum() > 0


@pytest.mark.parametrize("selection", HF)
def test_hf_greedy_generation_ids_and_return_schema_are_unchanged(loaders, selection):
    model = _build(selection).eval()
    expected = _greedy_reference(model.backbone, PROMPT, 6, TINY_HF_EOS)
    python_state = random.getstate()
    torch_state = torch.get_rng_state()

    generated = model.generate({"text": PROMPT}, max_new_tokens=6)

    assert type(generated) is torch.Tensor
    assert generated.dtype == torch.long
    assert torch.equal(generated, expected)
    assert generated.shape[0] == 2 and 1 <= generated.shape[1] <= 6
    assert model.backbone.config.use_cache is True
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("selection", LOCAL)
def test_local_generation_keeps_its_placeholder_contract(loaders, selection):
    model = _build(selection).eval()
    assert model.generate({"text": PROMPT}, max_new_tokens=0) is None
    with pytest.raises(ValueError, match="No valid modalities found in inputs"):
        model.generate({"text": PROMPT}, max_new_tokens=1)


@pytest.mark.parametrize("selection", list(SELECTIONS))
def test_forward_draws_exactly_the_same_random_numbers(loaders, selection):
    model = _build(selection)
    batch, length = TOKENS.shape

    model.eval()
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    with torch.no_grad():
        model({"text": TOKENS}, labels=TOKENS)
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)

    model.train()
    random.seed(11)
    torch.manual_seed(12)
    model({"text": TOKENS}, labels=TOKENS)
    python_after, torch_after = random.getstate(), torch.get_rng_state()

    # Replay the documented draws: one debug-sampling draw from Python's RNG,
    # and on the local stack one router-noise tensor per MoE layer.
    random.seed(11)
    random.random()
    torch.manual_seed(12)
    if selection in LOCAL:
        for _ in range(model.config.num_layers):
            torch.randn(batch * length, model.config.num_experts)
    assert random.getstate() == python_after
    assert torch.equal(torch.get_rng_state(), torch_after)


@pytest.mark.parametrize("selection", list(SELECTIONS))
def test_checkpoint_schema_strict_reload_and_single_registration(loaders, selection):
    model = _build(selection, seed=41)
    state = model.state_dict()
    twin = _build(selection, seed=42)
    if selection in LOCAL:
        assert not torch.equal(
            twin.state_dict()["head.decoder.weight"], state["head.decoder.weight"]
        )
        assert {name.split(".")[0] for name in state} == {
            "encoders",
            "projectors",
            "blocks",
            "ln_f",
            "rope",
            "head",
        }
        assert {"projectors.text.fc1.weight", "projectors.text.fc2.weight"} <= set(state)
    else:
        assert {name.split(".")[0] for name in state} == {"backbone"}
    result = twin.load_state_dict(state, strict=True)
    assert (result.missing_keys, result.unexpected_keys) == ([], [])
    _assert_states_equal(twin.state_dict(), state)

    for named in (model.named_parameters, model.named_buffers):
        assert [name for name, _ in named(remove_duplicate=False)] == [name for name, _ in named()]
    every_module = [name for name, _ in model.named_modules(remove_duplicate=False)]
    unique_modules = [name for name, _ in model.named_modules()]
    assert sorted(set(every_module) - set(unique_modules)) == ["text_decoder"]
    assert model.text_decoder is model.decoders["text"]
    assert model.execution_backend is None
    assert "language_backend" not in dict(model.named_children())


def test_config_defaults_and_hydra_mapping_stay_on_the_legacy_selection():
    from src.train import build_model_config

    defaults = ModelConfig()
    assert (defaults.backend, defaults.backend_options, defaults.backend_preset) == (None,) * 3
    assert defaults.backend_contract_version == 1
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "src" / "conf")):
        cfg = compose(config_name="config")
    assert "preset" not in cfg.model
    mapped = build_model_config(cfg)
    assert (mapped.backend, mapped.backend_options, mapped.backend_preset) == (None,) * 3


def test_ar_construction_and_forward_import_no_adapter_or_diffusion_modules():
    script = textwrap.dedent("""\
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        attempted = []
        allowed = {"src.backends", "src.backends.capabilities", "src.backends.contracts"}

        def watched(name):
            return (
                (name.startswith("src.backends.") and name not in allowed)
                or name.startswith(("src.sampling", "transformers_modules", "diffusers"))
                or any(word in name.lower() for word in ("diffusion", "nemotron", "u2_"))
            )

        def audit(event, args):
            if event == "import" and watched(args[0]):
                attempted.append(args[0])

        sys.addaudithook(audit)

        from unittest.mock import Mock

        import src.model as model_module
        import torch
        import torch.nn as nn
        import transformers
        from src.config import ModelConfig
        from tests.offline_hf import StubTokenizer, build_tiny_causal_lm

        class Encoder(nn.Module):
            def __init__(self, d_text):
                super().__init__()
                self.embedding = nn.Embedding(32, d_text)

            def forward(self, input_ids):
                return self.embedding(input_ids)

        transformers.AutoModelForCausalLM.from_pretrained = Mock(
            side_effect=lambda *a, **k: build_tiny_causal_lm(transformers)
        )
        model_module.load_cached_tokenizer = Mock(side_effect=lambda *a, **k: StubTokenizer())
        model_module.TextEncoder = Mock(side_effect=Encoder)
        torch.distributed.is_initialized = lambda: False
        base = dict(vocab_size=32, d_model=16, d_text=16, num_layers=1, num_heads=2,
                    num_experts=2, num_experts_per_token=1, dropout=0.0, max_seq_len=16,
                    modalities=["text"])
        selections = ({}, {"backend": "local_ar"}, {"llm_backbone_id": "fixture/backbone"},
                      {"backend": "hf_ar", "llm_backbone_id": "fixture/backbone"})
        kinds = []
        for selection in selections:
            model = model_module.UnifiedTransformer(ModelConfig(**base, **selection))
            ids = torch.tensor([[5, 6, 7, 8]])
            logits, loss = model({"text": ids}, labels=ids)
            if loss.requires_grad:
                loss.backward()
            if model.backbone is not None:
                model.eval().generate({"text": ids}, max_new_tokens=2)
            kinds.append(type(model.backbone).__name__)
        loaded = sorted(name for name in sys.modules if watched(name))
        backends = sorted(name for name in sys.modules if name.startswith("src.backends"))
        before = list(attempted)
        import src.backends.factory  # positive control: the watcher sees a real import
        print(json.dumps({"kinds": kinds, "attempted": before, "loaded": loaded,
                          "backends": backends, "control": attempted[len(before):]}))
    """)
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "WANDB_MODE": "disabled",
    }
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(ROOT)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["kinds"] == ["NoneType", "NoneType", "Qwen3ForCausalLM", "Qwen3ForCausalLM"]
    assert report["attempted"] == []
    assert report["loaded"] == []
    assert report["backends"] == [
        "src.backends",
        "src.backends.capabilities",
        "src.backends.contracts",
    ]
    assert "src.backends.factory" in report["control"]
