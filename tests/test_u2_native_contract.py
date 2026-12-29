# Portions of this file are adapted from InternLM/InternLumina-U2,
# models/internluminau2/modeling_internluminau2.py at revision
# 70f21c1df8fa26e514df26ba31bc061be8d3d018:
#   Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.
#   Licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0).
# Changes: the module-form toy below is reduced to the eval-mode text path at toy
# sizes for CPU tests. Class and attribute names are kept so the native layout
# checks apply unchanged. Caches, segmented attention, Liger kernels, the MoE
# training branch, diagnostic expert counts and hidden-state returns are removed,
# and the moe_infer count conversion uses tolist() instead of numpy. Source lines:
# RMSNorm 170-184, rotary 190-221, rotate_half 225, apply_rotary_pos_emb 233, MLP
# 271-288, gate 290-353, sparse MoE block 412-519, repeat_kv 523, SDPA attention
# 536-575 and 786-890, decoder layer 981-1060, backbone 1187-1230, infer_mmu
# 2011-2024.
"""Synthetic CPU checks: native forward, prefix layout and reachability.

Every model here is the module-form CPU toy defined below, a reduced copy of the
pinned U2 eval path that keeps its ``no_grad`` ``moe_infer`` dispatch. Width 2048
matches the projector output; every other size is tiny. The pinned U2 source is
never imported or executed. The independent oracle is a deep copy of the toy
taken before binding, run through its ordinary module ``forward`` and compared
with the separately written functional composition in
``src/backends/u2_native.py``. ``test_u2_native_gradients`` uses the same toy.
Results are wiring evidence, not checkpoint or model parity.
"""

import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import random
import threading
import traceback
import tracemalloc
import weakref
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from src.backends import u2_native
from src.backends.text_contracts import RuntimeIdentity, TextRequest
from src.backends.u2_checkpoint import BoundCheckpoint
from src.backends.u2_native import (
    LAYOUT_VERSION,
    MASK_VERSION,
    ContinuousPrefixV1,
    NativeConfigV1,
    NativeRequestV1,
    U2NativeAdapter,
    U2NativeForward,
    admit_prefix,
    prepare_native_batch,
    split_prefix_batch,
)
from src.backends.u2_reference import (
    LedgerCapacityError,
    RequestConflictError,
    RequestInProgressError,
    U2ReferenceAdapter,
)
from src.backends.u2_text_runtime import LocalModelSpec
from src.data.diffusion_batch import (
    IGNORE_INDEX,
    DenoiseSample,
    TextTokenContract,
    TextTurn,
    compile_text_batch,
)
from src.modules.projector import U2ContinuousProjector
from src.sampling.block_diffusion import SamplerTokens, generate_blocks
from torch import nn

from test_diffusion_mask_topology import literal_two_block_visibility

# The module-form toy (source and changes in the header), with its synthetic
# binding, features and samples.
PIN = "70f21c1df8fa26e514df26ba31bc061be8d3d018"
DIGEST = "sha256:" + "7" * 64
RUNTIME_ID = "synthetic-native-cpu-v1"
VOCAB, PROMPT_VOCAB = 64, 60
MASK, BOA, EOA, PAD, THINK_OPEN, THINK_CLOSE = 50, 51, 52, 53, 54, 55
SPECIALS = {
    "<|mask|>": MASK,
    "<answer>": BOA,
    "</answer>": EOA,
    "<think>": THINK_OPEN,
    "</think>": THINK_CLOSE,
}
CONTRACT = TextTokenContract(
    tokenizer_digest=DIGEST,
    vocab_size=VOCAB,
    mask_token_id=MASK,
    pad_token_id=PAD,
    boa_token_id=BOA,
    eoa_token_id=EOA,
    think_open_token_id=THINK_OPEN,
    think_close_token_id=THINK_CLOSE,
    tokenizer_special_ids=(MASK, BOA, EOA, PAD, THINK_OPEN, THINK_CLOSE),
)
FEATURES = {
    "modality": "spectrum",
    "encoder_revision": "synthetic-encoder-v1",
    "encoder_digest": "sha256:" + "1" * 64,
    "codec_revision": "synthetic-codec-v1",
    "codec_digest": "sha256:" + "2" * 64,
}
SYNTHETIC = NativeConfigV1(profile="synthetic")


class ToyConfig:
    """Attribute-only stand-in for ``LLaDA2MoeConfig`` with ``to_dict``."""

    model_type = "llada2_moe"
    _attn_implementation = "sdpa"

    def __init__(self, **changes):
        self.vocab_size = VOCAB
        self.pad_token_id = PAD
        self.hidden_size = 2048
        self.num_hidden_layers = 2
        self.first_k_dense_replace = 1
        self.intermediate_size = 24
        self.moe_intermediate_size = 8
        self.num_experts = 8
        self.num_shared_experts = 1
        self.num_experts_per_tok = 2
        self.n_group = 4
        self.topk_group = 2
        self.routed_scaling_factor = 2.5
        self.num_attention_heads = 2
        self.num_key_value_heads = 1
        self.head_dim = 16
        self.partial_rotary_factor = 0.5
        self.rope_theta = 10000.0
        self.rope_scaling = None
        self.hidden_act = "silu"
        self.rms_norm_eps = 1e-6
        self.use_qkv_bias = False
        self.use_bias = False
        self.attention_dropout = 0.0
        self.max_position_embeddings = 1024
        self.num_codebooks = 8
        self.use_segmented_attention = False
        for name, value in changes.items():
            setattr(self, name, value)

    def to_dict(self):
        return {
            "model_type": self.model_type,
            "_attn_implementation": self._attn_implementation,
            **vars(self),
        }


class LLaDA2MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LLaDA2MoeRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        dim = int(config.head_dim * config.partial_rotary_factor)
        exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim
        self.register_buffer("inv_freq", 1.0 / (config.rope_theta**exponent), persistent=False)
        self.attention_scaling = 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        inv_freq_expanded = inv_freq_expanded.to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


class LLaDA2MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LLaDA2MoeGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.num_experts, self.gating_dim)))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def group_limited_topk(self, scores):
        num_tokens, _ = scores.size()
        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, self.n_group, self.num_experts // self.n_group)
            .reshape(num_tokens, -1)
        )
        masked_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
        probs, top_indices = torch.topk(masked_scores, k=self.top_k, dim=-1)
        return probs, top_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = torch.sigmoid(logits.float()).type_as(logits)
        scores_for_routing = scores + self.expert_bias
        _, topk_idx = self.group_limited_topk(scores_for_routing)
        scores = torch.gather(scores, dim=1, index=topk_idx).type_as(logits)
        topk_weight = (
            scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if self.top_k > 1 else scores
        )
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight, logits


class LLaDA2MoeSparseMoeBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts_per_tok = config.num_experts_per_tok
        self.experts = nn.ModuleList(
            [LLaDA2MoeMLP(config, config.moe_intermediate_size) for _ in range(config.num_experts)]
        )
        self.gate = LLaDA2MoeGate(config)
        if config.num_shared_experts is not None:
            self.shared_experts = LLaDA2MoeMLP(
                config, config.moe_intermediate_size * config.num_shared_experts
            )

    def forward(self, hidden_states):
        if self.training:
            raise RuntimeError("the toy mirrors only the source eval branch")
        identity = hidden_states
        bsz, seq_len, h = hidden_states.shape
        topk_idx, topk_weight, router_logits = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(bsz, seq_len, h)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert = tokens_per_expert.cpu().tolist()
        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out.to(x.device))
            start_idx = end_idx
        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        return (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class LLaDA2MoeSdpaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim or self.hidden_size // self.num_heads
        self.rope_dim = int(self.head_dim * config.partial_rotary_factor)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = False
        self.query_key_value = nn.Linear(
            self.hidden_size,
            (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim,
            bias=config.use_qkv_bias,
        )
        self.query_layernorm = LLaDA2MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_layernorm = LLaDA2MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.dense = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=config.use_bias
        )

    def forward(self, hidden_states, attention_mask, position_embeddings):
        bsz, q_len, _ = hidden_states.size()
        qkv = self.query_key_value(hidden_states)
        qkv = qkv.view(bsz, q_len, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
        query_states, key_states, value_states = qkv.split(
            [self.num_heads, self.num_key_value_heads, self.num_key_value_heads], dim=-2
        )
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        query_states = self.query_layernorm(query_states)
        key_states = self.key_layernorm(key_states)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        if attention_mask.size() != (bsz, 1, q_len, key_states.shape[-2]):
            raise ValueError("Attention mask should be of size (bsz, 1, q_len, kv_len)")
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=self.is_causal and attention_mask is None and q_len > 1,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        return self.dense(attn_output)


class LLaDA2MoeDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attention = LLaDA2MoeSdpaAttention(config, layer_idx)
        if config.num_experts is not None and layer_idx >= config.first_k_dense_replace:
            self.mlp = LLaDA2MoeSparseMoeBlock(config, layer_idx)
        else:
            self.mlp = LLaDA2MoeMLP(config, config.intermediate_size)
        self.input_layernorm = LLaDA2MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LLaDA2MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, hidden_states, attention_mask, position_embeddings):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask, position_embeddings)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        return residual + hidden_states


class LLaDA2MoeModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LLaDA2MoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = LLaDA2MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LLaDA2MoeRotaryEmbedding(config)

    def forward(self, input_ids, *, attention_mask, position_ids, inputs_embeds=None):
        if inputs_embeds is None:
            ids = input_ids[..., 0] if input_ids.dim() == 3 else input_ids
            inputs_embeds = self.word_embeddings(ids)
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attention_mask, position_embeddings)
        return self.norm(hidden_states)


class LLaDA2MoeModelLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = LLaDA2MoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids,
        type_position_ids,
        *,
        attention_mask,
        infer_mmu,
        is_clean,
        position_ids,
        inputs_embeds=None,
    ):
        hidden_states = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        mask = type_position_ids.reshape(-1) == 3
        if infer_mmu and is_clean is not None and is_clean.numel() == mask.numel():
            mask = mask & (is_clean.reshape(-1) == 0)
        return self.lm_head(flat[mask])


def build_toy(dtype=torch.float64, *, seed=0, bias_scale=0.05, **changes):
    """Deterministic eval-mode toy, built without disturbing the global RNG."""
    previous = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        torch.set_default_dtype(dtype)
        try:
            model = LLaDA2MoeModelLM(ToyConfig(**changes))
        finally:
            torch.set_default_dtype(previous)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LLaDA2MoeRMSNorm):
                    module.weight.add_(0.1 * torch.randn_like(module.weight))
                elif isinstance(module, LLaDA2MoeGate):
                    module.expert_bias.copy_(bias_scale * torch.randn_like(module.expert_bias))
    return model.eval()


def bind(model, *, max_positions=768, runtime_id=RUNTIME_ID, specials=None, dtype=None):
    """Bind a toy as the strict U2 loader would, with a synthetic identity."""
    spec = LocalModelSpec(
        identity=RuntimeIdentity(runtime_id, PIN, DIGEST, VOCAB, EOA, MASK),
        special_token_ids=dict(SPECIALS if specials is None else specials),
        dtype=dtype or next(model.parameters()).dtype,
        device=torch.device("cpu"),
        max_position_embeddings=max_positions,
        prompt_vocab_size=PROMPT_VOCAB,
    )
    tokenizer = SimpleNamespace(
        verify_binding=lambda: None, vocab_size=PROMPT_VOCAB, tokenizer=object()
    )
    return BoundCheckpoint(model, spec, tokenizer, {"synthetic": "true"})


def projector(seed=1):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return U2ContinuousProjector()


def provenance(**changes):
    record = {
        **FEATURES,
        "source_revision": "synthetic-source-v1",
        "source_digest": "sha256:" + "3" * 64,
    }
    record.update(changes)
    return record


def prefix(sample_id, rows, *, valid=None, seed=0, dtype=torch.float32, **changes):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn((rows, 768), generator=generator, dtype=torch.float64).to(dtype)
    mask = torch.ones(rows, dtype=torch.bool) if valid is None else torch.tensor(valid)
    return ContinuousPrefixV1(sample_id, features, mask, provenance(**changes))


def sample(sample_id, context=(1, 2), answer=(5, 6, 7), *, add_boa=True):
    return DenoiseSample(
        sample_id,
        (
            TextTurn(tuple(context), kind="context"),
            TextTurn(tuple(answer), kind="answer", add_boa=add_boa),
        ),
    )


def additive_mask(allowed, dtype):
    """Independent additive form of a bool relation, as the source expects."""
    mask = torch.zeros((1, 1, *allowed.shape), dtype=dtype)
    return mask.masked_fill(~allowed[None, None], torch.finfo(dtype).min)


DTYPES = (torch.float64, torch.float32, torch.bfloat16)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def native(dtype=torch.float64, *, max_positions=768, config=SYNTHETIC, **changes):
    """Bind a fresh toy and return (forward, oracle); the oracle is an unbound copy."""
    model = build_toy(dtype, **changes)
    oracle = copy.deepcopy(model)
    return U2NativeForward(bind(model, max_positions=max_positions), config), oracle


def two_block_sample(sample_id):
    # The mask-topology tests' sample under the V=64 contract: one context row, two
    # noisy blocks of two rows, then the clean copies of those four rows.
    return DenoiseSample(
        sample_id,
        (TextTurn((1,), kind="context"), TextTurn((5, 6, 7, EOA), kind="answer")),
    )


def text_pack(*samples, seed=3, block_size=2, pad=0, contract=CONTRACT):
    """Compile a text pack, optionally with ``pad`` trailing batch-padding rows."""

    def build(pad_to_length=None):
        return compile_text_batch(
            samples,
            contract=contract,
            seed=seed,
            block_size=block_size,
            pad_to_length=pad_to_length,
        )

    text = build()
    return build(int(text.input_ids.shape[0]) + pad) if pad else text


def oracle_logits(oracle, batch, dtype, embeds=None):
    """Module forward on a native or text-batch layout; prefix rows need ``embeds``."""
    ids = batch.input_ids.clamp_min(0)
    if embeds is None and bool((batch.input_ids < 0).any()):
        raise AssertionError("prefix rows need explicit input embeddings")
    allowed = batch.allowed if hasattr(batch, "allowed") else batch.attention_allowed()
    with torch.no_grad():
        return oracle(
            ids[None, :, None].expand(1, -1, 8),
            batch.type_ids[None],
            attention_mask=additive_mask(allowed, dtype),
            infer_mmu=True,
            is_clean=batch.is_clean[None].long(),
            position_ids=batch.position_ids[None],
            inputs_embeds=embeds,
        )


def oracle_embeds(oracle, batch, projected):
    """Text rows from the oracle's word embeddings; prefix rows from ``projected``."""
    with torch.no_grad():
        embeds = oracle.model.word_embeddings(torch.where(batch.prefix_mask, PAD, batch.input_ids))
        embeds[batch.prefix_rows] = projected.to(embeds.dtype)
    return embeds[None]


def noisy_text_rows(batch):
    return (batch.valid_mask & (batch.type_ids == 3) & ~batch.is_clean).nonzero().flatten()


# Text-only forward and logits rows.


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_text_only_forward_equals_the_module_oracle(dtype):
    forward, oracle = native(dtype)
    text = text_pack(sample(0), sample(1, context=(3,), answer=(8, 9, 10, 11, EOA)), pad=2)
    batch = prepare_native_batch(text, {}, SYNTHETIC)
    out = forward.forward(batch, projector())
    expected = oracle_logits(oracle, text, dtype)
    assert out.logits.dtype == dtype and out.logits.shape == (expected.shape[0], VOCAB)
    assert torch.equal(out.logits.detach(), expected)
    # Every valid noisy type-3 row, masked or not, in row order and with no shift.
    assert torch.equal(out.rows, noisy_text_rows(text))
    assert torch.equal(out.labels, text.labels[out.rows])
    assert torch.equal(out.weights, text.loss_weights[out.rows])
    assert bool((out.labels == IGNORE_INDEX).any()) and bool((out.labels != IGNORE_INDEX).any())
    assert out.batch_digest == batch.digest and out.router_selections is None
    assert dict(out.binding) == dict(forward.binding)
    forward.verify_frozen(full=True)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_prefix_forward_equals_the_module_oracle_with_input_embeddings(dtype):
    forward, oracle = native(dtype)
    text = text_pack(sample(0), sample(1, answer=(8, 9, EOA)), sample(2), pad=3)
    first = prefix(0, 4, valid=[True, False, True, True], seed=4)
    third = prefix(2, 2, seed=5)
    batch = prepare_native_batch(text, {0: first, 1: None, 2: third}, SYNTHETIC)
    head = projector()
    out = forward.forward(batch, head)
    features = torch.cat([first.features[first.valid], third.features])
    with torch.no_grad():
        projected = head(features)
    expected = oracle_logits(oracle, batch, dtype, oracle_embeds(oracle, batch, projected))
    assert torch.equal(out.logits.detach(), expected)
    assert torch.equal(out.rows, noisy_text_rows(batch))
    assert not bool(batch.prefix_mask[out.rows].any())
    assert out.logits.requires_grad and out.logits.grad_fn is not None


def test_router_observation_matches_the_module_gate():
    forward, oracle = native()
    text = text_pack(sample(0), sample(1, answer=(8, 9, 10, EOA)))
    batch = prepare_native_batch(text, {1: prefix(1, 3, seed=2)}, SYNTHETIC)
    head = projector()
    seen = []
    handles = [
        layer.mlp.register_forward_hook(lambda _m, _i, out: seen.append(out[1][1]))
        for layer in oracle.model.layers
        if type(layer.mlp).__name__ == "LLaDA2MoeSparseMoeBlock"
    ]
    with torch.no_grad():
        projected = head(batch.prefix_features)
    oracle_logits(oracle, batch, torch.float64, oracle_embeds(oracle, batch, projected))
    for handle in handles:
        handle.remove()
    observed = forward.forward(batch, head, observe_routing=True)
    plain = forward.forward(batch, head)
    assert len(seen) == len(observed.router_selections) == 1
    assert observed.router_selections[0].shape == (1, batch.length, 2)
    assert torch.equal(observed.router_selections[0], seen[0])
    assert torch.equal(observed.logits, plain.logits)


def test_forward_requires_grad_mode_and_a_trainable_projector():
    forward, _ = native()
    batch = prepare_native_batch(text_pack(sample(0)), {0: prefix(0, 2)}, SYNTHETIC)
    head = projector()
    with torch.no_grad(), pytest.raises(RuntimeError, match="requires grad mode"):
        forward.forward(batch, head)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="requires grad mode"):
        forward.forward(batch, head)
    with pytest.raises(ValueError, match="boolean observe_routing"):
        forward.forward(batch, head, observe_routing=1)
    with pytest.raises(TypeError):
        forward.forward(batch, head, inputs_embeds=torch.zeros(1, batch.length, 2048))
    with pytest.raises(ValueError):
        forward.forward(batch, projector().requires_grad_(False))
    with pytest.raises(ValueError):
        forward.forward(batch, projector().double())
    forward.verify_frozen(full=True)


def test_forward_rejects_foreign_or_changed_batches():
    forward, _ = native(max_positions=16)
    text = text_pack(sample(0))
    batch = prepare_native_batch(text, {0: prefix(0, 2)}, SYNTHETIC)
    head = projector()
    other = NativeConfigV1(profile="synthetic", max_entries=3)
    with pytest.raises(ValueError, match="different native config"):
        forward.forward(prepare_native_batch(text, {0: prefix(0, 2)}, other), head)
    foreign = dataclasses.replace(CONTRACT, tokenizer_digest="sha256:" + "9" * 64)
    foreign_text = text_pack(sample(0), contract=foreign)
    with pytest.raises(ValueError, match="token contract differs"):
        forward.forward(prepare_native_batch(foreign_text, {}, SYNTHETIC), head)
    tampered = dataclasses.replace(batch, is_clean=~batch.is_clean)
    with pytest.raises(ValueError, match="native batch storage changed"):
        forward.forward(tampered, head)
    long_text = text_pack(sample(0), pad=16 - int(text.input_ids.shape[0]))
    with pytest.raises(ValueError, match="exceeds the bound context capacity"):
        forward.forward(prepare_native_batch(long_text, {0: prefix(0, 2)}, SYNTHETIC), head)
    forward.forward(batch, head)
    batch.loss_weights.mul_(2.0)
    with pytest.raises(ValueError, match="native batch storage changed"):
        forward.forward(batch, head)
    assert batch.mask_version == MASK_VERSION and batch.layout_version == LAYOUT_VERSION


# The native adapter on the canonical reference adapter.

TOKENS = SamplerTokens(
    boa=BOA, eoa=EOA, mask=MASK, vocab_size=VOCAB, prompt_vocab_size=PROMPT_VOCAB
)
WAIT = 30.0


def text_request(request_id="native-1", **changes):
    fields = {
        "request_id": request_id,
        "prompt_ids": (41, 42),
        "tokenizer_digest": DIGEST,
        "max_new_tokens": 5,
        "block_size": 3,
        "steps_per_block": 2,
    }
    fields.update(changes)
    return TextRequest(**fields)


def adapter_and_oracle(*, config=SYNTHETIC):
    """Bind a fresh FP64 toy; the oracle is an unbound copy, the head stays caller-owned."""
    model = build_toy()
    oracle = copy.deepcopy(model)
    head = projector()
    return U2NativeAdapter(bind(model), head, config, feature_identity=FEATURES), oracle, head


class OracleRuntime:
    """Module-form driver for a second canonical adapter: same loop, oracle forward."""

    def __init__(self, identity, oracle, projected):
        self.identity = identity
        self._oracle = oracle
        self._projected = projected

    def generate(self, request, control):
        return generate_blocks(
            request,
            control,
            self._step,
            tokens=TOKENS,
            prefix_rows=int(self._projected.shape[0]),
            capacity=768,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )

    def _step(self, inputs):
        ids = inputs.text_ids
        embeds = None
        if self._projected.shape[0]:
            text = self._oracle.model.word_embeddings(ids[0, :, 0])
            embeds = torch.cat([self._projected, text])[None]
        return self._oracle(
            ids,
            inputs.type_ids,
            attention_mask=inputs.attention_mask,
            infer_mmu=True,
            is_clean=inputs.is_clean,
            position_ids=inputs.position_ids,
            inputs_embeds=embeds,
        )


def oracle_result(adapter, oracle, head, request, pfx=None):
    """Run the same request through U2ReferenceAdapter over the module-form oracle."""
    with torch.no_grad():
        if pfx is None:
            projected = torch.zeros((0, 2048), dtype=torch.float64)
        else:
            projected = head(pfx.features[pfx.valid]).double()
    return U2ReferenceAdapter(OracleRuntime(adapter.identity, oracle, projected)).generate(request)


class Steps:
    """Stand-in for the adapter's native step: count calls, block or fail one call."""

    def __init__(self, monkeypatch, adapter, *, block=None, fail=None):
        self._forward = adapter._forward
        self._block, self._fail = block, fail
        self.calls = 0
        self.entered, self.release = threading.Event(), threading.Event()
        monkeypatch.setattr(adapter._forward, "_step", self)

    def __call__(self, projected, inputs):
        self.calls += 1
        if self.calls == self._block:
            self.entered.set()
            if not self.release.wait(WAIT):
                raise TimeoutError("the test never released the blocked step")
        if self.calls == self._fail:
            raise RuntimeError("synthetic native step failure")
        return U2NativeForward._step(self._forward, projected, inputs)


ADAPTER_CASES = {
    "text-only": ({}, None),
    "prefix": ({}, (4, [True, False, True, True])),
    "three-steps": ({"max_new_tokens": 6, "block_size": 2, "steps_per_block": 3}, (2, None)),
    "four-wide": (
        {"max_new_tokens": 7, "block_size": 4, "steps_per_block": 4, "seed": 11},
        (1, None),
    ),
    "budget": ({"max_model_calls": 3}, (3, None)),
}


@pytest.mark.parametrize("case", tuple(ADAPTER_CASES))
def test_adapter_equals_the_canonical_adapter_over_the_module_oracle(case, monkeypatch):
    changes, shape = ADAPTER_CASES[case]
    adapter, oracle, head = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    pfx = None if shape is None else prefix(0, shape[0], valid=shape[1], seed=8)
    request = text_request(**changes)
    result = adapter.generate(NativeRequestV1(request, pfx))
    assert result == oracle_result(adapter, oracle, head, request, pfx)
    assert result.identity == adapter.identity and result.usage.prompt_tokens == 2
    assert steps.calls == result.usage.observed_model_calls > 0
    if case == "budget":
        assert result.finish_reason == "budget" and steps.calls == 3
    else:
        assert result.finish_reason in ("length", "eoa") and result.error_code is None
    # Replay returns the cached object without model work; cancel is no new signal.
    assert adapter.generate(NativeRequestV1(request, pfx)) is result
    assert steps.calls == result.usage.observed_model_calls
    assert not adapter.cancel(request.request_id)


def test_adapter_identity_binds_an_owned_frozen_projector():
    adapter, _, head = adapter_and_oracle()
    first = adapter.generate(NativeRequestV1(text_request(), prefix(0, 3, seed=2)))
    runtime_id = adapter.identity.runtime_id
    assert runtime_id.startswith(f"{RUNTIME_ID}+prism_u2_native_functional_v1+projector-sha256:")
    assert first.identity == adapter.identity and head.linear.weight.requires_grad
    # The caller's projector is not the adapter's: later edits change nothing here.
    with torch.no_grad():
        head.linear.weight.add_(0.5)
    again = adapter.generate(NativeRequestV1(text_request("native-2"), prefix(0, 3, seed=2)))
    assert dataclasses.replace(again, request_id="native-1") == first
    changed = U2NativeAdapter(bind(build_toy()), head, SYNTHETIC, feature_identity=FEATURES)
    assert changed.identity.runtime_id != runtime_id
    assert changed.binding_digest != adapter.binding_digest
    hooked = projector()
    hooked.linear.register_forward_pre_hook(lambda _module, _inputs: None)
    with pytest.raises(ValueError, match="must not carry hooks"):
        U2NativeAdapter(bind(build_toy()), hooked, SYNTHETIC, feature_identity=FEATURES)
    broken = projector()
    with torch.no_grad():
        broken.linear.bias[0] = float("nan")
    with pytest.raises(ValueError, match="projector state is not finite"):
        U2NativeAdapter(bind(build_toy()), broken, SYNTHETIC, feature_identity=FEATURES)
    with pytest.raises(ValueError, match="requires U2ContinuousProjector"):
        U2NativeAdapter(
            bind(build_toy()), torch.nn.Linear(768, 2048), SYNTHETIC, feature_identity=FEATURES
        )
    partial = {key: value for key, value in FEATURES.items() if key != "codec_digest"}
    for identity in ({**FEATURES, "modality": "image"}, partial):
        with pytest.raises(ValueError, match="feature"):
            U2NativeAdapter(bind(build_toy()), projector(), SYNTHETIC, feature_identity=identity)


def test_replay_and_conflicts_resolve_before_model_work(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    pfx = prefix(0, 3, valid=[True, True, False], seed=2)
    result = adapter.generate(NativeRequestV1(text_request(), pfx))
    calls, record = steps.calls, adapter.native_provenance("native-1")
    # Identity is content, not object: equal bytes replay; invalid rows are never read.
    same = prefix(0, 3, valid=[True, True, False], seed=2)
    assert adapter.generate(NativeRequestV1(text_request(), same)) is result
    unread = ContinuousPrefixV1(0, pfx.features.clone(), pfx.valid, provenance())
    unread.features[2] += 1.0
    assert adapter.generate(NativeRequestV1(text_request(), unread)) is result
    conflicts = (
        prefix(0, 3, valid=[True, True, False], seed=3),
        prefix(0, 3, valid=[True, False, True], seed=2),
        prefix(0, 4, valid=[True, True, False, False], seed=2),
        prefix(1, 3, valid=[True, True, False], seed=2),
        prefix(0, 3, valid=[True, True, False], seed=2, source_digest="sha256:" + "5" * 64),
        None,
    )
    for changed in conflicts:
        with pytest.raises(RequestConflictError, match="different text or conditioning"):
            adapter.generate(NativeRequestV1(text_request(), changed))
    for changed in (text_request(prompt_ids=(41, 43)), text_request(seed=1)):
        with pytest.raises(RequestConflictError, match="different text or conditioning"):
            adapter.generate(NativeRequestV1(changed, pfx))
    assert steps.calls == calls and adapter.native_provenance("native-1") == record
    text_only = adapter.generate(NativeRequestV1(text_request("plain")))
    assert adapter.generate(NativeRequestV1(text_request("plain"))) is text_only
    with pytest.raises(RequestConflictError):
        adapter.generate(NativeRequestV1(text_request("plain"), pfx))


def test_entry_ledger_is_shared_and_never_evicts(monkeypatch):
    adapter, _, _ = adapter_and_oracle(config=NativeConfigV1(profile="synthetic", max_entries=2))
    first = adapter.generate(NativeRequestV1(text_request("a")))
    adapter.generate(NativeRequestV1(text_request("b"), prefix(0, 2)))
    steps = Steps(monkeypatch, adapter)
    reserved = adapter._reserved_bytes
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    for pfx in (None, prefix(0, 2, seed=1)):  # a full ledger rejects before any copy
        with pytest.raises(LedgerCapacityError, match="native binding ledger is full"):
            adapter.generate(NativeRequestV1(text_request("c"), pfx))
    assert adapter.native_provenance("c") is None and steps.calls == 0
    assert adapter._reserved_bytes == reserved and set(adapter._bindings) == {"a", "b"}
    assert adapter.generate(NativeRequestV1(text_request("a"))) is first


def test_prefix_byte_ledger_rejects_without_eviction(monkeypatch):
    admitted = admit_prefix(prefix(0, 2), SYNTHETIC)
    nbytes = admitted.nbytes
    assert nbytes == 2 * 768 * 4 + 2 * 8 + len(admitted.provenance_json)
    # Room for the retained snapshot plus one call's admission scratch.
    scratch = u2_native._scratch_nbytes(2, 4)
    config = NativeConfigV1(profile="synthetic", max_adapter_prefix_bytes=nbytes + scratch + 64)
    adapter, _, _ = adapter_and_oracle(config=config)
    first = adapter.generate(NativeRequestV1(text_request("a"), prefix(0, 2)))
    # A full ledger rejects before any feature byte is copied; a duplicate of an
    # admitted request streams a digest inside its scratch and never copies.
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    with pytest.raises(LedgerCapacityError, match="native prefix storage is full"):
        adapter.generate(NativeRequestV1(text_request("b"), prefix(0, 2, seed=1)))
    assert adapter.native_provenance("b") is None and adapter._reserved_bytes == nbytes
    assert adapter.generate(NativeRequestV1(text_request("a"), prefix(0, 2))) is first
    assert set(adapter._bindings) == {"a"} and adapter._reserved_bytes == nbytes
    # Text-only requests reserve no prefix bytes and still fit.
    assert adapter.generate(NativeRequestV1(text_request("c"))).error_code is None
    assert adapter._reserved_bytes == nbytes


def test_oversized_prefixes_are_rejected_before_any_copy(monkeypatch):
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    config = NativeConfigV1(profile="synthetic", max_request_prefix_bytes=4096)
    adapter, _, _ = adapter_and_oracle(config=config)
    with pytest.raises(ValueError, match="per-request storage bound"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    with pytest.raises(ValueError, match="1 to 273 physical rows"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 274)))
    with pytest.raises(ValueError, match="exceeds 64 KiB"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 1, note="x" * 70000)))
    assert adapter.native_provenance("native-1") is None and adapter._reserved_bytes == 0


def test_identical_concurrent_request_is_in_progress_and_keeps_the_binding(monkeypatch):
    adapter, oracle, head = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter, block=1)
    pfx = prefix(0, 3, seed=6)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(adapter.generate, NativeRequestV1(text_request(), pfx))
        try:
            assert steps.entered.wait(WAIT)
            with pytest.raises(RequestInProgressError):
                adapter.generate(NativeRequestV1(text_request(), prefix(0, 3, seed=6)))
            with pytest.raises(RequestConflictError):
                adapter.generate(NativeRequestV1(text_request(), prefix(0, 3, seed=7)))
            assert adapter.native_provenance("native-1")["accepted"]
        finally:
            steps.release.set()
        result = future.result(timeout=WAIT)
    assert result == oracle_result(adapter, oracle, head, text_request(), pfx)
    assert adapter.generate(NativeRequestV1(text_request(), pfx)) is result


def test_failed_admission_race_releases_the_binding_after_the_last_caller(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    canonical = adapter._reference.generate
    barrier = threading.Barrier(2, timeout=WAIT)

    def gated(request):
        barrier.wait()  # both callers hold the same reservation before either is rejected
        return canonical(request)

    monkeypatch.setattr(adapter._reference, "generate", gated)
    wrong = text_request(tokenizer_digest="sha256:" + "8" * 64)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(adapter.generate, NativeRequestV1(wrong, prefix(0, 2))) for _ in range(2)
        ]
        for future in futures:
            with pytest.raises(ValueError, match="tokenizer_digest"):
                future.result(timeout=WAIT)
    assert adapter.native_provenance("native-1") is None and adapter._reserved_bytes == 0
    monkeypatch.undo()
    steps = Steps(monkeypatch, adapter)
    accepted = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2, seed=9)))
    assert accepted.error_code is None and steps.calls > 0


def test_ambiguous_outcomes_keep_the_binding(monkeypatch):
    adapter, _, _ = adapter_and_oracle()

    def broken(_request):
        raise RuntimeError("synthetic canonical adapter failure")

    monkeypatch.setattr(adapter._reference, "generate", broken)
    with pytest.raises(RuntimeError, match="synthetic canonical"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    record = adapter.native_provenance("native-1")
    assert record["ambiguous"] and not record["accepted"]
    with pytest.raises(RequestConflictError):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2, seed=3)))
    with pytest.raises(RequestConflictError):
        adapter.generate(NativeRequestV1(text_request(prompt_ids=(43,)), prefix(0, 2)))


def test_cancellation_during_a_model_call_finalizes_a_cancelled_receipt(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter, block=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(adapter.generate, NativeRequestV1(text_request(), prefix(0, 2)))
        try:
            assert steps.entered.wait(WAIT)
            assert adapter.cancel("native-1")
            assert not adapter.cancel("native-1")
        finally:
            steps.release.set()
        cancelled = future.result(timeout=WAIT)
    assert cancelled.finish_reason == "cancelled" and cancelled.output_ids == ()
    assert steps.calls == cancelled.usage.observed_model_calls == 1
    assert adapter.native_provenance("native-1")["accepted"]


def test_step_failures_keep_only_committed_blocks(monkeypatch):
    adapter, oracle, head = adapter_and_oracle()
    reference = oracle_result(adapter, oracle, head, text_request(), prefix(0, 2))
    assert reference.usage.observed_model_calls >= 3 and len(reference.committed_block_ends) == 2
    steps = Steps(monkeypatch, adapter, fail=3)
    failed = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    assert failed.finish_reason == "error" and failed.error_code == "model_call_failed"
    assert failed.committed_block_ends == reference.committed_block_ends[:1]
    assert failed.output_ids == reference.output_ids[: reference.committed_block_ends[0]]
    assert steps.calls == failed.usage.observed_model_calls == 3 and not failed.usage.complete


def test_prompt_domain_is_checked_by_the_adapter_and_the_sampler(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    # Out of the identity vocabulary: rejected before a record, so no binding remains.
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        adapter.generate(NativeRequestV1(text_request("vocab", prompt_ids=(41, VOCAB))))
    assert adapter.native_provenance("vocab") is None
    # In the vocabulary but not the prompt domain: a terminal runtime error receipt.
    for request_id, prompt in (("domain", (41, PROMPT_VOCAB)), ("answer", (41, BOA))):
        result = adapter.generate(NativeRequestV1(text_request(request_id, prompt_ids=prompt)))
        assert result.finish_reason == "error" and result.error_code == "runtime_error"
        assert result.usage.observed_model_calls == 0
        assert adapter.native_provenance(request_id)["accepted"]
    assert steps.calls == 0


def test_native_provenance_links_the_request_prefix_and_projector():
    adapter, _, _ = adapter_and_oracle()
    pfx = prefix(7, 4, valid=[True, True, False, True], seed=2)
    result = adapter.generate(NativeRequestV1(text_request(), pfx))
    record = adapter.native_provenance("native-1")
    assert record["schema"] == "prism_u2_native_request_v1" and record["request_id"] == "native-1"
    assert record["runtime_id"] == adapter.identity.runtime_id == result.identity.runtime_id
    assert record["binding_digest"] == adapter.binding_digest
    assert record["projector_digest"] in record["runtime_id"]
    assert (record["prefix_sample_id"], record["prefix_rows"], record["prefix_physical_rows"]) == (
        7,
        3,
        4,
    )
    assert record["prefix_digest"] == admit_prefix(pfx, SYNTHETIC).digest
    assert record["prefix_provenance"] == provenance()
    assert record["accepted"] and not record["ambiguous"]
    assert record["request_digest"].startswith("sha256:") and result.usage.prompt_tokens == 2
    adapter.generate(NativeRequestV1(text_request("plain")))
    plain = adapter.native_provenance("plain")
    assert (plain["prefix_rows"], plain["prefix_digest"], plain["prefix_provenance"]) == (
        0,
        None,
        None,
    )
    assert plain["request_digest"] != record["request_digest"]
    assert adapter.native_provenance("unknown") is None


def test_request_prefixes_must_match_the_projector_feature_identity():
    adapter, _, _ = adapter_and_oracle()
    foreign = prefix(0, 2, encoder_digest="sha256:" + "4" * 64)
    with pytest.raises(ValueError, match="feature identity differs"):
        adapter.generate(NativeRequestV1(text_request(), foreign))
    with pytest.raises(ValueError, match="modality 'image' is not admitted"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2, modality="image")))
    with pytest.raises(ValueError, match="hidden states are not continuous prefixes"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2, modality="hidden_states")))
    with pytest.raises(ValueError, match="must be a NativeRequestV1"):
        adapter.generate(text_request())
    with pytest.raises(ValueError, match="one canonical TextRequest"):
        adapter.generate(NativeRequestV1(dataclasses.asdict(text_request())))
    assert adapter.native_provenance("native-1") is None and adapter._reserved_bytes == 0


def test_native_step_rejects_dual_ids_and_mismatched_metadata(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    forward = adapter._forward
    seen = []

    def record(projected, inputs):
        seen.append((projected, inputs))
        return U2NativeForward._step(forward, projected, inputs)

    monkeypatch.setattr(forward, "_step", record)
    adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    projected, inputs = seen[0]
    with torch.inference_mode():
        assert U2NativeForward._step(forward, projected, inputs).shape == (3, VOCAB)
        dual = inputs.text_ids.clone()
        dual[0, -1, 1] = 7
        # A prompt row posing as noisy while a block row poses as clean: same count.
        types, clean = inputs.type_ids.clone(), inputs.is_clean.clone()
        types[0, 2], clean[0, 2], clean[0, -1] = 3, 0, 1
        mask = inputs.attention_mask.float()
        cases = (
            (projected, dataclasses.replace(inputs, text_ids=dual), "identical IDs"),
            (projected[:1], inputs, "step prefix rows differ"),
            (projected, dataclasses.replace(inputs, attention_mask=mask), "does not match"),
            (projected, dataclasses.replace(inputs, type_ids=types, is_clean=clean), "block"),
            (projected, dataclasses.replace(inputs, block_rows=inputs.block_rows + 1), "block"),
        )
        for rows, changed, message in cases:
            with pytest.raises(ValueError, match=message):
                U2NativeForward._step(forward, rows, changed)


# Admission storage, the conservative context bound and frozen-byte checks.


class WatchedEvent(threading.Event):
    """An Event that records when a caller starts waiting on it."""

    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


class Interrupted(BaseException):
    """A non-Exception interruption inside a copy, as KeyboardInterrupt would be."""


def test_pending_snapshots_count_against_the_aggregate_bound(monkeypatch):
    nbytes = admit_prefix(prefix(0, 2), SYNTHETIC).nbytes
    cap = 2 * (nbytes + u2_native._scratch_nbytes(2, 4)) + 64  # two snapshots and scratch
    adapter, _, _ = adapter_and_oracle(
        config=NativeConfigV1(profile="synthetic", max_adapter_prefix_bytes=cap)
    )
    snapshot = u2_native._snapshot_prefix
    barrier = threading.Barrier(3, timeout=WAIT)
    charged = []

    def gated(*args):
        charged.append(adapter._reserved_bytes)
        if len(charged) > 2:
            raise AssertionError("a snapshot started beyond the aggregate bound")
        barrier.wait()  # both snapshots are charged and neither has finished
        barrier.wait()  # a third admission has been tried meanwhile
        return snapshot(*args)

    monkeypatch.setattr(u2_native, "_snapshot_prefix", gated)
    requests = [
        NativeRequestV1(text_request(name), prefix(0, 2, seed=seed))
        for name, seed in (("a", 1), ("b", 2))
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(adapter.generate, request) for request in requests]
        try:
            barrier.wait()
            assert adapter._reserved_bytes == 2 * nbytes and set(adapter._bindings) == {"a", "b"}
            assert adapter.native_provenance("a") is None and adapter.native_provenance("b") is None
            with pytest.raises(LedgerCapacityError, match="native prefix storage is full"):
                adapter.generate(NativeRequestV1(text_request("c"), prefix(0, 2, seed=3)))
            assert adapter._reserved_bytes == 2 * nbytes and set(adapter._bindings) == {"a", "b"}
        finally:
            barrier.wait()
        results = [future.result(timeout=WAIT) for future in futures]
    # Each copy began only after its own charge; the total never passed the bound.
    assert len(charged) == 2 and nbytes <= min(charged) and max(charged) == 2 * nbytes <= cap
    assert all(result.error_code is None for result in results)
    assert adapter._reserved_bytes == 2 * nbytes and set(adapter._bindings) == {"a", "b"}


def test_duplicates_of_a_pending_snapshot_wait_and_never_copy(monkeypatch):
    adapter, oracle, head = adapter_and_oracle()
    pfx = prefix(0, 3, seed=6)
    nbytes = admit_prefix(pfx, SYNTHETIC).nbytes
    steps = Steps(monkeypatch, adapter, block=1)
    snapshot = u2_native._snapshot_prefix
    copying, resume = threading.Event(), threading.Event()
    copies = []

    def gated(*args):
        copies.append(adapter._reserved_bytes)
        copying.set()
        if not resume.wait(WAIT):
            raise TimeoutError("the test never resumed the snapshot")
        return snapshot(*args)

    monkeypatch.setattr(u2_native, "_snapshot_prefix", gated)
    with ThreadPoolExecutor(max_workers=3) as pool:
        owner = pool.submit(adapter.generate, NativeRequestV1(text_request(), pfx))
        try:
            assert copying.wait(WAIT)
            pending = adapter._bindings["native-1"]
            assert not pending.ready.is_set() and adapter.native_provenance("native-1") is None
            pending.ready = WatchedEvent()
            # A different text or conditioning kind conflicts at once; a prefix of the
            # same request waits for the snapshot and then compares streamed digests.
            with pytest.raises(RequestConflictError):
                adapter.generate(NativeRequestV1(text_request(prompt_ids=(43,)), pfx))
            with pytest.raises(RequestConflictError):
                adapter.generate(NativeRequestV1(text_request()))
            same = pool.submit(
                adapter.generate, NativeRequestV1(text_request(), prefix(0, 3, seed=6))
            )
            assert pending.ready.waiting.wait(WAIT)
            other = pool.submit(
                adapter.generate, NativeRequestV1(text_request(), prefix(0, 3, seed=7))
            )
            resume.set()
            with pytest.raises(RequestConflictError):
                other.result(timeout=WAIT)
            # Either the owner or the duplicate runs; the other sees it in progress.
            done, running = wait((owner, same), timeout=WAIT, return_when=FIRST_COMPLETED)
            assert len(done) == len(running) == 1
            with pytest.raises(RequestInProgressError):
                done.pop().result()
            steps.release.set()
            result = running.pop().result(timeout=WAIT)
        finally:
            resume.set()
            steps.release.set()
    assert copies == [nbytes] and adapter._reserved_bytes == nbytes
    assert result == oracle_result(adapter, oracle, head, text_request(), pfx)
    assert adapter.generate(NativeRequestV1(text_request(), pfx)) is result
    assert copies == [nbytes] and set(adapter._bindings) == {"native-1"}
    assert steps.calls == result.usage.observed_model_calls


@pytest.mark.parametrize("error", (RuntimeError, Interrupted), ids=("error", "interrupt"))
def test_a_failed_snapshot_releases_its_charge_and_the_request_id(error, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    nbytes = admit_prefix(prefix(0, 2), SYNTHETIC).nbytes
    steps = Steps(monkeypatch, adapter)
    snapshot = u2_native._snapshot_prefix
    charged = []

    def broken(*_args):
        charged.append(adapter._reserved_bytes)
        raise error("synthetic snapshot failure")

    monkeypatch.setattr(u2_native, "_snapshot_prefix", broken)
    with pytest.raises(error, match="synthetic snapshot failure"):
        adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    assert charged == [nbytes] and adapter._reserved_bytes == 0 and adapter._bindings == {}
    assert adapter._reference._records == {} and adapter.native_provenance("native-1") is None
    assert steps.calls == 0
    monkeypatch.setattr(u2_native, "_snapshot_prefix", snapshot)
    retried = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    assert retried.error_code is None and steps.calls == retried.usage.observed_model_calls > 0
    assert adapter._reserved_bytes == nbytes and set(adapter._bindings) == {"native-1"}


def test_nonfinite_valid_rows_fail_the_copy_and_free_the_request_id(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    with pytest.raises(ValueError, match="valid prefix features must be finite"):
        adapter.generate(NativeRequestV1(text_request(), changed_prefix(features=nan_row(0))))
    assert adapter._reserved_bytes == 0 and adapter._bindings == {}
    assert adapter._reference._records == {} and steps.calls == 0
    assert adapter.generate(NativeRequestV1(text_request(), prefix(0, 3))).error_code is None


@pytest.mark.parametrize("error", (RuntimeError, Interrupted), ids=("error", "interrupt"))
def test_a_failed_duplicate_digest_leaves_the_binding_and_its_charge(error, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    first = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    binding, reserved = adapter._bindings["native-1"], adapter._reserved_bytes
    steps = Steps(monkeypatch, adapter)

    def broken(_plan):
        raise error("synthetic digest failure")

    with monkeypatch.context() as patch:
        patch.setattr(u2_native, "_snapshot_prefix", no_copy)
        patch.setattr(u2_native._PrefixPlan, "digest", broken)
        with pytest.raises(error, match="synthetic digest failure"):
            adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    assert adapter._bindings == {"native-1": binding} and binding.in_flight == 0
    assert adapter._reserved_bytes == reserved and steps.calls == 0
    assert adapter.generate(NativeRequestV1(text_request(), prefix(0, 2))) is first


class LiveStorage:
    """Live and peak bytes of new tensor storage that torch calls inside ``run`` create.

    A storage stays live until every tracked tensor or view of it is collected
    (weak finalizers), so tensors that a kept exception or Future still reaches
    keep counting. Torch function modes are per thread: each caller enters its own.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._storages = {}
        self.live = self.peak = 0

    def run(self, function, *args):
        with _Tracking(self):
            return function(*args)

    def add(self, tensor, inputs):
        storage = tensor.untyped_storage()
        pointer, nbytes = storage.data_ptr(), storage.nbytes()
        with self._lock:
            if nbytes == 0 or (pointer in inputs and pointer not in self._storages):
                return
            entry = self._storages.setdefault(pointer, [nbytes, 0])
            if entry[1] == 0:
                self.live += nbytes
                self.peak = max(self.peak, self.live)
            entry[1] += 1
        weakref.finalize(tensor, self._drop, pointer)

    def _drop(self, pointer):
        with self._lock:
            entry = self._storages[pointer]
            entry[1] -= 1
            if entry[1] == 0:
                del self._storages[pointer]
                self.live -= entry[0]


class _Tracking(torch.overrides.TorchFunctionMode):
    def __init__(self, ledger):
        super().__init__()
        self._ledger = ledger

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        inputs = {tensor.untyped_storage().data_ptr() for tensor in tensors_in((args, kwargs))}
        for tensor in tensors_in(result):
            self._ledger.add(tensor, inputs)
        return result


class GatedHashing:
    """``hashlib`` stand-in: the first feature chunk of each digest calls ``on_chunk``."""

    def __init__(self, on_chunk):
        self._on_chunk = on_chunk

    def sha256(self):
        return _GatedDigest(hashlib.sha256(), self._on_chunk)


class _GatedDigest:
    def __init__(self, digest, on_chunk):
        self._digest, self._on_chunk, self._first = digest, on_chunk, True

    def update(self, data):
        if self._first and not isinstance(data, bytes):  # a gathered or viewed row chunk
            self._first = False
            self._on_chunk()
        self._digest.update(data)

    def hexdigest(self):
        return self._digest.hexdigest()


def counted_releases(monkeypatch, adapter):
    released, release = [], adapter._release_scratch

    def counted(nbytes):
        released.append(nbytes)
        release(nbytes)

    monkeypatch.setattr(adapter, "_release_scratch", counted)
    return released


DUPLICATE_ENDINGS = {
    "conflict": (5, RequestConflictError),
    "error": (4, RuntimeError),
    "interrupt": (4, Interrupted),
}


@pytest.mark.parametrize("ending", tuple(DUPLICATE_ENDINGS))
def test_concurrent_duplicate_digests_stay_inside_the_aggregate_bound(ending, monkeypatch):
    seed, error = DUPLICATE_ENDINGS[ending]
    nbytes = admit_prefix(prefix(0, 2, seed=4), SYNTHETIC).nbytes
    scratch = u2_native._scratch_nbytes(2, 4)
    cap = nbytes + 2 * scratch + 64  # one retained snapshot and two live allowances
    config = NativeConfigV1(profile="synthetic", max_adapter_prefix_bytes=cap)
    adapter, _, _ = adapter_and_oracle(config=config)
    first = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2, seed=4)))
    binding, steps = adapter._bindings["native-1"], Steps(monkeypatch, adapter)
    released, live = counted_releases(monkeypatch, adapter), LiveStorage()
    barrier, stopping = threading.Barrier(3, timeout=WAIT), threading.local()

    def parked():
        barrier.wait()
        barrier.wait()
        if stopping.error is not None:  # the second caller stops mid-digest
            raise stopping.error(f"synthetic {ending} while digesting")

    def call(request, stop=None):
        stopping.error = stop
        return adapter.generate(request)

    same, second = (NativeRequestV1(text_request(), prefix(0, 2, seed=s)) for s in (4, seed))
    stop = None if ending == "conflict" else error
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(u2_native, "hashlib", GatedHashing(parked))
        futures = [pool.submit(live.run, call, same), pool.submit(live.run, call, second, stop)]
        try:
            barrier.wait()  # both duplicates hold a gathered chunk, outside the lock
            assert adapter._scratch_bytes == 2 * scratch and adapter._reserved_bytes == nbytes
            assert 2 * 2 * 768 * 4 <= live.live <= adapter._scratch_bytes
            assert adapter._reserved_bytes + adapter._scratch_bytes <= cap
            peak = live.peak
            # A third caller is refused at once, before it allocates or waits.
            with pytest.raises(LedgerCapacityError, match="native prefix storage is full"):
                live.run(call, same)
            assert live.peak == peak and adapter._scratch_bytes == 2 * scratch
        finally:
            barrier.wait()
        assert futures[0].result(timeout=WAIT) is first
        assert type(futures[1].exception(timeout=WAIT)) is error
        # The failed Future still holds its exception; no digest chunk outlives it,
        # and retained storage plus peak live scratch stayed inside the lowered cap.
        assert live.live == 0 and 0 < live.peak <= 2 * scratch and nbytes + live.peak <= cap
    assert released == [scratch, scratch] and adapter._scratch_bytes == 0
    assert adapter._reserved_bytes == nbytes and steps.calls == 0
    assert adapter._bindings == {"native-1": binding} and binding.in_flight == 0
    assert adapter.generate(same) is first


@pytest.mark.parametrize("error", (RuntimeError, Interrupted), ids=("error", "interrupt"))
def test_an_interrupted_duplicate_digest_frees_its_chunks_and_scratch_once(error, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    first = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    binding, reserved = adapter._bindings["native-1"], adapter._reserved_bytes
    steps, live = Steps(monkeypatch, adapter), LiveStorage()
    released = counted_releases(monkeypatch, adapter)

    def stop():
        raise error("synthetic digest interruption")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(u2_native, "hashlib", GatedHashing(stop))
        request = NativeRequestV1(text_request(), prefix(0, 2))
        caught = pool.submit(live.run, adapter.generate, request).exception(timeout=WAIT)
    # The gathered chunk existed when the digest stopped; the kept exception holds none.
    assert type(caught) is error and caught.__traceback__ is not None
    assert live.peak >= 2 * 768 * 4 and live.live == 0
    assert released == [u2_native._scratch_nbytes(2, 4)] and adapter._scratch_bytes == 0
    assert adapter._bindings == {"native-1": binding} and binding.in_flight == 0
    assert adapter._reserved_bytes == reserved and steps.calls == 0
    assert adapter.generate(NativeRequestV1(text_request(), prefix(0, 2))) is first


SNAPSHOT_FAILURES = {
    "nonfinite": (ValueError, "valid prefix features must be finite"),
    "digest-error": (RuntimeError, "synthetic snapshot interruption"),
    "digest-interrupt": (Interrupted, "synthetic snapshot interruption"),
    "size-mismatch": (ValueError, "prefix storage changed during admission"),
}


@pytest.mark.parametrize("failure", tuple(SNAPSHOT_FAILURES))
def test_failed_snapshots_free_their_tensors_before_their_charge(failure, monkeypatch):
    error, message = SNAPSHOT_FAILURES[failure]
    adapter, _, _ = adapter_and_oracle()
    kept = adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2)))
    held, reserved = adapter._bindings["kept"], adapter._reserved_bytes
    steps, live, freed = Steps(monkeypatch, adapter), LiveStorage(), []

    class Bindings(dict):
        def __delitem__(self, key):
            freed.append((key, live.live))  # tracked bytes still live as the ID is freed
            super().__delitem__(key)

    def stop():
        raise error(message)

    snapshot = u2_native._snapshot_prefix

    def resized(*args):
        real = snapshot(*args)
        return dataclasses.replace(real, provenance_json=real.provenance_json + " ")

    adapter._bindings = Bindings(adapter._bindings)
    features = nan_row(1) if failure == "nonfinite" else prefix(0, 3).features
    futures = []
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        if failure.startswith("digest"):
            patch.setattr(u2_native, "hashlib", GatedHashing(stop))
        elif failure == "size-mismatch":
            patch.setattr(u2_native, "_snapshot_prefix", resized)
        for _ in range(3):  # every failed Future, with its exception, stays alive
            request = NativeRequestV1(text_request(), changed_prefix(features=features))
            futures.append(pool.submit(live.run, adapter.generate, request))
            assert type(futures[-1].exception(timeout=WAIT)) is error
            assert live.live == 0 and adapter._scratch_bytes == 0
            assert adapter._reserved_bytes == reserved and set(adapter._bindings) == {"kept"}
    for future in futures:  # diagnostics survive the cleared frames
        caught = future.exception()
        assert str(caught) == message and caught.__traceback__ is not None
        assert "_fill" in {frame.name for frame in traceback.extract_tb(caught.__traceback__)}
    # Each failed copy was real (3 rows of 768 FP32 values). When its ID and charge
    # were freed, only the 3-byte validity copy (admission scratch) was still live.
    assert live.peak >= 3 * 768 * 4 and freed == [("native-1", 3)] * 3
    assert steps.calls == 0 and adapter.native_provenance("native-1") is None
    retried = adapter.generate(NativeRequestV1(text_request(), prefix(0, 3)))
    assert retried.error_code is None and adapter._bindings["kept"] is held
    assert adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2))) is kept


# Provenance is sized exactly before any text is built, content checks copy no
# value, and a rejected snapshot ends before its charge and ID are released.

MAX_PROVENANCE = u2_native.MAX_PROVENANCE_BYTES
ESCAPES = {  # one character of each canonical width: 1, 2, 6, 6, 6 and 12 bytes
    "ascii": "x",
    "short": "\n",
    "control": "\x01",
    "bmp": "\u00e9",
    "surrogate": "\ud800",
    "astral": "\U0001f600",
}
WRONG_DIGEST = {"tokenizer_digest": "sha256:" + "8" * 64}


def canonical_json(value):
    """The canonical encoding, written independently of the adapter's helpers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sized_provenance(kind, size, *, keys=0, **changes):
    """Valid provenance whose canonical JSON is exactly ``size`` bytes.

    The note is ``kind`` characters padded with ASCII; ``keys`` extra short
    keys each hold one ``kind`` character.
    """
    unit = ESCAPES[kind]
    extra = {f"{unit}{index:03d}": unit for index in range(keys)}
    record = provenance(**extra, **changes, note="")
    count, pad = divmod(size - len(canonical_json(record)), len(canonical_json(unit)) - 2)
    record["note"] = unit * count + "x" * pad
    assert len(canonical_json(record)) == size
    return record


@contextlib.contextmanager
def traced():
    """Peak Python allocations above the starting level (torch storage is not traced)."""
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    memory = SimpleNamespace(peak=0)
    try:
        yield memory
    finally:
        memory.peak = tracemalloc.get_traced_memory()[1] - base
        if started:
            tracemalloc.stop()


def test_canonical_sizes_equal_the_encoded_lengths_for_every_character():
    astral = (0x10000, 0x1F600, 0x10FFFF, *range(0x10000, 0x110000, 4093))
    for code in (*range(0x10000), *astral):
        assert u2_native._json_string_size(chr(code)) == len(json.dumps(chr(code))), hex(code)
    rng = random.Random(7)
    pool = [chr(code) for code in (*range(0x80), 0xA0, 0x2028, 0xD800, 0xDFFF, 0xFFFF, *astral)]
    records = [{}, {"": ""}, provenance(), {"\ud83d": "\ude00", "\ud83d\ude00": "\U0001f600"}]
    for _ in range(200):
        records.append(
            {
                "".join(rng.choices(pool, k=rng.randrange(6))): "".join(
                    rng.choices(pool, k=rng.randrange(60))
                )
                for _ in range(rng.randrange(1, 9))
            }
        )
    for record in records:
        text = u2_native._canonical(record)
        assert text == canonical_json(record) and u2_native._canonical_size(record) == len(text)


def test_bounded_content_checks_equal_their_whole_value_forms():
    pairs = (
        ("abc", "abc"),
        ("abc", "abd"),
        ("", ""),
        ("\ud83d\ude00", "\U0001f600"),  # a parse merges an escaped surrogate pair
        ("\U0001f600", "\ud83d\ude00"),
        ("\ud83d", "\ud83d"),
        ("\ud83d\ude00" * 256, "\U0001f600" * 256),
        ("x" * 512, "x" * 256),
        ("x" * 513, "x" * 256),
    )
    for provided, expected in pairs:
        parsed = json.loads(canonical_json(provided)) == expected
        assert u2_native._round_trips_to(provided, expected) == parsed, ascii(provided)
    rng = random.Random(11)
    letters = "hidenHIDENx\u0130\u03a3\u212a\u00e9"
    texts = ["", "hidden", "HIDDEN", "h\u0130dden", "\u03a3hidden\u03a3", "hidde\u212an"]
    texts += ["x" * offset + "HiDdEn" for offset in range(240, 530)]  # across windows
    for _ in range(300):
        chars = rng.choices(letters, k=rng.randrange(700))
        if rng.random() < 0.5:  # one "hidden" in random case at a random offset
            at = rng.randrange(len(chars) + 1)
            chars[at:at] = [rng.choice((c, c.upper())) for c in "hidden"]
        texts.append("".join(chars))
    for text in texts:
        assert u2_native._mentions_hidden(text) == ("hidden" in text.lower()), ascii(text)


def oversized_provenance(kind):
    if kind == "reviewed":  # the reviewers' case: 60,000 emoji, 720,000 canonical bytes
        return provenance(note="\U0001f600" * 60000)
    if kind == "keys":  # 300 short keys with escaped values, then an escaped note
        return sized_provenance("control", MAX_PROVENANCE + 1, keys=300)
    return sized_provenance(kind, MAX_PROVENANCE + 1)  # one byte over, by its exact size


@pytest.mark.parametrize("kind", ("reviewed", *ESCAPES, "keys"))
def test_escaped_oversized_provenance_is_rejected_before_any_text_is_built(kind, monkeypatch):
    request = NativeRequestV1(text_request(), changed_prefix(provenance=oversized_provenance(kind)))
    config = NativeConfigV1(profile="synthetic", max_adapter_prefix_bytes=400_000)
    adapter, _, _ = adapter_and_oracle(config=config)
    kept = adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2)))
    held, reserved = adapter._bindings["kept"], adapter._reserved_bytes
    steps, live = Steps(monkeypatch, adapter), LiveStorage()
    released, built, canonical = counted_releases(monkeypatch, adapter), [], u2_native._canonical

    def counted(value):
        built.append(type(value).__name__)
        return canonical(value)

    with monkeypatch.context() as patch:
        patch.setattr(u2_native, "_canonical", counted)
        with traced() as memory, pytest.raises(ValueError, match="provenance exceeds 64 KiB"):
            live.run(adapter.generate, request)
    # No canonical text, escaped copy, tensor or record was made for the request.
    assert built == [] and memory.peak < MAX_PROVENANCE and live.peak == 0
    assert released == [u2_native._scratch_nbytes(3, 4)] and adapter._scratch_bytes == 0
    assert adapter._bindings == {"kept": held} and adapter._reserved_bytes == reserved
    assert steps.calls == 0 and adapter.native_provenance("native-1") is None
    assert adapter.generate(NativeRequestV1(text_request(), prefix(0, 3))).error_code is None
    assert adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2))) is kept


@pytest.mark.parametrize("kind", (*ESCAPES, "keys"))
def test_provenance_of_exactly_64_kib_is_admitted_and_one_byte_more_is_not(kind):
    unit, keys = ("control", 300) if kind == "keys" else (kind, 0)
    exact = sized_provenance(unit, MAX_PROVENANCE, keys=keys)
    admitted = admit_prefix(changed_prefix(provenance=exact), SYNTHETIC)
    assert admitted.provenance_json == canonical_json(exact)
    assert len(admitted.provenance_json) == MAX_PROVENANCE
    assert json.loads(admitted.provenance_json) == exact
    over = {**exact, "note": exact["note"] + "x"}
    with pytest.raises(ValueError, match="provenance exceeds 64 KiB"):
        admit_prefix(changed_prefix(provenance=over), SYNTHETIC)


@pytest.mark.parametrize("kind", ("ascii", "astral", "mixed", "keys"))
def test_a_64_kib_provenance_stays_inside_the_scratch_allowance(kind, monkeypatch):
    unit, keys = {"keys": ("control", 300), "mixed": ("ascii", 0)}.get(kind, (kind, 0))
    record = sized_provenance(unit, MAX_PROVENANCE, keys=keys)
    if kind == "mixed":  # one emoji stores the caller's whole note at 4 bytes a character
        record["note"] = "\U0001f600" + record["note"][12:]
    assert len(canonical_json(record)) == MAX_PROVENANCE
    adapter, _, _ = adapter_and_oracle()
    steps, live = Steps(monkeypatch, adapter), LiveStorage()
    released = counted_releases(monkeypatch, adapter)
    # Rejected by the canonical adapter after the snapshot, so every admission step ran.
    request = NativeRequestV1(text_request(**WRONG_DIGEST), changed_prefix(provenance=record))
    with traced() as memory, pytest.raises(ValueError, match="tokenizer_digest"):
        live.run(adapter.generate, request)
    # The 64 KiB text was built; the encoder's pieces and output, the text and its
    # hashed bytes stayed inside the four 64 KiB payloads of the scratch allowance.
    assert MAX_PROVENANCE < memory.peak <= 4 * MAX_PROVENANCE + 1024
    assert released == [u2_native._scratch_nbytes(3, 4)] and adapter._scratch_bytes == 0
    assert live.live == 0 and adapter._reserved_bytes == 0 and adapter._bindings == {}
    assert steps.calls == 0


def test_long_modalities_are_checked_and_quoted_in_bounded_pieces():
    # 60,009 characters, one of them non-ASCII: lowering all of it at once takes 720 KB.
    long = "spectrum\u00e9" + "x" * 60000
    unknown, states = (
        changed_prefix(provenance=provenance(modality=value))
        for value in (long, "x" * 30000 + "\u00e9HIDDEN")
    )
    with traced() as memory, pytest.raises(ValueError, match="is not admitted") as caught:
        admit_prefix(unknown, SYNTHETIC)
    assert memory.peak < MAX_PROVENANCE
    assert str(caught.value) == f"prefix modality {long[:64]!r}... is not admitted"
    with traced() as memory, pytest.raises(ValueError, match="hidden states are not"):
        admit_prefix(states, SYNTHETIC)
    assert memory.peak < MAX_PROVENANCE


def test_feature_identity_is_compared_as_parsed_without_parsing_the_record(monkeypatch):
    identity = {**FEATURES, "codec_revision": "codec-\U0001f600"}
    adapter = U2NativeAdapter(bind(build_toy()), projector(), SYNTHETIC, feature_identity=identity)
    steps, parsed, results = Steps(monkeypatch, adapter), [], {}

    def loads(text):
        parsed.append(len(text))
        return json.loads(text)

    cases = {"pair": "codec-\ud83d\ude00", "emoji": "codec-\U0001f600", "lone": "codec-\ud83d"}
    with monkeypatch.context() as patch:
        patch.setattr(u2_native, "json", SimpleNamespace(dumps=json.dumps, loads=loads))
        for name, revision in cases.items():
            record = sized_provenance("astral", MAX_PROVENANCE, codec_revision=revision)
            request = NativeRequestV1(text_request(name), changed_prefix(provenance=record))
            try:
                results[name] = adapter.generate(request).error_code
            except ValueError as error:
                results[name] = str(error)
    # An escaped surrogate pair parses to the projector's emoji, as the whole record
    # would; each comparison parsed one short value, never the 64 KiB record.
    differs = "prefix feature identity differs from the adapter projector"
    assert results == {"pair": None, "emoji": None, "lone": differs}
    assert len(parsed) == 5 + 5 + 4 and max(parsed) < 100 and steps.calls > 0


REJECTED_AFTER_SNAPSHOT = {
    "tokenizer": (WRONG_DIGEST, "tokenizer_digest"),
    "vocabulary": ({"prompt_ids": (41, VOCAB)}, "out-of-vocabulary"),
}


def recorded_snapshots(monkeypatch):
    """Weak references to the features of every snapshot that admission makes."""
    snapshots, snapshot = [], u2_native._snapshot_prefix

    def recorded(*args):
        admitted = snapshot(*args)
        snapshots.append(weakref.ref(admitted.features))
        return admitted

    monkeypatch.setattr(u2_native, "_snapshot_prefix", recorded)
    return snapshots


class ReleaseLog(dict):
    """Bindings that record, as an ID is freed, what its binding and storage still hold."""

    def __init__(self, bindings, live):
        super().__init__(bindings)
        self.live, self.freed = live, []

    def __delitem__(self, key):
        binding = self[key]
        self.freed.append((key, binding.prefix is None, binding.in_flight, self.live.live))
        super().__delitem__(key)


def frame_locals(exc, name):
    """Locals of the outermost frame of ``name`` in an exception's traceback."""
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name == name:
            return tb.tb_frame.f_locals
        tb = tb.tb_next
    raise AssertionError(f"{name} is not in the traceback")


@pytest.mark.parametrize("case", tuple(REJECTED_AFTER_SNAPSHOT))
def test_rejected_snapshots_end_before_their_charge_and_id(case, monkeypatch):
    changes, message = REJECTED_AFTER_SNAPSHOT[case]
    adapter, _, _ = adapter_and_oracle()
    kept = adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2)))
    held, reserved = adapter._bindings["kept"], adapter._reserved_bytes
    steps, live = Steps(monkeypatch, adapter), LiveStorage()
    log = adapter._bindings = ReleaseLog(adapter._bindings, live)
    snapshots, futures = recorded_snapshots(monkeypatch), []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for seed in range(3):  # every rejected Future, with its exception, stays alive
            request = NativeRequestV1(text_request(**changes), prefix(0, 3, seed=seed))
            futures.append(pool.submit(live.run, adapter.generate, request))
            caught = futures[-1].exception(timeout=WAIT)
            assert type(caught) is ValueError and message in str(caught)
            assert live.live == 0 and adapter._scratch_bytes == 0
            assert adapter._reserved_bytes == reserved and set(adapter._bindings) == {"kept"}
    # Each snapshot was real (3 rows of 768 FP32 values) and had ended when its ID
    # and charge were freed; each kept exception reaches its binding, not the copy.
    assert live.peak >= 3 * 768 * 4 and log.freed == [("native-1", True, 0, 0)] * 3
    assert len(snapshots) == 3 and all(ref() is None for ref in snapshots)
    for future in futures:
        binding = frame_locals(future.exception(), "generate")["binding"]
        assert binding.prefix is None and binding.nbytes > 3 * 768 * 4
    assert steps.calls == 0 and adapter.native_provenance("native-1") is None
    retried = adapter.generate(NativeRequestV1(text_request(), prefix(0, 3)))
    assert retried.error_code is None and adapter._bindings["kept"] is held
    assert adapter.generate(NativeRequestV1(text_request("kept"), prefix(1, 2))) is kept


def test_a_joined_rejection_frees_its_snapshot_with_the_last_caller(monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    canonical, barrier = adapter._reference.generate, threading.Barrier(2, timeout=WAIT)

    def gated(request):
        barrier.wait()  # both callers hold the binding before either is rejected
        return canonical(request)

    live = LiveStorage()
    log = adapter._bindings = ReleaseLog({}, live)
    snapshots = recorded_snapshots(monkeypatch)
    monkeypatch.setattr(adapter._reference, "generate", gated)
    request = NativeRequestV1(text_request(**WRONG_DIGEST), prefix(0, 3))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(live.run, adapter.generate, request) for _ in range(2)]
        errors = [future.exception(timeout=WAIT) for future in futures]
    assert all(type(error) is ValueError and "tokenizer_digest" in str(error) for error in errors)
    # One snapshot, joined by the second caller, freed once by the last caller before
    # its charge; both kept exceptions still reach the binding, but not the copy.
    first, second = (frame_locals(error, "generate")["binding"] for error in errors)
    assert first is second and first.prefix is None and first.in_flight == 0
    assert len(snapshots) == 1 and snapshots[0]() is None and live.live == 0
    assert log.freed == [("native-1", True, 0, 0)] and adapter._reserved_bytes == 0


def test_rejected_fp64_snapshots_do_not_accumulate_under_a_lowered_cap(monkeypatch):
    nbytes = admit_prefix(prefix(0, 273, dtype=torch.float64), SYNTHETIC).nbytes
    scratch = u2_native._scratch_nbytes(273, 8)
    cap = 3 * 2**20  # one 273-row FP64 snapshot and its scratch fit; two snapshots do not
    assert nbytes + scratch <= cap < 2 * nbytes
    config = NativeConfigV1(profile="synthetic", max_adapter_prefix_bytes=cap)
    adapter, _, _ = adapter_and_oracle(config=config)
    steps, live, futures = Steps(monkeypatch, adapter), LiveStorage(), []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for seed in range(4):  # every rejected Future, with its exception, stays alive
            pfx = prefix(0, 273, seed=seed, dtype=torch.float64)
            request = NativeRequestV1(text_request(**WRONG_DIGEST), pfx)
            futures.append(pool.submit(live.run, adapter.generate, request))
            assert type(futures[-1].exception(timeout=WAIT)) is ValueError
            assert live.live == 0 and adapter._reserved_bytes == adapter._scratch_bytes == 0
    # Each copy was real and ended with its charge: live storage never held two.
    assert 273 * 768 * 8 <= live.peak <= nbytes + scratch
    assert steps.calls == 0 and adapter._bindings == {}


@pytest.mark.parametrize("rows", (273, 0), ids=("prefix", "text-only"))
def test_the_conservative_length_is_checked_before_any_copy_charge_or_record(rows, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    project, snapshot = u2_native._project, u2_native._snapshot_prefix
    projected = []

    def spy(*args):
        projected.append(args)
        return project(*args)

    monkeypatch.setattr(u2_native, "_project", spy)
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    pfx = prefix(0, rows) if rows else None
    fits = 768 - rows - 1 - 128  # prompt IDs that exactly fill 768 positions: 366 or 639
    over = text_request(prompt_ids=(41,) * (fits + 1), max_new_tokens=128)
    message = "requested sequence of 769 positions exceeds the admitted context capacity of 768"
    with pytest.raises(ValueError, match=message):
        adapter.generate(NativeRequestV1(over, pfx))
    assert adapter._reserved_bytes == 0 and adapter._bindings == {}
    assert adapter._reference._records == {} and adapter.native_provenance("native-1") is None
    assert steps.calls == 0 and projected == []
    # The corrected request reuses the ID; one budgeted call shows the bound runs.
    monkeypatch.setattr(u2_native, "_snapshot_prefix", snapshot)
    exact = text_request(prompt_ids=(41,) * fits, max_new_tokens=128, max_model_calls=1)
    result = adapter.generate(NativeRequestV1(exact, pfx))
    assert result.finish_reason == "budget" and result.error_code is None
    assert steps.calls == 1 and len(projected) == (1 if rows else 0)


@pytest.mark.parametrize("lowered", ("model", "config"))
def test_lowered_capacities_bound_admission_the_same_way(lowered, monkeypatch):
    if lowered == "model":
        bound, config = bind(build_toy(), max_positions=40), SYNTHETIC
    else:
        bound, config = bind(build_toy()), NativeConfigV1(profile="synthetic", max_positions=40)
    adapter = U2NativeAdapter(bound, projector(), config, feature_identity=FEATURES)
    assert adapter._forward.capacity == 40
    steps = Steps(monkeypatch, adapter)
    snapshot = u2_native._snapshot_prefix
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    with pytest.raises(
        ValueError, match="41 positions exceeds the admitted context capacity of 40"
    ):
        adapter.generate(NativeRequestV1(text_request(prompt_ids=(41,) * 31), prefix(0, 4)))
    assert adapter._bindings == {} and adapter._reserved_bytes == 0 and steps.calls == 0
    monkeypatch.setattr(u2_native, "_snapshot_prefix", snapshot)
    fits = text_request(prompt_ids=(41,) * 30, max_model_calls=1)
    assert adapter.generate(NativeRequestV1(fits, prefix(0, 4))).finish_reason == "budget"
    assert steps.calls == 1


FROZEN = ("model", "projector", "prefix")


def alias(adapter, target):
    """A writable NumPy view of one frozen tensor; its edits bypass version counters."""
    if target == "model":
        tensor = adapter._forward._bound.model.lm_head.weight
    elif target == "projector":
        tensor = adapter._projector.linear.weight
    else:
        tensor = adapter._bindings["native-1"].prefix.features
    return tensor.detach().numpy()


@pytest.mark.parametrize("target", FROZEN)
def test_frozen_bytes_are_rehashed_before_inference_consumes_a_binding(target, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps = Steps(monkeypatch, adapter)
    project, canonical = u2_native._project, adapter._reference.generate
    projected = []

    def spy(*args):
        projected.append(args)
        return project(*args)

    def changed_then_run(request):
        alias(adapter, target)[0, 0] += 1.0  # after admission, before the runtime entry
        return canonical(request)

    monkeypatch.setattr(u2_native, "_project", spy)
    monkeypatch.setattr(adapter._reference, "generate", changed_then_run)
    result = adapter.generate(NativeRequestV1(text_request(), prefix(0, 2)))
    assert (result.finish_reason, result.error_code) == ("error", "runtime_error")
    assert result.output_ids == () and steps.calls == result.usage.observed_model_calls == 0
    assert projected == [] and adapter.native_provenance("native-1")["accepted"]
    monkeypatch.setattr(adapter._reference, "generate", canonical)
    assert adapter.generate(NativeRequestV1(text_request(), prefix(0, 2))) is result


class Mutating(Steps):
    """Native steps that edit one frozen tensor through a NumPy alias after call one."""

    def __init__(self, monkeypatch, adapter, target, **options):
        super().__init__(monkeypatch, adapter, **options)
        self._adapter, self._target = adapter, target

    def __call__(self, projected, inputs):
        logits = super().__call__(projected, inputs)
        if self.calls == 1 and self._target is not None:
            alias(self._adapter, self._target)[0, 0] += 1.0
        return logits


EXITS = {
    "complete": ({}, {}, ("length", "eoa"), None),
    "budget": ({"max_model_calls": 1}, {}, ("budget",), None),
    "cancelled": ({}, {"block": 1}, ("cancelled",), None),
    "error": ({}, {"fail": 2}, ("error",), "model_call_failed"),
}


@pytest.mark.parametrize("target", (None, *FROZEN), ids=("unchanged", *FROZEN))
@pytest.mark.parametrize("stop", tuple(EXITS))
def test_every_exit_rehashes_frozen_bytes_before_its_receipt(stop, target, monkeypatch):
    changes, options, finishes, code = EXITS[stop]
    adapter, _, _ = adapter_and_oracle()
    steps = Mutating(monkeypatch, adapter, target, **options)
    forward, fulls = adapter._forward, []
    verify = forward.verify_frozen

    def recorded(*, full=False):
        fulls.append(full)
        verify(full=full)

    monkeypatch.setattr(forward, "verify_frozen", recorded)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            adapter.generate, NativeRequestV1(text_request(**changes), prefix(0, 2))
        )
        try:
            if stop == "cancelled":
                assert steps.entered.wait(WAIT) and adapter.cancel("native-1")
        finally:
            steps.release.set()
        result = future.result(timeout=WAIT)
    # Two full re-hashes bracket inference; the per-call checks between them are cheap.
    assert fulls[0] and fulls[-1] and fulls.count(True) == 2
    assert steps.calls == result.usage.observed_model_calls
    if target is None:
        assert result.finish_reason in finishes and result.error_code == code
    else:
        assert result.finish_reason == "error" and not result.usage.complete
        assert result.error_code == (code or "runtime_error")


def full_checks(monkeypatch, adapter):
    """Record every full model, projector and prefix re-hash as (name, passed)."""
    records = []

    def spy(name, check):
        def checked(*args, full=False):
            if full:
                try:
                    check(*args, full=True)
                except Exception:
                    records.append((name, False))
                    raise
                records.append((name, True))
            else:
                check(*args)

        return checked

    forward = adapter._forward
    monkeypatch.setattr(forward, "verify_frozen", spy("model", forward.verify_frozen))
    monkeypatch.setattr(adapter, "_verify_projector", spy("projector", adapter._verify_projector))
    verify = spy("prefix", u2_native.AdmittedPrefix.verify)
    monkeypatch.setattr(u2_native.AdmittedPrefix, "verify", verify)
    return records


def expected_full_checks(target):
    """The entry check, then the completion check up to its first failing re-hash."""
    entry = [(name, True) for name in FROZEN]
    if target is None:
        return entry * 2
    return entry + entry[: FROZEN.index(target)] + [(target, False)]


@pytest.mark.parametrize("target", (None, *FROZEN), ids=("unchanged", *FROZEN))
@pytest.mark.parametrize("error", (RuntimeError, Interrupted), ids=("error", "interrupt"))
@pytest.mark.parametrize("stage", ("projection", "conversion"))
def test_projection_failures_end_with_the_completion_check(stage, error, target, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    steps, records = Steps(monkeypatch, adapter), full_checks(monkeypatch, adapter)
    raised, project = error(f"synthetic {stage} failure"), u2_native._project

    class Unconvertible:
        def to(self, *_args, **_kwargs):
            raise raised

    def failing(*args):
        if target is not None:
            alias(adapter, target)[0, 0] += 1.0  # after the entry check
        if stage == "projection":
            raise raised
        project(*args)  # the real projection runs; casting its output fails
        return Unconvertible()

    monkeypatch.setattr(u2_native, "_project", failing)
    request = NativeRequestV1(text_request(), prefix(0, 2))
    if error is Interrupted:
        with pytest.raises(Interrupted) as caught:
            adapter.generate(request)
        # Unchanged object; a failed completion check only adds a note.
        assert caught.value is raised
        notes = [note.split(":")[0] for note in getattr(raised, "__notes__", ())]
        assert notes == ([] if target is None else ["native completion check failed"])
        result = adapter.generate(request)  # the canonical receipt was cached
        assert result.error_code == "runtime_interrupted"
    else:
        result = adapter.generate(request)
        assert result.error_code == "runtime_error"
    assert records == expected_full_checks(target)
    assert result.finish_reason == "error" and result.output_ids == ()
    assert steps.calls == result.usage.observed_model_calls == 0
    assert "native-1" in adapter._bindings and adapter.native_provenance("native-1")["accepted"]
    assert adapter.generate(request) is result and steps.calls == 0


class Interrupting(Steps):
    """A native step that edits one frozen tensor, then is interrupted."""

    def __init__(self, monkeypatch, adapter, target, raised):
        super().__init__(monkeypatch, adapter)
        self._adapter, self._target, self._raised = adapter, target, raised

    def __call__(self, projected, inputs):
        self.calls += 1
        if self._target is not None:
            alias(self._adapter, self._target)[0, 0] += 1.0
        raise self._raised


@pytest.mark.parametrize("target", (None, *FROZEN), ids=("unchanged", *FROZEN))
def test_an_interrupted_model_step_ends_with_the_completion_check(target, monkeypatch):
    adapter, _, _ = adapter_and_oracle()
    raised = Interrupted("synthetic interruption inside a model step")
    steps = Interrupting(monkeypatch, adapter, target, raised)
    records = full_checks(monkeypatch, adapter)
    request = NativeRequestV1(text_request(), prefix(0, 2))
    with pytest.raises(Interrupted) as caught:
        adapter.generate(request)
    assert caught.value is raised and steps.calls == 1
    notes = [note.split(":")[0] for note in getattr(raised, "__notes__", ())]
    assert notes == ([] if target is None else ["native completion check failed"])
    assert records == expected_full_checks(target)
    # The sticky first error, the usage lower bound and the binding all survive.
    result = adapter.generate(request)
    assert (result.finish_reason, result.error_code) == ("error", "model_call_failed")
    assert result.usage.observed_model_calls == 1 == steps.calls and not result.usage.complete
    assert adapter.generate(request) is result and steps.calls == 1
    assert "native-1" in adapter._bindings and adapter.native_provenance("native-1")["accepted"]
    assert records == expected_full_checks(target)


# Prefix rows, layout, the 768 boundary and malformed inputs.

TEXT_FIELDS = (
    "input_ids",
    "labels",
    "valid_mask",
    "sample_ids",
    "turn_ids",
    "type_ids",
    "block_ids",
    "is_clean",
    "corruption_mask",
    "supervision_mask",
    "loss_weights",
    "original_position_ids",
)


def no_copy(*_args, **_kwargs):
    raise AssertionError("prefix features were copied before a bound check")


def topology_pack(pad=2):
    """The two-block topology for two samples, with 2-of-3 and 1-of-1 valid prefix rows."""
    text = text_pack(two_block_sample(10), two_block_sample(20), pad=pad)
    prefixes = {10: prefix(10, 3, valid=[True, False, True], seed=1), 20: prefix(20, 1, seed=2)}
    return text, prefixes, prepare_native_batch(text, prefixes, SYNTHETIC)


def test_prefix_layout_matches_the_literal_native_relation():
    text, prefixes, batch = topology_pack()
    first, second = prefixes[10], prefixes[20]
    # [prefix A (2 rows) | text A (9) | prefix B (1) | text B (9) | padding (2)]
    assert batch.length == 23
    assert batch.prefix_rows.tolist() == [0, 1, 11]
    assert batch.text_rows.tolist() == [*range(2, 11), *range(12, 21), 21, 22]
    assert batch.prefix_mask.nonzero().flatten().tolist() == [0, 1, 11]
    rows = batch.prefix_rows
    assert batch.input_ids[rows].tolist() == [-1, -1, -1]
    assert batch.labels[rows].tolist() == [IGNORE_INDEX] * 3
    assert batch.sample_ids[rows].tolist() == [10, 10, 20]
    assert batch.turn_ids[rows].tolist() == batch.block_ids[rows].tolist() == [-1] * 3
    assert batch.type_ids[rows].tolist() == [1] * 3
    assert batch.loss_weights[rows].tolist() == [0.0] * 3
    assert bool(batch.valid_mask[rows].all()) and bool(batch.is_clean[rows].all())
    assert not bool((batch.corruption_mask[rows] | batch.supervision_mask[rows]).any())
    assert batch.original_position_ids[rows].tolist() == [-1] * 3
    for name in TEXT_FIELDS:
        assert torch.equal(getattr(batch, name)[batch.text_rows], getattr(text, name)), name
    # Prefix rows take positions 0..P-1; each sample's valid text shifts by its own P.
    assert text.position_ids.tolist() == [0, *range(1, 5), *range(1, 5)] * 2 + [-1, -1]
    shifted = [0, 1, *range(2, 7), *range(3, 7), 0, *range(1, 6), *range(2, 6), -1, -1]
    assert batch.position_ids.tolist() == shifted
    assert torch.equal(batch.prefix_features, torch.cat([first.features[[0, 2]], second.features]))
    spans = [(s.sample_id, s.start, s.stop, s.physical_rows) for s in batch.prefix_spans]
    assert spans == [(10, 0, 2, 3), (20, 11, 12, 1)]
    digests = [admit_prefix(p, SYNTHETIC).digest for p in (first, second)]
    assert [s.digest for s in batch.prefix_spans] == digests
    for native_span, text_span in zip(batch.spans, text.spans, strict=True):
        start = int(batch.text_rows[text_span.start])
        stop = start + text_span.stop - text_span.start
        assert native_span == dataclasses.replace(text_span, start=start, stop=stop)
    for moved, item in zip(batch.original_to_native, text.original_to_merged, strict=True):
        rows_moved = tuple(int(batch.text_rows[r]) for r in item.merged_positions)
        assert moved == dataclasses.replace(item, merged_positions=rows_moved)
    literal = literal_two_block_visibility()
    expected = torch.zeros((23, 23), dtype=torch.bool)
    expected[2:11, 2:11] = literal
    expected[12:21, 12:21] = literal
    expected[0:11, 0:2] = True  # every valid row of A, its prefix included, reads A's prefix
    expected[11:21, 11] = True
    assert torch.equal(batch.allowed, expected)
    batch.verify(full=True)
    assert prepare_native_batch(text, prefixes, SYNTHETIC).digest == batch.digest
    moved_prefix = {**prefixes, 10: prefix(10, 3, valid=[True, False, True], seed=5)}
    assert prepare_native_batch(text, moved_prefix, SYNTHETIC).digest != batch.digest


def test_native_length_counts_valid_prefix_rows_up_to_768(monkeypatch):
    long_sample = sample(0, context=(1, 2, 3), answer=(5, 6, 7, 8, 9, EOA))
    natural = int(text_pack(long_sample, block_size=4).input_ids.shape[0])
    text = text_pack(long_sample, block_size=4, pad=700 - natural)
    assert text.input_ids.shape[0] == 700 and not bool(text.valid_mask[-1])
    assert any(s.stream == "clean" for s in text.spans)
    assert any(s.stop - s.start > s.natural_length for s in text.spans)  # a noisy tail
    full = prepare_native_batch(text, {0: prefix(0, 68)}, SYNTHETIC)
    assert full.length == 768
    sparse = {0: prefix(0, 69, valid=[True] * 68 + [False])}
    assert prepare_native_batch(text, sparse, SYNTHETIC).length == 768
    forward, _ = native(torch.float32)
    head = projector()
    assert torch.equal(forward.forward(full, head).rows, noisy_text_rows(full))
    short, _ = native(torch.float32, max_positions=767)
    with pytest.raises(ValueError, match="bound context capacity"):
        short.forward(full, head)
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    with pytest.raises(ValueError, match="native sequence length 769 exceeds 768"):
        prepare_native_batch(text, {0: prefix(0, 69)}, SYNTHETIC)


def test_prefix_row_bounds_are_checked_before_text_or_copies(monkeypatch):
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    with pytest.raises(ValueError, match="1 to 273 physical rows"):
        prepare_native_batch(None, {0: prefix(0, 274)}, SYNTHETIC)
    with pytest.raises(ValueError, match="pack exceeds the physical prefix-row bound"):
        prepare_native_batch(None, {i: prefix(i, 273) for i in range(3)}, SYNTHETIC)
    with pytest.raises(ValueError, match="more prefixes than native positions"):
        prepare_native_batch(None, dict.fromkeys(range(769)), SYNTHETIC)
    tight = NativeConfigV1(profile="synthetic", max_pack_prefix_rows=4)
    text = text_pack(sample(0), sample(1))
    pair = {0: prefix(0, 3, valid=[True, False, False]), 1: prefix(1, 2)}
    with pytest.raises(ValueError, match="pack exceeds the physical prefix-row bound"):
        prepare_native_batch(text, pair, tight)
    with torch.inference_mode(), pytest.raises(ValueError, match="outside inference mode"):
        prepare_native_batch(text, {}, SYNTHETIC)


def test_missing_prefix_is_exactly_the_text_path():
    forward, _ = native()
    head = projector()
    text = text_pack(sample(0), sample(1, answer=(8, 9, 10, EOA)), pad=2)
    absent = prepare_native_batch(text, {}, SYNTHETIC)
    explicit = prepare_native_batch(text, {0: None, 1: None}, SYNTHETIC)
    assert explicit.digest == absent.digest
    assert absent.prefix_rows.numel() == 0 and tuple(absent.prefix_features.shape) == (0, 768)
    assert torch.equal(absent.text_rows, torch.arange(text.input_ids.shape[0]))
    assert torch.equal(absent.allowed, text.attention_allowed())
    for name in (*TEXT_FIELDS, "position_ids"):
        assert torch.equal(getattr(absent, name), getattr(text, name)), name
    plain = forward.forward(absent, head)
    assert torch.equal(forward.forward(explicit, head).logits, plain.logits)
    # Sample 1 keeps its text-path logits when sample 0 gains a prefix.
    mixed_batch = prepare_native_batch(text, {0: prefix(0, 5, seed=3), 1: None}, SYNTHETIC)
    mixed = forward.forward(mixed_batch, head)
    kept = text.sample_ids[plain.rows] == 1
    other = mixed_batch.sample_ids[mixed.rows] == 1
    assert torch.equal(kept, other)
    torch.testing.assert_close(
        mixed.logits[other].detach(), plain.logits[kept].detach(), rtol=0, atol=1e-12
    )
    assert float((mixed.logits[~other] - plain.logits[~kept]).detach().abs().max()) > 1e-6


def changed_prefix(**changes):
    """A three-row prefix of sample 0 with selected fields replaced."""
    base = prefix(0, 3)
    fields = {
        "sample_id": 0,
        "features": base.features,
        "valid": base.valid,
        "provenance": provenance(),
    }
    fields.update(changes)
    return ContinuousPrefixV1(**fields)


def nan_row(row):
    features = prefix(0, 3).features.clone()
    features[row] = float("nan")
    return features


MALFORMED = {
    "projected-embeddings": (
        lambda: {0: changed_prefix(features=torch.zeros(3, 2048))},
        r"shape \[P, 768\]",
    ),
    "integer-features": (
        lambda: {0: changed_prefix(features=torch.zeros(3, 768, dtype=torch.long))},
        "FP16, BF16, FP32 or FP64",
    ),
    "grad-features": (
        lambda: {0: changed_prefix(features=torch.zeros(3, 768, requires_grad=True))},
        "frozen-encoder outputs",
    ),
    "meta-features": (
        lambda: {
            0: changed_prefix(
                features=torch.empty(3, 768, device="meta"),
                valid=torch.ones(3, dtype=torch.bool, device="meta"),
            )
        },
        "frozen-encoder outputs",
    ),
    "sparse-features": (
        lambda: {0: changed_prefix(features=torch.zeros(3, 768).to_sparse())},
        "must be dense",
    ),
    "byte-validity": (
        lambda: {0: changed_prefix(valid=torch.ones(3, dtype=torch.uint8))},
        r"bool \[P\] tensor",
    ),
    "short-validity": (
        lambda: {0: changed_prefix(valid=torch.ones(2, dtype=torch.bool))},
        r"bool \[P\] tensor",
    ),
    "all-invalid": (
        lambda: {0: changed_prefix(valid=torch.zeros(3, dtype=torch.bool))},
        "pass None instead",
    ),
    "nan-valid-row": (lambda: {0: changed_prefix(features=nan_row(0))}, "must be finite"),
    "image": (
        lambda: {0: changed_prefix(provenance=provenance(modality="image"))},
        "modality 'image' is not admitted",
    ),
    "hidden-states": (
        lambda: {0: changed_prefix(provenance=provenance(modality="hidden_states"))},
        "hidden states are not continuous prefixes",
    ),
    "blank-provenance": (
        lambda: {0: changed_prefix(provenance=provenance(encoder_digest=" "))},
        "lacks encoder_digest",
    ),
    "non-string-provenance": (
        lambda: {0: changed_prefix(provenance={**provenance(), "rows": 3})},
        "keys and values must be strings",
    ),
    "schema": (
        lambda: {0: changed_prefix(schema_version="prism_u2_continuous_prefix_v0")},
        "must be a ContinuousPrefixV1",
    ),
    "bool-sample-id": (lambda: {1: changed_prefix(sample_id=True)}, "sample_id must be an integer"),
    "key-mismatch": (lambda: {1: prefix(0, 2)}, "differs from its key"),
    "string-key": (lambda: {"0": prefix(0, 2)}, "integer sample IDs"),
    "foreign-sample": (lambda: {7: prefix(7, 2)}, "not in the batch"),
    "raw-tensor": (lambda: {0: torch.zeros(3, 768)}, "ContinuousPrefixV1 or None"),
}


@pytest.mark.parametrize("case", tuple(MALFORMED))
def test_malformed_prefixes_and_shortcuts_are_rejected(case):
    build, message = MALFORMED[case]
    text = text_pack(sample(0), sample(1))
    with pytest.raises(ValueError, match=message):
        prepare_native_batch(text, build(), SYNTHETIC)


def test_admission_needs_plain_tensors_and_reads_only_valid_rows():
    plain = prefix(0, 3)
    wrapped = changed_prefix(features=torch.nn.Parameter(plain.features, requires_grad=False))
    with pytest.raises(ValueError, match="plain tensors"):
        admit_prefix(wrapped, SYNTHETIC)
    with pytest.raises(ValueError, match="config must be a NativeConfigV1"):
        admit_prefix(plain, None)
    # Non-finite values in invalid rows are never read, copied or hashed.
    masked = changed_prefix(features=nan_row(1), valid=torch.tensor([True, False, True]))
    admitted = admit_prefix(masked, SYNTHETIC)
    assert admitted.rows == 2 and bool(torch.isfinite(admitted.features).all())
    assert admitted.source_positions.tolist() == [0, 2] and admitted.physical_rows == 3
    assert admitted.features.data_ptr() != masked.features.data_ptr()
    masked.features[0] += 1.0  # caller edits after admission do not reach the snapshot
    admitted.verify(full=True)
    admitted.features.numpy()[0, 0] += 1.0  # a byte edit that bypasses the version counter
    admitted.verify()
    with pytest.raises(ValueError, match="admitted prefix bytes changed"):
        admitted.verify(full=True)
    admitted.features[0] += 1.0
    with pytest.raises(ValueError, match="admitted prefix storage changed"):
        admitted.verify()


def tensors_in(value):
    """Yield every tensor inside nested call arguments or results."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, list | tuple):
        for item in value:
            yield from tensors_in(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors_in(item)


class LargestAllocation(torch.overrides.TorchFunctionMode):
    """Record the largest new storage that any torch call inside the block returns."""

    def __init__(self):
        super().__init__()
        self.nbytes = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        inputs = {tensor.untyped_storage().data_ptr() for tensor in tensors_in((args, kwargs))}
        for tensor in tensors_in(result):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in inputs:
                self.nbytes = max(self.nbytes, storage.nbytes())
        return result


def legacy_prefix_digest(admitted):
    """The whole-snapshot digest formula, written independently of the streamed one."""

    def tensor_bytes(tensor):
        header = f"{tensor.dtype}:{tuple(tensor.shape)}:".encode()
        return header + tensor.contiguous().view(torch.uint8).numpy().tobytes()

    digest = hashlib.sha256()
    for part in (
        b"prism_u2_continuous_prefix_v1",
        str(admitted.sample_id).encode(),
        str(admitted.physical_rows).encode(),
        tensor_bytes(admitted.features),
        tensor_bytes(admitted.source_positions),
        admitted.provenance_json.encode(),
    ):
        digest.update(len(part).to_bytes(8, "big") + part)
    return "sha256:" + digest.hexdigest()


@pytest.mark.parametrize("dtype", u2_native.FEATURE_DTYPES, ids=str)
def test_prefix_digests_stream_bounded_chunks_with_unchanged_values(dtype):
    pfx = prefix(4, 273, valid=[i % 7 != 3 for i in range(273)], seed=5, dtype=dtype)
    admitted = admit_prefix(pfx, SYNTHETIC)
    expected = legacy_prefix_digest(admitted)
    assert admitted.digest == expected and admitted.rows == 234
    bound = 16 * 768 * admitted.features.element_size()
    for features, gather in ((admitted.features, False), (pfx.features, True)):
        spy = LargestAllocation()
        with spy:
            digest = u2_native._prefix_digest(
                4, 273, features, admitted.source_positions, admitted.provenance_json, gather=gather
            )
        # Only the in-place form gathers, one chunk of rows at a time; neither copies whole.
        assert digest == expected and spy.nbytes <= bound and (spy.nbytes > 0) == gather


class CopyRecorder(torch.overrides.TorchFunctionMode):
    """Record the rows of every gathered or copied chunk, and every ``torch.empty`` shape."""

    def __init__(self):
        super().__init__()
        self.gathered, self.copied, self.empty = [], [], []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is torch.Tensor.index_select:
            self.gathered.append(int(result.shape[0]))
        elif func is torch.Tensor.copy_:
            self.copied.append(int(args[1].shape[0]))
        elif func is torch.empty:
            self.empty.append(tuple(result.shape))
        return result


@pytest.mark.parametrize("dtype", u2_native.FEATURE_DTYPES, ids=str)
def test_snapshots_are_copied_sixteen_rows_at_a_time_into_one_destination(dtype):
    pfx = prefix(4, 273, valid=[i % 7 != 3 for i in range(273)], seed=5, dtype=dtype)
    spy, live = CopyRecorder(), LiveStorage()
    with spy:
        admitted = live.run(admit_prefix, pfx, SYNTHETIC)
    assert admitted.rows == 234 and torch.equal(admitted.features, pfx.features[pfx.valid])
    assert admitted.features.is_contiguous() and admitted.features.device.type == "cpu"
    assert admitted.digest == legacy_prefix_digest(admitted)
    # One destination, filled by 16-row gathers: no whole gather or second copy exists.
    assert spy.empty == [(234, 768)] and sum(spy.gathered) == sum(spy.copied) == 234
    assert max(spy.gathered) <= 16 and max(spy.copied) <= 16
    size = admitted.features.element_size()
    owned = 234 * 768 * size + 234 * 8 + 273  # features, source map and validity copy
    assert owned <= live.peak <= owned + 16 * 768 * (size + 1)


def test_split_prefix_batch_views_admit_like_single_prefixes():
    generator = torch.Generator().manual_seed(4)
    features = torch.randn((2, 3, 768), generator=generator, dtype=torch.float64).float()
    valid = torch.tensor([[True, False, True], [True, True, True]])
    records = (provenance(), provenance(source_digest="sha256:" + "6" * 64))
    split = split_prefix_batch(features, valid, (10, 20), records)
    assert split[10].features.data_ptr() == features.data_ptr()
    text = text_pack(two_block_sample(10), two_block_sample(20))
    single = {
        sample_id: ContinuousPrefixV1(sample_id, features[i].clone(), valid[i].clone(), records[i])
        for i, sample_id in enumerate((10, 20))
    }
    batched = prepare_native_batch(text, split, SYNTHETIC)
    assert batched.digest == prepare_native_batch(text, single, SYNTHETIC).digest
    with pytest.raises(ValueError, match="unique"):
        split_prefix_batch(features, valid, (1, 1), records)
    with pytest.raises(ValueError, match=r"\[B, P\]"):
        split_prefix_batch(features, valid[:, :2], (10, 20), records)


def test_malformed_text_batches_are_rejected():
    text = text_pack(sample(0))
    supervised = int(text.supervision_mask.nonzero()[0])
    flipped = text.is_clean.clone()
    flipped[supervised] = True
    with pytest.raises(ValueError, match="supervised rows must be noisy type-3 rows"):
        prepare_native_batch(dataclasses.replace(text, is_clean=flipped), {}, SYNTHETIC)
    ids = text.input_ids.clone()
    ids[0] = VOCAB
    with pytest.raises(ValueError, match="within the vocabulary"):
        prepare_native_batch(dataclasses.replace(text, input_ids=ids), {}, SYNTHETIC)
    with pytest.raises(ValueError, match="1-D CPU"):
        prepare_native_batch(
            dataclasses.replace(text, input_ids=text.input_ids[None]), {}, SYNTHETIC
        )
    with pytest.raises(ValueError, match="must be a DenoiseBatch"):
        prepare_native_batch(dataclasses.asdict(text), {}, SYNTHETIC)


# Per-turn schedules: block, type and temporal metadata must be the compiler's own.


def no_mask(*_args, **_kwargs):
    raise AssertionError("a native mask was built for a rejected text batch")


def think_sample(sample_id, think=(THINK_OPEN, 5, 6), *, think_boa=False):
    return DenoiseSample(
        sample_id,
        (
            TextTurn((1, 2), kind="context"),
            TextTurn(tuple(think), kind="think", add_boa=think_boa),
            TextTurn((7, 8), kind="answer"),
        ),
    )


def multi_turn_sample(sample_id):
    return DenoiseSample(
        sample_id,
        (
            TextTurn((1, 2), kind="context"),
            TextTurn((5, 6, EOA), kind="answer"),
            TextTurn((3,), kind="context"),
            TextTurn((7, EOA), kind="answer"),
        ),
    )


def turn_rows(text, turn_id, offsets, streams):
    """Rows at ``offsets`` inside the named streams of one turn of sample 0."""
    rows = []
    for span in text.spans:
        if (span.sample_id, span.turn_id) == (0, turn_id) and span.stream in streams:
            assert all(span.start + offset < span.stop for offset in offsets)
            rows.extend(span.start + offset for offset in offsets)
    assert rows
    return rows


def edit(text, turn_id, offsets, *, streams=("noisy", "clean"), token=None, **columns):
    """Copy ``text`` with one turn's rows changed; ``token`` replaces the uncorrupted ID."""
    rows = turn_rows(text, turn_id, offsets, streams)
    changed = {}
    for name, value in columns.items():
        tensor = getattr(text, name).clone()
        tensor[rows] = value
        changed[name] = tensor
    if token is not None:
        ids, labels = text.input_ids.clone(), text.labels.clone()
        for row in rows:
            if int(labels[row]) == IGNORE_INDEX:
                ids[row] = token
            else:
                labels[row] = token
        changed.update(input_ids=ids, labels=labels)
    return dataclasses.replace(text, **changed)


def relabel_turns(text, mapping):
    """Rename turn IDs consistently in the rows, the spans and the original-position map."""
    turns = text.turn_ids.clone()
    for old, new in mapping.items():
        turns[text.turn_ids == old] = new
    spans = tuple(
        dataclasses.replace(span, turn_id=mapping.get(span.turn_id, span.turn_id))
        for span in text.spans
    )
    original = tuple(
        dataclasses.replace(item, turn_id=mapping.get(item.turn_id, item.turn_id))
        for item in text.original_to_merged
    )
    return dataclasses.replace(text, turn_ids=turns, spans=spans, original_to_merged=original)


def reorder_spans(text, order):
    """Move whole spans of a one-sample batch; rows, positions and the map follow them."""
    spans = [text.spans[i] for i in order]
    rows = [row for span in spans for row in range(span.start, span.stop)]
    rows += range(len(rows), int(text.input_ids.shape[0]))
    moved_to = {old: new for new, old in enumerate(rows)}
    index = torch.tensor(rows)
    columns = {name: getattr(text, name)[index] for name in (*TEXT_FIELDS, "position_ids")}
    moved, cursor = [], 0
    for span in spans:
        size = span.stop - span.start
        moved.append(dataclasses.replace(span, start=cursor, stop=cursor + size))
        cursor += size
    positions, noisy = columns["position_ids"], {}
    for span in moved:
        if span.stream != "clean":
            positions[span.start : span.stop] = torch.arange(span.start, span.stop)
        if span.stream == "noisy":
            noisy[span.turn_id] = span
    for span in moved:
        if span.stream == "clean":
            source = noisy[span.turn_id].start
            positions[span.start : span.stop] = positions[source : source + span.stop - span.start]
    original = tuple(
        dataclasses.replace(
            item, merged_positions=tuple(moved_to[r] for r in item.merged_positions)
        )
        for item in text.original_to_merged
    )
    return dataclasses.replace(text, **columns, spans=tuple(moved), original_to_merged=original)


def schedule_features(text):
    """Name the compiler rules that a canonical text batch exercises."""
    features, answers = set(), {}
    for span in text.spans:
        if span.stream != "noisy":
            continue
        ids = text.input_ids[span.start : span.stop].tolist()
        labels = text.labels[span.start : span.stop].tolist()
        tokens = [i if y == IGNORE_INDEX else y for i, y in zip(ids, labels, strict=True)]
        if tokens[0] == BOA and int(text.type_ids[span.start]) == 1:
            features.add("boa")
        if THINK_OPEN in tokens:
            features.add("think-marker" if tokens[0] == THINK_OPEN else "mid-marker")
        if THINK_CLOSE in tokens[: span.natural_length]:
            features.add("think-close")
        if span.stop - span.start > span.natural_length:
            features.add("tail")
        answers[span.sample_id] = answers.get(span.sample_id, 0) + (span.kind == "answer")
    if any(count > 1 for count in answers.values()):
        features.add("multi-turn")
    if len({span.sample_id for span in text.spans}) > 1:
        features.add("multi-sample")
    return features


def rng_states():
    return random.getstate(), torch.random.get_rng_state()


def assert_rng_unchanged(before):
    assert random.getstate() == before[0] and torch.equal(torch.random.get_rng_state(), before[1])


# Block IDs a nine-row two-block sample could carry: the first two change which
# rows attend to which; the third keeps the relation but is still not canonical.
SWAPPED_BLOCKS = {
    "swapped": [-1, 1, 1, 0, 0, 1, 1, 0, 0],
    "renumbered": [-1, 2, 2, 1, 1, 2, 2, 1, 1],
    "shifted": [-1, 1, 1, 2, 2, 1, 1, 2, 2],
}


@pytest.mark.parametrize("case", tuple(SWAPPED_BLOCKS))
def test_noncanonical_block_ids_are_rejected_before_any_mask(case, monkeypatch):
    text = text_pack(two_block_sample(0))
    assert text.block_ids.tolist() == [-1, 0, 0, 1, 1, 0, 0, 1, 1]
    changed = dataclasses.replace(text, block_ids=torch.tensor(SWAPPED_BLOCKS[case]))
    relation_changed = not torch.equal(changed.attention_allowed(), text.attention_allowed())
    assert relation_changed == (case != "shifted")
    monkeypatch.setattr(u2_native, "_assemble", no_mask)
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    before = rng_states()
    for prefixes in ({}, {0: prefix(0, 2)}):
        with pytest.raises(ValueError, match="noisy turn schedule differs from the canonical"):
            prepare_native_batch(changed, prefixes, SYNTHETIC)
    assert_rng_unchanged(before)


SCHEDULE = "noisy turn schedule differs from the canonical compiler"
ORDER = "turn order differs from the canonical layout"
NONCANONICAL = {
    "block-size-up": (
        lambda: dataclasses.replace(text_pack(two_block_sample(0)), block_size=3),
        SCHEDULE,
    ),
    "block-size-down": (
        lambda: dataclasses.replace(text_pack(two_block_sample(0), block_size=4), block_size=2),
        SCHEDULE,
    ),
    "boa-type": (lambda: edit(text_pack(sample(0)), 1, (0,), type_ids=3), SCHEDULE),
    "boa-block": (lambda: edit(text_pack(sample(0)), 1, (0,), block_ids=1), SCHEDULE),
    "think-marker-type": (lambda: edit(text_pack(think_sample(0)), 1, (0,), type_ids=3), SCHEDULE),
    "think-marker-block": (
        lambda: edit(text_pack(think_sample(0)), 1, (0,), block_ids=1),
        SCHEDULE,
    ),
    "think-close-replaced": (lambda: edit(text_pack(think_sample(0)), 1, (3,), token=9), SCHEDULE),
    "tail-block": (
        lambda: edit(
            text_pack(sample(0), block_size=3), 1, (5, 6), streams=("noisy",), block_ids=2
        ),
        SCHEDULE,
    ),
    "tail-weight": (
        lambda: edit(
            text_pack(sample(0), block_size=3), 1, (5, 6), streams=("noisy",), loss_weights=1.0
        ),
        SCHEDULE,
    ),
    "tail-token": (
        lambda: edit(text_pack(sample(0), block_size=3), 1, (5, 6), streams=("noisy",), token=9),
        SCHEDULE,
    ),
    "turn-ids-swapped": (
        lambda: relabel_turns(text_pack(multi_turn_sample(0)), {0: 1, 1: 0}),
        ORDER,
    ),
    "turn-ids-skipped": (lambda: relabel_turns(text_pack(multi_turn_sample(0)), {3: 4}), ORDER),
    "copies-swapped": (
        lambda: reorder_spans(text_pack(multi_turn_sample(0)), (0, 1, 2, 3, 5, 4)),
        ORDER,
    ),
    "copies-interleaved": (
        lambda: reorder_spans(text_pack(multi_turn_sample(0)), (0, 1, 4, 2, 3, 5)),
        ORDER,
    ),
}


@pytest.mark.parametrize("case", tuple(NONCANONICAL))
def test_noncanonical_schedules_and_turn_orders_are_rejected(case, monkeypatch):
    build, message = NONCANONICAL[case]
    text = build()
    monkeypatch.setattr(u2_native, "_assemble", no_mask)
    monkeypatch.setattr(u2_native, "_snapshot_prefix", no_copy)
    before = rng_states()
    for prefixes in ({}, {0: prefix(0, 2)}):
        with pytest.raises(ValueError, match=message):
            prepare_native_batch(text, prefixes, SYNTHETIC)
    assert_rng_unchanged(before)


def test_reordering_spans_in_place_keeps_the_canonical_batch():
    text = text_pack(multi_turn_sample(0))
    assert [span.stream for span in text.spans] == [
        "context",
        "noisy",
        "context",
        "noisy",
        "clean",
        "clean",
    ]
    same = reorder_spans(text, range(len(text.spans)))
    for name in (*TEXT_FIELDS, "position_ids"):
        assert torch.equal(getattr(same, name), getattr(text, name)), name
    assert same.spans == text.spans and same.original_to_merged == text.original_to_merged
    native_digest = prepare_native_batch(same, {}, SYNTHETIC).digest
    assert native_digest == prepare_native_batch(text, {}, SYNTHETIC).digest


CANONICAL = {
    "think-marker": (lambda: (think_sample(0),), 2, {"think-marker", "think-close", "tail"}),
    "think-mid-marker": (
        lambda: (think_sample(0, (5, THINK_OPEN, 6, 7)),),
        2,
        {"mid-marker", "tail"},
    ),
    "think-closed": (
        lambda: (think_sample(0, (THINK_OPEN, 5, THINK_CLOSE)),),
        3,
        {"think-marker", "think-close", "tail"},
    ),
    "think-boa": (lambda: (think_sample(0, (5, 6, 7), think_boa=True),), 3, {"boa"}),
    "answer-without-boa": (lambda: (two_block_sample(0),), 2, set()),
    "short-tails": (
        lambda: (sample(0, answer=(5,)), sample(1, answer=())),
        4,
        {"boa", "tail", "multi-sample"},
    ),
    "multi-turn": (lambda: (multi_turn_sample(0),), 2, {"multi-turn", "tail"}),
    "multi-sample": (
        lambda: (sample(3), think_sample(1), multi_turn_sample(2)),
        3,
        {"boa", "think-marker", "think-close", "tail", "multi-turn", "multi-sample"},
    ),
}


@pytest.mark.parametrize("case", tuple(CANONICAL))
def test_canonical_schedules_are_admitted_unchanged(case):
    build, block_size, features = CANONICAL[case]
    samples = build()
    text = text_pack(*samples, block_size=block_size, pad=2)
    assert schedule_features(text) == features
    before = rng_states()
    absent = prepare_native_batch(text, {}, SYNTHETIC)
    assert torch.equal(absent.allowed, text.attention_allowed())
    first = samples[0].sample_id
    conditioned = prepare_native_batch(text, {first: prefix(first, 2)}, SYNTHETIC)
    assert conditioned.length == absent.length + 2
    assert_rng_unchanged(before)


@pytest.mark.parametrize(
    "changes, message",
    (
        ({"admitted_modalities": ("hidden",)}, "hidden states are excluded"),
        ({"admitted_modalities": ("spectrum", "spectrum")}, "distinct names"),
        ({"admitted_modalities": ()}, "distinct names"),
        ({"max_positions": 769}, r"max_positions must be an integer in \[1, 768\]"),
        ({"max_prefix_rows": 274}, r"max_prefix_rows must be an integer in \[1, 273\]"),
        ({"max_entries": 0}, "max_entries must be an integer"),
        ({"profile": "u2"}, "profile must be"),
    ),
)
def test_native_config_bounds_may_only_be_lowered(changes, message):
    with pytest.raises(ValueError, match=message):
        NativeConfigV1(**changes)


# Reachability on the native relation and through the functional forward.


def closure(allowed):
    reachable = allowed.clone()
    for k in range(reachable.shape[0]):
        reachable |= reachable[:, k, None] & reachable[k, None, :]
    return reachable


def test_native_closure_has_no_forbidden_paths():
    text, _, batch = topology_pack()
    reach = closure(batch.allowed)
    # Prefix rows reach only their own sample's prefix rows, never text.
    assert bool(reach[0:2, 0:2].all()) and not bool(reach[0:2, 2:].any())
    assert bool(reach[11, 11]) and int(reach[11].sum()) == 1
    # Samples never reach each other; padding reads nothing and nothing reads it.
    assert not bool(reach[0:11, 11:].any()) and not bool(reach[11:21, :11].any())
    assert not bool(reach[21:].any()) and not bool(reach[:, 21:].any())
    # The text-to-text closure is the text batch's own: the prefix adds no text path.
    text_closure = closure(text.attention_allowed())
    assert torch.equal(reach[batch.text_rows][:, batch.text_rows], text_closure)
    for base in (2, 12):  # text row r of sample A (B) is native row r + 2 (r + 12)
        assert not bool(reach[base + 1 : base + 3, base + 3 : base + 9].any())
        assert not bool(reach[base + 3 : base + 5, base + 7 : base + 9].any())
        assert not bool(reach[base + 5 : base + 9, base + 1 : base + 5].any())
        assert bool(reach[base + 3 : base + 5, base + 5 : base + 7].all())
    assert bool(reach[2:11, 0:2].all()) and bool(reach[12:21, 11].all())


def test_two_layer_dependencies_equal_the_two_hop_relation():
    forward, _ = native()
    _, _, batch = topology_pack()
    size = batch.length
    generator = torch.Generator().manual_seed(12)
    embeds = 0.05 * torch.randn((1, size, 2048), generator=generator, dtype=torch.float64)
    embeds.requires_grad_(True)
    mask = u2_native._additive_mask(batch.allowed, torch.float64, torch.device("cpu"))
    plan = forward._plan
    hidden = u2_native._run_backbone(plan, embeds, batch.position_ids[None], mask)
    probe = torch.randn(hidden.shape[-1], generator=generator, dtype=torch.float64)
    valid = batch.valid_mask.nonzero().flatten().tolist()
    depends = torch.zeros((size, size), dtype=torch.bool)
    for row in valid:
        (grad,) = torch.autograd.grad(hidden[0, row] @ probe, embeds, retain_graph=True)
        depends[row] = grad[0].abs().sum(-1) > 0
    step = batch.allowed | torch.eye(size, dtype=torch.bool)
    two_hop = (step.double() @ step.double()) > 0
    assert len(plan.layers) == 2
    assert torch.equal(depends[valid], two_hop[valid])
    assert not bool(depends[valid][:, ~batch.valid_mask].any())


ANSWER = (5, 6, 7, 8, 9, EOA)


def three_block_sample(sample_id, answer=ANSWER):
    return DenoiseSample(
        sample_id, (TextTurn((1, 2), kind="context"), TextTurn(answer, kind="answer"))
    )


def masked_answer_positions(text, sample_id):
    """Answer indices whose noisy rows are supervised (input is the mask token)."""
    noisy = (text.sample_ids == sample_id) & (text.type_ids == 3) & ~text.is_clean
    rows = (noisy & text.valid_mask).nonzero().flatten().tolist()
    return [i for i, row in enumerate(rows) if bool(text.supervision_mask[row])]


def first_seed(position, masked):
    for seed in range(64):
        pack = text_pack(three_block_sample(0), two_block_sample(1), seed=seed)
        if (position in masked_answer_positions(pack, 0)) == masked:
            return seed
    raise AssertionError("no corruption seed gives the required mask pattern")


@pytest.mark.parametrize("masked", (True, False), ids=("target", "visible"))
@pytest.mark.parametrize("position", range(5))
def test_answer_perturbations_reach_only_permitted_rows(position, masked):
    forward, _ = native()
    head = projector()
    seed = first_seed(position, masked)
    changed = list(ANSWER)
    changed[position] += 10
    base = text_pack(three_block_sample(0), two_block_sample(1), seed=seed)
    moved = text_pack(three_block_sample(0, tuple(changed)), two_block_sample(1), seed=seed)
    assert torch.equal(moved.supervision_mask, base.supervision_mask)
    prefixes = {0: prefix(0, 2, seed=4), 1: prefix(1, 1, seed=5)}
    before = forward.forward(prepare_native_batch(base, prefixes, SYNTHETIC), head)
    after = forward.forward(prepare_native_batch(moved, prefixes, SYNTHETIC), head)
    assert torch.equal(before.rows, after.rows)
    delta = (after.logits - before.logits).detach().abs().amax(-1)
    first = prepare_native_batch(base, prefixes, SYNTHETIC).sample_ids[before.rows] == 0
    assert int(first.sum()) == 6
    block = torch.arange(6) // 2
    # A masked target is invisible to its own block; a visible token is shared within it.
    protected = block <= position // 2 if masked else block < position // 2
    assert float(delta[~first].max()) <= 1e-12
    if protected.any():
        assert float(delta[first][protected].max()) <= 1e-12
    if (~protected).any():
        assert float(delta[first][~protected].min()) > 1e-6
    if masked:
        assert not torch.equal(after.labels, before.labels)


def test_prefix_perturbation_reaches_only_its_own_sample():
    forward, _ = native()
    head = projector()
    text = text_pack(three_block_sample(0), two_block_sample(1))
    base = {0: prefix(0, 3, seed=1), 1: prefix(1, 2, seed=2)}
    batch = prepare_native_batch(text, base, SYNTHETIC)
    before = forward.forward(batch, head)
    after = forward.forward(
        prepare_native_batch(text, {**base, 0: prefix(0, 3, seed=9)}, SYNTHETIC), head
    )
    delta = (after.logits - before.logits).detach().abs().amax(-1)
    first = batch.sample_ids[before.rows] == 0
    assert float(delta[~first].max()) <= 1e-12 and float(delta[first].min()) > 1e-6
