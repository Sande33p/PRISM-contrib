"""The Nemotron backend runs S4b's layout compilers, with keyed corruption.

These tests run without the released code: the backend wraps a small fake
model (an embedding table, one attention block that honours the layout's
visibility, a linear head) and the offline fixture tokenizer. They check the
wiring, not the released forward (``tests/test_nemotron_*`` do that against
the released code):

* ``compile`` lays training batches out with ``compile_alignment`` or
  ``compile_joint_sft``, generation prompts with ``compile_generation`` and
  clean contexts with ``compile_structured``; training, generation and
  ``encode_context`` run what those compilers return;
* the corruption is fixed by logical sample and turn: batched and single,
  reordered and original batches give the same flags, loss numerators and
  weights per example, and the flags follow the documented keyed rule
  (``tests/nemotron_corruption_oracle.py``, an independent oracle);
* the mask embedding replaces exactly the corrupted answer rows, the
  generation prompt never holds a reference answer, and prompt rows and
  observation rows are never rewritten.
"""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from src.backends.execution import (
    CleanContext,
    Example,
    GenerationOptions,
    Observation,
    Prompt,
    Turn,
)
from src.backends.nemotron_adapter import NemotronDiffusionBackend
from src.backends.nemotron_options import parse_options
from src.layout import nemotron as layouts
from tests import nemotron_corruption_oracle as keyed
from tests.nemotron_text_fixture import VOCAB_SIZE, expected_ids, fixture_codec
from torch import nn

pytestmark = pytest.mark.unit

GENERATION_MODULE = "src.backends.nemotron_generation"
MASKED_ALIGNMENT = "nemotron_masked_alignment"
JOINT_SFT = "nemotron_joint_sft"
POLICIES = (MASKED_ALIGNMENT, JOINT_SFT)
MASK = 100
EOS = 11
HIDDEN = 16
BLOCK = 4
EPS = 0.2


# ------------------------------------------------------------- fake model


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.diffusion_lm = False
        self.config = SimpleNamespace(_attn_implementation="sdpa")


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _Encoder(nn.Module):
    """One attention block over the given rows; it honours the explicit mask."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.position = nn.Embedding(512, HIDDEN)
        self.query = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.value = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.layers = nn.ModuleList([_Layer(), _Layer()])
        self.config = SimpleNamespace(sliding_window=None)
        self.gradient_checkpointing = False
        self.calls: list[dict[str, object]] = []

    def forward(
        self,
        *,
        inputs_embeds,
        position_ids,
        cache_position,
        use_cache,
        attention_mask=None,
        past_key_values=None,
        use_causal_mask=False,
    ):
        modes = tuple(bool(layer.self_attn.diffusion_lm) for layer in self.layers)
        self.calls.append(
            {"modes": modes, "mask": attention_mask is not None, "causal": use_causal_mask}
        )
        x = inputs_embeds[0] + self.position(position_ids[0])
        length = int(x.shape[0])
        if modes[0]:
            # The bidirectional branch drops masks, as the released code does.
            allowed = torch.ones((length, length), dtype=torch.bool)
        elif attention_mask is not None:
            allowed = attention_mask[0, 0].to(torch.bool)
        else:
            allowed = torch.ones((length, length), dtype=torch.bool).tril()
        scores = self.query(x) @ x.T / math.sqrt(HIDDEN)
        scores = scores.masked_fill(~allowed, float("-inf"))
        out = torch.softmax(scores, dim=-1) @ self.value(x)
        return SimpleNamespace(last_hidden_state=torch.tanh(out + x)[None])


class _Model(nn.Module):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            block_size=BLOCK,
            hidden_size=HIDDEN,
            vocab_size=VOCAB_SIZE,
            mask_token_id=MASK,
            max_position_embeddings=512,
            dlm_paradigm="bidirectional",
        )
        self.encoder = _Encoder()
        self.diffusion_head = nn.Linear(HIDDEN, VOCAB_SIZE)
        self.heads: list[torch.Tensor] = []
        self.diffusion_head.register_forward_hook(
            lambda module, args, output: self.heads.append(output.detach().clone())
        )


def _backend(tmp_path, **options):
    """The backend around the fake model; ``__init__``'s released-code checks are skipped."""
    backend = object.__new__(NemotronDiffusionBackend)
    backend.options = parse_options({"precision": "float32", "eps": EPS, **options})
    backend.module = _Model().requires_grad_(False)
    codec = fixture_codec(tmp_path / "tokenizer")
    backend._codec = codec
    backend._eos_text = codec.decode([EOS], skip_special=False)
    backend.input_width = HIDDEN
    return backend


def _rows(count, seed):
    return torch.randn(count, HIDDEN, generator=torch.Generator().manual_seed(seed))


def _examples():
    """Text-only, single-prefix-observation and multi-turn examples, one target each."""
    return [
        Example(
            "obs",
            (Turn("user", "see this"), Turn("assistant", "a red cup on a mat.", True)),
            (Observation(0, _rows(3, 1), "image"),),
        ),
        Example("txt", (Turn("user", "hi"), Turn("assistant", "yo there, my friend", True))),
        Example(
            "multi",
            (
                Turn("user", "look"),
                Turn("assistant", "ok"),
                Turn("user", "and now?"),
                Turn("assistant", "a dog runs.", True),
            ),
            (Observation(2, _rows(2, 2), "audio"),),
        ),
    ]


def _answer_lengths(examples):
    """Answer rows (text and end-of-turn) per example, from the fixture's ID table."""
    return {e.example_id: len(expected_ids(e.turns[-1].text, "<|im_end|>")) for e in examples}


def _flags(batch):
    """Corruption flags per example ID."""
    names = batch.example_ids
    return {
        names[sample]: (record.t, record.p, record.masked)
        for (sample, _), record in batch.payload.corruption.items()
    }


def _run(backend, examples, seed):
    """Compile and score one batch: flags, per-example rows, term sums and head outputs."""
    model = backend.module
    model.heads.clear()
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
    terms = backend.training_terms(batch, rng=torch.Generator().manual_seed(99))
    names = batch.example_ids
    heads = list(model.heads)
    per = len(heads) // len(examples)
    result = {
        "flags": _flags(batch),
        "terms": [(t.name, t.loss_sum.detach(), t.effective_weight, t.coefficient) for t in terms],
        "rows": {
            t.name: {
                name: [row for sample, row in t.rows.tolist() if names[sample] == name]
                for name in names
            }
            for t in terms
        },
        "heads": {name: heads[i * per : (i + 1) * per] for i, name in enumerate(names)},
    }
    return batch, result


def _assert_same_per_example(found, want, names):
    for name in names:
        assert found["flags"][name] == want["flags"][name], name
        for term in found["rows"]:
            assert found["rows"][term][name] == want["rows"][term][name], (term, name)
        assert len(found["heads"][name]) == len(want["heads"][name])
        for a, b in zip(found["heads"][name], want["heads"][name], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------- the keyed corruption


def _seed_with_partial_flags(examples):
    lengths = _answer_lengths(examples)
    for seed in range(200):
        batch_seed, _ = keyed.batch_seed(seed)
        draws = [
            keyed.answer_draw(
                batch_seed, e.example_id, len(e.turns) - 1, lengths[e.example_id], EPS
            )
            for e in examples
        ]
        if all(0 < int(d.chosen.sum()) < d.chosen.numel() for d in draws):
            return seed
    raise AssertionError("no seed gives a partial corruption of every answer")


@pytest.mark.parametrize("policy", POLICIES)
def test_flags_follow_the_documented_keyed_rule(tmp_path, policy):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    seed = _seed_with_partial_flags(examples)
    rng = torch.Generator().manual_seed(seed)
    batch = backend.compile(examples, mode="train", rng=rng)
    batch_seed, after = keyed.batch_seed(seed)
    assert batch.payload.seed == batch_seed
    # compile drew exactly one batch seed.
    assert torch.equal(rng.get_state(), after.get_state())
    lengths = _answer_lengths(examples)
    flags = _flags(batch)
    assert sorted(flags) == sorted(lengths)
    for example in examples:
        name = example.example_id
        draw = keyed.answer_draw(batch_seed, name, len(example.turns) - 1, lengths[name], EPS)
        t, p, masked = flags[name]
        assert t == float(draw.t) and p == float(draw.p)
        assert masked == tuple(draw.chosen.tolist())
    assert batch.target_tokens == sum(lengths.values())
    # training_terms draws nothing.
    rng = torch.Generator().manual_seed(3)
    backend.training_terms(batch, rng=rng)
    assert torch.equal(rng.get_state(), torch.Generator().manual_seed(3).get_state())


@pytest.mark.parametrize("policy", POLICIES)
def test_batched_and_single_examples_agree(tmp_path, policy):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    seed = _seed_with_partial_flags(examples)
    _, batched = _run(backend, examples, seed)
    singles = [_run(backend, [example], seed)[1] for example in examples]
    for example, single in zip(examples, singles, strict=True):
        _assert_same_per_example(batched, single, [example.example_id])
    for index, (name, total, weight, coefficient) in enumerate(batched["terms"]):
        parts = [single["terms"][index] for single in singles]
        assert all(part[0] == name and part[3] == coefficient for part in parts)
        torch.testing.assert_close(total, sum(part[1] for part in parts), rtol=1e-6, atol=1e-6)
        assert float(weight) == sum(float(part[2]) for part in parts)


@pytest.mark.parametrize("policy", POLICIES)
def test_reordered_and_original_batches_agree(tmp_path, policy):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    seed = _seed_with_partial_flags(examples)
    _, original = _run(backend, examples, seed)
    permutation = [2, 0, 1]
    reordered_batch, reordered = _run(backend, [examples[i] for i in permutation], seed)
    # Undo the permutation: the batch's sample IDs are positions in the new order.
    assert list(reordered_batch.example_ids) == [examples[i].example_id for i in permutation]
    names = [example.example_id for example in examples]
    _assert_same_per_example(reordered, original, names)
    for (name, total, weight, _), (want_name, want_total, want_weight, _) in zip(
        reordered["terms"], original["terms"], strict=True
    ):
        assert name == want_name
        torch.testing.assert_close(total, want_total, rtol=1e-6, atol=1e-6)
        assert torch.equal(weight, want_weight)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_different_seed_changes_the_flags(tmp_path, policy):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    first = _flags(backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(0)))
    again = _flags(backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(0)))
    other = _flags(backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(1)))
    assert first == again
    for name in first:
        assert first[name] != other[name], name


def test_the_same_example_under_another_id_draws_other_flags(tmp_path):
    backend = _backend(tmp_path)
    (example, *_) = _examples()
    renamed = Example("renamed", example.turns, example.observations)
    rng = torch.Generator().manual_seed(0)
    first = _flags(backend.compile([example], mode="train", rng=rng))["obs"]
    rng = torch.Generator().manual_seed(0)
    second = _flags(backend.compile([renamed], mode="train", rng=rng))["renamed"]
    assert first != second


# -------------------------------------------- training runs S4b's layout


def _spy(monkeypatch, name):
    calls = []
    original = getattr(layouts, name)

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(layouts, name, record)
    return calls


@pytest.mark.parametrize(
    ("policy", "compiler", "mode"),
    [
        (MASKED_ALIGNMENT, "compile_alignment", layouts.ALIGNMENT),
        (JOINT_SFT, "compile_joint_sft", layouts.JOINT_SFT),
    ],
)
def test_training_compiles_and_runs_the_s4b_layout(tmp_path, monkeypatch, policy, compiler, mode):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    compiled = _spy(monkeypatch, compiler)
    encoded = _spy(monkeypatch, "encode_layout")
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(0))
    ((args, kwargs),) = compiled
    assert [c.plan.sample_id for c in args[0]] == [0, 1, 2]
    if policy == JOINT_SFT:
        assert kwargs == {"block_length": BLOCK, "strategy": layouts.SPLIT_BY_TASK}
    layout = batch.payload.layout
    assert isinstance(layout, layouts.NemotronLayout) and layout.mode == mode
    assert encoded == []
    backend.module.encoder.calls.clear()
    backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    # One encoder run per task of the compiled layout, in its own attention mode.
    assert [args[1].mode for args, _ in encoded] == [mode] * 3
    assert [args[1].tasks[0].sample_id for args, _ in encoded] == [0, 1, 2]
    calls = backend.module.encoder.calls
    if policy == JOINT_SFT:
        assert calls == [{"modes": (False, False), "mask": True, "causal": True}] * 3
    else:
        assert calls == [{"modes": (True, True), "mask": False, "causal": False}] * 3


@pytest.mark.parametrize(
    ("policy", "compiler"),
    [(MASKED_ALIGNMENT, "compile_alignment"), (JOINT_SFT, "compile_joint_sft")],
)
def test_a_failing_s4b_compiler_stops_compile(tmp_path, monkeypatch, policy, compiler):
    backend = _backend(tmp_path, policy=policy)

    def fail(*args, **kwargs):
        raise RuntimeError(f"{compiler} was called")

    monkeypatch.setattr(layouts, compiler, fail)
    with pytest.raises(RuntimeError, match=f"^{compiler} was called$"):
        backend.compile(_examples(), mode="train", rng=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("policy", POLICIES)
def test_training_inputs_replace_exactly_the_corrupted_answer_rows(tmp_path, monkeypatch, policy):
    backend = _backend(tmp_path, policy=policy)
    examples = _examples()
    seed = _seed_with_partial_flags(examples)
    encoded = _spy(monkeypatch, "encode_layout")
    originals = [obs.rows.clone() for e in examples for obs in e.observations]
    versions = [obs.rows._version for e in examples for obs in e.observations]
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
    backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    table = backend.module.encoder.embed_tokens.weight
    observations = {
        (index, k): obs.rows
        for index, e in enumerate(examples)
        for k, obs in enumerate(e.observations)
    }
    for (args, _), example in zip(encoded, examples, strict=True):
        part, rows = args[1], args[2]
        (span,) = part.tasks[0].answers
        masked = batch.payload.corruption[(span.sample_id, span.turn_id)].masked
        replaced = 0
        for index, row in enumerate(part.rows):
            if row.kind == layouts.OBSERVATION:
                want = observations[(row.sample_id, row.slot)][row.item_row]
            elif row.kind == layouts.NOISY or (
                policy == MASKED_ALIGNMENT and row.kind == layouts.TEXT and row.offset >= 0
            ):
                want = table[MASK] if masked[row.offset] else table[row.token]
                replaced += masked[row.offset]
            else:
                want = table[row.token]
            assert torch.equal(rows[index], want), (example.example_id, index, row)
        # Every corrupted answer row was checked, and there were some.
        assert replaced == sum(masked) > 0
        if policy == JOINT_SFT:
            # The clean answer copy is never masked.
            clean = [row for row in part.rows if row.kind == layouts.TEXT and row.offset >= 0]
            assert len(clean) == span.length
    # Observation rows are never rewritten.
    for obs, original, version in zip(
        (obs for e in examples for obs in e.observations), originals, versions, strict=True
    ):
        assert torch.equal(obs.rows, original) and obs.rows._version == version


# ----------------------------------------------- generation and context


def _sampler(monkeypatch):
    record = SimpleNamespace(calls=[])

    def recorder(kind):
        def call(model, prompt_embeds, **kwargs):
            embeds = [e.clone() for e in prompt_embeds]
            record.calls.append((kind, embeds, list(prompt_embeds), kwargs))
            return [
                SimpleNamespace(
                    committed_ids=(21, EOS),
                    stop_reason="eoa",
                    route=kind,
                    nfe=1,
                    total_forwards=1,
                    error=None,
                )
                for _ in embeds
            ]

        return call

    module = types.ModuleType(GENERATION_MODULE)
    module.DiffusionSampling = lambda **kwargs: SimpleNamespace(**kwargs)
    module.diffusion_generate = recorder("diffusion")
    module.causal_generate_diagnostic = recorder("causal_diagnostic")
    monkeypatch.setitem(sys.modules, GENERATION_MODULE, module)
    return record


def _generation_backend(tmp_path):
    return _backend(
        tmp_path,
        sampling={"block_length": BLOCK, "threshold": 0.5, "temperature": 0.7},
        max_new_tokens=8,
        max_sequence_rows=128,
    )


def test_generation_prompts_come_from_compile_generation(tmp_path, monkeypatch):
    backend = _generation_backend(tmp_path)
    sampler = _sampler(monkeypatch)
    compiled = _spy(monkeypatch, "compile_generation")
    image = _rows(3, 4)
    version = image._version
    keep = image.clone()
    prompts = [
        Prompt("p0", (Turn("user", "see this"),), (Observation(0, image, "image"),)),
        Prompt("p1", (Turn("user", "hi"),)),
    ]
    options = GenerationOptions(max_new_tokens=8)
    backend.generate(prompts, options, rng=torch.Generator().manual_seed(0))
    backend.generate_causal_diagnostic(prompts, options)
    assert [kwargs["block_length"] for _, kwargs in compiled] == [BLOCK, BLOCK, 1, 1]
    assert [kwargs["max_new_tokens"] for _, kwargs in compiled] == [8, 8, 8, 8]
    table = backend.module.encoder.embed_tokens.weight
    head = expected_ids("<s>", "<|im_start|>", "user\n")
    tail = expected_ids("<|im_end|>", "\n", "<|im_start|>", "assistant\n")
    want = [
        torch.cat([table[head], keep, table[expected_ids("see this") + tail]]),
        table[head + expected_ids("hi") + tail],
    ]
    assert [call[0] for call in sampler.calls] == ["diffusion", "causal_diagnostic"]
    for _, cloned, passed, _ in sampler.calls:
        for found, expected, given in zip(cloned, want, passed, strict=True):
            torch.testing.assert_close(found, expected, rtol=0, atol=0)
            assert given.data_ptr() != image.data_ptr()
    assert torch.equal(image, keep) and image._version == version


def test_a_failing_compile_generation_stops_generation(tmp_path, monkeypatch):
    backend = _generation_backend(tmp_path)
    sampler = _sampler(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("compile_generation was called")

    monkeypatch.setattr(layouts, "compile_generation", fail)
    prompts = [Prompt("p0", (Turn("user", "hi"),))]
    options = GenerationOptions(max_new_tokens=8)
    with pytest.raises(RuntimeError, match="^compile_generation was called$"):
        backend.generate(prompts, options, rng=torch.Generator().manual_seed(0))
    with pytest.raises(RuntimeError, match="^compile_generation was called$"):
        backend.generate_causal_diagnostic(prompts, options)
    assert sampler.calls == []


def test_a_generation_prompt_never_holds_the_reference_answer(tmp_path):
    backend = _generation_backend(tmp_path)
    (example, *_) = _examples()
    rendered = backend._render(
        example.turns,
        example.observations,
        target=True,
        add_generation_prompt=False,
        label="example 'obs'",
    )
    conversation = backend._conversation(rendered, 0)
    layout = layouts.compile_generation([conversation.tokens], max_new_tokens=8, block_length=BLOCK)
    (task,) = layout.tasks
    answer = expected_ids(example.turns[-1].text)
    prompt = [row for row in layout.rows[: task.prompt_rows]]
    tokens = [row.token for row in prompt if row.kind == layouts.TEXT]
    assert all(row.kind in (layouts.TEXT, layouts.OBSERVATION) for row in prompt)
    # The prompt ends at the assistant header; no answer token is laid out anywhere.
    tail = expected_ids("<|im_start|>", "assistant\n")
    assert tokens[-len(tail) :] == tail
    text_rows = [row.token for row in layout.rows if row.kind == layouts.TEXT]
    assert text_rows == tokens
    for start in range(len(tokens) - len(answer) + 1):
        assert tokens[start : start + len(answer)] != answer
    # No prompt row sees a generated block row.
    visibility = layout.visibility()
    prompt_rows = task.prompt_rows
    assert not bool(visibility[:prompt_rows, prompt_rows:].any())


def test_encode_context_runs_compile_structured(tmp_path, monkeypatch):
    backend = _backend(tmp_path)
    compiled = _spy(monkeypatch, "compile_structured")
    encoded = _spy(monkeypatch, "encode_layout")
    embeds = _rows(10, 5).reshape(2, 5, HIDDEN).requires_grad_()
    keep = embeds.detach().clone()
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    visible = torch.zeros(2, 5, 5, dtype=torch.bool)
    visible[0, :3, :3] = torch.ones(3, 3, dtype=torch.bool).tril()
    visible[1, :2, :2] = torch.ones(2, 2, dtype=torch.bool).tril()
    visible[1, 2:, 2:] = torch.ones(3, 3, dtype=torch.bool).tril()
    positions = torch.tensor([[0, 1, 2, 0, 0], [0, 1, 0, 1, 2]])
    context = CleanContext(embeds, valid, positions, visible)
    backend.module.encoder.calls.clear()
    states = backend.encode_context(context)
    ((args, _),) = compiled
    assert [len(c.slot_rows) for c in args[0]] == [1, 1, 1]
    ((_, layout, rows), _) = encoded[0]
    assert layout.mode == layouts.STRUCTURED
    assert [task.sample_id for task in layout.tasks] == [0, 1, 2]
    assert all(not task.answers for task in layout.tasks)
    torch.testing.assert_close(rows, torch.cat([keep[0, :3], keep[1, :2], keep[1, 2:]]))
    assert (
        backend.module.encoder.calls
        == [{"modes": (False, False), "mask": False, "causal": True}] * 3
    )
    assert torch.equal(embeds.detach(), keep)
    assert torch.equal(states.hidden[0, 3:], torch.zeros(2, HIDDEN))
    states.hidden.sum().backward()
    assert embeds.grad is not None and float(embeds.grad[0, :3].abs().sum()) > 0
    assert torch.equal(embeds.grad[0, 3:], torch.zeros(2, HIDDEN))


def test_a_failing_compile_structured_stops_encode_context(tmp_path, monkeypatch):
    backend = _backend(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("compile_structured was called")

    monkeypatch.setattr(layouts, "compile_structured", fail)
    embeds = _rows(3, 6)[None]
    context = CleanContext(
        embeds,
        torch.ones(1, 3, dtype=torch.bool),
        torch.arange(3)[None],
        torch.ones(1, 3, 3, dtype=torch.bool).tril(),
    )
    with pytest.raises(RuntimeError, match="^compile_structured was called$"):
        backend.encode_context(context)


def _numerators(model, layout, states, corruption):
    """Per sample and term: sum of CE (diffusion rows divided by p), and the row count."""
    found = {}
    for target in layout.targets:
        row = layout.rows[target.row]
        record = corruption[(row.sample_id, row.turn)]
        if target.term == layouts.DIFFUSION_TERM and not record.masked[target.offset]:
            continue
        logits = model.diffusion_head(states[target.row]).float()
        loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([target.token]))
        if target.term == layouts.DIFFUSION_TERM:
            loss = loss / torch.tensor(record.p, dtype=torch.float32)
        total, count = found.get((row.sample_id, target.term), (0.0, 0))
        found[(row.sample_id, target.term)] = (total + loss, count + 1)
    return found


def test_packed_and_unpacked_joint_sft_agree_per_example(tmp_path):
    """The adapter runs split by task; a packed run of its layout scores the same."""
    backend = _backend(tmp_path, policy=JOINT_SFT)
    examples = _examples()
    seed = _seed_with_partial_flags(examples)
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
    payload = batch.payload
    layout = payload.layout
    assert layout.strategy == layouts.SPLIT_BY_TASK
    model = backend.module
    rows = backend._inputs(layout, payload)
    split = layouts.encode_layout(model, layout, rows)
    packed = layouts.encode_layout(model, layout, rows, strategy=layouts.PACKED_MASK)
    real = [index for index, row in enumerate(layout.rows) if row.kind != layouts.PADDING]
    torch.testing.assert_close(packed[real], split[real], rtol=1e-5, atol=1e-6)
    found = _numerators(model, layout, packed, payload.corruption)
    want = _numerators(model, layout, split, payload.corruption)
    assert sorted(found) == sorted(want)
    for key in found:
        torch.testing.assert_close(found[key][0], want[key][0], rtol=1e-5, atol=1e-6)
        assert found[key][1] == want[key][1]
    # And the adapter's terms are those numerators and counts, summed over the batch.
    terms = {t.name: t for t in backend.training_terms(batch, rng=torch.Generator())}
    for name in (layouts.CAUSAL_TERM, layouts.DIFFUSION_TERM):
        parts = [value for (sample, term), value in found.items() if term == name]
        total = sum(total for total, _ in parts)
        torch.testing.assert_close(terms[name].loss_sum, total, rtol=1e-5, atol=1e-6)
        assert float(terms[name].effective_weight) == sum(count for _, count in parts)
