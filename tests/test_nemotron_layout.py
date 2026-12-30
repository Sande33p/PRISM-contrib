"""Compile layout, generation wiring and joint-SFT wiring of the Nemotron backend.

Expected rows come from the fixture's separate ID table (``expected_ids``) and
from native embeddings of a separately built tiny model, never from the
backend under test. The sampler belongs to another slice: the generation
wiring tests put a recording stand-in in ``sys.modules`` and check the whole
call. Joint SFT runs on the S4b layout; its tests compare with the real
objective module under the documented keyed corruption
(``tests/nemotron_corruption_oracle.py``). The tests that run the real modules
skip as BLOCKED while those slices are not on this branch.

The pinned-template tests read the released ``chat_template.jinja`` from
``PRISM_NEMOTRON_CODE_DIR`` (never stored here) and check the layout against
that template's own rendering of the original turn text.
"""

from __future__ import annotations

import hashlib
import importlib
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from src.backends.execution import (
    BackendBatch,
    Example,
    GenerationOptions,
    Observation,
    Prompt,
    Turn,
    combine_terms,
)
from tests import nemotron_corruption_oracle as keyed
from tests.nemotron_text_fixture import (
    CHARACTERS,
    CHATML_TEMPLATE,
    FIRST_CHARACTER_ID,
    PLAIN_TOKENS,
    SPECIAL_TOKENS,
    embed_rows,
    expected_ids,
    pristine_model,
    tiny_backend,
)
from tests.nemotron_tiny import CODE_DIR_ENV, REQUIRE_NATIVE_ENV, _blocked, code_dir_or_skip

pytestmark = pytest.mark.unit

GENERATION_MODULE = "src.backends.nemotron_generation"
JOINT_SFT_MODULE = "src.backends.nemotron_joint_sft"
MASKED_ALIGNMENT = "nemotron_masked_alignment"
JOINT_SFT = "nemotron_joint_sft"
MASK = 100
EOS = 11
HIDDEN = 64
UNSCORED = -100
CONTROL_MESSAGE = "turn text may not carry BOS, role, end-of-turn, mask or unknown tokens"
THINKING_MESSAGE = (
    "assistant turn text may not carry thinking tags (the chat template runs without thinking)"
)


def _rows(count, seed):
    return torch.randn(count, HIDDEN, generator=torch.Generator().manual_seed(seed))


def _chat_pieces(rows=None, *, prompt="hi", answer="yo"):
    """Expected pieces of a user turn (continuous rows after its header) and a target answer."""
    pieces = [expected_ids("<s>", "<|im_start|>", "user\n")]
    if rows is not None:
        pieces.append(rows)
    pieces.append(expected_ids(prompt, "<|im_end|>", "\n", "<|im_start|>", "assistant\n"))
    pieces.append(expected_ids(answer, "<|im_end|>"))
    return pieces


def _chat_example(example_id="e", rows=None, *, prompt="hi", answer="yo"):
    observations = () if rows is None else (Observation(0, rows, "cam"),)
    turns = (Turn("user", prompt), Turn("assistant", answer, True))
    return Example(example_id, turns, observations)


def _size(piece):
    return int(piece.shape[0]) if isinstance(piece, torch.Tensor) else len(piece)


def _flatten(pieces, answer_piece=None):
    """Expected clean IDs, answer mask and continuous spans of a layout given as pieces."""
    ids, answer, spans, start = [], [], [], 0
    for index, piece in enumerate(pieces):
        size = _size(piece)
        if isinstance(piece, torch.Tensor):
            ids.extend([UNSCORED] * size)
            spans.append((start, start + size, piece))
        else:
            ids.extend(piece)
        answer.extend([index == answer_piece] * size)
        start += size
    return ids, answer, spans


def _assert_layout(sequence, pieces, answer_piece=None):
    ids, answer, spans = _flatten(pieces, answer_piece)
    assert sequence.token_ids.dtype == torch.long
    assert sequence.token_ids.tolist() == ids
    assert sequence.is_token.tolist() == [token != UNSCORED for token in ids]
    assert sequence.answer.tolist() == answer
    assert sequence.length == len(ids)
    bounds = [(start, stop) for start, stop, _ in sequence.segments]
    assert bounds[0][0] == 0 and bounds[-1][1] == len(ids)
    assert all(a[1] == b[0] for a, b in zip(bounds[:-1], bounds[1:], strict=True))
    continuous = [
        (start, stop, rows) for start, stop, rows in sequence.segments if rows is not None
    ]
    assert [(start, stop) for start, stop, _ in continuous] == [(a, b) for a, b, _ in spans]
    for (_, _, found), (_, _, rows) in zip(continuous, spans, strict=True):
        assert found is rows


def _detached(pieces):
    return [piece.detach() if isinstance(piece, torch.Tensor) else piece for piece in pieces]


def _oracle_rows(model, pieces):
    with torch.no_grad():
        return embed_rows(model, *_detached(pieces))


def _fixture_text(token_ids):
    """Decode fixture IDs without special tokens, from the fixture tables alone."""
    names = {value: key for key, value in PLAIN_TOKENS.items()}
    names.update({FIRST_CHARACTER_ID + i: c for i, c in enumerate(CHARACTERS)})
    special = set(SPECIAL_TOKENS.values())
    return "".join(names.get(t, f"<unused_{t}>") for t in token_ids if t not in special)


# ---------------------------------------------------------------- layout


def test_compile_places_observation_rows_after_the_role_header(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT_SFT)
    rows = _rows(2, 1)
    batch = backend.compile(
        [_chat_example(rows=rows)], mode="train", rng=torch.Generator().manual_seed(0)
    )
    assert batch.backend == "nemotron_diffusion"
    assert batch.mode == "train"
    assert batch.example_ids == ("e",)
    assert batch.target_tokens == 3
    assert batch.payload.policy == JOINT_SFT
    assert batch.payload.draws is None
    (sequence,) = batch.payload.sequences
    pieces = _chat_pieces(rows)
    _assert_layout(sequence, pieces, answer_piece=3)
    # Spelled out once: <s> <|im_start|> u s e r \n | two rows | h i <|im_end|> \n ...
    assert sequence.token_ids[:12].tolist() == [1, 10, 40, 38, 24, 37, 47, -100, -100, 27, 28, 11]
    assert sequence.token_ids[-3:].tolist() == [44, 34, 11]


def test_compile_places_each_observation_in_its_own_turn_in_order(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT_SFT)
    first, second, third = _rows(2, 1), _rows(1, 2), _rows(3, 3)
    turns = (
        Turn("system", "be brief"),
        Turn("user", "hi"),
        Turn("assistant", "ok"),
        Turn("user", "go"),
        Turn("assistant", "yo", True),
    )
    observations = (
        Observation(1, first, "cam"),
        Observation(3, second, "mic"),
        Observation(1, third, "imu"),
    )
    batch = backend.compile(
        [Example("e", turns, observations)], mode="eval", rng=torch.Generator().manual_seed(0)
    )
    pieces = [
        expected_ids(
            "<s>", "<|im_start|>", "system\n", "be brief", "<|im_end|>", "\n", "<|im_start|>"
        )
        + expected_ids("user\n"),
        first,
        third,
        expected_ids("hi", "<|im_end|>", "\n", "<|im_start|>", "assistant\n", "ok", "<|im_end|>")
        + expected_ids("\n", "<|im_start|>", "user\n"),
        second,
        expected_ids("go", "<|im_end|>", "\n", "<|im_start|>", "assistant\n"),
        expected_ids("yo", "<|im_end|>"),
    ]
    (sequence,) = batch.payload.sequences
    _assert_layout(sequence, pieces, answer_piece=6)
    assert batch.target_tokens == 3


def test_unsupervised_examples_keep_the_closing_text_and_have_no_answer(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer")
    rows = _rows(1, 4)
    example = Example(
        "plain", (Turn("user", "hi"), Turn("assistant", "ok")), (Observation(1, rows, "cam"),)
    )
    batch = backend.compile([example], mode="eval", rng=torch.Generator().manual_seed(0))
    pieces = [
        expected_ids("<s>", "<|im_start|>", "user\n", "hi", "<|im_end|>", "\n", "<|im_start|>")
        + expected_ids("assistant\n"),
        rows,
        expected_ids("ok", "<|im_end|>", "\n"),
    ]
    (sequence,) = batch.payload.sequences
    _assert_layout(sequence, pieces)
    assert batch.target_tokens == 0
    # No target answer: nothing to corrupt, so there is no draw at all.
    assert batch.payload.draws == (None,)
    assert dict(batch.payload.corruption) == {}


def test_plain_added_tokens_stay_in_user_text_but_not_in_assistant_text(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT_SFT)
    rng = torch.Generator().manual_seed(0)
    batch = backend.compile([_chat_example(prompt="<think>ok</think>hi")], mode="train", rng=rng)
    (sequence,) = batch.payload.sequences
    prompt = expected_ids("<think>", "ok", "</think>", "hi")
    assert prompt[0] == 12 and prompt[3] == 13
    head, _, answer = _chat_pieces()
    tail = expected_ids("<|im_end|>", "\n", "<|im_start|>", "assistant\n")
    _assert_layout(sequence, [head, prompt + tail, answer], answer_piece=2)
    # The rule holds under any template: the backend renders without thinking.
    message = f"example 'e' answer contains '<think>'; {THINKING_MESSAGE}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.compile([_chat_example(answer="<think>ok</think>yo")], mode="train", rng=rng)


def _redraw(rng_seed, keyed_answers, eps):
    """The documented keyed rule: one batch seed, then one generator per answer."""
    seed, after = keyed.batch_seed(rng_seed)
    found = []
    for key, turn, answer in keyed_answers:
        if not any(answer):
            found.append(None)
            continue
        draw = keyed.answer_draw(seed, key, turn, sum(answer), eps)
        found.append((draw.t, draw.p, keyed.sequence_mask(answer, draw)))
    return found, after


def test_masked_alignment_draws_one_time_per_example_and_masks_only_answer_rows(tmp_path):
    eps = 0.25
    backend = tiny_backend(tmp_path / "tokenizer", eps=eps)
    rows = _rows(2, 5)
    examples = [
        _chat_example("a", rows, answer="yo yo yo"),
        _chat_example("b", prompt="go", answer="ok"),
        Example("c", (Turn("user", "no answer"),)),
    ]
    layouts = [
        _flatten(_chat_pieces(rows, answer="yo yo yo"), 3),
        _flatten(_chat_pieces(prompt="go", answer="ok"), 2),
        _flatten([expected_ids("<s>", "<|im_start|>", "user\n", "no answer", "<|im_end|>", "\n")]),
    ]
    answers = [answer for _, answer, _ in layouts]
    named = [
        (example.example_id, 1, answer) for example, answer in zip(examples, answers, strict=True)
    ]

    def partial(found):
        selected = int(found[0][2].sum())
        return 0 < selected < sum(answers[0])

    seed = next(s for s in range(200) if partial(_redraw(s, named, eps)[0]))
    rng = torch.Generator().manual_seed(seed)
    batch = backend.compile(examples, mode="train", rng=rng)
    expected, oracle_rng = _redraw(seed, named, eps)
    draws = batch.payload.draws
    assert len(draws) == 3
    for draw, (time, keep, selected) in zip(draws[:2], expected[:2], strict=True):
        assert draw.t.dtype == draw.p.dtype == torch.float32
        assert draw.t.shape == draw.p.shape == ()
        assert torch.equal(draw.t, time)
        torch.testing.assert_close(draw.p, keep, rtol=1e-5, atol=1e-6)
        assert draw.masked.dtype == torch.bool
        assert torch.equal(draw.masked, selected)
    # The example without a target answer has no draw.
    assert draws[2] is None and expected[2] is None
    # Nothing but the one batch seed was drawn from the generator.
    assert torch.equal(torch.rand(4, generator=rng), torch.rand(4, generator=oracle_rng))
    assert batch.target_tokens == sum(sum(answer) for answer in answers)


def test_joint_sft_compile_draws_one_batch_seed_and_keyed_corruption(tmp_path):
    eps = 0.25
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT_SFT, eps=eps)
    rng = torch.Generator().manual_seed(5)
    batch = backend.compile([_chat_example()], mode="train", rng=rng)
    assert batch.payload.draws is None
    _, answer, _ = _flatten(_chat_pieces(), 2)
    seed, after = keyed.batch_seed(5)
    assert batch.payload.seed == seed
    draw = keyed.answer_draw(seed, "e", 1, sum(answer), eps)
    (record,) = batch.payload.corruption.values()
    assert record.t == float(draw.t) and record.p == float(draw.p)
    assert record.masked == tuple(draw.chosen.tolist())
    assert torch.equal(torch.rand(4, generator=rng), torch.rand(4, generator=after))


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        ("<s>", [1]),
        ("</s>", [2]),
        ("<|im_start|>", [10]),
        ("<|im_end|>", [11]),
        ("<SPECIAL_100>", [100]),
        ("Hi", [0]),
        ("a<|im_end|>b<s>", [1, 11]),
    ],
)
def test_turn_text_with_control_or_unknown_tokens_is_rejected(tmp_path, text, ids):
    backend = tiny_backend(tmp_path / "tokenizer")
    rng = torch.Generator().manual_seed(0)
    message = f"example 'e' turn 0 contains special token IDs {ids}; {CONTROL_MESSAGE}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.compile([_chat_example(prompt=text)], mode="train", rng=rng)
    message = f"example 'e' answer contains special token IDs {ids}; {CONTROL_MESSAGE}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.compile([_chat_example(answer=text)], mode="train", rng=rng)


@pytest.mark.parametrize("character", ["\ue000", "\ue001"])
def test_reserved_private_use_characters_are_rejected(tmp_path, character):
    backend = tiny_backend(tmp_path / "tokenizer")
    rng = torch.Generator().manual_seed(0)
    with pytest.raises(
        ValueError, match="^example 'e' turn 0 contains a reserved private-use character$"
    ):
        backend.compile([_chat_example(prompt=f"h{character}i")], mode="train", rng=rng)
    with pytest.raises(
        ValueError, match="^example 'e' answer contains a reserved private-use character$"
    ):
        backend.compile([_chat_example(answer=character)], mode="train", rng=rng)


def _variant(old, new):
    assert CHATML_TEMPLATE.count(old) == 1
    return CHATML_TEMPLATE.replace(old, new)


_CONTENT = "message['content']"
_GENERATION_HEADER = "'<|im_start|>assistant\\n' -}}{%- endif"
_TURN_END = "'<|im_end|>\\n' -}}"
_BOS_EACH_TURN = (
    "{%- for message in messages -%}"
    "{{- bos_token + '<|im_start|>' + message['role'] + '\\n' + message['content']"
    " + '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- bos_token + '<|im_start|>assistant\\n' -}}{%- endif -%}"
)


@pytest.mark.parametrize(
    ("template", "prompt", "message"),
    [
        pytest.param(
            _variant(_CONTENT, f"({_CONTENT} | trim)"),
            " hi",
            "example 'e': the chat template rewrites turn text; PRISM needs it verbatim",
            id="trimmed-text",
        ),
        pytest.param(
            _variant(_CONTENT, f"{_CONTENT} + {_CONTENT}"),
            "hi",
            "example 'e': the chat template must render turn 0's content exactly once, in order",
            id="content-twice",
        ),
        pytest.param(
            _variant("for message in messages", "for message in messages | reverse"),
            "hi",
            "example 'e': the chat template must render turn 1's content exactly once, in order",
            id="turns-reversed",
        ),
        pytest.param(
            _variant(_CONTENT, f"{_CONTENT} + {_CONTENT}[:1]"),
            "hi",
            "example 'e': the chat template rendered turn content outside its turn",
            id="content-leaks",
        ),
        pytest.param(
            _variant(_GENERATION_HEADER, "'<|im_start|>assistant\\n<think>\\n' -}}{%- endif"),
            "hi",
            "example 'e': the answer header differs from the generation prompt",
            id="thinking-generation-header",
        ),
        pytest.param(
            _variant(
                "{{- bos_token -}}",
                "{{- bos_token -}}{%- if messages[-1]['role'] == 'assistant' -%}x{%- endif -%}",
            ),
            "hi",
            "example 'e': the template renders the history differently with the answer",
            id="history-depends-on-answer",
        ),
        pytest.param(
            _variant(
                _TURN_END,
                "('</s>' if message['role'] == 'assistant' else '<|im_end|>') + '\\n' -}}",
            ),
            "hi",
            "example 'e': the template must close the answer with '<|im_end|>'",
            id="wrong-closing",
        ),
        pytest.param(
            _BOS_EACH_TURN,
            "hi",
            "example 'e': BOS may appear once, as the first row; found rows [0, 11]",
            id="bos-twice",
        ),
    ],
)
def test_template_problems_fail_precisely(tmp_path, template, prompt, message):
    backend = tiny_backend(tmp_path / "tokenizer", files={"template": template})
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.compile(
            [_chat_example(prompt=prompt)], mode="train", rng=torch.Generator().manual_seed(0)
        )


def test_a_template_that_renders_nothing_is_rejected(tmp_path):
    template = "{%- for message in messages -%}{{- message['content'] -}}{%- endfor -%}"
    backend = tiny_backend(tmp_path / "tokenizer", files={"template": template})
    with pytest.raises(ValueError, match="^example 'e' renders to no rows$"):
        backend.compile(
            [Example("e", (Turn("user", ""),))], mode="eval", rng=torch.Generator().manual_seed(0)
        )


def test_tokenization_must_not_change_across_template_boundaries(tmp_path):
    # A merged "\nh" token joins the role header's newline with the turn text.
    backend = tiny_backend(tmp_path / "tokenizer", files={"merges": [("\n", "h")]})
    rng = torch.Generator().manual_seed(0)
    with pytest.raises(
        ValueError, match="^example 'e': tokenization changes across a template boundary$"
    ):
        backend.compile([_chat_example(prompt="hi")], mode="train", rng=rng)
    batch = backend.compile([_chat_example(prompt="go")], mode="train", rng=rng)
    _assert_layout(batch.payload.sequences[0], _chat_pieces(prompt="go"), answer_piece=2)


def test_observation_width_must_match_the_input_width(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer")
    example = Example(
        "e",
        (Turn("user", "hi"), Turn("assistant", "yo", True)),
        (Observation(0, torch.zeros(2, HIDDEN // 2), "cam"),),
    )
    message = "example 'e': observation 'cam' has width 32; the backend input width is 64"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.compile([example], mode="train", rng=torch.Generator().manual_seed(0))


def test_a_target_needs_a_prompt_turn(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer")
    example = Example("e", (Turn("assistant", "yo", True),))
    with pytest.raises(
        ValueError, match="^example 'e': a target answer needs at least one prompt turn$"
    ):
        backend.compile([example], mode="train", rng=torch.Generator().manual_seed(0))


def test_the_row_budget_is_enforced(tmp_path):
    rows = len(_flatten(_chat_pieces())[0])
    assert rows == 25
    options = {"sampling": {"block_length": 4}, "max_new_tokens": 4}
    tight = tiny_backend(tmp_path / "tight", max_sequence_rows=rows - 1, **options)
    with pytest.raises(ValueError, match="^example 'e' needs 25 rows; max_sequence_rows is 24$"):
        tight.compile([_chat_example()], mode="train", rng=torch.Generator().manual_seed(0))
    exact = tiny_backend(tmp_path / "exact", max_sequence_rows=rows, **options)
    batch = exact.compile([_chat_example()], mode="train", rng=torch.Generator().manual_seed(0))
    assert batch.payload.sequences[0].length == rows


def test_compile_rejects_bad_arguments(tmp_path):
    backend = tiny_backend(tmp_path / "tokenizer")
    rng = torch.Generator().manual_seed(0)
    example = _chat_example()
    with pytest.raises(TypeError, match="^rng must be a torch.Generator$"):
        backend.compile([example], mode="train", rng=None)
    for examples in ([], [Prompt("r", (Turn("user", "hi"),))], [example, "e"]):
        with pytest.raises(ValueError, match="^compile needs a nonempty sequence of Example$"):
            backend.compile(examples, mode="train", rng=rng)
    with pytest.raises(ValueError, match=re.escape("mode must be one of ['eval', 'train']")):
        backend.compile([example], mode="test", rng=rng)
    with pytest.raises(ValueError, match="^example_ids must be distinct$"):
        backend.compile([example, _chat_example()], mode="train", rng=rng)


def test_training_terms_reject_foreign_or_mismatched_batches(tmp_path):
    from src.backends.nemotron_adapter import NemotronPayload

    masked = tiny_backend(tmp_path / "masked")
    joint = tiny_backend(tmp_path / "joint", policy=JOINT_SFT)
    rng = torch.Generator().manual_seed(0)
    masked_batch = masked.compile([_chat_example()], mode="train", rng=rng)
    joint_batch = joint.compile([_chat_example()], mode="train", rng=rng)

    def batch(backend, payload):
        return BackendBatch(backend, "train", ("e",), payload, 3)

    for wrong in (object(), batch("u2_native", masked_batch.payload)):
        with pytest.raises(ValueError, match="^training_terms needs a nemotron_diffusion batch$"):
            masked.training_terms(wrong, rng=rng)
    expected = "^the batch was not compiled for policy 'nemotron_masked_alignment'$"
    for wrong in (joint_batch, batch("nemotron_diffusion", {"policy": MASKED_ALIGNMENT})):
        with pytest.raises(ValueError, match=expected):
            masked.training_terms(wrong, rng=rng)
    with pytest.raises(
        ValueError, match="^the batch was not compiled for policy 'nemotron_joint_sft'$"
    ):
        joint.training_terms(masked_batch, rng=rng)
    undrawn = NemotronPayload(MASKED_ALIGNMENT, masked_batch.payload.sequences, None)
    with pytest.raises(ValueError, match="^the batch has no masked-alignment corruption$"):
        masked.training_terms(batch("nemotron_diffusion", undrawn), rng=rng)


# -------------------------------------------------------- joint SFT wiring


@pytest.fixture
def encoded(monkeypatch):
    """Record every ``encode_layout`` call (layout and input rows), then run it."""
    from src.layout import nemotron as layout_module

    calls = []
    original = layout_module.encode_layout

    def record(model, layout, rows):
        calls.append((layout, rows.detach().clone()))
        return original(model, layout, rows)

    monkeypatch.setattr(layout_module, "encode_layout", record)
    return calls


def test_joint_sft_terms_match_the_objective_under_the_keyed_corruption(tmp_path, encoded):
    joint = _slice_module("nemotron_joint_sft", "C3")
    from src.layout import nemotron as layout_module

    eps = 0.002
    backend = tiny_backend(
        tmp_path / "tokenizer", policy=JOINT_SFT, diffusion_coefficient=0.25, eps=eps
    )
    leaf = _rows(2, 6).requires_grad_()
    examples = [_chat_example("a", leaf), _chat_example("b", prompt="go", answer="ok")]
    rng = torch.Generator().manual_seed(21)
    batch = backend.compile(examples, mode="train", rng=rng)
    seed, after = keyed.batch_seed(21)
    assert batch.payload.seed == seed
    terms = backend.training_terms(batch, rng=rng)
    # compile drew the one batch seed; training drew nothing.
    assert torch.equal(rng.get_state(), after.get_state())
    assert isinstance(terms, tuple) and len(terms) == 2

    oracle = pristine_model().requires_grad_(False)
    oracle_leaf = leaf.detach().clone().requires_grad_()
    pieces = [_chat_pieces(oracle_leaf), _chat_pieces(prompt="go", answer="ok")]
    sequences, records, masks = [], [], []
    for example, layout in zip(examples, pieces, strict=True):
        ids, answer, _ = _flatten(layout, len(layout) - 1)
        sequences.append(
            joint.JointSftSequence(
                clean_embeds=embed_rows(oracle, *layout),
                target_ids=torch.tensor(ids),
                answer=torch.tensor(answer),
                positions=torch.arange(len(ids)),
            )
        )
        draw = keyed.answer_draw(seed, example.example_id, 1, sum(answer), eps)
        masks.append(draw.chosen)
        records.append(joint.BlockCorruption(draw.t, keyed.sequence_mask(answer, draw)))
    expected = joint.joint_sft_terms(
        oracle,
        sequences,
        block_length=4,
        mask_token_id=MASK,
        diffusion_coefficient=0.25,
        eps=eps,
        corruption=records,
    )
    for found, want in zip(terms, expected, strict=True):
        assert found.name == want.name
        assert found.coefficient == want.coefficient
        assert torch.equal(found.rows, want.rows)
        assert torch.equal(found.effective_weight, want.effective_weight)
        torch.testing.assert_close(found.loss_sum, want.loss_sum, rtol=1e-5, atol=1e-6)

    # One S4b joint SFT task per example; its clean rows are the native rows
    # and its noisy rows hold the mask embedding exactly where the oracle masks.
    assert len(encoded) == 2
    mask_row = _oracle_rows(oracle, [[MASK]])[0]
    for (part, rows), layout, chosen in zip(encoded, pieces, masks, strict=True):
        assert part.mode == layout_module.JOINT_SFT
        clean = [row for row in part.rows if row.kind != layout_module.NOISY]
        noisy = [row for row in part.rows if row.kind == layout_module.NOISY]
        native = _oracle_rows(oracle, layout)
        assert rows.dtype == torch.float32 and rows.shape[0] == len(clean) + len(noisy)
        torch.testing.assert_close(rows[: len(clean)], native, rtol=1e-5, atol=1e-6)
        answer = native[-len(noisy) :]
        for index, row in enumerate(noisy):
            want = mask_row if bool(chosen[row.offset]) else answer[row.offset]
            torch.testing.assert_close(rows[len(clean) + index], want, rtol=1e-5, atol=1e-6)

    combine_terms(terms).backward()
    combine_terms(expected).backward()
    torch.testing.assert_close(leaf.grad, oracle_leaf.grad, rtol=1e-5, atol=1e-6)
    assert all(parameter.grad is None for parameter in backend.module.parameters())


def test_joint_sft_needs_a_target_answer_in_every_example(tmp_path, encoded):
    backend = tiny_backend(tmp_path / "tokenizer", policy=JOINT_SFT)
    examples = [_chat_example("a"), Example("plain", (Turn("user", "hi"),))]
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(0))
    assert batch.target_tokens == 3
    with pytest.raises(
        ValueError, match="^example 'plain' has no target answer; nemotron_joint_sft needs one$"
    ):
        backend.training_terms(batch, rng=torch.Generator().manual_seed(1))
    assert encoded == []


# ------------------------------------------------------- generation wiring


@dataclass(frozen=True)
class _Sampling:
    """Stand-in for the sampler's ``DiffusionSampling`` (same fields, compared by value)."""

    block_length: int
    threshold: float | None
    temperature: float
    causal_context: bool
    use_cache: bool


def _trace(ids, stop_reason="eoa", *, route="diffusion", error=None):
    return SimpleNamespace(
        committed_ids=tuple(ids),
        stop_reason=stop_reason,
        route=route,
        nfe=3,
        total_forwards=5,
        error=error,
    )


@pytest.fixture
def sampler(monkeypatch):
    """Install a recording stand-in for ``src.backends.nemotron_generation``."""
    record = SimpleNamespace(calls=[], traces=[])

    def recorder(kind):
        def call(model, prompt_embeds, **kwargs):
            embeds = list(prompt_embeds)
            record.calls.append((kind, model, embeds, kwargs, torch.is_grad_enabled()))
            return list(record.traces)

        return call

    module = types.ModuleType(GENERATION_MODULE)
    module.DiffusionSampling = _Sampling
    module.diffusion_generate = recorder("diffusion")
    module.causal_generate_diagnostic = recorder("causal_diagnostic")
    monkeypatch.setitem(sys.modules, GENERATION_MODULE, module)
    return record


def _generation_backend(folder, **options):
    settings = {
        "sampling": {"block_length": 8, "threshold": 0.5, "temperature": 0.7},
        "max_new_tokens": 16,
        "max_sequence_rows": 64,
        **options,
    }
    return tiny_backend(folder, **settings)


def _prompt_pieces(rows=None, *, prompt="hi"):
    return _chat_pieces(rows, prompt=prompt)[:-1]


_SYSTEM_PROMPT_PIECES = [
    expected_ids("<s>", "<|im_start|>", "system\n", "be brief", "<|im_end|>", "\n")
    + expected_ids("<|im_start|>", "user\n", "go", "<|im_end|>", "\n")
    + expected_ids("<|im_start|>", "assistant\n")
]


def test_generate_passes_prompt_rows_and_merged_settings_to_the_sampler(tmp_path, sampler):
    backend = _generation_backend(tmp_path / "tokenizer")
    rows = _rows(2, 3).requires_grad_()
    prompts = [
        Prompt("r1", (Turn("user", "hi"),), (Observation(0, rows, "cam"),)),
        Prompt("r2", (Turn("system", "be brief"), Turn("user", "go"))),
    ]
    sampler.traces = [
        _trace(expected_ids("ok")),
        _trace(expected_ids("yo", "<|im_start|>"), "length"),
    ]
    rng = torch.Generator().manual_seed(9)
    completions = backend.generate(prompts, GenerationOptions(5, {"use_cache": False}), rng=rng)

    ((kind, model, embeds, kwargs, grad_enabled),) = sampler.calls
    assert kind == "diffusion"
    assert model is backend.module
    assert grad_enabled is False
    assert kwargs.pop("generator") is rng
    assert kwargs == {
        "max_new_tokens": 5,
        "sampling": _Sampling(8, 0.5, 0.7, True, False),
        "mask_token_id": MASK,
        "eos_token_ids": (EOS,),
    }
    oracle = pristine_model()
    expected = [
        _oracle_rows(oracle, _prompt_pieces(rows)),
        _oracle_rows(oracle, _SYSTEM_PROMPT_PIECES),
    ]
    assert len(embeds) == 2
    for found, want in zip(embeds, expected, strict=True):
        assert not found.requires_grad
        assert found.dtype == torch.float32
        torch.testing.assert_close(found, want, rtol=1e-5, atol=1e-6)

    assert [completion.request_id for completion in completions] == ["r1", "r2"]
    assert [completion.token_ids for completion in completions] == [
        tuple(expected_ids("ok")),
        tuple(expected_ids("yo", "<|im_start|>")),
    ]
    assert [completion.text for completion in completions] == ["ok", "yo"]
    assert [completion.stop_reason for completion in completions] == ["eoa", "length"]
    for completion in completions:
        assert dict(completion.diagnostics) == {
            "route": "diffusion",
            "nfe": 3,
            "total_forwards": 5,
            "error": None,
        }
    assert rows.grad is None


def test_generate_reports_the_sampler_error_code(tmp_path, sampler):
    backend = _generation_backend(tmp_path / "tokenizer")
    sampler.traces = [_trace(expected_ids("o"), "error", error="unresolved_mask")]
    (completion,) = backend.generate(
        [Prompt("r", (Turn("user", "hi"),))],
        GenerationOptions(4),
        rng=torch.Generator().manual_seed(0),
    )
    assert completion.stop_reason == "error"
    assert completion.token_ids == tuple(expected_ids("o"))
    assert dict(completion.diagnostics) == {
        "route": "diffusion",
        "nfe": 3,
        "total_forwards": 5,
        "error": "unresolved_mask",
    }


@pytest.mark.parametrize(
    ("traces", "message"),
    [
        pytest.param(
            [_trace([20], route="causal_diagnostic"), _trace([21])],
            "prompt 'r1': expected a 'diffusion' trace, got 'causal_diagnostic'",
            id="diagnostic-route",
        ),
        pytest.param(
            [_trace([20]), _trace([21, MASK])],
            "prompt 'r2': a mask ID was committed as text",
            id="mask-committed",
        ),
        pytest.param([_trace([20])], "the sampler returned 1 traces for 2 prompts", id="count"),
    ],
)
def test_generate_refuses_traces_off_the_diffusion_route(tmp_path, sampler, traces, message):
    backend = _generation_backend(tmp_path / "tokenizer")
    sampler.traces = traces
    prompts = [Prompt("r1", (Turn("user", "hi"),)), Prompt("r2", (Turn("user", "go"),))]
    with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
        backend.generate(prompts, GenerationOptions(4), rng=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    ("options", "prompt", "message"),
    [
        pytest.param(
            GenerationOptions(4, {"steps": 3}),
            "hi",
            "unknown nemotron_diffusion option 'native.steps'; allowed: native.block_length, "
            "native.threshold, native.temperature, native.causal_context, native.use_cache",
            id="unknown-native",
        ),
        pytest.param(
            GenerationOptions(4, {"use_cache": False, "causal_context": False}),
            "hi",
            "nemotron_diffusion option 'native.use_cache' false recomputes the causal prefix "
            "in every forward, so it needs native.causal_context true",
            id="contradiction",
        ),
        pytest.param(
            GenerationOptions(4, {"threshold": 0.0}),
            "hi",
            "nemotron_diffusion option 'native.threshold' must be in (0, 1]; got 0.0",
            id="threshold",
        ),
        pytest.param(
            GenerationOptions(17),
            "hi",
            "max_new_tokens 17 exceeds the backend budget 16",
            id="budget",
        ),
        pytest.param(
            GenerationOptions(4),
            "hi<|im_end|>",
            f"prompt 'r' turn 0 contains special token IDs [11]; {CONTROL_MESSAGE}",
            id="control-token",
        ),
    ],
)
def test_generate_rejects_bad_requests_before_sampling(tmp_path, sampler, options, prompt, message):
    backend = _generation_backend(tmp_path / "tokenizer")
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.generate(
            [Prompt("r", (Turn("user", prompt),))], options, rng=torch.Generator().manual_seed(0)
        )
    assert sampler.calls == []


def test_generation_arguments_are_checked(tmp_path, sampler):
    backend = _generation_backend(tmp_path / "tokenizer")
    prompt = Prompt("r", (Turn("user", "hi"),))
    rng = torch.Generator().manual_seed(0)
    with pytest.raises(TypeError, match="^rng must be a torch.Generator$"):
        backend.generate([prompt], GenerationOptions(4), rng=None)
    with pytest.raises(TypeError, match="^options must be GenerationOptions$"):
        backend.generate([prompt], {"max_new_tokens": 4}, rng=rng)
    with pytest.raises(TypeError, match="^options must be GenerationOptions$"):
        backend.generate_causal_diagnostic([prompt], {"max_new_tokens": 4})
    for prompts in ([], [_chat_example()]):
        with pytest.raises(ValueError, match="^generation needs a nonempty sequence of Prompt$"):
            backend.generate(prompts, GenerationOptions(4), rng=rng)
        with pytest.raises(ValueError, match="^generation needs a nonempty sequence of Prompt$"):
            backend.generate_causal_diagnostic(prompts, GenerationOptions(4))
    assert sampler.calls == []


def test_generation_row_budget_counts_whole_blocks(tmp_path, sampler):
    prompt = Prompt("r", (Turn("user", "hi"),))
    prompt_rows = len(_flatten(_prompt_pieces())[0])
    assert prompt_rows == 22
    options = {"sampling": {"block_length": 8}, "max_new_tokens": 8}
    tight = tiny_backend(tmp_path / "tight", max_sequence_rows=24, **options)
    rng = torch.Generator().manual_seed(0)
    message = "prompt 'r' needs 22 + 8 rows (whole blocks of 8); max_sequence_rows is 24"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        tight.generate([prompt], GenerationOptions(1), rng=rng)
    message = "prompt 'r' needs 22 + 4 rows (whole blocks of 4); max_sequence_rows is 24"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        tight.generate([prompt], GenerationOptions(1, {"block_length": 4}), rng=rng)
    assert sampler.calls == []
    # The causal diagnostic decodes token by token: 22 + 2 rows fit, 22 + 3 do not.
    sampler.traces = [_trace(expected_ids("ok"), "length", route="causal_diagnostic")]
    (completion,) = tight.generate_causal_diagnostic([prompt], GenerationOptions(2))
    assert completion.token_ids == tuple(expected_ids("ok"))
    message = "prompt 'r' needs 22 + 3 rows; max_sequence_rows is 24"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        tight.generate_causal_diagnostic([prompt], GenerationOptions(3))
    assert len(sampler.calls) == 1
    # Exactly one whole block fits.
    fits = tiny_backend(tmp_path / "fits", max_sequence_rows=30, **options)
    sampler.traces = [_trace(expected_ids("ok"))]
    (completion,) = fits.generate([prompt], GenerationOptions(1), rng=rng)
    assert completion.token_ids == tuple(expected_ids("ok"))
    assert sampler.calls[-1][3]["max_new_tokens"] == 1


def test_causal_diagnostic_is_labelled_and_takes_no_sampler_settings(tmp_path, sampler):
    backend = _generation_backend(tmp_path / "tokenizer")
    rows = _rows(2, 4).requires_grad_()
    prompts = [Prompt("r", (Turn("user", "hi"),), (Observation(0, rows, "cam"),))]
    sampler.traces = [
        _trace(expected_ids("ok", "<|im_start|>"), "length", route="causal_diagnostic")
    ]
    (completion,) = backend.generate_causal_diagnostic(prompts, GenerationOptions(3))

    ((kind, model, embeds, kwargs, grad_enabled),) = sampler.calls
    assert kind == "causal_diagnostic"
    assert model is backend.module
    assert grad_enabled is False
    assert kwargs == {"max_new_tokens": 3, "eos_token_ids": (EOS,)}
    (found,) = embeds
    assert not found.requires_grad
    expected = _oracle_rows(pristine_model(), _prompt_pieces(rows))
    torch.testing.assert_close(found, expected, rtol=1e-5, atol=1e-6)
    assert completion.request_id == "r"
    assert completion.token_ids == tuple(expected_ids("ok", "<|im_start|>"))
    assert completion.text == "ok"
    assert completion.stop_reason == "length"
    assert dict(completion.diagnostics) == {
        "route": "causal_diagnostic",
        "nfe": 3,
        "total_forwards": 5,
        "error": None,
    }

    sampler.traces = [_trace(expected_ids("ok"))]
    with pytest.raises(
        RuntimeError, match="^prompt 'r': expected a 'causal_diagnostic' trace, got 'diffusion'$"
    ):
        backend.generate_causal_diagnostic(prompts, GenerationOptions(3))
    message = (
        "the causal diagnostic is greedy and takes no native sampler settings; got ['threshold']"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        backend.generate_causal_diagnostic(prompts, GenerationOptions(3, {"threshold": 0.5}))
    assert len(sampler.calls) == 2


# ----------------------------------------------- the real slice modules


def _slice_module(name, slice_name):
    """Import a slice module; if it is missing, skip as BLOCKED (fail when native is required)."""
    qualified = f"src.backends.{name}"
    try:
        return importlib.import_module(qualified)
    except ModuleNotFoundError as error:
        if error.name != qualified:
            raise
        _blocked(f"{qualified} (slice {slice_name}) is not on this branch")


@pytest.mark.parametrize("required", ["0", "1"])
def test_a_missing_slice_module_is_blocked_unless_native_is_required(monkeypatch, required):
    monkeypatch.setitem(sys.modules, GENERATION_MODULE, None)
    monkeypatch.setenv(REQUIRE_NATIVE_ENV, required)
    reason = f"BLOCKED: {GENERATION_MODULE} (slice C2) is not on this branch"
    if required == "1":
        outcome = pytest.fail.Exception
        reason += f" ({REQUIRE_NATIVE_ENV}=1 does not allow skipping)"
    else:
        outcome = pytest.skip.Exception
    with pytest.raises(outcome, match=f"^{re.escape(reason)}$"):
        _slice_module("nemotron_generation", "C2")


def test_bounded_generation_with_the_sampler_module(tmp_path):
    generation = _slice_module("nemotron_generation", "C2")
    backend = tiny_backend(
        tmp_path / "tokenizer",
        sampling={"block_length": 4},
        max_new_tokens=8,
        max_sequence_rows=64,
    )
    rows = _rows(2, 7)
    prompts = [
        Prompt("r1", (Turn("user", "hi"),), (Observation(0, rows, "cam"),)),
        Prompt("r2", (Turn("system", "be brief"), Turn("user", "go"))),
    ]
    oracle = pristine_model()
    embeds = [
        _oracle_rows(oracle, _prompt_pieces(rows)),
        _oracle_rows(oracle, _SYSTEM_PROMPT_PIECES),
    ]
    settings = generation.DiffusionSampling(
        block_length=4, threshold=0.9, temperature=0.0, causal_context=True, use_cache=True
    )

    completions = backend.generate(
        prompts, GenerationOptions(6), rng=torch.Generator().manual_seed(11)
    )
    traces = generation.diffusion_generate(
        oracle,
        embeds,
        max_new_tokens=6,
        sampling=settings,
        mask_token_id=MASK,
        eos_token_ids=(EOS,),
        generator=torch.Generator().manual_seed(11),
    )
    assert [completion.request_id for completion in completions] == ["r1", "r2"]
    for completion, trace in zip(completions, traces, strict=True):
        assert trace.route == "diffusion"
        assert completion.token_ids == tuple(trace.committed_ids)
        assert len(completion.token_ids) <= 6
        assert MASK not in completion.token_ids
        assert completion.stop_reason == trace.stop_reason
        assert completion.stop_reason in ("eoa", "length")
        assert completion.text == _fixture_text(completion.token_ids)
        assert dict(completion.diagnostics) == {
            "route": "diffusion",
            "nfe": trace.nfe,
            "total_forwards": trace.total_forwards,
            "error": None,
        }

    diagnostics = backend.generate_causal_diagnostic(prompts, GenerationOptions(5))
    causal = generation.causal_generate_diagnostic(
        oracle, embeds, max_new_tokens=5, eos_token_ids=(EOS,)
    )
    for completion, trace in zip(diagnostics, causal, strict=True):
        assert trace.route == "causal_diagnostic"
        assert not trace.is_diffusion_run
        assert completion.token_ids == tuple(trace.committed_ids)
        assert len(completion.token_ids) <= 5
        assert completion.stop_reason == trace.stop_reason
        assert completion.diagnostics["route"] == "causal_diagnostic"


def test_joint_sft_with_the_objective_module(tmp_path):
    joint = _slice_module("nemotron_joint_sft", "C3")
    backend = tiny_backend(
        tmp_path / "tokenizer", policy=JOINT_SFT, diffusion_coefficient=0.25, eps=0.002
    )
    leaf = _rows(2, 8).requires_grad_()
    batch = backend.compile(
        [_chat_example(rows=leaf)], mode="train", rng=torch.Generator().manual_seed(0)
    )
    rng = torch.Generator().manual_seed(5)
    terms = backend.training_terms(batch, rng=rng)
    assert torch.equal(rng.get_state(), torch.Generator().manual_seed(5).get_state())
    combine_terms(terms).backward()

    oracle = pristine_model().requires_grad_(False)
    oracle_leaf = leaf.detach().clone().requires_grad_()
    pieces = _chat_pieces(oracle_leaf)
    ids, answer, _ = _flatten(pieces, 3)
    sequence = joint.JointSftSequence(
        clean_embeds=embed_rows(oracle, *pieces),
        target_ids=torch.tensor(ids),
        answer=torch.tensor(answer),
        positions=torch.arange(len(ids)),
    )
    # The documented keyed rule: batch seed from compile's generator, example "e", turn 1.
    seed, _ = keyed.batch_seed(0)
    draw = keyed.answer_draw(seed, "e", 1, sum(answer), 0.002)
    expected = joint.joint_sft_terms(
        oracle,
        [sequence],
        block_length=4,
        mask_token_id=MASK,
        diffusion_coefficient=0.25,
        eps=0.002,
        corruption=[joint.BlockCorruption(draw.t, keyed.sequence_mask(answer, draw))],
    )
    combine_terms(expected).backward()

    assert [term.name for term in terms] == ["nemotron_causal_ce", "nemotron_block_diffusion"]
    for found, want in zip(terms, expected, strict=True):
        assert found.name == want.name
        assert found.coefficient == want.coefficient
        assert torch.equal(found.rows, want.rows)
        assert torch.equal(found.effective_weight, want.effective_weight)
        torch.testing.assert_close(found.loss_sum, want.loss_sum, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(leaf.grad, oracle_leaf.grad, rtol=1e-5, atol=1e-6)
    assert all(parameter.grad is None for parameter in backend.module.parameters())


# ------------------------------------------------- the pinned chat template

# Fixed text of the pinned template: no BOS, an empty system block when there
# is no system turn, and an empty thinking block in every assistant header.
_NATIVE_HEAD = ("<|im_start|>", "system\n", "<|im_end|>", "\n", "<|im_start|>", "user\n")
_NATIVE_ASSISTANT = ("<|im_end|>", "\n", "<|im_start|>", "assistant\n", "<think>", "</think>")
_NATIVE_USER = ("<|im_end|>", "\n", "<|im_start|>", "user\n")


def _native_template():
    """Return the pinned chat template from the code folder, or skip as BLOCKED.

    The template is NVIDIA's file and is never stored in this repository: stage
    the pinned ``chat_template.jinja`` in the code folder. Another file fails.
    """
    from src.backends.nemotron_adapter import CHAT_TEMPLATE_FILE, RELEASED_CHAT_TEMPLATE_GIT_BLOB

    path = Path(code_dir_or_skip(require_runtime=False)) / CHAT_TEMPLATE_FILE
    if not path.is_file():
        _blocked(f"stage the pinned {CHAT_TEMPLATE_FILE} in {CODE_DIR_ENV}")
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    assert blob == RELEASED_CHAT_TEMPLATE_GIT_BLOB, f"{CHAT_TEMPLATE_FILE} is not the pinned file"
    return data.decode("utf-8")


def _native_render(template, turns, *, add_generation_prompt):
    """The pinned template's own rendering of the original turn text (transformers' sandbox)."""
    from transformers.utils.chat_template_utils import render_jinja_template

    rendered, _ = render_jinja_template(
        conversations=[[{"role": turn.role, "content": turn.text} for turn in turns]],
        chat_template=template,
        add_generation_prompt=add_generation_prompt,
        bos_token="<s>",
        eos_token="<|im_end|>",
        unk_token="<unk>",
    )
    return rendered[0]


def _native(*pieces):
    """Expected IDs per piece (a tuple of fixture strings, or rows) and the pieces' text."""
    ids = [piece if isinstance(piece, torch.Tensor) else expected_ids(*piece) for piece in pieces]
    text = "".join("".join(piece) for piece in pieces if not isinstance(piece, torch.Tensor))
    return ids, text


def test_the_pinned_template_renders_what_the_layout_rules_assume():
    template = _native_template()
    hi = (Turn("user", "hi"),)
    _, prompt = _native(_NATIVE_HEAD, ("hi", *_NATIVE_ASSISTANT))
    assert _native_render(template, hi, add_generation_prompt=True) == prompt
    # Assistant turns lose trailing whitespace only.
    for answer, kept in (("yo", "yo"), ("yo ", "yo"), ("yo\n", "yo"), (" yo \n", " yo")):
        turns = (*hi, Turn("assistant", answer))
        rendered = _native_render(template, turns, add_generation_prompt=False)
        assert rendered == f"{prompt}{kept}<|im_end|>\n"
    # A reasoning answer replaces the empty block, so it does not continue the prompt.
    turns = (*hi, Turn("assistant", "<think>ok</think>yo"))
    assert not _native_render(template, turns, add_generation_prompt=False).startswith(prompt)
    # History reasoning is dropped.
    turns = (*hi, Turn("assistant", "<think>ok</think>yo"), Turn("user", "ok"))
    _, history = _native(
        _NATIVE_HEAD, ("hi", *_NATIVE_ASSISTANT), ("yo", *_NATIVE_USER), ("ok", *_NATIVE_ASSISTANT)
    )
    assert _native_render(template, turns, add_generation_prompt=True) == history
    # System and user text stays verbatim.
    turns = (Turn("system", "be brief "), Turn("user", " hi\n"))
    _, verbatim = _native(
        ("<|im_start|>", "system\n", "be brief ", *_NATIVE_USER), (" hi\n", *_NATIVE_ASSISTANT)
    )
    assert _native_render(template, turns, add_generation_prompt=True) == verbatim


@pytest.mark.parametrize("answer", ["yo", "yo ", "yo\n", "yo \n"])
def test_pinned_template_answers_lay_out_as_rendered(tmp_path, answer):
    template = _native_template()
    backend = tiny_backend(tmp_path / "tokenizer", files={"template": template})
    rows = _rows(2, 11)
    example = _chat_example(rows=rows, answer=answer)
    batch = backend.compile([example], mode="train", rng=torch.Generator().manual_seed(0))
    ids, text = _native(_NATIVE_HEAD, rows, ("hi", *_NATIVE_ASSISTANT), ("yo", "<|im_end|>"))
    # The template's rendering of the original text, which ends after the EOS row.
    assert _native_render(template, example.turns, add_generation_prompt=False) == text + "\n"
    (sequence,) = batch.payload.sequences
    _assert_layout(sequence, ids, answer_piece=3)
    head = len(ids[0])
    observed = [(start, stop) for start, stop, found in sequence.segments if found is not None]
    assert observed == [(head, head + 2)]
    last = sequence.length
    assert sequence.answer.nonzero().flatten().tolist() == [last - 3, last - 2, last - 1]
    assert int(sequence.token_ids[-1]) == EOS
    assert batch.target_tokens == 3
    (draw,) = batch.payload.draws
    assert not bool((draw.masked & ~sequence.answer).any())


def test_pinned_template_generation_prompt_is_the_answer_prefix(tmp_path, sampler):
    template = _native_template()
    backend = _generation_backend(tmp_path / "tokenizer", files={"template": template})
    rows = _rows(2, 12)
    prompt = Prompt("r", (Turn("user", "hi"),), (Observation(0, rows, "cam"),))
    ids, text = _native(_NATIVE_HEAD, rows, ("hi", *_NATIVE_ASSISTANT))
    assert _native_render(template, prompt.turns, add_generation_prompt=True) == text
    sampler.traces = [_trace(expected_ids("yo"))]
    rng = torch.Generator().manual_seed(0)
    (completion,) = backend.generate([prompt], GenerationOptions(4), rng=rng)
    assert completion.text == "yo"
    ((_, _, embeds, _, _),) = sampler.calls
    want = _oracle_rows(pristine_model(), ids)
    torch.testing.assert_close(embeds[0], want, rtol=1e-5, atol=1e-6)
    # Training sees exactly these rows before the answer.
    batch = backend.compile([_chat_example(rows=rows)], mode="train", rng=rng)
    (sequence,) = batch.payload.sequences
    prefix, _, _ = _flatten(ids)
    assert sequence.token_ids[: len(prefix)].tolist() == prefix
    assert sequence.length == len(prefix) + 3
    assert not bool(sequence.answer[: len(prefix)].any())


@pytest.mark.parametrize("reply", ["yo", "yo\n"])
def test_pinned_template_history_and_its_observations(tmp_path, sampler, reply):
    template = _native_template()
    files = {"template": template}
    backend = _generation_backend(tmp_path / "tokenizer", files=files, max_sequence_rows=128)
    first, second = _rows(1, 13), _rows(2, 14)
    turns = (Turn("user", "hi"), Turn("assistant", reply), Turn("user", "ok"))
    observations = (Observation(1, first, "cam"), Observation(2, second, "mic"))
    # The assistant turn's rows follow its empty thinking block, right before its text.
    ids, text = _native(
        _NATIVE_HEAD,
        ("hi", *_NATIVE_ASSISTANT),
        first,
        ("yo", *_NATIVE_USER),
        second,
        ("ok", *_NATIVE_ASSISTANT),
    )
    assert _native_render(template, turns, add_generation_prompt=True) == text
    sampler.traces = [_trace(expected_ids("go"))]
    rng = torch.Generator().manual_seed(0)
    backend.generate([Prompt("r", turns, observations)], GenerationOptions(4), rng=rng)
    ((_, _, embeds, _, _),) = sampler.calls
    want = _oracle_rows(pristine_model(), ids)
    torch.testing.assert_close(embeds[0], want, rtol=1e-5, atol=1e-6)
    # The same history before a target answer.
    example = Example("e", (*turns, Turn("assistant", "go", True)), observations)
    rendered = _native_render(template, example.turns, add_generation_prompt=False)
    assert rendered == text + "go<|im_end|>\n"
    batch = backend.compile([example], mode="eval", rng=rng)
    answer = expected_ids("go", "<|im_end|>")
    _assert_layout(batch.payload.sequences[0], [*ids, answer], answer_piece=len(ids))


@pytest.mark.parametrize(
    ("text", "tag"),
    [("<think>ok</think>yo", "<think>"), ("<think>ok", "<think>"), ("ok</think>yo", "</think>")],
)
def test_pinned_template_thinking_tags_in_assistant_turns_are_refused(tmp_path, sampler, text, tag):
    template = _native_template()
    backend = _generation_backend(tmp_path / "tokenizer", files={"template": template})
    rng = torch.Generator().manual_seed(0)
    rule = re.escape(f"contains {tag!r}; {THINKING_MESSAGE}")
    with pytest.raises(ValueError, match=f"^example 'e' answer {rule}$"):
        backend.compile([_chat_example(answer=text)], mode="train", rng=rng)
    history = (Turn("user", "hi"), Turn("assistant", text), Turn("user", "ok"))
    example = Example("h", (*history, Turn("assistant", "go", True)))
    with pytest.raises(ValueError, match=f"^example 'h' turn 1 {rule}$"):
        backend.compile([example], mode="train", rng=rng)
    with pytest.raises(ValueError, match=f"^prompt 'r' turn 1 {rule}$"):
        backend.generate([Prompt("r", history)], GenerationOptions(4), rng=rng)
    assert sampler.calls == []
