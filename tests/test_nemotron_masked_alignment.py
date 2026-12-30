"""``nemotron_masked_alignment`` against the pinned released forward and a naive oracle.

Token-only examples are scored by the pinned released labeled forward of a
separately built tiny model, given the same masks and probabilities. Examples
with continuous rows are scored by a naive native computation: native
embeddings (the mask embedding on corrupted rows), the observation rows as
given, the bidirectional encoder, the diffusion head, then FP32 cross entropy
over ``p``. The corruption itself is re-derived here from the documented
keyed per-answer rule (``tests/nemotron_corruption_oracle.py``: one batch seed
from the compile generator, then one generator per example ID and target turn),
so no expected value comes from the backend under test.
"""

from __future__ import annotations

import math
import threading

import pytest
import torch
import torch.nn.functional as F
from src.backends.execution import Example, Observation, Turn, combine_terms
from src.backends.nemotron_modes import current_modes, model_lock
from tests import nemotron_corruption_oracle as keyed
from tests.nemotron_text_fixture import (
    embed_rows,
    expected_ids,
    pristine_model,
    set_attention_flags,
    tiny_backend,
)

pytestmark = pytest.mark.unit

MASK = 100  # the tiny model's mask token, <SPECIAL_100>
HIDDEN = 64
UNSCORED = -100


def _token_example(example_id, prompt, answer):
    return Example(example_id, (Turn("user", prompt), Turn("assistant", answer, True)))


def _token_layout(prompt, answer):
    """Row pieces of a one-turn chat and the index of the answer piece."""
    prefix = expected_ids(
        "<s>", "<|im_start|>", "user\n", prompt, "<|im_end|>", "\n", "<|im_start|>", "assistant\n"
    )
    return [prefix, expected_ids(answer, "<|im_end|>")], 1


def _observed_layout(rows, prompt, answer):
    """Like :func:`_token_layout`, with continuous rows after the user role header."""
    return [
        expected_ids("<s>", "<|im_start|>", "user\n"),
        rows,
        expected_ids(prompt, "<|im_end|>", "\n", "<|im_start|>", "assistant\n"),
        expected_ids(answer, "<|im_end|>"),
    ], 3


def _size(piece):
    return int(piece.shape[0]) if isinstance(piece, torch.Tensor) else len(piece)


def _labels_and_answer(layout):
    """Clean IDs (``UNSCORED`` on continuous rows) and the answer-row mask of a layout."""
    pieces, answer_piece = layout
    labels, answer = [], []
    for index, piece in enumerate(pieces):
        size = _size(piece)
        labels.extend([UNSCORED] * size if isinstance(piece, torch.Tensor) else piece)
        answer.extend([index == answer_piece] * size)
    return torch.tensor(labels, dtype=torch.long), torch.tensor(answer, dtype=torch.bool)


def _redraw(seed, names, answers, eps):
    """Re-derive the corruption with the documented keyed rule.

    ``names`` holds one ``(example_id, target turn)`` per example. Returns
    ``(time, keep, selected, uniforms)`` per example, in example order, where
    ``keep = (1 - eps) * time + eps``, ``uniforms`` holds one draw per answer
    row and a row is selected when it is an answer row whose uniform falls
    below ``keep``.
    """
    batch_seed, _ = keyed.batch_seed(seed)
    found = []
    for (key, turn), answer in zip(names, answers, strict=True):
        draw = keyed.answer_draw(batch_seed, key, turn, int(answer.sum()), eps)
        found.append((draw.t, draw.p, keyed.sequence_mask(answer.tolist(), draw), draw.uniforms))
    return found


def _first_seed(names, answers, eps, accept):
    """The first seed whose re-derived corruption satisfies ``accept``."""
    for seed in range(200):
        if accept(_redraw(seed, names, answers, eps)):
            return seed
    raise AssertionError("no seed in range(200) gives the corruption this test needs")


def _released_score(model, labels, selected, keep, answer):
    """The pinned released labeled forward on one token-only sequence: (sum, count)."""
    length = int(labels.shape[0])
    with torch.no_grad():
        total, count = model(
            input_ids=labels[None],
            labels=labels[None],
            masked_indices=selected[None].clone(),
            p_mask=keep.expand(1, length).clone(),
            loss_mask=answer[None].long(),
        ).loss
    return total.float(), int(count)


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


def _selected_rows(redrawn):
    return [
        [index, row]
        for index, (_, _, selected, _) in enumerate(redrawn)
        for row in selected.nonzero().flatten().tolist()
    ]


def _lock_is_free(model):
    """Whether another thread can take the model's mode lock right now."""
    taken = []

    def probe():
        lock = model_lock(model)
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        taken.append(acquired)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join(timeout=10)
    return not thread.is_alive() and taken == [True]


def test_token_only_examples_match_the_released_labeled_forward(tmp_path):
    eps = 0.2
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    oracle = pristine_model().requires_grad_(False)
    texts = [("hi", "yo there"), ("what is it?", "a cat, i think.")]
    layouts = [_token_layout(prompt, answer) for prompt, answer in texts]
    specs = [_labels_and_answer(layout) for layout in layouts]
    answers = [answer for _, answer in specs]
    names = [(f"e{i}", 1) for i in range(len(texts))]
    seed = _first_seed(names, answers, eps, lambda draws: all(bool(d[2].any()) for d in draws))
    redrawn = _redraw(seed, names, answers, eps)

    examples = [_token_example(f"e{i}", *text) for i, text in enumerate(texts)]
    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
    assert batch.target_tokens == sum(int(answer.sum()) for answer in answers)
    expected_sum = torch.zeros((), dtype=torch.float32)
    expected_count = 0
    inverse_sum = 0.0
    for sequence, draw, layout, (labels, answer), (time, keep, selected, _) in zip(
        batch.payload.sequences, batch.payload.draws, layouts, specs, redrawn, strict=True
    ):
        assert torch.equal(sequence.token_ids, labels)
        assert torch.equal(sequence.answer, answer)
        torch.testing.assert_close(draw.t, time, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(draw.p, keep, rtol=1e-5, atol=1e-6)
        assert torch.equal(draw.masked, selected)
        total, count = _released_score(oracle, labels, selected, keep, answer)
        assert count == int(selected.sum()) > 0
        # The naive oracle used for continuous rows agrees with the released code here.
        naive = _naive_score(oracle, layout[0], labels, selected, keep)
        torch.testing.assert_close(naive, total, rtol=1e-5, atol=1e-6)
        expected_sum = expected_sum + total
        expected_count += count
        inverse_sum += count / float(keep)
    assert abs(float(redrawn[0][1]) - float(redrawn[1][1])) > 1e-3

    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    assert term.name == "nemotron_masked_alignment"
    assert term.coefficient == 1.0
    assert term.loss_sum.dtype == torch.float32
    torch.testing.assert_close(term.loss_sum.detach(), expected_sum, rtol=1e-5, atol=1e-6)
    # The denominator counts selected rows; it is not the sum of 1 / p over them.
    assert term.effective_weight.dtype == torch.float32
    assert term.effective_weight.item() == expected_count
    assert not math.isclose(expected_count, inverse_sum, rel_tol=1e-3)
    torch.testing.assert_close(
        combine_terms([term]).detach(), expected_sum / expected_count, rtol=1e-5, atol=1e-6
    )
    assert term.rows.dtype == torch.long
    assert term.rows.tolist() == _selected_rows(redrawn)


def test_continuous_rows_match_a_naive_native_forward(tmp_path):
    eps = 0.4
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    oracle = pristine_model().requires_grad_(False)
    generator = torch.Generator().manual_seed(11)
    image = torch.randn(3, HIDDEN, generator=generator)
    audio = torch.randn(2, HIDDEN, generator=generator)
    turns = (
        Turn("user", "look"),
        Turn("assistant", "ok"),
        Turn("user", "and now?"),
        Turn("assistant", "a dog.", True),
    )
    example = Example(
        "obs", turns, (Observation(0, image, "image"), Observation(2, audio, "audio"))
    )
    pieces = [
        expected_ids("<s>", "<|im_start|>", "user\n"),
        image,
        expected_ids(
            "look", "<|im_end|>", "\n", "<|im_start|>", "assistant\n", "ok", "<|im_end|>", "\n"
        )
        + expected_ids("<|im_start|>", "user\n"),
        audio,
        expected_ids("and now?", "<|im_end|>", "\n", "<|im_start|>", "assistant\n"),
        expected_ids("a dog.", "<|im_end|>"),
    ]
    labels, answer = _labels_and_answer((pieces, 5))
    names = [("obs", 3)]
    seed = _first_seed(names, [answer], eps, lambda draws: int(draws[0][2].sum()) >= 3)
    ((_, keep, selected, _),) = _redraw(seed, names, [answer], eps)

    batch = backend.compile([example], mode="train", rng=torch.Generator().manual_seed(seed))
    (sequence,) = batch.payload.sequences
    assert torch.equal(sequence.token_ids, labels)
    assert torch.equal(sequence.answer, answer)
    assert torch.equal(batch.payload.draws[0].masked, selected)
    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    expected = _naive_score(oracle, pieces, labels, selected, keep)
    torch.testing.assert_close(term.loss_sum.detach(), expected, rtol=1e-5, atol=1e-6)
    assert term.effective_weight.item() == int(selected.sum())
    assert term.rows.tolist() == [[0, row] for row in selected.nonzero().flatten().tolist()]


def test_only_answer_rows_are_selected_and_mapped_in_order(tmp_path):
    eps = 0.999
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    image = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(12))
    earlier = (
        Turn("user", "hi"),
        Turn("assistant", "an earlier reply"),
        Turn("user", "more"),
        Turn("assistant", "yes.", True),
    )
    examples = [
        Example("a", earlier),
        Example(
            "b",
            (Turn("user", "see"), Turn("assistant", "a red cup.", True)),
            (Observation(0, image, "image"),),
        ),
    ]
    earlier_prefix = expected_ids(
        "<s>", "<|im_start|>", "user\n", "hi", "<|im_end|>", "\n", "<|im_start|>", "assistant\n"
    ) + expected_ids(
        "an earlier reply", "<|im_end|>", "\n", "<|im_start|>", "user\n", "more", "<|im_end|>"
    )
    layouts = [
        (
            [
                earlier_prefix + expected_ids("\n", "<|im_start|>", "assistant\n"),
                expected_ids("yes.", "<|im_end|>"),
            ],
            1,
        ),
        _observed_layout(image, "see", "a red cup."),
    ]
    specs = [_labels_and_answer(layout) for layout in layouts]
    answers = [answer for _, answer in specs]
    # A seed whose draw chooses every row, so only the answer rule limits the selection.
    names = [("a", 3), ("b", 1)]
    seed = _first_seed(
        names, answers, eps, lambda draws: all(bool((d[3] < d[1]).all()) for d in draws)
    )
    redrawn = _redraw(seed, names, answers, eps)

    batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
    for sequence, draw, (labels, answer) in zip(
        batch.payload.sequences, batch.payload.draws, specs, strict=True
    ):
        assert torch.equal(sequence.token_ids, labels)
        assert torch.equal(draw.masked, answer)
        assert float(draw.p) >= eps
    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))

    first_answer = len(layouts[0][0][0])
    second_answer = sum(_size(piece) for piece in layouts[1][0][:3])
    expected_rows = [[0, row] for row in range(first_answer, first_answer + len("yes.") + 1)]
    expected_rows += [
        [1, row] for row in range(second_answer, second_answer + len("a red cup.") + 1)
    ]
    assert term.rows.tolist() == expected_rows == _selected_rows(redrawn)
    assert term.effective_weight.item() == len(expected_rows)
    assert batch.target_tokens == len(expected_rows)


def test_zero_selections_give_an_exact_zero_that_reaches_the_observation(tmp_path):
    eps = 1e-3
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    image = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(13)).requires_grad_()
    example = Example(
        "z",
        (Turn("user", "hi"), Turn("assistant", "y", True)),
        (Observation(0, image, "image"),),
    )
    _, answer = _labels_and_answer(_observed_layout(image, "hi", "y"))
    seed = _first_seed([("z", 1)], [answer], eps, lambda draws: not bool(draws[0][2].any()))

    batch = backend.compile([example], mode="train", rng=torch.Generator().manual_seed(seed))
    assert not bool(batch.payload.draws[0].masked.any())
    assert batch.target_tokens == 2
    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    assert term.name == "nemotron_masked_alignment"
    assert term.loss_sum.dtype == torch.float32
    assert term.loss_sum.item() == 0.0
    assert term.effective_weight.dtype == torch.float32
    assert term.effective_weight.item() == 0.0
    assert tuple(term.rows.shape) == (0, 2)
    assert term.rows.dtype == torch.long
    objective = combine_terms([term])
    assert objective.item() == 0.0
    objective.backward()
    assert image.grad is not None
    assert torch.equal(image.grad, torch.zeros_like(image))


def test_observation_gradient_matches_the_oracle_and_the_backbone_gets_none(tmp_path):
    eps = 0.5
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    oracle = pristine_model().requires_grad_(False)
    base = torch.randn(3, HIDDEN, generator=torch.Generator().manual_seed(14))
    image = base.clone().requires_grad_()
    leaf = base.clone().requires_grad_()
    example = Example(
        "g",
        (Turn("user", "see"), Turn("assistant", "a red cup.", True)),
        (Observation(0, image, "image"),),
    )
    pieces, answer_piece = _observed_layout(leaf, "see", "a red cup.")
    labels, answer = _labels_and_answer((pieces, answer_piece))
    names = [("g", 1)]
    seed = _first_seed(names, [answer], eps, lambda draws: int(draws[0][2].sum()) >= 3)
    ((_, keep, selected, _),) = _redraw(seed, names, [answer], eps)

    batch = backend.compile([example], mode="train", rng=torch.Generator().manual_seed(seed))
    assert torch.equal(batch.payload.draws[0].masked, selected)
    objective = combine_terms(backend.training_terms(batch, rng=torch.Generator().manual_seed(0)))
    objective.backward()
    expected = _naive_score(oracle, pieces, labels, selected, keep) / int(selected.sum())
    expected.backward()

    torch.testing.assert_close(objective.detach(), expected.detach(), rtol=1e-5, atol=1e-6)
    assert image.grad is not None
    assert float(image.grad.abs().sum()) > 0.0
    torch.testing.assert_close(image.grad, leaf.grad, rtol=1e-5, atol=1e-6)
    for name, parameter in backend.module.named_parameters():
        assert not parameter.requires_grad, name
        assert parameter.grad is None, name


def test_examples_contribute_independently_of_each_other(tmp_path):
    eps = 0.5
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    oracle = pristine_model().requires_grad_(False)
    generator = torch.Generator().manual_seed(15)
    first = torch.randn(2, HIDDEN, generator=generator)
    shifted = first + 2.0 * torch.randn(2, HIDDEN, generator=generator)
    second = torch.randn(2, HIDDEN, generator=generator)
    other_pieces, other_piece = _observed_layout(second, "two", "three.")
    other_labels, other_answer = _labels_and_answer((other_pieces, other_piece))
    _, first_answer = _labels_and_answer(_observed_layout(first, "hi", "one more"))
    answers = [first_answer, other_answer]
    names = [("a", 1), ("b", 1)]
    seed = _first_seed(names, answers, eps, lambda draws: all(bool(d[2].any()) for d in draws))
    redrawn = _redraw(seed, names, answers, eps)
    (_, first_keep, first_selected, _), (_, other_keep, other_selected, _) = redrawn
    other_score = _naive_score(oracle, other_pieces, other_labels, other_selected, other_keep)

    scores, gradients = [], []
    # The same layout with perturbed observation rows, then with a perturbed prompt token.
    for rows, prompt in ((first, "hi"), (shifted, "hi"), (first, "ho")):
        leaf = second.clone().requires_grad_()
        examples = [
            Example(
                "a",
                (Turn("user", prompt), Turn("assistant", "one more", True)),
                (Observation(0, rows, "image"),),
            ),
            Example(
                "b",
                (Turn("user", "two"), Turn("assistant", "three.", True)),
                (Observation(0, leaf, "image"),),
            ),
        ]
        batch = backend.compile(examples, mode="train", rng=torch.Generator().manual_seed(seed))
        for draw, (_, _, selected, _) in zip(batch.payload.draws, redrawn, strict=True):
            assert torch.equal(draw.masked, selected)
        pieces, answer_piece = _observed_layout(rows, prompt, "one more")
        labels, _ = _labels_and_answer((pieces, answer_piece))
        assert torch.equal(batch.payload.sequences[0].token_ids, labels)
        score = _naive_score(oracle, pieces, labels, first_selected, first_keep)
        (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
        torch.testing.assert_close(
            term.loss_sum.detach(), score + other_score, rtol=1e-5, atol=1e-6
        )
        combine_terms([term]).backward()
        scores.append(float(score))
        gradients.append(leaf.grad)

    # Each perturbation changes example a's contribution ...
    assert abs(scores[1] - scores[0]) > 1e-3
    assert abs(scores[2] - scores[0]) > 1e-3
    # ... and never example b's gradient (the selected count is the same in every batch).
    assert float(gradients[0].abs().sum()) > 0.0
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gradients[2], gradients[0], rtol=1e-5, atol=1e-6)


def test_attention_flags_are_restored_after_success_and_after_a_failure(tmp_path):
    eps = 0.5
    backend = tiny_backend(tmp_path / "tok", eps=eps)
    oracle = pristine_model().requires_grad_(False)
    model = backend.module
    labels, answer = _labels_and_answer(_token_layout("hi", "yo there"))
    names = [("f", 1)]
    seed = _first_seed(names, [answer], eps, lambda draws: bool(draws[0][2].any()))
    ((_, keep, selected, _),) = _redraw(seed, names, [answer], eps)
    expected, _ = _released_score(oracle, labels, selected, keep, answer)
    batch = backend.compile(
        [_token_example("f", "hi", "yo there")],
        mode="train",
        rng=torch.Generator().manual_seed(seed),
    )
    seen = []
    layers = [layer.self_attn for layer in model.encoder.layers]
    for attention in layers:
        attention.register_forward_pre_hook(lambda module, args: seen.append(module.diffusion_lm))

    layers[0].diffusion_lm = False
    before = current_modes(model)
    assert before == (False, True)
    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    assert seen == [True, True]
    assert current_modes(model) == before
    torch.testing.assert_close(term.loss_sum.detach(), expected, rtol=1e-5, atol=1e-6)

    def fail(module, args, output):
        raise RuntimeError("injected diffusion head failure")

    for attention in layers:
        attention.diffusion_lm = False
    handle = model.diffusion_head.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="injected diffusion head failure"):
            backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    finally:
        handle.remove()
    assert current_modes(model) == (False, False)
    assert _lock_is_free(model)

    seen.clear()
    (again,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    assert seen == [True, True]
    assert current_modes(model) == (False, False)
    torch.testing.assert_close(again.loss_sum.detach(), expected, rtol=1e-5, atol=1e-6)


def test_bf16_backbone_keeps_an_exact_fp32_count(tmp_path):
    eps = 0.999
    backend = tiny_backend(tmp_path / "tok", precision="bfloat16", eps=eps)
    assert backend.module.encoder.embed_tokens.weight.dtype == torch.bfloat16
    answer_text = "the cat sat. " * 23 + "a"
    assert len(answer_text) == 300
    _, answer = _labels_and_answer(_token_layout("hi", answer_text))
    # An odd count above 256 has no bfloat16 representation.
    names = [("long", 1)]
    seed = _first_seed(names, [answer], eps, lambda draws: int(draws[0][2].sum()) % 2 == 1)
    ((_, _, selected, _),) = _redraw(seed, names, [answer], eps)
    count = int(selected.sum())
    assert count > 256
    assert float(torch.tensor(float(count), dtype=torch.bfloat16)) != count

    batch = backend.compile(
        [_token_example("long", "hi", answer_text)],
        mode="train",
        rng=torch.Generator().manual_seed(seed),
    )
    assert torch.equal(batch.payload.draws[0].masked, selected)
    (term,) = backend.training_terms(batch, rng=torch.Generator().manual_seed(0))
    assert term.effective_weight.dtype == torch.float32
    assert term.effective_weight.item() == count
    assert term.loss_sum.dtype == torch.float32
    assert bool(torch.isfinite(term.loss_sum))
    assert tuple(term.rows.shape) == (count, 2)
