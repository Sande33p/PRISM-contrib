"""Tests for request-local Nemotron attention modes."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from src.backends.nemotron_modes import attention_mode, current_modes, model_lock


def _fake_model(*values):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(diffusion_lm=v)) for v in values]
    return SimpleNamespace(encoder=SimpleNamespace(layers=layers))


class _Model:
    """Hashable, weak-referenceable stand-in with the released attribute layout."""

    def __init__(self, *values):
        self.encoder = _fake_model(*values).encoder


def test_modes_are_set_and_restored():
    model = _Model(True, True)
    with attention_mode(model, diffusion_lm=False):
        assert current_modes(model) == (False, False)
        with attention_mode(model, diffusion_lm=True):
            assert current_modes(model) == (True, True)
        assert current_modes(model) == (False, False)
    assert current_modes(model) == (True, True)


def test_modes_are_restored_after_failure_and_mixed_start():
    model = _Model(True, False)
    with pytest.raises(RuntimeError, match="boom"):
        with attention_mode(model, diffusion_lm=False):
            model.encoder.layers[0].self_attn.diffusion_lm = True  # a released sampler flip
            raise RuntimeError("boom")
    assert current_modes(model) == (True, False)


def test_modes_are_restored_after_cancellation():
    model = _Model(True)

    def sampler():
        with attention_mode(model, diffusion_lm=False):
            yield 1
            yield 2

    gen = sampler()
    assert next(gen) == 1
    assert current_modes(model) == (False,)
    gen.close()
    assert current_modes(model) == (True,)


def test_other_threads_wait_for_the_lock():
    model = _Model(True)
    seen = []
    entered = threading.Event()

    def holder():
        with attention_mode(model, diffusion_lm=False):
            entered.set()
            time.sleep(0.05)
            seen.append(("holder", current_modes(model)))

    def other():
        entered.wait()
        with attention_mode(model, diffusion_lm=True):
            seen.append(("other", current_modes(model)))

    threads = [threading.Thread(target=holder), threading.Thread(target=other)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == [("holder", (False,)), ("other", (True,))]
    assert current_modes(model) == (True,)
    assert model_lock(model) is model_lock(model)


def test_bad_inputs_fail():
    with pytest.raises(TypeError, match="must be a bool"):
        with attention_mode(_Model(True), diffusion_lm=1):
            pass
    empty = _Model()
    with pytest.raises(TypeError, match="no attention layer"):
        current_modes(empty)


def test_released_sampler_failure_leaves_no_causal_flags(monkeypatch):
    import torch
    from tests.nemotron_tiny import released_code_or_skip, tiny_model

    model = tiny_model(released_code_or_skip(), seed=5)
    prompt = torch.randint(12, 99, (1, 6), generator=torch.Generator().manual_seed(6))
    seen = []
    original = model.diffusion_head.forward

    def failing_head(hidden):
        seen.append(current_modes(model))
        if len(seen) > 1 and seen[-1] == (False, False):
            # fail during a causal step, while the released sampler holds causal flags
            raise RuntimeError("cancelled mid-block")
        return original(hidden)

    monkeypatch.setattr(model.diffusion_head, "forward", failing_head)
    with pytest.raises(RuntimeError, match="cancelled mid-block"):
        with attention_mode(model, diffusion_lm=True):
            model.generate(
                prompt, max_new_tokens=8, block_length=4, threshold=0.9, causal_context=True
            )
    assert seen[-1] == (False, False)
    assert current_modes(model) == (True, True)
