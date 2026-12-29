"""Request-local attention modes for the released Nemotron model.

The released attention layers read a mutable ``self_attn.diffusion_lm`` flag:
``True`` runs the bidirectional diffusion branch, ``False`` the causal branch.
The released samplers flip these flags in place. :func:`attention_mode` is
the one way PRISM code changes them. It serializes every user of a model
behind one re-entrant lock, sets the flags for the duration of the block and
restores the previous values on normal exit, on cancellation and on failure,
so a later request never inherits another request's mode.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()


def model_lock(model: Any) -> threading.RLock:
    """Return the re-entrant lock that serializes mode changes on ``model``."""
    with _LOCKS_GUARD:
        lock = _LOCKS.get(model)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[model] = lock
        return lock


def attention_layers(model: Any) -> list[Any]:
    """Return every attention module of ``model.encoder`` that has the flag."""
    layers = [layer.self_attn for layer in model.encoder.layers]
    flagged = [attn for attn in layers if hasattr(attn, "diffusion_lm")]
    if not flagged:
        raise TypeError("the Nemotron encoder has no attention layer with a diffusion_lm flag")
    return flagged


def current_modes(model: Any) -> tuple[bool, ...]:
    """Return the per-layer ``diffusion_lm`` values, in layer order."""
    return tuple(bool(attn.diffusion_lm) for attn in attention_layers(model))


@contextmanager
def attention_mode(model: Any, *, diffusion_lm: bool) -> Iterator[None]:
    """Hold ``model``'s lock with every layer's flag set to ``diffusion_lm``.

    Nested use from the same thread is allowed (the released samplers switch
    modes between causal and bidirectional steps). Other threads wait.
    """
    if not isinstance(diffusion_lm, bool):
        raise TypeError("diffusion_lm must be a bool")
    with model_lock(model):
        layers = attention_layers(model)
        saved = [attn.diffusion_lm for attn in layers]
        try:
            for attn in layers:
                attn.diffusion_lm = diffusion_lm
            yield
        finally:
            for attn, value in zip(layers, saved, strict=True):
                attn.diffusion_lm = value
