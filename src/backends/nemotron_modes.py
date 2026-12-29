"""Request-local attention modes for the released Nemotron model.

The released attention layers read a mutable ``self_attn.diffusion_lm`` flag:
``True`` runs the bidirectional diffusion branch, ``False`` the causal branch.
The released samplers flip these flags in place. :func:`attention_mode` is
the one way PRISM code changes them. It serializes every user of a model
behind one re-entrant lock, sets the flags for the duration of the block and
restores the previous values on normal exit, on cancellation and on failure,
so a later request never inherits another request's mode.

Scopes nest along one call stack: a prefill or block step inside a request,
a ``contextlib.ExitStack`` entry or a ``@contextmanager`` wrapper runs inside
the outer scope and gives the outer mode back when it closes. A scope that
closes before a newer one passes its saved flags on to that newer scope, so
the flags from before the first scope come back once all of them are closed.

Limits: the lock separates threads, not requests that take turns on one
thread. Never hold a scope open across a ``yield`` or ``await`` while other
requests may use the model.

* While a generator or coroutine is suspended inside a scope, entering
  another scope on the same model from that thread raises ``RuntimeError``
  before any flag changes, instead of letting two requests share flags.
* A suspended scope keeps the lock, so other threads wait until it closes.
  Close such a generator explicitly instead of leaving it to the garbage
  collector.
"""

from __future__ import annotations

import inspect
import sys
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any

_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()

# Frames that can stop mid-call and resume later from a different caller.
_SUSPENDABLE = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
# Modules whose frames only relay a ``with`` statement to the scope.
_RELAY_MODULES = frozenset({"contextlib", __name__})


class _Scope:
    """One open :func:`attention_mode` scope.

    ``saved`` pairs each layer with the flag to restore. ``anchor`` is the
    ``id`` of the innermost suspendable frame that was running when the scope
    opened, or ``None`` when only plain calls were. That frame is alive while
    it is suspended, so its ``id`` cannot match a frame on another stack. An
    ``id`` keeps the frame's locals from being held alive by this module.
    """

    __slots__ = ("anchor", "saved")

    def __init__(self, anchor: int | None, saved: list[tuple[Any, Any]]) -> None:
        self.anchor = anchor
        self.saved = saved


# Open scopes of each model, oldest first. Only the thread holding the
# model's lock reads or changes its list, so every scope listed is its own.
_SCOPES: weakref.WeakKeyDictionary[Any, list[_Scope]] = weakref.WeakKeyDictionary()


def model_lock(model: Any) -> threading.RLock:
    """Return the re-entrant lock that serializes mode changes on ``model``."""
    with _LOCKS_GUARD:
        lock = _LOCKS.get(model)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[model] = lock
        return lock


def _open_scopes(model: Any) -> list[_Scope]:
    with _LOCKS_GUARD:
        scopes = _SCOPES.get(model)
        if scopes is None:
            scopes = []
            _SCOPES[model] = scopes
        return scopes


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


def _is_relay(frame: FrameType) -> bool:
    return frame.f_globals.get("__name__") in _RELAY_MODULES


def _anchor(frame: FrameType | None) -> int | None:
    """Return the ``id`` of the innermost frame that could suspend a new scope.

    Relay frames are skipped, and so is the generator of a ``@contextmanager``
    wrapper (resumed by ``contextlib``): it only pauses inside its caller's
    ``with`` block, so the caller's stack decides.
    """
    while frame is not None:
        caller = frame.f_back
        if not _is_relay(frame) and frame.f_code.co_flags & _SUSPENDABLE:
            if caller is None or caller.f_globals.get("__name__") != "contextlib":
                return id(frame)
        frame = caller
    return None


def _refuse_interleaving(scopes: list[_Scope], frame: FrameType | None) -> None:
    """Raise unless every open scope's anchor runs on the current stack."""
    anchors = {scope.anchor for scope in scopes if scope.anchor is not None}
    if not anchors:
        return
    while frame is not None and anchors:
        anchors.discard(id(frame))
        frame = frame.f_back
    if anchors:
        raise RuntimeError(
            "attention_mode: another scope on this model is open in a suspended generator "
            "or coroutine on this thread; close it before using the model again (never hold "
            "a scope across a yield or await while other requests use the model)"
        )


def _close(scopes: list[_Scope], scope: _Scope) -> None:
    index = scopes.index(scope)
    del scopes[index]
    if index < len(scopes):
        # Closed before a newer scope: that scope now restores what this one saved.
        scopes[index].saved = scope.saved
    else:
        for attn, value in scope.saved:
            attn.diffusion_lm = value


@contextmanager
def attention_mode(model: Any, *, diffusion_lm: bool) -> Iterator[None]:
    """Hold ``model``'s lock with every layer's flag set to ``diffusion_lm``.

    Nested use along the same call stack is allowed (the released samplers
    switch modes between causal and bidirectional steps). Other threads wait.
    Entering while a suspended generator or coroutine on this thread holds a
    scope on ``model`` raises ``RuntimeError`` and changes no flag.
    """
    if not isinstance(diffusion_lm, bool):
        raise TypeError("diffusion_lm must be a bool")
    with model_lock(model):
        scopes = _open_scopes(model)
        _refuse_interleaving(scopes, sys._getframe())
        layers = attention_layers(model)
        scope = _Scope(_anchor(sys._getframe()), [(attn, attn.diffusion_lm) for attn in layers])
        scopes.append(scope)
        try:
            for attn in layers:
                attn.diffusion_lm = diffusion_lm
            yield
        finally:
            _close(scopes, scope)
