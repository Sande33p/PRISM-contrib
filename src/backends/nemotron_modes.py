"""Request-local attention modes for the released Nemotron model.

The released attention layers read a mutable ``self_attn.diffusion_lm`` flag:
``True`` runs the bidirectional diffusion branch, ``False`` the causal branch.
The released samplers flip these flags in place. :func:`attention_mode` is
the one way PRISM code changes them. It serializes every user of a model
behind one re-entrant lock, sets the flags for the duration of the block and
restores the previous values on normal exit, on cancellation and on failure,
so a later request never inherits another request's mode.

Scopes nest along one call stack: a prefill or block step inside a request,
a ``contextlib.ExitStack`` entry or a ``@contextmanager`` (or
``@asynccontextmanager``) wrapper runs inside the outer scope and gives the
outer mode back when it closes. A wrapper may delegate to an inner generator
(``yield from`` or a loop), and a helper function or awaited coroutine may
return with its entry still open on its caller's stack. A scope that
closes before a newer one passes its saved flags on to that newer scope, so
the flags from before the first scope come back once all of them are closed.

Limits: the lock separates threads, not requests that take turns on one
thread. Never hold a scope open across a ``yield`` or ``await`` while other
requests may use the model.

* While a generator, an async generator or a task (with every coroutine it
  awaits) is suspended inside a scope, entering another scope on the same
  model from that thread raises ``RuntimeError`` before any flag changes,
  instead of letting two requests share flags. So does a ``@contextmanager``
  chain that runs while a generator it started is suspended inside a scope.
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

# Frames that can stop at a ``yield`` while their caller runs on.
_GENERATORS = inspect.CO_GENERATOR | inspect.CO_ASYNC_GENERATOR
# Modules whose frames only relay a ``with`` statement to the scope.
_RELAY_MODULES = frozenset({"contextlib", __name__})


class _Scope:
    """One open :func:`attention_mode` scope.

    ``saved`` pairs each layer with the flag to restore. ``owner`` is the
    frame that must be on the stack of any later entry (``None`` when only
    plain calls opened the scope). ``inner`` holds the generator frames the
    scope opened in that only ``contextlib`` resumes, innermost first. The
    frames are held, not their ``id``s, so a finished frame's ``id`` can never
    be reused by a new frame while the scope is open; :func:`_close` drops
    them.
    """

    __slots__ = ("inner", "owner", "saved")

    def __init__(
        self,
        owner: FrameType | None,
        inner: tuple[FrameType, ...],
        saved: list[tuple[Any, Any]],
    ) -> None:
        self.owner = owner
        self.inner = inner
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


def _ownership(frame: FrameType | None) -> tuple[FrameType | None, tuple[FrameType, ...]]:
    """Return ``(owner, inner)`` for a scope opened with ``frame`` running.

    Walking out from ``frame``, relay and plain frames are skipped: they cannot
    stop while the scope stays open. A run of generator frames (sync or async)
    called one by another is left alone only by ``contextlib``, which resumes
    a ``@contextmanager`` chain (``yield from`` or a loop over an inner
    generator) for its ``with`` statement: the run joins ``inner`` and the walk
    goes on. A run that any other caller consumes can stop on its own, so its
    innermost frame owns the scope. A coroutine stops only together with its
    awaiter, so the outermost coroutine of an await chain (the task, or an
    async generator's step) owns the scope, also after a helper it awaited has
    returned.
    """
    inner: list[FrameType] = []
    run: list[FrameType] = []  # generator frames, each called by the next
    awaiting: FrameType | None = None  # outermost coroutine of the await chain so far
    while frame is not None:
        name = frame.f_globals.get("__name__")
        flags = 0 if name in _RELAY_MODULES else frame.f_code.co_flags
        coroutine = frame.f_code.co_flags & inspect.CO_COROUTINE
        if run and not flags & _GENERATORS:
            if name != "contextlib":
                return run[0], tuple(inner)
            inner += run
            run = []
        elif awaiting is not None and not flags & _GENERATORS:
            if not coroutine:
                return awaiting, tuple(inner)
            if flags:
                awaiting = frame
            frame = frame.f_back
            continue
        if flags & _GENERATORS:
            run.append(frame)
            awaiting = None
        elif flags & inspect.CO_COROUTINE:
            awaiting = frame
        frame = frame.f_back
    return (run[0] if run else awaiting), tuple(inner)


def _refuse_interleaving(scopes: list[_Scope], frame: FrameType | None) -> None:
    """Raise unless every open scope is still open along the current stack.

    A scope passes when its innermost generator runs (plain nesting), or when
    its whole ``contextlib`` chain is paused and its owner runs. A chain that
    runs while its innermost generator stays paused juggles independent
    generators, so it fails like an owner that is not running.
    """
    if not any(scope.owner is not None or scope.inner for scope in scopes):
        return
    running: set[int] = set()  # all alive, like every frame a scope holds: ids are unique
    while frame is not None:
        running.add(id(frame))
        frame = frame.f_back
    for scope in scopes:
        if scope.inner and id(scope.inner[0]) in running:
            continue
        juggled = any(id(inner) in running for inner in scope.inner)
        if juggled or (scope.owner is not None and id(scope.owner) not in running):
            raise RuntimeError(
                "attention_mode: another scope on this model is open in a suspended "
                "generator or coroutine on this thread; close it before using the model "
                "again (never hold a scope across a yield or await while other requests "
                "use the model)"
            )


def _close(scopes: list[_Scope], scope: _Scope) -> None:
    index = scopes.index(scope)
    del scopes[index]
    scope.owner, scope.inner = None, ()  # release the frames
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
        scope = _Scope(*_ownership(sys._getframe()), [(a, a.diffusion_lm) for a in layers])
        scopes.append(scope)
        try:
            for attn in layers:
                attn.diffusion_lm = diffusion_lm
            yield
        finally:
            _close(scopes, scope)
