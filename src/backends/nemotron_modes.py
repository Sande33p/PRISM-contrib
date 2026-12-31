"""Request-local attention modes for the released Nemotron model.

The released attention layers read a mutable ``self_attn.diffusion_lm`` flag:
``True`` runs the bidirectional diffusion branch, ``False`` the causal branch.
The released samplers flip these flags in place. :func:`attention_mode` is
the one way PRISM code changes them. It serializes every user of a model
behind one re-entrant lock and sets the flags while its block runs. When the
block exits, normally, on cancellation or on failure, it restores the
previous values, so a later request never inherits another request's mode.
A block that never exits keeps the flags and the lock (see the limits).

This docstring is the contract that ``tests/test_nemotron_modes.py`` pins.
Each limit below has a ``test_documented_limit_*`` test of what holds on
Python 3.10 and 3.12 alike, so a change of behaviour must update this text.

Scopes nest along one call stack: a prefill or block step inside a request,
a ``contextlib.ExitStack`` entry or a ``@contextmanager`` (or
``@asynccontextmanager``) wrapper runs inside the outer scope and gives the
outer mode back when it closes. A wrapper may delegate to an inner generator
(``yield from`` or a loop) as long as only ``contextlib`` resumes it. A plain
helper function, or a coroutine that the request awaits, may return with its
entry still open on the caller's ``ExitStack``; a generator helper may not
(see the limits). A scope that closes before a newer one passes its saved
flags on to that newer scope, so the flags from before the first scope come
back once all of them are closed.

The lock separates threads, not requests that take turns on one thread.
Never hold a scope open across a ``yield`` or ``await`` while other requests
may use the model. While a generator, an async generator or a task (with
every coroutine it awaits) is suspended inside a scope, entering another
scope on the same model from that thread raises ``RuntimeError`` before any
flag changes, instead of letting two requests share flags. The one exception
is a wrapper's inner generator: it stays suspended inside its scope while
the wrapper's ``with`` block runs, and that block may open scopes. A
``@contextmanager`` chain that runs while a generator it started is
suspended inside a scope is refused as well. A suspended scope keeps the
lock, so other threads wait until it closes.

Limits:

* Ownership is inferred from the call stack, not enforced: that only
  ``contextlib`` resumes a wrapper's inner generator is the caller's
  obligation. If the wrapper lets the inner generator escape and other code
  resumes it inside a newer scope, nothing is refused, and the inner body
  runs with the newer scope's flags instead of its own.
* A synchronous generator that finishes with a scope still open, such as an
  entry it made on its caller's ``ExitStack``, keeps owning that scope.
  Until the scope closes (closing the stack restores the flags), every later
  entry on the model from that thread is refused before any flag changes,
  even one nested in the same request.
* Garbage collection is not a cleanup path. A registry holds every open
  scope, with the frames it was opened in, until its block exits. An
  abandoned owner in a reference cycle, such as a pending task awaiting an
  otherwise unowned future (whose callbacks hold the task) or a generator
  that refers to itself, closes its scope only if the collector finalizes
  it. Under Python 3.10 that never happens, because the held frames keep
  their locals, and through them the owner, alive: the flags and the lock
  stay held for good. Python 3.12 may instead finalize such an owner in any
  collection, on whichever thread runs it; from another thread the flags
  come back but the lock stays held.
* With bare ``async for`` delegation, an ``@asynccontextmanager`` wrapper
  restores at once when its block ends normally. After an error or a
  cancellation in the block, the event loop's async-generator finalizer
  closes the abandoned inner generator only on a later loop turn, so the
  flags are still set when the wrapper exits.

Hence keep a handle to every task and generator that may hold a scope, and
clean up explicitly on the thread that opened the scope: cancel and await
tasks, and ``close()`` or ``aclose()`` generators. (The lock is a
``threading.RLock``: a close from another thread restores the flags but
raises ``RuntimeError`` and leaves the lock held.) To have the flags back
before a wrapper exits, delegate through ``contextlib.aclosing``, which
closes the inner async generator inside the wrapper.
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
    them. Until then they are strong references, and under Python 3.10 a held
    frame keeps its locals alive even while it is suspended (see the limits).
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
# model's lock reads or changes its list (scopes must close on the thread
# that opened them), so every scope listed is its own. The keys are weak, the
# values strong: a scope stays listed, frames included, until its block exits.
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
    called one by another and consumed by ``contextlib`` is a
    ``@contextmanager`` chain (``yield from`` or a loop over an inner
    generator) that ``contextlib`` resumes only for its ``with`` statement: the
    run joins ``inner`` and the walk goes on. That nothing else resumes such a
    chain is the caller's promise, not checked: an inner generator that
    escapes and is resumed elsewhere goes unnoticed. A run that any other
    caller consumes can stop on its own, so its innermost frame owns the
    scope, even after it has finished. A coroutine stops only together with
    its awaiter, so the outermost coroutine of an await chain (the task, or an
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
    scope on ``model`` raises ``RuntimeError`` and changes no flag. The flags
    come back when the block exits, and only then: see the module's limits.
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
