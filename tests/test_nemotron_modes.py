"""Tests for request-local Nemotron attention modes."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from contextlib import AsyncExitStack, ExitStack, aclosing, asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest
from src.backends import nemotron_modes
from src.backends.nemotron_modes import attention_mode, current_modes, model_lock

TIMEOUT = 10.0  # bounds every wait and join; a passing run never gets close
TURNS = 10  # bounds the event-loop turns a test waits for a deferred close
SUSPENDED = "suspended generator or coroutine"


def _fake_model(*values):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(diffusion_lm=v)) for v in values]
    return SimpleNamespace(encoder=SimpleNamespace(layers=layers))


class _Model:
    """Hashable, weak-referenceable stand-in with the released attribute layout."""

    def __init__(self, *values):
        self.encoder = _fake_model(*values).encoder


class _Flag:
    """An attention stand-in that logs every write to its attributes."""

    def __init__(self, value, writes):
        self.__dict__.update(diffusion_lm=value, writes=writes)

    def __setattr__(self, name, value):
        self.writes.append((name, value))
        super().__setattr__(name, value)


def _logged_model(*values):
    model, writes = _Model(), []
    model.encoder.layers = [SimpleNamespace(self_attn=_Flag(v, writes)) for v in values]
    return model, writes


class _Worker(threading.Thread):
    """A daemon thread whose failure :meth:`finish` raises in the test thread."""

    def __init__(self, name, work):
        super().__init__(name=name, daemon=True)
        self.work, self.error, self.result = work, None, None

    def run(self):
        try:
            self.result = self.work()
        except BaseException as exc:  # handed over to the test thread
            self.error = exc

    def finish(self):
        self.join(TIMEOUT)
        assert not self.is_alive(), f"{self.name} did not finish within {TIMEOUT} s"
        if self.error is not None:
            raise self.error
        return self.result


def _free_elsewhere(model, *, wait):
    """Return whether another thread can take ``model``'s lock (waiting if ``wait``)."""

    def attempt():
        lock = model_lock(model)
        got = lock.acquire(timeout=TIMEOUT / 2) if wait else lock.acquire(blocking=False)
        if got:
            lock.release()
        return got

    probe = _Worker("probe", attempt)
    probe.start()
    return probe.finish()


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


class _SpyLock:
    """The real model lock; records whether each entry found it held elsewhere."""

    def __init__(self, lock):
        self.lock = lock
        self.contended = threading.Event()
        self.free_entries = []

    def __enter__(self):
        if self.lock.acquire(blocking=False):
            self.free_entries.append(threading.current_thread().name)
        else:
            self.contended.set()  # another thread holds the lock right now
            if not self.lock.acquire(timeout=TIMEOUT):
                raise TimeoutError("the model lock was never released")
        return self

    def __exit__(self, *exc_info):
        self.lock.release()
        return False


def test_other_threads_wait_for_the_lock(monkeypatch):
    model = _Model(True)
    spy = _SpyLock(model_lock(model))
    monkeypatch.setattr(nemotron_modes, "model_lock", lambda _model: spy)
    held, release, entered = threading.Event(), threading.Event(), threading.Event()
    seen = []

    def holder():
        with attention_mode(model, diffusion_lm=False):
            held.set()
            assert release.wait(TIMEOUT), "the holder was never released"
            seen.append(("holder", current_modes(model)))

    def competitor():
        with attention_mode(model, diffusion_lm=True):
            entered.set()
            seen.append(("competitor", current_modes(model)))

    first = _Worker("holder", holder)
    first.start()
    try:
        assert held.wait(TIMEOUT)
        second = _Worker("competitor", competitor)
        second.start()
        # The competitor tried to enter while the holder was inside its scope,
        # and it is still out: the holder cannot leave before `release` is set.
        assert spy.contended.wait(TIMEOUT)
        assert not entered.is_set()
        assert current_modes(model) == (False,)
    finally:
        release.set()
    first.finish()
    second.finish()
    assert spy.free_entries == ["holder"]
    assert seen == [("holder", (False,)), ("competitor", (True,))]
    assert current_modes(model) == (True,)
    assert model_lock(model) is model_lock(model)


def test_a_suspended_scope_refuses_entry_from_its_thread():
    # PRI-123 SF2: two generators taking turns on one thread must not share flags.
    model, writes = _logged_model(True, False)

    def request(diffusion_lm, seen):
        with attention_mode(model, diffusion_lm=diffusion_lm):
            seen.append(current_modes(model))
            yield
            with attention_mode(model, diffusion_lm=not diffusion_lm):  # nested while running
                seen.append(current_modes(model))
            seen.append(current_modes(model))
            yield

    seen_a, seen_b = [], []
    a = request(False, seen_a)
    next(a)  # A is suspended inside its causal scope
    writes.clear()
    b = request(True, seen_b)
    with pytest.raises(RuntimeError, match=SUSPENDED):
        next(b)
    with pytest.raises(RuntimeError, match=SUSPENDED):
        with attention_mode(model, diffusion_lm=True):  # plain code on this thread, too
            pass
    assert writes == [] and seen_b == []  # refused before any flag changed
    assert _free_elsewhere(model, wait=False) is False  # other threads still wait
    next(a)
    assert seen_a == [(False, False), (True, True), (False, False)]
    a.close()
    assert current_modes(model) == (True, False)  # the original, mixed flags
    assert _free_elsewhere(model, wait=True) is True  # no lock level left behind
    with attention_mode(model, diffusion_lm=True):
        assert current_modes(model) == (True, True)
    assert current_modes(model) == (True, False)


def test_nested_scopes_on_one_call_stack():
    model = _Model(True, False)

    @contextmanager
    def causal():  # a wrapper generator, resumed by contextlib
        with attention_mode(model, diffusion_lm=False):
            yield

    def step(diffusion_lm):  # a prefill or block step inside a request
        with attention_mode(model, diffusion_lm=diffusion_lm):
            return current_modes(model)

    with attention_mode(model, diffusion_lm=True):
        assert step(False) == (False, False)
        assert current_modes(model) == (True, True)
        with causal():
            assert step(True) == (True, True)
            with causal():
                assert current_modes(model) == (False, False)
            model.encoder.layers[1].self_attn.diffusion_lm = True  # a released sampler flip
            assert step(False) == (False, False)
            assert current_modes(model) == (False, True)  # the flip comes back
        assert current_modes(model) == (True, True)
    assert current_modes(model) == (True, False)


def test_exit_stack_entries_nest():
    model = _Model(True, False)

    def enter_causal(stack):  # returns with its scope still open
        stack.enter_context(attention_mode(model, diffusion_lm=False))

    with ExitStack() as stack:
        stack.enter_context(attention_mode(model, diffusion_lm=True))
        assert current_modes(model) == (True, True)
        enter_causal(stack)
        assert current_modes(model) == (False, False)
        with attention_mode(model, diffusion_lm=True):
            assert current_modes(model) == (True, True)
        assert current_modes(model) == (False, False)
    assert current_modes(model) == (True, False)


def test_generators_may_use_scopes_between_yields():
    model = _Model(True, False)

    def request():
        for _ in range(2):
            with attention_mode(model, diffusion_lm=False):
                modes = current_modes(model)
            yield modes

    gen = request()
    assert next(gen) == (False, False)
    assert current_modes(model) == (True, False)
    with attention_mode(model, diffusion_lm=True):  # the suspended generator holds no scope
        assert next(gen) == (False, False)  # its next step nests inside this scope
        assert current_modes(model) == (True, True)
    assert current_modes(model) == (True, False)
    gen.close()


def test_exceptions_in_nested_scopes_restore_every_level():
    model = _Model(True, False)
    with pytest.raises(ValueError, match="outer"):
        with attention_mode(model, diffusion_lm=False):
            with pytest.raises(KeyError):
                with attention_mode(model, diffusion_lm=True):
                    with attention_mode(model, diffusion_lm=False):
                        raise KeyError("inner")
            assert current_modes(model) == (False, False)
            with attention_mode(model, diffusion_lm=True):
                raise ValueError("outer")
    assert current_modes(model) == (True, False)

    def failing():
        with attention_mode(model, diffusion_lm=False):
            yield
            raise OSError("mid-request")

    gen = failing()
    next(gen)
    with pytest.raises(OSError, match="mid-request"):
        next(gen)
    assert current_modes(model) == (True, False)
    with attention_mode(model, diffusion_lm=True):  # no open scope was left behind
        assert current_modes(model) == (True, True)
    assert _free_elsewhere(model, wait=True) is True


def test_a_scope_closed_first_hands_its_saved_flags_on():
    model = _Model(True, False)

    def stream():
        with attention_mode(model, diffusion_lm=True):
            yield
            yield

    gen = stream()
    with attention_mode(model, diffusion_lm=False):
        next(gen)  # opened inside this scope, then left suspended in its own
        assert current_modes(model) == (True, True)
    assert current_modes(model) == (True, True)  # the stream's scope is still open
    with pytest.raises(RuntimeError, match=SUSPENDED):
        with attention_mode(model, diffusion_lm=False):
            pass
    gen.close()
    assert current_modes(model) == (True, False)  # the flags from before both scopes
    assert _free_elsewhere(model, wait=True) is True


def test_a_scope_held_across_await_refuses_other_tasks():
    model = _Model(True)

    async def holder(ready, done):
        with attention_mode(model, diffusion_lm=False):
            ready.set()
            await done.wait()
            return current_modes(model)

    async def intruder():
        with attention_mode(model, diffusion_lm=True):
            return current_modes(model)

    async def main():
        ready, done = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(holder(ready, done))
        await asyncio.wait_for(ready.wait(), TIMEOUT)
        with pytest.raises(RuntimeError, match=SUSPENDED):
            await intruder()
        done.set()
        return await asyncio.wait_for(task, TIMEOUT)

    assert asyncio.run(main()) == (False,)
    assert current_modes(model) == (True,)


@pytest.mark.parametrize("delegation", ["yield-from", "for-loop"])
def test_a_delegating_wrapper_nests(delegation):
    # PRI-128 SF3: a @contextmanager that delegates to a generator nests like a direct one.
    model = _Model(True, False)
    seen = []

    def body():
        with attention_mode(model, diffusion_lm=False):
            seen.append(current_modes(model))
            yield

    @contextmanager
    def causal():
        if delegation == "yield-from":
            yield from body()
        else:
            for _ in body():
                yield

    with causal():
        assert current_modes(model) == (False, False)
        with attention_mode(model, diffusion_lm=True):
            assert current_modes(model) == (True, True)
        assert current_modes(model) == (False, False)
        with causal():  # a second delegated level
            assert current_modes(model) == (False, False)
    assert seen == [(False, False)] * 2
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


@pytest.mark.parametrize("pauses", [False, True])
def test_a_finished_coroutine_helper_leaves_its_entry_to_the_request(pauses):
    # PRI-126 R1: like the synchronous ExitStack helper, without any competing request.
    model = _Model(True, False)

    async def enter(stack):
        if pauses:
            await asyncio.sleep(0)
        stack.enter_context(attention_mode(model, diffusion_lm=False))
        if pauses:
            await asyncio.sleep(0)  # the whole request waits here, the entry included

    async def intruder():
        with attention_mode(model, diffusion_lm=True):
            pass

    async def request():
        seen = []
        with ExitStack() as stack:
            await enter(stack)  # finished; its entry is still open
            seen.append(current_modes(model))
            with attention_mode(model, diffusion_lm=True):
                seen.append(current_modes(model))
            seen.append(current_modes(model))
            with pytest.raises(RuntimeError, match=SUSPENDED):
                await asyncio.wait_for(asyncio.create_task(intruder()), TIMEOUT)
            seen.append(current_modes(model))  # another request is still refused
        seen.append(current_modes(model))
        return seen

    expected = [(False, False), (True, True), (False, False), (False, False), (True, False)]
    assert asyncio.run(request()) == expected
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


def test_async_context_manager_wrappers_nest():
    model = _Model(True, False)

    async def body():
        with attention_mode(model, diffusion_lm=False):
            yield

    @asynccontextmanager
    async def causal():
        async for _ in body():  # delegates to an inner async generator
            yield

    async def enter(stack):
        await stack.enter_async_context(causal())

    async def request():
        seen = []
        async with causal():
            seen.append(current_modes(model))
            with attention_mode(model, diffusion_lm=True):
                seen.append(current_modes(model))
            seen.append(current_modes(model))
        async with AsyncExitStack() as stack:
            await enter(stack)  # a finished helper with the wrapper still open
            seen.append(current_modes(model))
            with attention_mode(model, diffusion_lm=True):
                seen.append(current_modes(model))
            seen.append(current_modes(model))
        seen.append(current_modes(model))
        return seen

    expected = [(False, False), (True, True), (False, False)] * 2 + [(True, False)]
    assert asyncio.run(request()) == expected
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


def test_delegation_without_contextlib_still_refuses_entry():
    # Control: a ``yield from`` chain that a plain caller consumes can stop on its own.
    model, writes = _logged_model(True, False)

    def body():
        with attention_mode(model, diffusion_lm=False):
            yield current_modes(model)

    def outer():
        yield from body()

    gen = outer()
    assert next(gen) == (False, False)  # body is suspended inside its scope
    writes.clear()
    with pytest.raises(RuntimeError, match=SUSPENDED):
        with attention_mode(model, diffusion_lm=True):
            pass
    assert writes == []
    gen.close()
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


def test_a_wrapper_juggling_scopes_is_refused():
    # Control: a @contextmanager chain that runs while a generator it started is
    # suspended inside a scope could resume either one, so entries are refused.
    model, writes = _logged_model(True, False)

    def stream(diffusion_lm):
        with attention_mode(model, diffusion_lm=diffusion_lm):
            yield current_modes(model)

    @contextmanager
    def juggle():
        first = stream(False)
        assert next(first) == (False, False)
        writes.clear()
        try:
            with pytest.raises(RuntimeError, match=SUSPENDED):
                next(stream(True))
            with pytest.raises(RuntimeError, match=SUSPENDED):
                with attention_mode(model, diffusion_lm=True):
                    pass
            assert writes == []
            yield
        finally:
            first.close()

    with juggle():
        # Accepted: the paused chain only resumes when this ``with`` closes.
        assert current_modes(model) == (False, False)
        with attention_mode(model, diffusion_lm=True):
            assert current_modes(model) == (True, True)
        assert current_modes(model) == (False, False)
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


def test_interleaved_async_streams_are_refused():
    # Control: an async generator can stop at ``yield`` while its consumer runs on.
    model, writes = _logged_model(True, False)

    async def stream(diffusion_lm):
        with attention_mode(model, diffusion_lm=diffusion_lm):
            yield current_modes(model)
            yield current_modes(model)

    async def main():
        first = stream(False)
        assert await anext(first) == (False, False)
        writes.clear()
        with pytest.raises(RuntimeError, match=SUSPENDED):
            await anext(stream(True))
        with pytest.raises(RuntimeError, match=SUSPENDED):
            with attention_mode(model, diffusion_lm=True):
                pass
        assert writes == []
        assert await anext(first) == (False, False)
        await first.aclose()

    asyncio.run(main())
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


# The test_documented_limit_* tests pin the limits that the module docstring
# states, as they behave on Python 3.10 and 3.12 alike. A change that lifts or
# alters a limit fails one of them: update the docstring together with it.


def test_documented_limit_an_escaped_inner_generator_runs_with_a_newer_scope():
    # Ownership is inferred, not enforced: only contextlib may resume a wrapper's
    # inner generator. One that escapes is not refused when other code resumes it
    # inside a newer scope, and its body sees that scope's flags, not its own.
    model = _Model(True, False)
    escaped, seen = [], []

    def body():
        with attention_mode(model, diffusion_lm=False):
            yield
            seen.append(current_modes(model))
            yield

    @contextmanager
    def causal():
        inner = body()
        escaped.append(inner)  # the wrapper lets its inner generator escape
        yield from inner

    with causal():
        assert current_modes(model) == (False, False)
        with attention_mode(model, diffusion_lm=True):  # accepted, as in plain nesting
            next(escaped[0])  # resumed by this code, not by contextlib
        assert current_modes(model) == (False, False)
    assert seen == [(True, True)]  # the newer scope's flags, not the inner (False, False)
    assert current_modes(model) == (True, False)
    assert _free_elsewhere(model, wait=True) is True


def test_documented_limit_a_finished_generator_helper_keeps_owning_its_entry():
    # Unlike a plain helper (test_exit_stack_entries_nest) or an awaited coroutine
    # (test_a_finished_coroutine_helper_leaves_its_entry_to_the_request), a
    # generator that leaves an entry on its caller's stack still owns it after it
    # has finished: even the same request's next entry is refused until the stack
    # closes.
    model, writes = _logged_model(True, False)

    def enter_causal(stack):
        stack.enter_context(attention_mode(model, diffusion_lm=False))
        yield

    with ExitStack() as stack:
        helper = enter_causal(stack)
        assert list(helper) == [None] and helper.gi_frame is None  # it has finished
        assert current_modes(model) == (False, False)
        writes.clear()
        with pytest.raises(RuntimeError, match=SUSPENDED):
            with attention_mode(model, diffusion_lm=True):  # nested in the same request
                pass
        assert writes == []  # refused before any flag changed
        assert current_modes(model) == (False, False)
    assert current_modes(model) == (True, False)  # closing the stack restores the flags
    assert _free_elsewhere(model, wait=True) is True


@contextmanager
def _collection_paused():
    """Keep the cyclic garbage collector from running inside the block.

    Whether a collection finalizes the abandoned owner of an open scope differs
    by version: never under Python 3.10 (the registry's frames keep it alive),
    possibly in any collection under 3.12. With the collector paused, the tests
    below assert only what holds on both.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def test_documented_limit_an_abandoned_task_keeps_its_scope_until_cancelled():
    # Garbage collection is not a cleanup path: dropping the last reference to a
    # task that waits inside a scope closes nothing (the future's callbacks hold
    # the task), so the scope keeps the flags and the lock until it is cancelled.
    # No gc.collect() here: under 3.10 it changes nothing, but under 3.12 it may
    # finalize the task, so this test asserts neither.
    model = _Model(True, False)

    async def holder(entered):
        with attention_mode(model, diffusion_lm=False):
            entered.set()
            await asyncio.get_running_loop().create_future()  # nothing else refers to it

    async def main():
        entered = asyncio.Event()
        task = asyncio.create_task(holder(entered))
        handle = weakref.ref(task)
        try:
            await asyncio.wait_for(entered.wait(), TIMEOUT)
            (scope,) = nemotron_modes._SCOPES[model]
            assert scope.owner is task.get_coro().cr_frame
            with _collection_paused():
                del task  # the last reference the application had
                assert handle() is not None and not handle().done()
                assert nemotron_modes._SCOPES[model] == [scope]  # with the task's frame
                assert scope.owner is handle().get_coro().cr_frame
                assert current_modes(model) == (False, False)
                assert _free_elsewhere(model, wait=False) is False
                handle().cancel()  # the explicit cleanup, on the thread that opened it
                with pytest.raises(asyncio.CancelledError):
                    await handle()
            assert nemotron_modes._SCOPES[model] == []
            assert (scope.owner, scope.inner) == (None, ())  # the frames are released
            assert current_modes(model) == (True, False)
            assert _free_elsewhere(model, wait=True) is True
        finally:
            leftover = handle()
            if leftover is not None:
                leftover.cancel()
                await asyncio.gather(leftover, return_exceptions=True)

    asyncio.run(main())
    assert current_modes(model) == (True, False)


def test_documented_limit_an_abandoned_generator_keeps_its_scope_until_closed():
    # As for the task above: a generator that refers to itself is not closed when
    # the last outside reference goes, so its scope keeps the flags and the lock
    # until the generator is closed explicitly. The collector stays paused for the
    # same reason.
    model = _Model(True, False)

    def stream():
        with attention_mode(model, diffusion_lm=False):
            itself = yield
            yield itself

    gen = stream()
    handle = weakref.ref(gen)
    try:
        next(gen)
        assert gen.send(gen) is gen  # it now refers to itself
        (scope,) = nemotron_modes._SCOPES[model]
        assert scope.owner is gen.gi_frame and scope.inner == ()
        with _collection_paused():
            del gen  # the last reference the application had
            assert handle() is not None
            assert nemotron_modes._SCOPES[model] == [scope]  # with the generator's frame
            assert scope.owner is handle().gi_frame
            assert current_modes(model) == (False, False)
            assert _free_elsewhere(model, wait=False) is False
            handle().close()  # the explicit cleanup, on the thread that opened it
        assert nemotron_modes._SCOPES[model] == []
        assert (scope.owner, scope.inner) == (None, ())  # the frames are released
        assert current_modes(model) == (True, False)
        assert _free_elsewhere(model, wait=True) is True
    finally:
        leftover = handle()
        if leftover is not None:
            leftover.close()


async def _delegated_request(model, *, closing, ending):
    """Run a request through an ``@asynccontextmanager`` that delegates with ``async for``.

    The request fails (``ending="error"``) or is cancelled inside the wrapper.
    Returns the modes inside the wrapper and right after it has exited, and the
    event-loop turns that passed before the flags were back (at most ``TURNS``).
    """
    seen = []

    async def body():
        with attention_mode(model, diffusion_lm=False):
            yield

    @asynccontextmanager
    async def causal():
        if closing:
            async with aclosing(body()) as inner:  # closes body inside the wrapper
                async for _ in inner:
                    yield
        else:
            async for _ in body():  # leaves an abandoned body to the loop's finalizer
                yield

    async def request(entered):
        try:
            async with causal():
                seen.append(current_modes(model))
                if ending == "error":
                    raise KeyError("mid-request")
                entered.set()
                await asyncio.get_running_loop().create_future()  # until cancelled
        finally:
            seen.append(current_modes(model))  # right after the wrapper has exited

    entered = asyncio.Event()
    task = asyncio.create_task(request(entered))
    try:
        if ending == "cancellation":
            await asyncio.wait_for(entered.wait(), TIMEOUT)
            task.cancel()
        with pytest.raises(KeyError if ending == "error" else asyncio.CancelledError):
            await task
        turns = 0
        while current_modes(model) != (True, False):
            assert turns < TURNS, f"the flags were not back after {TURNS} loop turns"
            await asyncio.sleep(0)  # exactly one loop turn, no timer
            turns += 1
        return seen, turns
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("ending", ["error", "cancellation"])
def test_aclosing_delegation_restores_before_the_wrapper_exits(ending):
    # The usage rule for async delegation: contextlib.aclosing closes the inner
    # generator inside the wrapper, so the flags are back before it exits.
    model = _Model(True, False)
    seen, turns = asyncio.run(_delegated_request(model, closing=True, ending=ending))
    assert seen == [(False, False), (True, False)]
    assert turns == 0
    assert _free_elsewhere(model, wait=True) is True


@pytest.mark.parametrize("ending", ["error", "cancellation"])
def test_documented_limit_bare_async_for_delegation_restores_after_the_wrapper_exits(ending):
    # With bare ``async for``, the event loop's async-generator finalizer closes the
    # abandoned inner generator on a later loop turn, after the wrapper has exited
    # (test_async_context_manager_wrappers_nest covers the normal exit, which
    # restores at once). Measured: one turn after the request's task is done, under
    # 3.10 and 3.12 alike; the test allows up to TURNS.
    model = _Model(True, False)
    seen, turns = asyncio.run(_delegated_request(model, closing=False, ending=ending))
    assert seen == [(False, False), (False, False)]  # still causal after the wrapper
    assert 0 < turns <= TURNS  # back later, without an explicit close
    assert _free_elsewhere(model, wait=True) is True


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
