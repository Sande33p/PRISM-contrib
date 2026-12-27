#!/usr/bin/env python3
"""U2 BF16 first-step numerical screen (candidate protocol v2.1): observer and driver.

Separate from tools/parity/u2_text.py (v1); v1 bytes and completion semantics are
unchanged and reused only by import. For each case the session runs O0, P0, P1, O1:
the actual pinned ``generate_text_bd`` (O) or the actual ``U2TextRuntime.generate``
through ``U2ReferenceAdapter`` (P), with the frozen v1 fixture's prompts and settings
and every RNG stream reset before each path. The v1 line observer records the first
model call; after the completed first sampler step a ``ProbeStop`` (BaseException) is
raised from the generator frame, so the actual no_grad/inference_mode contexts unwind
and no second model invocation starts. ``probe_complete`` is recorded separately and
is never an EOA or length terminal. This command grants no execution authority and
cannot award acceptance; scoring is in u2_text_v2_score.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import signal
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any

# The launcher executes this file, rather than python -m.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from src.backends.text_contracts import TextRequest
from src.backends.u2_checkpoint import (
    BoundCheckpoint,
    CheckpointError,
    UnsupportedRuntimeError,
    VerifiedFiles,
    imported_code,
    json_object,
    load_checkpoint,
    require_import_runtime,
    safe_path,
    sha256,
    verify_manifest,
)
from src.backends.u2_preflight import (
    SOURCE_HASHES,
    SOURCE_REVISION,
    U2PreflightRequirements,
    preflight_u2,
)
from src.backends.u2_reference import ExecutionControl, U2ReferenceAdapter
from src.backends.u2_text_renderer import TOKENIZER_ARTIFACT_NAMES, tokenizer_digest
from src.backends.u2_text_runtime import BOA, EOA, MASK, U2TextRuntime
from tools.parity import u2_text as v1
from tools.parity import u2_text_v2_score as scorer
from torch import Tensor

# One source of truth for the frozen values the scorer checks.
PROTOCOL = scorer.PROTOCOL
V1_EVALUATOR_SHA256 = scorer.V1_EVALUATOR_SHA256
CASE_ORDER = scorer.CASES
PATH_SEQUENCE = scorer.PATH_SEQUENCE
# Seconds after the job-start origin captured on the job script's first line. The
# watchdog/walltime entries are enforced outside this process by the launch template.
SCHEDULE = scorer.SCHEDULE
# The private run context the launch packet admits; the scorer re-checks it.
REQUIRED_CONTEXT = scorer.ADMISSION_FIELDS
EVIDENCE_SUFFIXES = (
    "-trace.json",
    "-mask.bin",
    "-logits.bin",
    "-events.jsonl",
    "-confidence.bin",
    "session-journal.jsonl",
)
_COMMIT_CODE = ExecutionControl.commit.__code__


class ProbeStop(BaseException):
    """Deliberate stop after the completed first sampler step; never EOA or length."""


class AdmissionClosed(BaseException):
    """A path or forward was refused because the stop-admission deadline passed."""


class SecondInvocationRefused(BaseException):
    """The generator reached a second model invocation; it was refused unexecuted."""


class TerminationRequested(BaseException):
    """SIGTERM/SIGINT from the watchdog or scheduler; finalize partial evidence."""


class StageClock:
    """Elapsed seconds from the job-start origin, advanced by a monotonic clock.

    Stage marks are appended to an fsynced session journal when one is attached, so
    they survive a hard kill that prevents result.json.
    """

    def __init__(
        self,
        origin_epoch_s: float,
        *,
        wall: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.origin_epoch_s = float(origin_epoch_s)
        self._monotonic = monotonic
        self._start = monotonic()
        self.offset_s = wall() - self.origin_epoch_s
        if not math.isfinite(self.offset_s) or not 0 <= self.offset_s < SCHEDULE["pbs_walltime_s"]:
            raise v1.EvidenceError("deadline origin is not a plausible job-start time")
        self.marks: list[dict[str, Any]] = []
        self.journal: Path | None = None

    def elapsed(self) -> float:
        return self.offset_s + (self._monotonic() - self._start)

    def mark(self, stage: str, **detail: Any) -> float:
        value = self.elapsed()
        record = {"stage": stage, "elapsed_s": value, **detail}
        self.marks.append(record)
        if self.journal is not None:
            with self.journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return value

    def admit_forward(self) -> float:
        """The elapsed time of an admission before the stop-admission time; else refuse."""
        now = self.elapsed()
        if now >= SCHEDULE["stop_admitting_forwards_at_s"]:
            raise AdmissionClosed(
                f"elapsed {now:.3f}s >= stop-admission {SCHEDULE['stop_admitting_forwards_at_s']}s"
            )
        return now


def check_outcome(exc: BaseException) -> str:
    """A verification outcome: 'failed' only for an observed binding change.

    Any other exception (an interrupting signal, an I/O error) means the check did not
    complete: it is recorded as an error, which leaves the evidence missing, not FAIL.
    """
    kind = "failed" if isinstance(exc, CheckpointError) else "error"
    return f"{kind}: {type(exc).__name__}: {exc}"


def layout(value: Any) -> dict[str, Any]:
    """Original tensor layout before any recorder copy, cast or contiguity change."""
    if not isinstance(value, Tensor):
        plain = value if value is None or isinstance(value, bool | int | float | str) else None
        return {"python_type": type(value).__name__, "value": plain}
    record: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "layout": str(value.layout),
        "stride": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "is_contiguous": value.is_contiguous(),
        "is_inference": value.is_inference(),
        "requires_grad": value.requires_grad,
        "is_view": value._is_view(),
    }
    try:
        record["storage_nbytes"] = value.untyped_storage().nbytes()
    except Exception as exc:  # pragma: no cover - backend dependent
        record["storage_nbytes"] = f"unavailable: {type(exc).__name__}: {exc}"
    return record


def mode_context(device: torch.device) -> dict[str, Any]:
    """Gradient, inference, autocast and determinism state in the calling context."""
    record: dict[str, Any] = {
        "tracer_active": sys.gettrace() is not None,
        "grad_enabled": torch.is_grad_enabled(),
        "inference_mode_enabled": torch.is_inference_mode_enabled(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    try:
        record["autocast"] = {
            "device_type": device.type,
            "enabled": torch.is_autocast_enabled(device.type),
            "dtype": str(torch.get_autocast_dtype(device.type)),
        }
    except Exception as exc:  # pragma: no cover - backend dependent
        record["autocast"] = {"device_type": device.type, "unavailable": f"{exc}"}
    return record


def synchronize(device: torch.device) -> str:
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize(device)
        return f"torch.{device.type}.synchronize({device})"
    return "not applicable: host device executes synchronously"


def allocator_stats(device: torch.device) -> dict[str, Any]:
    if device.type not in ("cuda", "xpu"):
        return {"unavailable": f"{device.type} has no caching-allocator statistics"}
    backend = getattr(torch, device.type)
    stats: dict[str, Any] = {}
    for name in (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        function = getattr(backend, name, None)
        try:
            stats[name] = int(function(device)) if function else "unavailable: not provided"
        except Exception as exc:  # pragma: no cover - backend dependent
            stats[name] = f"unavailable: {type(exc).__name__}: {exc}"
    return stats


_GLOBAL_HOOK_REGISTRIES = scorer.GLOBAL_HOOK_REGISTRIES


def global_module_hooks() -> dict[str, int]:
    """Entries in torch's process-wide module hook registries (outside the binding)."""
    from torch.nn.modules import module as nn_module

    return {
        name: len(getattr(nn_module, name))
        for name in _GLOBAL_HOOK_REGISTRIES
        if hasattr(nn_module, name)
    }


def attention_backend(bound: BoundCheckpoint) -> dict[str, Any]:
    config = getattr(bound.model, "config", None)
    return {
        "effective_hf_attn_implementation": getattr(config, "_attn_implementation", None),
        "kernel_selection": "SDPA kernel choice is not observable from Python; not inferred",
    }


def identity_record(bound: BoundCheckpoint) -> dict[str, Any]:
    return {
        "runtime_identity": dataclasses.asdict(bound.spec.identity),
        "dtype": str(bound.spec.dtype),
        "device": str(bound.spec.device),
        "tokenizer_digest": getattr(bound.tokenizer, "tokenizer_digest", None),
        "bound_model_object": id(bound.model),
    }


class FirstStepObservations(v1.Observations):
    """v1 line observations plus layout/context records, stopped after step one.

    The stop is raised from the trace function at the first line event after v1's
    finish_step completed call 0; CPython then unsets the tracer and the exception
    unwinds the generator frame. Nothing is patched, wrapped or hooked in the model.
    """

    def __init__(
        self,
        root: Path,
        label: str,
        path: str,
        function: Callable[..., Any],
        max_calls: int,
        case_id: str,
        repetition: int,
        *,
        device: torch.device,
        admission: Callable[[], float],
        attention: Callable[[], dict[str, Any]],
    ) -> None:
        super().__init__(root, label, path, function, max_calls, case_id, repetition)
        self.device, self.admission, self.attention = device, admission, attention
        self.admitted_s: float | None = None
        self.probe_complete = False
        self.instrumentation_error: str | None = None
        self.second_invocation_attempts = 0
        self.refusals: list[str] = []
        self.binding: dict[str, str] | None = None

    def refuse(self, reason: str) -> None:
        self.refusals.append(reason)
        self.journal("refused", {"label": self.label, "reason": reason, "calls": len(self.calls)})

    def trace(self, frame: FrameType, event: str, arg: Any) -> Any:
        code = frame.f_code
        if code is not self.code and code is not _COMMIT_CODE:
            return None
        try:
            result = super().trace(frame, event, arg)
            done = (
                code is self.code
                and event == "line"
                and not self.probe_complete
                and len(self.calls) == 1
                and self.pending is None
                and "post_selection_ids" in self.calls[0]
            )
            if done:
                self._complete_first_step(frame.f_locals)
        except BaseException as exc:
            self.instrumentation_error = f"{type(exc).__name__}: {exc}"
            raise
        if done:
            self.probe_complete = True
            self.journal("probe_complete", {"label": self.label, "call_index": 0})
            raise ProbeStop(f"{self.label}: first sampler step complete")
        return result

    def _complete_first_step(self, values: Any) -> None:
        entry = self.calls[0]
        entry["label"] = self.label
        entry["first_step_observation"] = "actual sampler locals at the step boundary"
        if not entry.get("transfer_quota"):
            entry["first_step_observation"] = "zero-quota first step: no sampler confidence"
            return
        rows, start = len(entry["candidate_ids"]), entry["code_start"]
        if self.path == "oracle":
            candidate = values["x0_p_mask"]
            selection = values["confidence"][0, start : start + rows]
        else:
            candidate = values["probabilities"].gather(1, values["candidates"][:, None]).squeeze(1)
            selection = values["confidence"]
        entry["confidence_layouts"] = {
            "candidate": layout(candidate),
            "selection": layout(selection),
        }
        entry["candidate_confidence_fp64"] = v1.tensor_record(
            self.root, f"{self.label}-0-candidate-confidence.bin", candidate
        )
        entry["selection_confidence_fp64"] = v1.tensor_record(
            self.root, f"{self.label}-0-selection-confidence.bin", selection
        )

    def forward(
        self, operation: Callable[[], Tensor], x: Tensor, types: Tensor, kwargs: dict[str, Any]
    ) -> Tensor:
        def observed() -> Tensor:
            # v1 appended this call's entry and journaled forward_start already.
            entry = self.calls[-1]
            entry["label"] = self.label
            entry["admitted_at_s"] = self.admitted_s
            entry["infer_mmu"] = kwargs["infer_mmu"]
            entry["binding_checks"] = self.binding
            entry["model_entry"] = mode_context(self.device)
            entry["global_module_hooks"] = global_module_hooks()
            entry["attention_backend"] = self.attention()
            entry["input_layouts"] = {
                "input_ids": layout(x),
                "type_position_ids": layout(types),
                **{key: layout(value) for key, value in kwargs.items()},
            }
            entry["allocator"] = {"before": allocator_stats(self.device)}
            entry["timing"] = {"sync_before": synchronize(self.device)}
            start = time.perf_counter_ns()
            result = operation()
            entry["timing"]["sync_after"] = synchronize(self.device)
            entry["timing"]["synchronized_forward_ns"] = time.perf_counter_ns() - start
            entry["output_layout"] = layout(result)
            entry["allocator"]["after"] = allocator_stats(self.device)
            return result

        return super().forward(observed, x, types, kwargs)


class ObservedModelV2(v1.ObservedModel):
    """v1 wrapper checks in v1 order, with recorded receipts and the v2 call guard."""

    observer: FirstStepObservations

    def __call__(
        self,
        input_ids: Tensor,
        type_position_ids: Tensor,
        *,
        attention_mask: Tensor,
        infer_mmu: bool,
        is_clean: Tensor,
        position_ids: Tensor,
    ) -> Tensor:
        observer = self.observer
        if observer.calls:
            observer.second_invocation_attempts += 1
            observer.refuse("second model invocation")
            raise SecondInvocationRefused(f"{observer.label}: second invocation not executed")
        try:
            observer.admitted_s = observer.admission()
        except AdmissionClosed:
            observer.refuse("stop-admission deadline")
            raise
        checks = {"before": "unobserved", "after": "unobserved", "output_identity": "unobserved"}
        observer.binding = checks
        try:
            self.bound.verify_binding()
        except BaseException as exc:
            checks["before"] = check_outcome(exc)
            raise
        checks["before"] = "verified"
        kwargs: dict[str, Any] = dict(
            attention_mask=attention_mask,
            infer_mmu=infer_mmu,
            is_clean=is_clean,
            position_ids=position_ids,
        )
        result = observer.forward(
            lambda: self.bound.model(input_ids, type_position_ids, **kwargs),
            input_ids,
            type_position_ids,
            kwargs,
        )
        try:
            self.bound.verify_binding()
        except BaseException as exc:
            checks["after"] = check_outcome(exc)
            raise
        checks["after"] = "verified"
        if (
            result.dtype != self.spec.dtype
            or result.device != self.spec.device
            or result.shape[1] != self.spec.identity.vocab_size
        ):
            checks["output_identity"] = "failed: dtype/device/model dimension mismatch"
            raise CheckpointError("actual output dtype/device/model dimension mismatch")
        checks["output_identity"] = "verified"
        return result


def run_first_step_path(
    bound: BoundCheckpoint,
    generator: ModuleType,
    report: Any,
    request: TextRequest,
    path: str,
    root: Path,
    label: str,
    *,
    case_id: str,
    repetition: int,
    captures: list[dict[str, Any]],
    admission: Callable[[], float],
) -> dict[str, Any]:
    """Run one actual generator to its completed first step; never a second forward.

    The capture is appended to ``captures`` before execution so an interruption keeps
    it. Full loaded-state verification is at session boundaries, not per path.
    """
    oracle = path == "oracle"
    device = bound.spec.device
    function = generator.generate_text_bd if oracle else U2TextRuntime.generate
    observer = FirstStepObservations(
        root,
        label,
        path,
        function,
        request.max_model_calls,
        case_id,
        repetition,
        device=device,
        admission=admission,
        attention=lambda: attention_backend(bound),
    )
    result: dict[str, Any] = {
        "label": label,
        "sequence_index": len(captures),
        "case_id": case_id,
        "path": path,
        "repetition": repetition,
        "request": dataclasses.asdict(request),
        "calls": observer.calls,
        "identity_at_start": identity_record(bound),
        "rng": v1.reset_rng(request.seed, device),
        "context_before": mode_context(device),
    }
    captures.append(result)
    model = ObservedModelV2(bound, observer)
    adapter: U2ReferenceAdapter | None = None
    interruption: BaseException | None = None
    try:
        with observer:
            if oracle:
                prefix = [*request.prompt_ids, BOA]
                n = len(prefix)

                def tensor(xs: list[int]) -> Tensor:
                    return torch.tensor(xs, dtype=torch.long, device=device)

                # Identical arguments to v1 run_path.
                output = generator.generate_text_bd(
                    model,
                    tensor(prefix)[:, None].repeat(1, 8),
                    tensor([1] * n),
                    gen_length=request.max_new_tokens,
                    block_length=request.block_size,
                    steps_per_block=request.steps_per_block,
                    temperature=0.0,
                    cfg_scale=0.0,
                    remasking="low_confidence",
                    mask_id=MASK,
                    answer_type_id=3,
                    early_stop_tokens=[EOA],
                    tokenizer=bound.tokenizer.tokenizer,
                    prefix_turn_ids=tensor([0] * (n - 1) + [1]),
                    prefix_block_ids=tensor([-1] * (n - 1) + [0]),
                    prefix_is_clean=tensor([1] * (n - 1) + [0]),
                    prefix_position_ids=tensor(list(range(n))),
                    generated_turn_id=1,
                    generated_position_start=n,
                    require_meta_mask=True,
                )
                result["generator_returned"] = {"output_ids": v1._list(output)}
            else:
                adapter = U2ReferenceAdapter(U2TextRuntime(model, preflight=report))
                terminal = adapter.generate(request)
                result["generator_returned"] = json.loads(json.dumps(dataclasses.asdict(terminal)))
    except ProbeStop:
        pass
    except BaseException as exc:
        result["exception"] = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, Exception | AdmissionClosed | SecondInvocationRefused):
            interruption = exc
    if adapter is not None:
        record = adapter._records.get(request.request_id)
        if record is not None and record.result is not None:
            receipt = dataclasses.asdict(record.result)
            result["prism_control_receipt"] = json.loads(json.dumps(receipt))
    result["probe_complete"] = observer.probe_complete and "exception" not in result
    result["stop"] = (
        "probe_stop"
        if result["probe_complete"]
        else "exception"
        if "exception" in result
        else "generator_returned"
    )
    result["instrumentation_error"] = observer.instrumentation_error
    result["refusals"] = list(observer.refusals)
    result["binding_checks_without_forward"] = None if observer.calls else observer.binding
    result["context_after"] = mode_context(device)
    result["context_restored"] = result["context_after"] == result["context_before"]
    result["observed_usage"] = {
        "forward_starts": len(observer.calls),
        "forward_returns": sum(c["return_observed"] for c in observer.calls),
        "processed_positions": sum(c["processed_positions_on_return"] for c in observer.calls),
        "second_invocation_attempts": observer.second_invocation_attempts,
    }
    result["first_step_complete"] = (
        bool(observer.calls) and "post_selection_ids" in observer.calls[0]
    )
    v1.write_json(root / f"{label}-trace.json", result)
    if interruption is not None:
        raise interruption
    return result


def new_session() -> dict[str, Any]:
    return {
        "case_order": list(CASE_ORDER),
        "path_sequence": [list(item) for item in PATH_SEQUENCE],
        "cases": {},
        "captures": [],
        "stopped_early": None,
    }


def run_session(
    bound: BoundCheckpoint,
    generator: ModuleType,
    report: Any,
    fixture: dict[str, Any],
    root: Path,
    clock: StageClock,
    session: dict[str, Any],
) -> dict[str, Any]:
    """Both cases in frozen order, O0, P0, P1, O1 each; no retry and no reordering."""
    cases = {case["id"]: case for case in fixture["cases"]}
    for case_id in CASE_ORDER:
        case = cases[case_id]
        settings = case["settings"]
        frozen = (settings["temperature"], settings["cfg_scale"], settings["remasking"])
        if frozen != (0.0, 0.0, "low_confidence"):
            raise v1.EvidenceError("unsupported frozen sampler settings")
        rendered = bound.tokenizer.render(
            system_prompt=case["system_prompt"], user_text=case["user_text"]
        )
        session["cases"][case_id] = {
            "settings": dict(settings),
            "rendered_prefix": dataclasses.asdict(rendered),
        }
        for suffix, path, repetition in PATH_SEQUENCE:
            label = f"{case_id}-{suffix}"
            try:
                admitted = clock.admit_forward()
            except AdmissionClosed as exc:
                session["stopped_early"] = f"{label} not started: {exc}"
                clock.mark("admission_closed", label=label)
                return session
            request = TextRequest(
                request_id=label,
                prompt_ids=rendered.prompt_ids,
                tokenizer_digest=bound.tokenizer.tokenizer_digest,
                **{
                    k: settings[k]
                    for k in (
                        "seed",
                        "block_size",
                        "steps_per_block",
                        "max_new_tokens",
                        "max_model_calls",
                    )
                },
            )
            clock.mark("path_start", label=label, admitted_s=admitted)
            capture = run_first_step_path(
                bound,
                generator,
                report,
                request,
                path,
                root,
                label,
                case_id=case_id,
                repetition=repetition,
                captures=session["captures"],
                admission=clock.admit_forward,
            )
            clock.mark("path_end", label=label, stop=capture["stop"])
    return session


class Termination:
    """SIGTERM/SIGINT raise one TerminationRequested, deferred while finalizing."""

    def __init__(self) -> None:
        self.requested: str | None = None
        self.finalizing = False
        self._previous: dict[int, Any] = {}

    def install(self) -> None:
        for signum in (signal.SIGTERM, signal.SIGINT):
            self._previous[signum] = signal.signal(signum, self._handle)

    def restore(self) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        first = self.requested is None
        if first:
            self.requested = signal.Signals(signum).name
        if first and not self.finalizing:
            raise TerminationRequested(self.requested)


def code_hashes() -> dict[str, str]:
    """SHA256 of the executing v2 observer/driver, the scorer and the v1 evaluator."""
    return {
        "v2_observer_sha256": sha256(Path(__file__).resolve().read_bytes()),
        "v2_scorer_sha256": sha256(Path(scorer.__file__).resolve().read_bytes()),
        "v1_evaluator_sha256": sha256(Path(v1.__file__).resolve().read_bytes()),
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-root",
        "checkpoint-root",
        "output-dir",
        "acceptance-file",
        "asset-manifest",
        "source-manifest",
        "run-context",
    ):
        result.add_argument("--" + name, required=True, type=Path)
    result.add_argument("--device", required=True)
    result.add_argument("--dtype", required=True, choices=("bfloat16",))
    result.add_argument(
        "--deadline-origin-epoch-s",
        required=True,
        type=float,
        help="Job-start epoch seconds captured on the job script's first line",
    )
    return result


def read_context(path: Path) -> tuple[bytes, dict[str, Any]]:
    context_path = safe_path(path.parent, path.name)
    if not context_path.is_file() or context_path.stat().st_size > 8 * 1024 * 1024:
        raise v1.EvidenceError("private run context must be a bounded regular file")
    with context_path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise v1.EvidenceError("private run context exceeds 8 MiB")
    try:
        return raw, json_object(raw)
    except CheckpointError as exc:  # unparseable staging, never an observed mismatch
        raise v1.EvidenceError("private run context is not a well-formed JSON object") from exc


FILE_SET_MISMATCH = "checkpoint file set mismatch: "


@dataclasses.dataclass(frozen=True)
class Absence:
    """Staging that is not there, and the verify_manifest refusals it alone explains.

    New in revision 5. verify_manifest stops at its first refusal, so absent staging
    explains a refusal only when the refusal is about that staging itself.
    """

    reason: str
    refusals: frozenset[str]
    file_set: bool = False  # a checkpoint file set lacks only absent files, holds no other

    def explains(self, refusal: CheckpointError) -> bool:
        message = str(refusal)
        if message.startswith(FILE_SET_MISMATCH):
            return self.file_set
        return message in self.refusals


class StagingRefused(CheckpointError):
    """verify_manifest's refusal of an input observed to differ, beside absent staging.

    New in revision 5. The refusal stands as an observed failure, so FAIL. ``missing``
    says which staging is also absent; the driver records it as a separate failure
    reason, so the result also shows the staging incomplete.
    """

    def __init__(self, refusal: CheckpointError, missing: str) -> None:
        super().__init__(str(refusal))
        self.missing = missing


def listed_files(raw: bytes, kind: str) -> dict[str, Any] | None:
    """A manifest's entries by path under the artifact root, or None if unlisted."""
    files = json_object(raw).get("files")
    if kind == "checkpoint" and isinstance(files, list):
        return {
            item["path"].removeprefix("nvidia/"): item
            for item in files
            if isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and item["path"].startswith("nvidia/")
        }
    if kind == "source" and isinstance(files, dict):
        return dict(files)
    return None


def unstaged(root: Path, manifest: Path, kind: str, expected_sha256: str) -> Absence | None:
    """What staging is missing, or None when nothing is.

    Missing means an artifact root that is not a directory, a manifest that is not a
    regular file, or a file the trusted manifest lists that the staging lacks. A
    different manifest, or an entry verify_manifest refuses, is not missing.
    """
    try:
        if not safe_path(root).is_dir():
            return Absence(
                "artifact root is not a directory",
                frozenset({"artifact root must be a directory"}),
            )
        path = safe_path(manifest.parent, manifest.name)
        if not path.is_file():
            return Absence(
                "manifest is not a regular file",
                frozenset({"manifest must be a bounded regular file"}),
            )
        raw = path.read_bytes()
        if sha256(raw) != expected_sha256:
            return None
        entries = listed_files(raw, kind)
        if entries is None:
            return None
        absent = sorted(name for name in entries if not os.path.lexists(safe_path(root, name)))
        if not absent:
            return None
        # Reached in manifest order, an absent file is refused as missing or invalid;
        # a non-integer byte count would be refused even if the file were staged.
        refusals = frozenset(
            f"missing or invalid artifact: {name}"
            for name in absent
            if isinstance(entries[name], dict) and type(entries[name].get("bytes")) is int
        )
        file_set = False
        if kind == "checkpoint":
            present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            file_set = present <= set(entries) and set(entries) - present == set(absent)
    except (CheckpointError, OSError):
        return None
    return Absence(f"{len(absent)} listed files absent, first {absent[0]}", refusals, file_set)


def verify_staged(root: Path, manifest: Path, *, kind: str, **options: Any) -> VerifiedFiles:
    """verify_manifest, with refusals that absent staging explains as missing evidence.

    New in revision 4; refusals classified by their cause in revision 5. When
    verify_manifest refuses, the staging is examined again (see ``unstaged``). A
    refusal that absent staging alone explains (no artifact root, no manifest, a
    listed file absent where verification reached it, or a checkpoint file set that
    lacks listed files and holds nothing else) is an EvidenceError, so UNRESOLVED; a
    file verification never reached is unjudged. Any other refusal is an observed
    failure, so FAIL: a different manifest, identity, unlisted file or file hash. If
    staging is also absent then, StagingRefused carries it beside the failure.
    """
    try:
        return verify_manifest(root, manifest, kind=kind, **options)
    except CheckpointError as exc:
        absence = unstaged(root, manifest, kind, options["expected_sha256"])
        if absence is None:
            raise
        missing = f"{kind} staging unavailable: {absence.reason}"
        if absence.explains(exc):
            raise v1.EvidenceError(missing) from exc
        raise StagingRefused(exc, missing) from exc


def verify_session_end(
    bound: BoundCheckpoint,
    clock: StageClock,
    result: dict[str, Any],
    termination: Termination | None,
) -> None:
    """Full loaded-state verification after the session, within its deadline.

    The record says 'interrupted before completion' until the check returns, so a
    signal or crash mid-check never leaves an earlier state standing.
    """
    record = result["session_boundary_verification"]
    if termination is not None and termination.requested:
        record["post"] = f"skipped: termination requested ({termination.requested})"
        return
    start = clock.mark("post_session_full_verification_start")
    if start > SCHEDULE["final_verification_start_by_s"]:
        record["post"] = f"skipped: {start:.3f}s is past the final-verification start deadline"
        return
    record["post"] = {"result": "interrupted before completion", "start_s": start}
    interruption: BaseException | None = None
    try:
        bound.verify_binding(full=True)
        outcome = "verified"
    except BaseException as exc:
        outcome = check_outcome(exc)
        if not isinstance(exc, Exception):
            interruption = exc
    if interruption is not None:
        record["post"]["result"] = outcome
        raise interruption
    end = clock.mark("post_session_full_verification_end", result=outcome)
    record["post"] = {"result": outcome, "start_s": start, "end_s": end}


def artifact_records(root: Path) -> list[dict[str, Any]]:
    """Size and SHA256 of every evidence file the driver writes, sorted by name.

    New in revision 4: each file is fsynced as it is hashed, so the receipt written
    later never names evidence a crash could still lose. A failed sync raises, and
    the finalization marker stays.
    """
    records = []
    for path in sorted(root.iterdir()):
        if path.name.endswith(EVIDENCE_SUFFIXES):
            with safe_path(root, path.name).open("rb") as stream:
                raw = stream.read()
                os.fsync(stream.fileno())
            records.append(
                {"relative_path": path.name, "size_bytes": len(raw), "sha256": sha256(raw)}
            )
    return records


WITHDRAWAL = scorer.RECEIPT + ".withdrawal"


def write_durable(root: Path, name: str, value: Any) -> bytes:
    """Write JSON to a new file, never over an existing one, and fsync it."""
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with safe_path(root, name).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return raw


def sync_directory(root: Path) -> None:
    """fsync the directory, so the entries created, replaced or removed in it persist."""
    descriptor = os.open(safe_path(root), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def finalize(
    result: dict[str, Any],
    root: Path,
    clock: StageClock,
    termination: Termination | None,
    admission: bytes | None = None,
) -> dict[str, Any]:
    """Hash and score, write result.json and its manifest once, then the receipt.

    The completion cutoff is the confirming check. An in-progress marker is made
    durable first. result.json and the manifest are then written and fsynced, and the
    receipt records the clock read after that (``evidence_written_s``) and the signal
    state at that point. Once the receipt itself is fsynced, the check reads the
    clock and the signal state again (:func:`confirm_receipt`). The receipt shows
    completion only if both reads were within ``finalize_by_s`` with no signal;
    otherwise it is withdrawn by an atomic replacement. The marker is removed only
    after that. A kill or error at any point before the removal is durable leaves
    the marker, and the scorer then gives no pass, as it does for an absent, late,
    signalled or withdrawn receipt; a verified FAIL stands. ``admission`` is the run
    context the driver read; the independent re-score must be given the admission
    record named by the launch packet instead.
    """
    if termination is not None:
        termination.finalizing = True
        result["termination"] = termination.requested
    limit = SCHEDULE["finalize_by_s"]
    start = clock.mark("finalize_start")
    if start > limit:
        result["failure_reasons"].append(f"finalize deadline exceeded at {start:.3f}s")
    clock.journal = None  # hashed below; it must not change afterwards
    write_durable(root, scorer.FINALIZING, {"finalize_start_s": start})
    sync_directory(root)
    result["artifacts"].extend(artifact_records(root))
    try:
        score = scorer.score(result, root, admission=admission)
    except Exception as exc:
        score = scorer.unscored(f"scorer error: {type(exc).__name__}: {exc}")
    scored = clock.elapsed()
    late: list[str] = []
    if scored > limit >= start:
        late.append(f"finalization scored at {scored:.3f}s, past finalize_by_s {limit}s")
    if termination is not None and termination.requested and not result["termination"]:
        result["termination"] = termination.requested
        late.append(f"termination during finalization: {termination.requested}")
    result["failure_reasons"].extend(late)
    scorer.downgrade(score, late)
    result["finalization"] = {"start_s": start, "scored_s": scored, "finalize_by_s": limit}
    result["screen_score"] = score
    if score["status"] == scorer.FAIL or result.get("driver_failure"):
        result["status"] = "fail"
    else:
        result["status"] = {
            scorer.PASS_PENDING: "pending-independent-review",
            scorer.SYNTHETIC: "synthetic-qualification-only",
        }.get(score["status"], "unresolved")
    result["failure_reasons"].append(scorer.DRIVER_PENDING_NOTE)
    raw = write_durable(root, "result.json", result)
    manifest = write_durable(
        root,
        scorer.MANIFEST,
        {
            "schema_version": 1,
            "files": [
                *result["artifacts"],
                {"relative_path": "result.json", "size_bytes": len(raw), "sha256": sha256(raw)},
            ],
        },
    )
    sync_directory(root)
    # Read after the evidence is durable; the receipt's own durability is confirmed below.
    written = clock.elapsed()
    requested = termination.requested if termination is not None else None
    receipt = {
        "schema_version": 2,
        "result_sha256": sha256(raw),
        "manifest_sha256": sha256(manifest),
        "finalize_start_s": start,
        "scored_s": scored,
        "evidence_written_s": written,
        "finalize_by_s": limit,
        "termination": requested,
        "complete_within_deadline": written <= limit and requested is None,
        "withdrawn": None,
    }
    write_durable(root, scorer.RECEIPT, receipt)
    sync_directory(root)
    receipt = confirm_receipt(root, receipt, clock, termination)
    os.unlink(safe_path(root, scorer.FINALIZING))
    sync_directory(root)
    return receipt


def confirm_receipt(
    root: Path,
    receipt: dict[str, Any],
    clock: StageClock,
    termination: Termination | None,
) -> dict[str, Any]:
    """The check after the receipt is durable, which is the completion cutoff.

    The clock is read first, then the signal state. A receipt that shows completion
    stands only if the clock read is within finalize_by_s and no signal is recorded;
    otherwise a withdrawn copy, fsynced, replaces it atomically. A signal recorded
    after this check does not withdraw it: the evidence was already durable.
    """
    checked = clock.elapsed()
    signalled = termination.requested if termination is not None else None
    limit = receipt["finalize_by_s"]
    reasons = []
    if checked > limit:
        reasons.append(
            f"checked at {checked:.3f}s after the receipt was written, past finalize_by_s {limit}s"
        )
    if signalled is not None:
        reasons.append(
            f"termination {signalled} recorded by the check after the receipt was written"
        )
    if not receipt["complete_within_deadline"] or not reasons:
        return receipt
    withdrawn = {
        **receipt,
        "termination": signalled,
        "complete_within_deadline": False,
        "withdrawn": "; ".join(reasons),
    }
    write_durable(root, WITHDRAWAL, withdrawn)
    os.replace(safe_path(root, WITHDRAWAL), safe_path(root, scorer.RECEIPT))
    sync_directory(root)
    return withdrawn


def execute(args: argparse.Namespace, termination: Termination | None = None) -> dict[str, Any]:
    clock = StageClock(args.deadline_origin_epoch_s)
    session = new_session()
    result: dict[str, Any] = {
        "schema_version": 1,
        "protocol": dict(PROTOCOL),
        "evidence_level": "proposed",
        "complete": False,
        "status": "incomplete",
        "failure_reasons": [],
        "driver_failure": None,
        "identities": {},
        "runtime": {},
        "schedule": dict(SCHEDULE),
        "stage_times": clock.marks,
        "session": session,
        "session_boundary_verification": {"pre": "unobserved", "post": "unobserved"},
        "termination": None,
        "artifacts": [],
        "run_context": None,
        "allocation_observation": None,
        "independent_acceptance": "pending Evaluation; this driver cannot self-award acceptance",
    }
    admission: bytes | None = None
    root = safe_path(args.output_dir)
    for input_path in (
        args.source_root,
        args.checkpoint_root,
        args.acceptance_file,
        args.asset_manifest,
        args.source_manifest,
        args.run_context,
    ):
        safe_path(input_path)
        if root.is_relative_to(input_path.absolute()) or input_path.absolute().is_relative_to(root):
            raise CheckpointError("output/input overlap")
    root.mkdir(parents=True, exist_ok=True)
    prior = ("result.json", scorer.MANIFEST, scorer.RECEIPT, scorer.FINALIZING, WITHDRAWAL)
    if any(os.path.lexists(root / name) for name in prior):
        raise v1.EvidenceError("output already contains a result; no overwrite/retry")
    if any(p.name.endswith(EVIDENCE_SUFFIXES) for p in root.iterdir()):
        raise v1.EvidenceError(
            "output contains partial prior evidence; use a newly admitted output directory"
        )
    clock.journal = safe_path(root, "session-journal.jsonl")
    clock.mark("admitted", origin_offset_s=clock.offset_s)
    # finally: a signal delivered while the except clause runs still finalizes.
    try:
        admission = run_admitted(args, result, clock, session, root, termination)
    finally:
        finalize(result, root, clock, termination, admission)
    return result


def run_admitted(
    args: argparse.Namespace,
    result: dict[str, Any],
    clock: StageClock,
    session: dict[str, Any],
    root: Path,
    termination: Termination | None,
) -> bytes | None:
    """Everything after admission; returns the run context bytes once read.

    Every exception is recorded in the result rather than raised, so finalization
    always follows; a CheckpointError is an observed identity/structure failure.
    """
    admission: bytes | None = None
    try:
        hashes = code_hashes()
        result["identities"].update(hashes)
        if hashes["v1_evaluator_sha256"] != V1_EVALUATOR_SHA256:
            raise v1.EvidenceError("v1 evaluator bytes differ from the frozen revision")
        fixture_raw = safe_path(args.acceptance_file.parent, args.acceptance_file.name).read_bytes()
        if sha256(fixture_raw) != v1.ACCEPTANCE_SHA256:
            raise CheckpointError("frozen acceptance bytes differ")
        fixture = json_object(fixture_raw)
        result["identities"].update(
            {
                "acceptance_sha256": v1.ACCEPTANCE_SHA256,
                "prism_commit": v1._git("rev-parse", "HEAD"),
                "prism_tree": v1._git("rev-parse", "HEAD^{tree}"),
                "prism_tree_clean": not bool(v1._git("status", "--porcelain")),
                "oracle_revision": SOURCE_REVISION,
            }
        )
        if not result["identities"]["prism_tree_clean"]:
            raise v1.EvidenceError("screen requires the exact clean reviewed PRISM revision")
        context_raw, context = read_context(args.run_context)
        admission = context_raw
        result["run_context"] = {
            "sha256": sha256(context_raw),
            "source": str(args.run_context),
            "values": context,
        }
        missing = [k for k in REQUIRED_CONTEXT if not context.get(k)]
        if missing:
            raise v1.EvidenceError(f"private run context missing: {missing}")
        result["identities"].update(
            {
                k: context[k]
                for k in (
                    "acceptance_document_revision",
                    "oracle_instrumentation_diff_and_review",
                    "protocol_document_revision",
                    "protocol_body_sha256",
                    "operational_addendum_revision",
                    "operational_addendum_sha256",
                )
            }
        )
        for key in ("v2_observer_sha256", "v2_scorer_sha256"):
            if context[key] != hashes[key]:
                raise v1.EvidenceError(f"executing {key} differs from the reviewed value")
        for key in ("prism_commit", "prism_tree"):
            if context[key] != result["identities"][key]:
                raise v1.EvidenceError(f"executing {key} differs from the reviewed value")
        if (
            not isinstance(context["modules_in_order"], list)
            or not all(isinstance(item, str) and item for item in context["modules_in_order"])
            or not isinstance(context["execution_allocation"], dict)
        ):
            raise v1.EvidenceError("invalid ordered module/allocation context")
        observed_job = os.environ.get("PBS_JOBID")
        observed_modules = os.environ.get("LOADEDMODULES", "").split(":")
        result["allocation_observation"] = {
            "job_id": observed_job,
            "source": "PBS_JOBID environment",
            "modules_in_order": observed_modules if observed_modules != [""] else None,
            "module_source": "LOADEDMODULES environment",
            "authority": "observations corroborate private context; they do not authorize execution",
        }
        if not observed_job or observed_modules == [""]:
            raise v1.EvidenceError("observed PBS allocation/module evidence unavailable")
        if (
            observed_job != context["authorized_job_id"]
            or observed_modules != context["modules_in_order"]
        ):
            raise CheckpointError(
                "observed allocation/modules differ from admitted private context"
            )
        device = torch.device(args.device)
        if device.type != "xpu" or device.index is None:
            raise UnsupportedRuntimeError("frozen Aurora screen requires explicit indexed xpu:N")
        result["runtime"] = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": {
                p: metadata.version(p) for p in ("torch", "transformers", "safetensors", "numpy")
            },
            "device_type": device.type,
            "device_index": device.index,
            "dtype": args.dtype,
            "modules_in_order": context["modules_in_order"],
            "authorized_job_id": context["authorized_job_id"],
            "execution_allocation": context["execution_allocation"],
            "deterministic_settings": {
                "algorithms_enabled": torch.are_deterministic_algorithms_enabled()
            },
            "torch_num_threads": torch.get_num_threads(),
            "deadline_origin_epoch_s": clock.origin_epoch_s,
        }
        source = verify_staged(
            args.source_root,
            Path(context["imported_source_manifest"]),
            expected_sha256=context["imported_source_manifest_sha256"],
            kind="source",
        )
        result["identities"]["oracle_six_file_manifest"] = SOURCE_HASHES
        require_import_runtime(device)
        if set(global_module_hooks()) != set(_GLOBAL_HOOK_REGISTRIES):
            # Refused before the checkpoint loads: an unrecordable registry could only
            # leave the screen UNRESOLVED after the allocation was spent.
            raise UnsupportedRuntimeError("torch lacks a module hook registry the screen records")
        backend = getattr(torch, device.type)
        if not backend.is_available() or device.index >= backend.device_count():
            raise UnsupportedRuntimeError("selected indexed device unavailable; no fallback")
        result["runtime"]["device_identity"] = str(backend.get_device_properties(device))
        files = verify_staged(
            args.checkpoint_root,
            args.asset_manifest,
            expected_sha256=fixture["checkpoint"]["operator_asset_manifest_sha256"],
            kind="checkpoint",
            variant_prefix="nvidia/",
        )
        result["identities"]["checkpoint_asset_manifest_sha256"] = files.manifest_sha256
        artifacts = {k: files.read(k) for k in TOKENIZER_ARTIFACT_NAMES if k in files.files}
        report = preflight_u2(
            args.source_root,
            args.checkpoint_root,
            U2PreflightRequirements(
                tokenizer_digest(artifacts),
                "llada2_moe",
                dtype=args.dtype,
                artifact_hashes={k: v["sha256"] for k, v in files.files.items()},
            ),
            source_manifest=args.source_manifest,
        )
        clock.mark("load_start")
        bound, generator = load_checkpoint(
            files, source, device=device, dtype=torch.bfloat16, preflight=report
        )
        clock.mark("load_end")
        result["runtime"]["attention_backend"] = attention_backend(bound)
        result["identities"].update(
            {
                "loaded_model_binding_provenance": bound.provenance,
                "strict_load_key_shape_dtype_report": bound.provenance["strict_load"],
                "checkpoint_repository": files.identity["repository"],
                "checkpoint_revision": files.identity["revision"],
                "checkpoint_variant": files.identity["variant"],
                "checkpoint_shard_sha256s": {
                    k: v["sha256"] for k, v in files.files.items() if k.endswith(".safetensors")
                },
                "checkpoint_index_sha256": files.files["model.safetensors.index.json"]["sha256"],
                "checkpoint_config_sha256": files.files["config.json"]["sha256"],
                "checkpoint_bundled_code_sha256s": {
                    k: v["sha256"] for k, v in files.files.items() if k.endswith(".py")
                },
                "tokenizer_binding_provenance": dict(bound.tokenizer.construction_provenance),
                "tokenizer_digest": bound.tokenizer.tokenizer_digest,
                "tokenizer_artifact_sha256s": dict(bound.tokenizer.artifact_hashes),
                "special_token_ids": dict(bound.tokenizer.special_token_ids),
                "renderer_revision": bound.tokenizer.renderer_revision,
            }
        )
        start = clock.mark("pre_session_full_verification_start")
        bound.verify_binding(full=True)
        end = clock.mark("pre_session_full_verification_end")
        result["session_boundary_verification"]["pre"] = {
            "result": "verified",
            "start_s": start,
            "end_s": end,
        }
        if end > SCHEDULE["setup_complete_by_s"]:
            raise v1.EvidenceError(f"setup deadline exceeded at {end:.3f}s; no forward admitted")
        result["evidence_level"] = "measured"
        try:
            run_session(bound, generator, report, fixture, root, clock, session)
        finally:
            verify_session_end(bound, clock, result, termination)
        result["identities"]["tokenizer_mutation_check"] = (
            "BoundCheckpoint.verify_binding (includes the tokenizer binding): full at both "
            "session boundaries, binding-level before and after every forward"
        )
        result["identities"]["oracle_imported_code_manifest"] = imported_code(source)
        result["runtime"]["seed_and_rng_state_hashes"] = [
            {"label": c["label"], **c["rng"]} for c in session["captures"]
        ]
        captures = session["captures"]
        result["complete"] = len(captures) == len(CASE_ORDER) * len(PATH_SEQUENCE) and all(
            c["probe_complete"] for c in captures
        )
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        result["failure_reasons"].append(reason)
        if isinstance(exc, CheckpointError):
            result["driver_failure"] = reason
        if isinstance(exc, StagingRefused):  # the absent staging, beside the failure
            result["failure_reasons"].append(exc.missing)
    return admission


def main(argv: list[str] | None = None) -> int:
    """Exit 1 FAIL-screen, 3 candidate pending independent review, 2 otherwise; never 0.

    A candidate also needs the confirmed finalization receipt. An error after
    finalization, in the receipt check or the summary, exits 2, never 1.
    """
    args = parser().parse_args(argv)
    termination = Termination()
    termination.install()
    try:
        result = execute(args, termination)
    except BaseException as exc:
        print(f"U2 v2 screen refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        termination.restore()
    try:
        status = result["screen_score"]["status"]
        root = safe_path(args.output_dir)
        receipt_integrity, completion = scorer.check_receipt(root, result)
        summary = {
            "status": result["status"],
            "screen_status": status,
            "failure_reasons": result["failure_reasons"],
            "finalization": receipt_integrity + completion or "complete within the deadline",
        }
        print(json.dumps(summary))
    except Exception as exc:
        print(f"U2 v2 screen report error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if status == scorer.PASS_PENDING and (receipt_integrity or completion):
        return 2
    return {scorer.FAIL: 1, scorer.PASS_PENDING: 3}.get(status, 2)


if __name__ == "__main__":
    raise SystemExit(main())
