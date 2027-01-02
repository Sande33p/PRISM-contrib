"""Opt-in low-rank adapters (LoRA) on the frozen ``u2_native`` backbone.

This is for a separate experiment, not the matched arms: the U2 production runs keep the
backbone frozen and train only the modality projectors. With an adapter attached, language-only
rows (Tulu 3, ``text_lm``) have trainable tensors on their path.

Why not the OLMo runs' LoRA (``src/utils/lora_utils.py``, torchtune ``LoRALinear``): the v1 U2
forward (``u2_native``) applies every attention and MLP projection as ``F.linear(hidden,
module.weight, module.bias)`` in ``_linear``. It never calls the modules, its plan holds them
from load time, and ``U2NativeForward.verify_frozen`` checks that the bound model's parameters,
their flags, tensor bindings and bytes never change. A module swap or an unfrozen base weight
would not reach that forward or would be refused by the v1 binding, so neither is done here.

``U2BackboneLoRA`` keeps the adapter tensors outside the bound model. Inside
:meth:`U2BackboneLoRA.applied` a torch function mode adds ``scale * B(A(x))`` to exactly the
``F.linear`` calls whose weight is an adapted base weight (matched by identity). Every other
call, and the v1 code itself, runs unchanged, and nothing is active outside that block. The
``u2_native`` backend enters it only around its own forwards (``U2Backend.training_terms``,
``generate`` and ``encode_context``) and only while an adapter is attached
(``U2Backend.attach_backbone_lora``); a backend without one never enters it. Entering the block
again inside itself (same thread) is refused, as it would add the correction twice.

Because the adapters act only through ``F.linear`` calls that the mode sees with the adapted
Parameter itself, a torch build whose mode misses those calls, or a rebinding of a base weight,
would drop them without an error: no change of the output, no gradient, ``lora_b`` stuck at zero.
So the block counts, per adapted linear, the calls it changed, and the training forward checks
the count (:meth:`U2BackboneLoRA.check_applied`): one backbone pass applies every adapted linear
once, and a forward in which one got fewer calls than passes raises
:class:`U2LoRANotAppliedError` listing it, before its loss is returned.

Targets are the LLaDA2-MoE linears that ``_linear`` applies to every token: ``query_key_value``
and ``dense`` of each attention block, and ``gate_proj``, ``up_proj`` and ``down_proj`` of the
dense MLP (the first layer) and of each MoE layer's shared expert. The routed experts of each
MoE layer (256 in U2, each seeing a small share of the tokens), the router and ``lm_head`` are
never adapted. ``lora_a`` starts Kaiming-uniform (``a = sqrt(5)``, as torchtune's
``LoRALinear``) from a seeded generator on the CPU and ``lora_b`` at zero, so a fresh adapter
leaves every output unchanged. The adapter tensors are float32 (float64 for a float64 model);
the low-rank path runs in that dtype with autocast off, as U2's projector and router do, so an
enclosing ``torch.autocast`` region does not run it in bfloat16 or float16; its result is cast to
the dtype of the base output.

Settings given as a ``U2LoRASettings`` rather than through ``options.backbone_lora`` get the
same checks and normal form (:func:`check_settings`) before any adapter tensor is allocated.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

from ..modules.projector import autocast_off

IMPLEMENTATION: Final = "u2-backbone-lora-v1"
OPTION: Final = "backbone_lora"
# The adaptable linears, by their leaf label in the LLaDA2-MoE modules, in plan order.
LORA_TARGETS: Final = ("query_key_value", "dense", "gate_proj", "up_proj", "down_proj")
OPTION_KEYS: Final = frozenset({"rank", "alpha", "dropout", "target_modules", "learning_rate"})
# The BioReason SFT convention of the OLMo LoRA design (PRISM-OMNIMODAL-1B-LORA): r 32, alpha 64.
DEFAULT_RANK: Final = 32
DEFAULT_ALPHA: Final = 64.0
# How many untouched linears an error message lists one by one (the targets are all listed).
_LISTED: Final = 6


class U2LoRANotAppliedError(RuntimeError):
    """A forward with adapters attached left adapted linears unchanged (see ``check_applied``)."""


@dataclass(frozen=True)
class U2LoRASettings:
    """Resolved ``options.backbone_lora`` settings.

    ``learning_rate`` None means the run's ``learning_rate``, as the OLMo LoRA runs take
    ``lr_llm`` (null there) or the base rate.
    """

    rank: int = DEFAULT_RANK
    alpha: float = DEFAULT_ALPHA
    dropout: float = 0.0
    targets: tuple[str, ...] = LORA_TARGETS
    learning_rate: float | None = None

    @property
    def scale(self) -> float:
        """The factor of the low-rank path, ``alpha / rank``."""
        return self.alpha / self.rank

    def record(self) -> dict[str, Any]:
        """Return the settings as plain JSON data."""
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "targets": list(self.targets),
            "learning_rate": self.learning_rate,
        }


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"options.{OPTION}.{name} must be a finite number, got {value!r}")
    return float(value)


def parse_settings(value: object) -> U2LoRASettings | None:
    """Return the settings of ``options.backbone_lora``; None (or no key) attaches no adapter.

    ``rank`` (default 32) is a positive integer and ``alpha`` (default 64) a positive number.
    ``dropout`` must be 0.0: the adapters have no dropout path (the low-rank correction is added
    as it is), so another value would record a setting the run does not apply.
    ``target_modules`` (default: all of :data:`LORA_TARGETS`) lists leaf labels of
    :data:`LORA_TARGETS`. ``learning_rate`` (default: the run's ``learning_rate``) is the rate of
    the ``backbone_lora`` optimizer group.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(
            f"options.{OPTION} must be a mapping of {sorted(OPTION_KEYS)}, got {value!r}"
        )
    unknown = sorted(str(key) for key in set(value) - OPTION_KEYS)
    if unknown:
        raise ValueError(
            f"unknown options.{OPTION} keys {unknown}; known keys: {sorted(OPTION_KEYS)}"
        )
    rank = value.get("rank", DEFAULT_RANK)
    if type(rank) is not int or rank < 1:
        raise ValueError(f"options.{OPTION}.rank must be a positive integer, got {rank!r}")
    alpha = _number(value.get("alpha", DEFAULT_ALPHA), "alpha")
    if alpha <= 0:
        raise ValueError(f"options.{OPTION}.alpha must be positive, got {alpha!r}")
    dropout = _number(value.get("dropout", 0.0), "dropout")
    if dropout != 0.0:
        raise ValueError(
            f"options.{OPTION}.dropout must be 0.0, got {dropout!r}: the U2 adapters have no "
            "dropout path (the low-rank correction is added as it is), so another value would "
            "record a setting the run does not apply"
        )
    targets = _targets(value.get("target_modules"))
    rate = value.get("learning_rate")
    if rate is not None:
        rate = _number(rate, "learning_rate")
        if rate < 0:
            raise ValueError(f"options.{OPTION}.learning_rate must be nonnegative, got {rate!r}")
    return U2LoRASettings(rank, alpha, dropout, targets, rate)


def _targets(value: object) -> tuple[str, ...]:
    if value is None:
        return LORA_TARGETS
    if (
        isinstance(value, str)
        or not isinstance(value, Sequence)
        or not value
        or not all(isinstance(item, str) for item in value)
    ):
        raise ValueError(
            f"options.{OPTION}.target_modules must be a nonempty list of leaf labels from "
            f"{list(LORA_TARGETS)} (null for all of them), got {value!r}"
        )
    if len(set(value)) != len(value):
        raise ValueError(f"options.{OPTION}.target_modules lists a label twice: {list(value)}")
    unknown = [item for item in value if item not in LORA_TARGETS]
    if unknown:
        raise ValueError(
            f"options.{OPTION}.target_modules {unknown} are not adaptable; the labels are "
            f"{list(LORA_TARGETS)} (attention, the dense MLP and the shared experts; the routed "
            "experts, the router and lm_head are never adapted)"
        )
    return tuple(label for label in LORA_TARGETS if label in value)


def check_settings(settings: object) -> U2LoRASettings:
    """Return a ``U2LoRASettings`` checked and normalized as :func:`parse_settings` gives it.

    Built directly, the dataclass checks nothing. Here it gets the checks of
    ``options.backbone_lora`` (a positive integer ``rank``, a positive ``alpha``, ``dropout``
    0.0, known targets, a nonnegative ``learning_rate``) and the same normal form (``alpha``,
    ``dropout`` and ``learning_rate`` as floats, the targets as a tuple in plan order, with
    ``targets`` None standing for all of them), so the adapters and their identity are those of
    the same settings given in the run config. Raises ``TypeError`` for anything but a
    ``U2LoRASettings`` and ``ValueError`` for settings the run config would refuse.
    """
    if type(settings) is not U2LoRASettings:
        raise TypeError(f"settings must be U2LoRASettings; got {type(settings).__name__}")
    checked = parse_settings(
        {
            "rank": settings.rank,
            "alpha": settings.alpha,
            "dropout": settings.dropout,
            "target_modules": settings.targets,
            "learning_rate": settings.learning_rate,
        }
    )
    if checked is None:  # parse_settings gives None only for None
        raise ValueError("no adapter settings")
    return checked


def select_targets(plan: Any, targets: Sequence[str]) -> list[tuple[str, nn.Linear]]:
    """Return ``(qualified label, linear)`` of the plan's adaptable linears whose leaf is a target.

    Read from the v1 plan, so every linear returned is one that ``u2_native._linear`` applies:
    the attention projections of every layer, the dense MLP of a dense layer and the shared
    expert of an MoE layer. A requested target that matches no linear is refused.
    """
    qualified = {id(module): label for label, module in plan.model.named_modules()}
    chosen: list[tuple[str, nn.Linear]] = []
    for layer in plan.layers:
        block = layer.module
        candidates = [block.attention.query_key_value, block.attention.dense]
        mlp = layer.shared if layer.moe else block.mlp
        if mlp is not None:
            candidates += [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
        for linear in candidates:
            label = qualified[id(linear)]
            if label.rsplit(".", 1)[-1] in targets:
                chosen.append((label, linear))
    matched = {label.rsplit(".", 1)[-1] for label, _ in chosen}
    missing = [target for target in targets if target not in matched]
    if missing:
        raise ValueError(f"LoRA target modules matched no linear of the U2 plan: {missing}")
    return chosen


class _LowRank(nn.Module):
    """``lora_a`` ``[rank, in]`` and ``lora_b`` ``[out, rank]`` of one adapted linear."""

    def __init__(self, lora_a: Tensor, lora_b: Tensor) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(lora_a)
        self.lora_b = nn.Parameter(lora_b)


@functools.cache
def _code_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class U2BackboneLoRA(nn.Module):
    """Low-rank adapters on the frozen U2 backbone, kept outside the bound model.

    Build it with ``U2Backend.attach_backbone_lora``. The given settings are checked and
    normalized first (:func:`check_settings`), before any tensor is allocated; ``settings`` holds
    the normalized ones. ``adapters`` holds one ``_LowRank`` per adapted linear, keyed by the
    linear's qualified label with dots as dashes; ``labels`` lists those labels in plan order.
    The tensors are created on the CPU from a generator seeded with ``seed`` and moved to the
    model's device.
    """

    def __init__(self, forward: Any, settings: U2LoRASettings, *, seed: int) -> None:
        super().__init__()
        settings = check_settings(settings)
        if type(seed) is not int or seed < 0:
            raise ValueError(f"the LoRA seed must be a nonnegative integer, got {seed!r}")
        plan = forward._plan
        selected = select_targets(plan, settings.targets)
        dtype = torch.float64 if plan.dtype == torch.float64 else torch.float32
        generator = torch.Generator().manual_seed(seed)
        self.settings = settings
        self.scale = settings.scale
        self.adapters = nn.ModuleDict()
        by_weight: dict[int, tuple[Tensor, _LowRank, str]] = {}
        for label, linear in selected:
            out_features, in_features = linear.weight.shape
            if settings.rank > min(in_features, out_features):
                raise ValueError(
                    f"LoRA rank {settings.rank} exceeds the smaller side of {label} "
                    f"({out_features} x {in_features})"
                )
            lora_a = torch.empty((settings.rank, in_features), dtype=dtype)
            nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5), generator=generator)
            pair = _LowRank(lora_a, torch.zeros((out_features, settings.rank), dtype=dtype))
            self.adapters[label.replace(".", "-")] = pair
            by_weight[id(linear.weight)] = (linear.weight, pair, label)
        self.labels = tuple(label for label, _ in selected)
        self._by_weight = by_weight
        # The threads inside ``applied`` (a function mode is per thread), and the adapted calls
        # of every block since the last ``take_calls``.
        self._applying: set[int] = set()
        self._calls = 0
        self.to(plan.device)

    def identity(self) -> str:
        """Return a digest of what a checkpoint of these adapters must match.

        It covers the implementation (this file's bytes), the rank, alpha, dropout and target
        labels, the adapted linears and the tensor dtype; the learning rate is an optimizer
        setting and is left to the run's config digest.
        """
        record = {
            "implementation": IMPLEMENTATION,
            "code": _code_digest(),
            "settings": {
                key: value
                for key, value in self.settings.record().items()
                if key != "learning_rate"
            },
            "labels": list(self.labels),
            "dtype": str(next(self.parameters()).dtype),
        }
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()

    def delta(self, pair: _LowRank, hidden: Tensor) -> Tensor:
        """Return ``scale * B(A(hidden))`` in the adapter dtype.

        Autocast is off for both projections: an enclosing ``torch.autocast`` region would
        otherwise run them in bfloat16 or float16 even after the cast of ``hidden``.
        """
        with autocast_off(hidden.device):
            low = F.linear(hidden.to(pair.lora_a.dtype), pair.lora_a)
            return F.linear(low, pair.lora_b) * self.scale

    def add_delta(
        self,
        output: Tensor,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        calls: dict[str, int] | None = None,
    ) -> Tensor:
        """Add the low-rank path to one ``F.linear`` output when its weight is adapted.

        ``calls`` (adapted label to count), when given, counts the call under its linear's label.
        """
        weight = args[1] if len(args) > 1 else kwargs.get("weight")
        entry = self._by_weight.get(id(weight))
        if entry is None or entry[0] is not weight:
            return output
        _, pair, label = entry
        hidden = args[0] if args else kwargs["input"]
        adapted = output + self.delta(pair, hidden).to(output.dtype)
        if calls is not None:
            calls[label] += 1
        return adapted

    @contextmanager
    def applied(self) -> Iterator[dict[str, int]]:
        """Add the adapters to the adapted ``F.linear`` calls made in this block (this thread).

        The block gets a mapping from each adapted label to the calls changed so far in it, for
        :meth:`check_applied`. Entering the block again inside itself in the same thread raises
        ``RuntimeError``: a second mode would add the correction a second time. (Function modes
        are per thread, so another thread's block is independent of this one.)
        """
        thread = threading.get_ident()
        if thread in self._applying:
            raise RuntimeError(
                "the backbone adapters are already applied in this thread; applying them again "
                "inside that block would add their correction twice"
            )
        calls = dict.fromkeys(self.labels, 0)
        self._applying.add(thread)
        try:
            with _LoRAMode(self, calls):
                yield calls
        finally:
            self._applying.discard(thread)
            self._calls += sum(calls.values())

    def check_applied(self, calls: Mapping[str, int], passes: int) -> None:
        """Refuse a forward of ``passes`` backbone passes that left an adapted linear unchanged.

        ``calls`` is the mapping :meth:`applied` gave the forward's block. One backbone pass
        applies every adapted linear once, so each needs at least ``passes`` changed calls.
        Otherwise :class:`U2LoRANotAppliedError` lists the targets and the linears that got
        fewer (all of them when nothing was changed).
        """
        if type(passes) is not int or passes < 0:
            raise ValueError(f"passes must be a nonnegative integer, got {passes!r}")
        short = [
            (label, calls.get(label, 0)) for label in self.labels if calls.get(label, 0) < passes
        ]
        if not short:
            return
        per_target: dict[str, int] = {}
        for label, _ in short:
            leaf = label.rsplit(".", 1)[-1]
            per_target[leaf] = per_target.get(leaf, 0) + 1
        targets = ", ".join(f"{leaf} ({count} of them)" for leaf, count in per_target.items())
        listed = ", ".join(f"{label} {count}/{passes}" for label, count in short[:_LISTED])
        if len(short) > _LISTED:
            listed += f" and {len(short) - _LISTED} more"
        raise U2LoRANotAppliedError(
            f"the backbone adapters were not applied: {len(short)} of {len(self.labels)} adapted "
            f"linears got fewer changed calls than the forward's {passes} backbone pass(es) "
            f"({sum(calls.values())} changed calls in all). Untouched targets: {targets}; "
            f"calls/passes: {listed}. The adapters act only on F.linear calls that the function "
            "mode sees with the adapted Parameter itself, so this torch build or a rebinding of "
            "the U2 weights bypasses them, and they would get no gradient (lora_b stays zero). "
            "The forward stops before its loss is returned."
        )

    def take_calls(self) -> int:
        """Return the adapted calls changed in every block since the last call, and restart."""
        calls, self._calls = self._calls, 0
        return calls

    def b_norm(self) -> float:
        """Return the total L2 norm of the ``lora_b`` tensors: 0.0 until an update moves them."""
        with torch.no_grad():
            norms = [
                torch.linalg.vector_norm(pair.lora_b) for _, pair, _ in self._by_weight.values()
            ]
            return float(torch.linalg.vector_norm(torch.stack(norms)))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse direct calls: the adapters act through :meth:`applied`."""
        raise RuntimeError("U2BackboneLoRA is not callable; the backend applies it in its forwards")


class _LoRAMode(TorchFunctionMode):
    """Pass every torch call through; add the adapters to ``F.linear`` of adapted weights.

    Each changed call is counted in ``calls`` under its linear's label. While this method runs,
    the mode is off, so the calls it makes are not intercepted again.
    """

    def __init__(self, lora: U2BackboneLoRA, calls: dict[str, int]) -> None:
        super().__init__()
        self._lora = lora
        self._calls = calls

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        if func is F.linear:
            return self._lora.add_delta(output, args, kwargs, self._calls)
        return output


__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_RANK",
    "IMPLEMENTATION",
    "LORA_TARGETS",
    "OPTION",
    "OPTION_KEYS",
    "U2BackboneLoRA",
    "U2LoRANotAppliedError",
    "U2LoRASettings",
    "check_settings",
    "parse_settings",
    "select_targets",
]
