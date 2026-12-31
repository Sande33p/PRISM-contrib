"""Exact global objective reduction across tasks, microbatches and ranks.

Policy ``prism_global_weighted_objective_v1`` optimizes, for one optimizer
window (all microbatches of one step on all ranks),

    L = sum_j a_j * global_sum(N_j) / global_sum(C_j)

over the components ``j`` with a positive global count and a positive weight.
``N_j`` is the unweighted sum of one component's per-target losses in one
microbatch and ``C_j`` its detached count (targets or effective weight). The
weight ``a_j`` (``decoder_loss_weights``, default 1.0) is applied here exactly
once; sampling probabilities never enter it. With a data-parallel gradient mean
over ``W`` ranks, every local numerator is multiplied by ``a_j * W /
global_sum(C_j)`` exactly once, so the averaged gradient is the gradient of
``L`` for one concatenated batch. Nothing is divided by the accumulation count,
denominators are never pooled across components, and packed, split and
unsplit microbatches give the same update.

Every rank takes part in the single sum all-reduce, including ranks with an
empty window. A component with zero global count or zero weight gets scale
zero but stays connected to the graph, so locally absent heads still take part
in gradient synchronization. ``clear_inactive_grads`` then unsets the gradients
of globally inactive parameters, so weight decay and optimizer state do not
change for them. When no component is active, ``step_if_active`` skips the
optimizer, its weight decay and the scheduler together.

For large models use the two-pass form: ``window_scales`` all-reduces the
window's counts before the first backward, then each microbatch back-propagates
``microbatch_loss``. ``reduce_objective`` is the one-pass form for windows whose
graphs fit in memory, and ``reduce_objective_ranks`` simulates ``W`` ranks in
one process as an offline oracle. This is not the U2 v1 reference reduction
(``src.objectives.masked_categorical.REFERENCE_POLICY``), which stays separate.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import torch
from torch import Tensor

POLICY = "prism_global_weighted_objective_v1"
DEFAULT_COMPONENT_WEIGHT = 1.0
COUNT_DTYPES = (torch.float32, torch.float64)

AllReduce = Callable[[Tensor], Tensor | None]


class ObjectiveReductionError(ValueError):
    """Malformed objective terms, weights or reduction inputs."""


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ObjectiveReductionError(f"{name} must be a finite nonnegative real number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ObjectiveReductionError(f"{name} must be a finite nonnegative real number")
    return result


def _scalar_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise ObjectiveReductionError(f"{name} must be a floating-point tensor")
    if value.layout != torch.strided or value.device.type == "meta":
        raise ObjectiveReductionError(f"{name} must be a concrete dense tensor")
    if value.ndim != 0:
        raise ObjectiveReductionError(f"{name} must be a scalar tensor")
    if not bool(torch.isfinite(value)):
        raise ObjectiveReductionError(f"{name} must be finite")
    return value


def _sequence(value: object, name: str) -> tuple:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ObjectiveReductionError(f"{name} must be a sequence")
    return tuple(value)


def _world_size(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ObjectiveReductionError("world_size must be a positive integer")
    return value


@dataclass(frozen=True)
class ComponentTerm:
    """One component's loss numerator and detached count in one microbatch.

    ``numerator`` is the unweighted sum of the component's per-target losses and
    stays connected to the graph; ``count`` is the detached number of targets or
    their effective weight. Both are FP32 or FP64 scalars of one dtype and
    device (half-precision counts would round token counts). A zero count
    requires a zero numerator. Tensor contents stay mutable, so every reduction
    revalidates its terms.
    """

    component: str
    numerator: Tensor
    count: Tensor

    def __post_init__(self) -> None:
        if type(self.component) is not str or not self.component:
            raise ObjectiveReductionError("component must be a nonempty string")
        _scalar_tensor(self.numerator, "numerator")
        _scalar_tensor(self.count, "count")
        if self.count.requires_grad:
            raise ObjectiveReductionError("count must be detached")
        if self.numerator.device != self.count.device:
            raise ObjectiveReductionError("numerator and count must use the same device")
        if self.numerator.dtype != self.count.dtype or self.count.dtype not in COUNT_DTYPES:
            raise ObjectiveReductionError("numerator and count must share an FP32 or FP64 dtype")
        if bool(self.numerator < 0) or bool(self.count < 0):
            raise ObjectiveReductionError("numerator and count must be nonnegative")
        if bool(self.count == 0) and bool(self.numerator != 0):
            raise ObjectiveReductionError("a zero count requires a zero numerator")


@dataclass(frozen=True)
class WindowScales:
    """Per-component backward scales for one window, computed from counts only.

    ``scales[j]`` is ``a_j * world_size / global_counts[j]`` for active
    components and 0.0 otherwise. Every rank of a window holds the same values.
    """

    policy: str
    components: tuple[str, ...]
    weights: Mapping[str, float]
    world_size: int
    global_counts: Mapping[str, float]
    scales: Mapping[str, float]
    active: tuple[str, ...]
    should_step: bool


@dataclass(frozen=True)
class ObjectiveReduction:
    """One rank's reduced window: shared scales, its local loss and the objective.

    ``loss`` is this rank's local backward loss; the mean of all ranks' losses
    has the value ``objective`` and the gradient of the concatenated update.
    ``global_numerators`` are the detached all-reduced numerator sums.
    """

    policy: str
    components: tuple[str, ...]
    weights: Mapping[str, float]
    world_size: int
    global_counts: Mapping[str, float]
    global_numerators: Mapping[str, float]
    scales: Mapping[str, float]
    active: tuple[str, ...]
    should_step: bool
    loss: Tensor
    objective: float


def _weight_table(weights: object) -> dict[str, float]:
    if not isinstance(weights, Mapping) or not weights:
        raise ObjectiveReductionError("weights must be a nonempty mapping of component weights")
    table: dict[str, float] = {}
    for name, value in weights.items():
        if type(name) is not str or not name:
            raise ObjectiveReductionError("component names must be nonempty strings")
        table[name] = _nonnegative_real(value, f"weight for {name!r}")
    return {name: table[name] for name in sorted(table)}


def component_weights(
    decoder_loss_weights: Mapping[str, float] | None,
    components: Iterable[str],
    *,
    decoder_of: Mapping[str, str] | None = None,
    decoders: Iterable[str] | None = None,
) -> dict[str, float]:
    """Return one explicit loss weight per component, defaulting to 1.0.

    This mirrors ``ModelConfig`` and ``UnifiedTransformer``: a missing entry
    weighs 1.0, weights are finite and nonnegative, and every entry must name a
    configured decoder. ``decoder_of`` maps a component (for example one
    structured task) to its decoder; by default each component is its own
    decoder. ``decoders`` lists the configured decoders (default: the decoders
    of ``components``). Each component's weight is applied once, by the
    reduction; sampling probabilities are a mixture setting and never enter.
    """
    if isinstance(components, str):
        raise ObjectiveReductionError("components must be a collection of names, not one string")
    names = tuple(components)
    if not names or any(type(name) is not str or not name for name in names):
        raise ObjectiveReductionError("components must be nonempty strings")
    if len(set(names)) != len(names):
        raise ObjectiveReductionError("components must be unique")
    mapping = {name: name for name in names} if decoder_of is None else dict(decoder_of)
    missing = [name for name in names if name not in mapping]
    if missing:
        raise ObjectiveReductionError(f"decoder_of must map every component: {missing}")
    if any(type(mapping[name]) is not str or not mapping[name] for name in names):
        raise ObjectiveReductionError("decoder names must be nonempty strings")
    configured = set(mapping[name] for name in names) if decoders is None else set(decoders)
    given = {} if decoder_loss_weights is None else decoder_loss_weights
    if not isinstance(given, Mapping):
        raise ObjectiveReductionError("decoder_loss_weights must be a mapping")
    unknown = sorted(str(key) for key in set(given) - configured)
    if unknown:
        raise ObjectiveReductionError(f"loss weights must name configured decoders: {unknown}")
    unconfigured = sorted({mapping[name] for name in names} - configured)
    if unconfigured:
        raise ObjectiveReductionError(f"components use unconfigured decoders: {unconfigured}")
    decoder_weights = {
        key: _nonnegative_real(value, f"loss weight for decoder {key!r}")
        for key, value in given.items()
    }
    return {name: decoder_weights.get(mapping[name], DEFAULT_COMPONENT_WEIGHT) for name in names}


def _window_terms(window: object, table: Mapping[str, float]) -> tuple[ComponentTerm, ...]:
    terms: list[ComponentTerm] = []
    for index, microbatch in enumerate(_sequence(window, "window")):
        for term in _sequence(microbatch, f"microbatch {index}"):
            if not isinstance(term, ComponentTerm):
                raise ObjectiveReductionError("microbatches must contain ComponentTerm values")
            term.__post_init__()
            if term.component not in table:
                raise ObjectiveReductionError(
                    f"component {term.component!r} has no explicit loss weight"
                )
            terms.append(term)
    return tuple(terms)


def _normalized_device(device: object) -> torch.device:
    try:
        return torch.empty(0, device=device).device  # type: ignore[arg-type]
    except (RuntimeError, TypeError) as error:
        raise ObjectiveReductionError(f"unusable device {device!r}") from error


def _common_device(tensors: Iterable[Tensor], device: object | None) -> torch.device:
    devices = {value.device for value in tensors}
    if device is not None:
        devices.add(_normalized_device(device))
    if len(devices) > 1:
        raise ObjectiveReductionError("all terms, counts, the anchor and the device must agree")
    return devices.pop() if devices else torch.device("cpu")


def _check_anchor(anchor: object) -> Tensor | None:
    if anchor is None:
        return None
    return _scalar_tensor(anchor, "anchor")


def _term_vector(
    terms: Sequence[ComponentTerm], components: Sequence[str], device: torch.device
) -> Tensor:
    zero = torch.zeros((), dtype=torch.float64, device=device)
    counts = dict.fromkeys(components, zero)
    numerators = dict.fromkeys(components, zero)
    for term in terms:
        counts[term.component] = counts[term.component] + term.count.to(torch.float64)
        numerators[term.component] = numerators[term.component] + term.numerator.detach().to(
            torch.float64
        )
    return torch.stack(
        [counts[name] for name in components] + [numerators[name] for name in components]
    )


def global_sums(vector: Tensor, world_size: int, all_reduce: AllReduce | None) -> Tensor:
    """Sum a nonnegative FP64 vector of counts or detached metrics across ranks."""
    if all_reduce is None:
        if world_size != 1:
            raise ObjectiveReductionError("world_size > 1 requires an explicit all_reduce")
        return vector.clone()
    if not callable(all_reduce):
        raise ObjectiveReductionError("all_reduce must be callable")
    buffer = vector.clone()
    returned = all_reduce(buffer)
    reduced = buffer if returned is None else returned
    if (
        not isinstance(reduced, Tensor)
        or reduced.shape != vector.shape
        or reduced.dtype != torch.float64
        or reduced.device != vector.device
    ):
        raise ObjectiveReductionError(
            "all_reduce must sum the float64 vector in place or return the summed vector"
        )
    if not bool(torch.isfinite(reduced).all()):
        raise ObjectiveReductionError("all-reduced sums must be finite")
    # Sums of nonnegative floats never fall below one addend, so this check is
    # exact; it catches an averaging all-reduce on the rank with the largest sum.
    if bool((reduced < vector).any()):
        raise ObjectiveReductionError(
            "all_reduce must sum across ranks: a global sum is below this rank's share"
        )
    return reduced


def _scales(
    table: Mapping[str, float], global_counts: Mapping[str, float], world_size: int
) -> tuple[dict[str, float], tuple[str, ...]]:
    scales: dict[str, float] = {}
    active: list[str] = []
    for name, weight in table.items():
        count = global_counts[name]
        if weight > 0 and count > 0:
            scale = weight * world_size / count
            if not math.isfinite(scale) or scale <= 0:
                raise ObjectiveReductionError(
                    f"component {name!r}: weight * world_size / global count is not a finite "
                    "positive scale; rescale its counts or weight"
                )
            scales[name] = scale
            active.append(name)
        else:
            scales[name] = 0.0
    return scales, tuple(active)


def _local_loss(
    terms: Sequence[ComponentTerm],
    scales: Mapping[str, float],
    anchor: Tensor | None,
    device: torch.device,
) -> Tensor:
    graph = [term.numerator for term in terms]
    if anchor is not None:
        graph.append(anchor)
    if not graph:
        return torch.zeros((), device=device)
    dtype = functools.reduce(torch.promote_types, (value.dtype for value in graph))
    # Every supplied graph contributes a finite connected zero, so heads that
    # are absent here, or scaled by zero, still take part in gradient sync.
    loss = torch.zeros((), dtype=dtype, device=device)
    for value in graph:
        loss = loss + value * 0.0
    for term in terms:
        scale = scales[term.component]
        if scale > torch.finfo(term.numerator.dtype).max:
            raise ObjectiveReductionError(
                f"component {term.component!r}: its backward scale overflows "
                f"{term.numerator.dtype}; use FP64 numerators or rescale its counts"
            )
        if scale > 0:
            loss = loss + term.numerator * scale
    if not bool(torch.isfinite(loss)):
        raise ObjectiveReductionError("the reduced loss is not finite; use FP64 numerators")
    return loss


def _finish(
    table: dict[str, float],
    terms: Sequence[ComponentTerm],
    anchor: Tensor | None,
    device: torch.device,
    reduced: Tensor,
    world_size: int,
) -> ObjectiveReduction:
    components = tuple(table)
    values = reduced.detach().to("cpu").tolist()
    global_counts = dict(zip(components, values[: len(components)], strict=True))
    global_numerators = dict(zip(components, values[len(components) :], strict=True))
    scales, active = _scales(table, global_counts, world_size)
    objective = math.fsum(
        table[name] * global_numerators[name] / global_counts[name] for name in active
    )
    loss = _local_loss(terms, scales, anchor, device)
    return ObjectiveReduction(
        policy=POLICY,
        components=components,
        weights=MappingProxyType(dict(table)),
        world_size=world_size,
        global_counts=MappingProxyType(global_counts),
        global_numerators=MappingProxyType(global_numerators),
        scales=MappingProxyType(scales),
        active=active,
        should_step=bool(active),
        loss=loss,
        objective=objective,
    )


def reduce_objective(
    window: Sequence[Sequence[ComponentTerm]],
    *,
    weights: Mapping[str, float],
    world_size: int = 1,
    all_reduce: AllReduce | None = None,
    anchor: Tensor | None = None,
    device: torch.device | str | None = None,
) -> ObjectiveReduction:
    """Reduce this rank's window of microbatches with exact global loss weights.

    ``window`` holds this rank's microbatches, each a sequence of
    ``ComponentTerm`` (a microbatch, or the whole window, may be empty).
    ``weights`` names every component explicitly; zero weights are allowed and
    unknown components are refused. ``all_reduce`` sums one float64 vector,
    ``[counts in sorted component order..., numerators...]``, across ranks,
    either in place (as ``torch.distributed.all_reduce``) or by returning it;
    it is required when ``world_size > 1`` and every rank must call this.
    ``anchor`` is an optional finite scalar connected to every trainable
    parameter, for ranks whose terms do not reach every head. ``device`` places
    the vector when this rank has no tensors at all.
    """
    world = _world_size(world_size)
    table = _weight_table(weights)
    terms = _window_terms(window, table)
    checked_anchor = _check_anchor(anchor)
    graph = [term.numerator for term in terms] + (
        [checked_anchor] if checked_anchor is not None else []
    )
    target = _common_device(graph, device)
    vector = _term_vector(terms, tuple(table), target)
    reduced = global_sums(vector, world, all_reduce)
    return _finish(table, terms, checked_anchor, target, reduced, world)


def reduce_objective_ranks(
    ranks: Sequence[Sequence[Sequence[ComponentTerm]]],
    *,
    weights: Mapping[str, float],
    anchor: Tensor | None = None,
) -> tuple[ObjectiveReduction, ...]:
    """Simulate ``len(ranks)`` data-parallel ranks in one process.

    Each rank's window is reduced as by ``reduce_objective`` with a summing
    all-reduce over all simulated ranks, so every rank sees the same global
    sums. The mean of the returned losses is the concatenated objective.
    ``anchor`` is shared by every simulated rank.
    """
    windows = _sequence(ranks, "ranks")
    if not windows:
        raise ObjectiveReductionError("at least one rank is required")
    table = _weight_table(weights)
    rank_terms = [_window_terms(window, table) for window in windows]
    checked_anchor = _check_anchor(anchor)
    graph = [term.numerator for terms in rank_terms for term in terms]
    if checked_anchor is not None:
        graph.append(checked_anchor)
    target = _common_device(graph, None)
    vectors = [_term_vector(terms, tuple(table), target) for terms in rank_terms]
    total = torch.stack(vectors).sum(dim=0)
    world = len(windows)
    results = []
    for terms, vector in zip(rank_terms, vectors, strict=True):
        reduced = global_sums(vector, world, lambda _buffer: total.clone())
        results.append(_finish(table, terms, checked_anchor, target, reduced, world))
    return tuple(results)


def _count_value(value: object, name: str) -> Tensor | float:
    if isinstance(value, Tensor):
        _scalar_tensor(value, name)
        if value.requires_grad:
            raise ObjectiveReductionError(f"{name} must be detached")
        if value.dtype not in COUNT_DTYPES:
            raise ObjectiveReductionError(f"{name} must be an FP32 or FP64 scalar")
        if bool(value < 0):
            raise ObjectiveReductionError(f"{name} must be nonnegative")
        return value
    return _nonnegative_real(value, name)


def window_scales(
    counts: Sequence[Mapping[str, Tensor | float]],
    *,
    weights: Mapping[str, float],
    world_size: int = 1,
    all_reduce: AllReduce | None = None,
    device: torch.device | str | None = None,
) -> WindowScales:
    """All-reduce one window's counts and return its backward scales.

    ``counts`` holds this rank's microbatches, each mapping a component to its
    detached count (a number or an FP32/FP64 scalar tensor). This pass needs
    only labels and masks, so a trainer runs it before the window's first
    forward, then back-propagates each microbatch's ``microbatch_loss``.
    ``all_reduce`` sums a float64 vector of counts in sorted component order;
    every rank must call this, including ranks with an empty window.
    """
    world = _world_size(world_size)
    table = _weight_table(weights)
    components = tuple(table)
    entries: list[tuple[str, Tensor | float]] = []
    for index, microbatch in enumerate(_sequence(counts, "counts")):
        if not isinstance(microbatch, Mapping):
            raise ObjectiveReductionError(f"microbatch {index} counts must be a mapping")
        for name, value in microbatch.items():
            if name not in table:
                raise ObjectiveReductionError(f"component {name!r} has no explicit loss weight")
            entries.append((name, _count_value(value, f"count for {name!r}")))
    tensors = [value for _, value in entries if isinstance(value, Tensor)]
    target = _common_device(tensors, device)
    zero = torch.zeros((), dtype=torch.float64, device=target)
    totals = dict.fromkeys(components, zero)
    for name, value in entries:
        if isinstance(value, Tensor):
            totals[name] = totals[name] + value.to(torch.float64)
        else:
            totals[name] = totals[name] + value
    vector = torch.stack([totals[name] for name in components])
    reduced = global_sums(vector, world, all_reduce)
    global_counts = dict(zip(components, reduced.detach().to("cpu").tolist(), strict=True))
    scales, active = _scales(table, global_counts, world)
    return WindowScales(
        policy=POLICY,
        components=components,
        weights=MappingProxyType(dict(table)),
        world_size=world,
        global_counts=MappingProxyType(global_counts),
        scales=MappingProxyType(scales),
        active=active,
        should_step=bool(active),
    )


def _scale_table(scales: object) -> Mapping[str, float]:
    if isinstance(scales, WindowScales | ObjectiveReduction):
        if scales.policy != POLICY:
            raise ObjectiveReductionError("scales come from an unknown reduction policy")
        return scales.scales
    if not isinstance(scales, Mapping) or not scales:
        raise ObjectiveReductionError("scales must be WindowScales or a mapping of scales")
    table: dict[str, float] = {}
    for name, value in scales.items():
        if type(name) is not str or not name:
            raise ObjectiveReductionError("component names must be nonempty strings")
        table[name] = _nonnegative_real(value, f"scale for {name!r}")
    return table


def microbatch_loss(
    terms: Sequence[ComponentTerm],
    scales: WindowScales | ObjectiveReduction | Mapping[str, float],
    *,
    anchor: Tensor | None = None,
) -> Tensor:
    """Return one microbatch's local backward loss under the window's scales.

    ``scales`` must come from the counts of exactly the microbatches this
    window runs. Summing these losses over the window equals the local loss of
    ``reduce_objective``; nothing is divided by the accumulation count. Pass an
    ``anchor`` when this microbatch's terms do not reach every trainable head.
    """
    table = _scale_table(scales)
    checked = _window_terms((terms,), table)
    checked_anchor = _check_anchor(anchor)
    graph = [term.numerator for term in checked] + (
        [checked_anchor] if checked_anchor is not None else []
    )
    target = _common_device(graph, None)
    return _local_loss(checked, table, checked_anchor, target)


def _should_step(reduction: object) -> bool:
    if not isinstance(reduction, WindowScales | ObjectiveReduction):
        raise ObjectiveReductionError("expected WindowScales or ObjectiveReduction")
    if reduction.should_step is not bool(reduction.active):
        raise ObjectiveReductionError("should_step must agree with the active components")
    return reduction.should_step


def step_if_active(
    reduction: WindowScales | ObjectiveReduction,
    optimizer: torch.optim.Optimizer,
    scheduler: object | None = None,
) -> bool:
    """Step the optimizer and scheduler together, or neither on an empty step.

    Returns whether a step was taken. On a skipped step the optimizer, its
    weight decay and the scheduler are untouched; the caller still zeroes the
    connected-zero gradients before the next window.
    """
    if not _should_step(reduction):
        return False
    optimizer.step()
    if scheduler is not None:
        scheduler.step()  # type: ignore[attr-defined]
    return True


def clear_inactive_grads(
    params_by_component: Mapping[str, Iterable[Tensor]],
    reduction: WindowScales | ObjectiveReduction,
) -> int:
    """Unset gradients of parameters used only by globally inactive components.

    Call after gradient synchronization and before the optimizer step. A
    parameter shared with an active component keeps its gradient, and a
    component active on any rank keeps its gradients on every rank. Unset
    gradients leave AdamW weight decay and optimizer state unchanged. Returns
    the number of parameters whose gradient was unset.
    """
    _should_step(reduction)
    if not isinstance(params_by_component, Mapping):
        raise ObjectiveReductionError("params_by_component must be a mapping")
    unknown = sorted(str(name) for name in set(params_by_component) - set(reduction.components))
    if unknown:
        raise ObjectiveReductionError(f"unknown components: {unknown}")
    groups = {name: tuple(params) for name, params in params_by_component.items()}
    for params in groups.values():
        if any(not isinstance(param, Tensor) for param in params):
            raise ObjectiveReductionError("parameters must be tensors")
    active = set(reduction.active)
    keep = {id(param) for name in active for param in groups.get(name, ())}
    cleared = 0
    for name, params in groups.items():
        if name in active:
            continue
        for param in params:
            if id(param) not in keep and param.grad is not None:
                param.grad = None
                cleared += 1
    return cleared
