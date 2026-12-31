"""Shape-only memory budgets for PRISM output decoders.

A budget lists every parameter a planned decoder trains at width ``D`` and
prices it without allocating anything: weights and gradients in the parameter
dtype, plus two FP32 moments per trainable parameter for Adam or AdamW. The
shapes come from closed forms of the PR #21 constructors; the tests compare
them with a meta-device construction of the same modules.

The crystal decoder builds its MatterGen module lazily, so its budget covers the
trainable producer-consumer bridge (the ``AtomsMapperProducerConsumer`` that
maps the ``source_len x D`` readout into MatterGen) and lists what it leaves out:
the frozen CSP core (weights only) and the GemNet conditioning adapters, which
depend on the pinned checkpoint and are measured where that checkpoint lives.

Example: the omnimodal forecast head at ``D = 5120`` maps ``D -> 720 * 10 * 3``
and holds ``5120 * 21600 + 21600 = 110,613,600`` parameters, so FP32 weights take
442,454,400 bytes and weights, gradients and both Adam moments take four times
that, 1,769,817,600 bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .factory import DecoderPlan, DecoderSpec

#: Optimizers whose state is two FP32 moments per trainable parameter.
ADAM_OPTIMIZERS = ("adam", "adamw")
_MOMENT_BYTES = 4  # Adam's exp_avg and exp_avg_sq are kept in FP32.
_DTYPE_NAMES: Mapping[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}
_CRYSTAL_EXCLUDED = (
    "MatterGen CSP core (frozen: weights only, size set by the pinned checkpoint)",
    "GemNet conditioning adapters (trainable, size set by the pinned checkpoint)",
)


@dataclass(frozen=True)
class ParameterShape:
    """One parameter tensor of a decoder.

    Attributes:
        name: parameter name relative to the budgeted module.
        shape: tensor shape.
        trainable: whether the optimizer updates it.
    """

    name: str
    shape: tuple[int, ...]
    trainable: bool = True

    @property
    def numel(self) -> int:
        """Number of elements."""
        return math.prod(self.shape)


@dataclass(frozen=True)
class MemoryBudget:
    """Shape-only memory estimate for one decoder.

    Attributes:
        decoder: decoder name.
        width: destination width ``D``.
        dtype: parameter (and gradient) dtype name.
        optimizer: optimizer name, or None for no optimizer state.
        parameters: every counted parameter tensor.
        num_parameters: total counted elements.
        trainable_parameters: counted elements the optimizer updates.
        weight_bytes: ``num_parameters`` times the dtype size.
        gradient_bytes: ``trainable_parameters`` times the dtype size.
        optimizer_bytes: two FP32 moments per trainable element for Adam.
        total_bytes: the sum of the three byte counts.
        scope: the module the parameter names are relative to.
        excluded: components the budget does not count.
    """

    decoder: str
    width: int
    dtype: str
    optimizer: str | None
    parameters: tuple[ParameterShape, ...]
    num_parameters: int
    trainable_parameters: int
    weight_bytes: int
    gradient_bytes: int
    optimizer_bytes: int
    total_bytes: int
    scope: str
    excluded: tuple[str, ...] = ()


def _dtype(value: torch.dtype | str) -> torch.dtype:
    if isinstance(value, torch.dtype):
        if not value.is_floating_point:
            raise ValueError(f"parameter dtype must be floating point, got {value}")
        return value
    if isinstance(value, str) and value.lower() in _DTYPE_NAMES:
        return _DTYPE_NAMES[value.lower()]
    raise ValueError(f"unknown parameter dtype {value!r}; expected one of {sorted(_DTYPE_NAMES)}")


def _linear(name: str, in_features: int, out_features: int) -> list[ParameterShape]:
    return [
        ParameterShape(f"{name}.weight", (out_features, in_features)),
        ParameterShape(f"{name}.bias", (out_features,)),
    ]


def _layer_norm(name: str, width: int) -> list[ParameterShape]:
    return [ParameterShape(f"{name}.weight", (width,)), ParameterShape(f"{name}.bias", (width,))]


def _attention(name: str, width: int) -> list[ParameterShape]:
    return [
        ParameterShape(f"{name}.in_proj_weight", (3 * width, width)),
        ParameterShape(f"{name}.in_proj_bias", (3 * width,)),
        *_linear(f"{name}.out_proj", width, width),
    ]


def _bridge_shapes(resolved: Mapping[str, object], width: int) -> list[ParameterShape]:
    """Closed-form ``AtomsMapperProducerConsumer`` parameters (MLP ratio 4)."""
    out = int(resolved["hidden_dim"])  # type: ignore[call-overload]
    queries = int(resolved["num_queries"])  # type: ignore[call-overload]
    depth = int(resolved["bridge_depth"])  # type: ignore[call-overload]
    source_len = int(resolved["source_len"])  # type: ignore[call-overload]
    shapes = [
        ParameterShape("pos_emb", (1, source_len, out)),
        ParameterShape("query_emb", (1, queries, out)),
        ParameterShape("dir_proto", (out,)),
        *_linear("in_proj", width, out),
        ParameterShape("type_emb.weight", (2, out)),
    ]
    for index in range(depth):
        block = f"blocks.{index}"
        shapes += [
            *_layer_norm(f"{block}.ln_cross_q", out),
            *_layer_norm(f"{block}.ln_cross_kv", out),
            *_attention(f"{block}.cross_attn", out),
            *_layer_norm(f"{block}.ln_self", out),
            *_attention(f"{block}.self_attn", out),
            *_layer_norm(f"{block}.ln_mlp", out),
            *_linear(f"{block}.mlp.0", out, 4 * out),
            *_linear(f"{block}.mlp.3", 4 * out, out),
        ]
    shapes += [
        *_layer_norm("final_ln", out),
        *_linear("out_proj", out, out),
        *_linear("dir_head", out, 2),
    ]
    return shapes


def decoder_parameter_shapes(
    spec: DecoderSpec, width: int
) -> tuple[tuple[ParameterShape, ...], str]:
    """Return the parameters a planned decoder trains, without building it.

    Args:
        spec: a spec from a ``DecoderPlan``.
        width: the plan's destination width ``D``.

    Returns:
        ``(shapes, scope)``: the parameter shapes and the module their names
        are relative to (the decoder itself, or the crystal bridge).

    Raises:
        ValueError: for decoders without a closed form (``image``,
            ``geometry``, ``graph``); measure those by meta-device construction.
    """
    if spec.name == "text":
        return (), "decoder"
    if spec.name == "time_series":
        rows, columns = spec.resolved["head_shape"]
        return tuple(_linear("head", columns, rows)), "decoder"
    if spec.name == "dna_expression":
        return (*_linear("head.0", width, width), *_linear("head.2", width, 1)), "decoder"
    if spec.name == "crystal":
        return tuple(_bridge_shapes(spec.resolved, width)), "mattergen_bridge"
    raise ValueError(f"no closed-form budget for decoder {spec.name!r}")


def decoder_budget(
    spec: DecoderSpec,
    width: int,
    *,
    dtype: torch.dtype | str = torch.float32,
    optimizer: str | None = "adamw",
) -> MemoryBudget:
    """Price one planned decoder's weights, gradients and optimizer state.

    Args:
        spec: a spec from a ``DecoderPlan``.
        width: the plan's destination width ``D``.
        dtype: parameter and gradient dtype (a ``torch.dtype`` or a name such
            as ``"float32"`` or ``"bf16"``).
        optimizer: ``"adam"``, ``"adamw"`` or None (no optimizer state).

    Returns:
        The ``MemoryBudget``.

    Raises:
        ValueError: for an unknown dtype or optimizer, or a decoder without a
            closed form.
    """
    if optimizer is not None and optimizer.lower() not in ADAM_OPTIMIZERS:
        raise ValueError(f"unknown optimizer {optimizer!r}; expected one of {ADAM_OPTIMIZERS}")
    param_dtype = _dtype(dtype)
    shapes, scope = decoder_parameter_shapes(spec, width)
    total = sum(shape.numel for shape in shapes)
    trainable = sum(shape.numel for shape in shapes if shape.trainable)
    itemsize = param_dtype.itemsize
    weight_bytes = total * itemsize
    gradient_bytes = trainable * itemsize
    optimizer_bytes = 0 if optimizer is None else 2 * _MOMENT_BYTES * trainable
    return MemoryBudget(
        decoder=spec.name,
        width=width,
        dtype=str(param_dtype).removeprefix("torch."),
        optimizer=None if optimizer is None else optimizer.lower(),
        parameters=shapes,
        num_parameters=total,
        trainable_parameters=trainable,
        weight_bytes=weight_bytes,
        gradient_bytes=gradient_bytes,
        optimizer_bytes=optimizer_bytes,
        total_bytes=weight_bytes + gradient_bytes + optimizer_bytes,
        scope=scope,
        excluded=_CRYSTAL_EXCLUDED if spec.name == "crystal" else (),
    )


def plan_budget(
    plan: DecoderPlan,
    *,
    dtype: torch.dtype | str = torch.float32,
    optimizer: str | None = "adamw",
) -> dict[str, MemoryBudget]:
    """Price every decoder of a plan.

    Args:
        plan: a validated ``DecoderPlan``.
        dtype: parameter and gradient dtype.
        optimizer: ``"adam"``, ``"adamw"`` or None.

    Returns:
        Budgets keyed by decoder name, in plan order.
    """
    return {
        spec.name: decoder_budget(spec, plan.width, dtype=dtype, optimizer=optimizer)
        for spec in plan.specs
    }


__all__ = [
    "ADAM_OPTIMIZERS",
    "MemoryBudget",
    "ParameterShape",
    "decoder_budget",
    "decoder_parameter_shapes",
    "plan_budget",
]
