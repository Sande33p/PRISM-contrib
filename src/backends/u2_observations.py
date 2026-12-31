"""U2 v2 observation path: projected rows as a differentiable simple prefix.

These are the functions the ``u2_native`` adapter calls to accept
:class:`~.execution.Observation` rows, already at the U2 input width (2048):

* :func:`check_example_observations` and :func:`check_prompt_observations`
  validate them when an example is compiled or a prompt is admitted;
* :func:`prepare_pack` builds v1's ``NativeBatchV1`` when the sample has no
  observation rows and a v2 :class:`~src.data.diffusion_batch_v2.ObservationBatch`
  otherwise;
* :func:`pack_logits` runs either one: v1 packs through
  ``U2NativeForward.forward``, v2 packs through :func:`observation_logits`,
  which inserts the rows into the input embeddings
  (:func:`observation_embeddings`) and runs v1's functional backbone
  (``u2_native._run_backbone``);
* :func:`run_prompt` decodes through the unchanged ``generate_blocks``.

The training path never detaches the rows, copies them to the host, re-projects
them or admits a projector: whatever produced them receives gradients, and the
one cast is to the model dtype at the input embeddings. Each observation's
rows are validated for type, ``turn == 0`` (the simple prefix), width, dtype,
device, autograd history (no inference tensors in training) and finite values.

:func:`aion_control_observations` keeps v1's biased FP32 AION mapping (owned,
admitted 768-wide features through the exact ``Linear(768, 2048)`` projector)
as a compatibility control only, for v1-to-v2 equivalence checks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..data.diffusion_batch import DenoiseBatch
from ..data.diffusion_batch_v2 import ObservationBatch, check_observation, insert_observations
from ..modules.projector import U2_HIDDEN_SIZE, U2ContinuousProjector, check_u2_projector
from ..sampling.block_diffusion import StepInputs, generate_blocks
from . import u2_native
from .execution import Observation
from .text_contracts import TextRequest

OBSERVATION_LOGITS_SCHEMA = "prism_u2_observation_logits_v2"


@dataclass(frozen=True, eq=False)
class ObservationLogits:
    """Dense finite logits at a v2 batch's target rows, with no causal shift.

    Fields match ``NativeLogitsV1``: ``rows`` are the batch's ``target_rows``
    (every valid noisy type-3 text row, masked or not), and ``labels`` and
    ``weights`` are gathered at them (unmasked rows carry ``IGNORE_INDEX``).
    Router selections, when requested, are observation-only index tensors.
    """

    logits: Tensor
    rows: Tensor
    labels: Tensor
    weights: Tensor
    batch_digest: str
    binding: Mapping[str, str]
    router_selections: tuple[Tensor, ...] | None = None
    schema_version: str = OBSERVATION_LOGITS_SCHEMA


def _check_observations(
    observations: object, label: str, forward: u2_native.U2NativeForward, *, training: bool
) -> int:
    if not isinstance(observations, tuple | list):
        raise ValueError(f"{label}: observations must be a tuple or list")
    rows = 0
    for item in observations:
        try:
            checked = check_observation(item, U2_HIDDEN_SIZE, training=training)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        if checked.rows.device != forward.device:
            raise ValueError(
                f"{label}: observation {checked.source!r} rows are on {checked.rows.device}; "
                f"the u2_native model is on {forward.device}"
            )
        rows += int(checked.rows.shape[0])
    return rows


def check_example_observations(
    observations: Sequence[Observation], label: str, forward: u2_native.U2NativeForward
) -> int:
    """Validate a training or evaluation example's observations; return their row count.

    Each must be a turn-0 ``Observation`` with finite FP16/BF16/FP32/FP64
    ``[N, 2048]`` rows on the model's device that are not an inference tensor
    (a training pack keeps their autograd graph). Errors start with ``label``.
    """
    return _check_observations(observations, label, forward, training=True)


def check_prompt_observations(
    observations: Sequence[Observation], label: str, forward: u2_native.U2NativeForward
) -> int:
    """Validate a generation prompt's observations; return their row count.

    The checks of :func:`check_example_observations`, except that inference
    tensors are accepted: decoding runs in inference mode.
    """
    return _check_observations(observations, label, forward, training=False)


def prepare_pack(
    text_batch: DenoiseBatch,
    observations_by_sample: Mapping[int, Sequence[Observation]],
    config: u2_native.NativeConfigV1,
) -> u2_native.NativeBatchV1 | ObservationBatch:
    """Build one U2 training pack: v1's native batch, or a v2 batch with observation rows.

    Without any observation row this is exactly
    ``u2_native.prepare_native_batch(text_batch, {}, config)`` (unknown keys are
    still refused). Otherwise the text batch gets v1's full revalidation
    (row, span, original-map and schedule checks) and the observations are
    inserted before each sample's text, bounded by ``config.max_positions``.
    """
    if not isinstance(observations_by_sample, Mapping):
        raise ValueError("observations_by_sample must be a mapping of sample ID to observations")
    for key, values in observations_by_sample.items():
        if not isinstance(values, tuple | list):
            raise ValueError(f"observations for sample {key} must be a tuple or list")
    if not any(values for values in observations_by_sample.values()):
        absent = dict.fromkeys(observations_by_sample)
        return u2_native.prepare_native_batch(text_batch, absent, config)
    if type(config) is not u2_native.NativeConfigV1:
        raise ValueError("config must be a NativeConfigV1")
    if torch.is_inference_mode_enabled():
        raise ValueError("native training batches must be prepared outside inference mode")
    owned = u2_native._own_text_batch(text_batch, config.max_positions)
    u2_native._check_text_batch(owned)
    return insert_observations(
        owned, observations_by_sample, width=U2_HIDDEN_SIZE, max_positions=config.max_positions
    )


def _rows(batch: ObservationBatch, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Return the batch's observation rows in row order, cast to the model dtype."""
    if not batch.observations:
        return torch.zeros((0, U2_HIDDEN_SIZE), dtype=dtype, device=device)
    return torch.cat([item.rows.to(dtype) for item in batch.observations])


def observation_embeddings(forward: u2_native.U2NativeForward, batch: ObservationBatch) -> Tensor:
    """Return a v2 batch's ``[S, 2048]`` input embeddings with its observation rows inserted.

    Text rows, padding included, take the frozen token embedding as in v1;
    the observation rows go to ``batch.observation_rows`` with one cast to the
    model dtype. Nothing is detached or copied to the host, so the embeddings
    carry the rows' autograd graph.
    """
    plan = forward._plan
    device, dtype = plan.device, plan.dtype
    text_index = (~batch.observation_mask).nonzero().flatten()
    embeds = torch.zeros((batch.length, U2_HIDDEN_SIZE), dtype=dtype, device=device)
    text = F.embedding(
        batch.input_ids[text_index].to(device),
        plan.embeddings.weight,
        plan.embeddings.padding_idx,
    )
    embeds = embeds.index_copy(0, text_index.to(device), text)
    rows = _rows(batch, dtype, device)
    return embeds.index_copy(0, batch.observation_rows.to(device), rows)


def observation_logits(
    forward: u2_native.U2NativeForward,
    batch: ObservationBatch,
    *,
    observe_routing: bool = False,
) -> ObservationLogits:
    """Differentiable v2 forward: logits at the batch's target rows through v1's backbone.

    The checks of ``U2NativeForward.forward`` that apply (grad mode, batch
    bytes and bindings, token contract, capacity, frozen model before and
    after), plus the live rows' device and finite values. Only the
    observation rows' producers can receive gradients; the U2 model stays
    frozen.
    """
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise RuntimeError("the U2 observation forward requires grad mode, not inference")
    if type(forward) is not u2_native.U2NativeForward:
        raise ValueError("observation_logits needs a U2NativeForward")
    if type(batch) is not ObservationBatch or type(observe_routing) is not bool:
        raise ValueError(
            "observation_logits needs an ObservationBatch and a boolean observe_routing"
        )
    batch.verify(full=True)
    if batch.width != U2_HIDDEN_SIZE:
        raise ValueError(
            f"observation batch width {batch.width} differs from the U2 input width "
            f"{U2_HIDDEN_SIZE}"
        )
    forward._check_contract(batch.contract)
    if batch.length > forward.capacity:
        raise ValueError("observation batch exceeds the bound context capacity")
    plan = forward._plan
    device, dtype = plan.device, plan.dtype
    for item in batch.observations:
        if item.rows.device != device:
            raise ValueError(
                f"observation {item.source!r} rows are on {item.rows.device}; the model is on "
                f"{device}"
            )
        if not bool(torch.isfinite(item.rows).all()):
            raise ValueError(f"observation {item.source!r} rows are not finite")
    forward.verify_frozen()
    embeds = observation_embeddings(forward, batch)
    observe: list[Tensor] | None = [] if observe_routing else None
    hidden = u2_native._run_backbone(
        plan,
        embeds[None],
        batch.position_ids[None].to(device),
        u2_native._additive_mask(batch.allowed, dtype, device),
        observe,
    )
    rows = batch.target_rows
    logits = F.linear(hidden[0, rows.to(device)], plan.lm_head.weight)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("observation logits are not finite")
    forward.verify_frozen()
    batch.verify()
    return ObservationLogits(
        logits=logits,
        rows=rows,
        labels=batch.labels[rows].to(device),
        weights=batch.loss_weights[rows].to(device),
        batch_digest=batch.digest,
        binding=forward.binding,
        router_selections=None if observe is None else tuple(observe),
    )


def pack_logits(
    forward: u2_native.U2NativeForward,
    pack: u2_native.NativeBatchV1 | ObservationBatch,
    projector: U2ContinuousProjector,
    *,
    observe_routing: bool = False,
) -> u2_native.NativeLogitsV1 | ObservationLogits:
    """Run one compiled pack: v1's forward for a ``NativeBatchV1``, the v2 forward otherwise.

    ``projector`` is v1's argument (the adapter's unused zero head for a
    text-only pack). A v2 pack's rows are already projected and do not use it,
    so its loss is connected to the rows' graph only.
    """
    if isinstance(pack, ObservationBatch):  # a subclass is refused there by exact type
        return observation_logits(forward, pack, observe_routing=observe_routing)
    return forward.forward(pack, projector, observe_routing=observe_routing)


def _prompt_rows(forward: u2_native.U2NativeForward, observations: object) -> Tensor:
    if not isinstance(observations, tuple | list):
        raise ValueError("observations must be a tuple or list")
    if not observations:
        return torch.zeros((0, U2_HIDDEN_SIZE), dtype=forward.dtype, device=forward.device)
    _check_observations(observations, "prompt", forward, training=False)
    return torch.cat([item.rows.to(forward.dtype) for item in observations])


def run_prompt(
    forward: u2_native.U2NativeForward,
    request: TextRequest,
    control: Any,
    observations: Sequence[Observation] = (),
) -> str:
    """Decode one admitted request with ``observations`` as its prefix rows.

    ``U2NativeAdapter._run_admitted`` check for check: full frozen checks at
    entry and completion and a check around every step, with the rows cast
    once to the model dtype under inference mode and passed to the unchanged
    ``generate_blocks``. With no observations this is the adapter's text run.
    """
    check = forward.verify_frozen
    check(full=True)
    try:
        with torch.inference_mode():
            projected = _prompt_rows(forward, observations)
        rows = int(projected.shape[0])

        def step(inputs: StepInputs) -> Tensor:
            check()
            logits = forward._step(projected, inputs)
            check()
            return logits

        terminal = generate_blocks(
            request,
            control,
            step,
            tokens=forward.tokens,
            prefix_rows=rows,
            capacity=forward.capacity,
            dtype=forward.dtype,
            device=forward.device,
        )
    except BaseException as exc:
        u2_native._complete(check, exc)
        raise
    check(full=True)
    return terminal


def aion_control_observations(
    prefixes: Sequence[u2_native.ContinuousPrefixV1],
    projector: U2ContinuousProjector,
    config: u2_native.NativeConfigV1,
) -> dict[int, tuple[Observation, ...]]:
    """Map v1 AION prefixes to turn-0 observations; a compatibility control only.

    Each prefix is admitted exactly as v1 admits it (``u2_native.admit_prefix``:
    an owned CPU snapshot of its valid rows, finite, with an admitted modality),
    the projector must be v1's exact trainable ``Linear(768, 2048)`` in FP32,
    and one projector call maps every admitted row in the given order, as v1's
    forward maps a pack's prefix features. Returns one observation per prefix,
    keyed by sample ID, whose rows are slices of that projection (so they keep
    its graph). The v2 path itself never admits, snapshots or projects. It runs
    outside inference mode, as v1 admission does.
    """
    check_u2_projector(projector, trainable=True)
    if type(config) is not u2_native.NativeConfigV1:
        raise ValueError("config must be a NativeConfigV1")
    if torch.is_inference_mode_enabled():
        raise ValueError("AION control observations must be built outside inference mode")
    if not isinstance(prefixes, tuple | list) or not prefixes:
        raise ValueError("prefixes must be a nonempty tuple or list of ContinuousPrefixV1")
    admitted = [u2_native.admit_prefix(prefix, config) for prefix in prefixes]
    ids = [item.sample_id for item in admitted]
    if len(set(ids)) != len(ids):
        raise ValueError("AION control prefixes need distinct sample IDs")
    if sum(item.physical_rows for item in admitted) > config.max_pack_prefix_rows:
        raise ValueError("pack exceeds the physical prefix-row bound")
    device = projector.linear.weight.device
    features = torch.cat([item.features.to(torch.float32) for item in admitted]).to(device)
    projected = projector(features)
    observations: dict[int, tuple[Observation, ...]] = {}
    start = 0
    for item in admitted:
        modality = json.loads(item.provenance_json)["modality"]
        rows = projected[start : start + item.rows]
        observations[item.sample_id] = (Observation(0, rows, modality),)
        start += item.rows
    return observations
