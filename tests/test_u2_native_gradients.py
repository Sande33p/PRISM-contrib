"""Synthetic CPU checks: projector gradients through the functional native forward.

Every model is the module-form CPU toy defined in ``test_u2_native_contract``.
Its MoE ``forward`` is the source eval branch, whose ``moe_infer`` dispatch runs
under ``no_grad``: that is the no-gradient shortcut the functional path must not
reproduce, and it is the negative control here. Tolerances are toy wiring
tolerances, not model parity thresholds.
"""

import contextlib
import copy
import dataclasses

import pytest
import torch
from src.backends import u2_native
from src.backends.u2_checkpoint import CheckpointError
from src.backends.u2_native import (
    LAYOUT_VERSION,
    MASK_VERSION,
    SOURCE_MAP,
    U2NativeForward,
    load_projector_checkpoint,
    native_objective,
    prepare_native_batch,
    projector_manifest,
    save_projector_checkpoint,
)
from src.data.diffusion_batch import IGNORE_INDEX, compile_text_batch
from src.modules.projector import U2_PROJECTOR_PARAMETERS, U2_PROJECTOR_SCHEMA, autocast_off
from src.objectives.masked_categorical import GLOBAL_POLICY, REFERENCE_POLICY

from test_u2_native_contract import (
    CONTRACT,
    EOA,
    FEATURES,
    SYNTHETIC,
    bind,
    build_toy,
    prefix,
    projector,
    sample,
)

STEP = 1e-1  # projector step along a unit direction
FD_RTOL = 2e-3  # the native gradient must agree with central differences this closely
MISS = 1e-2  # each shortcut must miss by more than this and by ten times the native error


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def native(dtype=torch.float64, **changes):
    """Bind a fresh toy; return the native forward and the bound model."""
    model = build_toy(dtype, **changes)
    return U2NativeForward(bind(model), SYNTHETIC), model


def pack():
    """Two samples, each with a prefix (one partly invalid), in one native batch."""
    text = compile_text_batch(
        (sample(0), sample(1, context=(3,), answer=(8, 9, 10, 11, EOA))),
        contract=CONTRACT,
        seed=3,
        block_size=2,
    )
    prefixes = {0: prefix(0, 3, valid=[True, False, True], seed=4), 1: prefix(1, 2, seed=5)}
    return prepare_native_batch(text, prefixes, SYNTHETIC)


def relative(value, reference):
    return abs(float(value) - float(reference)) / abs(float(reference))


def experts(selection):
    """Each token's selected expert set, independent of the top-k order."""
    return selection.sort(dim=-1).values


def detach_route_weights(route):
    """A shortcut that keeps the selection but cuts the routing-weight derivative."""

    def detached(gate, hidden):
        topk_idx, weight = route(gate, hidden)
        return topk_idx, weight.detach()

    return detached


def eval_branch(layer, hidden, observe):
    """The source eval MoE (``moe_infer`` under ``no_grad``): same values, fewer derivatives."""
    return layer.module.mlp(hidden)[0]


# One routed block against an independent dense oracle.


def dense_moe(block, hidden, *, detach_weights=False):
    """Every expert on every token, gathered by the module gate's live top-k weights."""
    flat = hidden.reshape(-1, hidden.shape[-1])
    topk_idx, topk_weight, _ = block.gate(hidden)
    if detach_weights:
        topk_weight = topk_weight.detach()
    every = torch.stack([expert(flat) for expert in block.experts], dim=1)
    chosen = every.gather(1, topk_idx[..., None].expand(-1, -1, flat.shape[-1]))
    routed = (chosen.type(topk_weight.dtype) * topk_weight[..., None]).sum(dim=1)
    return (routed.type(flat.dtype) + block.shared_experts(flat)).view_as(hidden)


def vjp(function, base, cotangent):
    hidden = base.clone().requires_grad_(True)
    output = function(hidden)
    (gradient,) = torch.autograd.grad((output * cotangent).sum(), hidden)
    return output.detach(), gradient


def test_routed_derivatives_equal_a_dense_oracle_and_finite_differences(monkeypatch):
    forward, _ = native()
    layer = next(item for item in forward._plan.layers if item.moe)
    block = layer.module.mlp
    generator = torch.Generator().manual_seed(11)
    base, cotangent, direction = (
        torch.randn((1, 16, 2048), generator=generator, dtype=torch.float64) for _ in range(3)
    )
    seen = []
    value, gradient = vjp(lambda h: u2_native._moe(layer, h, seen), base, cotangent)
    dense, dense_gradient = vjp(lambda h: dense_moe(block, h), base, cotangent)
    module, module_gradient = vjp(lambda h: block(h)[0], base, cotangent)
    _, shared_gradient = vjp(block.shared_experts, base, cotangent)
    with monkeypatch.context() as patch:
        patch.setattr(u2_native, "_route", detach_route_weights(u2_native._route))
        _, fixed_gradient = vjp(lambda h: u2_native._moe(layer, h, None), base, cotangent)
    _, dense_fixed = vjp(lambda h: dense_moe(block, h, detach_weights=True), base, cotangent)

    # Values are bitwise the source eval branch, with the module gate's selection.
    assert torch.equal(value, module)
    assert torch.equal(seen[0].view(-1, 2), block.gate(base)[0])
    torch.testing.assert_close(value, dense, rtol=1e-6, atol=1e-8)
    # Derivatives are the dense oracle's, through expert outputs and routing weights.
    assert bool(torch.isfinite(gradient).all())
    torch.testing.assert_close(gradient, dense_gradient, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(fixed_gradient, dense_fixed, rtol=1e-6, atol=1e-8)
    expert_part, weight_part = fixed_gradient - shared_gradient, gradient - fixed_gradient
    assert float(expert_part.norm()) > 0.05 * float(gradient.norm())
    assert float(weight_part.norm()) > 0.05 * float(gradient.norm())
    # The eval branch's no_grad dispatch keeps only the shared-expert derivative.
    assert torch.equal(module_gradient, shared_gradient)

    # Central differences away from routing ties: the probe moves only the rows whose expert
    # set is unchanged at ten times the step, so no selection changes across the difference.
    eps = 1e-3
    chosen = experts(block.gate(base)[0])
    stable = torch.ones(16, dtype=torch.bool)
    for end in (base + 10 * eps * direction, base - 10 * eps * direction):
        stable &= (experts(block.gate(end)[0]) == chosen).all(dim=-1)
    assert int(stable.sum()) >= 12
    probe = direction * stable.view(1, 16, 1)
    ends = (base + eps * probe, base - eps * probe)
    assert all(torch.equal(experts(block.gate(end)[0]), chosen) for end in ends)
    with torch.no_grad():
        plus, minus = ((u2_native._moe(layer, end, None) * cotangent).sum() for end in ends)
    change = float(plus - minus) / (2 * eps)
    error = relative((gradient * probe).sum(), change)
    assert error < FD_RTOL, f"finite-difference relative error {error:.3e}"
    for shortcut in (module_gradient, fixed_gradient):
        missed = relative((shortcut * probe).sum(), change)
        assert missed > max(MISS, 10 * error), f"shortcut relative error only {missed:.3e}"


# End-to-end projector gradients against finite differences.


def unit_direction(seed):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn((2048, 768), generator=generator)
    bias = torch.randn(2048, generator=generator)
    norm = torch.cat([weight.flatten(), bias]).norm()
    return weight / norm, bias / norm


def moved(head, direction, scale):
    copied = copy.deepcopy(head)
    with torch.no_grad():
        copied.linear.weight.add_(direction[0], alpha=scale)
        copied.linear.bias.add_(direction[1], alpha=scale)
    return copied


def predicted_change(head, plus, minus):
    """``head``'s gradient applied, in FP64, to the actual FP32 step ``plus - minus``."""
    total = 0.0
    for name in ("weight", "bias"):
        gradient = getattr(head.linear, name).grad.double()
        upper = getattr(plus.linear, name).detach().double()
        lower = getattr(minus.linear, name).detach().double()
        total += float((gradient * (upper - lower)).sum())
    return total


def objective(forward, batch, head):
    output = forward.forward(batch, head, observe_routing=True)
    return native_objective(output, policy=REFERENCE_POLICY).loss, output.router_selections


def same_selections(first, second):
    return all(torch.equal(experts(a), experts(b)) for a, b in zip(first, second, strict=True))


def test_projector_gradients_match_finite_differences_and_shortcuts_do_not(monkeypatch):
    # Three layers, so a routed layer at prefix rows also feeds later attention.
    forward, model = native(num_hidden_layers=3)
    batch = pack()
    head = projector()
    direction = unit_direction(5)
    plus, minus = moved(head, direction, STEP), moved(head, direction, -STEP)
    loss, routes = objective(forward, batch, head)
    ends = [objective(forward, batch, end) for end in (plus, minus)]
    halves = [objective(forward, batch, moved(head, direction, s * STEP / 2)) for s in (1, -1)]
    # Away from routing ties: no MoE layer changes a selection at either end or midpoint.
    assert len(routes) == 2
    assert all(same_selections(routes, other) for _, other in ends + halves)
    change = float(ends[0][0].detach() - ends[1][0].detach())
    before = {name: value.clone() for name, value in model.state_dict().items()}

    loss.backward()
    error = relative(predicted_change(head, plus, minus), change)
    assert error < FD_RTOL, f"finite-difference relative error {error:.3e}"
    for parameter in head.parameters():
        assert parameter.grad.dtype == torch.float32
        assert bool(torch.isfinite(parameter.grad).all()) and bool(parameter.grad.any())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    forward.verify_frozen(full=True)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())

    route = u2_native._route
    for name, shortcut in (("_moe", eval_branch), ("_route", detach_route_weights(route))):
        trial = projector()
        with monkeypatch.context() as patch:
            patch.setattr(u2_native, name, shortcut)
            value = native_objective(forward.forward(batch, trial), policy=REFERENCE_POLICY).loss
        value.backward()
        assert torch.equal(value.detach(), loss.detach())
        missed = relative(predicted_change(trial, plus, minus), change)
        assert missed > max(MISS, 10 * error), f"{name} shortcut relative error only {missed:.3e}"
    forward.verify_frozen(full=True)


def test_bf16_backbone_keeps_fp32_projector_gradients():
    forward, model = native(torch.bfloat16)
    head = projector()
    output = forward.forward(pack(), head)
    result = native_objective(output, policy=GLOBAL_POLICY)
    assert output.logits.dtype == torch.bfloat16 and result.loss.dtype == torch.float32
    result.loss.backward()
    for parameter in head.parameters():
        assert parameter.grad.dtype == torch.float32
        assert bool(torch.isfinite(parameter.grad).all()) and bool(parameter.grad.any())
    assert all(p.grad is None for p in model.parameters())
    forward.verify_frozen(full=True)


@pytest.mark.parametrize("policy", (REFERENCE_POLICY, GLOBAL_POLICY))
def test_zero_supervised_weight_is_a_finite_connected_skip(policy):
    forward, _ = native()
    head = projector()
    output = forward.forward(pack(), head)
    supervised = native_objective(output, policy=policy)
    assert not supervised.supervised_skip and float(supervised.loss.detach()) > 0
    for changes in (
        {"labels": torch.full_like(output.labels, IGNORE_INDEX)},
        {"weights": torch.zeros_like(output.weights)},
    ):
        result = native_objective(dataclasses.replace(output, **changes), policy=policy)
        assert result.supervised_skip and float(result.loss.detach()) == 0.0
        (gradient,) = torch.autograd.grad(result.loss, head.linear.weight, retain_graph=True)
        assert bool(torch.isfinite(gradient).all()) and not bool(gradient.any())
    with pytest.raises(ValueError, match="must be NativeLogitsV1"):
        native_objective(object(), policy=policy)
    with pytest.raises(ValueError, match="unknown masked-categorical reduction policy"):
        native_objective(output, policy="mean")


@pytest.mark.parametrize("policy", (REFERENCE_POLICY, GLOBAL_POLICY))
def test_a_text_only_batch_keeps_the_projector_connected(policy):
    # Found in review (PR 12): a batch without prefix rows skipped the projection, so its
    # loss had no autograd graph and backward() raised instead of giving zero gradients.
    forward, model = native()
    head = projector()
    text = compile_text_batch(
        (sample(0), sample(1, context=(3,), answer=(8, 9, 10, 11, EOA))),
        contract=CONTRACT,
        seed=3,
        block_size=2,
    )
    batch = prepare_native_batch(text, {}, SYNTHETIC)
    assert batch.prefix_rows.numel() == 0
    output = forward.forward(batch, head)
    result = native_objective(output, policy=policy)
    assert not result.supervised_skip and float(result.loss.detach()) > 0
    result.loss.backward()
    for parameter in head.parameters():
        assert parameter.grad is not None and parameter.grad.dtype == torch.float32
        assert not bool(parameter.grad.any())
    assert all(p.grad is None for p in model.parameters())
    forward.verify_frozen(full=True)


def test_projector_and_router_stay_fp32_under_autocast():
    # Found in review (PR 12): an enclosing autocast region ran the projector, its hook-free
    # inference twin and the router gate in BF16, the gate before the top-k selection.
    head = projector()
    features = prefix(0, 5, seed=6).features
    with torch.no_grad():
        plain = head(features)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside, hook_free = head(features), u2_native._project(head, features)
    assert inside.dtype == hook_free.dtype == torch.float32
    assert torch.equal(inside, plain) and torch.equal(hook_free, plain)
    forward, _ = native(torch.float32)
    gate = next(item for item in forward._plan.layers if item.moe).module.mlp.gate
    hidden = torch.randn((1, 16, 2048), generator=torch.Generator().manual_seed(8))
    selection, weights = u2_native._route(gate, hidden)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast_selection, cast_weights = u2_native._route(gate, hidden)
    assert cast_weights.dtype == torch.float32
    assert torch.equal(cast_selection, selection) and torch.equal(cast_weights, weights)
    assert isinstance(autocast_off(torch.device("meta")), contextlib.nullcontext)


def test_frozen_checks_catch_gradients_flags_and_bytes():
    forward, model = native()
    weight = model.lm_head.weight
    weight.grad = torch.zeros_like(weight)
    with pytest.raises(ValueError, match="frozen trainability flags or gradients changed"):
        forward.verify_frozen()
    weight.grad = None
    weight.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen trainability flags or gradients changed"):
        forward.verify_frozen()
    weight.requires_grad_(False)
    forward.verify_frozen(full=True)
    weight.numpy()[0, 0] += 1.0  # a byte edit that bypasses the version counter
    forward.verify_frozen()
    with pytest.raises(CheckpointError, match="parameter bytes changed"):
        forward.verify_frozen(full=True)


# Projector checkpoint identity and binding compatibility.


def manifest_for(forward, policy=REFERENCE_POLICY, features=FEATURES):
    return projector_manifest(forward, feature_identity=features, objective_policy=policy)


def test_projector_checkpoint_round_trips_under_its_exact_binding(tmp_path):
    forward, _ = native()
    head = projector(seed=7)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 1_574_912
    assert U2_PROJECTOR_PARAMETERS == 1_574_912
    manifest = manifest_for(forward)
    assert manifest["schema"] == U2_PROJECTOR_SCHEMA
    assert manifest["binding"] == dict(forward.binding)
    assert manifest["binding"]["mask_version"] == MASK_VERSION
    assert manifest["binding"]["layout_version"] == LAYOUT_VERSION
    assert manifest["source_map"] == [list(entry) for entry in SOURCE_MAP]
    assert manifest["feature_identity"] == FEATURES
    assert manifest["objective_policy"] == REFERENCE_POLICY
    payload = save_projector_checkpoint(head, manifest)
    with torch.no_grad():
        head.linear.bias.add_(1.0)  # the payload owns its state
    path = tmp_path / "projector.pt"
    torch.save(payload, path)
    restored = load_projector_checkpoint(
        torch.load(path, weights_only=True), expected_manifest=manifest
    )
    original = projector(seed=7)
    for name, value in original.state_dict().items():
        assert torch.equal(restored.state_dict()[name], value)
    assert all(p.requires_grad and p.dtype == torch.float32 for p in restored.parameters())
    batch = pack()
    restored_logits = forward.forward(batch, restored).logits
    assert torch.equal(restored_logits, forward.forward(batch, original).logits)


def test_projector_checkpoints_reject_other_bindings_and_tampering():
    forward, _ = native()
    head = projector()
    manifest = manifest_for(forward)
    payload = save_projector_checkpoint(head, manifest)
    load_projector_checkpoint(payload, expected_manifest=manifest)
    other, _ = native(seed=1)
    changed_features = {**FEATURES, "encoder_digest": "sha256:" + "4" * 64}
    for expected in (
        manifest_for(other),
        manifest_for(forward, GLOBAL_POLICY),
        manifest_for(forward, features=changed_features),
    ):
        with pytest.raises(ValueError, match="manifest differs from the expected binding"):
            load_projector_checkpoint(payload, expected_manifest=expected)

    state = payload["state"]
    weight, bias = state["linear.weight"], state["linear.bias"]

    def with_state(changes):
        return {**payload, "state": {**state, **changes}}

    nonfinite = bias.clone()
    nonfinite[0] = float("inf")
    bad = (
        ({**payload, "extra": "1"}, "checkpoint keys differ"),
        ({**payload, "schema": "prism_u2_projector_v0"}, "unsupported projector checkpoint"),
        ({**payload, "manifest": payload["manifest"] + " "}, "manifest differs"),
        (with_state({"extra": torch.zeros(1)}), "exactly linear.weight and linear.bias"),
        (with_state({"linear.weight": weight.double()}), "finite FP32 CPU tensor"),
        (with_state({"linear.weight": weight.t().contiguous()}), "finite FP32 CPU tensor"),
        (with_state({"linear.bias": nonfinite}), "finite FP32 CPU tensor"),
        (with_state({"linear.bias": bias.clone().requires_grad_(True)}), "finite FP32"),
        (with_state({"linear.bias": bias + 1.0}), "state digest differs"),
    )
    for candidate, message in bad:
        with pytest.raises(ValueError, match=message):
            load_projector_checkpoint(candidate, expected_manifest=manifest)

    broken = projector()
    with torch.no_grad():
        broken.linear.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="projector state is not finite"):
        save_projector_checkpoint(broken, manifest)
    with pytest.raises(ValueError, match="requires U2ContinuousProjector"):
        save_projector_checkpoint(torch.nn.Linear(768, 2048), manifest)
    with pytest.raises(ValueError, match="not a prism_u2_projector_v1 manifest"):
        save_projector_checkpoint(head, {**manifest, "schema": "other"})
    with pytest.raises(ValueError, match="explicitly named"):
        manifest_for(forward, "mean")
    with pytest.raises(ValueError, match="must be a U2NativeForward"):
        projector_manifest(object(), feature_identity=FEATURES, objective_policy=REFERENCE_POLICY)
    with pytest.raises(ValueError, match="not admitted"):
        manifest_for(forward, features={**FEATURES, "modality": "hidden_states"})
    with pytest.raises(ValueError, match="exactly the modality/encoder/codec fields"):
        manifest_for(forward, features={**FEATURES, "source_digest": "sha256:" + "3" * 64})
