"""Active-frontier version of the multi-step closure. Inference only.

Status: validated. All returned tensors matched the reference byte for byte on the
checked cases. `tests/check_variants.py` repeats the comparison.

Only the relaxation step differs from `core/product_geodesic.py`. Distances never
increase and reach never decreases. After a step, an edge whose source value did not
change has already been taken into account, so relaxing it again cannot lower a
minimum or raise a maximum. The same float additions are used, and minimum and
maximum are exact, so the result does not depend on the skipped edges.

In the first step, nodes still at the fill value are skipped too. That is safe only if
all costs and capacities are finite and non-negative, which is checked; otherwise the
first step relaxes every node.

    from ergt.optimized import frontier_closure
    with frontier_closure():
        reading = reader.read(text)
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.utils.checkpoint import checkpoint

from ..core import native_solver
from ..core.product_geodesic import (
    ProductManifoldClosure,
    ProductManifoldError,
    _active_world_batch,
    _authorized_world_batch,
    _sparse_product_edges,
)


@contextmanager
def frontier_closure():
    """Use the frontier closure inside this block. Not for concurrent use from several threads."""
    reference = native_solver.product_manifold_geodesic_closure
    native_solver.product_manifold_geodesic_closure = frontier_geodesic_closure
    try:
        yield
    finally:
        native_solver.product_manifold_geodesic_closure = reference


def frontier_geodesic_closure(
    *,
    world_action: torch.Tensor,
    world_weight: torch.Tensor,
    world_sparse_mask: torch.Tensor,
    world_cone: torch.Tensor,
    valid_token_mask: torch.Tensor,
    active_worlds: torch.Tensor,
    authorized_worlds: torch.Tensor,
    role_route: torch.Tensor,
    event_source: torch.Tensor,
    event_target: torch.Tensor,
    max_steps: int,
    sparse_top_k: int,
    backbone_levels: int,
    world_transition_cost: float,
    temperature: float,
    include_backbone: bool = True,
    allow_world_transitions: bool = True,
    ignore_cone: bool = False,
    stop_at_fixed_point: bool = True,
    fixed_point_tolerance: float = 1.0e-7,
    eps: float = 1.0e-6,
) -> ProductManifoldClosure:
    """The reference closure, relaxing only edges whose source changed in the last step.

    Hard support is transitive reachability, not direct endpoint adjacency.
    Action evolves in the min-plus semiring, while soft support uses the
    max-min widest-path semiring so support does not decay merely with length.
    """

    if torch.is_grad_enabled():
        raise ProductManifoldError("the frontier closure is for inference; use the reference closure in training")
    if world_action.dim() != 4:
        raise ProductManifoldError("world_action must have shape [B, W, T, T]")
    batch, worlds, token_count, _ = world_action.shape
    if event_source.shape != event_target.shape or event_source.dim() != 2:
        raise ProductManifoldError("event endpoints must have shape [B, E]")
    if event_source.size(0) != batch:
        raise ProductManifoldError("event endpoint batch must match world fields")
    if role_route.shape != (batch, worlds):
        raise ProductManifoldError("role_route must have shape [B, W]")
    if max_steps <= 0 or world_transition_cost < 0.0 or temperature <= 0.0:
        raise ProductManifoldError("closure steps, transition cost, and temperature are invalid")
    if fixed_point_tolerance < 0.0:
        raise ProductManifoldError("fixed-point tolerance must be non-negative")

    active = _active_world_batch(active_worlds.bool(), batch)
    authorized = _authorized_world_batch(authorized_worlds.bool(), batch)
    active_authorized = active & authorized
    # A world ablation may remove every lens authorized for this role.  That
    # is a valid fail-closed state: distances remain infinite and no answer is
    # supported.  Raising here would make the causal intervention itself
    # unevaluable.

    infinity = 1.0e6
    edge_target, edge_cost, edge_capacity, edge_valid = _sparse_product_edges(
        world_action=world_action,
        world_weight=world_weight,
        world_sparse_mask=world_sparse_mask,
        world_cone=world_cone,
        valid_token_mask=valid_token_mask.bool(),
        active_authorized_worlds=active_authorized,
        sparse_top_k=sparse_top_k,
        backbone_levels=backbone_levels,
        include_backbone=include_backbone,
        ignore_cone=ignore_cone,
        infinity=infinity,
    )
    edge_cost = edge_cost.masked_fill(~edge_valid, infinity)
    edge_capacity = edge_capacity * edge_valid.to(edge_capacity.dtype)

    events = event_source.size(1)
    event_source = event_source.clamp(0, token_count - 1)
    event_target = event_target.clamp(0, token_count - 1)
    source_index = event_source[:, :, None, None].expand(-1, -1, worlds, 1)
    initial_distance = world_action.new_full(
        (batch, events, worlds, token_count),
        infinity,
    )
    initial_distance.scatter_(
        3,
        source_index,
        torch.where(
            active_authorized[:, None, :, None],
            torch.zeros_like(source_index, dtype=world_action.dtype),
            torch.full_like(source_index, infinity, dtype=world_action.dtype),
        ),
    )

    normalized_route = role_route * active_authorized.to(role_route.dtype)
    normalized_route = normalized_route / normalized_route.sum(dim=-1, keepdim=True).clamp_min(
        float(eps)
    )
    reach = world_action.new_zeros((batch, events, worlds, token_count))
    reach.scatter_(
        3,
        source_index,
        normalized_route[:, None, :, None].expand(-1, events, -1, -1),
    )
    distance = initial_distance
    path_hops = torch.full(
        (batch, events),
        -1,
        dtype=torch.long,
        device=world_action.device,
    )

    transition_cost = world_action.new_full((worlds, worlds), float(world_transition_cost))
    transition_cost.fill_diagonal_(0.0)
    transition_allowed = active_authorized[:, :, None] & active_authorized[:, None, :]
    eye = torch.eye(worlds, dtype=torch.bool, device=world_action.device)
    transition_allowed = transition_allowed & ~eye[None]
    transition_capacity = torch.exp(-transition_cost).clamp(0.0, 1.0)

    state = {}

    def relax_changed(src, changed, edge_vals, op, fill, combine):
        B, E, N = src.shape
        b, e, n = changed.nonzero(as_tuple=True)
        out = src.new_full((B * E * N,), float(fill))
        if b.numel():
            vals = combine(src[b, e, n].unsqueeze(-1), edge_vals[b, n])
            idx = ((b * E + e) * N).unsqueeze(-1) + state["ft"][b, n]
            out.scatter_reduce_(0, idx.reshape(-1), vals.reshape(-1), reduce=op, include_self=True)
        return out.view(B, E, worlds, token_count)

    def relax_step(
        current_distance: torch.Tensor,
        current_reach: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, E = current_distance.shape[:2]
        N = worlds * token_count
        if "ft" not in state:
            off = torch.arange(worlds, device=edge_target.device).view(1, worlds, 1, 1) * token_count
            K = edge_target.size(-1)
            state["ft"] = (edge_target + off).reshape(B, N, K)
            state["cost"] = edge_cost.reshape(B, N, K)
            state["cap"] = edge_capacity.reshape(B, N, K)
        cd = current_distance.reshape(B, E, N)
        cr = current_reach.reshape(B, E, N)
        if "d" not in state:
            # First step. A node still at the fill value (distance == infinity, reach == 0) can only
            # contribute infinity + cost >= infinity (or min(0, cap) <= 0) when every cost and capacity
            # is finite and non-negative, so it cannot change any minimum (maximum). Otherwise relax all.
            safe = bool(torch.isfinite(state["cost"]).all() and (state["cost"] >= 0).all()
                        and torch.isfinite(state["cap"]).all() and (state["cap"] >= 0).all()
                        and torch.isfinite(cd).all() and torch.isfinite(cr).all())
            changed_d = (cd != infinity) if safe else torch.ones_like(cd, dtype=torch.bool)
            changed_r = (cr != 0.0) if safe else torch.ones_like(cr, dtype=torch.bool)
        else:
            changed_d = cd != state["d"]
            changed_r = cr != state["r"]
        state["d"], state["r"] = cd, cr

        incoming_distance = relax_changed(cd, changed_d, state["cost"], "amin", infinity, torch.add)
        next_distance = torch.minimum(current_distance, incoming_distance)

        incoming_reach = relax_changed(cr, changed_r, state["cap"], "amax", 0.0, torch.minimum)
        next_reach = torch.maximum(current_reach, incoming_reach)

        if allow_world_transitions:
            transition_distance = next_distance.unsqueeze(3) + transition_cost.view(
                1, 1, worlds, worlds, 1
            )
            transition_distance = transition_distance.masked_fill(
                ~transition_allowed[:, None, :, :, None],
                infinity,
            )
            next_distance = torch.minimum(
                next_distance,
                transition_distance.amin(dim=2),
            )
            transition_reach = torch.minimum(
                next_reach.unsqueeze(3),
                transition_capacity.view(1, 1, worlds, worlds, 1),
            )
            transition_reach = transition_reach.masked_fill(
                ~transition_allowed[:, None, :, :, None],
                0.0,
            )
            next_reach = torch.maximum(
                next_reach,
                transition_reach.amax(dim=2),
            )

        return next_distance, next_reach

    checkpoint_steps = torch.is_grad_enabled() and (
        world_action.requires_grad or world_weight.requires_grad or role_route.requires_grad
    )
    steps_executed = 0
    fixed_point_reached = False
    for step in range(int(max_steps)):
        if checkpoint_steps:
            next_distance, next_reach = checkpoint(
                relax_step,
                distance,
                reach,
                use_reentrant=False,
            )
        else:
            next_distance, next_reach = relax_step(distance, reach)
        if stop_at_fixed_point and not checkpoint_steps:
            distance_improved = bool(
                (next_distance < distance - float(fixed_point_tolerance)).any().item()
            )
            reach_improved = bool((next_reach > reach + float(fixed_point_tolerance)).any().item())
            fixed_point_reached = not (distance_improved or reach_improved)
        distance, reach = next_distance, next_reach
        steps_executed = step + 1
        target_index = event_target[:, :, None, None].expand(-1, -1, worlds, 1)
        reached = torch.gather(distance, 3, target_index).squeeze(-1).amin(dim=-1)
        newly_reached = (path_hops < 0) & (reached < 0.5 * infinity)
        path_hops = torch.where(
            newly_reached,
            torch.full_like(path_hops, step + 1),
            path_hops,
        )
        if fixed_point_reached:
            break

    target_index = event_target[:, :, None, None].expand(-1, -1, worlds, 1)
    target_distance = torch.gather(distance, 3, target_index).squeeze(-1)
    target_reach = torch.gather(reach, 3, target_index).squeeze(-1)
    hard_action = target_distance.amin(dim=-1)
    hard_gate = hard_action < 0.5 * infinity
    route_log = normalized_route[:, None, :].clamp_min(float(eps)).log()
    soft_action = -float(temperature) * torch.logsumexp(
        -target_distance.clamp(max=100.0) / float(temperature) + route_log,
        dim=-1,
    )
    continuous_hard_action = soft_action + (hard_action - soft_action).detach()
    soft_gate = target_reach.amax(dim=-1)
    path_hops = torch.where(
        hard_gate,
        path_hops,
        torch.full_like(path_hops, int(max_steps) + 1),
    )
    graph_edge_count = edge_valid.sum(dim=(-1, -2, -3)).to(world_action.dtype)
    return ProductManifoldClosure(
        soft_action=soft_action,
        hard_action=hard_action,
        continuous_hard_action=continuous_hard_action,
        soft_gate=soft_gate,
        hard_gate=hard_gate,
        path_hops=path_hops,
        graph_edge_count=graph_edge_count,
        steps_executed=steps_executed,
        fixed_point_reached=fixed_point_reached,
    )
