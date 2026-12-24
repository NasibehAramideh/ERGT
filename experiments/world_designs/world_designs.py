"""World designs for ERGT: how many connection laws, and which.

ERGT computes eight hand-written connection laws ("worlds") from the same pair
observables, builds one graph per law, closes the event paths over the product of
these graphs and reads the question roles through a routing over the eight world
channels. The designs below ask which world design is best when the model is
trained with it.

Every design keeps the whole geometric chain of ERGT: tokens -> psi -> pair
observables -> connection law(s) and Phi gate -> edge weight with memory ->
sparsity -> length -log w -> cone and action -> multiscale geodesic closure ->
boundary solver. Transport between neighbours is restricted, as in the main model
(`kernel_identity` in `kernels.py`). Only the connection laws, their number K and
the role-world contract change:

  world_mix1      one combined world: a learned convex combination (in logit
                  space) of the eight laws. All roles read this world.
  world_learned1  one independent world: the law is learned from data, a small
                  per-pair network on the twelve pair observables; no hand-written law.
  world_mix2      two combined worlds: a relation world (entity, relation and
                  pointer roles; the event closure runs on it) and a question world
                  (question and boundary roles), each its own learned combination.
  world_local1    control: one world whose law is token distance only
                  (exp(-|i - j| / 5)); the edge weight carries no content.

The eight-world ERGT itself is `kernel_identity` in ergt.a3.kernels.

The ERGT runtime is not edited. The world count is fixed at eight there by
two configuration checks and by the role-world contract; the model is built while
those three module constants are temporarily set for K worlds. With K = 1 the
three regularizers that only keep several worlds diverse and used (world-usage
entropy, role-routing balance, geometry diversity) are undefined; their inputs
are set to values that give zero loss, which is equivalent to removing them.

    PYTHONPATH=src:experiments/world_designs python -c "import world_designs"

Status: experimental. Not equivalent to the reference.
"""
from __future__ import annotations

import contextlib
import dataclasses

import torch
from torch import nn

from ergt.core import native_solver, physics_core
from ergt.core.native_solver import NativeGeometricBoundaryModel
from ergt.a3.kernels import KernelSwapSubstrate

ROLES = ("entity", "relation", "pointer", "question", "boundary")   # physics_core TYPED_SLOT_NAMES
DESIGNS = {
    "world_mix1": dict(worlds=1, law="mix", contract={r: (0,) for r in ROLES}),
    "world_learned1": dict(worlds=1, law="learned", contract={r: (0,) for r in ROLES}),
    "world_mix2": dict(worlds=2, law="mix", contract={"entity": (0,), "relation": (0,), "pointer": (0,),
                                                      "question": (1,), "boundary": (1,)}),
    "world_local1": dict(worlds=1, law="local", contract={r: (0,) for r in ROLES}),
}
WORLD_VARIANTS = tuple(DESIGNS)
OBSERVABLES = ("locality", "coherence", "reconstruction", "identity_overlap", "stability", "bridge",
               "gradient_fit", "order", "novelty", "density_flow", "boundary_reconstructibility",
               "density_delta")
_CLAMP = (1.0e-5, 1.0 - 1.0e-5)


def registered_laws(obs, eps: float) -> torch.Tensor:
    """The eight connection laws of the runtime `_world_potentials`, before its scale and bias."""
    locality, coherence, reconstruction = obs["locality"], obs["coherence"], obs["reconstruction"]
    stability, bridge = obs["stability"], obs["bridge"]
    return torch.stack((
        locality * obs["gradient_fit"] * stability,
        torch.sqrt(coherence * obs["identity_overlap"]).clamp_min(eps) * obs["order"],
        reconstruction * obs["boundary_reconstructibility"],
        stability * obs["identity_overlap"] * (0.5 + 0.5 * locality),
        bridge * torch.maximum(coherence, obs["identity_overlap"]) * reconstruction,
        obs["density_delta"] * stability,
        obs["novelty"] * (0.5 + 0.5 * bridge),
        obs["density_flow"] * (0.5 + 0.5 * coherence),
    ), dim=1)


class WorldDesignSubstrate(KernelSwapSubstrate):
    """Restricted-transport ERGT substrate with K worlds and a design-specific law."""

    def __init__(self, config, design: str) -> None:
        super().__init__(config, "identity")
        self.design = design
        spec = DESIGNS[design]
        if spec["worlds"] != config.n_worlds:
            raise ValueError("substrate world count does not match the design")
        if spec["law"] == "mix":
            self.law_mix = nn.Parameter(torch.zeros(config.n_worlds, 8))
        elif spec["law"] == "learned":
            self.law_net = nn.Sequential(nn.Linear(len(OBSERVABLES), 16), nn.SiLU(), nn.Linear(16, 1))

    def _world_potentials(self, obs):
        law = DESIGNS[self.design]["law"]
        if law == "mix":
            logits = torch.logit(registered_laws(obs, self.config.eps).clamp(*_CLAMP))      # [B, 8, T, T]
            weights = torch.softmax(self.law_mix, dim=-1)                                     # [K, 8]
            z = torch.einsum("kl,bltu->bktu", weights, logits)
        elif law == "learned":
            features = torch.stack([obs[name] for name in OBSERVABLES], dim=-1)               # [B, T, T, 12]
            z = self.law_net(features).squeeze(-1).unsqueeze(1)                               # [B, 1, T, T]
        else:
            z = torch.logit(obs["locality"].clamp(*_CLAMP)).unsqueeze(1)
        scale = self.world_log_scale.exp().view(1, -1, 1, 1)
        bias = self.world_bias.view(1, -1, 1, 1)
        return torch.sigmoid(scale * z + bias)


_NEUTRAL_SINGLE_WORLD = {          # value at which each multi-world regularizer is exactly zero
    "world_usage_entropy": 1.0, "base_world_usage_entropy": 1.0,
    "world_geometry_diversity": 1.0, "base_world_geometry_diversity": 1.0,
    "program_world_usage_entropy": 1.0, "program_world_geometry_diversity": 1.0,
    "role_route_entropy": 1.0, "functional_world_usage_max": 0.45,
    "functional_world_usage_min": 1.0, "functional_world_usage_entropy": 1.0,
}


class WorldDesignModel(NativeGeometricBoundaryModel):
    def _forward_from_internal_state(self, *args, **kwargs):
        outputs = super()._forward_from_internal_state(*args, **kwargs)
        if self.config.n_worlds == 1:
            reference = outputs["native_answer_logits"]
            for key, value in _NEUTRAL_SINGLE_WORLD.items():
                if key in outputs:
                    outputs[key] = reference.new_tensor(value)
        return outputs


@contextlib.contextmanager
def _world_constants(worlds: int, contract: dict):
    names = tuple(f"world_{i}" for i in range(worlds))
    saved = (physics_core.WORLD_NAMES, native_solver.WORLD_NAMES, physics_core.ROLE_WORLD_ASSIGNMENTS)
    physics_core.WORLD_NAMES, native_solver.WORLD_NAMES = names, names
    physics_core.ROLE_WORLD_ASSIGNMENTS = contract
    try:
        yield
    finally:
        physics_core.WORLD_NAMES, native_solver.WORLD_NAMES, physics_core.ROLE_WORLD_ASSIGNMENTS = saved


def build_world_model(config, design: str):
    spec = DESIGNS[design]
    with _world_constants(spec["worlds"], spec["contract"]):
        world_config = dataclasses.replace(config, n_worlds=spec["worlds"])
        model = WorldDesignModel(world_config)
        model.substrate = WorldDesignSubstrate(model.substrate.config, design)
    model.variant = design
    return model
