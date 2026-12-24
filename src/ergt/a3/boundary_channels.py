"""Decomposition of the boundary readout, used by the training probes."""
import torch


def channel_values(outputs, valid_token_mask, examples, eps):
    """Reconstruct the boundary readout's routed token term.

    final_logits = routed_token_logits + boundary_head(context). The context
    contribution below is recovered by subtraction; it is not a probability.
    """
    token = outputs["boundary_token_logits"]
    probability = outputs["question_role_logits"].softmax(-1)
    positions = torch.tensor([[example.tokens.index(role) for role in ("boundary_a", "boundary_b")]
                             for example in examples], device=token.device)
    local = token.gather(1, positions.unsqueeze(-1).expand(-1, -1, 3))
    routed, peaks, masses = [], [], []
    for side, role_id in enumerate((3, 5)):
        weight = probability[..., role_id] * valid_token_mask.to(probability.dtype)
        normalized = weight / weight.sum(-1, keepdim=True).clamp_min(eps)
        routed.append(torch.einsum("bt,btr->br", normalized, token))
        peaks.append(weight.argmax(-1))
        masses.append(normalized.gather(1, positions[:, side:side + 1]).squeeze(1))
    routed = torch.stack(routed, dim=1)
    return {
        "local": local, "routed": routed, "final": outputs["boundary_logits"],
        "context_residual": outputs["boundary_logits"] - routed,
        "marker_position": positions, "routing_peak": torch.stack(peaks, 1),
        "marker_mass": torch.stack(masses, 1),
    }
