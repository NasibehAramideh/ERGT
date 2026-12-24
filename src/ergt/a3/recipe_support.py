"""Gradient accumulation and the zero-recall stop used by the trainer."""
import json
import math
from pathlib import Path

import torch


def accumulated_backward(groups, loss_fn):
    """Mean microbatch objectives; caller zeros, clips, steps once per call.

    Exact full-batch equivalence only for separable equal-weight example losses.
    ERGT batch reductions/padding make its 4x2 objective potentially different
    from one physical batch of 8; this helper does not claim otherwise.
    """
    if not groups or len({len(g) for g in groups}) != 1 or not len(groups[0]):
        raise ValueError("Nonempty equal-sized microbatches required")
    means = {}
    for group in groups:
        loss, parts = loss_fn(group)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite microbatch loss")
        (loss / len(groups)).backward()
        for key, value in parts.items():
            if key.endswith("loss"):
                means[key] = means.get(key, 0.) + float(value.detach()) / len(groups)
    return means


def record_zero_recall_abort(out, *, step, target_step, probes, seed):
    """Abort iff all three nonempty fixed train cohorts have exactly zero recall."""
    if not target_step or step != target_step:
        return None
    expected = {"supported_bypass_0", "supported_bypass_1", "unsupported_mixed"}
    if set(probes) != expected:
        raise ValueError("Abort requires all three fixed train probes")
    values = {k: float(v["program_event_recall"]) for k,v in probes.items()}
    if any(v["n"] <= 0 for v in probes.values()) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values.values()):
        raise ValueError("Invalid train probe recall")
    if any(x != 0 for x in values.values()):
        return None
    record = dict(status="aborted_zero_train_recall", seed=seed, step=step,
                  program_event_recall=values, splits_used=["train"],
                  final_checkpoint_eligible=False)
    path = Path(out) / "early_abort.json"
    path.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    return record
