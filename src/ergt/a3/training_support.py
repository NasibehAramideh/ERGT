"""Loss assembly, fixed training probes and suffix augmentation for the A3 trainer."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import torch

from .seed_config import validate_seed
from .role_supervision_floor import apply_role_floor, role_coefficient, validate_role_resume
from .event_readiness_metrics import event_readiness_rows
from .field_supervision_floor import (apply_field_floor, validate_field_resume, coefficients,
    probe_field_counts, finalize_counts, COUNTS, METRICS, COEFFICIENT_FIELDS)
from ..core.matched_data import collate_matched_topology_examples
from ..core.fair_data_v9 import append_training_distractors
from ..core.native_solver import (
    native_geometric_training_loss,
    hard_solutions_from_outputs,
)

PROBE_COMPONENTS = (
    "relation_loss", "event_relation_loss", "event_source_loss", "event_target_loss",
    "endpoint_loss", "role_post_source_loss", "role_post_candidate_loss", "role_objective_delta_loss",
    "physical_action_loss", "physical_effective_action_loss",
    "physical_transmission_loss", "physical_boundary_deficit_loss",
    "event_chain_binding_loss", "multiscale_chain_support_loss",
    "boundary_loss", "boundary_token_loss",
    "boundary_supervision_extra_loss", "field_supervision_extra_loss",
    "registered_measurement_margin_loss",
)
BOUNDARY_PROBE_FIELDS = tuple(
    f"boundary_{side}_state_{state}_{metric}"
    for side in ("a", "b") for state in range(3)
    for metric in ("n", "correct", "accuracy")
)
PROBE_FIELDS = (
    "step", "cohort", "n", "teacher_weight", "boundary_teacher_floor",
    "boundary_loss_coefficient", "field_teacher_floor", "role_floor", "role_ce_coefficient", *COEFFICIENT_FIELDS,
    *METRICS, "accuracy", "abstain_rate",
    "answer_loss", "total_loss", "program_event_recall", *PROBE_COMPONENTS, *BOUNDARY_PROBE_FIELDS,
)


def boundary_probe_metrics(counts, correct):
    return {f"boundary_{side}_state_{state}_{metric}": value
            for index, side in enumerate(("a", "b")) for state in range(3)
            for metric, value in (
                ("n", counts[index][state]), ("correct", correct[index][state]),
                ("accuracy", correct[index][state] / counts[index][state]
                 if counts[index][state] else None))}


def teacher_weight_at(step: int, total_steps: int) -> float:
    """Full teacher for 300 steps, then linearly taper to zero at the end."""
    if step <= 300 or total_steps <= 300:
        return 1.0
    return max(0.0, (total_steps - step) / (total_steps - 300))


def fixed_probe_cohorts(examples, size: int = 64, *, seed):
    """Deterministic train-only probes, balanced across 16 strata per cohort."""
    validate_seed(seed)
    if size < 1:
        raise ValueError("probe size must be positive")
    cohorts = {"supported_bypass_0": [], "supported_bypass_1": [], "unsupported_mixed": []}
    for example in examples:
        meta = example.base.metadata
        if example.answer_id == 2:
            cohorts["unsupported_mixed"].append(example)
        elif meta["bypass"]:
            cohorts["supported_bypass_1"].append(example)
        else:
            cohorts["supported_bypass_0"].append(example)
    selected = {}
    for cohort, population in cohorts.items():
        strata = {}
        for example in population:
            meta = example.base.metadata
            mechanism = meta["scenario"] if cohort == "unsupported_mixed" else meta["scenario"]
            strata.setdefault((mechanism, meta["hops"]), []).append(example)
        if len(strata) != 16:
            raise ValueError(f"expected 16 train strata for {cohort}, found {len(strata)}")
        keys = sorted(strata)
        for key in keys:
            strata[key].sort(key=lambda item: item.example_id)
            random.Random(f"{seed}:{cohort}:{key}").shuffle(strata[key])
        ordered = []
        for index in range(max(map(len, strata.values()))):
            ordered.extend(strata[key][index] for key in keys if index < len(strata[key]))
        if len(ordered) < size:
            raise ValueError(f"only {len(ordered)} rows available for {cohort}")
        selected[cohort] = tuple(ordered[:size])
    return selected


def apply_boundary_floor(loss, parts, teacher_weight, boundary_teacher_floor):
    """Raise only the two direct boundary CE coefficients above teacher/6."""
    if not 0 <= boundary_teacher_floor <= 1:
        raise ValueError("boundary teacher floor must be in [0, 1]")
    extra_coefficient = max(0.0, boundary_teacher_floor - teacher_weight) / 6.0
    extra = extra_coefficient * (parts["boundary_loss"] + parts["boundary_token_loss"])
    total = loss + extra if extra_coefficient else loss
    return total, {**parts, "total_loss": total, "boundary_supervision_extra_loss": extra}


def validate_boundary_resume(state, boundary_teacher_floor):
    if float(state.get("boundary_teacher_floor", 0.0)) != boundary_teacher_floor:
        raise ValueError("checkpoint boundary teacher floor mismatch; use a new run directory")


def loss_parts(model, examples, tokenizer, device, *, teacher_weight: float,
               boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    batch = collate_matched_topology_examples(examples, tokenizer).to(device)
    outputs = model(**batch.model_inputs())
    loss, parts = native_geometric_training_loss(
        outputs, batch, config=model.config, teacher_weight=teacher_weight, answer_weight=answer_weight,
    )
    loss, parts = apply_boundary_floor(loss, parts, teacher_weight, boundary_teacher_floor)
    loss, parts = apply_field_floor(loss, parts, teacher_weight, field_teacher_floor)
    loss, parts = apply_role_floor(loss, parts, outputs, batch.base.supervision, teacher_weight, role_floor)
    return loss, parts, outputs, batch


def probe(model, examples, tokenizer, device, *, teacher_weight: float, batch_size: int = 4,
          boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    model.eval()
    with torch.no_grad():
        sums = {name: 0.0 for name in ("total_loss", "answer_loss", *PROBE_COMPONENTS)}
        correct = abstained = 0
        recall_sum = 0.0
        field_counts = dict.fromkeys(COUNTS, 0)
        boundary_n = [[0] * 3 for _ in range(2)]
        boundary_correct = [[0] * 3 for _ in range(2)]
        for offset in range(0, len(examples), batch_size):
            group = examples[offset:offset + batch_size]
            loss, parts, outputs, _batch = loss_parts(
                model, group, tokenizer, device, teacher_weight=teacher_weight,
                boundary_teacher_floor=boundary_teacher_floor, field_teacher_floor=field_teacher_floor, role_floor=role_floor, answer_weight=answer_weight,
            )
            counts = probe_field_counts(outputs, _batch, group, model.config.eps)
            for key, value in counts.items():
                field_counts[key] += value
            native, _generic = hard_solutions_from_outputs(outputs, model.config)
            recall_sum += sum(row["program_event_recall"] for row in event_readiness_rows(outputs, _batch, model.config))
            predictions = native.answer_ids.tolist()
            boundary_predictions = outputs["boundary_logits"].argmax(-1).tolist()
            for predicted, example in zip(boundary_predictions, group):
                for side, gold in enumerate(example.base.boundary_labels):
                    boundary_n[side][gold] += 1
                    boundary_correct[side][gold] += predicted[side] == gold
            correct += sum(int(prediction == example.answer_id)
                           for prediction, example in zip(predictions, group))
            abstained += sum(int(prediction == 2) for prediction in predictions)
            sums["total_loss"] += float(loss) * len(group)
            for name in ("answer_loss", *PROBE_COMPONENTS):
                value = ((parts["event_source_loss"] + parts["event_target_loss"]) / 2
                         if name == "endpoint_loss" else parts[name])
                sums[name] += float(value) * len(group)
    n = len(examples)
    return {"n": n, "accuracy": correct / n, "abstain_rate": abstained / n,
            "program_event_recall": recall_sum / n, **finalize_counts(field_counts),
            **boundary_probe_metrics(boundary_n, boundary_correct),
            **{name: value / n for name, value in sums.items()}}


def append_probe_csv(path: Path, step: int, cohorts, model, tokenizer, device,
                     teacher_weight: float, boundary_teacher_floor: float = 0.0, field_teacher_floor: float = 0.0, role_floor: float = 0.0, answer_weight: float = 1.0):
    # Old runs have no per-class probe metrics. Preserve their observations,
    # leaving newly added historical cells blank rather than inventing values.
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
            old_rows = list(reader)
        if columns != PROBE_FIELDS:
            if not set(columns).issubset(PROBE_FIELDS):
                raise ValueError("unrecognized probe CSV schema")
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
                writer.writeheader()
                writer.writerows(old_rows)
    rows = []
    for name, examples in cohorts.items():
        metrics = probe(model, examples, tokenizer, device, teacher_weight=teacher_weight,
                        boundary_teacher_floor=boundary_teacher_floor, field_teacher_floor=field_teacher_floor, role_floor=role_floor, answer_weight=answer_weight)
        rows.append({"step": step, "cohort": name, "teacher_weight": teacher_weight,
                     "boundary_teacher_floor": boundary_teacher_floor,
                     "role_floor": role_floor, "role_ce_coefficient": role_coefficient(teacher_weight, role_floor) if role_floor else 0.,
                     "field_teacher_floor": field_teacher_floor, **coefficients(teacher_weight, field_teacher_floor),
                     "boundary_loss_coefficient": max(teacher_weight, boundary_teacher_floor) / 6,
                     **metrics})
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)
    return {row["cohort"]: {key: row[key] for key in PROBE_FIELDS if key not in ("step", "cohort")}
            for row in rows}


def reconcile_histories(log_path: Path, csv_path: Path, checkpoint_step: int):
    """Drop writes made after the last durable checkpoint before resuming."""
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if int(json.loads(line)["step"]) <= checkpoint_step]
        if len(kept) != len(lines):
            log_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        kept = [row for row in rows if int(row["step"]) <= checkpoint_step]
        if len(kept) != len(rows):
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=PROBE_FIELDS)
                writer.writeheader()
                writer.writerows(kept)


def training_suffix(example, policy, rng, tokenizer):
    """Augment a canonical training row; separate RNG preserves row sampling."""
    if example.base.split != "train":
        raise ValueError("training suffix policy is train-only")
    if policy not in ("fixed16", "uniform0_32"):
        raise ValueError("unknown suffix policy")
    length = 16 if policy == "fixed16" else rng.randrange(33)
    result = append_training_distractors((example,), length)[0]
    if len(result.tokens) > 760:
        raise ValueError("training suffix exceeds 760 tokens")
    if any(token not in tokenizer.token_to_id for token in result.tokens[len(example.tokens):]):
        raise ValueError("suffix token absent from train tokenizer")
    return result, length


def validate_suffix_resume(state, policy):
    if state.get("suffix_policy", "fixed16") != policy:
        raise ValueError("checkpoint suffix policy mismatch; use a new run directory")
    if policy == "uniform0_32" and "suffix_rng" not in state:
        raise ValueError("checkpoint missing suffix RNG state")
