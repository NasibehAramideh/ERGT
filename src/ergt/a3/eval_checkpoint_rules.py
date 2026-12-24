"""Row-level evaluation: decisions, field matches and abstention causes for one model."""

from __future__ import annotations


import json
from collections import Counter, defaultdict

import torch

from .a3_decision_rules import decide_both, predicted_graph, single_path_gold
from .prototype_benchmark import IDENTITY, compose
from ..core.matched_data import collate_matched_topology_examples
from ..core.native_solver import (
    oracle_solutions_from_batch,
)

CSV_FIELDS = (
    "cohort", "example_id", "scenario", "hops", "bypass", "gold_answer",
    "pred_original", "pred_single_path", "gold_original", "gold_single_path",
    "pred_original_abstain_cause", "pred_single_path_abstain_cause",
    "pred_original_candidate_a_blockers", "pred_original_candidate_b_blockers",
    "pred_single_path_candidate_a_blockers", "pred_single_path_candidate_b_blockers",
    "gold_original_abstain_cause", "gold_single_path_abstain_cause",
    "n_gold_edges", "n_scored_edges", "n_missing_edges", "n_extra_edges",
    "n_endpoint_errors", "abstained_supported_missing_or_extra",
    "cost_tie_false_accept_rules", "pred_original_candidate_actions",
    "pred_single_path_candidate_actions", "gold_original_candidate_actions",
    "gold_single_path_candidate_actions",
    "n_action_compared", "action_absolute_error_sum",
    "relation_correct", "action_correct", "transmission_correct",
    "deficit_correct", "endpoint_correct", "all_edges_correct",
    "pred_roles", "gold_roles", "source_correct", "candidates_correct",
    "boundaries_correct", "role_contract_complete", "n_cone_errors",
    "n_world_gate_rejected_gold", "n_admissibility_errors", "n_terminal_errors",
    "n_candidate_terminal_errors", "gate_terminal_details",
    "pred_candidate_payload", "pred_candidate_deficit", "pred_candidate_supported",
    "group_id", "boundary_oracle_original", "boundary_oracle_single_path",
    "boundary_oracle_original_transition", "boundary_oracle_single_path_transition",
)
DECISION_COLUMNS = ("pred_original", "pred_single_path", "gold_original", "gold_single_path")


def with_gold_boundaries(outputs, examples):
    """Diagnostic intervention after inference; preserve every other field.

    These labels are oracle information and must never be used as model scores
    or passed back into training. Neither outputs nor model state is mutated.
    """
    logits = outputs["boundary_logits"]
    labels = torch.tensor([example.base.boundary_labels for example in examples],
                          device=logits.device, dtype=torch.long)
    if logits.shape != (len(examples), 2, 3):
        raise ValueError("boundary_logits must have shape [batch, 2, 3]")
    replaced = torch.zeros_like(logits).scatter_(-1, labels.unsqueeze(-1), 1.0)
    return {**outputs, "boundary_logits": replaced}


def boundary_transition(before, after, gold):
    # Abstention takes precedence so correct unsupported abstentions remain
    # explicitly visible as abstain_to_abstain.
    old = "abstain" if before == 2 else ("correct" if before == gold else "wrong")
    new = "abstain" if after == 2 else ("correct" if after == gold else "wrong")
    return f"{old}_to_{new}"




def abstain_cause(answer: int, supported, actions, margin: float) -> str:
    """Classify each actual abstention using that rule's candidate values."""
    if answer != 2:
        return ""
    if not any(supported):
        return "both_candidates_unsupported"
    if all(supported) and all(action is not None for action in actions):
        if abs(float(actions[0]) - float(actions[1])) < margin:
            return "tie_within_action_margin"
    return "other"


def candidate_blockers(graph, side: int, payload: float, deficit: float,
                       config) -> str:
    """Explain a candidate's lack of support on the decoded predicted graph.

    More than one physical threshold may fail; the pipe-separated result keeps
    both reasons. Reachability uses the same A3 composition as the decision rule.
    """
    edges, source, candidates, boundaries = graph
    target, boundary = candidates[side], boundaries[side]
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    frontier = {(source, IDENTITY)}
    has_path = typed_path = False
    for _ in range(config.max_hops + 1):
        for node, register in frontier:
            if node == target:
                has_path = True
                typed_path |= register == boundary
        if typed_path:
            break
        frontier = {(edge.target, compose(register, edge.relation))
                    for node, register in frontier for edge in outgoing[node]}
        if not frontier:
            break
    if not has_path:
        return "no_predicted_path"
    if not typed_path:
        return "register_never_equals_boundary"
    blockers = []
    if payload < config.terminal_mass_floor - 1e-6:
        blockers.append("payload_below_0.5")
    if deficit > config.boundary_deficit_ceiling + 1e-6:
        blockers.append("deficit_above_1")
    if not blockers:
        blockers.append("other")
    return "|".join(blockers)


def field_matches(outputs, row: int, example, config):
    """Match selected slots to gold anchors; penalize missing/extra active slots.

    Exact physical matches use the registered hard resolution consumed by the
    solver: action lattice, transmission full/attenuated, deficit clear/over.
    Thus a gold transport_30 is compared with the registered attenuated level,
    rather than with a continuous probability that can never equal 0.30 exactly.
    """
    selected = outputs["selected_event_indices"][row].tolist()
    presence = outputs["event_presence"][row]
    relation_full = torch.cat(((1.0 - presence).unsqueeze(-1),
                               outputs["event_relation_probability"][row]), dim=-1)
    relation = relation_full.argmax(dim=-1).tolist()
    active = {slot for slot, rel in enumerate(relation)
              if rel > 0 and float(presence[slot]) >= config.event_presence_floor}
    by_anchor = defaultdict(list)
    for slot, anchor in enumerate(selected):
        by_anchor[int(anchor)].append(slot)
    used = set()
    counts = Counter({key: 0 for key in ("relation", "action", "transmission", "deficit", "endpoint")})
    missing = 0
    action_abs_error = 0.0
    n_action_compared = 0
    endpoint_errors = 0
    all_correct = True
    for typed, gold in zip(example.base.edges, example.physical_edges):
        slots = by_anchor.get(gold.event_anchor_position, ())
        if not slots:
            missing += 1
            all_correct = False
            continue
        slot = max(slots, key=lambda index: float(presence[index]))
        if slot not in active:
            missing += 1
            all_correct = False
            continue
        used.add(slot)
        expected_transport = (1.0 if gold.transmission >= config.transmission_floor
                              else config.attenuated_mass_level)
        expected_deficit = (0.0 if gold.boundary_deficit <= config.boundary_deficit_ceiling
                            else 2.0 * config.boundary_deficit_ceiling)
        action_error = abs(float(outputs["event_hard_action"][row, slot]) - gold.action_cost)
        action_abs_error += action_error
        n_action_compared += 1
        hits = {
            "relation": relation[slot] == typed.relation_id,
            "action": action_error <= 1e-4,
            "transmission": abs(float(outputs["event_measured_transmission_pair"][row, slot])
                                - expected_transport) <= 1e-4,
            "deficit": abs(float(outputs["event_measured_boundary_deficit_pair"][row, slot])
                           - expected_deficit) <= 1e-4,
            "endpoint": (int(outputs["event_source_index"][row, slot]) == typed.source_position
                         and int(outputs["event_target_index"][row, slot]) == typed.target_position),
        }
        counts.update(key for key, hit in hits.items() if hit)
        endpoint_errors += not hits["endpoint"]
        all_correct &= all(hits.values())
    extra = len(active - used)
    all_correct &= extra == 0 and missing == 0
    return {
        "n_gold_edges": len(example.physical_edges),
        "n_scored_edges": len(example.physical_edges) + extra,
        "n_missing_edges": missing, "n_extra_edges": extra,
        "n_endpoint_errors": endpoint_errors,
        "n_action_compared": n_action_compared,
        "action_absolute_error_sum": action_abs_error,
        **{f"{key}_correct": counts[key] for key in counts},
        "all_edges_correct": int(all_correct),
    }


def solver_input_diagnostics(outputs, row: int, example, config):
    """Audit query roles and gates omitted from the original edge exact metric.

    World gates have no numerical gold target: report closed world gates on
    gold-admissible edges. Terminal comparisons use actual gold capacities.
    Gate/error counts are per gold anchor; absent anchors are counted by
    field_matches. JSON details retain each selected slot and all gate values.
    """
    base = example.base
    pred_roles = {
        "source": int(outputs["source_logits"][row].argmax(-1)),
        "candidates": outputs["candidate_logits"][row].argmax(-1).tolist(),
        "boundaries": outputs["boundary_logits"][row].argmax(-1).tolist(),
    }
    gold_roles = {"source": base.source_position,
                  "candidates": list(base.candidate_positions),
                  "boundaries": list(base.boundary_labels)}
    presence = outputs["event_presence"]
    relation = torch.cat(((1 - presence).unsqueeze(-1),
                          outputs["event_relation_probability"]), dim=-1).argmax(-1)
    present = (presence >= config.event_presence_floor) & (relation > 0)
    # Broadcast exactly as hard_solutions_from_outputs does, including a scalar
    # role_contract_complete flag shared across the model output.
    role_mask = torch.broadcast_to(outputs["role_contract_complete"].bool(), present.shape)
    admissible = present & (outputs["event_world_gate"] > 0)
    admissible &= (outputs["event_cone"] >= .5) & role_mask
    by_anchor = defaultdict(list)
    for slot, anchor in enumerate(outputs["selected_event_indices"][row].tolist()):
        by_anchor[anchor].append(slot)
    counts = dict.fromkeys(("n_cone_errors", "n_world_gate_rejected_gold",
                           "n_admissibility_errors", "n_terminal_errors",
                           "n_candidate_terminal_errors"), 0)
    details = []
    for typed, physical in zip(base.edges, example.physical_edges):
        slots = by_anchor.get(physical.event_anchor_position, [])
        for slot in slots:
            cone = float(outputs["event_cone"][row, slot])
            world = float(outputs["event_world_gate"][row, slot])
            terminal = float(outputs["event_measured_terminal_mass_pair"][row, slot])
            details.append({
                "anchor": physical.event_anchor_position, "slot": slot,
                "present": bool(present[row, slot]), "cone": cone,
                "gold_cone_open": bool(physical.cone_admissible), "world_gate": world,
                "role_complete": bool(role_mask[row, slot]),
                "admissible": bool(admissible[row, slot]),
                "terminal": terminal, "gold_terminal": physical.terminal_capacity,
                "gold_candidate_incoming": typed.target_position in base.candidate_positions,
                "pred_candidate_incoming": int(outputs["event_target_index"][row, slot]) in pred_roles["candidates"],
            })
        if not slots:
            continue
        slot = max(slots, key=lambda i: float(presence[row, i]))
        cone_open = float(outputs["event_cone"][row, slot]) >= .5
        terminal_error = abs(float(outputs["event_measured_terminal_mass_pair"][row, slot])
                             - physical.terminal_capacity) > 1e-4
        counts["n_cone_errors"] += cone_open != bool(physical.cone_admissible)
        counts["n_world_gate_rejected_gold"] += (bool(physical.cone_admissible)
                                                 and float(outputs["event_world_gate"][row, slot]) <= 0)
        counts["n_admissibility_errors"] += bool(admissible[row, slot]) != bool(physical.cone_admissible)
        counts["n_terminal_errors"] += terminal_error
        counts["n_candidate_terminal_errors"] += terminal_error and typed.target_position in base.candidate_positions
    return {
        "pred_roles": json.dumps(pred_roles), "gold_roles": json.dumps(gold_roles),
        "source_correct": int(pred_roles["source"] == gold_roles["source"]),
        "candidates_correct": int(pred_roles["candidates"] == gold_roles["candidates"]),
        "boundaries_correct": int(pred_roles["boundaries"] == gold_roles["boundaries"]),
        "role_contract_complete": int(role_mask[row].all()),
        **counts, "gate_terminal_details": json.dumps(details),
    }


def evaluate_group(model, tokenizer, examples, cohort: str, device, batch_size: int):
    records = []
    config = model.config
    for offset in range(0, len(examples), batch_size):
        group = examples[offset:offset + batch_size]
        batch = collate_matched_topology_examples(group, tokenizer).to(device)
        with torch.inference_mode():
            outputs = model(**batch.model_inputs())
            predicted = decide_both(outputs, config)
            boundary_oracle = decide_both(with_gold_boundaries(outputs, group), config)
            oracle, _generic = oracle_solutions_from_batch(batch, config)
        for row, example in enumerate(group):
            gold_path = single_path_gold(example, config)
            if gold_path["answer"] != example.answer_id:
                raise AssertionError(f"gold single-path mismatch: {example.example_id}")
            pred_original = predicted.original[row]
            pred_path = predicted.path_consistent[row]
            gold_original = int(oracle.answer_ids[row])
            gold_single = gold_path["answer"]
            pred_path_costs = predicted.path_candidate_valid_action[row]
            gold_path_costs = gold_path["candidate_valid_action"]
            metadata = example.base.metadata
            match = field_matches(outputs, row, example, config)
            supported = example.answer_id in (0, 1)
            original_cause = abstain_cause(
                pred_original, predicted.original_candidate_supported[row],
                predicted.original_candidate_action[row], config.action_margin)
            path_cause = abstain_cause(
                pred_path, tuple(value is not None for value in pred_path_costs),
                pred_path_costs, config.action_margin)
            graph = (predicted_graph(outputs, config, row) if supported and
                     "both_candidates_unsupported" in (original_cause, path_cause) else None)
            blockers = [candidate_blockers(
                graph, side, predicted.original_candidate_payload[row][side],
                predicted.original_candidate_deficit[row][side], config)
                for side in (0, 1)] if graph is not None else ["", ""]
            cost_tie_false_accept_rules = "|".join(
                rule for rule, answer in (("original", pred_original), ("single_path", pred_path))
                if metadata["scenario"] == "unsupported_cost_tie" and answer in (0, 1))
            records.append({
                "cohort": cohort, "example_id": example.example_id,
                "group_id": metadata["group_id"],
                "boundary_oracle_original": boundary_oracle.original[row],
                "boundary_oracle_single_path": boundary_oracle.path_consistent[row],
                "boundary_oracle_original_transition": boundary_transition(
                    pred_original, boundary_oracle.original[row], example.answer_id),
                "boundary_oracle_single_path_transition": boundary_transition(
                    pred_path, boundary_oracle.path_consistent[row], example.answer_id),
                "scenario": metadata["scenario"], "hops": metadata["hops"],
                "bypass": int(metadata["bypass"]), "gold_answer": example.answer_id,
                "pred_original": pred_original, "pred_single_path": pred_path,
                "gold_original": gold_original, "gold_single_path": gold_single,
                "pred_original_abstain_cause": original_cause,
                "pred_single_path_abstain_cause": path_cause,
                "pred_original_candidate_a_blockers": blockers[0] if original_cause == "both_candidates_unsupported" else "",
                "pred_original_candidate_b_blockers": blockers[1] if original_cause == "both_candidates_unsupported" else "",
                "pred_single_path_candidate_a_blockers": blockers[0] if path_cause == "both_candidates_unsupported" else "",
                "pred_single_path_candidate_b_blockers": blockers[1] if path_cause == "both_candidates_unsupported" else "",
                "gold_original_abstain_cause": abstain_cause(
                    gold_original, oracle.candidate_supported[row].tolist(),
                    oracle.candidate_action[row].tolist(), config.action_margin),
                "gold_single_path_abstain_cause": abstain_cause(
                    gold_single, tuple(value is not None for value in gold_path_costs),
                    gold_path_costs, config.action_margin),
                "abstained_supported_missing_or_extra": int(
                    supported and (pred_original == 2 or pred_path == 2)
                    and (match["n_missing_edges"] > 0 or match["n_extra_edges"] > 0)),
                "cost_tie_false_accept_rules": cost_tie_false_accept_rules,
                "pred_original_candidate_actions": json.dumps(predicted.original_candidate_action[row]) if cost_tie_false_accept_rules else "",
                "pred_single_path_candidate_actions": json.dumps(pred_path_costs) if cost_tie_false_accept_rules else "",
                "gold_original_candidate_actions": json.dumps(oracle.candidate_action[row].tolist()) if cost_tie_false_accept_rules else "",
                "gold_single_path_candidate_actions": json.dumps(gold_path_costs) if cost_tie_false_accept_rules else "",
                "pred_candidate_payload": json.dumps(predicted.original_candidate_payload[row]),
                "pred_candidate_deficit": json.dumps(predicted.original_candidate_deficit[row]),
                "pred_candidate_supported": json.dumps(predicted.original_candidate_supported[row]),
                **solver_input_diagnostics(outputs, row, example, config),
                **match,
            })
    return records
