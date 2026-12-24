"""Replay a saved A3 reading: the decision is recomputed from its facts, without the model.

This checks the decision step only. It is not inference: nothing is read from text here.
"""
from __future__ import annotations

from .constrained_replica import constrained_replica
from .prototype_benchmark import Edge, STATE_RELATIONS

ANSWERS = ("candidate_a", "candidate_b", "abstain")
RELATION_IDS = {1: (1, 2, 0), 2: (2, 0, 1), 3: (0, 1, 2)}


def replay(reading: dict) -> dict:
    """Decision and candidate costs from the admitted events of `A3Reading.to_dict()`."""
    question, limits = reading["question"], reading["solver"]
    pair = tuple(item["position"] for item in question["candidates"])
    edges = [Edge(event["source"]["position"], event["target"]["position"], RELATION_IDS[event["relation"]["id"]],
                  event["action"], event["transmission"], event["deficit"],
                  event["terminal"] if event["target"]["position"] in pair else 1.0)
             for event in reading["events"] if event["admitted"]]
    result = constrained_replica(
        edges, question["source"]["position"], pair,
        tuple(STATE_RELATIONS[state] for state in question["boundary_states"]),
        terminal_mass_floor=limits["terminal_mass_floor"], boundary_deficit_ceiling=limits["boundary_deficit_ceiling"],
        action_margin=limits["action_margin"], max_hops=limits["max_hops"])
    return {"answer": ANSWERS[result["answer"]], "candidate_costs": list(result["candidate_valid_action"])}
