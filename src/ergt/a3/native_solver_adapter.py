"""Relation mapping and two cheap controls for the A3 benchmark."""
from __future__ import annotations

from collections import defaultdict

from .prototype_benchmark import Edge

A3_TO_Z3 = {(0, 1, 2): (3, 0), (1, 2, 0): (1, 1), (2, 0, 1): (2, 2)}


def cost_token_rule(edges: list[Edge], source: str, candidates: tuple[str, str]) -> int:
    """Pick the candidate with the least action cost; ignore all other fields."""
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge.source].append(edge)
    best = [float("inf"), float("inf")]
    stack = [(source, 0, frozenset((source,)))]
    while stack:
        node, action, visited = stack.pop()
        if node in candidates:
            side = candidates.index(node)
            best[side] = min(best[side], action)
            continue
        for edge in outgoing[node]:
            if edge.target not in visited:
                stack.append((edge.target, action + edge.action, visited | {edge.target}))
    return 2 if best[0] == best[1] else (0 if best[0] < best[1] else 1)


def shortcut_rule_branch(raw_text: str) -> dict:
    """Explain which unchanged shortcut_audit.predict branch returned an answer."""
    tokens = raw_text.split()
    names = tokens[1:tokens.index(";")]
    half = (len(names) - 1) // 2
    facts = tokens[tokens.index("facts") + 1:tokens.index("query")]
    abnormal = []
    for offset in range(0, len(facts), 9):
        event = facts[offset:offset + 9]
        if tuple(event[3:8]) != (
            "action_1", "cone_open", "transport_100", "deficit_0", "terminal_100"
        ):
            abnormal.append({
                "target": event[2],
                "header_half": 0 if names.index(event[2]) <= half else 1,
                "condition_tokens": event[3:8],
            })
    sides = sorted({item["header_half"] for item in abnormal})
    return {
        "rule_branch_fired": f"one_abnormal_header_half_{sides[0]}" if len(sides) == 1 else None,
        "abnormal_event_count": len(abnormal), "abnormal_sides": sides,
        "abnormal_events": abnormal,
    }
