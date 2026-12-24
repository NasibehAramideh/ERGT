"""A second, separately written path-consistent solver, and one-token fact edits.

Explicit walk enumeration; used to replay decisions from a list of facts. No model is needed.
"""
from __future__ import annotations

from collections import defaultdict

from .prototype_benchmark import IDENTITY, compose

INF = float("inf")


def reference_solve(edges, source, pair, boundaries, *, max_hops, mass_floor, deficit_ceiling, margin,
                    budget=2_000_000):
    """Path-consistent solver by explicit enumeration of walks (candidates absorbing)."""
    names = {source, *pair, *(n for e in edges for n in (e.source, e.target))}
    limit = min(int(max_hops), len(names) - 1)
    out = defaultdict(list)
    for edge in edges:
        out[edge.source].append(edge)
    costs = [INF, INF]
    stack = [(source, IDENTITY, 0.0, 1.0, 0.0, 0)]
    expanded = 0
    while stack:
        node, relation, action, mass, deficit, depth = stack.pop()
        if depth > 0 and node in pair:
            for side in (0, 1):
                if (pair[side] == node and relation == boundaries[side] and mass >= mass_floor - 1e-9
                        and deficit <= deficit_ceiling + 1e-9):
                    costs[side] = min(costs[side], action)
            continue
        if depth == limit:
            continue
        for edge in out[node]:
            expanded += 1
            if expanded > budget:
                return {"answer": None, "costs": costs, "budget_exceeded": True}
            stack.append((edge.target, compose(edge.relation, relation), action + edge.action,
                          mass * edge.transmission * edge.terminal, deficit + edge.deficit, depth + 1))
    if costs[0] == costs[1] or (costs[0] < INF and costs[1] < INF and abs(costs[0] - costs[1]) < margin):
        answer = 2
    else:
        answer = 0 if costs[0] < costs[1] else 1
    return {"answer": answer, "costs": costs, "budget_exceeded": False}


def edit_fact(raw_text: str, fact: int, *, relation=None, action=None) -> str:
    tokens = raw_text.split()
    start = tokens.index(";") + 2 + 9 * fact
    if relation is not None:
        tokens[start + 1] = relation
    if action is not None:
        tokens[start + 3] = action
    return " ".join(tokens)
