"""Layout-only shortcut rule: a control that never traverses the graph."""
from __future__ import annotations

NORMAL = ("action_1", "cone_open", "transport_100", "deficit_0", "terminal_100")


def predict(raw_text: str) -> int:
    """Return candidate A (0), B (1), or abstention (2) from layout cues."""
    tokens = raw_text.split()
    if not tokens or tokens[0] != "nodes":
        raise ValueError("missing nodes header")
    header_end = tokens.index(";")
    names = tokens[1:header_end]
    if len(names) < 3 or len(names) % 2 != 1 or len(set(names)) != len(names):
        raise ValueError("unexpected node header")
    half = (len(names) - 1) // 2
    if tokens[header_end + 1] != "facts":
        raise ValueError("missing facts marker")
    query_start = tokens.index("query", header_end + 2)
    facts = tokens[header_end + 2 : query_start]
    if len(facts) % 9:
        raise ValueError("unexpected event width")

    abnormal_sides: set[int] = set()
    for offset in range(0, len(facts), 9):
        event = facts[offset : offset + 9]
        if event[-1] != ";":
            raise ValueError("unexpected event terminator")
        target = event[2]
        if tuple(event[3:8]) != NORMAL:
            position = names.index(target)
            if position == 0:
                raise ValueError("abnormal event targets the source")
            abnormal_sides.add(0 if position <= half else 1)
    if len(abnormal_sides) == 2:
        return 2
    if not abnormal_sides:
        raise ValueError("no abnormal event found")
    return 1 - next(iter(abnormal_sides))
