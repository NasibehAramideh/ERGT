"""Fixed-sweep token closure (Stage 4.4, section 2.8) and exact frontier repair.

Only a reference for already admitted directed arcs. See BOUNDARY.md.
"""
from dataclasses import dataclass
import math
from types import MappingProxyType


def _name(s):
    if not isinstance(s, str) or not s:
        raise ValueError("use a nonempty scoped string identifier")
    return s


def _world(w):
    if type(w) is not int or w < 0:
        raise ValueError("world must be a nonnegative integer")
    return w


def _number(v, bound=math.inf):
    v = float(v)
    if not math.isfinite(v) or not 0 <= v <= bound:
        raise ValueError("invalid action or capacity")
    return v


@dataclass(frozen=True, slots=True)
class Port:
    node: str
    world: int


@dataclass(frozen=True, slots=True)
class Arc:
    id: str
    source: str
    target: str
    world: int
    cost: float
    support: float

    def __post_init__(self):
        _name(self.id)
        _name(self.source)
        _name(self.target)
        _world(self.world)
        object.__setattr__(self, "cost", _number(self.cost))
        object.__setattr__(self, "support", _number(self.support, 1))


ABSENT = (math.inf, 0.0)


def _counts(changes):
    return dict(arc_changes=changes, evaluated_nodes=0, incoming_arc_scans=0,
                outgoing_arc_scans=0, changed_ports=0)


class Boundary:
    """One bound token source, one fixed routing vector and one sweep budget."""

    def __init__(self, source, alpha, arcs, hops, switch=0.15):
        if type(hops) is not int or hops < 0 or not alpha:
            raise ValueError("expected a nonnegative horizon and at least one world")
        self._source = _name(source)
        self._worlds = tuple(sorted(_world(w) for w in alpha))
        self._switch = _number(switch)
        self._capacity = math.exp(-self._switch)
        self._arcs, self._incoming, self._outgoing = {}, {}, {}
        for a in self._unique(arcs).values():
            self._insert(a)
        first = {Port(source, w): (0.0, _number(alpha[w], 1)) for w in self._worlds}
        self._layers = [first]
        self.build_work = _counts(len(self._arcs))
        nodes = set(self._incoming) | {source}
        for _ in range(hops):
            current = {}
            for node in nodes:
                self._update(node, self._layers[-1], current, self.build_work)
            self._layers.append(current)

    @property
    def layers(self):
        """Live read-only views. Copy the maps before a repair to freeze a snapshot."""
        return tuple(MappingProxyType(d) for d in self._layers)

    def _unique(self, arcs):
        chosen = {}
        for a in arcs:
            if not isinstance(a, Arc) or a.world not in self._worlds or a.id in chosen:
                raise ValueError("invalid arc, unauthorized world or duplicate arc id")
            chosen[a.id] = a
        return chosen

    def _insert(self, a):
        self._arcs[a.id] = a
        self._incoming.setdefault(a.target, {})[a.id] = a
        self._outgoing.setdefault(Port(a.source, a.world), {})[a.id] = a

    def _remove(self, a):
        del self._arcs[a.id]
        for index, key in ((self._incoming, a.target), (self._outgoing, Port(a.source, a.world))):
            del index[key][a.id]
            if not index[key]:
                del index[key]

    def _update(self, node, previous, current, counts):
        """Recalculate one destination in every world, then allow a single switch."""
        counts["evaluated_nodes"] += 1
        pre = {w: previous.get(Port(node, w), ABSENT) for w in self._worlds}
        for a in self._incoming.get(node, {}).values():
            counts["incoming_arc_scans"] += 1
            d, u = previous.get(Port(a.source, a.world), ABSENT)
            old_d, old_u = pre[a.world]
            pre[a.world] = min(old_d, d + a.cost), max(old_u, min(u, a.support))
        changed = []
        for w in self._worlds:
            d, u = pre[w]
            for v, (dv, uv) in pre.items():
                if v != w:
                    d = min(d, dv + self._switch)
                    u = max(u, min(uv, self._capacity))
            port = Port(node, w)
            if (d, u) != current.get(port, ABSENT):
                if (d, u) == ABSENT:
                    current.pop(port, None)
                else:
                    current[port] = (d, u)
                changed.append(port)
        counts["changed_ports"] += len(changed)
        return changed

    def score(self, node, hop=None):
        """Return (least action, largest bottleneck). Unreachable is (inf, 0)."""
        if hop is not None and (type(hop) is not int or not 0 <= hop < len(self._layers)):
            raise ValueError("hop outside stored range")
        layer = self._layers[-1 if hop is None else hop]
        vals = [layer.get(Port(_name(node), w), ABSENT) for w in self._worlds]
        return min(d for d, _ in vals), max(u for _, u in vals)

    def repair(self, upserts=(), remove=()):
        """Replace by stable arc id, insert or delete. Return actual repair work."""
        new = self._unique(upserts)
        deleted = set(remove)
        if deleted.intersection(new) or not deleted.issubset(self._arcs):
            raise ValueError("conflicting operation or unknown deletion")
        new = {k: a for k, a in new.items() if self._arcs.get(k) != a}
        work = _counts(len(deleted) + len(new))
        heads = set()
        for k in deleted | new.keys():
            if k in self._arcs:
                old = self._arcs[k]
                heads.add(old.target)
                self._remove(old)
        for a in new.values():
            heads.add(a.target)
            self._insert(a)
        if not heads:
            return work
        changed = []
        for h in range(1, len(self._layers)):
            # Even a late-only improvement needs both old and new heads every sweep.
            pending = heads.copy()
            for port in changed:
                pending.add(port.node)  # stay and switch
                for arc in self._outgoing.get(port, {}).values():
                    pending.add(arc.target)
                    work["outgoing_arc_scans"] += 1
            changed = []
            for node in pending:
                changed.extend(self._update(node, self._layers[h-1], self._layers[h], work))
        return work
