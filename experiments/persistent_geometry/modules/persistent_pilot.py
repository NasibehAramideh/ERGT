"""Persistent ERGT pilot: an opt-in adapter for the A3 model.

Fixed conventions (chosen before the panel run, no tuning, no labels):

* Grammar. A3 inputs are ``nodes <header> ; facts <fact>* query <question>``.
  Every fact is exactly 9 tokens and ends with ``;``. Markers are found with
  the runtime's own raw-token fingerprint, never with labels.
* Charts. A chart is the original header, a subset of whole facts in their
  original order, and the original question. ``k = max(2, ceil(9 * n_facts /
  (192 - overhead)))`` with ``overhead`` = header + question tokens. A fact goes
  to chart ``floor(k * h / |H|)`` where ``h`` is the header index of its
  source entity. Empty charts are dropped. Membership depends on the header
  and the fact's own source entity, so an edit moves only the facts it edits.
* Identity. An entity is the raw 64-bit token fingerprint scoped by episode.
  Every chart repeats the same header, so the native first-representative
  endpoint of an entity is the same header position in every chart and in the
  intact input. Edge endpoints keep the native ``token_<header position>``
  names. That shared name is the join: one boundary vertex per scoped entity.
  With ``cut`` every name and scope is chart-local, which blocks every bridge
  and every cross-chart memory transfer.
* Eq. 1 memory. Projection F(c) adds ``GAIN = 1/16`` times a donor row to the
  pre-map sum at the header row of each anchor shared with a *preceding* chart
  b < c of the same scope. Donor row = clean R(b) final Psi at the anchor's
  first occurrence inside b's facts, bounded by ``field_memory.capture``. At
  most 16 rows per chart. One synchronous round; F never feeds F.
* Eq. 8 memory. Clean last-pass edge weights at admitted event endpoint pairs
  (all 8 worlds) are ledger observations of lineage = chart. A prior (scoped
  mean including the current observation once) is applied only when another
  lineage of the same scope observed the same key. Otherwise no fusion.
* Counters. ``pair_cells`` = T^2 * 8 worlds * 3 field passes per executed
  chart forward. ``reencoded`` counts executed chart forwards (clean and
  projected). ``solver_calls`` counts final single_path solves.
* Token routes. Per evaluated target: native admitted token arcs among event
  entities (at most 64 lowest-action arcs per chart, cost = world action,
  support = edge weight), source = the bound question source, uniform world
  weights, 4 sweeps. Updated with ``Boundary.repair`` and checked against a
  fresh closure on every revision.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

from . import physics_core
from .boundary import Arc, Boundary
from .field_memory import GAIN, ScopedLedger, capture, inject, load_snapshot
from .matched_data import raw_token_fingerprint_id as _fp
from .regions import Region, Store

from . import persistent_support as a3  # digest and values_hash

NODES, FACTS, QUERY, SEMI = _fp("nodes"), _fp("facts"), _fp("query"), _fp(";")
CHART_LIMIT = 192
MAX_ROWS = 16
ROUTE_HOPS = 4
ROUTE_ARCS = 64
WORLDS = 8
VERSION = "persistent-pilot-v1"


# --------------------------------------------------------------------------- grammar
@dataclasses.dataclass(frozen=True)
class Doc:
    ids: tuple
    head: tuple      # nodes ... ; facts
    entities: tuple  # header entity ids
    facts: tuple     # tuple of 9-tuples
    question: tuple  # query ... (to the end)


def parse(ids):
    ids = tuple(int(v) for v in ids)
    if not ids or ids[0] != NODES:
        raise ValueError("A3 header expected")
    h = ids.index(SEMI)
    if ids[h + 1] != FACTS:
        raise ValueError("facts marker expected")
    fs = h + 2
    q = ids.index(QUERY, fs)
    if (q - fs) % 9:
        raise ValueError("facts are not whole 9-token units")
    facts = tuple(ids[i:i + 9] for i in range(fs, q, 9))
    if any(f[8] != SEMI for f in facts):
        raise ValueError("fact terminator expected")
    ents = ids[1:h]
    if len(set(ents)) != len(ents):
        raise ValueError("duplicate header entity")
    for f in facts:
        if f[0] not in ents or f[2] not in ents:
            raise ValueError("fact endpoint outside header")
    return Doc(ids, ids[:fs], ents, facts, ids[q:])


def chart_plan(doc):
    """Deterministic header-keyed partition. Returns {chart: [fact index]}."""
    over = len(doc.head) + len(doc.question)
    k = max(2, math.ceil(9 * len(doc.facts) / (CHART_LIMIT - over)))
    hidx = {e: i for i, e in enumerate(doc.entities)}
    plan = {}
    for j, f in enumerate(doc.facts):
        plan.setdefault(hidx[f[0]] * k // len(doc.entities), []).append(j)
    return dict(sorted(plan.items()))


def chart_ids(doc, facts):
    return doc.head + tuple(t for f in facts for t in f) + doc.question


def _pos(name):
    return int(name.split("token_")[1])


def _raw(anchor):
    return int(anchor.rsplit("|", 1)[1])


# --------------------------------------------------------------------------- hooks
class Hooks:
    """Request-scoped callbacks used inside the candidate substrate forward."""

    def __init__(self, residual=None, prior=None):
        self.residual = residual
        self.prior = prior or {}
        self.pre = self.post = self.edge_calls = self.fused = 0
        self.post_psi = None

    def pre_map(self, z):
        self.pre += 1
        return z if self.residual is None else self.residual(z)

    def post_map(self, psi):
        self.post += 1
        self.post_psi = psi.detach().clone()

    def edge_update(self, em):
        self.edge_calls += 1
        if not self.prior:
            return em
        em = em.clone()
        for (w, i, j), v in sorted(self.prior.items()):
            em[0, w, i, j] = v
            self.fused += 1
        return em


# --------------------------------------------------------------------------- pilot
class Pilot:
    def __init__(self, engine, scratch):
        self.e = engine
        self.torch = engine.torch
        self.scratch = Path(scratch)
        self.cfg = engine.cfg
        self.ckpt = engine.checkpoint_sha256[:16]
        self.counters = dict(forwards=0, pre=0, post=0, edge_calls=0, injected_rows=0,
                             fused=0, solves=0, route_checks=0, route_mismatch=0,
                             binding_conflicts=0, ledger_skipped=0)
        self._edge_cls = None
        self._seq = 0
        self._cells = self._calls = self._solves = 0
        self._log("init")

    # ------------------------------------------------------------ utilities
    def _reset(self):
        self._cells = self._calls = self._solves = 0

    def _log(self, event, **extra):
        path = self.scratch / "pilot_counters.log"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event, **self.counters, **extra)) + "\n")

    def _scope(self, ns):
        return f"{self.ckpt}|{VERSION}|{ns}"

    def _next(self):
        self._seq += 1
        return self._seq

    def _edge(self, fields):
        if self._edge_cls is None:
            from ergt.a3.prototype_benchmark import Edge
            self._edge_cls = Edge
        s, t, rel, a, tr, d, te = fields
        return self._edge_cls(s, t, tuple(rel), a, tr, d, te)

    def _forward(self, ids, residual=None, prior=None):
        torch = self.torch
        x = {"raw_token_ids": torch.tensor([list(ids)], dtype=torch.int64),
             "valid_token_mask": torch.ones((1, len(ids)), dtype=torch.bool)}
        hooks = Hooks(residual, prior)
        with physics_core.PilotScope(hooks):
            out = self.e.model(**x)
        if (hooks.pre, hooks.post, hooks.edge_calls) != (1, 1, 1):
            raise RuntimeError("pilot hooks were not executed by the loaded forward")
        c = self.counters
        c["forwards"] += 1
        c["pre"] += hooks.pre
        c["post"] += hooks.post
        c["edge_calls"] += hooks.edge_calls
        c["fused"] += hooks.fused
        self._cells += len(ids) ** 2 * WORLDS * 3
        self._calls += 1
        return out, hooks

    def _admitted(self, out):
        """Same admission rule as predicted_graph, to recover event anchors."""
        torch = self.torch
        presence = out["event_presence"][0]
        rel = torch.cat(((1.0 - presence).unsqueeze(-1), out["event_relation_probability"][0]), dim=-1)
        relation = rel.argmax(dim=-1)
        adm = (presence >= self.cfg.event_presence_floor) & (relation > 0)
        adm &= out["event_world_gate"][0] > 0.0
        adm &= out["event_cone"][0] >= 0.5
        rc = out["role_contract_complete"].bool()
        adm &= rc if rc.ndim == 0 else rc[0]
        events = torch.where(adm)[0].tolist()
        return [int(out["selected_event_indices"][0, ev]) for ev in events]

    # ------------------------------------------------------------ chart reading
    def _read(self, ids, prefix="", residual=None, prior=None, keep_psi_at=()):
        """Run one chart forward and return compact, renamed local evidence."""
        out, hooks = self._forward(ids, residual, prior)
        edges, src, pair, bounds = self.e.decode(out)
        anchors = self._admitted(out)
        if len(anchors) != len(edges):
            raise RuntimeError("event anchor recovery mismatch")
        first = {}
        for p, t in enumerate(ids):
            first.setdefault(t, p)

        def name(tok):
            return prefix + "token_" + str(first[ids[_pos(tok)]])

        events = []
        for anchor, ed in zip(anchors, edges):
            if self._edge_cls is None:
                self._edge_cls = type(ed)
            events.append([anchor, [name(ed.source), name(ed.target), list(ed.relation),
                                    float(ed.action), float(ed.transmission), float(ed.deficit),
                                    float(ed.terminal)]])
        binding = [name(src), [name(p) for p in pair], [list(b) for b in bounds]]
        psi = out["psi"][0]
        rows = {anchor: psi[pos].detach().clone() for anchor, pos in keep_psi_at}
        em = out["world_edge_weight"][0]
        obs = {}
        for _anchor, ev in events:
            i, j = _pos(ev[0]), _pos(ev[1])
            for w in range(WORLDS):
                obs[(w, i, j)] = float(em[w, i, j])
        rec = dict(events=events, binding=binding, rows=rows, edge_obs=obs, fused=hooks.fused,
                   field=a3.values_hash(self.torch, out, [["psi"], ["world_edge_weight"]])[0],
                   post=a3.values_hash(self.torch, {"p": hooks.post_psi}, [["p"]])[0],
                   post_psi=hooks.post_psi, arcs=self._arcs(out, events, prefix), n=len(ids))
        del out
        return rec

    def _arcs(self, out, events, prefix):
        """Tiny subset of native admitted token arcs among event entities."""
        ents = sorted({_pos(ev[k]) for _a, ev in events for k in (0, 1)})
        if not ents:
            return []
        torch = self.torch
        idx = torch.tensor(ents)
        mask = out["world_program_mask"][0][:, idx][:, :, idx]
        act = out["world_action"][0][:, idx][:, :, idx]
        wgt = out["world_edge_weight"][0][:, idx][:, :, idx]
        arcs = []
        for w, a, b in torch.nonzero(mask).tolist():
            arcs.append((float(act[w, a, b]), w, ents[a], ents[b],
                         min(1.0, max(0.0, float(wgt[w, a, b])))))
        arcs.sort()
        return [[f"{prefix}token_{s}", f"{prefix}token_{t}", w, c, u]
                for c, w, s, t, u in arcs[:ROUTE_ARCS]]

    # ------------------------------------------------------------ episodes
    def _episode(self, ns, x, cut=False):
        doc = parse(x["raw_token_ids"][0].tolist())
        plan = chart_plan(doc)
        base_scope = self._scope(ns)
        hpos = {e: 1 + i for i, e in enumerate(doc.entities)}
        regions, order = [], {}
        for c, js in plan.items():
            scope = self._scope(f"{ns}:cut{c}") if cut else base_scope
            facts = [doc.facts[j] for j in js]
            ids = chart_ids(doc, facts)
            anchors = frozenset(f"{scope}|{t}" for f in facts for t in (f[0], f[2]))
            occ = {}
            for n, f in enumerate(facts):
                for off in (0, 2):
                    occ.setdefault(f"{scope}|{f[off]}", len(doc.head) + 9 * n + off)
            payload = (c, ids, tuple(sorted(occ.items())),
                       tuple(sorted((a, hpos[_raw(a)]) for a in anchors)))
            name = f"{ns}:c{c}"
            regions.append(Region(name, scope, anchors, payload))
            order[name] = list(js)
        return doc, regions, order

    def _project(self, region, clean, neighbors, ledger):
        """Cheap dependency descriptor. The conditioned forward runs lazily."""
        c = region.payload[0]
        hp = dict(region.payload[3])
        snaps, used = [], set()
        for other, rec in neighbors:
            if other.scope != region.scope or other.payload[0] >= c:
                continue
            shared = sorted((region.anchors & other.anchors) - used, key=lambda a: hp[a])
            shared = shared[:MAX_ROWS - len(used)]
            if not shared:
                continue
            rows = self.torch.stack([rec["rows"][a] for a in shared]).unsqueeze(0).contiguous()
            snap = capture(rows, scope=region.scope, episode=other.name,
                           rows={i: a for i, a in enumerate(shared)})
            snaps.append((json.dumps(snap, allow_nan=False, sort_keys=True),
                          {hp[a]: a for a in shared}))
            used.update(shared)
        prior = {}
        for key in sorted(clean["edge_obs"]):
            lk = self._lkey(region, *key)
            if lk is not None and ledger.estimate(lk, exclude=region.name) is not None:
                prior[key] = ledger.estimate(lk)
        desc = a3.digest([region.name, list(region.payload[1]), [s for s, _ in snaps],
                          sorted([list(k), v] for k, v in prior.items())])
        return dict(desc=desc, snaps=snaps, prior=prior)

    @staticmethod
    def _lkey(region, w, i, j):
        inv = {p: a for a, p in region.payload[3]}
        if i not in inv or j not in inv:
            return None
        return (region.scope, w, inv[i], inv[j])

    def _ledger_replace(self, ledger, region, rec):
        obs = {}
        for (w, i, j), v in rec["edge_obs"].items():
            lk = self._lkey(region, w, i, j)
            if lk is None:
                continue
            if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                self.counters["ledger_skipped"] += 1
                continue
            obs[lk] = (v, 1.0)
        return ledger.replace(region.name, obs)

    def _view(self, st, name):
        """Projected chart evidence F(c), recomputed only if its inputs changed."""
        store = st["store"]
        region = store.regions[name]
        proj = store.view[name]
        old = st["views"].get(name)
        if old is not None and old["desc"] == proj["desc"]:
            return old, False
        clean = store.raw[name]
        if not proj["snaps"] and not proj["prior"]:
            rec = dict(clean)
        else:
            snaps = [(load_snapshot(s), rows) for s, rows in proj["snaps"]]

            def residual(z):
                out = z
                for snap, rows in snaps:
                    out = inject(out, snap, scope=region.scope, episode=name, rows=rows)
                    self.counters["injected_rows"] += len(rows)
                return out

            c, ids, _occ, _hp = region.payload
            prefix = f"c{c}:" if ":cut" in region.scope else ""
            rec = self._read(ids, prefix=prefix, residual=residual, prior=proj["prior"])
        rec["chart"] = region.payload[0]
        rec["desc"] = proj["desc"]
        st["views"][name] = rec
        return rec, True

    # ------------------------------------------------------------ joins
    def _join(self, st, ns, cut=False):
        store = st["store"]
        names = sorted(st["regions"][ns], key=lambda n: store.regions[n].payload[0])
        order = st["order"][ns]
        fs = len(st["docs"][ns].head)
        evs, bindings, per_chart = [], [], {}
        for n in names:
            v = st["views"][n]
            chart_pos = order[n]
            for anchor, ev in v["events"]:
                if fs <= anchor < fs + 9 * len(chart_pos):
                    full = fs + 9 * chart_pos[(anchor - fs) // 9] + (anchor - fs) % 9
                else:
                    full = 10 ** 6 + anchor
                evs.append((full, v["chart"], ev))
                per_chart.setdefault(v["chart"], set()).update((ev[0], ev[1]))
            bindings.append(v["binding"])
        evs.sort(key=lambda t: (t[0], t[1]))
        if cut or all(b == bindings[0] for b in bindings):
            binding = bindings[0]
        else:
            self.counters["binding_conflicts"] += 1
            binding = ["unresolved", bindings[0][1], bindings[0][2]]
        edges = [self._edge(ev) for _f, _c, ev in evs]
        report = self.e.joined(edges, binding[0], tuple(binding[1]),
                               tuple(tuple(b) for b in binding[2]))
        self.counters["solves"] += 1
        self._solves += 1
        seen = {}
        for ch, ents in per_chart.items():
            for ent in ents:
                seen.setdefault(ent, set()).add(ch)
        bridge = {ent for ent, chs in seen.items() if len(chs) > 1}
        barcs = sum(1 for _f, _c, ev in evs if ev[0] in bridge or ev[1] in bridge)
        return dict(report=report, graph=[[f, c, ev] for f, c, ev in evs], binding=binding,
                    bridges=len(bridge), boundary_arcs=barcs, windows=len(names),
                    max_window=max(st["views"][n]["n"] for n in names),
                    facts=sum(len(order[n]) for n in names))

    # ------------------------------------------------------------ stores
    def _build_store(self, episodes, cut=False):
        st = dict(store=None, views={}, docs={}, order={}, regions={}, joins={}, routes={},
                  persist=self.scratch / f"store_{self._next()}", episodes=[],
                  ledger=ScopedLedger())
        st["persist"].mkdir()
        ledger = st["ledger"]
        regions = []
        for ns, x in episodes:
            doc, regs, order = self._episode(ns, x, cut)
            st["docs"][ns], st["order"][ns] = doc, order
            st["regions"][ns] = [r.name for r in regs]
            st["episodes"].append(ns)
            regions.extend(regs)

        def clean(region):
            c, ids, occ, _hp = region.payload
            prefix = f"c{c}:" if ":cut" in region.scope else ""
            rec = self._read(ids, prefix=prefix, keep_psi_at=occ)
            self._ledger_replace(ledger, region, rec)
            return rec

        def project(region, rec, neighbors):
            return self._project(region, rec, neighbors, ledger)

        # Store computes every clean record first, then every projection descriptor.
        st["store"] = Store(regions, clean, project)
        for name in sorted(st["store"].regions):
            self._persist(st, name)
        return st

    def _persist(self, st, name):
        rec = st["store"].raw[name]
        data = dict(events=rec["events"], binding=rec["binding"], field=rec["field"],
                    rows={a: [float(v) for v in t.tolist()] for a, t in sorted(rec["rows"].items())})
        path = st["persist"] / (name.replace(":", "_") + ".json")
        path.write_text(json.dumps(data, allow_nan=False, sort_keys=True), encoding="utf-8")

    def _unpersist(self, st, name):
        path = st["persist"] / (name.replace(":", "_") + ".json")
        if path.exists():
            path.unlink()

    def _evaluate(self, st, ns, cut=False):
        changed = []
        for name in st["regions"][ns]:
            _v, fresh = self._view(st, name)
            if fresh:
                changed.append(name)
        j = self._join(st, ns, cut)
        st["joins"][ns] = j
        return j, changed

    # ------------------------------------------------------------ token routes
    def _route_set(self, st, ns):
        arcs = {}
        for name in st["regions"][ns]:
            for s, t, w, c, u in st["views"][name]["arcs"]:
                key = f"{name}:{w}:{s}:{t}"
                arcs[key] = Arc(key, s, t, w, c, u)
        return arcs

    @staticmethod
    def _layers(b):
        return [sorted([p.node, p.world, d, u] for p, (d, u) in layer.items()) for layer in b.layers]

    def _new_boundary(self, src, arcs):
        return Boundary(src, {w: 1.0 / WORLDS for w in range(WORLDS)}, list(arcs.values()), ROUTE_HOPS)

    def _routes_fresh(self, st, ns):
        arcs = self._route_set(st, ns)
        src = st["joins"][ns]["binding"][0]
        st["routes"][ns] = dict(b=self._new_boundary(src, arcs), arcs=arcs, src=src)

    def _routes_repair(self, st, ns):
        old = st["routes"].get(ns)
        arcs = self._route_set(st, ns)
        src = st["joins"][ns]["binding"][0]
        if old is None or old["src"] != src:
            self._routes_fresh(st, ns)
            return
        b = old["b"]
        ups = [a for k, a in arcs.items() if old["arcs"].get(k) != a]
        rem = [k for k in old["arcs"] if k not in arcs]
        b.repair(upserts=ups, remove=rem)
        self.counters["route_checks"] += 1
        if self._layers(self._new_boundary(src, arcs)) != self._layers(b):
            self.counters["route_mismatch"] += 1
            raise RuntimeError("token-route repair differs from a fresh closure")
        old["arcs"] = arcs

    # ------------------------------------------------------------ T1
    def memory(self, a, b):
        self._reset()
        torch = self.torch
        da, db = parse(a["raw_token_ids"][0].tolist()), parse(b["raw_token_ids"][0].tolist())
        aligned = da.head == db.head and da.question == db.question and len(da.facts) == len(db.facts)
        diff = [j for j in range(len(da.facts)) if aligned and da.facts[j] != db.facts[j]]
        common = [j for j in range(len(da.facts)) if aligned and da.facts[j] == db.facts[j]]
        aligned = aligned and bool(diff) and bool(common)
        if not aligned:
            raise RuntimeError("T1 alignment unavailable")
        q_ids = chart_ids(da, [da.facts[j] for j in common])
        ns = "t1"
        scope = self._scope(ns)
        hpos = {e: 1 + i for i, e in enumerate(da.entities)}
        q_anchors = {f"{scope}|{t}" for j in common for t in (da.facts[j][0], da.facts[j][2])}
        q_anchors |= {f"{scope}|{t}" for t in da.question if t in hpos}
        fs = len(da.head)

        def donor(doc, tag):
            facts = [doc.facts[j] for j in diff]
            ids = chart_ids(doc, facts)
            occ = {}
            for n, f in enumerate(facts):
                for off in (0, 2):
                    key = f"{scope}|{f[off]}"
                    if key in q_anchors:
                        occ.setdefault(key, fs + 9 * n + off)
            keep = sorted(occ.items(), key=lambda kv: hpos[_raw(kv[0])])[:MAX_ROWS]
            rec = self._read(ids, keep_psi_at=keep)
            anchors = [k for k, _ in keep]
            snap = None
            if anchors:
                rows = torch.stack([rec["rows"][k] for k in anchors]).unsqueeze(0).contiguous()
                snap = capture(rows, scope=scope, episode=f"{ns}:{tag}",
                               rows={i: k for i, k in enumerate(anchors)})
            # Donor events in intact-slot coordinates: donor fact n is slot diff[n].
            events = [[fs + 9 * diff[(anc - fs) // 9] + (anc - fs) % 9, ev] for anc, ev in rec["events"]
                      if fs <= anc < fs + 9 * len(diff)]
            summary = dict(snapshot=snap, events=events, scope=scope, episode=f"{ns}:{tag}")
            text = json.dumps(summary, allow_nan=False, sort_keys=True)
            before = a3.digest(json.loads(text))
            path = self.scratch / f"t1_{tag}_{self._next()}.json"
            path.write_text(text, encoding="utf-8")
            del rec, summary, snap
            loaded = json.loads(path.read_text(encoding="utf-8"))
            same = a3.digest(loaded) == before
            if loaded["snapshot"] is not None:
                loaded["snapshot"] = load_snapshot(json.dumps(loaded["snapshot"]))
            return loaded, same

        ha, ra = donor(da, "a")
        hb, rb = donor(db, "b")

        def recombine(doc):
            facts = [None] * len(doc.facts)
            for j in common:
                facts[j] = da.facts[j]
            for j in diff:
                facts[j] = doc.facts[j]
            return chart_ids(doc, facts)

        restored = ra and rb and recombine(da) == da.ids and recombine(db) == db.ids
        disjoint = not (set(common) & set(diff))
        q_hash = a3.digest(list(q_ids))

        def arm(history, strength, scope_arg, import_events):
            rows = {}
            if history is not None and history["snapshot"] is not None:
                rows = {hpos[_raw(k)]: k for k in history["snapshot"]["rows"]}
            matched = len(rows) if history is not None and scope_arg == history["scope"] else 0

            def residual(z):
                if history is None or history["snapshot"] is None:
                    return z
                return inject(z, history["snapshot"], scope=scope_arg, episode=f"{ns}:q",
                              rows=rows, strength=strength)

            rec = self._read(q_ids, residual=residual)
            evs = [[fs + 9 * common[(anc - fs) // 9] + (anc - fs) % 9, ev] for anc, ev in rec["events"]
                   if fs <= anc < fs + 9 * len(common)]
            if import_events and history is not None and scope_arg == history["scope"]:
                evs += history["events"]
            evs.sort(key=lambda t: t[0])
            edges = [self._edge(ev) for _f, ev in evs]
            bnd = rec["binding"]
            out = self.e.joined(edges, bnd[0], tuple(bnd[1]), tuple(tuple(x) for x in bnd[2]))
            self.counters["solves"] += 1
            if strength and matched:
                self.counters["injected_rows"] += matched
            return out, rec["post"], rec["post_psi"], matched

        res = {}
        e_out, e_psi, e_t, _m = arm(None, 0, scope, False)
        res["empty"] = dict(out=e_out, query=q_hash, psi=e_psi, matched=0, effect=0.0)
        w_out, w_psi, w_t, w_m = arm(ha, GAIN, self._scope("unrelated-namespace"), True)
        res["wrong_scope"] = dict(out=w_out, query=q_hash, psi=w_psi, matched=w_m,
                                  effect=float((w_t - e_t).abs().max()))
        for tag, hist in (("a", ha), ("b", hb)):
            z_out, z_psi, z_t, z_m = arm(hist, 0, scope, True)
            res[tag + "0"] = dict(out=z_out, query=q_hash, psi=z_psi, matched=z_m, effect=0.0)
            m_out, m_psi, m_t, m_m = arm(hist, GAIN, scope, True)
            res[tag] = dict(out=m_out, query=q_hash, psi=m_psi, matched=m_m,
                            effect=float((m_t - z_t).abs().max()))
        self._log("memory", changed_facts=len(diff), donor_rows=[len(ha["snapshot"]["rows"]) if ha["snapshot"] else 0,
                                                                  len(hb["snapshot"]["rows"]) if hb["snapshot"] else 0])
        return dict(aligned=aligned, disjoint=disjoint, restored=bool(restored),
                    changed_facts=len(diff), **res)

    # ------------------------------------------------------------ T3
    def partition(self, x, cut):
        self._reset()
        st = self._build_store([("p", x)], cut=cut)
        j, _ = self._evaluate(st, "p", cut=cut)
        self._log("partition_cut" if cut else "partition", windows=j["windows"],
                  bridges=j["bridges"], max_window=j["max_window"])
        return dict(out=j["report"], windows=j["windows"], bridges=0 if cut else j["bridges"],
                    max_window=j["max_window"], unique_facts=j["facts"],
                    admitted_events=j["report"]["edge_count"],
                    boundary_arcs=0 if cut else j["boundary_arcs"], uses_split=j["windows"] >= 2,
                    no_full_fallback=True)

    # ------------------------------------------------------------ T2, T4, T5
    def build(self, target, others):
        self._reset()
        eps = [("t", target)] + [(f"o{i}", o) for i, o in enumerate(others)]
        st = self._build_store(eps)
        self._evaluate(st, "t")
        self._routes_fresh(st, "t")
        if others:
            self._evaluate(st, "o0")
        st["question"] = a3.digest(list(st["docs"]["t"].question))
        self._log("build", episodes=len(eps))
        return st

    def replace(self, state, target):
        st = state
        self._reset()
        fused_before = self.counters["fused"]
        store, ledger = st["store"], st["ledger"]
        old_join = st["joins"]["t"]
        doc, regs, order = self._episode("t", target)
        if a3.digest(list(doc.question)) != st["question"]:
            raise RuntimeError("the immutable question changed")
        new = {r.name: r for r in regs}
        current = set(st["regions"]["t"])
        ups = [r for n, r in sorted(new.items()) if n not in current or store.regions[n] != r]
        upn = {r.name for r in ups}
        rem = sorted(current - new.keys())
        searched = sum(len(store.regions[n].anchors) for n in current if n in rem or n in upn)
        searched += sum(len(r.anchors) for r in ups)
        old_views = {n: st["views"].get(n) for n in store.regions}
        for n in rem:
            ledger.retract(n)  # superseded evidence of a removed chart
        report = store.revise(upserts=ups, remove=rem)  # clean() replaces revised lineages
        searched += sum(len(store.regions[n].anchors) for n in report["refresh"])
        for n in rem:
            st["views"].pop(n, None)
            self._unpersist(st, n)
        for n in sorted(upn):
            self._persist(st, n)
        st["docs"]["t"], st["order"]["t"], st["regions"]["t"] = doc, order, sorted(new)
        # Ledger priors are scoped: refresh every descriptor of this scope (cheap, exact).
        for n in sorted(new):
            store._refresh(n)
        j, changed = self._evaluate(st, "t")
        self._routes_repair(st, "t")
        prior_updates = sum(1 for n in changed if n not in upn and old_views.get(n) is not None
                            and old_views[n]["field"] != st["views"][n]["field"])
        invalidated = sum(1 for n, v in old_views.items()
                          if v is not None and (n in rem or n in changed))
        old_links = {json.dumps(ev[2]) for ev in old_join["graph"]}
        new_links = {json.dumps(ev[2]) for ev in j["graph"]}
        work = dict(searched=searched, touched=len(set(report["refresh"]) | upn),
                    reencoded=self._calls, invalidated=invalidated,
                    candidate_links=len(old_links | new_links),
                    changed_links=len(old_links ^ new_links), prior_updates=prior_updates,
                    edge_fusions=self.counters["fused"] - fused_before,
                    pair_cells=self._cells, solver_calls=self._solves)
        self._log("replace", **{"work_" + k: v for k, v in work.items()},
                  changed_views=changed, upserts=sorted(upn), removed=rem)
        return work

    def inspect(self, state):
        st = state
        store = st["store"]
        names = sorted(store.regions)
        field = a3.digest([[n, store.raw[n]["field"], st["views"][n]["field"] if n in st["views"] else None]
                           for n in names])
        edges = a3.digest([[ns, st["joins"][ns]["graph"]] for ns in sorted(st["joins"])] +
                          [[n, store.raw[n]["events"]] for n in names])
        bindings = a3.digest([[ns, st["joins"][ns]["binding"]] for ns in sorted(st["joins"])] +
                             [[n, store.raw[n]["binding"]] for n in names])
        routes = a3.digest([[ns, self._layers(r["b"])] for ns, r in sorted(st["routes"].items())])
        text = st["ledger"].dumps()
        evidence = a3.digest(json.loads(text))
        deps = a3.digest(sorted([n, list(d)] for n, d in store.dependencies.items()))
        retained = sum(p.stat().st_size for p in st["persist"].glob("*.json")) + len(text.encode("utf-8"))
        tj = st["joins"]["t"]
        oj = st["joins"].get("o0", tj)
        return dict(target=tj["report"], control=oj["report"], field=field, edges=edges,
                    bindings=bindings, routes=routes, evidence=evidence, dependencies=deps,
                    query=st["question"], episodes=len(st["episodes"]), windows=len(names),
                    bridges=tj["bridges"], retained_bytes=retained)
