"""Digests and a small engine for `persistent_pilot.Pilot`."""
import hashlib
import json
import math
import numbers
import struct
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction

LABELS = ("candidate_a", "candidate_b", "abstain")


def canonical(v):
    """Stable, ordered, exact representation. Only a digest leaves the worker."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, Fraction):
        return ['fraction', v.numerator, v.denominator]
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        if not math.isfinite(float(v)):
            raise ValueError('nonfinite value')
        return ['float', float(v).hex()]
    if isinstance(v, (list,tuple)):
        return [canonical(x) for x in v]
    if isinstance(v, (set,frozenset)):
        return ['set',sorted((canonical(x) for x in v),key=json.dumps)]
    if isinstance(v, Mapping):
        items = [(canonical(k),canonical(val)) for k,val in v.items()]
        return ['map',sorted(items,key=lambda pair:json.dumps(pair[0]))]
    if is_dataclass(v):
        return [[f.name,canonical(getattr(v,f.name))] for f in fields(v)]
    if hasattr(v,'tolist'):
        return canonical(v.tolist())
    if hasattr(v,'value'):
        return canonical(v.value)
    raise TypeError('unrecognized event value')


def digest(v):
    x = json.dumps(canonical(v),ensure_ascii=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(x.encode('ascii')).hexdigest()


def values_hash(torch, out, paths):
    """Digest required model fields only. Retain dtype, shape, signed zero,
    infinities and NaN payloads. No conversion to a different float type.
    """
    h=hashlib.sha256()
    tensors=0
    def tag(x):
        b=json.dumps(x,ensure_ascii=True,separators=(',',':')).encode('ascii')
        h.update(struct.pack('>Q',len(b)))
        h.update(b)
    def put(x):
        nonlocal tensors
        if torch.is_tensor(x):
            if x.device.type!='cpu' or x.layout!=torch.strided:
                raise ValueError('Expected a strided CPU tensor')
            tag(['tensor',str(x.dtype),list(x.shape)])
            if x.numel():
                flat=x.detach().cpu().contiguous().reshape(-1)
                if flat.stride()[0]!=1:flat=flat.clone(memory_format=torch.contiguous_format)
                buf=flat.view(torch.uint8)
                try:
                    h.update(memoryview(buf.numpy()))
                except (RuntimeError,ImportError):
                    # No new package is required in a NumPy-free PyTorch build.
                    for i in range(0,buf.numel(),65536):
                        h.update(bytes(buf[i:i+65536].tolist()))
            tensors+=1
        elif isinstance(x,Mapping):
            tag(['dict',len(x)])
            for k in sorted(x,key=lambda t:(str(type(t)),repr(t))):
                put(k);put(x[k])
        elif isinstance(x,(tuple,list)):
            tag([type(x).__name__,len(x)])
            for v in x:put(v)
        elif isinstance(x,float):
            tag(['float64',struct.pack('>d',x).hex()])
        else:
            tag([type(x).__name__,canonical(x)])
    for path in paths:
        tag(path)
        x=out
        for k in path:
            x=x[k]
        put(x)
    if not tensors:raise ValueError('No tensor in the declared contract')
    return h.hexdigest(),tensors


class Engine:
    """The parts of an `A3Reader` that the pilot needs."""

    def __init__(self, reader):
        import torch
        self.torch, self.model, self.cfg = torch, reader.model, reader.model.config
        self.checkpoint_sha256 = reader.checkpoint_sha256

    @staticmethod
    def encode(text):
        import torch
        from .matched_data import raw_token_fingerprint_id
        ids = torch.tensor([[raw_token_fingerprint_id(t) for t in text.split()]], dtype=torch.int64)
        return {"raw_token_ids": ids, "valid_token_mask": torch.ones_like(ids, dtype=torch.bool)}

    def decode(self, out):
        from ..a3.a3_decision_rules import predicted_graph
        return predicted_graph(out, self.cfg, 0)

    def joined(self, edges, source, pair, bounds):
        from ..a3.constrained_replica import constrained_replica
        edges = list(edges)
        names = ("source", "target", "relation", "action", "transmission", "deficit", "terminal")
        ordered = [[getattr(edge, k) for k in names] for edge in edges]
        c = self.cfg
        r = constrained_replica(edges, source, pair, bounds, terminal_mass_floor=c.terminal_mass_floor,
                                boundary_deficit_ceiling=c.boundary_deficit_ceiling,
                                action_margin=c.action_margin, max_hops=c.max_hops)
        costs = list(r["candidate_valid_action"])
        return dict(decision=LABELS[r["answer"]], costs=costs, costs_sha256=digest(costs),
                    graph_sha256=digest([ordered, source, pair, bounds]), edge_count=len(ordered),
                    states=int(r["n_reachable_states"]), expanded=int(r["n_expanded_edges"]))
