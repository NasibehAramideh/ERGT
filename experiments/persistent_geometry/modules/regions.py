"""Bounded episode composition. Exact for the declared one-round dependencies.

Use trusted candidate callbacks only. This is a mutable per-run object.
On callback failure discard the object. Never reuse a partially updated state.
"""
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    name: str                 # independent coordinates, stable across a revision
    scope: str                # family of allowed joins, never a class label
    anchors: frozenset        # typed stable keys, no raw equality across scopes
    payload: object           # local tensors or immutable compact source data

    def __post_init__(self):
        if not self.name or not self.scope or not isinstance(self.anchors,frozenset):
            raise ValueError('Expected a scoped region with immutable anchors')


class Store:
    """clean(region) -> local record
    project(region, clean_record, neighbors) -> revised record.
    neighbors is a tuple of (other_region, other_clean_record) sorted by name.
    It may propose evidence. Only real ERGT admission may introduce transitions.
    """
    def __init__(self, regions, clean, project):
        self.clean=clean
        self.project=project
        self.regions={}
        self.by_key=defaultdict(set)
        self.raw={}
        self.view={}
        self.dependencies={}
        # The oracle starts from records, never by calling revise on a live store.
        for r in regions:
            if r.name in self.regions:
                raise ValueError('Duplicate region')
            self._index(r)
            self.raw[r.name]=clean(r)
        for name in sorted(self.regions):
            self._refresh(name)

    def _keys(self,r):
        return ((r.scope,k) for k in r.anchors)

    def _index(self,r):
        self.regions[r.name]=r
        for k in self._keys(r):
            self.by_key[k].add(r.name)

    def _neighbors(self,r):
        ids=set()
        for k in self._keys(r):
            ids.update(self.by_key.get(k,()))
        ids.discard(r.name)
        return ids

    def _refresh(self,name):
        r=self.regions[name]
        self.dependencies[name]=tuple(sorted(self._neighbors(r)))
        neighbors=tuple((self.regions[k],self.raw[k]) for k in self.dependencies[name])
        self.view[name]=self.project(r,self.raw[name],neighbors)

    def revise(self, upserts=(), remove=()):
        """Counters describe the region layer only. Count real model calls separately."""
        new={}
        for r in upserts:
            if r.name in new:
                raise ValueError('Duplicate revision')
            new[r.name]=r
        remove=set(remove)
        if remove & new.keys() or not remove <= self.regions.keys():
            raise ValueError('Ambiguous revision')
        changed=remove | new.keys()
        affected=set(changed)
        for name in changed:
            if name in self.regions:
                affected.update(self._neighbors(self.regions[name]))
        for name in sorted(changed):
            old=self.regions.pop(name,None)
            if old is not None:
                for k in self._keys(old):
                    self.by_key[k].remove(name)
                    if not self.by_key[k]:
                        del self.by_key[k]
                for d in (self.raw,self.view,self.dependencies):
                    del d[name]
        for name in sorted(new):
            r=new[name]
            self._index(r)
            self.raw[name]=self.clean(r)
        for r in new.values():
            affected.update(self._neighbors(r))
        live=sorted(affected-remove)
        for name in live:
            self._refresh(name)
        return dict(refresh=tuple(live),old_contexts=len(affected-changed),
                    raw_calls=len(new),removed=len(remove))
