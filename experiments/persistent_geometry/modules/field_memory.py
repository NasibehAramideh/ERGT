"""Experimental Eq. 1 residual and long-term Eq. 8 estimator for the A3 pilot.

No project imports. No automatic matching, I/O, model training or global state.
See FIELD.md for inputs, treatment controls and the strict provenance rules.
"""
from fractions import Fraction
import json
import math

MAX_ROWS = 16
MAX_WIDTH = 512
GAIN = 1 / 16


def _name(value):
    if type(value) is not str or not value.strip() or len(value) > 256:
        raise ValueError("Expected a nonempty bounded local identifier")
    return value


def _number(x, low, high):
    if type(x) not in (int, float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError("Value outside the finite pilot range")
    return float(x)


def _field(x):
    import torch
    if (not torch.is_tensor(x) or x.layout != torch.strided or x.device.type != "cpu"
            or x.dtype != torch.float32 or x.requires_grad or x.ndim != 3 or x.shape[0] != 1
            or not 1 <= x.shape[1] <= 768 or not 1 <= x.shape[2] <= MAX_WIDTH):
        raise ValueError("Expected an unpadded [1,N,d] CPU FP32 inference tensor")


def _matches(rows, n):
    if type(rows) is not dict or len(rows) > MAX_ROWS:
        raise ValueError("Expected at most 16 explicit occurrence matches")
    for i, anchor in rows.items():
        if type(i) is not int or not 0 <= i < n:
            raise ValueError("Invalid occurrence index")
        _name(anchor)
    return sorted(rows.items())


def capture(psi, *, scope, episode, rows):
    """Copy only selected clean donor rows. No views into the original storage."""
    import torch
    _field(psi)
    saved = {}
    for i, anchor in _matches(rows, psi.shape[1]):
        if anchor in saved:
            raise ValueError("Ambiguous donor anchor")
        row = psi[0, i]
        if not torch.isfinite(row).all().item():
            raise ValueError("Nonfinite donor row")
        # Uniform scale preserves direction. Bound the largest absolute component.
        saved[anchor] = (row / row.abs().amax().clamp_min(1.0)).tolist()
    return dict(version=1, scope=_name(scope), episode=_name(episode),
                width=psi.shape[2], rows=saved)


def _snapshot(s):
    if (type(s) is not dict or set(s) != {"version", "scope", "episode", "width", "rows"}
            or type(s["version"]) is not int or s["version"] != 1
            or type(s["width"]) is not int or not 1 <= s["width"] <= MAX_WIDTH
            or type(s["rows"]) is not dict or len(s["rows"]) > MAX_ROWS):
        raise ValueError("Invalid local snapshot")
    _name(s["scope"])
    _name(s["episode"])
    for anchor, values in s["rows"].items():
        _name(anchor)
        if type(values) is not list or len(values) != s["width"]:
            raise ValueError("Inconsistent donor width")
        for value in values:
            _number(value, -1, 1)
    return s


def _unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("Duplicate JSON object key")
        out[key] = value
    return out


def _parse(text):
    if type(text) is not str or len(text) > 4_194_304:
        raise ValueError("Invalid pilot JSON size")
    return json.loads(text, object_pairs_hook=_unique)


def load_snapshot(text):
    return _snapshot(_parse(text))


def inject(z, snapshot, *, scope, episode, rows, strength=GAIN):
    """Return the modified pre-f_psi sum. Identity controls return the input object."""
    if _number(strength, 0, GAIN) not in (0, GAIN):
        raise ValueError("Use 0 or 1/16 only")
    if strength == 0 or snapshot is None:
        return z
    import torch
    _field(z)
    s = _snapshot(snapshot)
    if _name(scope) != s["scope"]:
        return z  # Negative control excludes the snapshot without applying it.
    if _name(episode) == s["episode"]:
        raise ValueError("A target cannot be its own donor")
    if s["width"] != z.shape[2]:
        raise ValueError("Field width mismatch")
    out = z
    for i, anchor in _matches(rows, z.shape[1]):
        values = s["rows"].get(anchor)
        if not values or not any(values):
            continue
        if out is z:
            out = z.clone()
        out[0, i].add_(torch.tensor(values, dtype=z.dtype, device="cpu"), alpha=GAIN)
        if not torch.isfinite(out[0, i]).all().item():
            raise ValueError("Nonfinite residual result")
    return out


def _key(key):
    if type(key) is not tuple or len(key) != 4:
        raise ValueError("Expected (scope, world, source anchor, target anchor)")
    scope, world, a, b = key
    if type(world) is not int or not 0 <= world < 8:
        raise ValueError("Expected an ERGT world index")
    return _name(scope), world, _name(a), _name(b)


class ScopedLedger:
    """One independent observation per lineage per directed scoped key.

    Both indices are updated only for keys belonging to the replaced lineage.
    Estimates use exact binary rational operands and one final float conversion.
    """

    def __init__(self):
        self._by_source = {}
        self._by_key = {}

    def replace(self, lineage, observations):
        """Replace ALL observations of one lineage. Return affected keys."""
        lineage = _name(lineage)
        if type(observations) is not dict:
            raise ValueError("Expected a mapping from directed keys to (E_obs, q)")
        new = {}
        for key, pair in observations.items():
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise ValueError("Invalid observation")
            edge, q = (_number(v, 0, 1) for v in pair)
            if q <= 0:
                raise ValueError("Observation weight must be positive")
            new[_key(key)] = (edge or 0.0, q)
        old = self._by_source.get(lineage, {})
        changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
        for key in changed:
            if key in new:
                self._by_key.setdefault(key, {})[lineage] = new[key]
            else:
                entries = self._by_key[key]
                del entries[lineage]
                if not entries:
                    del self._by_key[key]
        if new:
            self._by_source[lineage] = new
        else:
            self._by_source.pop(lineage, None)
        return tuple(sorted(changed))

    def retract(self, lineage):
        return self.replace(lineage, {})

    def estimate(self, key, *, exclude=None):
        """Return geometric weight or None for no evidence. Exclude the target lineage."""
        if exclude is not None:
            _name(exclude)
        entries = self._by_key.get(_key(key), {})
        total = Fraction(0)
        weighted = Fraction(0)
        for source in sorted(entries):
            if source != exclude:
                edge, q = map(Fraction, entries[source])
                total += q
                weighted += q * edge
        return float(weighted / total) if total else None

    def dumps(self):
        records = [[s, [[list(k), obs[k]] for k in sorted(obs)]]
                   for s, obs in sorted(self._by_source.items())]
        text = json.dumps([1, records], allow_nan=False, separators=(",", ":"))
        if len(text) > 4_194_304:
            raise ValueError("Ledger exceeds the pilot JSON limit")
        return text

    @classmethod
    def loads(cls, text):
        data = _parse(text)
        if (type(data) is not list or len(data) != 2 or type(data[0]) is not int
                or data[0] != 1 or type(data[1]) is not list):
            raise ValueError("Unknown ledger schema")
        result = cls()
        for record in data[1]:
            if type(record) is not list or len(record) != 2 or type(record[1]) is not list or not record[1]:
                raise ValueError("Expected nonempty source records")
            source = _name(record[0])
            if source in result._by_source:
                raise ValueError("Duplicate lineage")
            observations = {}
            for entry in record[1]:
                if type(entry) is not list or len(entry) != 2 or type(entry[0]) is not list:
                    raise ValueError("Invalid ledger entry")
                key = _key(tuple(entry[0]))
                if key in observations:
                    raise ValueError("Duplicate observation")
                observations[key] = entry[1]
            result.replace(source, observations)
        return result
