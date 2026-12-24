"""One previous request at one pure CPU tensor site, for A3 inference only.

Create a private RowReuse for each frozen model, project, session and site.
Run once per request under torch.inference_mode() with model.eval(). Clear
on cancellation, a skipped invocation, configuration or weights change, or
when the project closes. No global cache, disk writes or final decisions.

Example for a verified row-local operation on [1,N] ids and a boolean mask:

    # Once during session setup
    cache = RowReuse(max_bytes=4 * 1024**2)
    # Inside a single model call
    y = cache.apply(namespace=checkpoint_sha + '/cfg1/first_lookup/v1',
                    rows=(ids, mask), shared=(),
                    compute=lambda lo,hi,t,m: embedding(t) * m[...,None],
                    dim=1, output_dim=1, block_rows=16, enabled=incremental)
    counters = dict(cache.stats)

The example is only valid if this is already the original computation.
Prefer a substantial row-local feature calculation. The callback receives
the half-open slice boundaries and the sliced row tensors. It must be
deterministic, independent of other rows, and free of side effects. Supply
EVERY extra variable tensor read by the callback as shared=(...), even
if captured via a closure, and key immutable scalar settings in namespace.
For a pair score over all columns, the entire column tensor is shared.
Changes there invalidate ALL row blocks. Never omit context for better hits.
No dropout, gradients, training, randomness, in-place changes or autocast.
Use enabled=False for identical chunking without reuse, and independently
compare to the original unsplit calculation before accepting this site.
"""
from threading import Lock


def _nbytes(t):
    return t.numel() * t.element_size()


def _meta(t):
    return (t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset())


def _check(torch, t):
    if (not torch.is_tensor(t) or t.device.type != 'cpu' or t.layout != torch.strided
            or t.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64, torch.float32)
            or t.requires_grad):
        raise ValueError('Expected CPU strided FP32, integer, or mask without gradients')


def _copy(torch, t):
    # Own only the logical slice. A detached view could pin a full model output.
    return t.detach().clone(memory_format=torch.contiguous_format)


def _same(torch, a, b):
    # Byte equality also distinguishes signed zero, NaN payloads and infinity.
    def raw(t):
        flat=t.detach().contiguous().reshape(-1)
        if not flat.numel():return flat
        if flat.stride()[0]!=1:flat=flat.clone(memory_format=torch.contiguous_format)
        return flat.view(torch.uint8)
    return (a.dtype == b.dtype and a.shape == b.shape and torch.equal(raw(a), raw(b)))


def _match(torch, xs, ys):
    return len(xs) == len(ys) and all(_same(torch, x, y) for x, y in zip(xs, ys))


class RowReuse:
    """One generation of retained tensor payload. Byte cap excludes Python
    objects, allocator overhead, current request inputs and assembled output.
    The stats describe only the latest invocation, including misses.
    """
    def __init__(self, max_bytes=8 * 1024**2):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('Invalid tensor payload cap')
        self.max_bytes = max_bytes
        self._lock = Lock()
        self.clear()

    def clear(self):
        with self._lock:
            self._prev = None
            self.stats = dict(reused_blocks=0, recomputed_blocks=0,
                              retained_bytes=0, reused_rows=0, total_rows=0)

    def apply(self, *, namespace, rows, compute, shared=(), dim=1,
              output_dim=1, block_rows=16, enabled=True):
        import torch
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Use one serial cache per session and site')
        try:
            prev, self._prev = self._prev, None  # A failure invalidates all history.
            self.stats = dict(reused_blocks=0, recomputed_blocks=0,
                              retained_bytes=0, reused_rows=0, total_rows=0)
            if not torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cpu'):
                raise RuntimeError('Use FP32 torch.inference_mode without CPU autocast')
            if (not isinstance(namespace, str) or not namespace or len(namespace) > 1024
                    or type(enabled) is not bool or type(block_rows) is not int
                    or block_rows <= 0 or type(dim) is not int or dim < 0
                    or type(output_dim) is not int or output_dim < 0):
                raise ValueError('Invalid cache options')
            if not isinstance(rows, (tuple, list)) or not rows or not isinstance(shared, (tuple, list)):
                raise ValueError('Use tuples of row tensors and shared tensors')
            rows, shared = tuple(rows), tuple(shared)
            for x in rows + shared:
                _check(torch, x)
            if any(x.ndim <= dim for x in rows):
                raise ValueError('Missing input row dimension')
            n = rows[0].shape[dim]
            if n <= 0 or any(x.shape[dim] != n for x in rows):
                raise ValueError('Incompatible row lengths')
            self.stats['total_rows'] = n
            key = (namespace, dim, output_dim, block_rows, torch.get_num_threads(),
                   tuple(map(_meta, rows)), tuple(map(_meta, shared)))
            shared_cost = sum(map(_nbytes, shared))
            active = enabled and self.max_bytes > 0 and shared_cost < self.max_bytes
            if active and prev and prev[0] == key and _match(torch, shared, prev[1]):
                frozen, old, held = prev[1:]
            else:
                prev = None
                frozen = tuple(_copy(torch,x) for x in shared) if active else ()
                old, held = {}, shared_cost if active else 0
            del prev
            new, out = {}, None
            for lo in range(0, n, block_rows):
                size = min(block_rows, n - lo)
                args = tuple(x.narrow(dim, lo, size) for x in rows)
                entry = old.pop(lo, None)
                if entry is not None:
                    held -= entry[2]
                hit = entry is not None and _match(torch, args, entry[0])
                if hit:
                    z = entry[1]
                    self.stats['reused_blocks'] += 1
                    self.stats['reused_rows'] += size
                else:
                    entry = None
                    z = compute(lo, lo + size, *args)
                    self.stats['recomputed_blocks'] += 1
                _check(torch, z)
                if z.ndim <= output_dim or z.shape[output_dim] != size:
                    raise ValueError('Site output has no matching row dimension')
                if out is None:
                    shape = list(z.shape)
                    shape[output_dim] = n
                    out = z.new_empty(tuple(shape))
                dest = out.narrow(output_dim, lo, size)
                if z.dtype != dest.dtype or z.shape != dest.shape:
                    raise ValueError('Inconsistent output blocks')
                dest.copy_(z)
                cost = sum(map(_nbytes, args)) + _nbytes(z)
                if active and held + cost <= self.max_bytes:
                    new[lo] = entry if hit else (tuple(_copy(torch,x) for x in args),
                                                 _copy(torch,z), cost)
                    held += cost
                del z, entry
            if new:
                self._prev = (key, frozen, new, held)
                self.stats['retained_bytes'] = held
            return out
        finally:
            self._lock.release()
