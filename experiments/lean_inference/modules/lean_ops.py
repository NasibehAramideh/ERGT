"""Optional memory helpers for the frozen ERGT CPU inference path.

Example for x with shape [batch, tokens, features], ONLY if the original
expression is the same direct subtraction, square and feature sum.

    def block(lo, hi):
        lhs = x[:, lo:hi, None, :]
        rhs = x[:, None, :, :]
        return (lhs - rhs).square().sum(dim=-1)

    d2 = tiled_rows(x.shape[1], block, tile_rows=32, stats=request_stats)

Copy the site's actual operations, dtype, masks, reduction axes and order.
Slice source rows only. Keep every target column. Leave global reductions,
normalization across source rows and selection outside the callback.
The output still requires a full matrix. Only scratch space inside the
callback is tiled. Never close over a precomputed dense pairwise difference.
A different kernel shape may affect rounding. Validate externally against
the reference before enabling. No mutable global state or torch import at
module load time.
"""
from collections.abc import Mapping


def tiled_rows(n, compute, *, row_dim=-2, tile_rows=32, stats=None):
    """Assemble one CPU FP32 result with adjacent source and target axes.

    compute(start, stop) returns a tensor of shape [..., stop-start, n, ...].
    row_dim indexes the source axis, e.g. -3 for [batch, rows, n, features].
    Pass a new stats dict per request to record completed blocks, maximum
    actual rows per block and cumulative rows across all calls.
    """
    import torch
    if not torch.is_inference_mode_enabled():
        raise RuntimeError("Use torch.inference_mode() for tiled inference")
    if type(n) is not int or type(tile_rows) is not int or min(n, tile_rows) <= 0:
        raise ValueError("Positive integer n and tile_rows required")
    if type(row_dim) is not int:
        raise TypeError("row_dim must be an integer")
    out = None
    for lo in range(0, n, tile_rows):
        hi = min(n, lo + tile_rows)
        block = compute(lo, hi)
        if not (torch.is_tensor(block) and block.device.type == 'cpu'
                and block.dtype == torch.float32 and block.layout == torch.strided):
            raise TypeError("Expected one strided CPU float32 tensor")
        shape = list(block.shape)
        axis = row_dim if row_dim >= 0 else len(shape) + row_dim
        if not 0 <= axis < len(shape) - 1 or shape[axis:axis+2] != [hi - lo, n]:
            raise ValueError("The source slice must retain all target columns")
        shape[axis] = n
        if out is None:
            out = block.new_empty(tuple(shape))
        elif tuple(shape) != tuple(out.shape):
            raise ValueError("Inconsistent output dimensions across tiles")
        out.narrow(axis, lo, hi - lo).copy_(block)
        del block
        if stats is not None:
            stats['tile_calls'] = stats.get('tile_calls', 0) + 1
            stats['tile_rows'] = max(stats.get('tile_rows', 0), hi - lo)
            stats['rows_processed'] = stats.get('rows_processed', 0) + hi - lo
    return out


def storage_bytes(tree):
    """Count distinct CPU backing storage bytes retained by tensor views.

    Traverses mapping values and list/tuple items without cloning. Includes
    the full backing storage of even a tiny slice. Excludes Python objects
    and allocator overhead. This measures retained buffers only. Read peak
    process memory independently in a fresh worker.
    """
    import torch
    spans = set()
    seen = set()
    pending = [tree]
    while pending:
        v = pending.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if torch.is_tensor(v):
            if v.device.type != 'cpu' or v.layout != torch.strided:
                raise TypeError("Accounting supports only strided CPU tensors")
            storage = v.untyped_storage()
            start = int(storage.data_ptr())
            spans.add((start, start + int(storage.nbytes())))
        elif isinstance(v, Mapping):
            pending.extend(v.values())
        elif isinstance(v, (list, tuple)):
            pending.extend(v)
    total = end = 0
    for start, stop in sorted(spans):
        total += max(0, stop - max(start, end))
        end = max(stop, end)
    return total
