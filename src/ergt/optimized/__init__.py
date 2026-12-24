"""Validated optimizations. They are opt-in and leave the reference code in `ergt.core` unchanged."""
from .frontier import frontier_closure, frontier_geodesic_closure

__all__ = ["frontier_closure", "frontier_geodesic_closure"]
