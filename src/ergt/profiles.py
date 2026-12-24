"""Named performance profiles. A profile changes how a reading is computed, never what it says.

    from ergt import profiles
    record, profile = profiles.read(reader, "a3_problem_text", (text,), "OPTIMIZED")

`record` is the reader's ordinary record. `profile` says what was asked, what really ran and why
(keys in PROFILE_KEYS; meaning in docs/PROFILES.md). The code in `ergt.core` is not changed.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from contextlib import contextmanager

PROFILES = ("REFERENCE", "OPTIMIZED", "DIAGNOSTIC", "INCREMENTAL", "EXPERIMENTAL")
PROFILE_KEYS = ("requested", "used", "reason", "fallback", "error_type", "threads",
                "closure_calls", "closure_function", "steps_executed")
A3_TASK, NT3_TASK = "a3_problem_text", "kinship_text"
TASKS = (A3_TASK, NT3_TASK)

_log = logging.getLogger("ergt.profiles")
# The closure is swapped in a module global, so readings through this module run one at a time.
_lock = threading.RLock()


class ProfileError(RuntimeError):
    """A profile could not do what its name says."""


class NonFiniteResult(ProfileError):
    """The optimized path produced a NaN or an infinity."""


class ClosureNotObserved(ProfileError):
    """The optimized closure was installed but never called."""


class ReferenceNotInstalled(ProfileError):
    """Another caller has replaced the reference closure, so REFERENCE would be a false label."""


class DiagnosticMismatch(ProfileError):
    """The two paths differ. Reported by name in the profile record."""


def resolve(task: str, requested: str) -> tuple[str, str]:
    """(profile that will be tried, reason). Unknown names are refused, not replaced."""
    if requested not in PROFILES:
        raise ValueError(f"unknown profile {requested!r}; choose from {PROFILES}")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")
    if requested in ("INCREMENTAL", "EXPERIMENTAL"):
        return "REFERENCE", "not_in_this_build"
    if requested != "REFERENCE" and task == NT3_TASK:
        return "REFERENCE", "no_closure_on_nt3_path"
    return requested, "requested"


class _Observed:
    """What the counting wrapper saw during one request."""

    def __init__(self) -> None:
        self.calls, self.function, self.steps = 0, None, None

    def wrap(self, closure):
        import torch

        def counted(**inputs):
            self.calls += 1
            self.function = f"{closure.__module__}.{closure.__qualname__}"
            result = closure(**inputs)
            for name, value in vars(result).items():
                if torch.is_tensor(value) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise NonFiniteResult(f"closure output {name} is not finite")
            self.steps = (self.steps or 0) + int(result.steps_executed)
            return result

        return counted


@contextmanager
def _optimized(observed: _Observed):
    from .core import native_solver
    from .optimized import frontier_closure
    with frontier_closure():        # restores the reference closure on every exit
        native_solver.product_manifold_geodesic_closure = observed.wrap(
            native_solver.product_manifold_geodesic_closure)
        yield
    if not observed.calls:
        raise ClosureNotObserved("the optimized closure was never called")


def _require_reference() -> None:
    from .core import native_solver, product_geodesic
    if native_solver.product_manifold_geodesic_closure is not product_geodesic.product_manifold_geodesic_closure:
        raise ReferenceNotInstalled("the closure in ergt.core.native_solver is not the reference one")


def _plain(reader, args) -> dict:
    reading = reader.read(*args)
    return reading if isinstance(reading, dict) else reading.to_dict()


def _check_finite(value, where: str = "record") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite(item, f"{where}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise NonFiniteResult(f"{where} is not finite")


def compare_outputs(reference: dict, candidate: dict) -> list[str]:
    """Names of outputs that are not the same bytes. Missing and extra outputs count."""
    import torch
    different = sorted(str(key) for key in reference.keys() ^ candidate.keys())
    for key in reference.keys() & candidate.keys():
        a, b = reference[key], candidate[key]
        if torch.is_tensor(a) and torch.is_tensor(b):
            same = (a.dtype == b.dtype and a.shape == b.shape
                    and a.cpu().numpy().tobytes() == b.cpu().numpy().tobytes())
        else:
            same = type(a) is type(b) and repr(a) == repr(b)
        if not same:
            different.append(str(key))
    return sorted(different)


def _diagnostic(reader, args, observed: _Observed) -> tuple[dict, list[str], Exception | None]:
    """The reference record, names of differing outputs, and an optimized-path error if there was one."""
    text, = args
    tokens = text.split()
    reference = reader.forward(text)
    record = reader.describe(tokens, reference).to_dict()
    try:
        with _optimized(observed):
            candidate = reader.forward(text)
        other = reader.describe(tokens, candidate).to_dict()
    except Exception as error:      # the reference answer above is already complete
        return record, [], error.with_traceback(None)
    different = compare_outputs(reference, candidate)
    if json.dumps(record) != json.dumps(other):
        different.append("record")
    return record, different, None


def read(reader, task: str, args: tuple, requested: str = "REFERENCE") -> tuple[dict, dict]:
    """Read with one profile. `args` are the positional arguments of `reader.read`.

    If the requested path raises, the reference reads the same input again and the record says so.
    An input the reference also refuses raises the reference's own exception: that is not a fallback.
    """
    import torch
    path, reason = resolve(task, requested)
    observed, error = _Observed(), None
    used, record = "REFERENCE", None
    with _lock:
        if task == A3_TASK:
            _require_reference()
        if path == "OPTIMIZED":
            try:
                with _optimized(observed):
                    record = _plain(reader, args)
                _check_finite(record)
                used = "OPTIMIZED"
            except Exception as caught:
                # without the traceback, whose frames would keep the failed tensors alive
                error, reason, record = caught.with_traceback(None), "optimized_path_failed", None
        elif path == "DIAGNOSTIC":
            record, different, error = _diagnostic(reader, args, observed)
            if error is not None:
                reason = "optimized_path_failed"
            elif different:
                error, reason = DiagnosticMismatch(", ".join(different)), "diagnostic_mismatch"
            else:
                used, reason = "DIAGNOSTIC", "outputs_equal"
        if record is None:          # outside `except`, so a refusal looks exactly as in REFERENCE
            record = _plain(reader, args)
    if error is not None:
        level = logging.ERROR if isinstance(error, DiagnosticMismatch) else logging.WARNING
        _log.log(level, "%s: %s: %s; the reference answer was returned", reason, type(error).__name__, error)
    return record, {
        "requested": requested, "used": used, "reason": reason,
        "fallback": error is not None or reason == "not_in_this_build",
        "error_type": None if error is None else type(error).__name__,
        "threads": torch.get_num_threads(), "closure_calls": observed.calls,
        "closure_function": observed.function, "steps_executed": observed.steps,
    }
