"""BLER, outage, and reliability metrics (Phase 2 Sprint 5).

Implements the reliability KPIs from ``docs/metrics.md`` Sec. 2.1-2.3:

* Empirical BLER over a sliding window
* BLER target deviation ``|BLER_emp - tau|``
* Worst-window BLER within an experiment
* BLER cliff events (windows exceeding ``10 * tau``)
* Outage probability after HARQ retransmission

All functions accept either a list of :class:`WheatleyCSIRecord` or
the dict-of-columns form, mirroring :mod:`metrics.rue`. They always
return Python scalars or 1-D numpy arrays so downstream metric
aggregators can treat outputs uniformly.

Sprint 5 simplifications
------------------------
The Sprint 5 outcome model (SALAD sigmoid + Bernoulli HARQ) does not
explicitly model HARQ retransmissions; we treat each slot as one
transport-block attempt. Outage is therefore reported as the per-slot
NACK rate, which is a correct lower bound -- a real HARQ stack would
retry up to ``max_harq_attempts`` and only declare outage on
``max_harq_attempts`` consecutive NACKs. Phase 3 (full Sionna SYS
PHYAbstraction) replaces this with the standard HARQ accounting.

References
----------
* ``docs/metrics.md`` Sec. 2 -- the reliability headline metrics.
* Closing the Loop Sec. VI -- the worst-window / cliff-event reporting
  discipline for URLLC.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "bler_cliff_events",
    "bler_target_deviation",
    "empirical_bler",
    "outage_probability",
    "sliding_window_bler",
    "worst_window_bler",
]


_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    """Same dispatch as :mod:`metrics.rue`. Kept module-private here
    so the two metric modules stay independently importable.
    """
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"BLER metric input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


# ---------------------------------------------------------------------------
# Empirical BLER (the headline KPI)
# ---------------------------------------------------------------------------


def empirical_bler(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Mean empirical BLER across a window.

    Computed as ``(# undecoded slots) / (# scheduled slots)``. Slots
    with ``num_allocated_re == 0`` (UE not scheduled) are excluded
    from both numerator and denominator. Returns ``0.0`` for an
    empty window or a window with no scheduled slots.
    """
    decoded = _column(window, "decoded").astype(np.bool_)
    num_re = _column(window, "num_allocated_re").astype(np.int64)

    scheduled = num_re > 0
    n_sched = int(np.sum(scheduled))
    if n_sched == 0:
        return 0.0

    n_errors = int(np.sum(scheduled & ~decoded))
    return n_errors / n_sched


def bler_target_deviation(window: _WindowInput, *, tau: float) -> float:  # type: ignore[valid-type]
    """Absolute deviation of empirical BLER from target ``tau``.

    Formula::

        |BLER_emp - tau|

    Reported alongside :func:`empirical_bler` to make over-shooting
    vs. under-shooting visible (the target is a regulated quantity,
    not just a maximum).
    """
    return abs(empirical_bler(window) - float(tau))


# ---------------------------------------------------------------------------
# Sliding-window BLER and tail metrics
# ---------------------------------------------------------------------------


def sliding_window_bler(
    window: _WindowInput,  # type: ignore[valid-type]
    *,
    window_len: int,
) -> np.ndarray:
    """Per-slot BLER over a trailing window of length ``window_len``.

    For each slot ``t``, computes the empirical BLER over slots
    ``[t - window_len + 1, t]``, restricted to scheduled slots in
    that interval. Slots whose trailing window contains no scheduled
    slots are reported as ``np.nan`` (so callers can mask them).

    Parameters
    ----------
    window
        Trace window.
    window_len
        Number of slots in the trailing window. Must be >= 1.

    Returns
    -------
    numpy.ndarray
        Shape ``(N,)`` float64 array of empirical BLERs. Same length
        as the input window.

    Notes
    -----
    The implementation uses cumulative sums for O(N) cost, not a
    rolling Python loop. The verifier in Phase 5 will call this on
    long traces, so the constant factor matters.
    """
    if int(window_len) < 1:
        raise ValueError(f"window_len must be >= 1, got {window_len}")

    decoded = _column(window, "decoded").astype(np.bool_)
    num_re = _column(window, "num_allocated_re").astype(np.int64)
    n = int(decoded.shape[0])

    if n == 0:
        return np.empty((0,), dtype=np.float64)

    scheduled = (num_re > 0).astype(np.int64)
    errors = (scheduled.astype(np.bool_) & ~decoded).astype(np.int64)

    # Prefix sums (length n+1), so a window over [a, b) is
    # prefix[b] - prefix[a] -- the standard O(1) windowed-sum trick.
    prefix_sched = np.concatenate(([0], np.cumsum(scheduled)))
    prefix_errors = np.concatenate(([0], np.cumsum(errors)))

    out = np.full(n, np.nan, dtype=np.float64)
    w = int(window_len)
    for t in range(n):
        start = max(0, t - w + 1)
        end = t + 1
        s = int(prefix_sched[end] - prefix_sched[start])
        e = int(prefix_errors[end] - prefix_errors[start])
        if s > 0:
            out[t] = e / s
    return out


def worst_window_bler(
    window: _WindowInput,  # type: ignore[valid-type]
    *,
    window_len: int,
) -> float:
    """Maximum sliding-window BLER over the trace.

    NaN-aware: ignores trailing windows that contain no scheduled
    slots. Returns ``0.0`` if every window is NaN.
    """
    swb = sliding_window_bler(window, window_len=window_len)
    if swb.size == 0:
        return 0.0
    valid = swb[~np.isnan(swb)]
    if valid.size == 0:
        return 0.0
    return float(np.max(valid))


def bler_cliff_events(
    window: _WindowInput,  # type: ignore[valid-type]
    *,
    window_len: int,
    tau: float,
    cliff_multiplier: float = 10.0,
) -> int:
    """Count of trailing windows with BLER above ``cliff_multiplier * tau``.

    A "cliff event" is a trailing window in which the empirical BLER
    blew past the target by more than the configured multiplier.
    Default multiplier is 10x per ``docs/metrics.md`` Sec. 2.1.
    """
    swb = sliding_window_bler(window, window_len=window_len)
    threshold = float(cliff_multiplier) * float(tau)
    valid = swb[~np.isnan(swb)]
    return int(np.sum(valid > threshold))


# ---------------------------------------------------------------------------
# Outage probability
# ---------------------------------------------------------------------------


def outage_probability(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Probability of transport-block outage.

    In Sprint 5 (no HARQ retransmission accounting) this collapses to
    :func:`empirical_bler`. The function is exposed separately so
    Phase 3+ can replace its body with the proper "all HARQ attempts
    exhausted" accounting without forcing call sites to change.

    Returns
    -------
    float
        Probability in ``[0, 1]``.
    """
    return empirical_bler(window)
