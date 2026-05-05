"""MCS / rank stability and convergence metrics (Phase 2 Sprint 5).

Implements ``docs/metrics.md`` Sec. 2.4-2.5:

* MCS variance within a sliding window
* MCS oscillation rate -- count of MCS reversals per slot
* Rank instability -- count of RI changes per slot
* Recovery time after attack onset -- slots to return within 1 step
  of the benign trajectory
* OLLA / SALAD convergence indicators

These metrics are central to RQ3 because oscillatory tampering is
designed to push them up; a successful ZT-LA defense should bring
them back down toward the benign baseline.

References
----------
* ``docs/metrics.md`` Sec. 2.4 -- MCS / rank stability
* ``docs/metrics.md`` Sec. 2.5 -- OLLA / SALAD convergence
* Closing the Loop Sec. III.5.3 -- oscillatory tampering, the
  attack class these metrics are designed to characterize.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "mcs_oscillation_rate",
    "mcs_variance",
    "rank_oscillation_rate",
    "recovery_time_slots",
]


_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"Stability metric input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


# ---------------------------------------------------------------------------
# MCS variance
# ---------------------------------------------------------------------------


def mcs_variance(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Population variance of the MCS index over a window.

    Reported in MCS-index units (not converted to dB or spectral
    efficiency). Empty windows return ``0.0``.
    """
    mcs = _column(window, "mcs").astype(np.float64)
    if mcs.size < 2:
        return 0.0
    return float(np.var(mcs))


# ---------------------------------------------------------------------------
# MCS oscillation: count of direction reversals
# ---------------------------------------------------------------------------


def mcs_oscillation_rate(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Per-slot count of MCS direction reversals.

    A "reversal" is a slot ``t`` such that the sign of
    ``mcs[t+1] - mcs[t]`` is opposite of ``mcs[t] - mcs[t-1]`` (and
    both deltas are non-zero). Plateaus (zero delta) do not count
    as reversals because oscillatory tampering's harm signature is
    *thrash*, not stasis.

    Returns
    -------
    float
        Reversals per slot in ``[0, 1]``. Empty/short windows return
        ``0.0``.
    """
    mcs = _column(window, "mcs").astype(np.int64)
    if mcs.size < 3:
        return 0.0

    deltas = np.diff(mcs)
    sign = np.sign(deltas)
    # A reversal requires both adjacent deltas non-zero and of
    # opposite sign. ``sign[i] * sign[i+1] < 0`` captures this in
    # one numpy expression.
    pair_products = sign[:-1] * sign[1:]
    reversals = int(np.sum(pair_products < 0))
    return reversals / mcs.size


# ---------------------------------------------------------------------------
# Rank instability
# ---------------------------------------------------------------------------


def rank_oscillation_rate(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Per-slot count of RI changes.

    Sprint 5 fixes ``rank == 1`` everywhere (single-UE SISO), so this
    metric is identically ``0.0`` for current traces. The function is
    surfaced now so Sprint 6+ MIMO traces can use it without
    introducing a new module.
    """
    rank = _column(window, "rank").astype(np.int64)
    if rank.size < 2:
        return 0.0
    changes = int(np.sum(rank[1:] != rank[:-1]))
    return changes / rank.size


# ---------------------------------------------------------------------------
# Recovery time
# ---------------------------------------------------------------------------


def recovery_time_slots(
    test_window: _WindowInput,  # type: ignore[valid-type]
    benign_window: _WindowInput,  # type: ignore[valid-type]
    *,
    attack_onset_slot: int,
    mcs_tolerance: int = 1,
) -> int:
    """Slots after attack onset for the test MCS to recover.

    Defined as the smallest ``k`` such that ``|mcs_test[t] -
    mcs_benign[t]| <= mcs_tolerance`` for all ``t >=
    attack_onset_slot + k``. Returns ``len - attack_onset`` if the
    test trace never re-converges within the trace's length.

    Parameters
    ----------
    test_window, benign_window
        The two legs of a paired experiment.
    attack_onset_slot
        Slot index at which the attack starts firing. ``0`` for
        always-on attacks.
    mcs_tolerance
        Max MCS distance between test and benign that still counts
        as "recovered". Default ``1`` per ``docs/metrics.md`` Sec.
        2.4.

    Returns
    -------
    int
        Slot count from attack onset to recovery. ``0`` means the
        traces were within tolerance at the onset slot.
    """
    mcs_test = _column(test_window, "mcs").astype(np.int64)
    mcs_benign = _column(benign_window, "mcs").astype(np.int64)
    n = int(min(mcs_test.size, mcs_benign.size))
    onset = int(attack_onset_slot)

    if onset >= n:
        return 0
    if mcs_test.size != mcs_benign.size:
        # Conservative: if the legs are not paired-aligned at all,
        # we cannot meaningfully report a recovery time.
        return n - onset

    diff = np.abs(mcs_test[onset:] - mcs_benign[onset:])
    within = diff <= int(mcs_tolerance)

    # Find the smallest k such that within[k:] is all True.
    # Equivalent: the position right after the last violator.
    if bool(np.all(within)):
        return 0

    # The last index where within == False:
    last_violation = int(np.max(np.where(~within)[0]))
    return last_violation + 1
