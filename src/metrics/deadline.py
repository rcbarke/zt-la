"""URLLC deadline-miss metrics (Phase 2 Sprint 5).

Implements ``docs/metrics.md`` Sec. 2.3:

* p50 / p95 / p99 deadline-miss rates
* Per-attack-class deadline-miss distributions (caller-side stratified)
* Targeted-tail-conditional deadline-miss rate

Sprint 5 simplification
-----------------------
The Sprint 5 outcome model treats each slot as a single transport-
block attempt. A URLLC packet is considered to "miss its deadline"
when ``urllc_packet_present == True`` and ``urllc_deadline_met ==
False``. The Sprint 5 harness sets these flags so a slot counts as
URLLC if the (configurable) packet schedule fires there, and the
deadline is met iff the slot was decoded successfully on the first
attempt. Phase 3+ replaces the per-slot binary with HARQ-aware
deadline accounting (a packet's deadline can be met by the second
or third HARQ retransmission if it lands within the budget).

Phase ASR Analysis Sprint A
---------------------------
:data:`PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S` records the
paper's Section III interpretation of the URLLC deadline window
(= 0.1 s, i.e. 100 ms). The value is *the paper's interpretation*
of the 200-slot trace at numerology mu=1; per paper Section IX
limitation (ii), the offline harness has no slot-clocked PHY, so
the 100 ms window is the paper-side interpretation, not an
instrumented execution time. The vignette emitter stamps this
value into every artifact's ``numerology`` block so a reviewer
can verify the paper claim and the artifact's numerology
side-by-side. ASR-G2 asserts internal consistency
(``n_slots * slot_duration_s == PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S``
within float64 epsilon).

References
----------
* ``docs/metrics.md`` Sec. 2.3 -- the deadline-miss reporting
  discipline.
* Closing the Loop Sec. III.4 -- why URLLC headlines are tail
  metrics, not means.
* Closing the Loop Sec. IX limitation (ii) -- no wall-clock slot
  semantics; the 100 ms window is the paper's interpretation, not
  an instrumented execution time.
* PEER_REVIEW.md Sprint A -- the numerology-interpretation chain
  this constant closes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S",
    "deadline_miss_distribution",
    "deadline_miss_percentile",
    "deadline_miss_rate",
]


# ---------------------------------------------------------------------------
# Paper-side interpretation constant (Phase ASR Analysis Sprint A)
# ---------------------------------------------------------------------------


PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S: float = 0.1
"""The paper's Section III URLLC deadline-window *interpretation*
in seconds. Closes the numerology-interpretation chain

    n_slots (sweep yaml) * slot_duration_s (TS 38.211 Sec. 4.3.2)
        == PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S
        (= 0.1 s = 100 ms)

at v1 numerology (mu=1, n_slots=200, T_slot=0.5 ms). Per paper
Section IX limitation (ii), this is the paper-side
interpretation of the iteration count, **not** an instrumented
execution time. A future v2 dataset at mu=2 with n_slots=400
would satisfy the same equality (400 * 0.25 ms = 0.1 s); a
misconfigured run at mu=1 with n_slots=100 would fail ASR-G2.
"""


_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"Deadline metric input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


# ---------------------------------------------------------------------------
# Mean deadline-miss rate
# ---------------------------------------------------------------------------


def deadline_miss_rate(window: _WindowInput) -> float:  # type: ignore[valid-type]
    """Fraction of URLLC packets that missed their deadline.

    Denominator is the number of slots with
    ``urllc_packet_present == True``. Returns ``0.0`` when no URLLC
    packets are present in the window (vacuously: there are no
    misses to count).
    """
    urllc_present = _column(window, "urllc_packet_present").astype(np.bool_)
    urllc_met = _column(window, "urllc_deadline_met").astype(np.bool_)

    n_urllc = int(np.sum(urllc_present))
    if n_urllc == 0:
        return 0.0

    n_missed = int(np.sum(urllc_present & ~urllc_met))
    return n_missed / n_urllc


# ---------------------------------------------------------------------------
# Distribution-aware reporting (p50 / p95 / p99)
# ---------------------------------------------------------------------------


def deadline_miss_distribution(
    window: _WindowInput,  # type: ignore[valid-type]
    *,
    bin_size: int = 50,
) -> np.ndarray:
    """Per-bin deadline-miss rates for the trace.

    Splits the trace into contiguous bins of ``bin_size`` slots and
    reports the deadline-miss rate within each bin. The trailing
    incomplete bin is included if it contains any URLLC packets;
    discarded otherwise. Bins with zero URLLC packets are reported
    as ``np.nan`` so callers can mask them when computing tail
    percentiles.

    The distribution is the input to
    :func:`deadline_miss_percentile`; the binning approach lets us
    surface tail behavior even when individual slot rates are 0/1.

    Parameters
    ----------
    window
        Trace window.
    bin_size
        Number of slots per bin. Default ``50``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_bins,)`` float64 array of per-bin miss rates.
    """
    if int(bin_size) < 1:
        raise ValueError(f"bin_size must be >= 1, got {bin_size}")

    urllc_present = _column(window, "urllc_packet_present").astype(np.bool_)
    urllc_met = _column(window, "urllc_deadline_met").astype(np.bool_)
    n = int(urllc_present.shape[0])

    if n == 0:
        return np.empty((0,), dtype=np.float64)

    n_full = n // int(bin_size)
    has_remainder = (n % int(bin_size)) > 0

    rates: list[float] = []
    for i in range(n_full):
        a = i * int(bin_size)
        b = a + int(bin_size)
        n_urllc = int(np.sum(urllc_present[a:b]))
        if n_urllc == 0:
            rates.append(float("nan"))
            continue
        n_missed = int(np.sum(urllc_present[a:b] & ~urllc_met[a:b]))
        rates.append(n_missed / n_urllc)

    if has_remainder:
        a = n_full * int(bin_size)
        n_urllc = int(np.sum(urllc_present[a:]))
        if n_urllc > 0:
            n_missed = int(np.sum(urllc_present[a:] & ~urllc_met[a:]))
            rates.append(n_missed / n_urllc)

    return np.asarray(rates, dtype=np.float64)


def deadline_miss_percentile(
    window: _WindowInput,  # type: ignore[valid-type]
    *,
    percentile: float,
    bin_size: int = 50,
) -> float:
    """A single percentile of the per-bin deadline-miss distribution.

    Parameters
    ----------
    window
        Trace window.
    percentile
        Percentile in ``[0, 100]``. ``50`` for median, ``95`` /
        ``99`` for the URLLC tail.
    bin_size
        Forwarded to :func:`deadline_miss_distribution`.

    Returns
    -------
    float
        The requested percentile of the per-bin miss-rate
        distribution. Returns ``0.0`` if there are no URLLC packets
        in the window.
    """
    if not 0.0 <= float(percentile) <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")

    distrib = deadline_miss_distribution(window, bin_size=bin_size)
    valid = distrib[~np.isnan(distrib)]
    if valid.size == 0:
        return 0.0
    return float(np.percentile(valid, float(percentile)))
