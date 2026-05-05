"""Radio Resource Utilization Efficiency (RUE) metrics (Phase 2 Sprint 5).

Implements Eqs. 5-7 of the paper / ``docs/metrics.md`` Sec. 4.2.
The "scheduled RUE" baseline regression target under Boccuzzi's
documented assumptions (28/40 DL slots, 11/14 data symbols,
``R_code = 0.92578``, ``eta_BW = 0.982``, ``eta_CP = 0.933``,
full PRB allocation) is approximately ``0.4665``, which matches the
"5G downlink RUE approximately 47%" headline in Boccuzzi (2025).
This is the Sprint 5 RUE regression gate, asserted in
``tests/integration/test_offline_runner.py``.

Public API
----------
* :class:`RUEParams` -- dataclass holding ``eta_BW``, ``eta_CP``,
  ``num_prb_max``, and ``num_sym``. Constructed once from the
  scheduling configuration; passed to every windowed call.
* :func:`rue_sched`  -- Eq. 5: scheduled RUE for a window.
* :func:`rue_good`   -- Eq. 6: goodput-weighted RUE for a window.
* :func:`rue_waste`  -- Eq. 7: ``RUE_sched - RUE_good``.
* :func:`delta_rue_good` -- Eq. 7 second clause: paired delta.

All four functions accept either:

* A list of :class:`WheatleyCSIRecord` (the Sprint 5 trace shape), or
* A dict of column arrays (the column form produced by
  :func:`harness.schema.records_to_columns`, useful for very large
  windows that should not pay the per-record Python overhead).

The dict form is the "fast path" for Phase 5 verifier training; the
record form is the "convenient path" for ad-hoc analysis. Both are
fully equivalent.

Every function returns a Python ``float`` even though the underlying
arithmetic is in numpy. This is deliberate: RUE is reported per-window
to a metrics aggregator, so a scalar return is more ergonomic than a
0-d array.

References
----------
* Boccuzzi 2025: "Spectral efficiency considerations for 6G",
  Eq. 5 layout and the 47% baseline.
* Closing the Loop Sec. VI, Eqs. 5-7.
* ``docs/metrics.md`` Sec. 4.2 for attack-signature directional
  expectations (``RUE_waste`` rises under over-reporting, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "RUEParams",
    "delta_rue_good",
    "rue_good",
    "rue_sched",
    "rue_waste",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RUEParams:
    """Per-cell RUE constants (Eq. 5).

    These are TDD-pattern and numerology constants that do not vary
    slot-to-slot. Built once per scheduling configuration and reused
    for every windowed call.

    Attributes
    ----------
    eta_BW
        Occupied-bandwidth utilization
        ``eta_BW = (N_PRB_max * 12 * delta_f) / B``. Boccuzzi's
        example uses ``0.982`` for a 273-PRB / 100-MHz / 30-kHz SCS
        carrier.
    eta_CP
        Cyclic-prefix overhead factor. Boccuzzi's example uses
        ``0.933`` for normal CP at 30-kHz SCS.
    num_prb_max
        ``N_PRB^max`` -- the carrier's maximum schedulable PRB count.
        273 for a 100 MHz, 30 kHz SCS carrier.
    num_sym
        OFDM symbols per slot. Always ``14`` for normal CP.
    """

    eta_BW: float
    """Occupied-bandwidth utilization. Dimensionless."""

    eta_CP: float
    """Cyclic-prefix overhead factor. Dimensionless."""

    num_prb_max: int
    """``N_PRB^max`` carrier capacity in PRBs."""

    num_sym: int = 14
    """OFDM symbols per slot. Always 14 for normal CP."""

    @classmethod
    def boccuzzi_example(cls) -> RUEParams:
        """Construct the parameter bundle from Boccuzzi (2025)'s
        47%-baseline example. Used by the Sprint 5 RUE regression
        gate.
        """
        return cls(
            eta_BW=0.982,
            eta_CP=0.933,
            num_prb_max=273,
            num_sym=14,
        )


# ---------------------------------------------------------------------------
# Internal helpers: accept either list-of-records or dict-of-columns
# ---------------------------------------------------------------------------

#: Type of the input accepted by every public RUE function. The list
#: form is convenient for ad-hoc analysis; the dict form is the
#: zero-copy fast path for verifier training (avoids one Python
#: object-attr lookup per slot per field).
_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    """Extract a column as a 1-D numpy array.

    Accepts either the list-of-records form or the dict-of-columns
    form. The dict path is zero-copy; the list path materializes a
    1-D array of the appropriate dtype.
    """
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"RUE input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def _window_len(window: object) -> int:
    """Number of slots in the window. Used as ``|W|`` in Eq. 5."""
    if isinstance(window, dict):
        # All columns are the same length; pick any.
        if not window:
            return 0
        any_col = next(iter(window.values()))
        return int(np.asarray(any_col).shape[0])
    if isinstance(window, list):
        return len(window)
    raise TypeError(
        f"RUE input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


# ---------------------------------------------------------------------------
# Eq. 5: Scheduled RUE
# ---------------------------------------------------------------------------


def rue_sched(window: _WindowInput, params: RUEParams) -> float:  # type: ignore[valid-type]
    """Scheduled RUE for a window (Eq. 5).

    Formula::

        RUE_sched = eta_BW * eta_CP
                  * sum_{t in W} 1_DL(t) * N_PRB,t * N_data,t * R_code(u_t)
                  / ( |W| * N_PRB^max * N_sym )

    Per the windowing convention in ``docs/metrics.md`` Sec. 4.2, the
    window should span the full TDD pattern so that ``1_DL(t)``
    averaging is meaningful.

    Parameters
    ----------
    window
        Slot-indexed records or column arrays. Empty windows return
        ``0.0``.
    params
        :class:`RUEParams` for the carrier/numerology.

    Returns
    -------
    float
        RUE in ``[0, eta_BW * eta_CP]``. Above that range almost
        always indicates an inconsistent ``num_prb`` /
        ``num_data_symbols`` against the configured ``RUEParams``.
    """
    n = _window_len(window)
    if n == 0:
        return 0.0

    is_dl = _column(window, "is_dl_slot").astype(np.float64)
    num_prb = _column(window, "num_prb").astype(np.float64)
    num_data = _column(window, "num_data_symbols").astype(np.float64)
    code_rate = _column(window, "code_rate").astype(np.float64)

    numerator = float(np.sum(is_dl * num_prb * num_data * code_rate))
    denominator = float(n * params.num_prb_max * params.num_sym)

    if denominator == 0.0:
        return 0.0

    return params.eta_BW * params.eta_CP * (numerator / denominator)


# ---------------------------------------------------------------------------
# Eq. 6: Goodput-weighted RUE
# ---------------------------------------------------------------------------


def rue_good(window: _WindowInput, params: RUEParams) -> float:  # type: ignore[valid-type]
    """Goodput-weighted RUE for a window (Eq. 6).

    Formula::

        RUE_good = eta_BW * eta_CP
                 * sum_{t in W} 1_DL(t) * q_t * N_PRB,t * N_data,t * R_code(u_t)
                 / ( |W| * N_PRB^max * N_sym )

    where ``q_t`` is the fraction of the scheduled transport block
    delivered before the URLLC deadline. In Sprint 5 we use a
    simple binary surrogate: ``q_t = 1`` if the slot was decoded
    (``decoded == True``) **and** any URLLC packet present met its
    deadline (``urllc_deadline_met == True``), else ``q_t = 0``.

    Why binary in Sprint 5
    ----------------------
    The ``q_t in [0, 1]`` continuous form requires per-codeblock
    decode statistics that the Sprint 5 sigmoid-BLER simulator does
    not produce. The binary surrogate is faithful to the directional
    signatures in ``docs/metrics.md`` Sec. 4.2 (over-reporting
    decreases ``RUE_good``; under-reporting decreases it via
    conservative MCS) and matches the "successfully decoded
    transport block before deadline" semantic. Future PHY-level
    fidelity (e.g., the Sionna SYS link-level harness landing in
    Phase 3) can replace this with a continuous ``q_t`` without
    changing the function signature.
    """
    n = _window_len(window)
    if n == 0:
        return 0.0

    is_dl = _column(window, "is_dl_slot").astype(np.float64)
    num_prb = _column(window, "num_prb").astype(np.float64)
    num_data = _column(window, "num_data_symbols").astype(np.float64)
    code_rate = _column(window, "code_rate").astype(np.float64)
    decoded = _column(window, "decoded").astype(np.bool_)
    urllc_present = _column(window, "urllc_packet_present").astype(np.bool_)
    urllc_met = _column(window, "urllc_deadline_met").astype(np.bool_)

    # q_t binary surrogate: a slot only contributes to goodput if
    # decoded successfully AND (no URLLC packet present, OR URLLC
    # deadline met). This way URLLC failures cleanly null out their
    # slot's RUE contribution while non-URLLC traffic is governed by
    # the decode bit alone.
    q_t = decoded & (~urllc_present | urllc_met)
    q_t_f = q_t.astype(np.float64)

    numerator = float(np.sum(is_dl * q_t_f * num_prb * num_data * code_rate))
    denominator = float(n * params.num_prb_max * params.num_sym)

    if denominator == 0.0:
        return 0.0

    return params.eta_BW * params.eta_CP * (numerator / denominator)


# ---------------------------------------------------------------------------
# Eq. 7: Wasted RUE and goodput delta
# ---------------------------------------------------------------------------


def rue_waste(window: _WindowInput, params: RUEParams) -> float:  # type: ignore[valid-type]
    """Wasted RUE for a window (Eq. 7, first clause).

    Formula::

        RUE_waste = RUE_sched - RUE_good

    Always non-negative because every "good" slot is also
    "scheduled". Useful headline metric for over-reporting attacks
    (where ``RUE_sched`` rises but ``RUE_good`` falls).
    """
    return rue_sched(window, params) - rue_good(window, params)


def delta_rue_good(
    honest_window: _WindowInput,  # type: ignore[valid-type]
    test_window: _WindowInput,  # type: ignore[valid-type]
    params: RUEParams,
) -> float:
    """Paired-experiment goodput-RUE delta (Eq. 7, second clause).

    Formula::

        Delta_RUE_good = RUE_good_honest - RUE_good_test

    Positive values mean the test leg lost goodput RUE relative to
    the honest baseline. The standard sign convention in the paper.
    """
    return rue_good(honest_window, params) - rue_good(test_window, params)
