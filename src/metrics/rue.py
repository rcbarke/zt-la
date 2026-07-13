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

Multi-UE window-length convention
---------------------------------
Multi-UE shards carry **one row per (slot, UE) pair** (schema 1.2+,
``ue_id`` column). Eq. 5's ``|W|`` is the number of *slots* in the
window, not the number of rows: the numerator already sums the
per-UE grants ``phi_{i,t}`` over ``i in K_t``, while the grid budget
``N_PRB^max * N_sym`` exists once per slot. Counting rows instead of
slots on a K-UE shard silently deflates every RUE quantity by K (the
Phase-8 multi-UE normalization bug). ``|W|`` is therefore resolved by
:func:`_num_slots`:

1. If the window exposes ``slot_idx`` (every on-disk shard and every
   :class:`WheatleyCSIRecord` list does), ``|W|`` is the number of
   *unique* ``slot_idx`` values.
2. Else, if the window exposes ``ue_id`` with more than one distinct
   value, the window is multi-UE but slot identity is unavailable;
   we raise rather than silently divide by an inflated row count
   (fail-loud over silent degradation).
3. Else, ``|W|`` falls back to the row count. This preserves the
   legacy single-UE partial-column windows (e.g. the verifier's
   trailing RUE-waste slices and emitter test stubs, which pass only
   the seven resource-accounting columns).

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
    "RUEWindowResult",
    "SchedulingWindow",
    "compute_rue_window",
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


def _optional_column(window: object, name: str) -> np.ndarray | None:
    """Like :func:`_column` but returns ``None`` when the column is
    absent, instead of raising. Used by :func:`_num_slots` to probe
    for ``slot_idx`` / ``ue_id`` on partial-column windows.
    """
    if isinstance(window, dict):
        if name not in window:
            return None
        return np.asarray(window[name])
    if isinstance(window, list):
        if not window or not hasattr(window[0], name):
            return None
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"RUE input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def _num_slots(window: object) -> int:
    """Resolve Eq. 5's ``|W|`` -- the number of *slots* in the window.

    See the module docstring's "Multi-UE window-length convention".
    Multi-UE shards carry one row per (slot, UE) pair, so ``|W|`` must
    count distinct slots, never rows; the grid budget in Eq. 5's
    denominator exists once per slot regardless of how many UEs share
    it.

    Raises
    ------
    ValueError
        If the window is detectably multi-UE (a ``ue_id`` column with
        more than one distinct value) but carries no ``slot_idx``
        column to recover slot identity from. Falling back to the row
        count here would silently deflate RUE by the UE count, which
        is exactly the bug this helper exists to prevent.
    """
    n_rows = _window_len(window)
    if n_rows == 0:
        return 0

    slot_idx = _optional_column(window, "slot_idx")
    if slot_idx is not None:
        return int(np.unique(slot_idx).shape[0])

    ue_id = _optional_column(window, "ue_id")
    if ue_id is not None and int(np.unique(ue_id).shape[0]) > 1:
        raise ValueError(
            "RUE window is multi-UE (ue_id has more than one distinct "
            "value) but has no slot_idx column; |W| cannot be recovered "
            "from the row count without deflating RUE by the UE count. "
            "Pass slot_idx alongside the resource-accounting columns."
        )

    # Legacy single-UE partial-column window: one row per slot.
    return n_rows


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

    ``|W|`` counts *slots*, not rows: on multi-UE shards (one row per
    (slot, UE) pair) the numerator sums the per-UE grants
    ``phi_{i,t}`` over ``i in K_t`` while the denominator's grid
    budget ``N_PRB^max * N_sym`` is charged once per slot. See the
    module docstring's "Multi-UE window-length convention".

    Parameters
    ----------
    window
        Slot-indexed records or column arrays. Empty windows return
        ``0.0``. Multi-UE windows must carry ``slot_idx``.
    params
        :class:`RUEParams` for the carrier/numerology.

    Returns
    -------
    float
        RUE in ``[0, eta_BW * eta_CP]``. Above that range almost
        always indicates an inconsistent ``num_prb`` /
        ``num_data_symbols`` against the configured ``RUEParams``,
        or a multi-UE allocator over-scheduling past ``N_PRB^max``.
    """
    n_slots = _num_slots(window)
    if n_slots == 0:
        return 0.0

    is_dl = _column(window, "is_dl_slot").astype(np.float64)
    num_prb = _column(window, "num_prb").astype(np.float64)
    num_data = _column(window, "num_data_symbols").astype(np.float64)
    code_rate = _column(window, "code_rate").astype(np.float64)

    numerator = float(np.sum(is_dl * num_prb * num_data * code_rate))
    denominator = float(n_slots * params.num_prb_max * params.num_sym)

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

    ``|W|`` counts *slots*, not rows -- same convention as
    :func:`rue_sched`; multi-UE windows must carry ``slot_idx``.
    """
    n_slots = _num_slots(window)
    if n_slots == 0:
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
    denominator = float(n_slots * params.num_prb_max * params.num_sym)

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


# ---------------------------------------------------------------------------
# Phase 4 Sprint 3: windowed bundle (SchedulingWindow + compute_rue_window)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchedulingWindow:
    """Scheduling-window context for the RUE family (paper Sec. VI).

    Sprint-3 promotion of the implicit windowing convention that gate
    (a) and the Sprint-5 RUE regression test rely on. Where
    :class:`RUEParams` carries only the per-slot Boccuzzi pinning
    constants (``eta_BW``, ``eta_CP``, ``num_prb_max``, ``num_sym``),
    :class:`SchedulingWindow` additionally carries the TDD pattern
    that the windowed averaging in Eq. 5 sums over -- the
    ``28/40`` downlink-slot ratio Boccuzzi 2025 anchors his ~47%
    baseline at, and the integer per-slot OFDM-symbol budget.

    The :class:`SchedulingWindow` does not change Eq. 5's value: the
    underlying :func:`rue_sched` call already uses the slot-by-slot
    ``is_dl_slot`` column directly, so the TDD-pattern fields here
    are *contract* fields rather than drivers of the arithmetic. They
    are surfaced so that a downstream consumer (Sprint 3 emitter,
    Sprint 6 paper-figure pipeline) can pin against the Boccuzzi
    pattern without re-reading every shard's ``is_dl_slot`` mass.

    The :meth:`boccuzzi_example` factory returns the exact pattern
    paper Sec. VI gate (a) anchors at: 28 DL slots out of a 40-slot
    TDD pattern, ``eta_BW = 0.982``, ``eta_CP = 0.933``,
    ``num_prb_max = 273``, ``num_sym = 14``.

    Attributes
    ----------
    tdd_dl_slots
        Number of downlink slots in the TDD pattern. Boccuzzi's
        example uses 28.
    tdd_total_slots
        Total slots in the TDD pattern (DL + UL + flexible).
        Boccuzzi's example uses 40.
    eta_BW
        Occupied-bandwidth utilization. Forwarded to
        :class:`RUEParams`.
    eta_CP
        Cyclic-prefix overhead factor. Forwarded to
        :class:`RUEParams`.
    num_prb_max
        ``N_PRB^max`` carrier capacity in PRBs. Forwarded.
    num_sym
        OFDM symbols per slot. Forwarded.
    """

    tdd_dl_slots: int = 28
    """``28`` for Boccuzzi's example. The paper-Sec.-VI anchor."""

    tdd_total_slots: int = 40
    """``40`` for Boccuzzi's example."""

    eta_BW: float = 0.982
    eta_CP: float = 0.933
    num_prb_max: int = 273
    num_sym: int = 14

    @classmethod
    def boccuzzi_example(cls) -> SchedulingWindow:
        """Return the canonical paper-Sec.-VI window.

        Equivalent to ``RUEParams.boccuzzi_example`` plus the
        ``28/40`` TDD pattern that gate (a)'s rue_sched value
        is pinned against.
        """
        return cls(
            tdd_dl_slots=28,
            tdd_total_slots=40,
            eta_BW=0.982,
            eta_CP=0.933,
            num_prb_max=273,
            num_sym=14,
        )

    def to_rue_params(self) -> RUEParams:
        """Project to the per-slot :class:`RUEParams` form that the
        existing :func:`rue_sched` / :func:`rue_good` /
        :func:`rue_waste` functions consume.

        The TDD-pattern fields (``tdd_dl_slots`` /
        ``tdd_total_slots``) are intentionally dropped: those are
        contract fields, not drivers of the per-slot Eq. 5
        arithmetic. The ``is_dl_slot`` column on the input shard is
        the actual driver.
        """
        return RUEParams(
            eta_BW=self.eta_BW,
            eta_CP=self.eta_CP,
            num_prb_max=self.num_prb_max,
            num_sym=self.num_sym,
        )

    @property
    def dl_slot_ratio(self) -> float:
        """``tdd_dl_slots / tdd_total_slots``. Returns ``0.0`` if the
        denominator is zero (a defensive value used by the
        Sprint-3 emitter's diagnostic stamping path).
        """
        if self.tdd_total_slots == 0:
            return 0.0
        return float(self.tdd_dl_slots) / float(self.tdd_total_slots)


@dataclass(frozen=True)
class RUEWindowResult:
    """The four RUE quantities for a single window, bundled.

    Sprint-3 promotion of the four-call sequence that the Sprint-5
    smoke gate and the Phase-4 emitter both replicate (call
    :func:`rue_sched`, then :func:`rue_good`, then take their
    difference for ``rue_waste``, then run the same on the honest
    leg for ``delta_rue_good``).

    The "single-window" convention here is the same as the Sprint-5
    convention: a window is one shard's worth of slot-indexed
    records / columns. Multi-shard / multi-seed aggregation is the
    Sprint-3 emitter's job, not :class:`RUEWindowResult`'s.

    For non-paired calls (a single window with no honest reference
    leg), :attr:`delta_rue_good` is left at ``nan`` so a downstream
    consumer can distinguish "honest = test" from "no comparison
    requested". :func:`compute_rue_window` returns this default
    when its ``honest_window`` argument is ``None``.

    Attributes
    ----------
    rue_sched
        Eq. 5 value for the window.
    rue_good
        Eq. 6 value for the window. Always less than or equal to
        :attr:`rue_sched`.
    rue_waste
        Eq. 7 first clause: ``rue_sched - rue_good``. Always
        non-negative.
    delta_rue_good
        Eq. 7 second clause: ``rue_good_honest - rue_good_test``.
        ``nan`` if no honest reference leg was supplied.
    """

    rue_sched: float
    rue_good: float
    rue_waste: float
    delta_rue_good: float


def compute_rue_window(
    window: _WindowInput,  # type: ignore[valid-type]
    sched: SchedulingWindow,
    *,
    honest_window: _WindowInput | None = None,  # type: ignore[valid-type]
) -> RUEWindowResult:
    """Compute the full RUE family for one window in a single call.

    Sprint-3 promotion of the four-call sequence
    (``rue_sched`` / ``rue_good`` / ``rue_waste`` /
    ``delta_rue_good``) into one bundled API. The implementation is
    a literal lift: it calls each of the four existing functions in
    turn and returns the result bundle, so any caller already
    matched against gate (a)'s anchor remains bit-equal.

    Parameters
    ----------
    window
        The test-leg window. Same shape as :func:`rue_sched`'s
        ``window`` argument: either a list of
        :class:`harness.schema.WheatleyCSIRecord` or a dict of
        column arrays.
    sched
        :class:`SchedulingWindow` carrying the per-slot Boccuzzi
        pinning constants and the TDD-pattern context. Internally
        projected to a :class:`RUEParams` for the underlying calls.
    honest_window
        Optional honest reference leg for the
        :attr:`RUEWindowResult.delta_rue_good` calculation. If
        ``None`` (the default), the field is set to ``nan``.

    Returns
    -------
    RUEWindowResult
        Bundled scalar floats, identical to what one would obtain
        from four separate calls to the public functions.

    Notes
    -----
    The function is deliberately a thin wrapper: every numerical
    value is produced by an existing public function. If a caller
    needs a non-default URLLC-deadline weighting, a continuous
    ``q_t`` schedule, or any other variant, they should call
    :func:`rue_good` directly with the appropriate column overrides
    rather than extending :class:`SchedulingWindow`.
    """
    params = sched.to_rue_params()
    sched_v = rue_sched(window, params)
    good_v = rue_good(window, params)
    waste_v = sched_v - good_v
    if honest_window is None:
        delta_v = float("nan")
    else:
        delta_v = delta_rue_good(honest_window, window, params)
    return RUEWindowResult(
        rue_sched=float(sched_v),
        rue_good=float(good_v),
        rue_waste=float(waste_v),
        delta_rue_good=float(delta_v),
    )
