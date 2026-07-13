"""Unit tests for the Sprint 5 metric modules.

Covers:

* :mod:`metrics.rue`         -- Boccuzzi regression gate (~0.47),
  ``rue_good`` is bounded by ``rue_sched``, ``rue_waste`` is
  non-negative.
* :mod:`metrics.bler_outage` -- empirical BLER on a hand-built
  trace, sliding-window BLER prefix-sum correctness, BLER cliff
  detection.
* :mod:`metrics.stability`   -- MCS variance / oscillation rate
  edge cases.
* :mod:`metrics.deadline`    -- mean miss rate, percentile reporting.

Why no torch / sionna requirement
---------------------------------
These tests construct :class:`harness.schema.WheatleyCSIRecord`
instances by hand. They never go through the offline runner, so the
expensive Sionna SYS / SALAD stack is not loaded. This keeps the
unit-test loop fast and lets the metric correctness check run on a
plain ``pip install -e .`` host without GPU support.
"""

from __future__ import annotations

import numpy as np

from harness.schema import WheatleyCSIRecord
from metrics import (
    RUEParams,
    bler_cliff_events,
    bler_target_deviation,
    deadline_miss_distribution,
    deadline_miss_percentile,
    deadline_miss_rate,
    delta_rue_good,
    empirical_bler,
    mcs_oscillation_rate,
    mcs_variance,
    rank_oscillation_rate,
    recovery_time_slots,
    rue_good,
    rue_sched,
    rue_waste,
    sliding_window_bler,
    worst_window_bler,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_record(
    *,
    slot_idx: int = 0,
    is_dl_slot: bool = True,
    decoded: bool = True,
    urllc_packet_present: bool = False,
    urllc_deadline_met: bool = False,
    mcs: int = 12,
    rank: int = 1,
    num_prb: int = 273,
    num_data_symbols: int = 11,
    code_rate: float = 0.505,
    bler_predicted: float = 0.05,
    attack_label_id: int = 0,
    is_attacked: bool = False,
    cqi_honest: int = 9,
    cqi_attacked: int = 9,
    sinr_true_db: float = 10.0,
    ue_id: int = 0,
) -> WheatleyCSIRecord:
    """Build a :class:`WheatleyCSIRecord` with sensible defaults.

    The defaults make a single 'happy-path' DL slot. Tests override
    only the fields they care about, which keeps the test bodies
    short and readable.
    """
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=0,
        channel_id=0,
        baseline_id=0,
        attack_label_id=int(attack_label_id),
        is_attacked=bool(is_attacked),
        sinr_true_db=float(sinr_true_db),
        sinr_measured_db_honest=float(sinr_true_db),
        cqi_honest=int(cqi_honest),
        sinr_reconstructed_db_honest=float(sinr_true_db) - 0.5,
        spectral_efficiency_honest=2.4063,
        cqi_attacked=int(cqi_attacked),
        sinr_reconstructed_db_attacked=float(sinr_true_db) - 0.5,
        spectral_efficiency_attacked=2.4063,
        harq_feedback=-1,
        bler_predicted=float(bler_predicted),
        decoded=bool(decoded),
        mcs=int(mcs),
        rank=int(rank),
        num_allocated_re=int(num_prb) * int(num_data_symbols) if is_dl_slot else 0,
        num_prb=int(num_prb) if is_dl_slot else 0,
        num_data_symbols=int(num_data_symbols) if is_dl_slot else 0,
        code_rate=float(code_rate) if is_dl_slot else 0.0,
        is_dl_slot=bool(is_dl_slot),
        olla_offset_db=0.0,
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=bool(urllc_packet_present),
        urllc_deadline_met=bool(urllc_deadline_met),
        ue_id=int(ue_id),
    )


def _boccuzzi_trace() -> list[WheatleyCSIRecord]:
    """Build the canonical 28/40 Boccuzzi RUE-regression trace.

    Every DL slot uses MCS=27 (code_rate = 948/1024 = 0.9258), full
    PRB allocation, 11 data symbols, decode succeeds. Under
    :meth:`RUEParams.boccuzzi_example` parameters this yields
    rue_sched approximately 0.4665 -- the paper's 47% baseline.
    """
    records: list[WheatleyCSIRecord] = []
    for t in range(40):
        is_dl = t < 28
        records.append(
            _make_record(
                slot_idx=t,
                is_dl_slot=is_dl,
                decoded=True,
                num_prb=273,
                num_data_symbols=11,
                code_rate=948.0 / 1024.0,
                mcs=27,
                bler_predicted=0.0,
            )
        )
    return records


def _boccuzzi_trace_multiue(num_ues: int = 4) -> list[WheatleyCSIRecord]:
    """Build the multi-UE sibling of :func:`_boccuzzi_trace`.

    Same 28/40 TDD pattern, 11 data symbols, MCS 27, but the 273-PRB
    grid is split across ``num_ues`` UEs with **one record per
    (slot, UE) pair** -- the schema-1.2 multi-UE trace shape. The
    per-slot PRB split sums to exactly 273 (e.g. 68+68+68+69 for 4
    UEs), so the per-slot resource grant is identical to the
    single-UE full-grid trace and Eq. 5 must return the *same* RUE.

    This is the regression fixture for the Phase-8 multi-UE
    normalization bug: counting rows instead of slots for ``|W|``
    deflates this trace's RUE by ``num_ues``.
    """
    base = 273 // num_ues
    prb_split = [base] * num_ues
    prb_split[-1] += 273 - base * num_ues  # remainder onto last UE
    assert sum(prb_split) == 273

    records: list[WheatleyCSIRecord] = []
    for t in range(40):
        is_dl = t < 28
        records.extend(
            _make_record(
                slot_idx=t,
                is_dl_slot=is_dl,
                decoded=True,
                num_prb=prb_split[ue],
                num_data_symbols=11,
                code_rate=948.0 / 1024.0,
                mcs=27,
                bler_predicted=0.0,
                ue_id=ue,
            )
            for ue in range(num_ues)
        )
    return records


# ---------------------------------------------------------------------------
# RUE module
# ---------------------------------------------------------------------------


class TestRUE:
    """Tests for :mod:`metrics.rue`."""

    def test_boccuzzi_regression_gate(self) -> None:
        """The 28/40 DL, 11/14 data, 948/1024 R_code, full-PRB
        configuration recovers the ~47% RUE baseline reported in
        Boccuzzi 2025.

        This is the Sprint 5 RUE regression gate, asserted both
        here and in the integration smoke test. Tolerance is +/-
        0.005 because Boccuzzi rounds his constants to 3 decimal
        places.
        """
        records = _boccuzzi_trace()
        params = RUEParams.boccuzzi_example()
        rue = rue_sched(records, params)
        assert abs(rue - 0.47) < 0.005, (
            f"Boccuzzi regression: rue_sched should be ~0.47 under "
            f"the documented assumptions; got {rue:.6f}."
        )

    def test_rue_good_equals_rue_sched_when_all_decoded(self) -> None:
        """When every scheduled slot decodes (and no URLLC failures),
        ``rue_good == rue_sched``. The waste delta is then zero.
        """
        records = _boccuzzi_trace()
        params = RUEParams.boccuzzi_example()
        assert rue_good(records, params) == rue_sched(records, params)
        assert rue_waste(records, params) == 0.0

    def test_rue_waste_non_negative(self) -> None:
        """``rue_waste = rue_sched - rue_good`` must be non-negative
        because every decoded slot is also a scheduled slot.
        """
        # Build a trace where some slots fail to decode.
        records = [
            _make_record(slot_idx=t, is_dl_slot=True, decoded=(t % 3 != 0)) for t in range(20)
        ]
        params = RUEParams.boccuzzi_example()
        assert rue_waste(records, params) >= 0.0
        assert rue_good(records, params) <= rue_sched(records, params)

    def test_empty_window_returns_zero(self) -> None:
        """Defensive: empty windows should not blow up in the
        metrics aggregator -- they should just return zero.
        """
        params = RUEParams.boccuzzi_example()
        assert rue_sched([], params) == 0.0
        assert rue_good([], params) == 0.0
        assert rue_waste([], params) == 0.0

    def test_delta_rue_good_sign(self) -> None:
        """When the test leg has more decode failures than the
        honest leg, ``delta_rue_good`` is positive (honest leg
        delivered more goodput).
        """
        params = RUEParams.boccuzzi_example()
        honest = [_make_record(slot_idx=t, decoded=True) for t in range(30)]
        test = [_make_record(slot_idx=t, decoded=(t % 2 == 0)) for t in range(30)]
        assert delta_rue_good(honest, test, params) > 0.0

    def test_column_dict_input_equivalent_to_record_list(self) -> None:
        """The dict-of-columns form must produce identical results
        to the list-of-records form -- this is the contract Phase
        5's verifier dataloader will rely on.
        """
        from harness.schema import records_to_columns

        records = _boccuzzi_trace()
        columns = records_to_columns(records)
        params = RUEParams.boccuzzi_example()
        assert rue_sched(records, params) == rue_sched(columns, params)
        assert rue_good(records, params) == rue_good(columns, params)

    def test_multiue_rue_equals_single_ue_full_grid(self) -> None:
        """Phase-8 multi-UE normalization regression: a K-UE trace
        whose per-slot PRB grants sum to the same 273-PRB full-grid
        allocation as the single-UE Boccuzzi trace must produce the
        *identical* rue_sched / rue_good. Eq. 5's ``|W|`` counts
        slots, so the K rows per slot change the numerator's
        summation structure but not its total, and must not touch
        the denominator. Before the fix, the multi-UE value was
        exactly ``1/K`` of the single-UE value.
        """
        params = RUEParams.boccuzzi_example()
        single = _boccuzzi_trace()
        multi = _boccuzzi_trace_multiue(num_ues=4)

        sched_single = rue_sched(single, params)
        sched_multi = rue_sched(multi, params)
        assert abs(sched_multi - sched_single) < 1e-12, (
            f"multi-UE rue_sched must equal single-UE full-grid "
            f"rue_sched; got {sched_multi:.6f} vs {sched_single:.6f} "
            f"(a ~4x gap here is the row-count-as-|W| bug)."
        )
        assert abs(rue_good(multi, params) - rue_good(single, params)) < 1e-12

    def test_multiue_and_single_ue_rue_land_in_same_range(self) -> None:
        """Multi-UE and single-UE honest full-load RUE must land in
        the same acceptance range -- the paper's Boccuzzi gate band
        ``[0.38, 0.50]`` around the 47% reference. This is the
        range-level guard requested after the Phase-8 bug: the
        deflated multi-UE values (~0.09-0.12 at K=4) sat a factor
        of K below the single-UE band and no gate caught it because
        gate (a) is scoped to single-UE AWGN shards.
        """
        params = RUEParams.boccuzzi_example()
        band_lo, band_hi = 0.38, 0.50

        sched_single = rue_sched(_boccuzzi_trace(), params)
        assert band_lo <= sched_single <= band_hi

        # Exercise more than one UE count so the check is not
        # accidentally K=4-specific.
        for num_ues in (2, 4, 8):
            sched_multi = rue_sched(_boccuzzi_trace_multiue(num_ues=num_ues), params)
            assert band_lo <= sched_multi <= band_hi, (
                f"num_ues={num_ues}: multi-UE rue_sched {sched_multi:.4f} "
                f"outside the single-UE Boccuzzi band [{band_lo}, {band_hi}]."
            )

        # Dict-of-columns form must agree on the multi-UE trace too
        # (the emitter's fast path is the one that hit the bug).
        from harness.schema import records_to_columns

        multi = _boccuzzi_trace_multiue(num_ues=4)
        columns = records_to_columns(multi)
        assert rue_sched(columns, params) == rue_sched(multi, params)
        assert rue_good(columns, params) == rue_good(multi, params)

    def test_multiue_window_without_slot_idx_fails_loud(self) -> None:
        """A detectably multi-UE window (``ue_id`` with >1 distinct
        value) that lacks ``slot_idx`` must raise rather than fall
        back to the row count -- the silent fallback is exactly the
        K-fold deflation the fix removes. Single-UE partial-column
        windows (no ``slot_idx``, no ``ue_id``) keep the legacy
        row-count behavior for the verifier's trailing slices.
        """
        import pytest

        params = RUEParams.boccuzzi_example()
        n_rows = 8
        base = {
            "is_dl_slot": np.ones(n_rows, dtype=bool),
            "num_prb": np.full(n_rows, 68, dtype=np.float64),
            "num_data_symbols": np.full(n_rows, 11, dtype=np.float64),
            "code_rate": np.full(n_rows, 948.0 / 1024.0, dtype=np.float64),
            "decoded": np.ones(n_rows, dtype=bool),
            "urllc_packet_present": np.zeros(n_rows, dtype=bool),
            "urllc_deadline_met": np.ones(n_rows, dtype=bool),
        }

        multi_no_slot = dict(base)
        multi_no_slot["ue_id"] = np.tile(np.arange(4), 2)
        with pytest.raises(ValueError, match="slot_idx"):
            rue_sched(multi_no_slot, params)
        with pytest.raises(ValueError, match="slot_idx"):
            rue_good(multi_no_slot, params)

        # Legacy single-UE partial-column window: unchanged fallback.
        legacy = rue_sched(base, params)
        assert legacy > 0.0

        # Same rows with slot_idx present: |W| = 2 slots, not 8 rows.
        multi_with_slot = dict(multi_no_slot)
        multi_with_slot["slot_idx"] = np.repeat(np.arange(2), 4)
        fixed = rue_sched(multi_with_slot, params)
        assert abs(fixed - 4.0 * legacy) < 1e-12


# ---------------------------------------------------------------------------
# Phase 4 Sprint 3: SchedulingWindow / RUEWindowResult / compute_rue_window
# ---------------------------------------------------------------------------


class TestSchedulingWindowBundle:
    """Tests for the Sprint-3 promotion of the RUE windowed bundle.

    The Sprint-3 deliverable is a *thin* wrapper: every numeric value
    must equal the result one would get from the existing four
    public functions. These tests pin that bit-equality so the
    promoted API does not silently drift from gate (a)'s anchor.
    """

    def test_boccuzzi_window_factory_matches_rueparams(self) -> None:
        """:meth:`SchedulingWindow.boccuzzi_example` must project to
        the same :class:`RUEParams` that gate (a) uses; otherwise
        the Sprint-3 emitter would report a different rue_sched
        from gate (a) on the same shard.
        """
        from metrics import RUEParams, SchedulingWindow

        sched = SchedulingWindow.boccuzzi_example()
        projected = sched.to_rue_params()
        anchor = RUEParams.boccuzzi_example()
        assert projected == anchor
        assert sched.tdd_dl_slots == 28
        assert sched.tdd_total_slots == 40
        assert sched.dl_slot_ratio == 28.0 / 40.0

    def test_compute_rue_window_matches_direct_calls(self) -> None:
        """``compute_rue_window`` must equal the four-call sequence
        bit-for-bit. This is the Sprint-3 contract: the bundle is
        a convenience wrapper, not a re-implementation.
        """
        from metrics import RUEParams, SchedulingWindow, compute_rue_window

        records = _boccuzzi_trace()
        sched = SchedulingWindow.boccuzzi_example()
        bundle = compute_rue_window(records, sched)
        params = RUEParams.boccuzzi_example()
        assert bundle.rue_sched == rue_sched(records, params)
        assert bundle.rue_good == rue_good(records, params)
        assert bundle.rue_waste == rue_waste(records, params)
        # No honest leg -> delta is nan, signalling "no comparison".
        assert bundle.delta_rue_good != bundle.delta_rue_good

    def test_compute_rue_window_with_honest_leg_matches_delta_rue_good(
        self,
    ) -> None:
        """When ``honest_window`` is supplied, ``delta_rue_good`` must
        equal a direct call to :func:`delta_rue_good`. We exercise a
        non-trivial paired difference (the test leg has every
        third slot fail to decode) so the equality is not vacuous.
        """
        from metrics import SchedulingWindow, compute_rue_window

        sched = SchedulingWindow.boccuzzi_example()
        params = sched.to_rue_params()
        honest = _boccuzzi_trace()
        test = [
            _make_record(
                slot_idx=t,
                is_dl_slot=t < 28,
                decoded=(t % 3 != 0),
                num_prb=273,
                num_data_symbols=11,
                code_rate=948.0 / 1024.0,
                mcs=27,
            )
            for t in range(40)
        ]
        bundle = compute_rue_window(test, sched, honest_window=honest)
        assert bundle.rue_sched == rue_sched(test, params)
        assert bundle.rue_good == rue_good(test, params)
        assert bundle.rue_waste >= 0.0
        # Honest leg decodes every slot, so its rue_good >= test leg's,
        # producing a strictly positive delta.
        assert bundle.delta_rue_good == delta_rue_good(honest, test, params)
        assert bundle.delta_rue_good > 0.0

    def test_boccuzzi_window_rue_sched_matches_47pct_anchor(self) -> None:
        """The Sprint-3 bundle must reproduce the Sprint-5 RUE
        regression gate (~0.47) when fed the canonical Boccuzzi
        trace. This is the gate-(a) anchor at the Boccuzzi MCS
        operating point (MCS 27); the v1 dataset's MCS 18-20 anchor
        (~0.4091) is a different operating point and is exercised
        in the Phase-4 integration test.
        """
        from metrics import SchedulingWindow, compute_rue_window

        bundle = compute_rue_window(_boccuzzi_trace(), SchedulingWindow.boccuzzi_example())
        assert abs(bundle.rue_sched - 0.47) < 0.005

    def test_dl_slot_ratio_handles_zero_total_slots(self) -> None:
        """Defensive: a degenerate window with zero total slots must
        not divide-by-zero. The Sprint-3 emitter stamps this ratio
        as a diagnostic field, so a degenerate manifest should
        produce ``0.0`` rather than ``inf`` or a raise.
        """
        from metrics import SchedulingWindow

        degenerate = SchedulingWindow(
            tdd_dl_slots=0,
            tdd_total_slots=0,
            eta_BW=0.0,
            eta_CP=0.0,
            num_prb_max=0,
            num_sym=14,
        )
        assert degenerate.dl_slot_ratio == 0.0


# ---------------------------------------------------------------------------
# BLER / outage module
# ---------------------------------------------------------------------------


class TestBlerOutage:
    """Tests for :mod:`metrics.bler_outage`."""

    def test_empirical_bler_simple(self) -> None:
        """3 errors out of 10 scheduled slots -> empirical BLER 0.3."""
        records = [_make_record(slot_idx=t, decoded=(t >= 3)) for t in range(10)]
        assert empirical_bler(records) == 0.3

    def test_bler_excludes_unscheduled_slots(self) -> None:
        """Unscheduled slots (num_allocated_re == 0) must not
        contribute to the BLER denominator.

        We build 5 scheduled slots (all decoded) and 5 unscheduled
        slots; empirical BLER must be 0.0, not 0.5.
        """
        records: list[WheatleyCSIRecord] = [
            _make_record(slot_idx=t, decoded=True, is_dl_slot=True) for t in range(5)
        ]
        records.extend(
            _make_record(slot_idx=t, decoded=True, is_dl_slot=False) for t in range(5, 10)
        )
        assert empirical_bler(records) == 0.0

    def test_bler_target_deviation(self) -> None:
        """Absolute deviation from target tau."""
        records = [_make_record(slot_idx=t, decoded=(t >= 2)) for t in range(10)]
        # 2/10 = 0.2 empirical, target 0.1 -> deviation 0.1
        assert abs(bler_target_deviation(records, tau=0.1) - 0.1) < 1e-12

    def test_sliding_window_bler_prefix_sum_correctness(self) -> None:
        """Sliding-window BLER must equal the brute-force per-window
        average. This tests the prefix-sum implementation.
        """
        # Pattern: alternating decode/error
        records = [_make_record(slot_idx=t, decoded=(t % 2 == 0)) for t in range(20)]
        swb = sliding_window_bler(records, window_len=5)
        # Brute-force comparison
        for t in range(20):
            a = max(0, t - 4)
            errors = sum(1 for tt in range(a, t + 1) if tt % 2 != 0)
            sched = t - a + 1
            expected = errors / sched
            assert (
                abs(swb[t] - expected) < 1e-12
            ), f"slot {t}: swb={swb[t]:.6f}, expected={expected:.6f}"

    def test_worst_window_bler(self) -> None:
        """Worst window with 5 consecutive errors at the start."""
        records = [_make_record(slot_idx=t, decoded=(t >= 5)) for t in range(20)]
        # First 5 slots all-error -> trailing-5-window BLER reaches 1.0 at t=4
        assert worst_window_bler(records, window_len=5) == 1.0

    def test_bler_cliff_events(self) -> None:
        """Cliff = BLER above 10*tau. With tau=0.05, threshold = 0.5;
        a 5-slot window of 4 errors = 0.8 BLER -> at least 1 cliff.
        """
        records = [_make_record(slot_idx=t, decoded=(t >= 4)) for t in range(20)]
        n_cliffs = bler_cliff_events(records, window_len=5, tau=0.05)
        assert n_cliffs >= 1


# ---------------------------------------------------------------------------
# Stability module
# ---------------------------------------------------------------------------


class TestStability:
    """Tests for :mod:`metrics.stability`."""

    def test_mcs_variance_constant_trace_is_zero(self) -> None:
        """Constant MCS -> zero variance."""
        records = [_make_record(slot_idx=t, mcs=15) for t in range(10)]
        assert mcs_variance(records) == 0.0

    def test_mcs_variance_known_array(self) -> None:
        """Population variance of 0,2,4,6,8 is 8.0."""
        records = [_make_record(slot_idx=t, mcs=2 * t) for t in range(5)]
        assert abs(mcs_variance(records) - 8.0) < 1e-12

    def test_mcs_oscillation_zero_for_monotonic(self) -> None:
        """Monotonically increasing MCS has no reversals."""
        records = [_make_record(slot_idx=t, mcs=t) for t in range(10)]
        assert mcs_oscillation_rate(records) == 0.0

    def test_mcs_oscillation_max_for_zigzag(self) -> None:
        """Strict zig-zag (5,10,5,10,...) -> maximum reversal rate."""
        mcs_seq = [5 if t % 2 == 0 else 10 for t in range(10)]
        records = [_make_record(slot_idx=t, mcs=m) for t, m in enumerate(mcs_seq)]
        rate = mcs_oscillation_rate(records)
        # 7 reversals out of 10 slots -> 0.7 (every triple after the
        # first two slots is a reversal).
        assert rate > 0.5

    def test_rank_oscillation_zero_for_siso(self) -> None:
        """Sprint 5 fixes rank=1 everywhere -> oscillation rate is 0."""
        records = [_make_record(slot_idx=t, rank=1) for t in range(10)]
        assert rank_oscillation_rate(records) == 0.0

    def test_recovery_time_immediate(self) -> None:
        """If test and benign agree from the onset slot, recovery
        time is 0.
        """
        benign = [_make_record(slot_idx=t, mcs=10) for t in range(20)]
        test = [_make_record(slot_idx=t, mcs=10) for t in range(20)]
        assert recovery_time_slots(test, benign, attack_onset_slot=5) == 0

    def test_recovery_time_late(self) -> None:
        """Test trace deviates from benign for the first 10 slots
        after onset, then recovers. Recovery time = 10.
        """
        benign = [_make_record(slot_idx=t, mcs=10) for t in range(20)]
        # Onset at slot 0; test deviates by 5 MCS until slot 9, then matches.
        test = [_make_record(slot_idx=t, mcs=15 if t < 10 else 10) for t in range(20)]
        assert recovery_time_slots(test, benign, attack_onset_slot=0) == 10


# ---------------------------------------------------------------------------
# Deadline module
# ---------------------------------------------------------------------------


class TestDeadline:
    """Tests for :mod:`metrics.deadline`."""

    def test_no_urllc_packets_returns_zero(self) -> None:
        """A window with no URLLC packets has miss rate 0.0
        (vacuously)."""
        records = [_make_record(slot_idx=t, urllc_packet_present=False) for t in range(20)]
        assert deadline_miss_rate(records) == 0.0

    def test_all_packets_met(self) -> None:
        """Every URLLC packet succeeds -> miss rate 0.0."""
        records = [
            _make_record(
                slot_idx=t,
                urllc_packet_present=(t % 5 == 0),
                urllc_deadline_met=(t % 5 == 0),
            )
            for t in range(20)
        ]
        assert deadline_miss_rate(records) == 0.0

    def test_half_missed(self) -> None:
        """4 URLLC packets, 2 missed -> miss rate 0.5."""
        records = [
            _make_record(
                slot_idx=t,
                urllc_packet_present=(t % 5 == 0),
                urllc_deadline_met=(t % 5 == 0 and t % 10 == 0),
            )
            for t in range(20)
        ]
        # Slots 0,5,10,15 have URLLC packets. Slots 0 and 10 meet
        # deadlines; 5 and 15 miss. Miss rate = 2/4 = 0.5.
        assert deadline_miss_rate(records) == 0.5

    def test_distribution_skips_empty_bins(self) -> None:
        """Bins with no URLLC packets become NaN in the distribution
        and are excluded from percentile reporting.
        """
        # URLLC only in the first 25 slots
        records = [
            _make_record(
                slot_idx=t,
                urllc_packet_present=(t < 25 and t % 5 == 0),
                urllc_deadline_met=(t < 25 and t % 5 == 0),
            )
            for t in range(50)
        ]
        distrib = deadline_miss_distribution(records, bin_size=10)
        # First 3 bins should have URLLC; last 2 should be NaN.
        # Total of 5 bins (50/10).
        n_nan = int(np.sum(np.isnan(distrib)))
        assert n_nan >= 2

    def test_percentile_zero_when_no_misses(self) -> None:
        """If every bin reports a 0 miss rate, every percentile is
        0.0.
        """
        records = [
            _make_record(
                slot_idx=t,
                urllc_packet_present=(t % 5 == 0),
                urllc_deadline_met=(t % 5 == 0),
            )
            for t in range(50)
        ]
        assert deadline_miss_percentile(records, percentile=99, bin_size=10) == 0.0
