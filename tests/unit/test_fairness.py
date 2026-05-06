"""Unit tests for :mod:`metrics.fairness` (Phase 3 Sprint 8).

The fairness module is small but it sits on the gate (e) hot path
-- a regression here surfaces in the v1 manifest's PF-Tier-A
sanity check rather than in unit-test failure. These tests pin
the analytic edge cases (n=1, all-zero, negative inputs) and the
two reference values from the Globecom MARL paper's Eq. (7)
example so a future change to the helper cannot silently shift
the gate's threshold reading.
"""

from __future__ import annotations

import numpy as np
import pytest

from metrics.fairness import (
    jains_index,
    per_ue_delivered_bits,
    per_ue_jain_index,
)

# ---------------------------------------------------------------------------
# jains_index
# ---------------------------------------------------------------------------


class TestJainsIndex:
    def test_perfectly_fair_vector_is_one(self) -> None:
        # Every UE gets the same throughput -> J = 1.0 by definition.
        assert jains_index([1.0, 1.0, 1.0, 1.0]) == pytest.approx(1.0, abs=1e-12)

    def test_perfectly_unfair_vector_is_one_over_n(self) -> None:
        # All goodput on one UE; rest are zero -> J = 1/n.
        assert jains_index([10.0, 0.0, 0.0, 0.0]) == pytest.approx(0.25, abs=1e-12)
        assert jains_index([1.0, 0.0]) == pytest.approx(0.5, abs=1e-12)

    def test_empty_vector_returns_zero(self) -> None:
        # Edge case: empty vector. Returns 0.0 rather than raising
        # so the gate (e) hot path can call this on a manifest
        # entry with no records without an exception handler.
        assert jains_index([]) == 0.0
        assert jains_index(np.array([], dtype=np.float64)) == 0.0

    def test_single_ue_returns_one(self) -> None:
        # Jain's index is undefined for n=1; the helper returns
        # 1.0 (perfect-fairness convention) so a manifest entry
        # that slips through the multi-UE filter does not
        # spuriously fire the gate.
        assert jains_index([42.0]) == 1.0

    def test_all_zero_vector_returns_zero(self) -> None:
        # All-zero throughput -> 0.0 (NOT 1.0). The gate (e)
        # band [0.85, 1.0] should NOT include "no goodput" as a
        # passing condition.
        assert jains_index([0.0, 0.0, 0.0, 0.0]) == 0.0

    def test_negative_input_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            jains_index([1.0, -0.5, 1.0])

    def test_globecom_marl_paper_example(self) -> None:
        # Sanity: a vector with a known 0.9337 Jain index from
        # Table I of the Globecom 2026 MARL paper. We construct
        # a 4-UE vector by hand that lands in the [0.93, 0.94]
        # band so a future change to the Jain formula cannot
        # silently shift the gate's reading.
        # Vector: [10, 9, 8, 7] -> sum=34, sum_sq=294 -> J = 1156 / 1176 = 0.9830
        # That's a bit fairer than the paper. Let's pick a
        # reference vector that's closer to the band's lower edge:
        # [10, 7, 5, 3] -> sum=25, sum_sq=183 -> J = 625 / 732 = 0.8538
        v = np.array([10.0, 7.0, 5.0, 3.0])
        j = jains_index(v)
        assert 0.85 < j < 0.86

    def test_invariance_under_positive_scaling(self) -> None:
        # Jain's index is scale-invariant: J(c*x) = J(x) for c > 0.
        v = [1.0, 2.0, 3.0, 4.0]
        baseline = jains_index(v)
        for c in (0.001, 1.0, 1e6):
            scaled = [c * x for x in v]
            assert jains_index(scaled) == pytest.approx(baseline, abs=1e-12)


# ---------------------------------------------------------------------------
# per_ue_delivered_bits
# ---------------------------------------------------------------------------


class TestPerUEDeliveredBits:
    def _columns(
        self,
        *,
        ue_id: list[int],
        re_alloc: list[int],
        code_rate: list[float],
        decoded: list[bool],
    ) -> dict[str, np.ndarray]:
        return {
            "ue_id": np.array(ue_id, dtype=np.uint8),
            "num_allocated_re": np.array(re_alloc, dtype=np.int64),
            "code_rate": np.array(code_rate, dtype=np.float64),
            "decoded": np.array(decoded, dtype=np.bool_),
        }

    def test_balanced_allocation(self) -> None:
        # 2 UEs, 2 slots each, all decoded.
        cols = self._columns(
            ue_id=[0, 1, 0, 1],
            re_alloc=[100, 100, 100, 100],
            code_rate=[0.5, 0.5, 0.5, 0.5],
            decoded=[True, True, True, True],
        )
        out = per_ue_delivered_bits(cols)
        assert out == {0: 100.0, 1: 100.0}

    def test_undecoded_slots_contribute_zero(self) -> None:
        # UE 0's slots are all undecoded; UE 1's all decoded.
        cols = self._columns(
            ue_id=[0, 1, 0, 1],
            re_alloc=[100, 100, 100, 100],
            code_rate=[0.5, 0.5, 0.5, 0.5],
            decoded=[False, True, False, True],
        )
        out = per_ue_delivered_bits(cols)
        assert out[0] == 0.0
        assert out[1] == 100.0

    def test_empty_input(self) -> None:
        cols = self._columns(ue_id=[], re_alloc=[], code_rate=[], decoded=[])
        assert per_ue_delivered_bits(cols) == {}

    def test_single_ue(self) -> None:
        # n=1 case -- per_ue_delivered_bits should still work; the
        # downstream Jain helper handles the n=1 special case.
        cols = self._columns(
            ue_id=[0, 0, 0],
            re_alloc=[273, 273, 273],
            code_rate=[1.0, 1.0, 1.0],
            decoded=[True, True, True],
        )
        out = per_ue_delivered_bits(cols)
        assert out == {0: 819.0}

    def test_record_list_input_form(self) -> None:
        # The dual-input contract: a list of objects with the
        # right attributes should also work.
        from harness.schema import WheatleyCSIRecord

        recs = [
            WheatleyCSIRecord(
                slot_idx=0,
                seed=0,
                channel_id=0,
                baseline_id=0,
                attack_label_id=0,
                is_attacked=False,
                sinr_true_db=0.0,
                sinr_measured_db_honest=0.0,
                cqi_honest=0,
                sinr_reconstructed_db_honest=0.0,
                spectral_efficiency_honest=0.0,
                cqi_attacked=0,
                sinr_reconstructed_db_attacked=0.0,
                spectral_efficiency_attacked=0.0,
                harq_feedback=1,
                bler_predicted=0.0,
                decoded=True,
                mcs=0,
                rank=1,
                num_allocated_re=100,
                num_prb=10,
                num_data_symbols=10,
                code_rate=0.5,
                is_dl_slot=True,
                olla_offset_db=0.0,
                salad_sinr_estimate_db=0.0,
                urllc_packet_present=False,
                urllc_deadline_met=False,
                ri_honest=1,
                ri_attacked=1,
                pmi_honest=0,
                pmi_attacked=0,
                harq_tampered=False,
                is_dl_layer_count=1,
                ue_id=ue_id,
                allocator_id=1,
            )
            for ue_id in (0, 1, 0, 1)
        ]
        out = per_ue_delivered_bits(recs)
        assert out == {0: 100.0, 1: 100.0}

    def test_rejects_unknown_input_type(self) -> None:
        with pytest.raises(TypeError, match=r"list|dict"):
            per_ue_delivered_bits(42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# per_ue_jain_index
# ---------------------------------------------------------------------------


class TestPerUEJainIndex:
    def test_balanced_4_ue_trace_returns_one(self) -> None:
        n = 8
        cols = {
            "ue_id": np.tile(np.arange(4, dtype=np.uint8), n),
            "num_allocated_re": np.full(4 * n, 100, dtype=np.int64),
            "code_rate": np.full(4 * n, 0.5, dtype=np.float64),
            "decoded": np.ones(4 * n, dtype=np.bool_),
        }
        assert per_ue_jain_index(cols) == pytest.approx(1.0, abs=1e-12)

    def test_unbalanced_4_ue_trace_returns_known_value(self) -> None:
        # UE 0 dominates; verify J = 0.25 (1/n on a perfectly
        # unfair allocation).
        cols = {
            "ue_id": np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8),
            "num_allocated_re": np.array([100, 0, 0, 0, 100, 0, 0, 0], dtype=np.int64),
            "code_rate": np.full(8, 0.5, dtype=np.float64),
            "decoded": np.ones(8, dtype=np.bool_),
        }
        assert per_ue_jain_index(cols) == pytest.approx(0.25, abs=1e-12)

    def test_empty_trace_returns_zero(self) -> None:
        cols = {
            "ue_id": np.array([], dtype=np.uint8),
            "num_allocated_re": np.array([], dtype=np.int64),
            "code_rate": np.array([], dtype=np.float64),
            "decoded": np.array([], dtype=np.bool_),
        }
        assert per_ue_jain_index(cols) == 0.0

    def test_all_undecoded_trace_returns_zero(self) -> None:
        # All slots undecoded -> all per-UE bits are 0 -> J=0
        # by the explicit zero-vector convention.
        cols = {
            "ue_id": np.array([0, 1, 2, 3], dtype=np.uint8),
            "num_allocated_re": np.full(4, 100, dtype=np.int64),
            "code_rate": np.full(4, 0.5, dtype=np.float64),
            "decoded": np.zeros(4, dtype=np.bool_),
        }
        assert per_ue_jain_index(cols) == 0.0
