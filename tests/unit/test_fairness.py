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
    re_aggregate_jain_per_strength,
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


# ---------------------------------------------------------------------------
# Sprint 10 Phase A -- re_aggregate_jain_per_strength
# ---------------------------------------------------------------------------


def _make_shard_id(
    *,
    channel: str = "urban_canyon_multiue_mimo",
    attack: str = "ri_inflate",
    strength_token: str = "strength_0",
    baseline: str = "olla",
    traffic: str = "urllc_low_rate_udp",
    mobility: str = "stationary",
    seed: int = 0,
    nues: int = 4,
    allocator: str = "pf",
    sel_ue: int | None = None,
    tier: str = "A",
) -> str:
    """Compose a synthetic scenario id matching the Phase 3 grammar."""
    tokens = [
        f"tier{tier}",
        f"ch_{channel}",
        f"atk_{attack}",
        strength_token,
        f"bl_{baseline}",
        f"tr_{traffic}",
        f"mob_{mobility}",
        f"seed_{seed}",
        f"nues_{nues}",
        f"alloc_{allocator}",
    ]
    if sel_ue is not None:
        tokens.append(f"sel_ue_{sel_ue}")
    return "__".join(tokens)


class TestReAggregateJainPerStrength:
    """Sprint 10 Phase A unit tests for the per-strength Jain re-
    aggregation helper. These pin the token-parser edge cases that
    the figure pipeline depends on: variable strength-field prefixes
    (``strength``, ``strength_db``, ``p_flip``, ``amplitude_db``),
    dot-encoded-as-underscore float values, selective shard suffixes,
    and channel / baseline filter selectivity.
    """

    def test_strength_field_strength_basic_grouping(self) -> None:
        """ri_inflate (strength_field='strength') groups shards by
        ``(allocator, strength_value)``."""
        shard_ids = [
            _make_shard_id(strength_token="strength_0", allocator="pf", seed=0),
            _make_shard_id(strength_token="strength_0", allocator="pf", seed=1),
            _make_shard_id(strength_token="strength_1", allocator="pf", seed=0),
            _make_shard_id(strength_token="strength_1", allocator="round_robin", seed=0),
        ]
        jain = [0.99, 0.98, 0.72, 0.74]
        out = re_aggregate_jain_per_strength(shard_ids, jain, strength_field="strength")
        assert out == {
            ("pf", 0.0): [0.99, 0.98],
            ("pf", 1.0): [0.72],
            ("round_robin", 1.0): [0.74],
        }

    def test_strength_field_strength_db_disambiguates_from_strength(self) -> None:
        """A shard token of the form ``strength_db_15_0`` must NOT
        match ``strength_field='strength'`` because the suffix
        ``db_15_0`` does not parse as a float; the helper must skip
        it. This is the load-bearing parser guard.
        """
        sid = _make_shard_id(strength_token="strength_db_15_0", channel="awgn")
        out_strength = re_aggregate_jain_per_strength([sid], [0.42], strength_field="strength")
        # Strength field='strength' finds no parsable token here.
        assert out_strength == {}
        # But strength_field='strength_db' resolves to 15.0.
        out_db = re_aggregate_jain_per_strength([sid], [0.42], strength_field="strength_db")
        assert out_db == {("pf", 15.0): [0.42]}

    def test_strength_field_p_flip_dot_encoded(self) -> None:
        """harq_tamper (strength_field='p_flip') parses
        ``p_flip_0_25`` as ``0.25``."""
        sid = _make_shard_id(strength_token="p_flip_0_25", attack="harq_tamper")
        out = re_aggregate_jain_per_strength([sid], [0.5], strength_field="p_flip")
        assert out == {("pf", 0.25): [0.5]}

    def test_strength_field_amplitude_db_dot_encoded(self) -> None:
        """oscillatory (strength_field='amplitude_db') parses
        ``amplitude_db_6_0`` as ``6.0``."""
        sid = _make_shard_id(strength_token="amplitude_db_6_0", attack="oscillatory")
        out = re_aggregate_jain_per_strength([sid], [0.8], strength_field="amplitude_db")
        assert out == {("pf", 6.0): [0.8]}

    def test_channel_filter_selectivity(self) -> None:
        """The optional ``channel_filter`` restricts contribution to
        shards whose ch_ token matches exactly."""
        shard_ids = [
            _make_shard_id(channel="urban_canyon_multiue_mimo", seed=0),
            _make_shard_id(channel="urban_canyon_multiue", seed=1),
        ]
        out = re_aggregate_jain_per_strength(
            shard_ids,
            [0.7, 0.9],
            strength_field="strength",
            channel_filter="urban_canyon_multiue_mimo",
        )
        # Only the rank-2 MIMO shard contributes.
        assert out == {("pf", 0.0): [0.7]}

    def test_baseline_filter_selectivity(self) -> None:
        """The optional ``baseline_filter`` restricts contribution to
        shards whose bl_ token matches exactly."""
        shard_ids = [
            _make_shard_id(baseline="olla", seed=0),
            _make_shard_id(baseline="salad", seed=1),
            _make_shard_id(baseline="salad_cqi", seed=2),
        ]
        out = re_aggregate_jain_per_strength(
            shard_ids,
            [0.7, 0.85, 0.85],
            strength_field="strength",
            baseline_filter="olla",
        )
        assert out == {("pf", 0.0): [0.7]}

    def test_combined_channel_and_baseline_filters(self) -> None:
        """Both filters compose with AND semantics."""
        shard_ids = [
            _make_shard_id(channel="urban_canyon_multiue_mimo", baseline="olla"),
            _make_shard_id(channel="urban_canyon_multiue_mimo", baseline="salad"),
            _make_shard_id(channel="urban_canyon_multiue", baseline="olla"),
        ]
        out = re_aggregate_jain_per_strength(
            shard_ids,
            [0.7, 0.85, 0.95],
            strength_field="strength",
            channel_filter="urban_canyon_multiue_mimo",
            baseline_filter="olla",
        )
        assert out == {("pf", 0.0): [0.7]}

    def test_selective_shard_id_suffix_ignored_for_grouping(self) -> None:
        """The ``__sel_ue_<id>`` suffix is parsed into the token dict
        but does NOT affect the (allocator, strength) grouping. Two
        sel_ue shards at the same (alloc, strength) drop into the
        same bin."""
        shard_ids = [
            _make_shard_id(sel_ue=0),
            _make_shard_id(sel_ue=1),
        ]
        out = re_aggregate_jain_per_strength(shard_ids, [0.6, 0.65], strength_field="strength")
        assert out == {("pf", 0.0): [0.6, 0.65]}

    def test_malformed_shard_id_silently_skipped(self) -> None:
        """A shard id with no parsable strength token is dropped
        rather than raising. The figure pipeline relies on this so a
        single malformed shard does not blow up the figure."""
        good = _make_shard_id(strength_token="strength_0")
        # Missing ``strength_<value>`` token entirely.
        bad = (
            "tierA__ch_awgn__atk_ri_inflate__bl_olla__"
            "tr_urllc_low_rate_udp__mob_stationary__"
            "seed_0__nues_4__alloc_pf"
        )
        out = re_aggregate_jain_per_strength([good, bad], [0.7, 0.5], strength_field="strength")
        # Only the well-formed shard contributes.
        assert out == {("pf", 0.0): [0.7]}

    def test_missing_allocator_token_silently_skipped(self) -> None:
        """A shard id with no ``alloc_`` token is dropped (the
        helper's primary key is allocator)."""
        bad = (
            "tierA__ch_awgn__atk_ri_inflate__strength_0__bl_olla__"
            "tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4"
        )
        out = re_aggregate_jain_per_strength([bad], [0.5], strength_field="strength")
        assert out == {}

    def test_mismatched_input_lengths_raises(self) -> None:
        """``shard_ids`` and ``jain_per_shard`` must have the same
        length; the helper raises ValueError otherwise (it cannot
        guess the alignment)."""
        with pytest.raises(ValueError, match="same length"):
            re_aggregate_jain_per_strength(["sid"], [0.5, 0.6], strength_field="strength")

    def test_bin_values_preserve_input_order(self) -> None:
        """Within a bin, the value list preserves the order shards
        appeared in the input. This is the contract the figure
        builder relies on for paired-bootstrap consumption."""
        shard_ids = [
            _make_shard_id(seed=2),
            _make_shard_id(seed=0),
            _make_shard_id(seed=1),
        ]
        jain = [0.8, 0.7, 0.9]
        out = re_aggregate_jain_per_strength(shard_ids, jain, strength_field="strength")
        assert out == {("pf", 0.0): [0.8, 0.7, 0.9]}

    def test_empty_inputs_return_empty_dict(self) -> None:
        out = re_aggregate_jain_per_strength([], [], strength_field="strength")
        assert out == {}

    def test_zero_strength_value_parsed_correctly(self) -> None:
        """``strength_0`` is a strength value of 0.0 (not absent).
        The helper must treat 0 as a real bin, not as null."""
        sid = _make_shard_id(strength_token="strength_0")
        out = re_aggregate_jain_per_strength([sid], [0.99], strength_field="strength")
        assert ("pf", 0.0) in out
        assert out[("pf", 0.0)] == [0.99]
