"""Phase 4 Sprint 10 Phase D.2 -- discussion-metrics finalization tests.

Pins the contracts of:

* D.2.a -- the four ``headline_findings`` entries
  (``mimo_ri_inflate_spatial_saturation``,
  ``cdl_a_ri_inflate_total_saturation``,
  ``pf_vs_round_robin_jain_inversion_under_ri_inflate``,
  ``salad_cqi_transient_dynamics_by_attack``).
* D.2.b -- the extended Boccuzzi anchor block carries
  ``boccuzzi_band``, ``gate_a_band``, ``passes_gate_a``,
  ``within_boccuzzi_band``, ``v1_anchor_mean``, and ``v1_anchor_ci``.
* D.2.c -- ``notable_rue_waste_signatures`` is deduped on
  ``(channel, attack, baseline)`` with
  ``n_strength_points_above_threshold`` recording how broad the
  signature is.
* D.2.d -- ``vanilla_salad_immunity_extent`` carries the nested
  ``coordinates_by_triple`` map AND a ``coverage_density`` scalar
  in addition to the legacy flat ``coordinates`` list.
* D.2.e -- knee dicts carry both ``label`` (legacy) and ``regime``
  (paper-natural alias).
* Schema bump -- the top-level ``schema_version`` is
  ``"p4s10d.v1"``.

The tests build small synthetic payloads so the contracts are
checked without depending on the live v1 archive bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.discussion import (  # noqa: E402
    DISCUSSION_SCHEMA_VERSION,
    _boccuzzi_anchor,
    _cdl_a_ri_inflate_total_saturation,
    _headline_findings,
    _knee_to_dict,
    _mimo_ri_inflate_spatial_saturation,
    _notable_rue_waste_signatures,
    _pf_vs_round_robin_jain_inversion_under_ri_inflate,
    _salad_cqi_transient_dynamics_by_attack,
    _salad_cqi_transient_regime,
    _vanilla_salad_immunity_extent,
    extract_discussion_metrics,
)

# ---------------------------------------------------------------------------
# Synthetic payload fixtures
# ---------------------------------------------------------------------------


def _rue_payload_with_mimo_and_cdl_a() -> dict:
    """Synthetic rue_table payload covering the MIMO + CDL-A
    ri_inflate cells the headline-findings helpers read.
    """
    return {
        "release": {
            "manifest_sha256": "0" * 64,
            "short_sha": "0" * 12,
            "sweep_name": "test",
            "schema_version": "1.4",
            "n_scenarios": 100,
            "frozen_at": "2026-01-01T00:00:00Z",
        },
        "per_cell": [
            # Boccuzzi anchor
            {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "strength_field": "p_flip",
                "strength_value": 0.0,
                "rue_sched_mean": 0.409,
                "rue_sched_ci_lower": 0.405,
                "rue_sched_ci_upper": 0.413,
                "rue_good_mean": 0.398,
                "rue_waste_mean": 0.011,
                "n_seeds": 5,
            },
            # MIMO ri_inflate cells (pf + round_robin x 3 baselines)
            *[
                {
                    "channel": "urban_canyon_multiue_mimo",
                    "attack": "ri_inflate",
                    "baseline": baseline,
                    "strength_field": "strength",
                    "strength_value": 3.0,
                    "allocator": allocator,
                    "rue_sched_mean": 0.5,
                    "rue_sched_ci_lower": 0.49,
                    "rue_sched_ci_upper": 0.51,
                    "rue_good_mean": rue_good,
                    "rue_waste_mean": 0.5 - rue_good,
                    "n_seeds": 2,
                }
                for baseline, rue_good in (("olla", 0.17), ("salad", 0.18), ("salad_cqi", 0.20))
                for allocator in ("pf", "round_robin")
            ],
            # CDL-A ri_inflate cells (3 baselines, no allocator since single-UE)
            *[
                {
                    "channel": "cdl_a",
                    "attack": "ri_inflate",
                    "baseline": baseline,
                    "strength_field": "strength",
                    "strength_value": 3.0,
                    "rue_sched_mean": 0.227,
                    "rue_sched_ci_lower": 0.227,
                    "rue_sched_ci_upper": 0.227,
                    "rue_good_mean": 0.0,
                    "rue_waste_mean": 0.227,
                    "n_seeds": 1,
                }
                for baseline in ("olla", "salad", "salad_cqi")
            ],
            # AWGN over_report at 4 strengths above threshold -- exercises
            # the dedup logic.
            *[
                {
                    "channel": "awgn",
                    "attack": "over_report",
                    "baseline": "olla",
                    "strength_field": "strength_db",
                    "strength_value": sv,
                    "rue_sched_mean": 0.45,
                    "rue_sched_ci_lower": 0.44,
                    "rue_sched_ci_upper": 0.46,
                    "rue_good_mean": 0.0,
                    "rue_waste_mean": 0.45,
                    "n_seeds": 5,
                }
                for sv in (18.0, 19.0, 20.0, 21.0)
            ],
        ],
    }


def _jain_payload_with_pf_rr_ri_inflate() -> dict:
    return {
        "cells": [
            {
                "allocator": "pf",
                "attack": "null",
                "headline_ci": {"mean": 0.999, "lower": 0.998, "upper": 1.0},
            },
            {
                "allocator": "pf",
                "attack": "ri_inflate",
                "headline_ci": {"mean": 0.809, "lower": 0.7, "upper": 0.9},
            },
            {
                "allocator": "round_robin",
                "attack": "null",
                "headline_ci": {"mean": 0.994, "lower": 0.99, "upper": 1.0},
            },
            {
                "allocator": "round_robin",
                "attack": "ri_inflate",
                "headline_ci": {"mean": 0.828, "lower": 0.72, "upper": 0.92},
            },
        ],
    }


def _three_way_payload() -> dict:
    return {
        "contrasts": [
            {
                "channel": "awgn",
                "attack": "oscillatory",
                "strength_field": "amplitude_db",
                "strength_value": 9.0,
                "salad_cqi_transient": {"delta_mean": 0.16},
                "olla_vs_salad_with_cqi": {"double_difference_mean": 0.08},
            },
            {
                "channel": "awgn",
                "attack": "targeted_tail",
                "strength_field": "p_fire",
                "strength_value": 0.10,
                "salad_cqi_transient": {"delta_mean": -0.02},
                "olla_vs_salad_with_cqi": {"double_difference_mean": 0.05},
            },
        ],
    }


def _flat_cell_payload() -> dict:
    return {
        "verdicts": [
            # 4 harq_path_invariant verdicts on 4 (channel, attack)
            # cells; baseline always salad.
            {
                "verdict_class": "harq_path_invariant",
                "coordinate": {"channel": ch, "attack": atk, "baseline": "salad"},
                "evidence": {"columns": ["mcs", "harq_feedback"]},
            }
            for ch, atk in (
                ("awgn", "over_report"),
                ("awgn", "oscillatory"),
                ("tdl_c", "over_report"),
                ("tdl_d", "over_report"),
            )
        ],
    }


# ---------------------------------------------------------------------------
# Schema version
# ---------------------------------------------------------------------------


class TestSchemaVersion:
    def test_schema_is_p4s10d_v1(self) -> None:
        assert DISCUSSION_SCHEMA_VERSION == "p4s10d.v1"


# ---------------------------------------------------------------------------
# D.2.a -- headline_findings
# ---------------------------------------------------------------------------


class TestMimoRiInflateSpatialSaturation:
    def test_returns_per_baseline_summary(self) -> None:
        result = _mimo_ri_inflate_spatial_saturation(_rue_payload_with_mimo_and_cdl_a())
        assert result is not None
        assert result["channel"] == "urban_canyon_multiue_mimo"
        assert result["attack_operator"] == "ri_inflate"
        assert set(result["per_baseline"]) == {"olla", "salad", "salad_cqi"}
        # Each baseline has both waste_share_pct and rue_good_mean
        for baseline_dict in result["per_baseline"].values():
            assert "waste_share_pct" in baseline_dict
            assert "rue_good_mean" in baseline_dict
        # Mean across baselines is reported
        assert "waste_share_mean_across_baselines_pct" in result
        assert "rue_good_mean_across_baselines" in result

    def test_returns_none_when_cells_absent(self) -> None:
        result = _mimo_ri_inflate_spatial_saturation({"per_cell": []})
        assert result is None

    def test_averages_across_allocators(self) -> None:
        """Both pf and round_robin rows present; the per-baseline
        scalars must be the arithmetic mean across them.
        """
        result = _mimo_ri_inflate_spatial_saturation(_rue_payload_with_mimo_and_cdl_a())
        # OLLA has rue_good=0.17 on both pf and rr -> mean 0.17.
        assert abs(result["per_baseline"]["olla"]["rue_good_mean"] - 0.17) < 1e-9


class TestCdlARiInflateTotalSaturation:
    def test_returns_per_baseline_with_zero_rue_good(self) -> None:
        result = _cdl_a_ri_inflate_total_saturation(_rue_payload_with_mimo_and_cdl_a())
        assert result is not None
        assert result["channel"] == "cdl_a"
        for baseline_dict in result["per_baseline"].values():
            assert baseline_dict["waste_share_pct"] == 100.0
            assert baseline_dict["rue_good_mean"] == 0.0

    def test_returns_none_on_empty(self) -> None:
        assert _cdl_a_ri_inflate_total_saturation({"per_cell": []}) is None


class TestPfVsRoundRobinJainInversion:
    def test_returns_signed_delta(self) -> None:
        result = _pf_vs_round_robin_jain_inversion_under_ri_inflate(
            _jain_payload_with_pf_rr_ri_inflate()
        )
        assert result is not None
        # pf drops 0.190 (0.999 - 0.809), rr drops 0.166 (0.994 - 0.828)
        assert abs(result["pf_drop"] - 0.190) < 1e-9
        assert abs(result["rr_drop"] - 0.166) < 1e-9
        # delta_pf_minus_rr is positive: PF degrades more.
        assert result["delta_pf_minus_rr"] > 0

    def test_returns_none_on_missing_allocator(self) -> None:
        # Only PF cells, no round-robin.
        partial = {
            "cells": [
                {
                    "allocator": "pf",
                    "attack": "null",
                    "headline_ci": {"mean": 0.999},
                },
                {
                    "allocator": "pf",
                    "attack": "ri_inflate",
                    "headline_ci": {"mean": 0.8},
                },
            ],
        }
        assert _pf_vs_round_robin_jain_inversion_under_ri_inflate(partial) is None


class TestSaladCqiTransientDynamicsByAttack:
    def test_regime_classification(self) -> None:
        result = _salad_cqi_transient_dynamics_by_attack(_three_way_payload())
        assert len(result) == 2
        # First: ratio = 0.16 / 0.08 = 2.0 -> transient_dominant
        first = result[0]
        assert first["regime_label"] == "transient_dominant"
        # Second: ratio = -0.02 / 0.05 = -0.4 -> pre_convergence_harm
        second = result[1]
        assert second["regime_label"] == "pre_convergence_harm"


class TestSaladCqiTransientRegimeFunction:
    @pytest.mark.parametrize(
        "ratio,expected",
        [
            (-0.5, "pre_convergence_harm"),
            (0.0, "pure_steady"),
            (0.3, "steady_dominant"),
            (0.99, "steady_dominant"),
            (1.0, "transient_dominant"),
            (5.0, "transient_dominant"),
            (float("nan"), "unmeasured"),
        ],
    )
    def test_regime_classification(self, ratio: float, expected: str) -> None:
        assert _salad_cqi_transient_regime(ratio) == expected


class TestHeadlineFindingsAssembly:
    def test_returns_all_four_keys(self) -> None:
        out = _headline_findings(
            rue_payload=_rue_payload_with_mimo_and_cdl_a(),
            jain_payload=_jain_payload_with_pf_rr_ri_inflate(),
            three_way_payload=_three_way_payload(),
        )
        assert set(out.keys()) == {
            "mimo_ri_inflate_spatial_saturation",
            "cdl_a_ri_inflate_total_saturation",
            "pf_vs_round_robin_jain_inversion_under_ri_inflate",
            "salad_cqi_transient_dynamics_by_attack",
        }


# ---------------------------------------------------------------------------
# D.2.b -- extended Boccuzzi anchor
# ---------------------------------------------------------------------------


class TestBoccuzziAnchorExtended:
    def test_carries_band_flags(self) -> None:
        anchor = _boccuzzi_anchor(_rue_payload_with_mimo_and_cdl_a())
        assert anchor is not None
        assert anchor["boccuzzi_band"] == [0.45, 0.49]
        assert anchor["gate_a_band"] == [0.38, 0.50]
        # mean=0.409 is inside [0.38, 0.50] but outside [0.45, 0.49]
        assert anchor["passes_gate_a"] is True
        assert anchor["within_boccuzzi_band"] is False

    def test_carries_aliased_fields(self) -> None:
        anchor = _boccuzzi_anchor(_rue_payload_with_mimo_and_cdl_a())
        assert anchor is not None
        assert anchor["v1_anchor_mean"] == anchor["rue_sched_mean"]
        assert anchor["v1_anchor_ci"] == [
            anchor["rue_sched_ci_lower"],
            anchor["rue_sched_ci_upper"],
        ]


# ---------------------------------------------------------------------------
# D.2.c -- notable_rue_waste_signatures dedup
# ---------------------------------------------------------------------------


class TestNotableRueWasteSignaturesDedup:
    def test_dedup_keeps_highest_per_triple(self) -> None:
        rue = _rue_payload_with_mimo_and_cdl_a()
        # The fixture has 4 strength points for awgn/over_report/olla
        # at 100% waste share each. Dedup should collapse to one.
        sigs = _notable_rue_waste_signatures(rue)
        triples = [(s["channel"], s["attack_operator"], s["baseline"]) for s in sigs]
        # Each triple appears at most once.
        assert len(triples) == len(set(triples))

    def test_n_strength_points_counter(self) -> None:
        rue = _rue_payload_with_mimo_and_cdl_a()
        sigs = _notable_rue_waste_signatures(rue)
        # Find the awgn/over_report/olla entry -- the fixture has 4
        # strength points above threshold.
        for s in sigs:
            if (s["channel"], s["attack_operator"], s["baseline"]) == (
                "awgn",
                "over_report",
                "olla",
            ):
                assert s["n_strength_points_above_threshold"] == 4
                return
        pytest.fail("expected awgn/over_report/olla in signatures")


# ---------------------------------------------------------------------------
# D.2.d -- vanilla_salad_immunity_extent restructuring
# ---------------------------------------------------------------------------


class TestVanillaSaladImmunityExtentNested:
    def test_carries_nested_coordinates_by_triple(self) -> None:
        result = _vanilla_salad_immunity_extent(_flat_cell_payload())
        assert "coordinates_by_triple" in result
        # AWGN has two attacks (over_report, oscillatory).
        assert "awgn" in result["coordinates_by_triple"]
        assert set(result["coordinates_by_triple"]["awgn"].keys()) == {
            "over_report",
            "oscillatory",
        }
        assert "salad" in result["coordinates_by_triple"]["awgn"]["over_report"]

    def test_legacy_flat_coordinates_kept(self) -> None:
        result = _vanilla_salad_immunity_extent(_flat_cell_payload())
        assert "coordinates" in result
        assert len(result["coordinates"]) == 4

    def test_coverage_density_finite(self) -> None:
        result = _vanilla_salad_immunity_extent(_flat_cell_payload())
        density = result["coverage_density"]
        # 4 unique triples / (3 channels x 2 attacks x 1 baseline = 6) = 0.667
        assert 0.0 <= density <= 1.0


# ---------------------------------------------------------------------------
# D.2.e -- knee regime field
# ---------------------------------------------------------------------------


class TestKneeRegimeField:
    def test_regime_copied_from_label(self) -> None:
        knee = _knee_to_dict({"lower": 18.0, "upper": 30.0, "label": "absorbing_barrier"})
        assert knee is not None
        assert knee["regime"] == knee["label"]
        assert knee["regime"] == "absorbing_barrier"

    def test_legacy_label_kept(self) -> None:
        knee = _knee_to_dict({"lower": 15.0, "upper": 16.0, "label": "phase_transition"})
        assert knee is not None
        assert knee["label"] == "phase_transition"

    def test_dataclass_input(self) -> None:
        class _StubKnee:
            lower = 1.0
            upper = 2.0
            label = "phase_transition"

        knee = _knee_to_dict(_StubKnee())
        assert knee is not None
        assert knee["regime"] == "phase_transition"


# ---------------------------------------------------------------------------
# Top-level integration: extract_discussion_metrics
# ---------------------------------------------------------------------------


class TestExtractDiscussionMetricsIntegration:
    def test_returns_schema_p4s10d_v1(self) -> None:
        out = extract_discussion_metrics(
            rue_payload=_rue_payload_with_mimo_and_cdl_a(),
            jain_payload=_jain_payload_with_pf_rr_ri_inflate(),
            flat_cell_payload=_flat_cell_payload(),
            three_way_payload=_three_way_payload(),
            per_attack_bundle={"by_triple": {}, "files": []},
            saturation_knees={
                "awgn": {
                    "lower": 18.0,
                    "upper": 30.0,
                    "label": "absorbing_barrier",
                },
            },
        )
        assert out["schema_version"] == "p4s10d.v1"
        assert "headline_findings" in out
        # Boccuzzi anchor has the band flags
        assert "boccuzzi_band" in out["boccuzzi_rue_sched_calibration_anchor"]
        # Knee has regime
        assert "regime" in out["saturation_knee_window_per_channel_olla_over_report"]["awgn"]
        # Immunity extent has coordinates_by_triple
        assert "coordinates_by_triple" in out["vanilla_salad_immunity_extent"]
