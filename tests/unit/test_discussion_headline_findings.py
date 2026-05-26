"""Phase 4 Sprint 10 Phase D.2 / Sprint 6.3 discussion-metrics tests.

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
* Sprint 6.3 -- the retired
  ``saturation_knee_window_per_channel_olla_over_report`` key is
  replaced by ``bias_headroom_threshold_per_channel`` (per-channel
  strength at which OLLA over_report BLER first crosses 0.5).
* Schema bump -- the top-level ``schema_version`` is
  ``"p4s10e.v1"`` (Sprint 6.3 bumped from ``p4s10d.v1``).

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
    _bias_headroom_threshold_per_channel,
    _boccuzzi_anchor,
    _cdl_a_ri_inflate_total_saturation,
    _headline_findings,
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
    def test_schema_is_p4s10e_v1(self) -> None:
        assert DISCUSSION_SCHEMA_VERSION == "p4s10e.v1"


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
# Sprint 6.3 -- bias-headroom threshold per channel
# ---------------------------------------------------------------------------


def _per_attack_bundle_with_olla_over_report_curves() -> dict:
    """Synthetic per_attack_bundle covering OLLA / cqi_sinr_bias /
    over_report curves on three channels with different crossing
    behaviours.

    * ``awgn`` crosses 0.5 at 24 dB (BLER 0.31 at 21, 1.00 at 24).
      Exercises the "happy path" -- a strict crossing between two
      grid points.
    * ``tdl_d`` crosses 0.5 at 21 dB (BLER 0.39 at 18, 0.70 at 21).
      Exercises a different crossing location per channel.
    * ``cdl_a`` has BLER <= 0.5 across the entire swept grid (peaks
      at 0.30 by 30 dB). Exercises the "no crossing" path.

    The bundle also carries unrelated rows (vanilla SALAD, SALAD-CQI,
    a non-over_report attack, and a non-cqi_sinr_bias family) so the
    helper's filter logic is exercised too.
    """
    awgn_over_report = [
        {
            "attack": "over_report",
            "strength_field": "strength_db",
            "strength_value": sv,
            "bler_mean": bler,
        }
        for sv, bler in (
            (0.0, 0.09),
            (9.0, 0.15),
            (18.0, 0.21),
            (21.0, 0.31),
            (24.0, 1.0),
        )
    ]
    tdl_d_over_report = [
        {
            "attack": "over_report",
            "strength_field": "strength_db",
            "strength_value": sv,
            "bler_mean": bler,
        }
        for sv, bler in (
            (0.0, 0.10),
            (15.0, 0.20),
            (18.0, 0.39),
            (21.0, 0.70),
            (24.0, 1.0),
        )
    ]
    cdl_a_over_report = [
        {
            "attack": "over_report",
            "strength_field": "strength_db",
            "strength_value": sv,
            "bler_mean": bler,
        }
        for sv, bler in (
            (0.0, 0.13),
            (9.0, 0.19),
            (18.0, 0.24),
            (30.0, 0.30),
        )
    ]
    # Decoy rows that should be filtered out.
    awgn_under_report = [
        {
            "attack": "under_report",
            "strength_field": "strength_db",
            "strength_value": 9.0,
            "bler_mean": 0.99,  # would dominate if filter is broken
        }
    ]
    return {
        "by_triple": {
            ("awgn", "cqi_sinr_bias", "olla"): {"cells": awgn_over_report + awgn_under_report},
            ("tdl_d", "cqi_sinr_bias", "olla"): {"cells": tdl_d_over_report},
            ("cdl_a", "cqi_sinr_bias", "olla"): {"cells": cdl_a_over_report},
            # Vanilla SALAD baseline on the same family must be ignored.
            ("awgn", "cqi_sinr_bias", "salad"): {
                "cells": [
                    {
                        "attack": "over_report",
                        "strength_field": "strength_db",
                        "strength_value": 9.0,
                        "bler_mean": 0.99,  # would dominate if filter is broken
                    }
                ]
            },
            # Non-cqi_sinr_bias family on OLLA must be ignored.
            ("awgn", "oscillatory", "olla"): {
                "cells": [
                    {
                        "attack": "oscillatory",
                        "strength_field": "amplitude_db",
                        "strength_value": 9.0,
                        "bler_mean": 0.99,
                    }
                ]
            },
        },
        "files": [],
    }


class TestBiasHeadroomThresholdPerChannel:
    def test_crossing_at_24_db_awgn(self) -> None:
        out = _bias_headroom_threshold_per_channel(
            _per_attack_bundle_with_olla_over_report_curves(),
        )
        awgn = out["awgn"]
        assert awgn["strength_field"] == "strength_db"
        assert awgn["strength_value_first_above_threshold"] == 24.0
        assert awgn["bler_at_first_above"] == pytest.approx(1.0)
        # Immediately lower grid point is 21 dB at BLER 0.31.
        assert awgn["strength_value_just_below"] == 21.0
        assert awgn["bler_just_below"] == pytest.approx(0.31)
        assert awgn["bler_threshold"] == pytest.approx(0.5)
        assert "bias-headroom exhausted" in awgn["finding_label"]

    def test_crossing_at_21_db_tdl_d(self) -> None:
        out = _bias_headroom_threshold_per_channel(
            _per_attack_bundle_with_olla_over_report_curves(),
        )
        tdl_d = out["tdl_d"]
        assert tdl_d["strength_value_first_above_threshold"] == 21.0
        assert tdl_d["bler_at_first_above"] == pytest.approx(0.70)
        assert tdl_d["strength_value_just_below"] == 18.0

    def test_no_crossing_yields_nan(self) -> None:
        out = _bias_headroom_threshold_per_channel(
            _per_attack_bundle_with_olla_over_report_curves(),
        )
        cdl_a = out["cdl_a"]
        import math

        assert math.isnan(cdl_a["strength_value_first_above_threshold"])
        assert math.isnan(cdl_a["bler_at_first_above"])
        assert math.isnan(cdl_a["bler_just_below"])
        assert "no bias-headroom crossing" in cdl_a["finding_label"]

    def test_only_olla_over_report_cells_consumed(self) -> None:
        """The vanilla-SALAD baseline, the under_report attack, and the
        oscillatory family carry BLER = 0.99 cells; if the filter is
        broken these would surface as the AWGN crossing. The expected
        AWGN crossing at 24 dB confirms the filter is intact.
        """
        out = _bias_headroom_threshold_per_channel(
            _per_attack_bundle_with_olla_over_report_curves(),
        )
        # AWGN crossing did not regress to 9 dB / under_report.
        assert out["awgn"]["strength_value_first_above_threshold"] == 24.0

    def test_empty_bundle_returns_empty_dict(self) -> None:
        assert _bias_headroom_threshold_per_channel({"by_triple": {}}) == {}

    def test_custom_threshold_lowers_crossing(self) -> None:
        out = _bias_headroom_threshold_per_channel(
            _per_attack_bundle_with_olla_over_report_curves(),
            bler_threshold=0.2,
        )
        # At threshold 0.2, AWGN first crosses at 18 dB (BLER 0.21).
        assert out["awgn"]["strength_value_first_above_threshold"] == 18.0
        assert out["awgn"]["bler_threshold"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# Top-level integration: extract_discussion_metrics
# ---------------------------------------------------------------------------


class TestExtractDiscussionMetricsIntegration:
    def test_returns_schema_p4s10e_v1(self) -> None:
        out = extract_discussion_metrics(
            rue_payload=_rue_payload_with_mimo_and_cdl_a(),
            jain_payload=_jain_payload_with_pf_rr_ri_inflate(),
            flat_cell_payload=_flat_cell_payload(),
            three_way_payload=_three_way_payload(),
            per_attack_bundle=_per_attack_bundle_with_olla_over_report_curves(),
        )
        assert out["schema_version"] == "p4s10e.v1"
        assert "headline_findings" in out
        # Boccuzzi anchor has the band flags.
        assert "boccuzzi_band" in out["boccuzzi_rue_sched_calibration_anchor"]
        # Sprint 6.3: the saturation_knee key is gone; the
        # bias_headroom_threshold key replaces it.
        assert "saturation_knee_window_per_channel_olla_over_report" not in out
        assert "bias_headroom_threshold_per_channel" in out
        bh = out["bias_headroom_threshold_per_channel"]
        # AWGN crossing wired in correctly through the top-level call.
        assert bh["awgn"]["strength_value_first_above_threshold"] == 24.0
        # Immunity extent has coordinates_by_triple.
        assert "coordinates_by_triple" in out["vanilla_salad_immunity_extent"]
