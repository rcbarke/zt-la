"""Phase 4 Sprint 10 Phase B -- unit tests for the new figure helpers.

These tests cover the leaf helpers and contracts that Phase B added
to :mod:`attacks.impact.figures`:

* :func:`compute_saturation_knee_window` -- the OLLA saturation-regime
  detector that drives the Fig. 2 annotation, Table 1's
  ``saturation_knee_window`` column, and the discussion-metrics log
  entry ``saturation_knee_window_per_channel_olla_over_report``.
* :func:`build_fig_2_signature_points` -- the per-channel BLER
  signature-point extractor that joins the Sprint 2 per-attack-metrics
  cube into the (channel, baseline, strength) shape Fig. 2 plots.
* :func:`make_fig_2`, :func:`make_fig_2_supplementary`,
  :func:`make_fig_3d_v95` -- the three new figure entry points.
  These tests run against synthetic fixtures only; the integration
  test suite (``tests/integration/test_paper_figures.py``) covers
  bit-equality against the release-archive emit.

Phase B canonicalization stamp: seed 18 (provenance-only, recorded in
``fig_metadata.json`` and the validate_asr orchestrator). No
statistical primitive in this module consumes seed 18 as a sampling
seed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.figures import (  # noqa: E402
    DEFAULT_BASELINES,
    DEFAULT_TIER_B_CHANNELS,
    FIG_2_FILENAME_STEM,
    FIG_2_SUPPLEMENTARY_FILENAME_STEM,
    FIG_3D_FILENAME_STEM,
    FIG_PANEL_2_CHANNEL_TITLES,
    SPRINT_10_PHASE_B_SEED,
    KneeWindow,
    build_fig_2_signature_points,
    compute_saturation_knee_window,
    load_per_attack_metrics_dir,
    make_fig_2,
    make_fig_2_supplementary,
    make_fig_3d_v95,
    sha256_of_file,
)

# ---------------------------------------------------------------------------
# Constants the test suite pins
# ---------------------------------------------------------------------------


# The canonical 0-30 dB strength grid Sprint 9.4 froze; replicated
# here as a test constant so the knee-detector unit tests do not
# depend on the dataset loader being importable.
_STRENGTH_GRID_30DB: tuple[float, ...] = (
    0.0,
    3.0,
    6.0,
    9.0,
    12.0,
    15.0,
    16.0,
    17.0,
    18.0,
    19.0,
    20.0,
    21.0,
    24.0,
    27.0,
    30.0,
)


# ---------------------------------------------------------------------------
# Phase B provenance stamp
# ---------------------------------------------------------------------------


def test_sprint_10_phase_b_seed_value() -> None:
    """Pin the Phase B provenance seed.

    The seed is provenance-only (it is stamped into
    ``fig_metadata.json`` so the bit-equality test is deterministic
    across re-runs from a clean tree); it is NOT consumed by any
    statistical primitive. Pinning the value here means a downstream
    consumer that wants to assert the metadata's seed roundtrip has
    a clear contract anchor.
    """
    assert SPRINT_10_PHASE_B_SEED == 18


def test_default_tier_b_channels_excludes_cdl_a() -> None:
    """Pin the Tier-B channel tuple Fig. 2 plots.

    CDL-A is intentionally excluded because the v1 archive has
    ``n_seeds=1`` on CDL-A spatial-attack cells; Sprint 9.7 Phase B
    noted ``n_seeds=5`` as the load-bearing anchor for the
    paired-bootstrap CI to be interpretable.
    """
    assert DEFAULT_TIER_B_CHANNELS == ("awgn", "tdl_c", "tdl_d")
    assert "cdl_a" not in DEFAULT_TIER_B_CHANNELS


def test_panel_titles_cover_all_tier_b_channels() -> None:
    """Every channel in :data:`DEFAULT_TIER_B_CHANNELS` has a title."""
    for channel in DEFAULT_TIER_B_CHANNELS:
        assert channel in FIG_PANEL_2_CHANNEL_TITLES, f"missing title for {channel}"
        assert FIG_PANEL_2_CHANNEL_TITLES[channel], "title must be non-empty"


# ---------------------------------------------------------------------------
# compute_saturation_knee_window
# ---------------------------------------------------------------------------


class TestComputeSaturationKneeWindow:
    """Tests for the saturation-regime classifier."""

    def test_awgn_absorbing_barrier(self) -> None:
        """AWGN OLLA over_report exhibits the absorbing-barrier regime.

        Pinned values from the post-Sprint-9.8 v1 archive: BLER climbs
        through 0.870 at 15 dB to 1.000 at 18 dB, then pins at 1.000
        across [18, 30] dB. The classifier should label the window
        ``[18, 30]`` as ``absorbing_barrier``.
        """
        blers = [
            0.033,
            0.211,
            0.383,
            0.554,
            0.717,
            0.870,
            0.929,
            0.984,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
        ]
        knee = compute_saturation_knee_window(list(_STRENGTH_GRID_30DB), blers)
        assert knee.label == "absorbing_barrier"
        assert knee.lower == 18.0
        assert knee.upper == 30.0
        assert knee.max_bler_at_lower == pytest.approx(1.000)
        assert knee.post_knee_bler == pytest.approx(1.000)

    def test_tdl_c_phase_transition(self) -> None:
        """TDL-C exhibits the phase-transition regime at [15, 16] dB.

        Pinned values: BLER climbs to 0.894 at 15 dB and drops abruptly
        to 0.149 at 16 dB. The stochastic per-slot SNR variation
        gives the NACK-driven offset enough headroom to recover one
        grid step beyond the peak.
        """
        blers = [
            0.094,
            0.267,
            0.437,
            0.603,
            0.753,
            0.894,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
        ]
        knee = compute_saturation_knee_window(list(_STRENGTH_GRID_30DB), blers)
        assert knee.label == "phase_transition"
        assert knee.lower == 15.0
        assert knee.upper == 16.0
        assert knee.max_bler_at_lower == pytest.approx(0.894)
        assert knee.post_knee_bler == pytest.approx(0.149)

    def test_tdl_d_phase_transition(self) -> None:
        """TDL-D exhibits the phase-transition regime at [15, 16] dB.

        Lower post-knee BLER than TDL-C (0.081 vs 0.149) because
        TDL-D's higher mean SNR gives more MCS-table-row headroom.
        """
        blers = [
            0.030,
            0.191,
            0.364,
            0.536,
            0.706,
            0.873,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
        ]
        knee = compute_saturation_knee_window(list(_STRENGTH_GRID_30DB), blers)
        assert knee.label == "phase_transition"
        assert knee.lower == 15.0
        assert knee.upper == 16.0
        assert knee.max_bler_at_lower == pytest.approx(0.873)
        assert knee.post_knee_bler == pytest.approx(0.081)

    def test_benign_curve_no_knee(self) -> None:
        """Monotonic low-BLER curve produces no_knee_detected."""
        strengths = [0.0, 3.0, 6.0, 9.0, 12.0]
        blers = [0.01, 0.05, 0.10, 0.20, 0.30]
        knee = compute_saturation_knee_window(strengths, blers)
        assert knee.label == "no_knee_detected"
        # The lower/upper bounds are nan for no_knee_detected; pinning
        # the label is the contract the discussion-metrics log carries.

    def test_empty_input_no_knee(self) -> None:
        """Empty strength grid returns no_knee_detected."""
        knee = compute_saturation_knee_window([], [])
        assert knee.label == "no_knee_detected"

    def test_peak_at_end_no_post_peak_evidence(self) -> None:
        """Peak at the last grid point cannot be classified."""
        knee = compute_saturation_knee_window(
            [0.0, 3.0, 6.0],
            [0.1, 0.5, 1.0],
        )
        assert knee.label == "no_knee_detected"

    def test_length_mismatch_raises(self) -> None:
        """Unequal length strengths and blers raises ValueError."""
        with pytest.raises(ValueError, match="equal length"):
            compute_saturation_knee_window([0.0, 1.0], [0.5])

    def test_not_sorted_raises(self) -> None:
        """Unsorted strengths raises ValueError.

        The detector contract is that the caller provides a
        strength-sorted curve; we refuse to sort silently because
        the resulting knee classification would not match the
        caller's expected indexing into the original arrays.
        """
        with pytest.raises(ValueError, match="sorted ascending"):
            compute_saturation_knee_window([0.0, 2.0, 1.0], [0.1, 0.2, 0.3])

    def test_ci_lists_length_mismatch_raises(self) -> None:
        """Unequal length CI lists raise ValueError when supplied."""
        with pytest.raises(ValueError, match="bler_ci_lower"):
            compute_saturation_knee_window(
                [0.0, 1.0],
                [0.1, 0.5],
                bler_ci_lower=[0.05],
            )

    def test_ci_lists_optional(self) -> None:
        """CI lists are accepted but not required."""
        knee = compute_saturation_knee_window(
            list(_STRENGTH_GRID_30DB),
            [1.0] * len(_STRENGTH_GRID_30DB),
        )
        # All BLERs are at 1.0; peak is at the first index, post-peak
        # is also 1.0, so absorbing_barrier should fire.
        assert knee.label == "absorbing_barrier"

    def test_custom_thresholds(self) -> None:
        """The threshold knobs let a caller adjust the boundaries.

        A caller tuning for a tighter ``absorbing_barrier`` rule (say
        ``>= 0.99``) gets the more conservative classification: the
        AWGN curve's BLER at 17 dB is 0.984, which is between the
        default 0.95 and the tighter 0.99.
        """
        blers = [
            0.033,
            0.211,
            0.383,
            0.554,
            0.717,
            0.870,
            0.929,
            0.984,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
        ]
        # Default rule -- absorbing_barrier at [18, 30].
        knee_default = compute_saturation_knee_window(list(_STRENGTH_GRID_30DB), blers)
        assert knee_default.label == "absorbing_barrier"
        assert knee_default.lower == 18.0
        # Tighter rule (0.99) -- still absorbing_barrier at [18, 30]
        # because 1.000 >= 0.99. The tightening does not displace the
        # AWGN classification.
        knee_tight = compute_saturation_knee_window(
            list(_STRENGTH_GRID_30DB),
            blers,
            absorbing_threshold=0.99,
        )
        assert knee_tight.label == "absorbing_barrier"
        assert knee_tight.lower == 18.0


# ---------------------------------------------------------------------------
# build_fig_2_signature_points
# ---------------------------------------------------------------------------


def _write_synth_per_attack_cube(tmp_path: Path) -> Path:
    """Emit a minimal per_attack_metrics cube for testing.

    Three channels x three baselines x five (over_report, strength)
    cells = 45 cells across nine files. The BLER trajectory per
    channel matches the v1 archive shape Phase B annotates against:

    * ``awgn``: monotonic climb to 1.0 at 18 dB, absorbing_barrier
      regime.
    * ``tdl_c``: peak 0.894 at 15 dB then drop to 0.149 at 16 dB,
      phase_transition regime.
    * ``tdl_d``: peak 0.873 at 15 dB then drop to 0.081 at 16 dB,
      phase_transition regime.

    Vanilla SALAD and SALAD-with-CQI carry flat curves (the
    harq_path_invariant attestation reference) so the figure builder's
    n_curves count is 9 (3 channels x 3 baselines) and the OLLA-only
    knee detection is well-defined.
    """
    pa_dir = tmp_path / "per_attack_metrics"
    pa_dir.mkdir(parents=True, exist_ok=True)
    strengths = list(_STRENGTH_GRID_30DB)
    bler_per_channel = {
        "awgn": [
            0.033,
            0.211,
            0.383,
            0.554,
            0.717,
            0.870,
            0.929,
            0.984,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
            1.000,
        ],
        "tdl_c": [
            0.094,
            0.267,
            0.437,
            0.603,
            0.753,
            0.894,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
            0.149,
        ],
        "tdl_d": [
            0.030,
            0.191,
            0.364,
            0.536,
            0.706,
            0.873,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
            0.081,
        ],
    }

    files: list[dict[str, Any]] = []
    for channel in bler_per_channel:
        for baseline in DEFAULT_BASELINES:
            cells = []
            for i, strength in enumerate(strengths):
                # The conditional is intentionally an if/else rather
                # than a ternary so the SALAD-family rationale comment
                # stays attached to the branch it explains.
                if baseline == "olla":  # noqa: SIM108
                    mean = bler_per_channel[channel][i]
                else:
                    # Flat reference: SALAD-family curves do not
                    # exhibit the cliff (the post-Sprint-9.7 narrower
                    # compensation envelope leaves only AWGN
                    # oscillatory cells outside this reference; this
                    # synthetic fixture is for the cliff curve only).
                    mean = 0.05
                ci_half = 0.01
                cells.append(
                    {
                        "attack": "over_report",
                        "channel": channel,
                        "baseline": baseline,
                        "strength_field": "strength_db",
                        "strength_value": strength,
                        "bler_mean": mean,
                        "bler_ci_lower": max(0.0, mean - ci_half),
                        "bler_ci_upper": min(1.0, mean + ci_half),
                        "outage_prob": mean,
                        "n_seeds": 5,
                    }
                )
            payload = {
                "schema_version": "p4s2.v1",
                "channel": channel,
                "attack_family": "cqi_sinr_bias",
                "baseline": baseline,
                "cells": cells,
            }
            fname = f"per_attack_metrics__ch_{channel}__fam_cqi_sinr_bias__bl_{baseline}.json"
            (pa_dir / fname).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            files.append({"filename": fname, "sha256": sha256_of_file(pa_dir / fname)})
    files.sort(key=lambda r: r["filename"])
    index_payload = {
        "schema_version": "p4s2.v1",
        "files": files,
        "n_files": len(files),
    }
    (pa_dir / "index.json").write_text(json.dumps(index_payload, sort_keys=True), encoding="utf-8")
    return tmp_path


class TestBuildFig2SignaturePoints:
    """Tests for the per-channel signature-point extractor."""

    def test_returns_nested_dict_keyed_by_channel_then_baseline(self, tmp_path: Path) -> None:
        rq1 = _write_synth_per_attack_cube(tmp_path)
        per_attack = load_per_attack_metrics_dir(rq1 / "per_attack_metrics")
        bundle = build_fig_2_signature_points(per_attack)
        assert set(bundle.keys()) == set(DEFAULT_TIER_B_CHANNELS)
        for channel in DEFAULT_TIER_B_CHANNELS:
            assert set(bundle[channel].keys()) == set(DEFAULT_BASELINES)

    def test_olla_curve_carries_full_strength_grid(self, tmp_path: Path) -> None:
        rq1 = _write_synth_per_attack_cube(tmp_path)
        per_attack = load_per_attack_metrics_dir(rq1 / "per_attack_metrics")
        bundle = build_fig_2_signature_points(per_attack)
        olla_awgn = bundle["awgn"]["olla"]
        assert len(olla_awgn) == len(_STRENGTH_GRID_30DB)
        # Curves are sorted ascending by strength.
        strengths_seen = [p.strength_value for p in olla_awgn]
        assert strengths_seen == sorted(strengths_seen)

    def test_olla_curve_matches_input_bler(self, tmp_path: Path) -> None:
        rq1 = _write_synth_per_attack_cube(tmp_path)
        per_attack = load_per_attack_metrics_dir(rq1 / "per_attack_metrics")
        bundle = build_fig_2_signature_points(per_attack)
        # AWGN OLLA over_report 18 dB cell -- BLER pinned at 1.0.
        olla_awgn = bundle["awgn"]["olla"]
        cell = next(p for p in olla_awgn if p.strength_value == 18.0)
        assert cell.metric_mean == pytest.approx(1.0)
        assert cell.attack == "over_report"
        assert cell.baseline == "olla"

    def test_missing_channel_yields_empty_inner_lists(self, tmp_path: Path) -> None:
        """Channels with no cube data map to empty lists per baseline.

        Required so the figure builder's cube-shape ``n_curves``
        accumulator (3 channels x 3 baselines = 9) is invariant to
        data density.
        """
        rq1 = _write_synth_per_attack_cube(tmp_path)
        per_attack = load_per_attack_metrics_dir(rq1 / "per_attack_metrics")
        bundle = build_fig_2_signature_points(
            per_attack,
            channels=("awgn", "tdl_c", "tdl_d", "channel_that_does_not_exist"),
        )
        assert bundle["channel_that_does_not_exist"] == {b: [] for b in DEFAULT_BASELINES}


# ---------------------------------------------------------------------------
# make_fig_2 / make_fig_2_supplementary / make_fig_3d_v95
# ---------------------------------------------------------------------------


def _write_synth_rue_table(tmp_path: Path) -> Path:
    """Emit a minimal rue_table.json that the RUE-grid renderers accept.

    Two per_cell records per (channel, attack, baseline) so the
    figure builder has something to plot; the values are arbitrary
    because the unit tests only check structural invariants
    (renders, n_curves count, bit-stable SVG across re-runs), not
    plot accuracy.
    """
    payload = {
        "schema_version": "p4s3.v1",
        "per_cell": [
            {
                "channel": "awgn",
                "attack": "over_report",
                "baseline": "olla",
                "strength_field": "strength_db",
                "strength_value": 6.0,
                "rue_sched_mean": 0.40,
                "rue_sched_ci_lower": 0.38,
                "rue_sched_ci_upper": 0.42,
                "rue_good_mean": 0.30,
                "rue_good_ci_lower": 0.28,
                "rue_good_ci_upper": 0.32,
                "rue_waste_mean": 0.10,
                "rue_waste_ci_lower": 0.08,
                "rue_waste_ci_upper": 0.12,
                "delta_rue_good_mean": 0.05,
                "delta_rue_good_ci_lower": 0.04,
                "delta_rue_good_ci_upper": 0.06,
                "n_seeds": 5,
            },
            {
                "channel": "awgn",
                "attack": "over_report",
                "baseline": "olla",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "rue_sched_mean": 0.42,
                "rue_sched_ci_lower": 0.40,
                "rue_sched_ci_upper": 0.44,
                "rue_good_mean": 0.20,
                "rue_good_ci_lower": 0.18,
                "rue_good_ci_upper": 0.22,
                "rue_waste_mean": 0.22,
                "rue_waste_ci_lower": 0.20,
                "rue_waste_ci_upper": 0.24,
                "delta_rue_good_mean": 0.15,
                "delta_rue_good_ci_lower": 0.13,
                "delta_rue_good_ci_upper": 0.17,
                "n_seeds": 5,
            },
        ],
        "directional": [],
    }
    rue_path = tmp_path / "rue_table.json"
    rue_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return rue_path


class TestMakeFig2:
    """Tests for the Phase B Fig. 2 renderer."""

    def test_emits_three_format_trio(self, tmp_path: Path) -> None:
        rq1 = _write_synth_per_attack_cube(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_2(
            input_dir=rq1,
            output_dir=out_dir,
            formats=("svg", "pdf", "png"),
        )
        for fmt in ("svg", "pdf", "png"):
            path = out_dir / f"{FIG_2_FILENAME_STEM}.{fmt}"
            assert path.is_file(), f"missing {path.name}"
            assert path.stat().st_size > 0
            assert fmt in result["paths"]
            assert fmt in result["sha256"]

    def test_n_curves_invariant_to_data_density(self, tmp_path: Path) -> None:
        """``n_curves`` counts cube-shape attempts, not non-empty curves.

        With three channels x three baselines, Fig. 2 attempts to
        draw nine curves regardless of how many actually carry data.
        Pinning this ensures the bit-equality test's n_curves anchor
        is invariant to whether a synthetic fixture happens to elide
        a cell.
        """
        rq1 = _write_synth_per_attack_cube(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_2(input_dir=rq1, output_dir=out_dir)
        assert result["n_curves"] == len(DEFAULT_TIER_B_CHANNELS) * len(DEFAULT_BASELINES)

    def test_knees_returned_per_channel(self, tmp_path: Path) -> None:
        """Each Tier-B channel gets a KneeWindow record in the return."""
        rq1 = _write_synth_per_attack_cube(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_2(input_dir=rq1, output_dir=out_dir)
        knees = result["knees"]
        assert set(knees.keys()) == set(DEFAULT_TIER_B_CHANNELS)
        for ch, k in knees.items():
            assert isinstance(k, KneeWindow), f"{ch} knee is not a KneeWindow"

    def test_knee_classification_matches_v1_archive(self, tmp_path: Path) -> None:
        """The synthetic fixture reproduces the v1 archive's per-channel regimes.

        The fixture is designed to match the v1 archive's BLER curve
        shape (constructed in :func:`_write_synth_per_attack_cube`).
        If the knee detector or the curve-extraction path regresses,
        this test will fire even before the integration test pipeline
        runs against the real archive.
        """
        rq1 = _write_synth_per_attack_cube(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_2(input_dir=rq1, output_dir=out_dir)
        knees = result["knees"]
        assert knees["awgn"].label == "absorbing_barrier"
        assert knees["awgn"].lower == 18.0
        assert knees["awgn"].upper == 30.0
        assert knees["tdl_c"].label == "phase_transition"
        assert knees["tdl_c"].lower == 15.0
        assert knees["tdl_c"].upper == 16.0
        assert knees["tdl_d"].label == "phase_transition"
        assert knees["tdl_d"].lower == 15.0
        assert knees["tdl_d"].upper == 16.0

    def test_svg_bit_stable_across_runs(self, tmp_path: Path) -> None:
        rq1 = _write_synth_per_attack_cube(tmp_path)
        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        r1 = make_fig_2(input_dir=rq1, output_dir=out1, formats=("svg",))
        r2 = make_fig_2(input_dir=rq1, output_dir=out2, formats=("svg",))
        assert r1["sha256"]["svg"] == r2["sha256"]["svg"]


class TestMakeFig2Supplementary:
    """Tests for the Phase B Fig. 2 supplementary RUE 2x2 grid."""

    def test_emits_three_format_trio(self, tmp_path: Path) -> None:
        _write_synth_rue_table(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_2_supplementary(
            input_dir=tmp_path,
            output_dir=out_dir,
            formats=("svg", "pdf", "png"),
        )
        for fmt in ("svg", "pdf", "png"):
            path = out_dir / f"{FIG_2_SUPPLEMENTARY_FILENAME_STEM}.{fmt}"
            assert path.is_file(), f"missing {path.name}"
            assert path.stat().st_size > 0
            assert fmt in result["paths"]

    def test_writes_to_top_level_not_v95_subdir(self, tmp_path: Path) -> None:
        """The supplementary lives next to fig_1 / fig_2, not under v95/.

        Sprint 10 Phase B uses ``v95/`` only for the archive form
        :func:`make_fig_3d_v95`; the supplementary is a top-level
        emit so the paper-figure-set layout is uniform.
        """
        _write_synth_rue_table(tmp_path)
        out_dir = tmp_path / "out"
        make_fig_2_supplementary(input_dir=tmp_path, output_dir=out_dir, formats=("svg",))
        assert (out_dir / f"{FIG_2_SUPPLEMENTARY_FILENAME_STEM}.svg").is_file()
        assert not (out_dir / "v95" / f"{FIG_2_SUPPLEMENTARY_FILENAME_STEM}.svg").exists()

    def test_svg_bit_stable_across_runs(self, tmp_path: Path) -> None:
        _write_synth_rue_table(tmp_path)
        r1 = make_fig_2_supplementary(
            input_dir=tmp_path, output_dir=tmp_path / "o1", formats=("svg",)
        )
        r2 = make_fig_2_supplementary(
            input_dir=tmp_path, output_dir=tmp_path / "o2", formats=("svg",)
        )
        assert r1["sha256"]["svg"] == r2["sha256"]["svg"]


class TestMakeFig3dV95:
    """Tests for the Phase B Fig. 3(d) v95 archive."""

    def test_writes_to_v95_subdir(self, tmp_path: Path) -> None:
        """The v95 archive lives under ``output_dir/v95/``.

        Mirrors the :func:`make_fig_3a_v95` convention Sprint 10
        Phase A established so a downstream consumer can resolve the
        archive path uniformly as ``output_dir / 'v95' / filename``.
        """
        _write_synth_rue_table(tmp_path)
        out_dir = tmp_path / "out"
        result = make_fig_3d_v95(input_dir=tmp_path, output_dir=out_dir, formats=("svg",))
        expected = out_dir / "v95" / f"{FIG_3D_FILENAME_STEM}.svg"
        assert expected.is_file()
        assert result["paths"]["svg"] == expected

    def test_byte_equal_to_pre_phase_b_make_fig_3d(self, tmp_path: Path) -> None:
        """The v95 archive reproduces the pre-Sprint-10 Fig. 3(d) byte stream.

        Sprint 10 Phase B preserves :func:`make_fig_3d` as a thin
        alias over the shared renderer; both functions emit the same
        SVG content (the suptitle ``"Fig. 3(d) -- RUE family across
        attack and defense"`` is identical) and differ only in the
        output path. This contract is what keeps the v95
        bit-equality regression test passing.
        """
        from attacks.impact.figures import make_fig_3d

        _write_synth_rue_table(tmp_path)
        r3d = make_fig_3d(input_dir=tmp_path, output_dir=tmp_path / "top", formats=("svg",))
        r_v95 = make_fig_3d_v95(input_dir=tmp_path, output_dir=tmp_path / "arch", formats=("svg",))
        assert r3d["sha256"]["svg"] == r_v95["sha256"]["svg"]
