"""Unit tests for the Sprint 5.1 verifier feature front end.

Covers:

* :mod:`verifier.gnb_evidence` -- oracle-evidence extraction, the
  ``evidence_source`` / ``oracle_mediated`` provenance tags, per-layer
  SINR string parsing, and fail-loud on missing columns.
* :mod:`verifier.features`     -- ``build_verifier_features`` shape /
  label contract, causality (no future leakage), stream partition
  completeness, RUE-feature graceful degradation, and the directional
  attack signatures the manuscript Sec. V names (over-report drives the
  reported-vs-inferred SINR residual positive; HARQ tampering drives the
  ACK/NACK surprise up).

Why no torch / sionna requirement
---------------------------------
The feature front end is pure numpy. These tests build column mappings
by hand (mirroring the schema-1.4 / vignette-preview shapes) so they run
on a plain host without the heavy Sionna / SALAD / torch stack and
without the LFS archive.
"""

from __future__ import annotations

import numpy as np
import pytest

from verifier import (
    FEATURE_NAMES,
    FEATURE_STREAMS,
    RUE_FEATURE_NAMES,
    FeatureExtractionError,
    build_verifier_features,
    gnb_evidence_features,
)
from verifier.features import DEFAULT_WINDOW
from verifier.gnb_evidence import (
    EVIDENCE_SOURCE,
    GNB_EVIDENCE_KEYS,
    GnbEvidenceError,
    parse_per_layer_sinr,
)

# ---------------------------------------------------------------------------
# Synthetic-record helpers
# ---------------------------------------------------------------------------

# The verifier-preview column set (schema 1.4 attacked-leg columns the
# vignette JSON carries). These are the always-on feature inputs.
_PREVIEW_COLUMNS = (
    "sinr_true_db",
    "sinr_reconstructed_db_attacked",
    "cqi_attacked",
    "ri_attacked",
    "pmi_attacked",
    "scheduled_rank",
    "n_useful_layers",
    "precoder_mismatch_db",
    "per_layer_sinr_db_str",
    "harq_feedback",
    "bler_predicted",
    "olla_offset_db",
    "salad_sinr_estimate_db",
)

# The resource-accounting columns metrics.rue needs (absent from the
# vignette preview; present in the full HDF5 record).
_RUE_COLUMNS = (
    "is_dl_slot",
    "num_prb",
    "num_data_symbols",
    "code_rate",
    "decoded",
    "urllc_packet_present",
    "urllc_deadline_met",
)


def _honest_record(n: int = 40, *, seed: int = 0, include_rue: bool = False) -> dict:
    """A benign (null-leg) per-slot record.

    Honest SINR is a smooth ramp; the reported SINR equals the true SINR
    (no attack); CQI/RI/PMI are stable; HARQ mostly ACKs; controllers
    sit near their nominal state. This is the reference the directional
    attack tests perturb.
    """
    rng = np.random.default_rng(seed)
    sinr_true = 8.0 + 0.05 * np.arange(n) + rng.normal(0.0, 0.2, n)
    rec: dict = {
        "sinr_true_db": sinr_true.astype(np.float64),
        "sinr_reconstructed_db_attacked": sinr_true.astype(np.float64),
        "cqi_attacked": np.full(n, 9, dtype=np.int64),
        "ri_attacked": np.ones(n, dtype=np.int64),
        "pmi_attacked": np.zeros(n, dtype=np.int64),
        "scheduled_rank": np.ones(n, dtype=np.int64),
        "n_useful_layers": np.ones(n, dtype=np.int64),
        "precoder_mismatch_db": np.zeros(n, dtype=np.float64),
        "per_layer_sinr_db_str": np.array(["0.0"] * n, dtype=object),
        "harq_feedback": np.ones(n, dtype=np.int64),  # ACK
        "bler_predicted": np.full(n, 0.08, dtype=np.float64),
        "olla_offset_db": np.zeros(n, dtype=np.float64),
        "salad_sinr_estimate_db": sinr_true.astype(np.float64),
        "is_attacked": np.zeros(n, dtype=np.int64),
        "attack_label_id": np.zeros(n, dtype=np.int64),
    }
    if include_rue:
        rec.update(
            {
                "is_dl_slot": np.ones(n, dtype=bool),
                "num_prb": np.full(n, 273, dtype=np.int64),
                "num_data_symbols": np.full(n, 11, dtype=np.int64),
                "code_rate": np.full(n, 0.92578, dtype=np.float64),
                "decoded": np.ones(n, dtype=bool),
                "urllc_packet_present": np.zeros(n, dtype=bool),
                "urllc_deadline_met": np.zeros(n, dtype=bool),
            }
        )
    return rec


def _preview_record(n: int = 40, *, seed: int = 0) -> dict:
    """A record restricted to the vignette-preview columns (no RUE cols)."""
    full = _honest_record(n, seed=seed, include_rue=False)
    return {k: full[k] for k in (*_PREVIEW_COLUMNS, "is_attacked", "attack_label_id")}


# ---------------------------------------------------------------------------
# gnb_evidence
# ---------------------------------------------------------------------------


def test_parse_per_layer_sinr_variants() -> None:
    assert parse_per_layer_sinr("0.0").tolist() == [0.0]
    np.testing.assert_allclose(parse_per_layer_sinr("12.5,9.25,3.0"), [12.5, 9.25, 3.0])
    np.testing.assert_allclose(parse_per_layer_sinr(b"7.0,1.0"), [7.0, 1.0])
    # Empty / whitespace maps to a single 0.0 so mean/min stay defined.
    assert parse_per_layer_sinr("").tolist() == [0.0]
    assert parse_per_layer_sinr("   ").tolist() == [0.0]


def test_gnb_evidence_provenance_and_keys() -> None:
    rec = _preview_record(12)
    ev = gnb_evidence_features(rec)
    assert ev["evidence_source"] == EVIDENCE_SOURCE
    assert ev["oracle_mediated"] is True
    for key in GNB_EVIDENCE_KEYS:
        assert key in ev
        assert np.asarray(ev[key]).shape[0] == 12
    # Oracle stand-in: gNB-inferred SINR is exactly sinr_true_db in v1.
    np.testing.assert_allclose(ev["gnb_inferred_sinr_db"], rec["sinr_true_db"])


def test_gnb_evidence_per_layer_stats() -> None:
    rec = _preview_record(3)
    rec["per_layer_sinr_db_str"] = np.array(["10.0,4.0", "6.0", "8.0,8.0,2.0"], dtype=object)
    ev = gnb_evidence_features(rec)
    np.testing.assert_allclose(ev["per_layer_sinr_mean_db"], [7.0, 6.0, 6.0])
    np.testing.assert_allclose(ev["per_layer_sinr_min_db"], [4.0, 6.0, 2.0])


def test_gnb_evidence_missing_column_raises() -> None:
    rec = _preview_record(5)
    del rec["scheduled_rank"]
    with pytest.raises(GnbEvidenceError, match="scheduled_rank"):
        gnb_evidence_features(rec)


# ---------------------------------------------------------------------------
# build_verifier_features -- structure / contract
# ---------------------------------------------------------------------------


def test_feature_matrix_shape_and_names() -> None:
    rec = _honest_record(40, include_rue=True)
    fv = build_verifier_features(rec)
    assert fv.names == FEATURE_NAMES
    assert fv.matrix.shape == (40, len(FEATURE_NAMES))
    assert fv.matrix.dtype == np.float64
    assert fv.labels.shape == (40,)
    assert fv.attack_label_id.shape == (40,)
    assert np.isfinite(fv.matrix).all()


def test_feature_streams_partition_is_exact() -> None:
    # The five streams must cover FEATURE_NAMES exactly, with no overlap.
    covered: list[str] = []
    for names in FEATURE_STREAMS.values():
        covered.extend(names)
    assert sorted(covered) == sorted(FEATURE_NAMES)
    assert len(covered) == len(set(covered)), "streams overlap"


def test_stream_matrix_roundtrips_columns() -> None:
    rec = _honest_record(20, include_rue=True)
    fv = build_verifier_features(rec)
    for stream, names in FEATURE_STREAMS.items():
        sub = fv.stream_matrix(stream)
        assert sub.shape == (20, len(names))
        for j, name in enumerate(names):
            np.testing.assert_array_equal(sub[:, j], fv.column(name))


def test_oracle_mediated_flag_and_provenance() -> None:
    rec = _honest_record(15, include_rue=True)
    fv = build_verifier_features(rec)
    assert fv.oracle_mediated is True
    prov = fv.provenance()
    # Provenance is JSON-clean (only str/int/bool/list/dict).
    import json

    json.dumps(prov, sort_keys=True)
    assert prov["oracle_mediated"] is True
    assert set(prov["oracle_mediated_streams"]) == {"channel_ref", "four_stage_spatial"}
    assert prov["n_features"] == len(FEATURE_NAMES)


def test_window_must_be_positive() -> None:
    rec = _honest_record(5)
    with pytest.raises(FeatureExtractionError, match="window"):
        build_verifier_features(rec, window=0)


def test_missing_required_column_raises() -> None:
    rec = _preview_record(10)
    del rec["olla_offset_db"]
    with pytest.raises(FeatureExtractionError, match="olla_offset_db"):
        build_verifier_features(rec)


def test_empty_record() -> None:
    rec = _honest_record(0, include_rue=True)
    fv = build_verifier_features(rec)
    assert fv.matrix.shape == (0, len(FEATURE_NAMES))
    assert fv.n_slots == 0


# ---------------------------------------------------------------------------
# Graceful degradation (vignette preview lacks RUE columns)
# ---------------------------------------------------------------------------


def test_preview_record_degrades_rue_features() -> None:
    rec = _preview_record(30)
    fv = build_verifier_features(rec)
    # RUE features present in the matrix but flagged degraded + all-zero.
    for name in RUE_FEATURE_NAMES:
        assert name in fv.degraded_features
        np.testing.assert_array_equal(fv.column(name), np.zeros(30))
    # Non-RUE features are still populated (matrix is finite everywhere).
    assert np.isfinite(fv.matrix).all()


def test_full_record_computes_real_rue_growth() -> None:
    rec = _honest_record(30, include_rue=True)
    fv = build_verifier_features(rec)
    for name in RUE_FEATURE_NAMES:
        assert name not in fv.degraded_features
    # On an all-decoded honest leg RUE_sched == RUE_good, so waste ~ 0.
    np.testing.assert_allclose(fv.column("rue_waste_causal"), 0.0, atol=1e-9)


def test_missing_labels_are_flagged() -> None:
    rec = _preview_record(8)
    del rec["is_attacked"]
    del rec["attack_label_id"]
    fv = build_verifier_features(rec)
    assert "labels_is_attacked" in fv.degraded_features
    assert "attack_label_id" in fv.degraded_features
    np.testing.assert_array_equal(fv.labels, np.zeros(8, dtype=np.int64))


# ---------------------------------------------------------------------------
# Causality -- no future leakage
# ---------------------------------------------------------------------------


def test_causality_prefix_invariance() -> None:
    """Truncating the trace to its first k slots must leave the first k
    feature rows byte-identical. A feature that peeked at a future slot
    would change when the tail is removed."""
    rec = _honest_record(40, seed=3, include_rue=True)
    # Introduce non-trivial temporal structure so the check has teeth.
    rec["cqi_attacked"] = (9 + (np.arange(40) % 3)).astype(np.int64)
    rec["olla_offset_db"] = np.cumsum(np.full(40, 0.1)).astype(np.float64)
    rec["harq_feedback"] = np.where(np.arange(40) % 4 == 0, 0, 1).astype(np.int64)

    full = build_verifier_features(rec, window=DEFAULT_WINDOW)
    k = 17
    truncated_rec = {key: np.asarray(val)[:k] for key, val in rec.items()}
    trunc = build_verifier_features(truncated_rec, window=DEFAULT_WINDOW)
    np.testing.assert_allclose(full.matrix[:k], trunc.matrix, rtol=0, atol=0)


def test_first_diff_slot_zero_is_zero() -> None:
    rec = _honest_record(10, include_rue=True)
    rec["olla_offset_db"] = np.linspace(0.0, 5.0, 10)
    fv = build_verifier_features(rec)
    assert fv.column("olla_offset_drift")[0] == 0.0


# ---------------------------------------------------------------------------
# Directional attack signatures (manuscript Sec. V mechanisms)
# ---------------------------------------------------------------------------


def test_over_report_drives_sinr_residual_positive() -> None:
    """A constant over-report inflates the reported SINR above the gNB
    oracle, so the reported-vs-inferred residual is strongly positive --
    the OLLA constant-bias signature."""
    honest = _honest_record(40, seed=1, include_rue=True)
    attacked = _honest_record(40, seed=1, include_rue=True)
    attacked["sinr_reconstructed_db_attacked"] = attacked["sinr_reconstructed_db_attacked"] + 9.0
    attacked["is_attacked"] = np.ones(40, dtype=np.int64)
    attacked["attack_label_id"] = np.ones(40, dtype=np.int64)  # over_report

    fv_h = build_verifier_features(honest)
    fv_a = build_verifier_features(attacked)
    res_h = fv_h.column("reported_vs_inferred_sinr_residual_db").mean()
    res_a = fv_a.column("reported_vs_inferred_sinr_residual_db").mean()
    assert res_h == pytest.approx(0.0, abs=1e-9)
    assert res_a == pytest.approx(9.0, abs=1e-9)
    assert res_a > res_h + 5.0


def test_harq_tamper_drives_acknack_surprise() -> None:
    """Flipping ACKs to NACKs while the true BLER is low pushes the
    ACK/NACK surprise up -- vanilla SALAD's displaced threat surface."""
    honest = _preview_record(40, seed=2)
    tampered = _preview_record(40, seed=2)
    # Honest: all ACK, low predicted BLER -> surprise ~ 0.
    # Tampered: half the ACKs flipped to NACK -> observed >> predicted.
    flip = np.arange(40) % 2 == 0
    tampered["harq_feedback"] = np.where(flip, 0, 1).astype(np.int64)

    fv_h = build_verifier_features(honest)
    fv_t = build_verifier_features(tampered)
    surprise_h = np.abs(fv_h.column("acknack_surprise")).mean()
    surprise_t = np.abs(fv_t.column("acknack_surprise")).mean()
    assert surprise_t > surprise_h + 0.2


def test_pmi_randomize_drives_pmi_jump() -> None:
    """A thrashing reported PMI raises the temporal-jump feature; a
    stable PMI leaves it at 0."""
    stable = _preview_record(30, seed=5)
    thrash = _preview_record(30, seed=5)
    rng = np.random.default_rng(9)
    thrash["pmi_attacked"] = rng.integers(0, 8, size=30).astype(np.int64)

    fv_s = build_verifier_features(stable)
    fv_t = build_verifier_features(thrash)
    assert fv_s.column("pmi_temporal_jump").sum() == 0.0
    assert fv_t.column("pmi_temporal_jump").sum() > 0.0


def test_ri_inflate_drives_overclaim_gap() -> None:
    """Reporting rank 3 on a rank-1 channel opens the RI plausibility
    gap (ri_attacked - n_useful_layers) and the scheduled-overclaim gap
    (scheduled_rank - n_useful_layers)."""
    rec = _preview_record(20, seed=7)
    rec["ri_attacked"] = np.full(20, 3, dtype=np.int64)
    rec["scheduled_rank"] = np.full(20, 3, dtype=np.int64)  # trust policy
    rec["n_useful_layers"] = np.ones(20, dtype=np.int64)  # channel supports 1
    fv = build_verifier_features(rec)
    np.testing.assert_array_equal(fv.column("ri_report_gap"), np.full(20, 2.0))
    np.testing.assert_array_equal(fv.column("ri_scheduled_overclaim"), np.full(20, 2.0))


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_same_input_same_matrix() -> None:
    rec = _honest_record(25, seed=11, include_rue=True)
    fv1 = build_verifier_features(rec)
    fv2 = build_verifier_features(rec)
    np.testing.assert_array_equal(fv1.matrix, fv2.matrix)
    np.testing.assert_array_equal(fv1.labels, fv2.labels)


# ---------------------------------------------------------------------------
# Sprint R1.4 -- HARQ/BLER history-window ablation flag (item 5b)
# ---------------------------------------------------------------------------

from verifier.features import (  # noqa: E402  (sprint-scoped import block)
    HARQ_HISTORY_REPLACED_FEATURES,
    HARQ_HISTORY_SERIES,
    HARQ_HISTORY_WINDOWS,
    feature_names_for,
    feature_streams_for,
    harq_history_feature_names,
)


def test_harq_history_flag_off_is_frozen_set() -> None:
    """Spec-named R1.4 gate: flag off is provably the frozen v1 set.

    Three layers of identity: (i) the contract helpers return the frozen
    module constants THEMSELVES (object identity, not copies), (ii) a
    default build and an explicit ``harq_history=None`` build both emit
    the frozen names/streams, and (iii) their matrices are byte-identical
    (same dtype, same bytes), so the R0.4 frozen-surface invariant holds
    through the new code path.
    """
    assert feature_names_for(None) is FEATURE_NAMES
    assert feature_streams_for(None) is FEATURE_STREAMS

    rec = _honest_record(40, seed=3, include_rue=True)
    fv_default = build_verifier_features(rec)
    fv_none = build_verifier_features(rec, harq_history=None)
    assert fv_default.names == FEATURE_NAMES
    assert fv_none.names == FEATURE_NAMES
    assert fv_default.streams == FEATURE_STREAMS
    assert fv_default.harq_history is None
    assert fv_default.matrix.dtype == fv_none.matrix.dtype
    assert fv_default.matrix.tobytes() == fv_none.matrix.tobytes()
    # The replaced summaries are all still present when the flag is off.
    for name in HARQ_HISTORY_REPLACED_FEATURES:
        assert name in fv_default.names


@pytest.mark.parametrize("history", HARQ_HISTORY_WINDOWS)
def test_harq_history_vector_shape(history: int) -> None:
    """Spec-named R1.4 gate: the x-slot history vector has the right width.

    The variant replaces 3 scalar summaries with ``3 * x`` history
    features (three series, lags ``0 .. x-1`` each), so the matrix is
    ``(N, 14 + 3x)`` and the ``harq_bler`` stream is ``2 + 3x`` wide.
    """
    n = 35
    rec = _honest_record(n, seed=5, include_rue=True)
    fv = build_verifier_features(rec, harq_history=history)
    expected_width = (len(FEATURE_NAMES) - 3) + 3 * history
    assert fv.matrix.shape == (n, expected_width)
    assert fv.names == feature_names_for(history)
    assert fv.harq_history == history
    assert len(fv.streams["harq_bler"]) == 2 + 3 * history
    assert fv.stream_matrix("harq_bler").shape == (n, 2 + 3 * history)
    # History names are present, series-major, lag-minor.
    hist_names = harq_history_feature_names(history)
    assert len(hist_names) == 3 * history
    assert fv.names[-len(hist_names) :] == hist_names
    # The three replaced summaries are gone; retained features remain.
    for name in HARQ_HISTORY_REPLACED_FEATURES:
        assert name not in fv.names
    assert "acknack_surprise" in fv.names
    assert "rue_waste_causal" in fv.names


def test_harq_history_invalid_length_raises() -> None:
    rec = _honest_record(10, include_rue=True)
    for bad in (0, 1, 7, -5, 21):
        with pytest.raises(FeatureExtractionError, match="harq_history"):
            build_verifier_features(rec, harq_history=bad)
    with pytest.raises(FeatureExtractionError, match="harq_history"):
        feature_names_for(3)
    with pytest.raises(FeatureExtractionError, match="harq_history"):
        feature_streams_for(3)


def test_harq_history_streams_partition_is_exact() -> None:
    """The variant streams stay disjoint and cover the variant names."""
    for history in HARQ_HISTORY_WINDOWS:
        names = feature_names_for(history)
        streams = feature_streams_for(history)
        assert tuple(streams.keys()) == tuple(FEATURE_STREAMS.keys())
        covered = [f for fs in streams.values() for f in fs]
        assert sorted(covered) == sorted(names)
        assert len(covered) == len(set(covered))
        # Only the harq_bler stream differs from the frozen partition.
        for stream, members in streams.items():
            if stream != "harq_bler":
                assert members == FEATURE_STREAMS[stream]


def test_harq_history_lag_semantics_are_causal() -> None:
    """History lag k at slot t equals the series at slot t - k (0-padded).

    Uses ``bler_predicted`` because the record carries it verbatim, so
    the expected lags are directly checkable against the input column.
    """
    n = 30
    history = 5
    rec = _honest_record(n, seed=9, include_rue=True)
    bler = np.linspace(0.02, 0.30, n)
    rec["bler_predicted"] = bler.astype(np.float64)
    # All-ACK HARQ keeps observed_nack = 0 exactly (no MISSING backfill).
    fv = build_verifier_features(rec, harq_history=history)
    for k in range(history):
        col = fv.column(f"harq_hist_bler_predicted_lag{k:02d}")
        expected = np.zeros(n, dtype=np.float64)
        expected[k:] = bler[: n - k]
        np.testing.assert_array_equal(col, expected)
        nack_col = fv.column(f"harq_hist_observed_nack_lag{k:02d}")
        np.testing.assert_array_equal(nack_col, np.zeros(n))


def test_harq_history_prefix_invariance() -> None:
    """No future leakage: a prefix record reproduces the prefix rows."""
    n, cut, history = 40, 22, 10
    rec_full = _honest_record(n, seed=13, include_rue=True)
    rec_prefix = {k: (v[:cut] if isinstance(v, np.ndarray) else v) for k, v in rec_full.items()}
    fv_full = build_verifier_features(rec_full, harq_history=history)
    fv_prefix = build_verifier_features(rec_prefix, harq_history=history)
    np.testing.assert_array_equal(fv_full.matrix[:cut], fv_prefix.matrix)


def test_harq_history_rue_series_degrades_without_columns() -> None:
    """Preview records (no RUE columns) zero the waste history and flag it."""
    history = 5
    rec = _preview_record(25)
    fv = build_verifier_features(rec, harq_history=history)
    assert "rue_waste_causal" in fv.degraded_features
    for k in range(history):
        name = f"harq_hist_rue_waste_lag{k:02d}"
        assert name in fv.degraded_features
        np.testing.assert_array_equal(fv.column(name), np.zeros(25))
    # The frozen-set degrade name rue_waste_growth does not exist here.
    assert "rue_waste_growth" not in fv.degraded_features
    assert np.isfinite(fv.matrix).all()


def test_harq_history_provenance_records_flag() -> None:
    import json

    rec = _honest_record(15, include_rue=True)
    fv = build_verifier_features(rec, harq_history=10)
    prov = fv.provenance()
    json.dumps(prov, sort_keys=True)
    assert prov["harq_history"] == 10
    assert prov["n_features"] == len(feature_names_for(10))
    fv_off = build_verifier_features(rec)
    assert fv_off.provenance()["harq_history"] is None


def test_harq_history_supersets_replaced_summaries() -> None:
    """For x == window, the replaced summaries are recoverable from the
    history block on slots ``t >= x - 1`` (information monotonicity).
    """
    n, window, history = 40, 10, 10
    rec = _honest_record(n, seed=17, include_rue=True)
    # Mix ACK/NACK so the surprise series is non-trivial.
    harq = np.ones(n, dtype=np.int64)
    harq[::3] = 0  # NACK code path exercised via link_adaptation constants
    from link_adaptation import NACK

    harq[::3] = NACK
    rec["harq_feedback"] = harq
    fv_off = build_verifier_features(rec, window=window)
    fv_on = build_verifier_features(rec, window=window, harq_history=history)

    obs = np.column_stack(
        [fv_on.column(f"harq_hist_observed_nack_lag{k:02d}") for k in range(history)]
    )
    pred = np.column_stack(
        [fv_on.column(f"harq_hist_bler_predicted_lag{k:02d}") for k in range(history)]
    )
    # rolling_bler_mismatch = trailing_mean(observed) - trailing_mean(pred).
    recovered = (obs - pred).mean(axis=1)
    np.testing.assert_allclose(
        recovered[history - 1 :],
        fv_off.column("rolling_bler_mismatch")[history - 1 :],
        atol=1e-12,
    )
    # acknack_surprise_causal_mean = trailing_mean(|observed - pred|).
    recovered_abs = np.abs(obs - pred).mean(axis=1)
    np.testing.assert_allclose(
        recovered_abs[history - 1 :],
        fv_off.column("acknack_surprise_causal_mean")[history - 1 :],
        atol=1e-12,
    )
    # rue_waste_growth = lag0 - lag1 of the waste series.
    recovered_growth = fv_on.column("harq_hist_rue_waste_lag00") - fv_on.column(
        "harq_hist_rue_waste_lag01"
    )
    np.testing.assert_allclose(
        recovered_growth[1:], fv_off.column("rue_waste_growth")[1:], atol=1e-12
    )


def test_harq_history_series_registry_matches_names() -> None:
    assert HARQ_HISTORY_SERIES == ("observed_nack", "bler_predicted", "rue_waste")
    names = harq_history_feature_names(5)
    for series in HARQ_HISTORY_SERIES:
        assert sum(1 for n_ in names if f"harq_hist_{series}_lag" in n_) == 5
