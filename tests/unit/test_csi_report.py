"""Phase 2 Sprint 3 -- honest CSI reporter acceptance gate.

Exercises :mod:`feedback.csi_report` and :mod:`feedback.sinr_estimator`
against the three acceptance criteria from ``DEVELOPMENT.md``:

(a) Zero noise + zero quantization error reproduces the true SINR
    exactly. Specifically: with ``sigma_meas_db == 0`` and a true
    SINR equal to a CQI threshold, the reconstructed SINR equals
    the true SINR bit-for-bit.

(b) CQI quantization is monotonic and matches 3GPP TS 38.214 Table
    5.2.2.1-2 spectral-efficiency targets. Sweep SINR from -20 to
    +30 dB, assert the CQI sequence is non-decreasing, and assert
    each CQI's spectral efficiency matches the value printed in
    the standard.

(c) Noisy reports have the configured sigma. Run a large batch of
    reports with a known sigma_meas_db, measure the empirical
    standard deviation of the noise residual, and assert it is
    within 5% of the configured value.

These tests are pure-Python (numpy only) and do **not** require
torch, Sionna, or SALAD. Sprint 3 is the only module in Phase 2
that is intentionally torch-optional, so its tests must remain
runnable on a minimal CPU sandbox.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from feedback.csi_report import (
    CQI_OUT_OF_RANGE,
    CSIReport,
    HonestCSIReport,
    HonestCSIReportConfig,
    effective_sinr_average_db,
    quantize_sinr_db_to_cqi,
)
from feedback.sinr_estimator import (
    CQI_TABLE_5_2_2_1_1,
    CQI_TABLE_5_2_2_1_3,
    CQI_TABLES,
    DEFAULT_CQI_TABLE,
    CQIEntry,
    cqi_to_sinr_db,
    cqi_to_spectral_efficiency,
    get_cqi_table,
    shannon_sinr_db_for_efficiency,
    sinr_db_thresholds_for_table,
)

# ---------------------------------------------------------------------------
# Canonical 3GPP spectral-efficiency targets for Table 5.2.2.1-2
# ---------------------------------------------------------------------------
#
# Reproduced verbatim from 3GPP TS 38.214 v18.4.0 Section 5.2.2.1.
# These are the values the test file pins down -- if the production
# table in feedback/sinr_estimator.py drifts from these, that is a
# correctness regression worth catching at the smoke-test layer.
TS38214_TABLE_5_2_2_1_2_TARGETS: tuple[tuple[int, str, int, float], ...] = (
    (0, "", 0, 0.0),
    (1, "QPSK", 78, 0.1523),
    (2, "QPSK", 193, 0.3770),
    (3, "QPSK", 449, 0.8770),
    (4, "16QAM", 378, 1.4766),
    (5, "16QAM", 490, 1.9141),
    (6, "16QAM", 616, 2.4063),
    (7, "64QAM", 466, 2.7305),
    (8, "64QAM", 567, 3.3223),
    (9, "64QAM", 666, 3.9023),
    (10, "64QAM", 772, 4.5234),
    (11, "64QAM", 873, 5.1152),
    (12, "256QAM", 711, 5.5547),
    (13, "256QAM", 797, 6.2266),
    (14, "256QAM", 885, 6.9141),
    (15, "256QAM", 948, 7.4063),
)


# ===========================================================================
# (a) Zero noise + zero quantization error -> exact reproduction
# ===========================================================================


def test_zero_noise_at_threshold_reproduces_true_sinr_exactly() -> None:
    """At sigma=0 with input pinned to a CQI threshold, sinr_reconstructed
    must equal sinr_true bit-for-bit, for every CQI in the table.

    This is the strict version of acceptance criterion (a). The "zero
    quantization error" condition is met by feeding the SINR threshold
    of CQI ``k`` to the reporter, which then quantizes back to CQI ``k``
    and reconstructs the same threshold value.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    thresholds = reporter.thresholds_db

    # Skip CQI=0: its threshold is the configured floor value, not a
    # real Shannon inverse, and the quantizer maps "below threshold(1)"
    # to CQI=0 unconditionally.
    for cqi in range(1, 16):
        threshold_db = thresholds[cqi]
        report = reporter.report(sinr_eff_db=threshold_db)
        assert report.cqi == cqi, (
            f"CQI {cqi}: threshold input {threshold_db} dB should "
            f"quantize back to CQI={cqi}, got CQI={report.cqi}."
        )
        assert report.sinr_reconstructed_db == threshold_db, (
            f"CQI {cqi}: at-threshold input dropped sinr_reconstructed_db "
            f"({report.sinr_reconstructed_db}) below sinr_true_db "
            f"({threshold_db})."
        )
        assert report.sinr_true_db == threshold_db
        assert report.sinr_measured_db == threshold_db


def test_zero_noise_reproduces_true_sinr_for_arbitrary_input_within_bucket() -> None:
    """Within a CQI bucket, sigma=0 yields sinr_measured == sinr_true,
    even though the reconstruction snaps to the bucket lower edge.

    This decouples the two lossy steps: measurement noise (zero here)
    and CQI quantization (always lossy). The trace recorder needs both
    sinr_true and sinr_measured to be honest under sigma=0 so the
    Sprint 4 paired experiments can confirm their attack injection is
    the only source of divergence.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    for sinr_true_db in (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 22.0):
        report = reporter.report(sinr_eff_db=sinr_true_db)
        assert report.sinr_measured_db == sinr_true_db, (
            f"sigma=0 should give sinr_measured_db == sinr_true_db; "
            f"got measured={report.sinr_measured_db}, true={sinr_true_db}."
        )
        assert report.sinr_true_db == sinr_true_db


def test_quantize_sinr_db_to_cqi_matches_reporter_at_thresholds() -> None:
    """The standalone quantizer and the reporter agree at every CQI threshold.

    Catches a regression where one of the two paths drifts from the
    other (e.g. the reporter caches thresholds at construction but
    the standalone helper recomputes; if the floor is configured
    differently the two paths could diverge silently).
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    for cqi in range(16):
        threshold_db = reporter.thresholds_db[cqi]
        # The standalone quantizer should agree.
        cqi_via_helper = quantize_sinr_db_to_cqi(
            threshold_db,
            cqi_table=DEFAULT_CQI_TABLE,
        )
        # CQI=0 is the floor sentinel, not a real Shannon inverse;
        # the helper still returns 0 if you feed it the floor exactly.
        assert cqi_via_helper == cqi, (
            f"At threshold {threshold_db} dB (CQI={cqi}), the standalone "
            f"helper returned CQI={cqi_via_helper}."
        )


# ===========================================================================
# (b) Quantization is monotonic and matches the standard
# ===========================================================================


def test_default_cqi_table_matches_3gpp_ts_38214_table_5_2_2_1_2() -> None:
    """The shipped Table 5.2.2.1-2 entries match the standard verbatim.

    Pins each row's (cqi, modulation, code_rate_x1024, efficiency)
    against an in-test copy of the standard so future "convenient"
    edits to the production table cannot silently desync from 3GPP.
    """
    table = get_cqi_table(DEFAULT_CQI_TABLE)
    assert len(table) == 16
    for entry, target in zip(table, TS38214_TABLE_5_2_2_1_2_TARGETS, strict=True):
        cqi_t, mod_t, rate_t, eff_t = target
        assert entry.cqi == cqi_t
        assert entry.modulation == mod_t
        assert entry.code_rate_x1024 == rate_t
        assert entry.spectral_efficiency == eff_t, (
            f"CQI {cqi_t}: production table efficiency "
            f"{entry.spectral_efficiency} disagrees with 3GPP target "
            f"{eff_t}."
        )


def test_default_cqi_table_efficiency_is_strictly_increasing_for_cqi_ge_1() -> None:
    """Spectral efficiency must strictly increase with CQI (for CQI 1..15).

    A table with a non-monotonic SE column would break the entire
    quantization scheme: the highest-CQI-with-BLER<=tau rule depends
    on the implicit "higher CQI -> higher rate" assumption.
    """
    table = get_cqi_table(DEFAULT_CQI_TABLE)
    efficiencies = [e.spectral_efficiency for e in table[1:]]
    assert all(
        efficiencies[i + 1] > efficiencies[i] for i in range(len(efficiencies) - 1)
    ), f"Spectral efficiency is not strictly increasing: {efficiencies}"


def test_quantization_is_monotonic_in_sinr() -> None:
    """Sweeping SINR from -20 to +30 dB yields a non-decreasing CQI sequence.

    The strongest version of acceptance criterion (b). Combined with
    the standard-pinning test above, this confirms the quantizer is
    correct end-to-end for the default table.
    """
    sinr_grid_db = np.linspace(-20.0, 30.0, 1001)
    cqi_seq = [quantize_sinr_db_to_cqi(float(s)) for s in sinr_grid_db]
    diffs = np.diff(cqi_seq)
    assert all(d >= 0 for d in diffs), (
        f"CQI sequence is not non-decreasing in SINR; "
        f"first negative jump at index {int(np.where(diffs < 0)[0][0])}: "
        f"SINR={sinr_grid_db[int(np.where(diffs < 0)[0][0])]} dB."
    )


def test_quantization_visits_every_cqi_in_default_table() -> None:
    """Across a wide SINR sweep, every CQI 0..15 appears at least once.

    Guards against a "stuck" quantizer that always returns the same
    CQI -- e.g. if the threshold computation underflowed to all zeros.
    """
    sinr_grid_db = np.linspace(-40.0, 40.0, 4001)
    visited = {quantize_sinr_db_to_cqi(float(s)) for s in sinr_grid_db}
    assert visited == set(range(16)), (
        f"Quantization sweep should visit every CQI 0..15; missed " f"{set(range(16)) - visited}."
    )


@pytest.mark.parametrize("cqi", list(range(1, 16)))
def test_cqi_to_sinr_inverse_round_trips_quantizer(cqi: int) -> None:
    """For each CQI k>=1, ``quantize(cqi_to_sinr_db(k)) == k`` exactly.

    The reporter's reconstruction step uses the same SINR thresholds
    as the quantizer; this test asserts that round trip is the
    identity for every usable CQI bucket.
    """
    sinr_db = cqi_to_sinr_db(cqi, cqi_table=DEFAULT_CQI_TABLE)
    cqi_back = quantize_sinr_db_to_cqi(sinr_db)
    assert cqi_back == cqi, (
        f"Round trip failed for CQI={cqi}: cqi_to_sinr_db={sinr_db} dB " f"-> quantize={cqi_back}."
    )


def test_shannon_inverse_for_zero_efficiency_returns_floor() -> None:
    """SE=0 must clamp to the configured floor rather than -inf."""
    floor = -25.0
    out = shannon_sinr_db_for_efficiency(0.0, floor_db=floor)
    assert out == floor


def test_shannon_inverse_for_known_efficiencies() -> None:
    """Spot-check the closed-form inverse against hand-computed values.

    Each (efficiency, expected_sinr_dB) pair is computed via
    SINR_dB = 10 * log10(2^eta - 1), with eta taken from CQI Table
    5.2.2.1-2.
    """
    cases = [
        (0.1523, 10.0 * math.log10(math.pow(2.0, 0.1523) - 1.0)),
        (1.4766, 10.0 * math.log10(math.pow(2.0, 1.4766) - 1.0)),
        (5.5547, 10.0 * math.log10(math.pow(2.0, 5.5547) - 1.0)),
        (7.4063, 10.0 * math.log10(math.pow(2.0, 7.4063) - 1.0)),
    ]
    for eta, expected_db in cases:
        got = shannon_sinr_db_for_efficiency(eta)
        np.testing.assert_allclose(got, expected_db, rtol=1e-12)


# ===========================================================================
# (c) Noisy reports have the configured sigma
# ===========================================================================


def test_measurement_noise_empirical_sigma_matches_configured() -> None:
    """With ``sigma_meas_db = 1.0``, the empirical std of the noise
    residual ``sinr_measured_db - sinr_true_db`` over many samples
    matches 1.0 to within 5%.

    This is acceptance criterion (c). We run 5000 samples, which is
    enough that the 95% CI for the sample std is within ~2% of the
    true value -- the 5% tolerance leaves room for the deterministic
    quantization-conditioned noise NOT to be the noise residual; the
    noise residual itself is unconditional Gaussian.
    """
    sigma_db = 1.0
    n = 5000
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=sigma_db, seed=42))
    sinr_true_db = 10.0  # somewhere in the middle of the table

    residuals = np.array(
        [
            reporter.report(sinr_eff_db=sinr_true_db).sinr_measured_db - sinr_true_db
            for _ in range(n)
        ]
    )
    empirical_sigma = float(residuals.std(ddof=1))

    np.testing.assert_allclose(
        empirical_sigma,
        sigma_db,
        rtol=0.05,
        err_msg=(
            f"Empirical noise sigma {empirical_sigma:.4f} dB differs from "
            f"configured {sigma_db} dB by more than 5%."
        ),
    )


def test_measurement_noise_is_zero_mean() -> None:
    """The mean of the noise residual must be ~0; non-zero mean would
    be a systematic bias that could be confused with adversarial
    over-/under-reporting in Phase 4.
    """
    sigma_db = 2.0
    n = 5000
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=sigma_db, seed=123))
    sinr_true_db = 8.0

    residuals = np.array(
        [
            reporter.report(sinr_eff_db=sinr_true_db).sinr_measured_db - sinr_true_db
            for _ in range(n)
        ]
    )
    empirical_mean = float(residuals.mean())

    # Three-sigma tolerance for the sample mean: sigma_meas / sqrt(n) ~ 0.028 dB.
    assert abs(empirical_mean) < 3 * sigma_db / math.sqrt(n), (
        f"Noise residual mean {empirical_mean:.4f} dB is not within 3 SE "
        f"of 0; sigma={sigma_db}, n={n}."
    )


def test_seed_makes_noise_reproducible() -> None:
    """Two reporters with the same seed produce the same noise sequence.

    This is the property the paired-experiment runner depends on:
    the honest leg and the attacked leg of a paired run will
    construct fresh reporters with identical seeds and therefore
    identical noise samples; only the attack injector should
    diverge their traces.
    """
    cfg = HonestCSIReportConfig(sigma_meas_db=0.5, seed=7)
    a = HonestCSIReport(cfg)
    b = HonestCSIReport(cfg)
    sinr_true_db = 12.0
    seq_a = [a.report(sinr_eff_db=sinr_true_db).sinr_measured_db for _ in range(20)]
    seq_b = [b.report(sinr_eff_db=sinr_true_db).sinr_measured_db for _ in range(20)]
    assert seq_a == seq_b, (
        "Two reporters with the same seed produced different noise "
        "sequences. Paired-experiment soundness is broken."
    )


def test_different_seeds_diverge() -> None:
    """Reporters with different seeds produce different noise sequences."""
    a = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.5, seed=1))
    b = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.5, seed=2))
    sinr_true_db = 12.0
    seq_a = [a.report(sinr_eff_db=sinr_true_db).sinr_measured_db for _ in range(20)]
    seq_b = [b.report(sinr_eff_db=sinr_true_db).sinr_measured_db for _ in range(20)]
    assert seq_a != seq_b


def test_zero_sigma_consumes_rng_so_paired_runs_stay_in_sync() -> None:
    """At sigma=0 the noise sample is still drawn (and scaled to 0).

    This invariant matters for paired runs that toggle ``sigma_meas_db``
    between legs: the RNG state must advance the same number of steps
    so any downstream RNG consumers (e.g. an attack op that consumes
    ``np.random``) stay in sync.
    """
    a = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=99))
    b = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=99))

    # Burn 5 reports through ``a`` only.
    for _ in range(5):
        a.report(sinr_eff_db=10.0)
    # The two RNGs should now disagree on the next sample.
    next_a = float(a._rng.standard_normal())
    next_b = float(b._rng.standard_normal())
    assert next_a != next_b, "Calling report() must advance the RNG."


# ===========================================================================
# Output schema / dataclass invariants
# ===========================================================================


def test_csi_report_is_frozen() -> None:
    """``CSIReport`` must reject mutation -- attacks construct *new*
    reports rather than mutate honest ones in place.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    rpt = reporter.report(sinr_eff_db=10.0)
    with pytest.raises((AttributeError, Exception)):
        rpt.cqi = 0  # type: ignore[misc]


def test_csi_report_round_trips_through_dataclass() -> None:
    """Construct a CSIReport directly and assert it round-trips."""
    rpt = CSIReport(
        sinr_true_db=15.0,
        sinr_measured_db=15.2,
        cqi=9,
        sinr_reconstructed_db=14.83,
        spectral_efficiency=3.9023,
        cqi_table="5.2.2.1-2",
        table_index=1,
    )
    assert rpt.cqi == 9
    assert rpt.sinr_true_db == 15.0
    assert rpt.cqi_table == "5.2.2.1-2"


def test_report_output_fields_consistent_under_honest_reporter() -> None:
    """``cqi``, ``spectral_efficiency``, and ``sinr_reconstructed_db``
    must all derive from the same internal threshold lookup.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    for sinr_true_db in (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0):
        rpt = reporter.report(sinr_eff_db=sinr_true_db)
        # Cross-checks: spectral efficiency comes from the table at rpt.cqi
        expected_se = cqi_to_spectral_efficiency(rpt.cqi, cqi_table=rpt.cqi_table)
        assert rpt.spectral_efficiency == expected_se
        # Reconstructed SINR equals the table threshold at rpt.cqi
        expected_recon = (
            cqi_to_sinr_db(rpt.cqi, cqi_table=rpt.cqi_table)
            if rpt.cqi != CQI_OUT_OF_RANGE
            else reporter.thresholds_db[0]
        )
        assert rpt.sinr_reconstructed_db == expected_recon


# ===========================================================================
# Edge cases
# ===========================================================================


def test_very_low_sinr_returns_cqi_out_of_range() -> None:
    """SINR far below the CQI=1 threshold must report CQI=0."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    rpt = reporter.report(sinr_eff_db=-50.0)
    assert rpt.cqi == CQI_OUT_OF_RANGE
    # Reconstructed SINR is the configured floor.
    assert rpt.sinr_reconstructed_db == reporter.config.cqi_zero_sinr_floor_db


def test_very_high_sinr_saturates_at_top_cqi() -> None:
    """SINR far above CQI=15 threshold must report CQI=15."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    rpt = reporter.report(sinr_eff_db=80.0)
    assert rpt.cqi == 15


def test_negative_efficiency_input_to_inverse_raises() -> None:
    """Defensive: feeding a negative spectral efficiency to the
    Shannon inverse must raise rather than silently return NaN.
    """
    with pytest.raises(ValueError):
        shannon_sinr_db_for_efficiency(-0.1)


def test_invalid_cqi_table_identifier_raises() -> None:
    """Unknown CQI table strings must raise with an actionable message."""
    with pytest.raises(KeyError, match="Available"):
        get_cqi_table("not-a-real-table")


def test_invalid_cqi_index_raises() -> None:
    """CQI outside 0..15 must raise."""
    with pytest.raises(ValueError):
        cqi_to_spectral_efficiency(-1)
    with pytest.raises(ValueError):
        cqi_to_spectral_efficiency(16)


def test_multi_element_tensor_input_raises() -> None:
    """Sprint 3 is single-UE; a multi-element tensor input must raise.

    Skipped automatically on hosts without torch.
    """
    torch = pytest.importorskip("torch")
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    multi_ue = torch.tensor([10.0, 12.0, 8.0])
    with pytest.raises(ValueError, match="single-UE"):
        reporter.report(sinr_eff_db=multi_ue)


def test_single_element_tensor_input_works() -> None:
    """A 1-element tensor (single-UE) must be accepted."""
    torch = pytest.importorskip("torch")
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    single_ue = torch.tensor([10.0])
    rpt = reporter.report(sinr_eff_db=single_ue)
    assert isinstance(rpt, CSIReport)
    assert rpt.sinr_true_db == 10.0


def test_zero_dim_tensor_input_works() -> None:
    """A 0-dim tensor (scalar) must also be accepted."""
    torch = pytest.importorskip("torch")
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    scalar = torch.tensor(10.0)
    rpt = reporter.report(sinr_eff_db=scalar)
    assert rpt.sinr_true_db == 10.0


# ===========================================================================
# effective_sinr_average_db helper
# ===========================================================================


def test_effective_sinr_average_dbm_recovers_constant_input() -> None:
    """A constant per-RE SINR linear array reduces to that same SINR in dB."""
    sinr_lin = np.full((4, 8, 1, 1), 10.0)  # 10 linear == 10 dB
    out_db = effective_sinr_average_db(sinr_lin)
    np.testing.assert_allclose(out_db, 10.0, rtol=1e-10)


def test_effective_sinr_average_db_ignores_zero_entries() -> None:
    """Zero entries in the per-RE tensor are "stream not used" and
    must not pull down the average -- matches Sionna's EESM
    convention.
    """
    sinr_lin = np.zeros((4, 4, 1, 2))
    sinr_lin[..., 0] = 10.0  # stream 0 active at 10 dB linear
    # stream 1 left at zero ("not used")
    out_db = effective_sinr_average_db(sinr_lin)
    np.testing.assert_allclose(out_db, 10.0, rtol=1e-10)


def test_effective_sinr_average_db_returns_floor_when_all_zero() -> None:
    """All-zero input returns the configured floor in dB."""
    sinr_lin = np.zeros((4, 4))
    out_db = effective_sinr_average_db(sinr_lin, eps_db=-50.0)
    assert out_db == -50.0


# ===========================================================================
# Other CQI tables
# ===========================================================================


def test_other_cqi_tables_load_and_have_16_entries() -> None:
    """Tables 5.2.2.1-1 and 5.2.2.1-3 are also exposed and well-formed."""
    for tbl in (CQI_TABLE_5_2_2_1_1, CQI_TABLE_5_2_2_1_3):
        assert len(tbl) == 16
        assert isinstance(tbl[0], CQIEntry)
        # CQI=0 row is the standard's "no usable rate" row.
        assert tbl[0].cqi == 0
        assert tbl[0].spectral_efficiency == 0.0
        # Spectral efficiency strictly increases for CQI 1..15.
        eff = [e.spectral_efficiency for e in tbl[1:]]
        assert all(eff[i + 1] > eff[i] for i in range(len(eff) - 1))


def test_cqi_tables_keys_match_spec_ids() -> None:
    """The CQI_TABLES registry uses the spec-faithful identifiers."""
    expected_keys = {"5.2.2.1-1", "5.2.2.1-2", "5.2.2.1-3"}
    assert set(CQI_TABLES.keys()) == expected_keys


def test_quantize_with_low_rate_table_3_works_for_urllc_sinr_range() -> None:
    """Sanity check that Table 5.2.2.1-3 quantizes a URLLC-style low SINR
    to a non-zero CQI. The low-rate table goes down to 0.0586 bits/RE
    (CQI=1), which is reachable at SINRs of ~ -12 dB; with Table
    5.2.2.1-2, the same SINR would report CQI=0.
    """
    # -10 dB: above the CQI=1 threshold of Table 5.2.2.1-3 (~-12 dB)
    # but below the CQI=1 threshold of Table 5.2.2.1-2 (~-9.5 dB).
    # The low-rate URLLC table should give CQI>=1; the default table
    # should give CQI=0.
    sinr_db = -10.0
    cqi_low_rate = quantize_sinr_db_to_cqi(sinr_db, cqi_table="5.2.2.1-3")
    cqi_default = quantize_sinr_db_to_cqi(sinr_db, cqi_table="5.2.2.1-2")
    assert cqi_low_rate >= 1, (
        f"Table 5.2.2.1-3 should quantize {sinr_db} dB to a usable CQI; " f"got {cqi_low_rate}."
    )
    assert cqi_default == CQI_OUT_OF_RANGE, (
        f"Table 5.2.2.1-2 should report out-of-range at {sinr_db} dB; " f"got {cqi_default}."
    )


def test_sinr_db_thresholds_for_table_returns_16_values() -> None:
    """The threshold tuple has one entry per CQI 0..15."""
    thr = sinr_db_thresholds_for_table()
    assert len(thr) == 16
    # CQI=0 entry is the configured floor; CQI 1..15 strictly increase.
    for i in range(1, 15):
        assert thr[i + 1] > thr[i]
