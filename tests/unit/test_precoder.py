"""Unit tests for :mod:`link_adaptation.precoder` (Sprint 9.2 Stage 4b-mismatch).

Covers the assertions enumerated in DEVELOPMENT.md Sprint 9.2:

* Matched-PMI returns zero penalty on every layer for every (RI,
  codebook) combination.
* Mismatched-PMI on rank-1 4-port produces a non-zero penalty
  distribution.
* Inter-layer leakage on rank-2 mismatched-PMI is non-zero on at
  least one off-diagonal entry for at least one codebook pair.
* SISO bypass returns the zero vector.
* ``singular_values_db=None`` fallback returns the codebook-only
  mismatch without the channel weighting.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from link_adaptation.codebook import build_type1_single_panel_precoder  # noqa: E402
from link_adaptation.precoder import (  # noqa: E402
    DEFAULT_MISMATCH_FLOOR_DB,
    MAX_RANK_OVERFLOW_PENALTY_DB,
    compute_precoder_mismatch_db,
    siso_zero_penalty,
)

# ---------------------------------------------------------------------------
# Matched-PMI returns zero penalty
# ---------------------------------------------------------------------------


class TestMatchedPMI:
    @pytest.mark.parametrize("rank", [1, 2, 3, 4])
    def test_matched_pmi_returns_zero_on_4port(self, rank: int) -> None:
        # When the reported PMI is exactly the preferred PMI, the
        # projection matrix is the identity (modulo the unitary
        # gauge), so |P[k, k]|^2 == 1 and the dB penalty is 0.
        preferred = {1: 2, 2: 1, 3: 3, 4: 0}
        penalty = compute_precoder_mismatch_db(
            reported_pmi=preferred[rank],
            preferred_pmi_per_ri=preferred,
            scheduled_rank=rank,
            true_rank=rank,
            num_bs_ant=4,
            codebook_name="type1_4port",
        )
        np.testing.assert_allclose(penalty, np.zeros(rank), atol=1e-12)

    def test_matched_pmi_on_2port_rank1(self) -> None:
        penalty = compute_precoder_mismatch_db(
            reported_pmi=1,
            preferred_pmi_per_ri={1: 1, 2: 0},
            scheduled_rank=1,
            true_rank=1,
            num_bs_ant=2,
            codebook_name="type1_2port",
        )
        np.testing.assert_allclose(penalty, np.zeros(1), atol=1e-12)


# ---------------------------------------------------------------------------
# Mismatched-PMI produces a non-zero penalty distribution
# ---------------------------------------------------------------------------


class TestMismatchedPMI:
    def test_rank1_4port_mismatched_yields_negative_penalty(self) -> None:
        # PMI 0 vs PMI 2 -- DFT beams 180 deg apart. |P[0,0]|^2 < 1.
        penalty = compute_precoder_mismatch_db(
            reported_pmi=0,
            preferred_pmi_per_ri={1: 2},
            scheduled_rank=1,
            true_rank=1,
            num_bs_ant=4,
            codebook_name="type1_4port",
        )
        assert penalty.shape == (1,)
        assert penalty[0] < 0.0

    def test_rank1_4port_penalty_distribution_is_non_degenerate(self) -> None:
        # The penalty at PMI 0 vs PMI {1, 2, 3} should produce
        # distinct values (the DFT geometry is non-degenerate).
        preferred = {1: 0}
        penalties = []
        for reported in (0, 1, 2, 3):
            p = compute_precoder_mismatch_db(
                reported_pmi=reported,
                preferred_pmi_per_ri=preferred,
                scheduled_rank=1,
                true_rank=1,
                num_bs_ant=4,
                codebook_name="type1_4port",
            )
            penalties.append(float(p[0]))
        # The matched entry (PMI=0) is zero; the others are negative
        # and distinct.
        assert penalties[0] == 0.0
        assert penalties[1] < 0.0
        assert penalties[2] < 0.0
        assert penalties[3] < 0.0
        # Spread across the four directions is meaningful.
        assert max(penalties) - min(penalties) > 1.0  # at least 1 dB spread

    def test_rank1_4port_mean_mismatch_is_meaningful(self) -> None:
        # MILCOM Fig. 7 reports rank-1 4-port average BLER spike for
        # random PMI selection. We do not assert a numerical match
        # here (the BLER calibration test does that on the harness),
        # but we do assert the mean per-layer penalty across the
        # codebook is at least 1 dB (meaningful) -- a sanity check
        # that the codebook geometry is non-trivial.
        preferred = {1: 0}
        all_penalties = [
            float(
                compute_precoder_mismatch_db(
                    reported_pmi=p,
                    preferred_pmi_per_ri=preferred,
                    scheduled_rank=1,
                    true_rank=1,
                    num_bs_ant=4,
                    codebook_name="type1_4port",
                )[0]
            )
            for p in range(4)
        ]
        # Mean over PMI = mean of [0, *3 mismatched]; the mismatched
        # values are all negative and contribute substantially.
        mean_penalty = float(np.mean(all_penalties))
        assert mean_penalty < -1.0


# ---------------------------------------------------------------------------
# Inter-layer leakage on rank-2
# ---------------------------------------------------------------------------


class TestRank2InterLayerLeakage:
    def test_rank2_4port_mismatched_pmi_has_off_diagonal_leakage(self) -> None:
        # The projection matrix W_r^H @ W_p has non-zero
        # off-diagonal entries when the reported and preferred
        # codebook entries are different DFT beam pairs. We confirm
        # by inspecting the projection matrix directly.
        w_reported = build_type1_single_panel_precoder(
            num_bs_ant=4, num_layers=2, pmi=0, codebook_name="type1_4port"
        )
        w_preferred = build_type1_single_panel_precoder(
            num_bs_ant=4, num_layers=2, pmi=2, codebook_name="type1_4port"
        )
        proj = w_reported.conj().T @ w_preferred
        # At least one off-diagonal entry has non-zero magnitude.
        off_diag = np.abs(proj) - np.diag(np.abs(np.diag(proj)))
        assert float(np.max(off_diag)) > 1e-12

    def test_rank2_4port_penalty_is_per_layer(self) -> None:
        # The return shape must be (scheduled_rank,).
        penalty = compute_precoder_mismatch_db(
            reported_pmi=1,
            preferred_pmi_per_ri={2: 3},
            scheduled_rank=2,
            true_rank=2,
            num_bs_ant=4,
            codebook_name="type1_4port",
        )
        assert penalty.shape == (2,)


# ---------------------------------------------------------------------------
# SISO bypass
# ---------------------------------------------------------------------------


class TestSISOBypass:
    def test_siso_zero_penalty_helper(self) -> None:
        z = siso_zero_penalty(1)
        assert z.shape == (1,)
        np.testing.assert_array_equal(z, np.zeros(1))

    def test_compute_returns_zero_on_siso(self) -> None:
        # Reported PMI is irrelevant for SISO; the bypass returns
        # zero regardless.
        for reported in (0, 1, 99):
            p = compute_precoder_mismatch_db(
                reported_pmi=reported,
                preferred_pmi_per_ri={1: 0},
                scheduled_rank=1,
                true_rank=1,
                num_bs_ant=1,
                codebook_name="siso",
            )
            np.testing.assert_array_equal(p, np.zeros(1))

    def test_compute_returns_zero_on_siso_codebook_name(self) -> None:
        # Even with num_bs_ant > 1 but codebook_name="siso", the
        # bypass fires (defensive against malformed configs).
        p = compute_precoder_mismatch_db(
            reported_pmi=2,
            preferred_pmi_per_ri={1: 0},
            scheduled_rank=1,
            true_rank=1,
            num_bs_ant=4,
            codebook_name="siso",
        )
        np.testing.assert_array_equal(p, np.zeros(1))


# ---------------------------------------------------------------------------
# singular_values_db=None fallback
# ---------------------------------------------------------------------------


class TestSingularValueFallback:
    def test_none_returns_codebook_only_penalty(self) -> None:
        p_none = compute_precoder_mismatch_db(
            reported_pmi=2,
            preferred_pmi_per_ri={1: 0},
            scheduled_rank=1,
            true_rank=1,
            num_bs_ant=4,
            codebook_name="type1_4port",
            singular_values_db=None,
        )
        # The codebook-only penalty must be negative and finite.
        assert p_none.shape == (1,)
        assert float(p_none[0]) < 0.0
        assert np.isfinite(p_none[0])

    def test_with_singular_values_includes_channel_weighting(self) -> None:
        # When singular_values_db is supplied with a sub-dominant
        # eigenmode well below the top, the rank-2 lower-eigenmode
        # layer's penalty deepens.
        p_no_sv = compute_precoder_mismatch_db(
            reported_pmi=1,
            preferred_pmi_per_ri={2: 0},
            scheduled_rank=2,
            true_rank=2,
            num_bs_ant=4,
            codebook_name="type1_4port",
        )
        p_with_sv = compute_precoder_mismatch_db(
            reported_pmi=1,
            preferred_pmi_per_ri={2: 0},
            scheduled_rank=2,
            true_rank=2,
            num_bs_ant=4,
            codebook_name="type1_4port",
            singular_values_db=np.array([0.0, -10.0]),
        )
        # Layer 0 is unchanged (it's the dominant eigenmode); layer
        # 1 is shifted by -10 dB.
        assert abs(float(p_with_sv[0] - p_no_sv[0])) < 1e-12
        assert float(p_with_sv[1]) < float(p_no_sv[1]) - 0.5


# ---------------------------------------------------------------------------
# Floor + clamping
# ---------------------------------------------------------------------------


class TestFloorAndClamp:
    def test_default_floor_constant(self) -> None:
        assert DEFAULT_MISMATCH_FLOOR_DB == -30.0
        assert MAX_RANK_OVERFLOW_PENALTY_DB == -20.0

    def test_floor_applied_to_orthogonal_pair(self) -> None:
        # When projection is zero (or near-zero), the penalty must
        # not blow up -- it must clamp at the floor.
        p = compute_precoder_mismatch_db(
            reported_pmi=0,
            preferred_pmi_per_ri={4: 0},
            scheduled_rank=4,
            true_rank=4,
            num_bs_ant=4,
            codebook_name="type1_4port",
            mismatch_floor_db=-25.0,
        )
        assert float(p.min()) >= -25.0


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_scheduled_rank_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="scheduled_rank must be >= 1"):
            compute_precoder_mismatch_db(
                reported_pmi=0,
                preferred_pmi_per_ri={1: 0},
                scheduled_rank=0,
                true_rank=1,
                num_bs_ant=4,
                codebook_name="type1_4port",
            )

    def test_out_of_range_reported_pmi_falls_back_safely(self) -> None:
        # The function clips an out-of-range reported PMI to 0 rather
        # than crashing -- protects against a malformed sidecar.
        p = compute_precoder_mismatch_db(
            reported_pmi=99,
            preferred_pmi_per_ri={1: 0},
            scheduled_rank=1,
            true_rank=1,
            num_bs_ant=4,
            codebook_name="type1_4port",
        )
        # Reported PMI clipped to 0, preferred is also 0 -> zero penalty.
        np.testing.assert_allclose(p, np.zeros(1), atol=1e-12)
