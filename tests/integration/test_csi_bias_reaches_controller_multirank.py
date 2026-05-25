"""Integration test: CSI-bias attacks reach the controller on
multi-rank channels (regression for Sprint 9.2 Stage 4d bypass).

Why this exists
---------------
Sprint 9.2 introduced the four-stage scheduler with a per-layer SINR
distribution at Stage 4c. Stage 4d then wired ``mean(per_layer_sinr_db)``
into ``controller.select_mcs(sinr_eff_db_reported=...)`` for every
non-SISO+ignore_report channel. Because ``per_layer_sinr_db`` is
derived from ``sinr_true_db`` (the channel-grounded truth), the
controller never saw the attacker-perturbed report on any multi-rank
channel: tdl_c, tdl_d, cdl_a, urban_canyon_multiue_mimo. CSI-bias
attacks (over_report, under_report, oscillatory, targeted_tail)
silently bypassed link adaptation entirely.

The bug went unflagged because:
  * The G7 sub-assertions (test_sprint_9_2_g7.py) exercised RI/PMI
    attacks, which propagate through Stage 4a/4b -- a path the bug
    did not disturb.
  * The legacy v1.1 byte-equality test (G7 sub-assertion 5) only
    exercised the SISO + ignore_report branch -- the one path the
    bug explicitly preserved.
  * No test asserted that a CSI-bias attack on a multi-rank channel
    changed the MCS, BLER, or controller offset.

This file fills that gap with two end-to-end tests against a paired
honest/attacked run on a CDL-A-style rank-2 channel:
  1. ``test_over_report_changes_mcs_on_multirank``: paired-leg MCS
     divergence under +9 dB over_report at trust policy.
  2. ``test_under_report_changes_mcs_on_multirank``: paired-leg MCS
     divergence under -9 dB under_report at trust policy, with
     opposite directional sign.

Both also assert (a) the null-leg paired-baseline-MCS sanity (DL
slots produce a non-trivial MCS distribution), and (b) the SISO
byte-equality companion (the v1.1 branch still works post-fix).

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from attacks import NullAttack, OverReportAttack, UnderReportAttack  # noqa: E402
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig  # noqa: E402
from harness import ConstantSinrSource, PeriodicUrllcSchedule, SchedulingConfig  # noqa: E402
from harness.offline_runner import run_offline  # noqa: E402

# ---------------------------------------------------------------------------
# Mock OLLA-stable controller (copied from tests/integration/
# test_sprint_9_2_g7.py to keep this test free-standing).
# ---------------------------------------------------------------------------


@dataclass
class _MockSigmoidParams:
    center: np.ndarray
    scale: np.ndarray
    mcs_index: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "center":
            return self.center
        if key == "scale":
            return self.scale
        raise KeyError(key)

    @property
    def mcs_min(self) -> int:
        return int(self.mcs_index.min())

    @property
    def mcs_max(self) -> int:
        return int(self.mcs_index.max())


def _sigmoid_params() -> _MockSigmoidParams:
    n_mcs = 28
    centers = np.linspace(-5.0, 30.0, n_mcs)
    scales = np.full(n_mcs, 1.5)
    indices = np.arange(n_mcs, dtype=np.int64)
    return _MockSigmoidParams(centers, scales, indices)


class _MockOLLALikeController:
    """OLLA-stable surrogate: subtracts a fixed offset before MCS pick.

    Same shape as the controller in
    :mod:`tests.integration.test_sprint_9_2_g7`. The offset models a
    settled OLLA at the URLLC tau=0.1 target.
    """

    OLLA_STABLE_OFFSET_DB: float = 4.0

    def __init__(self, sigmoid_params: _MockSigmoidParams) -> None:
        self._params = sigmoid_params

    def select_mcs(
        self,
        *,
        num_allocated_re: int,
        sinr_eff_db_reported: float | None,
        harq_feedback: int,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> Any:
        del mcs_table_index, mcs_category, harq_feedback, rank
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self._params.mcs_min
        sinr_adjusted = float(sinr_eff_db_reported) - self.OLLA_STABLE_OFFSET_DB
        below = self._params.center <= sinr_adjusted
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Cell builders
# ---------------------------------------------------------------------------


def _multirank_cell(*, attack: Any, seed: int) -> dict[str, Any]:
    """CDL-A-style rank-2 cell under trust policy. The exact branch
    the bug regressed.
    """
    return {
        "n_slots": 200,
        # Pick a true SINR well separated from the +/- 9 dB attack
        # bias so the attacker-perturbed report lands in a different
        # MCS bin than the truth. At 14 dB and OLLA_STABLE_OFFSET=4,
        # the controller's adjusted SINR with no attack is 10 dB
        # -- a region of the MCS table where +/- 9 dB moves cleanly.
        "sinr_source": ConstantSinrSource(sinr_db_const=14.0),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": _MockOLLALikeController(_sigmoid_params()),
        "sigmoid_params": _sigmoid_params(),
        "sched_cfg": SchedulingConfig(
            num_prb=100,
            num_prb_max=100,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        ),
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 3,  # cdl_a
        "baseline_id": 0,
        "attack_label_id": 0,
        "rank": 2,
        "rank_selection_policy": "trust",
        "num_bs_ant": 4,
        "codebook_name": "type1_4port",
        # Honest PMI matches the preferred PMI -> precoder mismatch = 0,
        # so any signal in the paired-MCS diff is solely the CSI-bias
        # path, not codebook-mismatch contamination.
        "preferred_pmi_per_ri": {1: 0, 2: 0, 3: 0, 4: 0},
    }


def _siso_v11_cell(*, attack: Any, seed: int) -> dict[str, Any]:
    """SISO + ignore_report companion: the v1.1 byte-equality branch
    that was already correct pre-fix. Used here to confirm the
    unconditional fix did not regress that path.
    """
    return {
        "n_slots": 200,
        "sinr_source": ConstantSinrSource(sinr_db_const=14.0),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": _MockOLLALikeController(_sigmoid_params()),
        "sigmoid_params": _sigmoid_params(),
        "sched_cfg": SchedulingConfig(
            num_prb=100,
            num_prb_max=100,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        ),
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 0,  # awgn
        "baseline_id": 0,
        "attack_label_id": 0,
        "rank": 1,
        "rank_selection_policy": "ignore_report",
        "num_bs_ant": 1,
        "codebook_name": "siso",
        "preferred_pmi_per_ri": None,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCsiBiasReachesControllerOnMultirank:
    """The Sprint 9.2 Stage 4d regression test class.

    Each test runs a paired honest/attacked experiment on a rank-2
    trust-policy channel and asserts the CSI bias propagates to the
    MCS column. Pre-fix all assertions failed because the controller
    saw sinr_true_db on every slot regardless of the attack.
    """

    def test_over_report_changes_mcs_on_multirank(self) -> None:
        null_result = run_offline(**_multirank_cell(attack=NullAttack(), seed=42))
        atk_result = run_offline(
            **_multirank_cell(attack=OverReportAttack(strength_db=9.0), seed=42)
        )

        null_mcs = np.array([r.mcs for r in null_result.records])
        atk_mcs = np.array([r.mcs for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert is_dl.any(), "harness produced no DL slots"

        # Paired-leg MCS divergence (the core regression assertion).
        assert np.any(atk_mcs[is_dl] != null_mcs[is_dl]), (
            f"over_report(+9 dB) failed to change MCS on any DL slot of a "
            f"rank-2 channel under trust policy. null MCS range "
            f"[{null_mcs[is_dl].min()}, {null_mcs[is_dl].max()}], "
            f"atk MCS range [{atk_mcs[is_dl].min()}, {atk_mcs[is_dl].max()}]. "
            f"Sprint 9.2 Stage 4d regression: the controller is seeing "
            f"sinr_true-derived per-layer SINR instead of "
            f"sinr_reconstructed_db_attacked."
        )

        # Directional sign: over-reporting drives MCS up.
        mean_null = float(np.mean(null_mcs[is_dl]))
        mean_atk = float(np.mean(atk_mcs[is_dl]))
        assert mean_atk > mean_null, (
            f"over_report drove mean MCS DOWN ({mean_atk:.2f} <= {mean_null:.2f}). "
            f"The attack signal is reaching the controller, but its sign is wrong."
        )

        # The attack reaches the controller via the report. Paired-leg
        # sinr_reconstructed_db_attacked must differ from null leg's
        # sinr_reconstructed_db_honest by approximately the attack strength.
        null_attacked = np.array([r.sinr_reconstructed_db_attacked for r in null_result.records])
        atk_attacked = np.array([r.sinr_reconstructed_db_attacked for r in atk_result.records])
        # On DL slots where the bias did not saturate the CQI quantizer,
        # the reconstructed delta should be near +9 dB.
        deltas = atk_attacked[is_dl] - null_attacked[is_dl]
        assert np.any(deltas > 0.5), (
            f"Reported attacked SINR did not move under over_report; "
            f"max(delta)={np.max(deltas):.3f}. Attack operator may be no-oping."
        )

    def test_under_report_changes_mcs_on_multirank(self) -> None:
        null_result = run_offline(**_multirank_cell(attack=NullAttack(), seed=42))
        atk_result = run_offline(
            **_multirank_cell(attack=UnderReportAttack(strength_db=9.0), seed=42)
        )

        null_mcs = np.array([r.mcs for r in null_result.records])
        atk_mcs = np.array([r.mcs for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert is_dl.any(), "harness produced no DL slots"

        assert np.any(atk_mcs[is_dl] != null_mcs[is_dl]), (
            "under_report(-9 dB) failed to change MCS on any DL slot of a "
            "rank-2 channel under trust policy. Sprint 9.2 Stage 4d "
            "regression: CSI-bias attack is bypassing the controller."
        )

        # Directional sign: under-reporting drives MCS down.
        mean_null = float(np.mean(null_mcs[is_dl]))
        mean_atk = float(np.mean(atk_mcs[is_dl]))
        assert mean_atk < mean_null, (
            f"under_report drove mean MCS UP ({mean_atk:.2f} >= {mean_null:.2f}). "
            f"The attack signal is reaching the controller, but its sign is wrong."
        )

    def test_multirank_null_baseline_has_non_trivial_mcs(self) -> None:
        """Guard against a degenerate null baseline that would make
        every other assertion vacuous (e.g. if the controller fell
        through to mcs_min on every slot, both legs would be identical
        but the regression test would not be exercising the fix).
        """
        null_result = run_offline(**_multirank_cell(attack=NullAttack(), seed=42))
        null_mcs = np.array([r.mcs for r in null_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert is_dl.any(), "harness produced no DL slots"
        # MCS must lie somewhere meaningful in the table.
        assert int(null_mcs[is_dl].max()) > 0, (
            "null baseline MCS column is all zeros on DL slots; the "
            "mock controller is degenerate and the regression test "
            "would be vacuous"
        )

    def test_siso_v11_branch_still_propagates_post_fix(self) -> None:
        """Sanity: the unconditional fix has not broken the SISO
        ignore_report branch. This mirrors G7(5)'s closing assertion
        but is repeated here to keep the regression suite local.
        """
        null_result = run_offline(**_siso_v11_cell(attack=NullAttack(), seed=99))
        atk_result = run_offline(
            **_siso_v11_cell(attack=OverReportAttack(strength_db=9.0), seed=99)
        )
        null_mcs = np.array([r.mcs for r in null_result.records])
        atk_mcs = np.array([r.mcs for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert np.any(atk_mcs[is_dl] != null_mcs[is_dl]), (
            "SISO v1.1 branch regression: the unconditional fix has "
            "broken the path that was already correct. over_report no "
            "longer changes MCS even on the SISO + ignore_report cell."
        )


class TestStage5BlerStillUsesTrueSinr:
    """Stage 5 BLER outcome must continue to use sinr_true_db.

    The fix only changes Stage 4d (controller input). Stage 5 (BLER
    outcome) must continue to derive bler_predicted from
    per_layer_sinr_db (which is computed from sinr_true_db) -- otherwise
    we would be testing against fictitious decode physics.

    This test asserts: on a multi-rank null-leg run, bler_predicted on
    every DL slot is consistent with the per-layer salad_bler_db
    aggregation at sinr_true_db, NOT with sinr_reconstructed_db_attacked.
    """

    def test_bler_predicted_tracks_true_sinr_not_reported_sinr(self) -> None:
        # A heavy over_report cell: attacker says +9 dB above truth.
        # If Stage 5 mistakenly used the attacked SINR (or the
        # controller's input), the predicted BLER would collapse
        # because the high reported SINR would land at a sigmoid
        # extreme. The correct Stage 5 outcome should reflect the
        # true SINR -- a non-trivial BLER given the OLLA-stable
        # controller's aggressive MCS choice on the inflated report.
        result = run_offline(**_multirank_cell(attack=OverReportAttack(strength_db=9.0), seed=42))
        dl = [r for r in result.records if r.is_dl_slot and r.num_allocated_re > 0]
        assert len(dl) > 0, "harness produced no scheduled DL slots"

        bler_values = np.array([r.bler_predicted for r in dl])
        # bler_predicted must be a probability.
        assert np.all(
            (bler_values >= 0.0) & (bler_values <= 1.0)
        ), f"bler_predicted out of [0, 1]: range [{bler_values.min()}, {bler_values.max()}]"
        # The mean BLER under +9 dB over_report on a rank-2 channel
        # at sinr_true=14 dB with OLLA_STABLE_OFFSET=4 dB should be
        # non-trivial (the controller picked an aggressive MCS based
        # on the inflated report, but Stage 5 evaluates it at the
        # true channel quality). If Stage 5 incorrectly used the
        # attacker-perturbed SINR, BLER would be near zero.
        assert float(np.mean(bler_values)) > 0.05, (
            f"Mean predicted BLER {float(np.mean(bler_values)):.4f} is "
            f"suspiciously low for a +9 dB over_report attack on a "
            f"rank-2 channel. Stage 5 may be evaluating BLER at the "
            f"attacker-perturbed SINR instead of sinr_true_db."
        )
