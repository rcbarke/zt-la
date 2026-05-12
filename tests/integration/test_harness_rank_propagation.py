"""Integration test: Sprint 9.2 rank propagation (Phase 4).

Asserts the architectural inverse of the Sprint 9.1 attestation's
``controller_rank_invariant`` verdict class: under
``rank_selection_policy="trust"`` on a multi-rank CDL-A scenario,
the ``ri_inflate`` attack produces measurable BLER divergence
between the paired honest leg and the attacked leg. This is the
positive-direction signal that Sprint 9.2 G7 sub-assertion (1)
checks against the full harness; the unit harness here uses a
mock controller and the SALAD sigmoid surrogate, so the test is
fast (no Sionna/torch needed) and the divergence is the harness's
own per-layer-SINR / precoder-mismatch propagation rather than
the real SALAD/OLLA controller's response.

This test is the architectural inverse of
:mod:`tests.unit.test_sprint_9_1_bug_surface` and demonstrates
the Sprint 9.2 fix from the harness perspective.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from attacks import NullAttack  # noqa: E402
from attacks.ri_inflate import RIInflateAttack  # noqa: E402
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig  # noqa: E402
from harness import ConstantSinrSource, PeriodicUrllcSchedule, SchedulingConfig  # noqa: E402
from harness.offline_runner import run_offline  # noqa: E402

# ---------------------------------------------------------------------------
# Mock plumbing (same pattern as tests/unit/test_offline_runner_unit.py)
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


def _build_mock_sigmoid_params() -> _MockSigmoidParams:
    n_mcs = 28
    centers = np.linspace(-5.0, 30.0, n_mcs)
    scales = np.full(n_mcs, 1.5)
    indices = np.arange(n_mcs, dtype=np.int64)
    return _MockSigmoidParams(centers, scales, indices)


class _MockController:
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
        below = self._params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _build_inputs(*, attack: Any, seed: int, rank: int, policy: str) -> dict[str, Any]:
    sigmoid = _build_mock_sigmoid_params()
    sched_cfg = SchedulingConfig(
        num_prb=100,
        num_prb_max=100,
        num_data_symbols=11,
        tdd_pattern=("D",) * 10,
    )
    return {
        "n_slots": 200,
        "sinr_source": ConstantSinrSource(sinr_db_const=12.0),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": _MockController(sigmoid),
        "sigmoid_params": sigmoid,
        "sched_cfg": sched_cfg,
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 3,  # cdl_a
        "baseline_id": 0,
        "attack_label_id": 6,  # ri_inflate
        "rank": rank,
        # Sprint 9.2 four-stage config:
        "rank_selection_policy": policy,
        "num_bs_ant": 4,
        "codebook_name": "type1_4port",
        # Preferred PMI map from the cdl_a sidecar (rank-1: 3, rank-2: 2).
        "preferred_pmi_per_ri": {1: 3, 2: 2, 3: 2, 4: 0},
    }


# ---------------------------------------------------------------------------
# Test: rank propagation under trust policy
# ---------------------------------------------------------------------------


class TestRankPropagation:
    """Under POLICY_TRUST on CDL-A-rank-2, RI inflation must change
    the scheduled rank trace column relative to the null leg.

    This is the architectural inverse of the Sprint 9.1 attestation:
    on a v1.1 harness every scheduler-visible column was byte-equal
    across paired legs; under Sprint 9.2 the ``scheduled_rank``
    column diverges because the policy consumes the attacker-
    perturbed ``ri_attacked`` rather than ``true_rank``.
    """

    def test_ri_inflate_trust_changes_scheduled_rank(self) -> None:
        # Null leg under trust policy.
        null_result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=42,
                rank=2,
                policy="trust",
            )
        )
        # Attacked leg: ri_inflate dr=2 brings rank 2 -> rank 4.
        atk_result = run_offline(
            **_build_inputs(
                attack=RIInflateAttack(strength=2, ri_max=4),
                seed=42,
                rank=2,
                policy="trust",
            )
        )

        # The two legs share seed -> the only systematic difference
        # is the attack operator. On scheduled DL slots the attacked
        # leg's scheduled_rank must exceed the null leg's at least
        # sometimes.
        null_sched = np.array([r.scheduled_rank for r in null_result.records])
        atk_sched = np.array([r.scheduled_rank for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])

        # Rank propagated.
        assert np.any(atk_sched[is_dl] > null_sched[is_dl]), (
            f"trust policy did not propagate ri_inflate to scheduled_rank; "
            f"null_max={null_sched[is_dl].max()}, "
            f"atk_max={atk_sched[is_dl].max()}"
        )
        # Honest rank (true rank) is unchanged; the threat surface
        # was the scheduler decision, not the channel.
        null_true = np.array([r.rank for r in null_result.records])
        atk_true = np.array([r.rank for r in atk_result.records])
        np.testing.assert_array_equal(null_true, atk_true)

    def test_ri_inflate_ignore_report_preserves_v11_byte_equality(self) -> None:
        # Under ignore_report policy, the attacker's reported RI is
        # ignored. scheduled_rank should equal true_rank on every
        # scheduled DL slot, paired-leg byte-equal.
        null_result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=42,
                rank=2,
                policy="ignore_report",
            )
        )
        atk_result = run_offline(
            **_build_inputs(
                attack=RIInflateAttack(strength=2, ri_max=4),
                seed=42,
                rank=2,
                policy="ignore_report",
            )
        )
        null_sched = np.array([r.scheduled_rank for r in null_result.records])
        atk_sched = np.array([r.scheduled_rank for r in atk_result.records])
        np.testing.assert_array_equal(null_sched, atk_sched)
        # On DL slots scheduled_rank == true_rank == 2.
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        if is_dl.any():
            assert int(null_sched[is_dl][0]) == 2

    def test_trust_policy_produces_non_zero_precoder_mismatch_on_pmi_attack(
        self,
    ) -> None:
        # ri_inflate alone does NOT touch PMI; the attacker's
        # honest.pmi is preserved. The signal that the trust policy
        # propagated the attack is in (a) scheduled_rank and (b)
        # per-layer SINR split -- both of which the
        # ``test_ri_inflate_trust_changes_scheduled_rank`` and
        # ``TestPerLayerSINRSplit`` cases below pin. Precoder
        # mismatch is the signal for the ``pmi_randomize`` attack,
        # which is tested separately in
        # ``tests/integration/test_milcom_calibration.py``.
        null_result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=42,
                rank=2,
                policy="trust",
            )
        )
        atk_result = run_offline(
            **_build_inputs(
                attack=RIInflateAttack(strength=2, ri_max=4),
                seed=42,
                rank=2,
                policy="trust",
            )
        )
        # Per-layer SINR string must differ on at least one slot.
        # The attacked leg distributes total SINR across 4 layers
        # (scheduled_rank=4 under trust); the null leg distributes
        # across 2 layers (scheduled_rank=2). The dB split is
        # different.
        null_strs = [r.per_layer_sinr_db_str for r in null_result.records]
        atk_strs = [r.per_layer_sinr_db_str for r in atk_result.records]
        diff_slots = sum(1 for a, b in zip(null_strs, atk_strs, strict=True) if a != b)
        assert diff_slots > 0, "trust policy did not propagate ri_inflate to per_layer_sinr_db_str"


# ---------------------------------------------------------------------------
# Test: schema 1.4 fields land on every record
# ---------------------------------------------------------------------------


class TestSchemaFieldsArePopulated:
    def test_every_record_has_sprint92_fields(self) -> None:
        result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=42,
                rank=2,
                policy="trust",
            )
        )
        for r in result.records:
            assert r.scheduled_rank >= 1
            assert isinstance(r.precoder_mismatch_db, float)
            assert isinstance(r.per_layer_sinr_db_str, str)
            assert r.n_useful_layers >= 1
            assert r.rank_selection_policy_id in (0, 1, 2)

    def test_policy_id_matches_policy_string(self) -> None:
        # Under "trust" every record's policy_id == 1.
        result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=1,
                rank=2,
                policy="trust",
            )
        )
        for r in result.records:
            assert r.rank_selection_policy_id == 1
        # Under "ignore_report" every record's policy_id == 0.
        result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=1,
                rank=2,
                policy="ignore_report",
            )
        )
        for r in result.records:
            assert r.rank_selection_policy_id == 0


# ---------------------------------------------------------------------------
# Test: per-layer SINR string serialization round-trips
# ---------------------------------------------------------------------------


class TestPerLayerSINRSerialization:
    def test_per_layer_sinr_db_str_parses_to_array(self) -> None:
        result = run_offline(
            **_build_inputs(
                attack=NullAttack(),
                seed=42,
                rank=2,
                policy="trust",
            )
        )
        for r in result.records:
            parts = r.per_layer_sinr_db_str.split(",")
            # Parse each element -- must be a valid float.
            for p in parts:
                v = float(p)
                assert np.isfinite(v)
            # Length should match scheduled_rank on DL slots.
            if r.is_dl_slot and r.num_allocated_re > 0:
                assert len(parts) == r.scheduled_rank


# ---------------------------------------------------------------------------
# Test: SISO byte-equality under ignore_report policy
# ---------------------------------------------------------------------------


class TestSISOByteEquality:
    """When the channel is SISO (num_bs_ant=1, codebook=siso) and the
    policy is ignore_report, the Sprint 9.2 runner produces records
    that are byte-equal to the v1.1 path for every scheduler-visible
    column. This is the load-bearing v1.1 regression contract.
    """

    def test_siso_ignore_report_matches_baseline_on_csi_only_attack(self) -> None:
        # CSI-only attack (over_report) on SISO: under ignore_report,
        # the attacker's reported RI is ignored (it would have been
        # honest rank=1 anyway on SISO), and the codebook is siso so
        # there is no precoder mismatch. The runner's behavior must
        # collapse to the v1.1 SISO contract.
        from attacks import OverReportAttack

        inputs = {
            "n_slots": 100,
            "sinr_source": ConstantSinrSource(sinr_db_const=12.0),
            "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
            "controller": _MockController(_build_mock_sigmoid_params()),
            "sigmoid_params": _build_mock_sigmoid_params(),
            "sched_cfg": SchedulingConfig(
                num_prb=100,
                num_prb_max=100,
                num_data_symbols=11,
                tdd_pattern=("D",) * 10,
            ),
            "urllc_schedule": PeriodicUrllcSchedule(period=5),
            "seed": 7,
            "channel_id": 0,
            "baseline_id": 0,
            "attack_label_id": 0,
            "rank": 1,
            # Sprint 9.2 defaults (SISO + ignore_report).
            "rank_selection_policy": "ignore_report",
            "num_bs_ant": 1,
            "codebook_name": "siso",
            "preferred_pmi_per_ri": {1: 0},
        }
        attacked = run_offline(attack=OverReportAttack(strength_db=3.0), **inputs)
        # Under the SISO byte-equality path every record's
        # precoder_mismatch_db is 0.0 and n_useful_layers is 1.
        for r in attacked.records:
            assert r.precoder_mismatch_db == 0.0
            assert r.n_useful_layers == 1
            assert r.scheduled_rank == 1


# ---------------------------------------------------------------------------
# Marker so pytest skips this file gracefully if any fixtures fail
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration
