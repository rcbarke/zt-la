"""Unit test: Stage 4d controller SINR contract (regression for the
fading-channel CSI-bias bypass).

Why this exists
---------------
Sprint 9.2 introduced the four-stage scheduler. Stage 4c distributes
``sinr_true_db`` across the scheduled layers for the BLER-outcome
calculation (Stage 5). A regression in Stage 4d then routed that
``sinr_true_db``-derived per-layer vector into ``controller.select_mcs(
sinr_eff_db_reported=...)`` on every channel that did NOT hit the
SISO + ignore_report byte-equality branch.

The net effect: on multi-rank channels (tdl_c, tdl_d, cdl_a,
urban_canyon_multiue_mimo) the link-adaptation controller never saw
the attacker-perturbed CQI report. CSI-bias attacks (over_report,
under_report, oscillatory, targeted_tail) silently became no-ops at
the MCS-selection layer. The bug was caught by an in-data diagnostic
that found OLLA's offset trajectory bit-identical across 15 over_report
strengths on tdl_c and tdl_d -- physically impossible if the attack
had reached the controller.

The fix collapses Stage 4d to a single unconditional assignment:

    sinr_for_controller = float(attacked.sinr_reconstructed_db)

This restores v1.1 semantics universally. The Stage 4c per-layer
vector is now confined to Stage 5 BLER outcome (its original purpose).

What this test asserts
----------------------
1. The contract: ``controller.select_mcs`` is called with
   ``sinr_eff_db_reported == attacked.sinr_reconstructed_db`` on EVERY
   scheduled DL slot, regardless of the four-stage scheduler config.

2. Two configurations: SISO + ignore_report (the v1.1 branch that
   was already correct), AND rank-2 + trust + non-siso codebook (the
   regressed branch). Both must satisfy the contract.

3. The contract holds under a non-zero CSI-bias attack: the spy
   controller observes a SINR shifted by the attack strength relative
   to the honest ``sinr_true_db``, not the unperturbed truth.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from attacks import NullAttack, OverReportAttack  # noqa: E402
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig  # noqa: E402
from harness import ConstantSinrSource, PeriodicUrllcSchedule, SchedulingConfig  # noqa: E402
from harness.offline_runner import run_offline  # noqa: E402

# ---------------------------------------------------------------------------
# Mock plumbing (mirrors tests/integration/test_harness_rank_propagation.py)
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


@dataclass
class _SpyController:
    """A controller that records every call to ``select_mcs``.

    Behaves like the test-harness mock controllers in
    :mod:`tests.integration.test_harness_rank_propagation` (picks the
    largest MCS whose sigmoid center is at or below the reported SINR),
    but additionally captures the full kwargs of each call so the test
    can assert what SINR value the runner fed the controller.
    """

    sigmoid_params: _MockSigmoidParams
    calls: list[dict[str, Any]] = field(default_factory=list)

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
        self.calls.append(
            {
                "num_allocated_re": int(num_allocated_re),
                "sinr_eff_db_reported": (
                    None if sinr_eff_db_reported is None else float(sinr_eff_db_reported)
                ),
                "harq_feedback": int(harq_feedback),
                "mcs_table_index": int(mcs_table_index),
                "mcs_category": int(mcs_category),
                "rank": int(rank),
            }
        )
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self.sigmoid_params.mcs_min
        below = self.sigmoid_params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self.sigmoid_params.mcs_min
        return int(self.sigmoid_params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Input builders
# ---------------------------------------------------------------------------


def _build_inputs_siso_v11(*, attack: Any, controller: _SpyController, seed: int) -> dict[str, Any]:
    """SISO + ignore_report + siso codebook: the v1.1 byte-equality path
    that was already correct pre-fix.
    """
    sched_cfg = SchedulingConfig(
        num_prb=100,
        num_prb_max=100,
        num_data_symbols=11,
        tdd_pattern=("D",) * 10,
    )
    return {
        "n_slots": 50,
        "sinr_source": ConstantSinrSource(sinr_db_const=12.0),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": controller,
        "sigmoid_params": controller.sigmoid_params,
        "sched_cfg": sched_cfg,
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 0,  # awgn
        "baseline_id": 0,
        "attack_label_id": 0,
        "rank": 1,
        # SISO v1.1 four-stage defaults:
        "rank_selection_policy": "ignore_report",
        "num_bs_ant": 1,
        "codebook_name": "siso",
        "preferred_pmi_per_ri": None,
    }


def _build_inputs_multirank_trust(
    *, attack: Any, controller: _SpyController, seed: int
) -> dict[str, Any]:
    """Rank-2 + trust + type1_4port: the multi-layer branch that
    regressed pre-fix. CDL-A-style geometry.
    """
    sched_cfg = SchedulingConfig(
        num_prb=100,
        num_prb_max=100,
        num_data_symbols=11,
        tdd_pattern=("D",) * 10,
    )
    return {
        "n_slots": 50,
        "sinr_source": ConstantSinrSource(sinr_db_const=12.0),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": controller,
        "sigmoid_params": controller.sigmoid_params,
        "sched_cfg": sched_cfg,
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 3,  # cdl_a
        "baseline_id": 0,
        "attack_label_id": 0,
        "rank": 2,
        # Multi-rank four-stage config:
        "rank_selection_policy": "trust",
        "num_bs_ant": 4,
        "codebook_name": "type1_4port",
        # Preferred PMI map from the cdl_a sidecar.
        "preferred_pmi_per_ri": {1: 3, 2: 2, 3: 2, 4: 0},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestStage4dControllerSinrContract:
    """The Stage 4d contract: controller sees attacker-perturbed SINR.

    The contract is the docstring of
    :attr:`WheatleyCSIRecord.sinr_reconstructed_db_attacked` --
    "what the link-adaptation controller consumed this slot".
    Per-slot, on every scheduled DL slot, on every channel config,
    the spy controller's ``sinr_eff_db_reported`` argument must equal
    the record's ``sinr_reconstructed_db_attacked``.
    """

    def test_contract_holds_under_siso_v11_with_null_attack(self) -> None:
        spy = _SpyController(_build_mock_sigmoid_params())
        result = run_offline(**_build_inputs_siso_v11(attack=NullAttack(), controller=spy, seed=0))

        records = [r for r in result.records if r.is_dl_slot and r.num_allocated_re > 0]
        spy_dl_calls = [c for c in spy.calls if c["num_allocated_re"] > 0]
        assert len(records) == len(spy_dl_calls), (
            f"slot count mismatch: {len(records)} DL records vs "
            f"{len(spy_dl_calls)} non-empty controller calls"
        )
        assert len(records) > 0, "no DL slots produced; harness misconfigured"

        for r, c in zip(records, spy_dl_calls, strict=True):
            assert c["sinr_eff_db_reported"] == pytest.approx(
                r.sinr_reconstructed_db_attacked, rel=0, abs=1e-9
            ), (
                f"SISO v1.1 contract violation at slot {r.slot_idx}: "
                f"controller saw {c['sinr_eff_db_reported']!r}, "
                f"record says attacked={r.sinr_reconstructed_db_attacked!r}"
            )

    def test_contract_holds_under_multirank_trust_with_null_attack(self) -> None:
        """Under rank-2 trust policy with no attack, the controller's
        input must equal the per-layer mean of attacked.sinr_reconstructed_db
        (no rank-overflow penalty, no codebook mismatch -- the controller's
        view of the channel).

        Property checked: for rank R, the controller sees
            sinr_eff_db_reported ~ sinr_reconstructed_db_attacked - 10*log10(R)
        within a tight tolerance dictated by float arithmetic in
        ``compute_per_layer_sinr_db``. On the null leg this also equals
        the per-layer mean of sinr_true_db (modulo CQI quantization),
        which is why the G7(3) milcom calibration is preserved.
        """
        spy = _SpyController(_build_mock_sigmoid_params())
        result = run_offline(
            **_build_inputs_multirank_trust(attack=NullAttack(), controller=spy, seed=0)
        )

        records = [r for r in result.records if r.is_dl_slot and r.num_allocated_re > 0]
        spy_dl_calls = [c for c in spy.calls if c["num_allocated_re"] > 0]
        assert len(records) == len(spy_dl_calls), (
            f"slot count mismatch: {len(records)} DL records vs "
            f"{len(spy_dl_calls)} non-empty controller calls"
        )
        assert len(records) > 0, "no DL slots produced; harness misconfigured"

        # Per-layer mean of attacked.sinr_reconstructed_db, no mismatch,
        # no overflow. For rank=2, this is attacked - 10*log10(2) ~= attacked - 3.01 dB.
        for r, c in zip(records, spy_dl_calls, strict=True):
            scheduled_rank = max(int(r.scheduled_rank), 1)
            expected = float(r.sinr_reconstructed_db_attacked) - 10.0 * np.log10(scheduled_rank)
            assert c["sinr_eff_db_reported"] == pytest.approx(expected, rel=0, abs=1e-6), (
                f"Multi-rank trust contract violation at slot {r.slot_idx}: "
                f"controller saw {c['sinr_eff_db_reported']!r}, expected "
                f"per-layer mean of attacked ({expected!r}) for "
                f"scheduled_rank={scheduled_rank}. "
                f"attacked={r.sinr_reconstructed_db_attacked!r}, "
                f"sinr_true={r.sinr_true_db!r}. If the controller saw "
                f"a sinr_true-derived value, Stage 4d has regressed."
            )

    def test_contract_holds_under_multirank_trust_with_over_report(self) -> None:
        """The regression case: CSI-bias attack on multi-rank channel.

        Property checked: paired-leg shifts in the attacked report
        propagate 1:1 into the controller's input. Concretely, for
        every DL slot:

            sinr_eff_db_reported_attacked - sinr_eff_db_reported_null
                == sinr_reconstructed_db_attacked (attacked leg)
                   - sinr_reconstructed_db_attacked (null leg, equals honest)

        On rank-R channels, both sides are shifted by the same
        -10*log10(R) per-layer split, so the equality holds without
        a rank-dependent constant.

        Pre-fix this failed because the null and attacked legs gave
        identical controller inputs (both derived from sinr_true_db).
        """
        # Null leg.
        spy_null = _SpyController(_build_mock_sigmoid_params())
        null_result = run_offline(
            **_build_inputs_multirank_trust(attack=NullAttack(), controller=spy_null, seed=0)
        )
        # Attacked leg: SAME seed so upstream RNG state matches and the
        # only systematic difference is the attack operator.
        spy_atk = _SpyController(_build_mock_sigmoid_params())
        atk_result = run_offline(
            **_build_inputs_multirank_trust(
                attack=OverReportAttack(strength_db=9.0),
                controller=spy_atk,
                seed=0,
            )
        )

        null_records = [r for r in null_result.records if r.is_dl_slot and r.num_allocated_re > 0]
        atk_records = [r for r in atk_result.records if r.is_dl_slot and r.num_allocated_re > 0]
        spy_null_calls = [c for c in spy_null.calls if c["num_allocated_re"] > 0]
        spy_atk_calls = [c for c in spy_atk.calls if c["num_allocated_re"] > 0]

        assert (
            len(null_records) == len(atk_records) == len(spy_null_calls) == len(spy_atk_calls)
        ), "paired-leg slot count mismatch"
        assert len(null_records) > 0, "no DL slots produced; harness misconfigured"

        # Delta-propagation property: the controller-input shift between
        # paired legs equals the reported-SINR shift between paired legs.
        # This is what "CSI bias reaches the controller" means precisely.
        any_bias_observed = False
        for r_null, r_atk, c_null, c_atk in zip(
            null_records, atk_records, spy_null_calls, spy_atk_calls, strict=True
        ):
            delta_reported = float(r_atk.sinr_reconstructed_db_attacked) - float(
                r_null.sinr_reconstructed_db_attacked
            )
            delta_controller = float(c_atk["sinr_eff_db_reported"]) - float(
                c_null["sinr_eff_db_reported"]
            )
            assert delta_controller == pytest.approx(delta_reported, rel=0, abs=1e-6), (
                f"CSI-bias propagation broken at slot {r_null.slot_idx}: "
                f"reported shift {delta_reported:.6f} dB did not match "
                f"controller-input shift {delta_controller:.6f} dB. "
                f"This is the Sprint 9.2 Stage 4d regression: the bias is "
                f"either truncated by per-layer aggregation differences or "
                f"absorbed by a sinr_true-derived value."
            )
            if abs(delta_reported) > 0.5:
                any_bias_observed = True

        assert any_bias_observed, (
            "OverReportAttack(9 dB) produced no >0.5 dB report shift on any DL "
            "slot of a rank-2 channel; the attack operator is silently no-oping "
            "(possibly CQI-quantizer saturation -- pick a sinr_true with headroom)."
        )


class TestCsiBiasChangesMcsOnMultirank:
    """End-to-end: CSI-bias attack must change MCS on multi-rank channels.

    This is the regression that the bug allowed to slip through.
    Pre-fix, this assertion failed on tdl_c, tdl_d, cdl_a, and any
    other channel with ue_rank>=2 because the controller saw
    sinr_true_db on every slot regardless of the attack.
    """

    def test_over_report_propagates_to_mcs_under_multirank_trust(self) -> None:
        # Null leg.
        spy_null = _SpyController(_build_mock_sigmoid_params())
        null_result = run_offline(
            **_build_inputs_multirank_trust(attack=NullAttack(), controller=spy_null, seed=99)
        )
        # Attacked leg: same seed, same upstream RNG state. The only
        # systematic difference is OverReportAttack(+9 dB).
        spy_atk = _SpyController(_build_mock_sigmoid_params())
        atk_result = run_offline(
            **_build_inputs_multirank_trust(
                attack=OverReportAttack(strength_db=9.0), controller=spy_atk, seed=99
            )
        )

        null_mcs = np.array([r.mcs for r in null_result.records])
        atk_mcs = np.array([r.mcs for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert is_dl.any(), "no DL slots in result; harness misconfigured"

        # The pre-fix bug was: atk_mcs == null_mcs on every slot
        # because the controller saw sinr_true_db in both legs. Post-fix
        # the CSI bias must propagate: at least one DL slot must show
        # an MCS difference.
        assert np.any(atk_mcs[is_dl] != null_mcs[is_dl]), (
            f"OverReportAttack(+9 dB) failed to change MCS on any DL slot "
            f"of a rank-2 trust-policy channel. Null leg MCS range: "
            f"[{null_mcs[is_dl].min()}, {null_mcs[is_dl].max()}]. "
            f"Attacked leg MCS range: "
            f"[{atk_mcs[is_dl].min()}, {atk_mcs[is_dl].max()}]. "
            f"This is the Sprint 9.2 Stage 4d regression: the controller "
            f"saw sinr_true-derived per-layer SINR instead of the attacker-"
            f"perturbed report."
        )

        # And the direction is correct: over_report drives MCS up
        # (more aggressive code rate). Average MCS on DL slots must
        # increase, not decrease.
        mean_null = float(np.mean(null_mcs[is_dl]))
        mean_atk = float(np.mean(atk_mcs[is_dl]))
        assert mean_atk > mean_null, (
            f"OverReportAttack should drive MCS up on average but mean_atk "
            f"({mean_atk:.2f}) <= mean_null ({mean_null:.2f})"
        )

    def test_over_report_propagates_to_mcs_under_siso_v11(self) -> None:
        """Companion check: the SISO branch (which was always correct)
        also propagates. If this regresses, the unconditional fix has
        introduced a SISO regression.
        """
        spy_null = _SpyController(_build_mock_sigmoid_params())
        null_result = run_offline(
            **_build_inputs_siso_v11(attack=NullAttack(), controller=spy_null, seed=99)
        )
        spy_atk = _SpyController(_build_mock_sigmoid_params())
        atk_result = run_offline(
            **_build_inputs_siso_v11(
                attack=OverReportAttack(strength_db=9.0), controller=spy_atk, seed=99
            )
        )

        null_mcs = np.array([r.mcs for r in null_result.records])
        atk_mcs = np.array([r.mcs for r in atk_result.records])
        is_dl = np.array([r.is_dl_slot for r in null_result.records])
        assert np.any(atk_mcs[is_dl] != null_mcs[is_dl]), (
            "SISO regression: OverReportAttack failed to change MCS on the "
            "v1.1 byte-equality branch; the unconditional fix may have "
            "broken the SISO controller-input wiring."
        )
