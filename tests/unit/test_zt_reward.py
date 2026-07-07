"""Unit tests for the Phase 7 Sprint 7.1 ZT-LA reward.

Covers, per OFFLINE_DEFENSE.md Sprint 7.1:

* **Goodput non-fabrication (mandated).** On a synthetic over-report
  leg, scheduling a high MCS on an inflated report leaves ``RUEgood``
  flat and opens the waste gap; the attacked leg's reward is strictly
  lower than the honest leg's. A lying report can inflate
  ``RUEsched`` but cannot fabricate decoded goodput.
* Metric-layer parity: the reward's per-slot RUE terms equal
  :mod:`metrics.rue` on the same one-slot window (byte-equality
  contract; the reward reuses, never re-derives).
* BLER hinge: zero at/below ``tau``, linear above.
* URLLC-fail and false-reject penalties gate on their indicators.
* Oscillation penalty: thrashing MCS traces are penalized relative to
  flat ones.
* Action cost: ``C(nominal) == 0`` exactly; monotone in
  ``|delta_ZT|``; component prices apply.
* Dual ascent: violation raises a dual, satisfaction lowers it,
  projection holds at 0 and at ``lambda_max``; deterministic.
* Config loading: YAML round-trip, ``extends:`` deep merge, unknown
  top-level section rejection, invalid-value rejection, config-hash
  byte stability.

Why no torch / sionna requirement
---------------------------------
Pure-function synthetic-input tests: records are built by hand, the
reward is numpy-only, and ``import ppo_zt_la`` is torch-free by
contract, so this file runs on a plain CPU-only host.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.schema import WheatleyCSIRecord
from metrics.rue import RUEParams, rue_good, rue_sched, rue_waste
from ppo_zt_la.reward import (
    ActionCostWeights,
    ConstraintObservation,
    DualAscentConfig,
    DualVariables,
    RewardConfigError,
    RewardTermWeights,
    ZTAction,
    ZTReward,
    ZTRewardWeights,
    action_cost,
    load_reward_weights,
    urllc_fail_indicator,
)

# ---------------------------------------------------------------------------
# Fixture builders (mirrors tests/unit/test_metrics.py conventions)
# ---------------------------------------------------------------------------


def _make_record(
    *,
    slot_idx: int = 0,
    is_dl_slot: bool = True,
    decoded: bool = True,
    urllc_packet_present: bool = False,
    urllc_deadline_met: bool = False,
    mcs: int = 12,
    rank: int = 1,
    num_prb: int = 273,
    num_data_symbols: int = 11,
    code_rate: float = 0.505,
    bler_predicted: float = 0.05,
    attack_label_id: int = 0,
    is_attacked: bool = False,
    cqi_honest: int = 9,
    cqi_attacked: int = 9,
    sinr_true_db: float = 10.0,
) -> WheatleyCSIRecord:
    """Build a :class:`WheatleyCSIRecord` with sensible defaults."""
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=0,
        channel_id=0,
        baseline_id=0,
        attack_label_id=int(attack_label_id),
        is_attacked=bool(is_attacked),
        sinr_true_db=float(sinr_true_db),
        sinr_measured_db_honest=float(sinr_true_db),
        cqi_honest=int(cqi_honest),
        sinr_reconstructed_db_honest=float(sinr_true_db) - 0.5,
        spectral_efficiency_honest=2.4063,
        cqi_attacked=int(cqi_attacked),
        sinr_reconstructed_db_attacked=float(sinr_true_db) - 0.5,
        spectral_efficiency_attacked=2.4063,
        harq_feedback=-1,
        bler_predicted=float(bler_predicted),
        decoded=bool(decoded),
        mcs=int(mcs),
        rank=int(rank),
        num_allocated_re=int(num_prb) * int(num_data_symbols) if is_dl_slot else 0,
        num_prb=int(num_prb) if is_dl_slot else 0,
        num_data_symbols=int(num_data_symbols) if is_dl_slot else 0,
        code_rate=float(code_rate) if is_dl_slot else 0.0,
        is_dl_slot=bool(is_dl_slot),
        olla_offset_db=0.0,
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=bool(urllc_packet_present),
        urllc_deadline_met=bool(urllc_deadline_met),
    )


def _default_reward(**overrides: object) -> ZTReward:
    """A ZTReward with default weights and the Boccuzzi RUE params."""
    weights = ZTRewardWeights(**overrides)  # type: ignore[arg-type]
    return ZTReward(weights, RUEParams.boccuzzi_example())


def _flat_trailing(n: int = 10, *, decoded: bool = True, mcs: int = 12) -> list[WheatleyCSIRecord]:
    """A trailing window with constant MCS/rank and uniform decode."""
    return [_make_record(slot_idx=t, decoded=decoded, mcs=mcs) for t in range(n)]


# ---------------------------------------------------------------------------
# Goodput non-fabrication (the Sprint 7.1 mandated test)
# ---------------------------------------------------------------------------


class TestGoodputNonFabrication:
    """Manuscript Sec. III / OFFLINE_DEFENSE.md Sprint 7.1 key property.

    Synthetic paired legs at one slot:

    * Honest leg: moderate MCS (code_rate 0.505), decode succeeds.
    * Over-report leg: the inflated report drives a high MCS
      (code_rate 0.926, MCS 27), the channel cannot support it, the
      decode fails.
    """

    def _honest_slot(self) -> list[WheatleyCSIRecord]:
        return [_make_record(decoded=True, mcs=12, code_rate=0.505)]

    def _attacked_slot(self) -> list[WheatleyCSIRecord]:
        return [
            _make_record(
                decoded=False,
                mcs=27,
                code_rate=948.0 / 1024.0,
                is_attacked=True,
                attack_label_id=1,
                cqi_attacked=15,
            )
        ]

    def test_rue_good_flat_and_waste_gap_opens(self) -> None:
        """The inflated report raises RUEsched but leaves RUEgood at
        zero and opens the waste gap on the attacked slot.
        """
        params = RUEParams.boccuzzi_example()
        honest = self._honest_slot()
        attacked = self._attacked_slot()

        assert rue_sched(attacked, params) > rue_sched(honest, params)
        assert rue_good(attacked, params) == 0.0
        assert rue_good(attacked, params) <= rue_good(honest, params)
        assert rue_waste(attacked, params) > 0.0
        assert rue_waste(honest, params) == 0.0

    def test_reward_cannot_be_hacked_by_inflated_report(self) -> None:
        """The attacked leg's per-slot reward is strictly lower than
        the honest leg's under identical actions -- scheduling a high
        MCS on a lie is never reward-positive.
        """
        rew = _default_reward()
        honest = self._honest_slot()
        attacked = self._attacked_slot()
        action = ZTAction.nominal(nominal_rank=1)

        r_honest = rew.per_slot(
            slot_window=honest,
            trailing_window=_flat_trailing(decoded=True),
            action=action,
            nominal_rank=1,
            false_reject=False,
        )
        r_attacked = rew.per_slot(
            slot_window=attacked,
            trailing_window=_flat_trailing(decoded=False, mcs=27),
            action=action,
            nominal_rank=1,
            false_reject=False,
        )

        assert r_attacked.rue_good == 0.0
        assert r_attacked.rue_waste > 0.0
        assert r_attacked.total < r_honest.total

    def test_raising_scheduled_mcs_never_raises_rue_good_on_failed_decode(self) -> None:
        """RUEgood stays flat (zero) as the scheduled code rate grows
        on a failed decode, while the waste gap grows monotonically.
        """
        params = RUEParams.boccuzzi_example()
        code_rates = [0.30, 0.505, 0.70, 948.0 / 1024.0]
        wastes = []
        for cr in code_rates:
            leg = [_make_record(decoded=False, mcs=27, code_rate=cr, is_attacked=True)]
            assert rue_good(leg, params) == 0.0
            wastes.append(rue_waste(leg, params))
        assert wastes == sorted(wastes)
        assert wastes[0] < wastes[-1]


# ---------------------------------------------------------------------------
# Metric-layer parity
# ---------------------------------------------------------------------------


class TestMetricLayerParity:
    def test_per_slot_rue_terms_equal_metrics_rue(self) -> None:
        """Byte-equality with metrics.rue on the same one-slot window.

        The reward calls the Eq. 5-7 functions directly, so this is a
        contract test that the breakdown fields are those values,
        unscaled and unshifted.
        """
        params = RUEParams.boccuzzi_example()
        rew = ZTReward(ZTRewardWeights(), params)
        slot = [_make_record(decoded=True, mcs=20, code_rate=0.70)]
        out = rew.per_slot(
            slot_window=slot,
            trailing_window=_flat_trailing(),
            action=ZTAction.nominal(nominal_rank=1),
            nominal_rank=1,
            false_reject=False,
        )
        assert out.rue_good == rue_good(slot, params)
        assert out.rue_sched == rue_sched(slot, params)
        assert out.rue_waste == rue_waste(slot, params)

    def test_slot_window_must_be_exactly_one_slot(self) -> None:
        rew = _default_reward()
        with pytest.raises(RewardConfigError, match="one-slot"):
            rew.per_slot(
                slot_window=_flat_trailing(2),
                trailing_window=_flat_trailing(),
                action=ZTAction.nominal(nominal_rank=1),
                nominal_rank=1,
                false_reject=False,
            )

    def test_trailing_window_must_be_nonempty(self) -> None:
        rew = _default_reward()
        with pytest.raises(RewardConfigError, match="non-empty"):
            rew.per_slot(
                slot_window=_flat_trailing(1),
                trailing_window=[],
                action=ZTAction.nominal(nominal_rank=1),
                nominal_rank=1,
                false_reject=False,
            )


# ---------------------------------------------------------------------------
# BLER hinge
# ---------------------------------------------------------------------------


class TestBLERHinge:
    def _reward_with_trailing(self, n_fail: int, n_total: int = 10) -> float:
        rew = _default_reward()
        trailing = [_make_record(slot_idx=t, decoded=(t >= n_fail), mcs=12) for t in range(n_total)]
        out = rew.per_slot(
            slot_window=[_make_record(decoded=True)],
            trailing_window=trailing,
            action=ZTAction.nominal(nominal_rank=1),
            nominal_rank=1,
            false_reject=False,
        )
        return out.bler_hinge

    def test_hinge_zero_at_or_below_tau(self) -> None:
        """tau = 0.1 and trailing BLER 1/10 = 0.1: hinge is exactly 0."""
        assert self._reward_with_trailing(n_fail=0) == 0.0
        assert self._reward_with_trailing(n_fail=1) == 0.0

    def test_hinge_linear_above_tau(self) -> None:
        h3 = self._reward_with_trailing(n_fail=3)
        h5 = self._reward_with_trailing(n_fail=5)
        assert h3 == pytest.approx(0.2)
        assert h5 == pytest.approx(0.4)
        assert h5 > h3 > 0.0


# ---------------------------------------------------------------------------
# URLLC-fail and false-reject penalties
# ---------------------------------------------------------------------------


class TestIndicatorPenalties:
    def test_urllc_fail_indicator_semantics(self) -> None:
        ok = [_make_record(urllc_packet_present=True, urllc_deadline_met=True)]
        fail = [_make_record(urllc_packet_present=True, urllc_deadline_met=False)]
        absent = [_make_record(urllc_packet_present=False, urllc_deadline_met=False)]
        assert urllc_fail_indicator(fail) is True
        assert urllc_fail_indicator(ok) is False
        assert urllc_fail_indicator(absent) is False

    def test_urllc_fail_penalty_equals_lambda_u(self) -> None:
        rew = _default_reward()
        base_kwargs = {
            "trailing_window": _flat_trailing(),
            "action": ZTAction.nominal(nominal_rank=1),
            "nominal_rank": 1,
            "false_reject": False,
        }
        r_ok = rew.per_slot(
            slot_window=[_make_record(urllc_packet_present=True, urllc_deadline_met=True)],
            **base_kwargs,  # type: ignore[arg-type]
        )
        r_fail = rew.per_slot(
            slot_window=[
                _make_record(urllc_packet_present=True, urllc_deadline_met=False, decoded=True)
            ],
            **base_kwargs,  # type: ignore[arg-type]
        )
        assert r_fail.urllc_fail is True
        # The URLLC miss also nulls the slot's goodput contribution
        # (metrics.rue q_t semantics: decoded AND deadline met), so the
        # total delta is lambda_u PLUS the RUE swing -- the deadline
        # miss is doubly costly by design, never hidden by the decode
        # bit alone.
        rue_swing = (r_ok.rue_good - r_fail.rue_good) + rew.weights.reward.alpha_w * (
            r_fail.rue_waste - r_ok.rue_waste
        )
        assert r_fail.rue_good == 0.0
        assert rue_swing > 0.0
        assert r_ok.total - r_fail.total == pytest.approx(rew.duals.lambda_u + rue_swing)

    def test_false_reject_penalty_equals_lambda_f(self) -> None:
        rew = _default_reward()
        slot = [_make_record(decoded=True)]
        common = {
            "slot_window": slot,
            "trailing_window": _flat_trailing(),
            "action": ZTAction.nominal(nominal_rank=1),
            "nominal_rank": 1,
        }
        r_accept = rew.per_slot(false_reject=False, **common)  # type: ignore[arg-type]
        r_reject = rew.per_slot(false_reject=True, **common)  # type: ignore[arg-type]
        assert r_accept.total - r_reject.total == pytest.approx(rew.duals.lambda_f)


# ---------------------------------------------------------------------------
# Oscillation penalty
# ---------------------------------------------------------------------------


class TestOscillationPenalty:
    def test_thrashing_mcs_is_penalized(self) -> None:
        rew = _default_reward()
        flat = _flat_trailing(10, mcs=12)
        thrash = [_make_record(slot_idx=t, mcs=12 + (3 if t % 2 else -3)) for t in range(10)]
        common = {
            "slot_window": [_make_record(decoded=True)],
            "action": ZTAction.nominal(nominal_rank=1),
            "nominal_rank": 1,
            "false_reject": False,
        }
        r_flat = rew.per_slot(trailing_window=flat, **common)  # type: ignore[arg-type]
        r_thrash = rew.per_slot(trailing_window=thrash, **common)  # type: ignore[arg-type]
        assert r_flat.oscillation == 0.0
        assert r_thrash.oscillation > 0.0
        assert r_thrash.total < r_flat.total

    def test_rank_changes_contribute(self) -> None:
        rew = _default_reward()
        rank_thrash = [_make_record(slot_idx=t, rank=1 + (t % 2)) for t in range(10)]
        out = rew.per_slot(
            slot_window=[_make_record(decoded=True)],
            trailing_window=rank_thrash,
            action=ZTAction.nominal(nominal_rank=1),
            nominal_rank=1,
            false_reject=False,
        )
        assert out.rank_oscillation > 0.0
        assert out.oscillation == pytest.approx(out.mcs_oscillation + out.rank_oscillation)


# ---------------------------------------------------------------------------
# Action cost
# ---------------------------------------------------------------------------


class TestActionCost:
    def test_nominal_action_costs_exactly_zero(self) -> None:
        """The delta_ZT = 0 => nominal inductive bias is reward-neutral."""
        w = ActionCostWeights()
        assert action_cost(ZTAction.nominal(nominal_rank=2), w, nominal_rank=2) == 0.0

    def test_cost_monotone_in_delta_magnitude(self) -> None:
        w = ActionCostWeights()
        costs = [
            action_cost(ZTAction(delta_zt_db=d, rank_cap=1), w, nominal_rank=1)
            for d in (0.0, 1.5, 3.0, 6.0)
        ]
        assert costs == sorted(costs)
        assert costs[0] == 0.0
        assert costs[2] == pytest.approx(1.0)  # |3 dB| / delta_scale 3 dB * c_delta 1

    def test_component_prices(self) -> None:
        w = ActionCostWeights()
        assert action_cost(
            ZTAction(delta_zt_db=0.0, rank_cap=1), w, nominal_rank=2
        ) == pytest.approx(w.c_rank_cap)
        assert action_cost(
            ZTAction(delta_zt_db=0.0, rank_cap=1, probe=True), w, nominal_rank=1
        ) == pytest.approx(w.c_probe)
        assert action_cost(
            ZTAction(delta_zt_db=0.0, rank_cap=1, hold=True), w, nominal_rank=1
        ) == pytest.approx(w.c_hold)

    def test_nonfinite_delta_rejected(self) -> None:
        w = ActionCostWeights()
        with pytest.raises(RewardConfigError, match="finite"):
            action_cost(ZTAction(delta_zt_db=float("nan"), rank_cap=1), w, nominal_rank=1)


# ---------------------------------------------------------------------------
# Dual ascent
# ---------------------------------------------------------------------------


class TestDualAscent:
    def test_violation_raises_and_satisfaction_lowers(self) -> None:
        cfg = DualAscentConfig()
        duals = DualVariables.from_config(cfg)
        lam0 = duals.lambda_b
        violated = ConstraintObservation(
            bler_mean=0.5,
            urllc_tail_fail_rate=0.0,
            false_reject_rate=0.0,
            oscillation=0.0,
        )
        duals.update(violated, cfg, tau=0.1)
        assert duals.lambda_b > lam0
        # BLER now satisfied (0.0 < tau) -> lambda_b decreases.
        satisfied = ConstraintObservation(
            bler_mean=0.0,
            urllc_tail_fail_rate=0.0,
            false_reject_rate=0.0,
            oscillation=0.0,
        )
        lam1 = duals.lambda_b
        duals.update(satisfied, cfg, tau=0.1)
        assert duals.lambda_b < lam1
        assert duals.n_updates == 2

    def test_projection_floor_at_zero(self) -> None:
        cfg = DualAscentConfig(lambda_b_init=0.0, lr_b=1.0)
        duals = DualVariables.from_config(cfg)
        obs = ConstraintObservation(
            bler_mean=0.0,
            urllc_tail_fail_rate=0.0,
            false_reject_rate=0.0,
            oscillation=0.0,
        )
        duals.update(obs, cfg, tau=0.1)
        assert duals.lambda_b == 0.0

    def test_projection_ceiling_at_lambda_max(self) -> None:
        cfg = DualAscentConfig(lambda_b_init=1.0, lr_b=1000.0, lambda_max=5.0)
        duals = DualVariables.from_config(cfg)
        obs = ConstraintObservation(
            bler_mean=1.0,
            urllc_tail_fail_rate=0.0,
            false_reject_rate=0.0,
            oscillation=0.0,
        )
        duals.update(obs, cfg, tau=0.1)
        assert duals.lambda_b == 5.0

    def test_update_is_deterministic(self) -> None:
        cfg = DualAscentConfig()
        obs = ConstraintObservation(
            bler_mean=0.3,
            urllc_tail_fail_rate=0.02,
            false_reject_rate=0.1,
            oscillation=0.4,
        )
        a = DualVariables.from_config(cfg)
        b = DualVariables.from_config(cfg)
        for _ in range(5):
            a.update(obs, cfg, tau=0.1)
            b.update(obs, cfg, tau=0.1)
        assert a.as_dict() == b.as_dict()

    def test_reward_uses_current_duals(self) -> None:
        """After a violation-driven dual increase, the same false
        reject costs more (the Lagrangian tightens).
        """
        rew = _default_reward()
        kwargs = {
            "slot_window": [_make_record(decoded=True)],
            "trailing_window": _flat_trailing(),
            "action": ZTAction.nominal(nominal_rank=1),
            "nominal_rank": 1,
            "false_reject": True,
        }
        r_before = rew.per_slot(**kwargs)  # type: ignore[arg-type]
        rew.update_duals(
            ConstraintObservation(
                bler_mean=0.0,
                urllc_tail_fail_rate=0.0,
                false_reject_rate=1.0,
                oscillation=0.0,
            )
        )
        r_after = rew.per_slot(**kwargs)  # type: ignore[arg-type]
        assert r_after.lambda_f > r_before.lambda_f
        assert r_after.total < r_before.total

    def test_nonfinite_observation_rejected(self) -> None:
        with pytest.raises(RewardConfigError, match="finite"):
            ConstraintObservation(
                bler_mean=float("inf"),
                urllc_tail_fail_rate=0.0,
                false_reject_rate=0.0,
                oscillation=0.0,
            )


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestConfigLoading:
    def test_repo_default_yaml_loads(self) -> None:
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "ppo" / "reward_weights.yaml"
        weights = load_reward_weights(cfg_path)
        assert weights.name == "zt_reward_default"
        assert weights.reward.tau == pytest.approx(0.1)
        assert weights.reward.window == 10
        assert weights.duals.lambda_max == pytest.approx(100.0)

    def test_extends_deep_merge(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(
            "name: base\nreward:\n  tau: 0.1\n  alpha_w: 1.0\n",
            encoding="utf-8",
        )
        leaf = tmp_path / "leaf.yaml"
        leaf.write_text(
            "extends: base.yaml\nname: leaf\nreward:\n  alpha_w: 2.0\n",
            encoding="utf-8",
        )
        weights = load_reward_weights(leaf)
        assert weights.name == "leaf"
        assert weights.reward.alpha_w == pytest.approx(2.0)
        assert weights.reward.tau == pytest.approx(0.1)  # inherited

    def test_unknown_top_level_section_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("rewardz:\n  tau: 0.1\n", encoding="utf-8")
        with pytest.raises(RewardConfigError, match="unknown config section"):
            load_reward_weights(bad)

    def test_unknown_section_key_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad_key.yaml"
        bad.write_text("reward:\n  tau: 0.1\n  not_a_knob: 3\n", encoding="utf-8")
        with pytest.raises(RewardConfigError):
            load_reward_weights(bad)

    def test_missing_file_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(RewardConfigError, match="not found"):
            load_reward_weights(tmp_path / "nope.yaml")

    def test_invalid_values_rejected(self) -> None:
        with pytest.raises(RewardConfigError, match="tau"):
            RewardTermWeights(tau=1.5)
        with pytest.raises(RewardConfigError, match="window"):
            RewardTermWeights(window=0)
        with pytest.raises(RewardConfigError, match="alpha_w"):
            RewardTermWeights(alpha_w=-1.0)
        with pytest.raises(RewardConfigError, match="delta_scale_db"):
            ActionCostWeights(delta_scale_db=0.0)
        with pytest.raises(RewardConfigError, match="lambda_max"):
            DualAscentConfig(lambda_max=-1.0)
        with pytest.raises(RewardConfigError, match="lambda_b_init"):
            DualAscentConfig(lambda_b_init=1000.0, lambda_max=100.0)

    def test_config_hash_is_byte_stable_and_sensitive(self) -> None:
        a = ZTRewardWeights()
        b = ZTRewardWeights()
        c = ZTRewardWeights(reward=RewardTermWeights(alpha_w=2.0))
        assert a.config_hash() == b.config_hash()
        assert a.config_hash() != c.config_hash()


# ---------------------------------------------------------------------------
# Determinism of the per-slot reward
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_identical_inputs_identical_breakdown(self) -> None:
        rew_a = _default_reward()
        rew_b = _default_reward()
        kwargs = {
            "slot_window": [_make_record(decoded=False, mcs=27, code_rate=0.9)],
            "trailing_window": _flat_trailing(decoded=False),
            "action": ZTAction(delta_zt_db=-2.0, rank_cap=1, probe=True),
            "nominal_rank": 2,
            "false_reject": False,
        }
        out_a = rew_a.per_slot(**kwargs)  # type: ignore[arg-type]
        out_b = rew_b.per_slot(**kwargs)  # type: ignore[arg-type]
        assert out_a == out_b
