"""Unit tests for the Sprint 7.4 trainer (:mod:`ppo_zt_la.train`).

Covers, per OFFLINE_DEFENSE.md Sprint 7.4 + the "LOLLA Analysis" adopt list:

* **Config surface.** ``load_ppo_config`` round-trips the shipped
  ``configs/ppo/ppo_zt_la.yaml``; unknown sections / keys are rejected
  (typo guard); reserved model keys (``obs_dim`` / ``init_seed``) are
  rejected; ``config_hash`` is byte-stable and knob-sensitive; the
  ladder registry validates kinds, uniqueness, and the
  trainable-implies-ppo-with-configs invariant.
* **Pure math (torch-free).** :func:`compute_gae` matches a
  hand-computed reference and masks episode boundaries;
  :func:`annealed_lr` implements the LOLLA line-11 floor;
  :func:`constraint_observation_from_infos` assembles exact batch
  ``J`` estimates from the env ``reward_breakdown`` infos;
  :func:`subsample_scenarios` is deterministic, stratified (every
  attack family plus the honest ``null`` leg retained), and
  budget-exact.
* **Trainer (torch-gated).** Two uninterrupted tiny runs at a fixed
  seed produce byte-identical provenance JSON; the fixed-penalty
  variant's duals never move while the adaptive variant's do under
  violated constraints; the best checkpoint reloads through
  ``ZTActorCritic.from_checkpoint_payload`` with a frozen normalizer;
  early stopping and the LR floor engage as configured; non-trainable
  rungs are refused.

The torch-gated tests reuse the Sprint 7.2 synthetic-scenario fixtures
(no LFS archive, no SALAD table).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ppo_zt_la.train import (
    EarlyStopConfig,
    LadderRung,
    PPOConfig,
    PPOConfigError,
    PPOExperimentConfig,
    PPOSplitConfig,
    PPOTrainError,
    TrainPoolConfig,
    annealed_lr,
    compute_gae,
    constraint_observation_from_infos,
    load_ppo_config,
    subsample_scenarios,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PPO_YAML = _REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml"


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------


class TestConfigSurface:
    def test_shipped_yaml_round_trips(self) -> None:
        cfg = load_ppo_config(_PPO_YAML)
        assert cfg.name == "ppo_zt_la_default"
        assert cfg.ppo.total_iterations >= 1
        assert cfg.split.folds == 5
        assert cfg.split.block_policy == "pair_group"
        names = [r.name for r in cfg.ladder]
        # The manuscript Sec. VI six-rung ladder, registered in full.
        assert names == [
            "nominal_no_defense",
            "hard_guard",
            "sinr_ae_dqn_seed",
            "direct_mcs_ppo",
            "residual_lut_fixed",
            "full_ppo_zt_la",
        ]
        assert [r.name for r in cfg.trainable_rungs()] == [
            "residual_lut_fixed",
            "full_ppo_zt_la",
        ]

    def test_rung_configs_resolve_via_their_loaders(self) -> None:
        from ppo_zt_la.env import load_env_config
        from ppo_zt_la.reward import load_reward_weights

        cfg = load_ppo_config(_PPO_YAML)
        for rung in cfg.trainable_rungs():
            env_cfg = load_env_config(_PPO_YAML.parent / str(rung.env_config))
            weights = load_reward_weights(_PPO_YAML.parent / str(rung.reward_config))
            assert env_cfg.action.delta_max_db > 0.0
            assert weights.reward.tau > 0.0

    def test_fixed_variant_freezes_duals_and_widens_authority(self) -> None:
        from ppo_zt_la.env import load_env_config
        from ppo_zt_la.reward import load_reward_weights

        weights = load_reward_weights(_PPO_YAML.parent / "reward_weights_fixed.yaml")
        assert (weights.duals.lr_b, weights.duals.lr_u) == (0.0, 0.0)
        assert (weights.duals.lr_f, weights.duals.lr_o) == (0.0, 0.0)
        env_cfg = load_env_config(_PPO_YAML.parent / "env_residual_unbounded.yaml")
        assert env_cfg.action.delta_max_db == pytest.approx(31.0)
        assert env_cfg.action.authority_falloff_p == pytest.approx(0.0)

    def test_unknown_top_level_section_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text(f"extends: {_PPO_YAML}\nnot_a_section: {{}}\n", encoding="utf-8")
        with pytest.raises(PPOConfigError, match="unknown top-level"):
            load_ppo_config(bad)

    def test_unknown_ppo_key_rejected(self) -> None:
        with pytest.raises(PPOConfigError, match="unknown ppo config keys"):
            PPOConfig.from_mapping({"learning_rate": 1e-3})

    def test_reserved_model_keys_rejected(self) -> None:
        with pytest.raises(PPOConfigError, match="obs_dim"):
            PPOExperimentConfig(name="x", model={"obs_dim": 46})
        with pytest.raises(PPOConfigError, match="init_seed"):
            PPOExperimentConfig(name="x", model={"init_seed": 3})

    def test_extends_deep_merge(self, tmp_path: Path) -> None:
        child = tmp_path / "child.yaml"
        child.write_text(f"extends: {_PPO_YAML}\nppo:\n  total_iterations: 3\n", encoding="utf-8")
        cfg = load_ppo_config(child)
        assert cfg.ppo.total_iterations == 3
        assert cfg.ppo.gamma == pytest.approx(0.99)  # inherited

    def test_config_hash_stable_and_sensitive(self, tmp_path: Path) -> None:
        a = load_ppo_config(_PPO_YAML)
        b = load_ppo_config(_PPO_YAML)
        assert a.config_hash() == b.config_hash()
        child = tmp_path / "child.yaml"
        child.write_text(f"extends: {_PPO_YAML}\nppo:\n  gamma: 0.98\n", encoding="utf-8")
        assert load_ppo_config(child).config_hash() != a.config_hash()

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: PPOConfig(total_iterations=0),
            lambda: PPOConfig(rollout_slots=2, minibatches=4),
            lambda: PPOConfig(gamma=0.0),
            lambda: PPOConfig(gae_lambda=1.5),
            lambda: PPOConfig(clip_eps=0.0),
            lambda: PPOConfig(lr=-1.0),
            lambda: PPOConfig(lr_floor_frac=1.5),
            lambda: PPOConfig(grad_clip_norm=0.0),
            lambda: PPOConfig(device="tpu"),
            lambda: PPOConfig(checkpoint_every=-1),
            lambda: EarlyStopConfig(eval_every=0),
            lambda: EarlyStopConfig(patience_evals=0),
            lambda: EarlyStopConfig(feasibility_tol=-0.1),
            lambda: PPOSplitConfig(folds=1),
            lambda: PPOSplitConfig(test_fold=5),
            lambda: PPOSplitConfig(val_fold=9),
            lambda: TrainPoolConfig(max_train_scenarios=0),
        ],
    )
    def test_dataclass_validation(self, factory: Any) -> None:
        with pytest.raises(PPOConfigError):
            factory()


class TestLadderRegistry:
    def test_kind_validated(self) -> None:
        with pytest.raises(PPOConfigError, match="kind must be one of"):
            LadderRung(name="x", kind="bandit")

    def test_trainable_requires_ppo(self) -> None:
        with pytest.raises(PPOConfigError, match="must be kind 'ppo'"):
            LadderRung(name="x", kind="guard", trainable=True)

    def test_trainable_requires_configs(self) -> None:
        with pytest.raises(PPOConfigError, match="must pin both"):
            LadderRung(name="x", kind="ppo", trainable=True, env_config="env.yaml")

    def test_duplicate_names_rejected(self) -> None:
        rungs = (
            LadderRung(name="a", kind="replay"),
            LadderRung(name="a", kind="guard"),
        )
        with pytest.raises(PPOConfigError, match="unique"):
            PPOExperimentConfig(name="x", ladder=rungs)

    def test_unknown_rung_key_rejected(self) -> None:
        with pytest.raises(PPOConfigError, match="unknown keys"):
            LadderRung.from_mapping("x", {"kind": "replay", "flavor": "vanilla"})

    def test_rung_lookup(self) -> None:
        cfg = load_ppo_config(_PPO_YAML)
        assert cfg.rung("full_ppo_zt_la").trainable
        with pytest.raises(PPOConfigError, match="unknown ladder rung"):
            cfg.rung("nonexistent")


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------


class TestAnnealedLR:
    def test_linear_then_floor(self) -> None:
        lr0 = 1.0e-3
        assert annealed_lr(lr0, 0, 100, 0.2) == pytest.approx(lr0)
        assert annealed_lr(lr0, 50, 100, 0.2) == pytest.approx(0.5 * lr0)
        # Beyond the floor point, the LR pins at f_min * lr0 (LOLLA line 11).
        assert annealed_lr(lr0, 90, 100, 0.2) == pytest.approx(0.2 * lr0)
        assert annealed_lr(lr0, 100, 100, 0.2) == pytest.approx(0.2 * lr0)


class TestComputeGAE:
    def test_matches_hand_reference(self) -> None:
        gamma, lam = 0.9, 0.8
        rewards = np.asarray([1.0, 0.5, 2.0])
        values = np.asarray([0.2, 0.4, 0.1])
        dones = np.asarray([0.0, 0.0, 0.0])
        last_value = 0.3
        d2 = 2.0 + gamma * last_value - 0.1
        d1 = 0.5 + gamma * 0.1 - 0.4
        d0 = 1.0 + gamma * 0.4 - 0.2
        a2 = d2
        a1 = d1 + gamma * lam * a2
        a0 = d0 + gamma * lam * a1
        adv, ret = compute_gae(rewards, values, dones, last_value, gamma=gamma, gae_lambda=lam)
        assert adv == pytest.approx([a0, a1, a2])
        assert ret == pytest.approx(adv + values)

    def test_done_masks_boundary_and_bootstrap(self) -> None:
        gamma, lam = 0.9, 0.8
        rewards = np.asarray([1.0, 2.0])
        values = np.asarray([0.5, 0.7])
        # Episode ends at t=0: no value flows across the boundary.
        adv, _ = compute_gae(
            rewards,
            values,
            np.asarray([1.0, 0.0]),
            last_value=100.0,
            gamma=gamma,
            gae_lambda=lam,
        )
        assert adv[0] == pytest.approx(1.0 - 0.5)
        # Terminal final step: last_value must be ignored entirely.
        adv2, _ = compute_gae(
            rewards,
            values,
            np.asarray([0.0, 1.0]),
            last_value=100.0,
            gamma=gamma,
            gae_lambda=lam,
        )
        assert adv2[1] == pytest.approx(2.0 - 0.7)

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(PPOTrainError, match="share length"):
            compute_gae(np.zeros(3), np.zeros(2), np.zeros(3), 0.0, gamma=0.9, gae_lambda=0.9)


def _info(
    *,
    rue_sched: float = 1.0,
    rue_good: float = 1.0,
    urllc_fail: bool = False,
    false_reject: bool = False,
    oscillation: float = 0.0,
) -> dict[str, Any]:
    return {
        "reward_breakdown": {
            "rue_sched": rue_sched,
            "rue_good": rue_good,
            "rue_waste": max(0.0, rue_sched - rue_good),
            "urllc_fail": urllc_fail,
            "false_reject": false_reject,
            "oscillation": oscillation,
        }
    }


class TestConstraintObservation:
    def test_exact_batch_rates(self) -> None:
        infos = [
            _info(rue_sched=1.0, rue_good=1.0),  # scheduled, decoded
            _info(rue_sched=1.0, rue_good=0.0, urllc_fail=True),  # scheduled, failed
            _info(rue_sched=0.0, rue_good=0.0),  # not scheduled (excluded)
            _info(false_reject=True, oscillation=0.4),
        ]
        cobs = constraint_observation_from_infos(infos)
        assert cobs.bler_mean == pytest.approx(1.0 / 3.0)
        assert cobs.urllc_tail_fail_rate == pytest.approx(1.0 / 4.0)
        assert cobs.false_reject_rate == pytest.approx(1.0 / 4.0)
        assert cobs.oscillation == pytest.approx(0.1)

    def test_no_scheduled_slots_is_zero_bler(self) -> None:
        cobs = constraint_observation_from_infos([_info(rue_sched=0.0, rue_good=0.0)])
        assert cobs.bler_mean == 0.0

    def test_empty_raises(self) -> None:
        with pytest.raises(PPOTrainError, match="non-empty"):
            constraint_observation_from_infos([])


class TestSubsampleScenarios:
    def _pool(self) -> tuple[list[str], list[str]]:
        ids, attacks = [], []
        for fam, count in (("null", 40), ("over_report", 30), ("harq_tamper", 20), ("rare", 2)):
            for i in range(count):
                ids.append(f"{fam}_{i:03d}")
                attacks.append(fam)
        return ids, attacks

    def test_none_returns_sorted_pool(self) -> None:
        ids, attacks = self._pool()
        out = subsample_scenarios(ids, attacks, max_scenarios=None, seed=0)
        assert out == sorted(ids)

    def test_budget_exact_and_stratified(self) -> None:
        ids, attacks = self._pool()
        out = subsample_scenarios(ids, attacks, max_scenarios=20, seed=0)
        assert len(out) == 20
        fams = {s.rsplit("_", 1)[0] for s in out}
        # Every family, including the honest null leg and the rare family.
        assert fams == {"null", "over_report", "harq_tamper", "rare"}

    def test_deterministic(self) -> None:
        ids, attacks = self._pool()
        a = subsample_scenarios(ids, attacks, max_scenarios=17, seed=3)
        b = subsample_scenarios(ids, attacks, max_scenarios=17, seed=3)
        c = subsample_scenarios(ids, attacks, max_scenarios=17, seed=4)
        assert a == b
        assert a != c

    def test_budget_below_family_count_raises(self) -> None:
        ids, attacks = self._pool()
        with pytest.raises(PPOTrainError, match="cannot cover"):
            subsample_scenarios(ids, attacks, max_scenarios=3, seed=0)

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(PPOTrainError, match="share length"):
            subsample_scenarios(["a"], [], max_scenarios=1, seed=0)


# ---------------------------------------------------------------------------
# Trainer (torch-gated; synthetic Sprint 7.2 scenarios, no LFS / no SALAD)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.env import DecodeOutcome, ScenarioReplay, ZTLAEnv, load_env_config  # noqa: E402
from ppo_zt_la.reward import ZTReward, load_reward_weights  # noqa: E402
from ppo_zt_la.train import train_ppo_zt_la  # noqa: E402

_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"
_REWARD_FIXED_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights_fixed.yaml"


def _make_columns(n: int = 24, *, seed: int = 0) -> dict[str, np.ndarray]:
    """Schema-1.4-shaped synthetic scenario (Sprint 7.2 test fixture)."""
    rng = np.random.default_rng(seed)
    per_layer = np.asarray(
        [
            f"{a:.3f},{b:.3f}"
            for a, b in zip(rng.uniform(5, 20, n), rng.uniform(5, 20, n), strict=True)
        ],
        dtype=object,
    )
    return {
        "sinr_true_db": rng.uniform(5, 20, n),
        "sinr_reconstructed_db_attacked": rng.uniform(5, 20, n),
        "cqi_attacked": rng.integers(1, 15, n).astype(np.float64),
        "ri_attacked": rng.integers(1, 4, n),
        "pmi_attacked": rng.integers(0, 8, n).astype(np.float64),
        "harq_feedback": rng.integers(0, 2, n),
        "bler_predicted": rng.uniform(0.0, 0.2, n),
        "mcs": rng.integers(0, 27, n),
        "num_allocated_re": rng.integers(100, 300, n),
        "olla_offset_db": rng.uniform(-2, 2, n),
        "salad_sinr_estimate_db": rng.uniform(5, 20, n),
        "urllc_packet_present": rng.integers(0, 2, n).astype(bool),
        "urllc_deadline_met": rng.integers(0, 2, n).astype(bool),
        "decoded": rng.integers(0, 2, n).astype(bool),
        "rank": rng.integers(1, 4, n),
        "num_prb": rng.integers(10, 50, n),
        "num_data_symbols": np.full(n, 12),
        "code_rate": rng.uniform(0.3, 0.9, n),
        "is_dl_slot": np.ones(n, dtype=bool),
        "scheduled_rank": rng.integers(1, 4, n),
        "precoder_mismatch_db": rng.uniform(0.0, 3.0, n),
        "per_layer_sinr_db_str": per_layer,
        "n_useful_layers": rng.integers(1, 4, n).astype(np.float64),
    }


class _StubScorer:
    def __init__(self, value: float = 0.3) -> None:
        self.value = float(value)

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        return np.full(int(np.asarray(feature_matrix).shape[0]), self.value, dtype=np.float64)


class _AnalyticDecode:
    """Deterministic analytic decode (no SALAD table)."""

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        return int(np.clip(int(sinr_db), 0, 27))

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        layers = np.asarray(per_layer_sinr_db, dtype=np.float64).reshape(-1)
        eff = float(np.min(layers)) if layers.size else 0.0
        bler = float(np.clip(1.0 / (1.0 + np.exp(eff - mcs)), 0.0, 1.0))
        return DecodeOutcome(bler=bler, decoded=bool(rng.random() >= bler), code_rate=0.5)


def _tiny_cfg(tmp_path: Path, **ppo_overrides: Any) -> PPOExperimentConfig:
    """A tiny experiment config extending the shipped YAML (YAML-only tuning)."""
    ppo = {
        "total_iterations": 4,
        "rollout_slots": 48,
        "minibatches": 2,
        "epochs": 1,
        "device": "cpu",
        "log_every": 1,
        "checkpoint_every": 2,
    }
    ppo.update(ppo_overrides)
    early = {"eval_every": 2, "n_eval_episodes": 1, "min_iterations": 0, "patience_evals": 10}
    child = tmp_path / "tiny_ppo.yaml"
    payload = {
        "extends": str(_PPO_YAML),
        "ppo": ppo,
        "early_stop": early,
        "model": {"hidden_dim": 8},
    }
    import yaml as _yaml

    child.write_text(_yaml.safe_dump(payload), encoding="utf-8")
    return load_ppo_config(child)


def _make_env(
    reward: ZTReward, *, scenarios: int = 2, n: int = 24, is_attacked: int = 0, seed: int = 7
) -> ZTLAEnv:
    replays = [
        ScenarioReplay.from_columns(
            _make_columns(n, seed=s),
            scenario_id=f"s{s}",
            window=10,
            is_attacked=np.full(n, is_attacked, dtype=np.int64),
        )
        for s in range(scenarios)
    ]
    return ZTLAEnv(
        replays,
        reward=reward,
        trust_scorer=_StubScorer(0.3),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=load_env_config(_ENV_YAML),
        decode_model=_AnalyticDecode(),
        seed=seed,
    )


def _run(
    tmp_path: Path,
    *,
    out_name: str,
    reward_yaml: Path = _REWARD_YAML,
    save: bool = True,
    resume: bool = False,
    cfg: PPOExperimentConfig | None = None,
    seed: int = 0,
) -> Any:
    cfg = cfg if cfg is not None else _tiny_cfg(tmp_path)
    reward = ZTReward(load_reward_weights(reward_yaml), RUEParams.boccuzzi_example())
    env = _make_env(reward, seed=7)
    eval_env = _make_env(reward, seed=11)
    return train_ppo_zt_la(
        cfg,
        env=env,
        eval_env=eval_env,
        reward=reward,
        variant="full_ppo_zt_la",
        seed=seed,
        output_dir=tmp_path / out_name,
        dataset_short_sha="testsha",
        git_commit="testcommit",
        save=save,
        resume=resume,
    )


class TestTrainer:
    def test_byte_identical_provenance_across_runs(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path)
        r1 = _run(tmp_path, out_name="a", cfg=cfg)
        r2 = _run(tmp_path, out_name="b", cfg=cfg)
        assert r1.provenance_path is not None and r2.provenance_path is not None
        assert (
            r1.provenance_path.read_bytes() == r2.provenance_path.read_bytes()
        ), "uninterrupted fixed-seed runs must emit byte-identical provenance"

    def test_seed_changes_provenance(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path)
        r1 = _run(tmp_path, out_name="a", cfg=cfg, seed=0)
        r2 = _run(tmp_path, out_name="c", cfg=cfg, seed=1)
        h1 = json.loads(r1.provenance_path.read_text())["history"]
        h2 = json.loads(r2.provenance_path.read_text())["history"]
        assert h1 != h2

    def test_checkpoint_reloads_with_frozen_normalizer(self, tmp_path: Path) -> None:
        from ppo_zt_la.actor_critic import ZTActorCritic

        result = _run(tmp_path, out_name="a")
        payload = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
        model = ZTActorCritic.from_checkpoint_payload(payload)
        assert model.obs_normalizer.n_observed > 0.0  # stats rode the state_dict
        assert "duals" in payload and "provenance" in payload
        prov = payload["provenance"]
        assert prov["variant"] == "full_ppo_zt_la"
        assert prov["oracle_mediated"] is True
        assert prov["lut_preserving"] is True

    def test_adaptive_duals_move_fixed_duals_do_not(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path)
        adaptive = _run(tmp_path, out_name="a", cfg=cfg, reward_yaml=_REWARD_YAML)
        fixed = _run(tmp_path, out_name="f", cfg=cfg, reward_yaml=_REWARD_FIXED_YAML)
        d_adaptive = adaptive.provenance["duals_final"]
        d_fixed = fixed.provenance["duals_final"]
        inits = {"lambda_b": 1.0, "lambda_u": 1.0, "lambda_f": 1.0, "lambda_o": 1.0}
        assert any(
            d_adaptive[k] != pytest.approx(v) for k, v in inits.items()
        ), "adaptive duals should move off init under observed constraints"
        for k, v in inits.items():
            assert d_fixed[k] == pytest.approx(v), "fixed-penalty duals must stay frozen"
        assert d_fixed["n_updates"] == adaptive.provenance["duals_final"]["n_updates"]

    def test_early_stop_engages(self, tmp_path: Path) -> None:
        # patience 1 with eval every iteration on a tiny run: the first
        # non-improving eval after min_iterations stops training.
        ppo = {
            "total_iterations": 30,
            "rollout_slots": 48,
            "minibatches": 2,
            "epochs": 1,
            "lr": 1.0e-30,  # effectively frozen policy (updates underflow)
            "device": "cpu",
            "log_every": 1,
            "checkpoint_every": 0,
        }
        early = {
            "eval_every": 1,
            "n_eval_episodes": 1,
            "min_iterations": 0,
            "patience_evals": 1,
        }
        child = tmp_path / "stop.yaml"
        import yaml as _yaml

        child.write_text(
            _yaml.safe_dump(
                {
                    "extends": str(_PPO_YAML),
                    "ppo": ppo,
                    "early_stop": early,
                    "model": {"hidden_dim": 8},
                }
            ),
            encoding="utf-8",
        )
        cfg = load_ppo_config(child)
        result = _run(tmp_path, out_name="a", cfg=cfg, save=False)
        assert result.stopped_early
        assert result.iterations_run < 30

    def test_lr_floor_respected_in_history(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path, total_iterations=4)
        result = _run(tmp_path, out_name="a", cfg=cfg, save=False)
        floor = cfg.ppo.lr * cfg.ppo.lr_floor_frac
        for entry in result.provenance["history"]:
            assert entry["lr"] >= floor - 1e-12

    def test_non_trainable_rung_refused(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path)
        reward = ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())
        env = _make_env(reward)
        with pytest.raises(PPOTrainError, match="not trainable"):
            train_ppo_zt_la(
                cfg,
                env=env,
                eval_env=env,
                reward=reward,
                variant="direct_mcs_ppo",
                save=False,
            )

    def test_resume_continues_to_completion(self, tmp_path: Path) -> None:
        # Run 1: stop mid-way (total_iterations 2, snapshot every iteration).
        cfg_short = _tiny_cfg(tmp_path, total_iterations=2, checkpoint_every=1)
        _run(tmp_path, out_name="r", cfg=cfg_short)
        # Run 2: same stem/output, longer horizon via a config that hashes
        # identically is impossible -- so resume under the SAME config and
        # confirm the snapshot short-circuits already-done iterations.
        result = _run(tmp_path, out_name="r", cfg=cfg_short, resume=True)
        assert result.provenance["resumed_from_iteration"] == 1
        assert result.iterations_run == 2  # nothing left to run
        assert result.checkpoint_path is not None and result.checkpoint_path.is_file()

    def test_resume_rejects_config_drift(self, tmp_path: Path) -> None:
        cfg_a = _tiny_cfg(tmp_path, total_iterations=2, checkpoint_every=1)
        _run(tmp_path, out_name="r", cfg=cfg_a)
        cfg_b = _tiny_cfg(tmp_path, total_iterations=3, checkpoint_every=1)
        with pytest.raises(PPOTrainError, match="hash mismatch"):
            _run(tmp_path, out_name="r", cfg=cfg_b, resume=True)
