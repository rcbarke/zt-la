"""Unit tests for the Sprint R1.3 DQN learner (:mod:`ppo_zt_la.dqn`).

Covers, per DEFENSE_PEER_REVIEW.md Sprint R1.3:

* **Shared env/reward/obs (the load-bearing invariant).**
  ``test_dqn_shares_env_reward_obs`` asserts the DQN path consumes the
  SAME classes and the SAME resolved configs as the PPO path: the
  ``dqn_run5.yaml`` fch rung pins byte-identical env / reward YAML
  surfaces to ``ppo_zt_la_run5.yaml``'s ``full_ppo_zt_la`` rung, the
  trainer consumes a plain :class:`ppo_zt_la.env.ZTLAEnv` +
  :class:`ppo_zt_la.reward.ZTReward` (no DQN wrapper class exists), the
  observation stream is bit-identical across learners, and the Lagrangian
  duals move through the same shared reward object (PPO dual cadence).
* **LUT-valid discrete actions.** ``test_dqn_discrete_action_in_lut_range``
  asserts every emitted MCS during DQN control is in ``[0, 27]`` and
  LUT-derived (the ``slot_outcome`` seam), and that the discrete->raw map
  keeps rank-cap / probe / hold nominal-off.
* **Diagnostics schema.** ``test_dqn_diagnostics_schema`` asserts the
  ``training_diagnostics.json`` carries ``convergence_iteration``,
  ``auc_learning_curve``, and the epsilon endpoint (the K5/K6 analogs),
  byte-stable.
* **Config surface / determinism / reload.** The same conventions the
  PPO trainer tests pin: unknown keys rejected, reserved model keys
  rejected, byte-identical provenance at a fixed seed, checkpoint reload
  through ``ZTQNetwork.from_checkpoint_payload`` with a frozen normalizer.

The torch-gated tests reuse the Sprint 7.2 synthetic-scenario fixtures
(no LFS archive, no SALAD table), mirroring ``tests/unit/test_zt_train.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PPO_YAML = _REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml"
_PPO_RUN5_YAML = _REPO_ROOT / "configs" / "ppo" / "ppo_zt_la_run5.yaml"
_DQN_RUN5_YAML = _REPO_ROOT / "configs" / "ppo" / "dqn_run5.yaml"
_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_ENV_FCH_YAML = _REPO_ROOT / "configs" / "ppo" / "env_fch.yaml"
_REWARD_FULL_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights_full.yaml"

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.dqn import (  # noqa: E402
    N_DISCRETE_ACTIONS,
    DQNConfig,
    DQNConfigError,
    DQNExperimentConfig,
    DQNTrainError,
    QNetworkConfig,
    ZTQNetwork,
    auc_learning_curve_from_eval_history,
    convergence_iteration_from_eval_history,
    discrete_action_table,
    epsilon_at,
    load_dqn_config,
    raw_action_for_index,
    train_dqn_zt_la,
)
from ppo_zt_la.env import DecodeOutcome, ScenarioReplay, ZTLAEnv, load_env_config  # noqa: E402
from ppo_zt_la.reward import ZTReward, load_reward_weights  # noqa: E402
from ppo_zt_la.train import load_ppo_config  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic Sprint 7.2 fixtures (parity with tests/unit/test_zt_train.py)
# ---------------------------------------------------------------------------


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


def _fch_columns(n: int, *, seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic non-sentinel Block-10 ``f_ch`` columns (R1.1 parity)."""
    rng = np.random.default_rng(1_000_003 + seed)
    return {
        "sinr_selectivity_std_db": rng.uniform(0.5, 6.0, n),
        "sinr_deep_fade_p10_db": rng.uniform(-5.0, 10.0, n),
        "sinr_freq_spread_db": rng.uniform(1.0, 12.0, n),
        "coherence_slot_corr": rng.uniform(0.2, 0.99, n),
        "sinr_time_delta_db": rng.uniform(-3.0, 3.0, n),
        "n_deep_fade_subcarriers": rng.integers(1, 12, n),
    }


class _StubScorer:
    def __init__(self, value: float = 0.3) -> None:
        self.value = float(value)

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        return np.full(int(np.asarray(feature_matrix).shape[0]), self.value, dtype=np.float64)


class _AnalyticDecode:
    """Deterministic analytic decode (no SALAD table); LUT clip to [0, 27]."""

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


def _make_env(
    reward: ZTReward,
    *,
    scenarios: int = 2,
    n: int = 24,
    is_attacked: int = 1,
    seed: int = 7,
    trust: float = 0.9,
) -> ZTLAEnv:
    """A tiny ZTLAEnv over synthetic scenarios (distrusted by default so
    non-nominal DQN actions exercise the counterfactual LUT decode path)."""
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
        trust_scorer=_StubScorer(trust),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=load_env_config(_ENV_YAML),
        decode_model=_AnalyticDecode(),
        seed=seed,
    )


def _tiny_cfg(tmp_path: Path, **dqn_overrides: Any) -> DQNExperimentConfig:
    """A tiny experiment config extending the shipped YAML (YAML-only tuning)."""
    dqn = {
        "total_iterations": 3,
        "rollout_slots": 48,
        "buffer_size": 512,
        "batch_size": 16,
        "train_steps_per_iteration": 4,
        "epsilon_decay_iterations": 2,
        "target_sync_every": 2,
        "device": "cpu",
        "log_every": 1,
    }
    dqn.update(dqn_overrides)
    early = {"eval_every": 1, "n_eval_episodes": 1, "min_iterations": 0, "patience_evals": 10}
    child = tmp_path / "tiny_dqn.yaml"
    payload = {
        "extends": str(_DQN_RUN5_YAML),
        "dqn": dqn,
        "early_stop": early,
        "model": {"hidden_dim": 8},
    }
    import yaml as _yaml

    child.write_text(_yaml.safe_dump(payload), encoding="utf-8")
    return load_dqn_config(child)


def _run(
    tmp_path: Path,
    *,
    out_name: str,
    save: bool = True,
    cfg: DQNExperimentConfig | None = None,
    seed: int = 0,
    variant: str = "dqn_zt_la",
) -> Any:
    cfg = cfg if cfg is not None else _tiny_cfg(tmp_path)
    reward = ZTReward(load_reward_weights(_REWARD_FULL_YAML), RUEParams.boccuzzi_example())
    env = _make_env(reward, seed=7)
    eval_env = _make_env(reward, seed=11)
    return train_dqn_zt_la(
        cfg,
        env=env,
        eval_env=eval_env,
        reward=reward,
        variant=variant,
        seed=seed,
        output_dir=tmp_path / out_name,
        dataset_short_sha="testsha",
        git_commit="testcommit",
        save=save,
    )


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------


class TestConfigSurface:
    def test_shipped_yaml_round_trips(self) -> None:
        cfg = load_dqn_config(_DQN_RUN5_YAML)
        assert cfg.name == "dqn_run5"
        assert [r.name for r in cfg.ladder] == ["dqn_zt_la", "dqn_zt_la_fch"]
        # Runnable with include_fch both false and true (the R1.3 pin).
        assert cfg.rung("dqn_zt_la").env_config == "env.yaml"
        assert cfg.rung("dqn_zt_la_fch").env_config == "env_fch.yaml"
        assert load_env_config(_ENV_YAML).observation.include_fch is False
        assert load_env_config(_ENV_FCH_YAML).observation.include_fch is True

    def test_shared_sections_match_run5(self) -> None:
        """split / train_pool / early_stop mirror the PPO Run-5 surface."""
        dqn_cfg = load_dqn_config(_DQN_RUN5_YAML)
        ppo_cfg = load_ppo_config(_PPO_RUN5_YAML)
        assert dqn_cfg.split == ppo_cfg.split
        assert dqn_cfg.train_pool == ppo_cfg.train_pool
        assert dqn_cfg.early_stop == ppo_cfg.early_stop

    def test_unknown_top_level_section_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text(f"extends: {_DQN_RUN5_YAML}\nnot_a_section: {{}}\n", encoding="utf-8")
        with pytest.raises(DQNConfigError, match="unknown top-level"):
            load_dqn_config(bad)

    def test_unknown_dqn_key_rejected(self) -> None:
        with pytest.raises(DQNConfigError, match="unknown dqn config keys"):
            DQNConfig.from_mapping({"learning_rate": 1e-3})

    def test_reserved_model_keys_rejected(self) -> None:
        with pytest.raises(DQNConfigError, match="obs_dim"):
            DQNExperimentConfig(name="x", model={"obs_dim": 46})
        with pytest.raises(DQNConfigError, match="init_seed"):
            DQNExperimentConfig(name="x", model={"init_seed": 3})

    def test_config_hash_stable_and_sensitive(self, tmp_path: Path) -> None:
        a = load_dqn_config(_DQN_RUN5_YAML)
        b = load_dqn_config(_DQN_RUN5_YAML)
        assert a.config_hash() == b.config_hash()
        child = tmp_path / "child.yaml"
        child.write_text(f"extends: {_DQN_RUN5_YAML}\ndqn:\n  gamma: 0.98\n", encoding="utf-8")
        assert load_dqn_config(child).config_hash() != a.config_hash()

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: DQNConfig(total_iterations=0),
            lambda: DQNConfig(batch_size=64, buffer_size=32),
            lambda: DQNConfig(gamma=0.0),
            lambda: DQNConfig(lr=-1.0),
            lambda: DQNConfig(epsilon_start=1.5),
            lambda: DQNConfig(epsilon_start=0.1, epsilon_final=0.5),
            lambda: DQNConfig(grad_clip_norm=0.0),
            lambda: DQNConfig(device="tpu"),
            lambda: QNetworkConfig(obs_dim=0),
            lambda: QNetworkConfig(obs_dim=8, activation="mish"),
        ],
    )
    def test_invalid_knobs_rejected(self, factory: Any) -> None:
        with pytest.raises(DQNConfigError):
            factory()


# ---------------------------------------------------------------------------
# Pure math (epsilon schedule + K5/K6 diagnostics)
# ---------------------------------------------------------------------------


class TestPureMath:
    def test_epsilon_schedule_endpoints_and_floor(self) -> None:
        assert epsilon_at(0, start=1.0, final=0.05, decay_iterations=100) == pytest.approx(1.0)
        assert epsilon_at(50, start=1.0, final=0.05, decay_iterations=100) == pytest.approx(0.525)
        assert epsilon_at(100, start=1.0, final=0.05, decay_iterations=100) == pytest.approx(0.05)
        # Flat past the decay horizon (the exploration floor).
        assert epsilon_at(10_000, start=1.0, final=0.05, decay_iterations=100) == pytest.approx(
            0.05
        )

    def test_convergence_iteration_detects_first_feasible(self) -> None:
        hist = [
            {"iteration": 19, "objective": 0.1, "feasible": False},
            {"iteration": 39, "objective": 0.2, "feasible": True},
            {"iteration": 59, "objective": 0.3, "feasible": True},
        ]
        assert convergence_iteration_from_eval_history(hist) == 39

    def test_convergence_iteration_none_when_never_feasible(self) -> None:
        hist = [{"iteration": 19, "objective": 0.1, "feasible": False}]
        assert convergence_iteration_from_eval_history(hist) is None
        assert convergence_iteration_from_eval_history([]) is None

    def test_auc_learning_curve_matches_hand_computed(self) -> None:
        hist = [
            {"iteration": 0, "objective": 0.0},
            {"iteration": 10, "objective": 1.0},
            {"iteration": 20, "objective": 1.0},
        ]
        # Trapezoids: 0.5*(0+1)*10 + 0.5*(1+1)*10 = 15; span 20 -> 0.75.
        assert auc_learning_curve_from_eval_history(hist) == pytest.approx(0.75)
        assert auc_learning_curve_from_eval_history([{"iteration": 5, "objective": 0.4}]) == (
            pytest.approx(0.4)
        )
        assert auc_learning_curve_from_eval_history([]) is None

    def test_auc_rejects_nonmonotone_iterations(self) -> None:
        hist = [
            {"iteration": 10, "objective": 0.0},
            {"iteration": 10, "objective": 1.0},
        ]
        with pytest.raises(DQNTrainError, match="strictly increasing"):
            auc_learning_curve_from_eval_history(hist)


# ---------------------------------------------------------------------------
# Shared env / reward / obs (the load-bearing R1.3 invariant)
# ---------------------------------------------------------------------------


class TestSharedSurface:
    def test_dqn_shares_env_reward_obs(self, tmp_path: Path) -> None:
        """The DQN env/reward/obs are the SAME classes/configs as PPO's."""
        # (1) Config identity: the fch rung pins the exact env / reward
        # YAML surfaces the PPO Run-5 full rung pins.
        dqn_cfg = load_dqn_config(_DQN_RUN5_YAML)
        ppo_cfg = load_ppo_config(_PPO_RUN5_YAML)
        ppo_full = ppo_cfg.rung("full_ppo_zt_la")
        dqn_fch = dqn_cfg.rung("dqn_zt_la_fch")
        assert dqn_fch.env_config == ppo_full.env_config == "env_fch.yaml"
        assert dqn_fch.reward_config == ppo_full.reward_config == "reward_weights_full.yaml"

        # (2) Class identity: the trainer consumes a plain ZTLAEnv +
        # ZTReward -- no DQN-specific env or reward subclass exists.
        reward = ZTReward(load_reward_weights(_REWARD_FULL_YAML), RUEParams.boccuzzi_example())
        env = _make_env(reward, seed=7)
        assert type(env) is ZTLAEnv
        assert type(reward) is ZTReward

        # (3) Observation identity: two identically-constructed envs (one
        # for each learner) emit bit-identical observation streams under
        # identical action sequences -- the observation is a property of
        # the shared env, not of the learner.
        env_ppo_view = _make_env(reward, seed=7)
        obs_a, _ = env.reset()
        obs_b, _ = env_ppo_view.reset()
        np.testing.assert_array_equal(obs_a, obs_b)
        nominal = np.zeros(4, dtype=np.float64)
        step_a = env.step(nominal)
        step_b = env_ppo_view.step(nominal)
        np.testing.assert_array_equal(step_a[0], step_b[0])
        assert step_a[1] == step_b[1]

        # (4) Lagrangian identity: the trainer moves the SAME shared
        # ZTReward duals (PPO dual cadence: once per iteration) -- train
        # directly on the reward object the envs above were built with.
        n_updates_before = float(reward.duals.as_dict()["n_updates"])
        result = train_dqn_zt_la(
            _tiny_cfg(tmp_path),
            env=env,
            eval_env=env_ppo_view,
            reward=reward,
            variant="dqn_zt_la",
            seed=0,
            output_dir=tmp_path / "shared",
            save=False,
        )
        n_updates_after = float(reward.duals.as_dict()["n_updates"])
        assert n_updates_after == n_updates_before + float(result.iterations_run)

    def test_obs_width_matches_env_including_fch_flag(self) -> None:
        """The Q-net binds env.observation_space width for both surfaces."""
        base = load_env_config(_ENV_YAML)
        fch = load_env_config(_ENV_FCH_YAML)
        from ppo_zt_la.env import _obs_width

        assert _obs_width(fch.observation) == _obs_width(base.observation) + 6
        model = ZTQNetwork(QNetworkConfig(obs_dim=_obs_width(fch.observation), hidden_dim=8))
        assert model.config.obs_dim == _obs_width(fch.observation)
        assert model.config.n_actions == N_DISCRETE_ACTIONS


# ---------------------------------------------------------------------------
# Discrete action map (LUT-valid MCS in [0, 27])
# ---------------------------------------------------------------------------


class TestDiscreteActionMap:
    def test_table_shape_and_nominal_off_components(self) -> None:
        table = discrete_action_table()
        assert table.shape == (N_DISCRETE_ACTIONS, 4)
        assert N_DISCRETE_ACTIONS == 28
        # delta_ZT levels span the raw residual box, one per LUT row.
        assert table[0, 0] == pytest.approx(-1.0)
        assert table[-1, 0] == pytest.approx(1.0)
        assert np.all(np.diff(table[:, 0]) > 0.0)
        # Rank-cap / probe / hold pinned nominal-off (strict > 0 gates).
        np.testing.assert_array_equal(table[:, 1:], np.zeros((N_DISCRETE_ACTIONS, 3)))

    def test_raw_action_index_bounds(self) -> None:
        assert raw_action_for_index(0).shape == (4,)
        with pytest.raises(DQNTrainError, match="discrete action index"):
            raw_action_for_index(N_DISCRETE_ACTIONS)
        with pytest.raises(DQNTrainError, match="discrete action index"):
            raw_action_for_index(-1)

    def test_dqn_discrete_action_in_lut_range(self) -> None:
        """Every emitted MCS under every discrete action is LUT-valid."""
        reward = ZTReward(load_reward_weights(_REWARD_FULL_YAML), RUEParams.boccuzzi_example())
        env = _make_env(reward, scenarios=1, n=N_DISCRETE_ACTIONS + 2, seed=3, trust=0.9)
        table = discrete_action_table()
        env.reset()
        for idx in range(N_DISCRETE_ACTIONS):
            _obs, _rew, terminated, truncated, info = env.step(table[idx])
            mcs = int(info["slot_outcome"]["mcs"])
            assert 0 <= mcs <= 27
            # The residual decodes within the z_t-bounded authority budget;
            # the action never bypasses the LUT (delta only, no raw MCS).
            assert abs(float(info["delta_zt_db"])) <= 4.0 + 1e-9
            assert int(info["rank_cap"]) >= 1
            assert not info["probe"] and not info["hold"]
            assert not (terminated or truncated)

    def test_greedy_action_index_in_range(self) -> None:
        model = ZTQNetwork(QNetworkConfig(obs_dim=6, hidden_dim=8))
        idx = model.greedy_action_index(np.zeros(6, dtype=np.float32))
        assert 0 <= idx < N_DISCRETE_ACTIONS


# ---------------------------------------------------------------------------
# Trainer (torch-gated; synthetic scenarios, no LFS / no SALAD)
# ---------------------------------------------------------------------------


class TestTrainer:
    def test_smoke_train_runs_and_reports(self, tmp_path: Path) -> None:
        result = _run(tmp_path, out_name="smoke", save=False)
        assert result.iterations_run == 3
        assert result.provenance["learner"] == "dqn"
        assert result.provenance["lut_preserving"] is True
        assert result.provenance["n_actions"] == N_DISCRETE_ACTIONS
        assert result.oracle_mediated is True
        # Best-checkpoint selection saw every eval (eval_every=1).
        assert len(result.provenance["eval_history"]) == 3

    def test_unregistered_variant_refused(self, tmp_path: Path) -> None:
        with pytest.raises(DQNConfigError, match="unknown dqn ladder rung"):
            _run(tmp_path, out_name="bad", save=False, variant="not_a_rung")

    def test_non_cpu_device_refused(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path, device="cuda")
        with pytest.raises(DQNTrainError, match="CPU"):
            _run(tmp_path, out_name="gpu", save=False, cfg=cfg)

    def test_dqn_diagnostics_schema(self, tmp_path: Path) -> None:
        """The K5/K6-analog diagnostics artifact (R1.3 acceptance)."""
        result = _run(tmp_path, out_name="diag", save=True)
        path = result.diagnostics_path
        assert path is not None and path.is_file()
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        # The three R1.3-pinned keys (K5/K6 analogs).
        assert "convergence_iteration" in payload
        assert "auc_learning_curve" in payload
        assert "epsilon_final" in payload
        # Epsilon endpoint: decay_iterations=2 within a 3-iteration run,
        # so the endpoint sits at the configured floor.
        assert payload["epsilon_final"] == pytest.approx(0.05)
        assert payload["learner"] == "dqn"
        assert payload["n_evals"] == len(result.provenance["eval_history"])
        # Byte-stable JSON contract: sorted keys, indent 2, trailing newline.
        assert raw == json.dumps(payload, sort_keys=True, indent=2) + "\n"
        # Consistency with the pure diagnostics functions.
        assert payload["convergence_iteration"] == convergence_iteration_from_eval_history(
            result.provenance["eval_history"]
        )

    def test_provenance_byte_identical_at_fixed_seed(self, tmp_path: Path) -> None:
        a = _run(tmp_path, out_name="rep_a", save=True, seed=3)
        b = _run(tmp_path, out_name="rep_b", save=True, seed=3)
        assert a.provenance_path is not None and b.provenance_path is not None
        assert a.provenance_path.read_bytes() == b.provenance_path.read_bytes()
        assert a.diagnostics_path is not None and b.diagnostics_path is not None
        assert a.diagnostics_path.read_bytes() == b.diagnostics_path.read_bytes()

    def test_checkpoint_reloads_with_frozen_normalizer(self, tmp_path: Path) -> None:
        result = _run(tmp_path, out_name="reload", save=True)
        assert result.checkpoint_path is not None
        payload = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
        model = ZTQNetwork.from_checkpoint_payload(payload)
        assert bool(model.obs_normalizer.frozen.item()) is True
        assert model.obs_normalizer.n_observed > 0
        # Greedy action is a pure function of the reloaded weights.
        obs = np.zeros(model.config.obs_dim, dtype=np.float32)
        assert model.greedy_action_index(obs) == model.greedy_action_index(obs)
        # The payload refuses to load through a mismatched learner tag.
        bad = dict(payload)
        bad["learner"] = "ppo"
        with pytest.raises(DQNTrainError, match="not 'dqn'"):
            ZTQNetwork.from_checkpoint_payload(bad)

    def test_fch_rung_trains_on_widened_observation(self, tmp_path: Path) -> None:
        """include_fch=true end-to-end: env width +6, trainer binds it."""
        reward = ZTReward(load_reward_weights(_REWARD_FULL_YAML), RUEParams.boccuzzi_example())
        replays = [
            ScenarioReplay.from_columns(
                {**_make_columns(24, seed=s), **_fch_columns(24, seed=s)},
                scenario_id=f"s{s}",
                window=10,
                is_attacked=np.full(24, 1, dtype=np.int64),
            )
            for s in range(2)
        ]
        env_cfg = load_env_config(_ENV_FCH_YAML)
        make = lambda seed: ZTLAEnv(  # noqa: E731
            replays,
            reward=reward,
            trust_scorer=_StubScorer(0.9),
            theta_trust=0.5,
            rue_params=RUEParams.boccuzzi_example(),
            cfg=env_cfg,
            decode_model=_AnalyticDecode(),
            seed=seed,
        )
        env, eval_env = make(7), make(11)
        base_width = int(_make_env(reward).observation_space.shape[0])
        assert int(env.observation_space.shape[0]) == base_width + 6
        result = train_dqn_zt_la(
            _tiny_cfg(tmp_path),
            env=env,
            eval_env=eval_env,
            reward=reward,
            variant="dqn_zt_la_fch",
            seed=0,
            output_dir=tmp_path / "fch",
            save=False,
        )
        assert result.provenance["obs_dim"] == base_width + 6
