"""Unit tests for Sprint R2.2 -- training-diagnostics KPIs (K5, K6).

Covers, per DEFENSE_PEER_REVIEW.md Sprint R2.2:

* **K5 closed form.** ``test_entropy_matches_closed_form`` pins the
  diagonal-Gaussian differential entropy against the hand formula
  ``D * 0.5 * ln(2 pi e) + sum_i ln(sigma_i)`` on a fixed ``ln sigma``
  vector, and against torch's ``Normal(...).entropy().sum()`` on the
  same values (the surface the PPO entropy bonus optimizes).
* **K6 convergence detection.** ``test_convergence_iteration_detects_feasible_run``
  exercises a synthetic feasibility log (first-feasible, never-feasible,
  empty) plus the AUC hand-computed value and its non-monotone fail-loud.
* **Cross-learner schema.** ``test_diagnostics_schema_matches_across_learners``
  runs a 1-iteration-scale smoke train of BOTH trainers (PPO and DQN) on
  the Sprint 7.2 synthetic fixtures and asserts the two emitted
  ``training_diagnostics.json`` files carry an identical key set, both
  validate against the pinned schema, and each learner populates its own
  K5 slot (entropy for PPO, epsilon endpoint for DQN) with the other
  ``null``.

Pure tests are torch-free; the trainer smokes are torch-gated with the
same synthetic-scenario fixtures as ``tests/unit/test_zt_train.py`` /
``tests/unit/test_dqn_learner.py`` (no LFS archive, no SALAD table).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ppo_zt_la.diagnostics import (
    DIAGNOSTICS_SCHEMA_VERSION,
    TRAINING_DIAGNOSTICS_KEYS,
    TrainingDiagnosticsError,
    auc_learning_curve_from_eval_history,
    build_training_diagnostics,
    convergence_iteration_from_eval_history,
    policy_action_entropy_from_log_std,
    validate_training_diagnostics,
    write_training_diagnostics,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PPO_YAML = _REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml"
_DQN_RUN5_YAML = _REPO_ROOT / "configs" / "ppo" / "dqn_run5.yaml"
_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights_full.yaml"


# ---------------------------------------------------------------------------
# K5 -- policy action entropy (pure, torch-free closed-form checks)
# ---------------------------------------------------------------------------


class TestPolicyActionEntropy:
    def test_entropy_matches_closed_form(self) -> None:
        """The R2.2 acceptance pin: entropy matches the hand formula."""
        log_std = [-0.5, -0.5, -0.5, -0.5]
        expected = 4 * (0.5 * (1.0 + math.log(2.0 * math.pi))) + sum(log_std)
        assert policy_action_entropy_from_log_std(log_std) == pytest.approx(expected, abs=1e-12)

    def test_entropy_unit_variance_reference(self) -> None:
        # sigma = 1 per component: H = D * 0.5 * ln(2 pi e).
        d = 3
        expected = d * 0.5 * math.log(2.0 * math.pi * math.e)
        assert policy_action_entropy_from_log_std([0.0] * d) == pytest.approx(expected, abs=1e-12)

    def test_entropy_matches_torch_normal(self) -> None:
        torch = pytest.importorskip("torch")
        log_std = torch.tensor([-0.5, 0.25, -1.0, 0.0], dtype=torch.float64)
        ref = float(
            torch.distributions.Normal(torch.zeros_like(log_std), log_std.exp()).entropy().sum()
        )
        ours = policy_action_entropy_from_log_std([float(v) for v in log_std.tolist()])
        assert ours == pytest.approx(ref, abs=1e-10)

    def test_entropy_rejects_empty_and_nonfinite(self) -> None:
        with pytest.raises(TrainingDiagnosticsError, match="non-empty"):
            policy_action_entropy_from_log_std([])
        with pytest.raises(TrainingDiagnosticsError, match="not finite"):
            policy_action_entropy_from_log_std([0.0, float("nan")])
        with pytest.raises(TrainingDiagnosticsError, match="not finite"):
            policy_action_entropy_from_log_std([float("inf")])


# ---------------------------------------------------------------------------
# K6 -- convergence iteration + learning-curve AUC (pure)
# ---------------------------------------------------------------------------


class TestConvergenceAndAuc:
    def test_convergence_iteration_detects_feasible_run(self) -> None:
        """The R2.2 acceptance pin: convergence detection is correct."""
        hist = [
            {"iteration": 1, "objective": 0.10, "feasible": False},
            {"iteration": 3, "objective": 0.20, "feasible": True},
            {"iteration": 5, "objective": 0.15, "feasible": False},
            {"iteration": 7, "objective": 0.30, "feasible": True},
        ]
        # First feasible-and-recorded eval wins; later infeasibility does
        # not retract it (feasible-and-stays is adjudicated by selection).
        assert convergence_iteration_from_eval_history(hist) == 3

    def test_convergence_iteration_none_when_never_feasible(self) -> None:
        hist = [{"iteration": 0, "objective": 0.1, "feasible": False}]
        assert convergence_iteration_from_eval_history(hist) is None
        assert convergence_iteration_from_eval_history([]) is None

    def test_auc_matches_hand_computed(self) -> None:
        hist = [
            {"iteration": 0, "objective": 0.0},
            {"iteration": 10, "objective": 1.0},
            {"iteration": 20, "objective": 1.0},
        ]
        # Trapezoids: 0.5*(0+1)*10 + 0.5*(1+1)*10 = 15; span 20 -> 0.75.
        assert auc_learning_curve_from_eval_history(hist) == pytest.approx(0.75)
        single = [{"iteration": 4, "objective": 0.6}]
        assert auc_learning_curve_from_eval_history(single) == pytest.approx(0.6)
        assert auc_learning_curve_from_eval_history([]) is None

    def test_auc_rejects_nonmonotone_iterations(self) -> None:
        hist = [
            {"iteration": 10, "objective": 0.0},
            {"iteration": 10, "objective": 1.0},
        ]
        with pytest.raises(TrainingDiagnosticsError, match="strictly increasing"):
            auc_learning_curve_from_eval_history(hist)

    def test_dqn_wrappers_delegate_and_translate(self) -> None:
        """The R1.3 public names still work and keep DQNTrainError."""
        pytest.importorskip("torch")
        from ppo_zt_la import dqn as dqn_mod

        hist = [
            {"iteration": 0, "objective": 0.0, "feasible": False},
            {"iteration": 2, "objective": 1.0, "feasible": True},
        ]
        assert dqn_mod.convergence_iteration_from_eval_history(hist) == 2
        assert dqn_mod.auc_learning_curve_from_eval_history(hist) == pytest.approx(0.5)
        bad = [{"iteration": 5, "objective": 0.0}, {"iteration": 5, "objective": 1.0}]
        with pytest.raises(dqn_mod.DQNTrainError, match="strictly increasing"):
            dqn_mod.auc_learning_curve_from_eval_history(bad)


# ---------------------------------------------------------------------------
# The unified payload (builder + validator + byte-stable writer)
# ---------------------------------------------------------------------------


def _payload(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "task": "ppo_zt_la_train",
        "learner": "ppo",
        "name": "unit",
        "variant": "full_ppo_zt_la",
        "seed": 0,
        "eval_history": [
            {"iteration": 1, "objective": 0.4, "feasible": False},
            {"iteration": 3, "objective": 0.6, "feasible": True},
        ],
        "best": {"iteration": 3, "objective": 0.6, "feasible": True, "violation": 0.0},
        "iterations_run": 4,
        "metric_precision": 8,
        "policy_action_entropy": 1.234,
    }
    kwargs.update(overrides)
    return build_training_diagnostics(**kwargs)


class TestUnifiedPayload:
    def test_builder_emits_pinned_key_set(self) -> None:
        payload = _payload()
        assert tuple(sorted(payload.keys())) == TRAINING_DIAGNOSTICS_KEYS
        assert payload["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
        assert payload["convergence_iteration"] == 3
        assert payload["auc_learning_curve"] == pytest.approx(0.5)
        assert payload["n_evals"] == 2
        assert payload["epsilon_final"] is None

    def test_exactly_one_k5_field_enforced(self) -> None:
        with pytest.raises(TrainingDiagnosticsError, match="exactly one"):
            _payload(policy_action_entropy=None)  # neither populated
        with pytest.raises(TrainingDiagnosticsError, match="exactly one"):
            _payload(epsilon_final=0.05)  # both populated

    def test_validator_rejects_key_drift(self) -> None:
        payload = _payload()
        missing = dict(payload)
        missing.pop("auc_learning_curve")
        with pytest.raises(TrainingDiagnosticsError, match="missing=\\['auc_learning_curve'\\]"):
            validate_training_diagnostics(missing)
        extra = dict(payload)
        extra["learner_private"] = 1
        with pytest.raises(TrainingDiagnosticsError, match="extra=\\['learner_private'\\]"):
            validate_training_diagnostics(extra)

    def test_validator_rejects_impossible_convergence(self) -> None:
        payload = _payload()
        payload["n_evals"] = 0
        with pytest.raises(TrainingDiagnosticsError, match="impossible with n_evals=0"):
            validate_training_diagnostics(payload)

    def test_writer_is_byte_stable(self, tmp_path: Path) -> None:
        payload = _payload()
        p1 = write_training_diagnostics(tmp_path / "a.json", payload)
        p2 = write_training_diagnostics(tmp_path / "b.json", payload)
        raw = p1.read_bytes()
        assert raw == p2.read_bytes()
        text = raw.decode("utf-8")
        assert text.endswith("\n")
        assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"

    def test_writer_refuses_invalid_payload(self, tmp_path: Path) -> None:
        payload = _payload()
        payload.pop("best")
        with pytest.raises(TrainingDiagnosticsError):
            write_training_diagnostics(tmp_path / "bad.json", payload)
        assert not (tmp_path / "bad.json").exists()


# ---------------------------------------------------------------------------
# Cross-learner smoke: both trainers emit the identical schema
# (torch-gated; Sprint 7.2 synthetic fixtures, no LFS archive)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.dqn import load_dqn_config, train_dqn_zt_la  # noqa: E402
from ppo_zt_la.env import DecodeOutcome, ScenarioReplay, ZTLAEnv, load_env_config  # noqa: E402
from ppo_zt_la.reward import ZTReward, load_reward_weights  # noqa: E402
from ppo_zt_la.train import load_ppo_config, train_ppo_zt_la  # noqa: E402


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


def _make_env(reward: ZTReward, *, seed: int) -> ZTLAEnv:
    replays = [
        ScenarioReplay.from_columns(
            _make_columns(24, seed=s),
            scenario_id=f"s{s}",
            window=10,
            is_attacked=np.zeros(24, dtype=np.int64),
        )
        for s in range(2)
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


def _tiny_ppo_cfg(tmp_path: Path) -> Any:
    import yaml as _yaml

    child = tmp_path / "tiny_ppo.yaml"
    child.write_text(
        _yaml.safe_dump(
            {
                "extends": str(_PPO_YAML),
                "ppo": {
                    "total_iterations": 2,
                    "rollout_slots": 48,
                    "minibatches": 2,
                    "epochs": 1,
                    "device": "cpu",
                    "log_every": 1,
                    "checkpoint_every": 0,
                },
                "early_stop": {
                    "eval_every": 1,
                    "n_eval_episodes": 1,
                    "min_iterations": 0,
                    "patience_evals": 10,
                },
                "model": {"hidden_dim": 8},
            }
        ),
        encoding="utf-8",
    )
    return load_ppo_config(child)


def _tiny_dqn_cfg(tmp_path: Path) -> Any:
    import yaml as _yaml

    child = tmp_path / "tiny_dqn.yaml"
    child.write_text(
        _yaml.safe_dump(
            {
                "extends": str(_DQN_RUN5_YAML),
                "dqn": {
                    "total_iterations": 2,
                    "rollout_slots": 48,
                    "buffer_size": 512,
                    "batch_size": 16,
                    "train_steps_per_iteration": 2,
                    "epsilon_decay_iterations": 2,
                    "target_sync_every": 2,
                    "device": "cpu",
                    "log_every": 1,
                },
                "early_stop": {
                    "eval_every": 1,
                    "n_eval_episodes": 1,
                    "min_iterations": 0,
                    "patience_evals": 10,
                },
                "model": {"hidden_dim": 8},
            }
        ),
        encoding="utf-8",
    )
    return load_dqn_config(child)


def _run_ppo(tmp_path: Path, *, out_name: str, seed: int = 0) -> Any:
    cfg = _tiny_ppo_cfg(tmp_path)
    reward = ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())
    return train_ppo_zt_la(
        cfg,
        env=_make_env(reward, seed=7),
        eval_env=_make_env(reward, seed=11),
        reward=reward,
        variant="full_ppo_zt_la",
        seed=seed,
        output_dir=tmp_path / out_name,
        dataset_short_sha="testsha",
        git_commit="testcommit",
        save=True,
    )


def _run_dqn(tmp_path: Path, *, out_name: str, seed: int = 0) -> Any:
    cfg = _tiny_dqn_cfg(tmp_path)
    reward = ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())
    return train_dqn_zt_la(
        cfg,
        env=_make_env(reward, seed=7),
        eval_env=_make_env(reward, seed=11),
        reward=reward,
        variant="dqn_zt_la",
        seed=seed,
        output_dir=tmp_path / out_name,
        dataset_short_sha="testsha",
        git_commit="testcommit",
        save=True,
    )


class TestCrossLearnerSchema:
    def test_diagnostics_schema_matches_across_learners(self, tmp_path: Path) -> None:
        """The R2.2 acceptance pin: PPO and DQN emit an identical key set."""
        ppo_result = _run_ppo(tmp_path, out_name="ppo")
        dqn_result = _run_dqn(tmp_path, out_name="dqn")

        assert ppo_result.diagnostics_path is not None
        assert dqn_result.diagnostics_path is not None
        ppo_payload = json.loads(ppo_result.diagnostics_path.read_text(encoding="utf-8"))
        dqn_payload = json.loads(dqn_result.diagnostics_path.read_text(encoding="utf-8"))

        # Identical key set, both matching the pinned schema.
        assert sorted(ppo_payload.keys()) == sorted(dqn_payload.keys())
        assert tuple(sorted(ppo_payload.keys())) == TRAINING_DIAGNOSTICS_KEYS
        validate_training_diagnostics(ppo_payload)
        validate_training_diagnostics(dqn_payload)

        # Each learner fills its own K5 slot; the other rides as null.
        assert isinstance(ppo_payload["policy_action_entropy"], float)
        assert ppo_payload["epsilon_final"] is None
        assert isinstance(dqn_payload["epsilon_final"], float)
        assert dqn_payload["policy_action_entropy"] is None
        assert ppo_payload["learner"] == "ppo"
        assert dqn_payload["learner"] == "dqn"

    def test_ppo_diagnostics_file_is_byte_stable_and_named(self, tmp_path: Path) -> None:
        a = _run_ppo(tmp_path, out_name="rep_a", seed=3)
        b = _run_ppo(tmp_path, out_name="rep_b", seed=3)
        assert a.diagnostics_path is not None and b.diagnostics_path is not None
        assert a.diagnostics_path.name.endswith(".training_diagnostics.json")
        assert a.diagnostics_path.read_bytes() == b.diagnostics_path.read_bytes()
        raw = a.diagnostics_path.read_text(encoding="utf-8")
        assert raw == json.dumps(json.loads(raw), sort_keys=True, indent=2) + "\n"

    def test_ppo_entropy_matches_checkpoint_log_std(self, tmp_path: Path) -> None:
        """K5 is the entropy of the *selected checkpoint's* clamped head."""
        from ppo_zt_la.actor_critic import ZTActorCritic

        result = _run_ppo(tmp_path, out_name="k5")
        payload = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
        model = ZTActorCritic.from_checkpoint_payload(payload)
        clamped = torch.clamp(
            model.policy_head.log_std,
            min=float(model.config.log_std_min),
            max=float(model.config.log_std_max),
        )
        expected = policy_action_entropy_from_log_std([float(v) for v in clamped.tolist()])
        prec = int(result.provenance["config"]["ppo"]["metric_precision"])
        assert result.diagnostics["policy_action_entropy"] == pytest.approx(
            round(expected, prec), abs=10.0 ** (-(prec - 1))
        )

    def test_ppo_diagnostics_consistent_with_eval_history(self, tmp_path: Path) -> None:
        result = _run_ppo(tmp_path, out_name="k6")
        hist = result.provenance["eval_history"]
        assert result.diagnostics["n_evals"] == len(hist)
        assert result.diagnostics["convergence_iteration"] == (
            convergence_iteration_from_eval_history(hist)
        )
        auc = auc_learning_curve_from_eval_history(hist)
        if auc is None:
            assert result.diagnostics["auc_learning_curve"] is None
        else:
            assert result.diagnostics["auc_learning_curve"] == pytest.approx(auc, rel=1e-6)

    def test_save_false_skips_diagnostics_write_but_returns_payload(self, tmp_path: Path) -> None:
        cfg = _tiny_ppo_cfg(tmp_path)
        reward = ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())
        result = train_ppo_zt_la(
            cfg,
            env=_make_env(reward, seed=7),
            eval_env=_make_env(reward, seed=11),
            reward=reward,
            variant="full_ppo_zt_la",
            seed=0,
            output_dir=tmp_path / "nosave",
            dataset_short_sha="testsha",
            git_commit="testcommit",
            save=False,
        )
        assert result.diagnostics_path is None
        validate_training_diagnostics(result.diagnostics)
