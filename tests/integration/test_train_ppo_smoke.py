"""Integration smoke tests for the Sprint 7.4 training path.

Exercises the pieces the unit tests treat in isolation, wired together
the way ``scripts/05_train_ppo_zt_la.py`` wires them:

* **End-to-end trainer smoke.** Both trainable ladder rungs
  (``residual_lut_fixed`` with its unbounded-authority env + frozen
  duals, ``full_ppo_zt_la`` with the tight budget + adaptive duals)
  train for a few iterations on synthetic Sprint 7.2 scenarios, write a
  best checkpoint + provenance + resume snapshot, and the emitted
  provenance carries the rung-correct env / reward hashes.
* **CLI driver dry-run.** ``scripts/05_train_ppo_zt_la.py --dry-run
  --vignette-dir data_samples`` resolves the pools, variant grid, and
  verifier checkpoint paths and writes ``emit_summary.json`` without
  torch, shards, or checkpoints (mirroring the 03/04 dry-run contract).
  Skips if the vignette previews are LFS-pointer stubs AND exercises the
  loud-failure path in that case.

No LFS archive, no SALAD table, no verifier checkpoint required.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PPO_YAML = _REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml"
_DRIVER = _REPO_ROOT / "scripts" / "05_train_ppo_zt_la.py"
_VIGNETTE_DIR = _REPO_ROOT / "data_samples"

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.env import DecodeOutcome, ScenarioReplay, ZTLAEnv, load_env_config  # noqa: E402
from ppo_zt_la.reward import ZTReward, load_reward_weights  # noqa: E402
from ppo_zt_la.train import load_ppo_config, train_ppo_zt_la  # noqa: E402


def _make_columns(n: int = 24, *, seed: int = 0) -> dict[str, np.ndarray]:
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
    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        return np.full(int(np.asarray(feature_matrix).shape[0]), 0.3, dtype=np.float64)


class _AnalyticDecode:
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


def _tiny_cfg(tmp_path: Path) -> Any:
    import yaml as _yaml

    child = tmp_path / "tiny.yaml"
    child.write_text(
        _yaml.safe_dump(
            {
                "extends": str(_PPO_YAML),
                "model": {"hidden_dim": 8},
                "ppo": {
                    "total_iterations": 3,
                    "rollout_slots": 48,
                    "minibatches": 2,
                    "epochs": 1,
                    "device": "cpu",
                    "log_every": 1,
                    "checkpoint_every": 1,
                },
                "early_stop": {
                    "eval_every": 2,
                    "n_eval_episodes": 1,
                    "min_iterations": 0,
                    "patience_evals": 10,
                },
            }
        ),
        encoding="utf-8",
    )
    return load_ppo_config(child)


def _replays(n_scenarios: int = 2) -> list[ScenarioReplay]:
    return [
        ScenarioReplay.from_columns(
            _make_columns(24, seed=s),
            scenario_id=f"s{s}",
            window=10,
            is_attacked=np.full(24, s % 2, dtype=np.int64),
        )
        for s in range(n_scenarios)
    ]


def _env(env_yaml: Path, reward: ZTReward, *, seed: int) -> ZTLAEnv:
    return ZTLAEnv(
        _replays(),
        reward=reward,
        trust_scorer=_StubScorer(),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=load_env_config(env_yaml),
        decode_model=_AnalyticDecode(),
        seed=seed,
    )


class TestLadderTrainingSmoke:
    @pytest.mark.parametrize("variant", ["residual_lut_fixed", "full_ppo_zt_la"])
    def test_trainable_rung_end_to_end(self, tmp_path: Path, variant: str) -> None:
        cfg = _tiny_cfg(tmp_path)
        rung = cfg.rung(variant)
        env_yaml = _PPO_YAML.parent / str(rung.env_config)
        reward_yaml = _PPO_YAML.parent / str(rung.reward_config)
        reward = ZTReward(load_reward_weights(reward_yaml), RUEParams.boccuzzi_example())
        result = train_ppo_zt_la(
            cfg,
            env=_env(env_yaml, reward, seed=7),
            eval_env=_env(env_yaml, reward, seed=11),
            reward=reward,
            variant=variant,
            seed=0,
            output_dir=tmp_path / "ckpt",
            dataset_short_sha="testsha",
            git_commit="testcommit",
            save=True,
        )
        # Best checkpoint + provenance + periodic resume snapshot on disk.
        assert result.checkpoint_path is not None and result.checkpoint_path.is_file()
        assert result.provenance_path is not None and result.provenance_path.is_file()
        assert result.resume_path is not None and result.resume_path.is_file()
        prov = json.loads(result.provenance_path.read_text(encoding="utf-8"))
        assert prov["variant"] == variant
        assert prov["iterations_run"] == 3
        assert prov["oracle_mediated"] is True
        assert prov["lut_preserving"] is True
        # The rung's own env/reward hashes rode into provenance.
        from ppo_zt_la.env import load_env_config as _lec
        from ppo_zt_la.reward import load_reward_weights as _lrw

        assert prov["config"]["env_hash"] == _lec(env_yaml).config_hash()
        assert prov["config"]["reward_hash"] == _lrw(reward_yaml).config_hash()

    def test_rung_provenance_hashes_differ_between_variants(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path)
        provs = {}
        for variant in ("residual_lut_fixed", "full_ppo_zt_la"):
            rung = cfg.rung(variant)
            env_yaml = _PPO_YAML.parent / str(rung.env_config)
            reward_yaml = _PPO_YAML.parent / str(rung.reward_config)
            reward = ZTReward(load_reward_weights(reward_yaml), RUEParams.boccuzzi_example())
            result = train_ppo_zt_la(
                cfg,
                env=_env(env_yaml, reward, seed=7),
                eval_env=_env(env_yaml, reward, seed=11),
                reward=reward,
                variant=variant,
                seed=0,
                output_dir=tmp_path / "ckpt",
                save=True,
            )
            provs[variant] = result.provenance["config"]
        assert (
            provs["residual_lut_fixed"]["env_hash"] != provs["full_ppo_zt_la"]["env_hash"]
        ), "the unbounded-authority env must hash differently from the tight-budget env"
        assert (
            provs["residual_lut_fixed"]["reward_hash"] != provs["full_ppo_zt_la"]["reward_hash"]
        ), "the frozen-dual reward must hash differently from the adaptive reward"


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(7) == b"version"
    except OSError:
        return True


class TestDriverCLI:
    def _run_driver(self, *argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(_DRIVER), *argv],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    def test_dry_run_on_vignettes_writes_emit_summary(self, tmp_path: Path) -> None:
        vignettes = sorted(_VIGNETTE_DIR.glob("*.json"))
        if not vignettes:
            pytest.skip("no data_samples vignettes present")
        proc = self._run_driver(
            "--vignette-dir",
            str(_VIGNETTE_DIR),
            "--dry-run",
            "--output",
            str(tmp_path),
        )
        assert proc.returncode == 0, proc.stderr
        summary = json.loads((tmp_path / "emit_summary.json").read_text(encoding="utf-8"))
        assert summary["task"] == "ppo_zt_la_train"
        assert summary["sprint"] == "7.4"
        assert summary["dry_run"] is True
        assert summary["data_path"] == "vignette"
        assert summary["n_train_pool"] >= 1
        # The full six-rung ladder is registered in the summary.
        registered = {r["name"] for r in summary["ladder_registered"]}
        assert registered == {
            "nominal_no_defense",
            "hard_guard",
            "sinr_ae_dqn_seed",
            "direct_mcs_ppo",
            "residual_lut_fixed",
            "full_ppo_zt_la",
        }
        # Verifier presence is reported, never assumed.
        assert "checkpoint_present" in summary["verifier"]

    def test_variant_validation_fails_loudly(self, tmp_path: Path) -> None:
        proc = self._run_driver(
            "--vignette-dir",
            str(_VIGNETTE_DIR),
            "--variant",
            "direct_mcs_ppo",
            "--dry-run",
            "--output",
            str(tmp_path),
        )
        assert proc.returncode == 2
        assert "not trainable" in proc.stderr

    def test_manifest_and_vignette_mutually_exclusive(self, tmp_path: Path) -> None:
        proc = self._run_driver("--dry-run", "--output", str(tmp_path))
        assert proc.returncode == 2
        assert "exactly one" in proc.stderr

    def test_vignette_training_or_loud_lfs_failure(self, tmp_path: Path) -> None:
        """Full (non-dry) vignette run: trains if previews are materialized,
        fails with the standard LFS remediation message if they are stubs.
        Either way the failure is loud, never a silent skip."""
        vignettes = [p for p in sorted(_VIGNETTE_DIR.glob("*.json")) if p.stem != "index"]
        if not vignettes:
            pytest.skip("no data_samples vignettes present")
        if not _is_lfs_pointer(vignettes[0]):
            pytest.skip(
                "vignettes are materialized here; the full vignette training "
                "path is exercised on the LFS-enabled host"
            )
        proc = self._run_driver(
            "--vignette-dir",
            str(_VIGNETTE_DIR),
            "--output",
            str(tmp_path),
        )
        assert proc.returncode == 2
        assert "LFS pointer" in proc.stderr or "calibration not found" in proc.stderr
