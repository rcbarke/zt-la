"""Unit tests for the Sprint R1.2 Run-5 experiment config.

DEFENSE_PEER_REVIEW.md Phase R1, Sprint R1.2: ``configs/ppo/ppo_zt_la_run5.yaml``
must load through :func:`ppo_zt_la.train.load_ppo_config`, resolve its
``extends:`` chain, and report the three Run-5 deltas --

* ``include_fch=True`` (via the ``full_ppo_zt_la`` rung's ``env_fch.yaml``),
* ``train_pool.stratify_channels=True``,
* ``early_stop.n_eval_episodes=64``,

-- while leaving the Run-4 provenance untouched: ``ppo_zt_la_run4.yaml`` still
loads unchanged, its rung still pins ``env.yaml`` (``include_fch=False``), and
checkpoint stems route under ``ppo_zt_la_run5__*`` so Run-4 artifacts are never
clobbered.

The suite additionally pins the R1.2 invariants that make the config safe to
dispatch at R3.4:

* **Bug-4 static consistency.** ``early_stop.n_eval_episodes ==
  train_pool.max_eval_scenarios`` (the driver fail-fasts on any mismatch; a
  lone edit to either knob must fail here first).
* **One-knob env leaf.** ``env_fch.yaml`` differs from ``env.yaml`` by
  ``observation.include_fch`` (and its name) only -- the observation surface
  is the sole moving part, so a Run-5 vs Run-4 delta is attributable to
  ``f_ch``, not to a stray env retune.
* **Ladder shape frozen.** No rung is added or removed, the trainable set is
  unchanged, and the ``residual_lut_fixed`` structural ablation keeps its
  Run-4 observation surface.

Everything here is torch-free (``ppo_zt_la.train`` and ``ppo_zt_la.env`` are
torch-free at module load), so the suite runs identically in the sandbox and
on is-win-14.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from ppo_zt_la.env import load_env_config
from ppo_zt_la.train import load_ppo_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "configs" / "ppo"
_BASE_YAML = _CONFIG_DIR / "ppo_zt_la.yaml"
_RUN4_YAML = _CONFIG_DIR / "ppo_zt_la_run4.yaml"
_RUN5_YAML = _CONFIG_DIR / "ppo_zt_la_run5.yaml"
_ENV_YAML = _CONFIG_DIR / "env.yaml"
_ENV_FCH_YAML = _CONFIG_DIR / "env_fch.yaml"


class TestRun5ConfigLoad:
    """Sprint R1.2 acceptance: the Run-5 leaf loads and reports its deltas."""

    def test_run5_loads_and_resolves_extends(self) -> None:
        cfg = load_ppo_config(_RUN5_YAML)

        # Identity: checkpoint stems are f"{cfg.name}__{rung}__seed{N}", so
        # the name alone guarantees Run-4 artifacts are never clobbered.
        assert cfg.name == "ppo_zt_la_run5"

        # The three R1.2 deltas.
        assert cfg.train_pool.stratify_channels is True
        assert cfg.early_stop.n_eval_episodes == 64
        rung = cfg.rung("full_ppo_zt_la")
        assert rung.env_config == "env_fch.yaml"
        env_cfg = load_env_config(_CONFIG_DIR / str(rung.env_config))
        assert env_cfg.observation.include_fch is True

        # The extends: chain resolved (inherited base knobs survive the merge).
        base = load_ppo_config(_BASE_YAML)
        assert cfg.ppo.gamma == pytest.approx(base.ppo.gamma)
        assert cfg.ppo.total_iterations == base.ppo.total_iterations
        assert cfg.split.folds == base.split.folds
        assert cfg.split.block_policy == base.split.block_policy

        # The Run-4 body carried forward: the 4x training-pool expansion.
        assert cfg.train_pool.max_train_scenarios == 2048
        assert cfg.train_pool.sample_seed == 0

    def test_run5_bug4_static_consistency(self) -> None:
        """early_stop.n_eval_episodes must equal the eval-pool cap.

        The 05 driver fail-fasts when ``n_eval_episodes`` != eval-pool size
        (a mismatch rotates disjoint eval quarters and biases selection).
        Pin the pair statically so a lone edit to either knob fails here
        before it fails at dispatch.
        """
        cfg = load_ppo_config(_RUN5_YAML)
        assert cfg.early_stop.n_eval_episodes == cfg.train_pool.max_eval_scenarios == 64

    def test_run5_ladder_shape_frozen(self) -> None:
        """No rung added or removed; only full_ppo_zt_la's env moves."""
        base = load_ppo_config(_BASE_YAML)
        run5 = load_ppo_config(_RUN5_YAML)

        assert [r.name for r in run5.ladder] == [r.name for r in base.ladder]
        assert [r.name for r in run5.trainable_rungs()] == [r.name for r in base.trainable_rungs()]

        for base_rung in base.ladder:
            run5_rung = run5.rung(base_rung.name)
            assert run5_rung.kind == base_rung.kind
            assert run5_rung.trainable == base_rung.trainable
            assert run5_rung.reward_config == base_rung.reward_config
            if base_rung.name == "full_ppo_zt_la":
                assert run5_rung.env_config == "env_fch.yaml"
            else:
                assert run5_rung.env_config == base_rung.env_config

    def test_run5_fixed_ablation_keeps_run4_observation_surface(self) -> None:
        """residual_lut_fixed isolates the LUT prior; widening it would
        confound that isolation, so its env stays the Run-4 surface."""
        cfg = load_ppo_config(_RUN5_YAML)
        rung = cfg.rung("residual_lut_fixed")
        assert rung.env_config == "env_residual_unbounded.yaml"
        env_cfg = load_env_config(_CONFIG_DIR / str(rung.env_config))
        assert env_cfg.observation.include_fch is False

    def test_run5_hash_distinct_from_run4_and_base(self) -> None:
        base = load_ppo_config(_BASE_YAML).config_hash()
        run4 = load_ppo_config(_RUN4_YAML).config_hash()
        run5 = load_ppo_config(_RUN5_YAML).config_hash()
        assert len({base, run4, run5}) == 3


class TestRun4Preserved:
    """Sprint R1.2 acceptance: the Run-4 config still loads unchanged."""

    def test_run4_still_loads_unchanged(self) -> None:
        cfg = load_ppo_config(_RUN4_YAML)
        assert cfg.name == "ppo_zt_la_run4"
        assert cfg.train_pool.max_train_scenarios == 2048
        assert cfg.train_pool.max_eval_scenarios == 256
        assert cfg.train_pool.stratify_channels is True
        assert cfg.early_stop.n_eval_episodes == 256

        # Run 4's full rung still pins the non-fch env; its checkpoints
        # remain loadable bit-identically (the R1.1 guarantee).
        rung = cfg.rung("full_ppo_zt_la")
        assert rung.env_config == "env.yaml"
        env_cfg = load_env_config(_CONFIG_DIR / str(rung.env_config))
        assert env_cfg.observation.include_fch is False


class TestEnvFchLeaf:
    """The Run-5 env leaf is a one-knob delta over env.yaml."""

    def test_env_fch_flips_only_include_fch(self) -> None:
        base = load_env_config(_ENV_YAML)
        leaf = load_env_config(_ENV_FCH_YAML)

        assert base.observation.include_fch is False
        assert leaf.observation.include_fch is True
        assert leaf.name == "zt_env_fch"

        base_dict = asdict(base)
        leaf_dict = asdict(leaf)
        for section in (base_dict, leaf_dict):
            section.pop("name")
            section.pop("raw")  # merged-YAML provenance necessarily differs
            section["observation"].pop("include_fch")
        assert leaf_dict == base_dict

    def test_include_fch_is_hash_visible_when_true(self) -> None:
        """include_fch=True must enter the env config hash (the R1.1
        legacy-preservation rule: absent/false is hash-invisible so Run-4
        hashes are preserved; true is hash-visible). Compare at a fixed
        name so the delta is attributable to the knob alone."""
        from ppo_zt_la.env import ObservationConfig, ZTLAEnvConfig

        off = ZTLAEnvConfig(name="x", observation=ObservationConfig(include_fch=False))
        on = ZTLAEnvConfig(name="x", observation=ObservationConfig(include_fch=True))
        assert on.config_hash() != off.config_hash()

        # And the shipped leaves resolve to distinct hashes end-to-end.
        assert (
            load_env_config(_ENV_FCH_YAML).config_hash() != load_env_config(_ENV_YAML).config_hash()
        )
