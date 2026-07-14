"""Unit tests for the Phase 7 Sprint 7.2 ZT-LA environment (ZTLAEnv).

Covers, per OFFLINE_DEFENSE.md Sprint 7.2:

* **Config loading.** Real ``configs/ppo/env.yaml`` round-trips; the
  ``extends:`` chain deep-merges; unknown top-level sections and unknown
  in-section keys are rejected (typo guard); every dataclass validator
  raises :class:`EnvConfigError`; ``config_hash`` is byte-stable and
  knob-sensitive; ``report_authority_max_db`` is surfaced in the YAML for
  full authority-surface provenance.
* **Authority budget.** ``b(z) = delta_max * (1 - z)^p`` is
  ``max_db`` at full trust, ``0`` at full distrust, monotone-nonincreasing
  in ``z``, shrinks faster for ``p > 1``, and clips ``z`` to ``[0, 1]``.
* **Action decode.** The all-zeros action decodes to the nominal
  (zero-intervention) action exactly (the DEF-G2 ``C(nominal) == 0``
  seam); ``|delta_ZT|`` is bounded by the ``z_t`` budget; the rank-cap
  and probe/hold guards gate on their raw components; a malformed action
  shape fails loudly.
* **Observation width.** ``16 + 3 * rho_window`` (+1 with the optional
  LOLLA running-BLER scalar), matching ``observation_space``.
* **ScenarioReplay.** ``from_columns`` reuses the real
  :func:`verifier.features.build_verifier_features` and
  :func:`verifier.gnb_evidence.gnb_evidence_features` (no parallel infra),
  honors an explicit ``is_attacked`` override, and fails loudly on a
  missing / empty column.
* **Rollout.** ``reset`` / ``step`` obey the gymnasium 5-tuple contract;
  the episode terminates at the shard end and truncates at
  ``max_slots``; the nominal action replays the frozen host-controller
  outcome byte-for-byte (the decode model is *never* invoked); a
  non-nominal action re-derives the decode; the per-episode RNG is
  byte-stable (same seed identical, different seed differs); the
  false-reject indicator gates on honest-slot-and-flagged; and calling
  ``step`` before ``reset`` fails loudly.

Why no torch / sionna / SALAD-table requirement
-----------------------------------------------
Pure-function synthetic-input tests: columns are built by hand, the
trust score enters through an injected numpy :class:`TrustScorer` stub,
and the decode physics enters through an injected analytic
:class:`DecodeModel` stub, so ``import ppo_zt_la.env`` (gymnasium +
numpy, torch-free by contract) is the only heavy dependency. The default
:class:`SigmoidDecodeModel` (which reads the vendored SALAD sigmoid
table) is exercised in the integration suite, gated on table
availability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from harness.schema import FCH_FIELDS, FCH_SENTINELS
from metrics.rue import RUEParams
from ppo_zt_la.env import (
    ActionConfig,
    DecodeOutcome,
    EnvConfigError,
    EpisodeConfig,
    ObservationConfig,
    ScenarioReplay,
    SigmoidDecodeModel,
    ZTLAEnv,
    ZTLAEnvConfig,
    _obs_width,
    _select_lut_mcs,
    authority_budget_db,
    decode_action,
    load_env_config,
)
from ppo_zt_la.reward import ZTReward, load_reward_weights

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"


# ---------------------------------------------------------------------------
# Synthetic fixtures (no torch / no SALAD table / no LFS)
# ---------------------------------------------------------------------------


def _make_columns(n: int = 12, *, seed: int = 0) -> dict[str, np.ndarray]:
    """A schema-1.4-shaped column dict for one synthetic scenario.

    Carries exactly the columns the env, the verifier feature builder,
    and the gNB-evidence builder consume (including ``pmi_attacked``,
    which the feature builder requires but the env's replay contract does
    not). Every slot is a scheduled DL slot so the non-nominal decode
    path is always exercised.
    """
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
    """Deterministic non-sentinel Block-10 ``f_ch`` columns (Sprint R1.1).

    Values are distinct per field and per slot so an append-order or an
    off-by-one-slot bug in the observation assembly cannot cancel out.
    ``n_deep_fade_subcarriers`` stays an integer column, matching the
    schema dtype (the obs assembly must cast it to float).
    """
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
    """Constant frozen-verifier trust score (numpy-only, no torch)."""

    def __init__(self, value: float = 0.3) -> None:
        self.value = float(value)

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        n = int(np.asarray(feature_matrix).shape[0])
        return np.full(n, self.value, dtype=np.float64)


class _AnalyticDecode:
    """Deterministic analytic decode model (no SALAD table / no torch)."""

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


class _CoinDecode:
    """``bler == 0.5`` so the per-slot RNG draw actually flips the decode.

    Used for the byte-stability determinism test: a near-degenerate
    Bernoulli (bler ~ 0 or ~ 1) would decode identically regardless of
    the stream, hiding a seeding bug.
    """

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        return 10

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        return DecodeOutcome(bler=0.5, decoded=bool(rng.random() >= 0.5), code_rate=0.5)


class _RaisingDecode:
    """Fails if invoked -- proves the nominal path never re-derives decode."""

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        raise AssertionError("decode model invoked on a nominal (passthrough) action")

    def decode(self, **kwargs: Any) -> DecodeOutcome:
        raise AssertionError("decode model invoked on a nominal (passthrough) action")


class _CountingDecode(_AnalyticDecode):
    """Counts decode invocations (to prove the non-nominal path fires)."""

    def __init__(self) -> None:
        self.calls = 0

    def decode(self, **kwargs: Any) -> DecodeOutcome:
        self.calls += 1
        return super().decode(**kwargs)


def _reward() -> ZTReward:
    return ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())


def _make_env(
    *,
    n: int = 12,
    scorer_value: float = 0.3,
    theta: float = 0.5,
    is_attacked: int = 0,
    cfg: ZTLAEnvConfig | None = None,
    decode_model: Any = None,
    seed: int = 7,
    scenarios: int = 1,
    fch: bool = False,
) -> ZTLAEnv:
    replays = [
        ScenarioReplay.from_columns(
            {**_make_columns(n, seed=s), **(_fch_columns(n, seed=s) if fch else {})},
            scenario_id=f"s{s}",
            window=10,
            is_attacked=np.full(n, is_attacked, dtype=np.int64),
        )
        for s in range(scenarios)
    ]
    return ZTLAEnv(
        replays,
        reward=_reward(),
        trust_scorer=_StubScorer(scorer_value),
        theta_trust=theta,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=cfg if cfg is not None else load_env_config(_ENV_YAML),
        decode_model=decode_model if decode_model is not None else _AnalyticDecode(),
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfig:
    def test_env_yaml_round_trips(self) -> None:
        cfg = load_env_config(_ENV_YAML)
        assert cfg.name == "zt_env_default"
        assert cfg.reward_config == "reward_weights.yaml"
        assert cfg.observation.rho_window == 10
        assert cfg.observation.include_running_bler is False
        assert cfg.observation.running_bler_window == 100
        assert cfg.observation.include_fch is False
        assert cfg.action.delta_max_db == pytest.approx(4.0)
        assert cfg.action.report_authority_max_db == pytest.approx(12.0)
        assert cfg.action.authority_falloff_p == pytest.approx(1.0)
        assert cfg.action.rank_cap_min == 1
        assert cfg.episode.max_slots == 200
        assert cfg.episode.cycle_scenarios is True

    def test_report_authority_surfaced_in_yaml(self) -> None:
        # Regression: the authority-surface knob must be pinned in the YAML
        # (not left to the dataclass default) so a single env config binds
        # the full objective for provenance.
        text = _ENV_YAML.read_text(encoding="ascii")
        assert "report_authority_max_db:" in text

    def test_extends_deep_merge(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(_ENV_YAML.read_text(encoding="ascii"), encoding="ascii")
        leaf = tmp_path / "leaf.yaml"
        leaf.write_text(
            "extends: base.yaml\nobservation:\n  rho_window: 5\n  include_running_bler: true\n",
            encoding="ascii",
        )
        cfg = load_env_config(leaf)
        # Overridden in the leaf.
        assert cfg.observation.rho_window == 5
        assert cfg.observation.include_running_bler is True
        # Inherited from the base (deep merge, not replace).
        assert cfg.action.delta_max_db == pytest.approx(4.0)
        assert cfg.episode.max_slots == 200

    def test_unknown_section_rejected(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("name: x\nbogus_section:\n  a: 1\n", encoding="ascii")
        with pytest.raises(EnvConfigError, match="unknown config section"):
            load_env_config(p)

    def test_unknown_key_in_section_rejected(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("action:\n  not_a_knob: 3\n", encoding="ascii")
        with pytest.raises(EnvConfigError):
            load_env_config(p)

    def test_missing_config_raises(self, tmp_path: Path) -> None:
        with pytest.raises(EnvConfigError, match="not found"):
            load_env_config(tmp_path / "does_not_exist.yaml")

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: ObservationConfig(rho_window=0),
            lambda: ObservationConfig(running_bler_window=0),
            lambda: ActionConfig(delta_max_db=0.0),
            lambda: ActionConfig(delta_max_db=-1.0),
            lambda: ActionConfig(report_authority_max_db=-1.0),
            lambda: ActionConfig(authority_falloff_p=-0.5),
            lambda: ActionConfig(rank_cap_min=0),
            lambda: EpisodeConfig(max_slots=0),
        ],
    )
    def test_dataclass_validation(self, factory: Any) -> None:
        with pytest.raises(EnvConfigError):
            factory()

    def test_config_hash_stable_and_sensitive(self) -> None:
        a = ZTLAEnvConfig()
        b = ZTLAEnvConfig()
        assert a.config_hash() == b.config_hash()
        # Repeated calls are byte-stable.
        assert a.config_hash() == a.config_hash()
        # Any knob change perturbs the hash.
        c = ZTLAEnvConfig(action=ActionConfig(delta_max_db=8.0))
        assert a.config_hash() != c.config_hash()
        d = ZTLAEnvConfig(observation=ObservationConfig(include_running_bler=True))
        assert a.config_hash() != d.config_hash()
        e = ZTLAEnvConfig(observation=ObservationConfig(include_fch=True))
        assert a.config_hash() != e.config_hash()

    def test_config_hash_legacy_preserved_when_fch_off(self) -> None:
        # Sprint R1.1: include_fch enters the hash payload only when true
        # (the stratify_channels precedent), so every Run-4 env hash is
        # unchanged under this code. Pin the invariant by recomputing the
        # legacy payload (no include_fch key) independently.
        import hashlib
        import json
        from dataclasses import asdict

        cfg = ZTLAEnvConfig()
        observation = asdict(cfg.observation)
        assert observation.pop("include_fch") is False
        payload = {
            "name": cfg.name,
            "reward_config": cfg.reward_config,
            "observation": observation,
            "action": asdict(cfg.action),
            "episode": asdict(cfg.episode),
        }
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        legacy_hash = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        assert cfg.config_hash() == legacy_hash

    def test_include_fch_loads_from_yaml_extends(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(_ENV_YAML.read_text(encoding="ascii"), encoding="ascii")
        leaf = tmp_path / "leaf.yaml"
        leaf.write_text(
            "extends: base.yaml\nobservation:\n  include_fch: true\n",
            encoding="ascii",
        )
        cfg = load_env_config(leaf)
        assert cfg.observation.include_fch is True
        # Inherited from the base (deep merge, not replace).
        assert cfg.observation.rho_window == 10
        assert cfg.observation.include_running_bler is False


# ---------------------------------------------------------------------------
# Authority budget
# ---------------------------------------------------------------------------


class TestAuthorityBudget:
    def test_endpoints(self) -> None:
        assert authority_budget_db(0.0, max_db=4.0, falloff_p=1.0) == pytest.approx(4.0)
        assert authority_budget_db(1.0, max_db=4.0, falloff_p=1.0) == pytest.approx(0.0)

    def test_monotone_nonincreasing(self) -> None:
        zs = np.linspace(0.0, 1.0, 21)
        vals = [authority_budget_db(z, max_db=4.0, falloff_p=1.0) for z in zs]
        assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))

    def test_higher_p_shrinks_faster(self) -> None:
        mid_linear = authority_budget_db(0.5, max_db=4.0, falloff_p=1.0)
        mid_convex = authority_budget_db(0.5, max_db=4.0, falloff_p=2.0)
        assert mid_convex < mid_linear

    def test_z_clipped(self) -> None:
        assert authority_budget_db(-5.0, max_db=4.0, falloff_p=1.0) == pytest.approx(4.0)
        assert authority_budget_db(5.0, max_db=4.0, falloff_p=1.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Action decode
# ---------------------------------------------------------------------------


class TestDecodeAction:
    def test_all_zeros_is_nominal(self) -> None:
        cfg = ActionConfig()
        za = decode_action(np.zeros(4), z_t=0.3, nominal_rank=4, cfg=cfg)
        assert za.delta_zt_db == 0.0
        assert za.rank_cap >= 4
        assert za.probe is False
        assert za.hold is False

    @pytest.mark.parametrize("z", [0.0, 0.5, 1.0])
    def test_delta_bounded_by_budget(self, z: float) -> None:
        cfg = ActionConfig(delta_max_db=4.0, authority_falloff_p=1.0)
        budget = authority_budget_db(z, max_db=4.0, falloff_p=1.0)
        za = decode_action(np.array([1.0, 0.0, 0.0, 0.0]), z_t=z, nominal_rank=4, cfg=cfg)
        assert za.delta_zt_db == pytest.approx(budget)
        # Full negative saturates to -budget; interior scales linearly.
        za_neg = decode_action(np.array([-1.0, 0.0, 0.0, 0.0]), z_t=z, nominal_rank=4, cfg=cfg)
        assert za_neg.delta_zt_db == pytest.approx(-budget)
        za_half = decode_action(np.array([0.5, 0.0, 0.0, 0.0]), z_t=z, nominal_rank=4, cfg=cfg)
        assert abs(za_half.delta_zt_db) <= budget + 1e-12

    def test_rank_cap(self) -> None:
        cfg = ActionConfig(rank_cap_min=1)
        # Full positive: cap all the way down to rank_cap_min.
        za = decode_action(np.array([0.0, 1.0, 0.0, 0.0]), z_t=0.0, nominal_rank=4, cfg=cfg)
        assert za.rank_cap == 1
        # Non-positive rank signal: no cap (stays at nominal).
        za2 = decode_action(np.array([0.0, -1.0, 0.0, 0.0]), z_t=0.0, nominal_rank=4, cfg=cfg)
        assert za2.rank_cap == 4
        za3 = decode_action(np.array([0.0, 0.0, 0.0, 0.0]), z_t=0.0, nominal_rank=4, cfg=cfg)
        assert za3.rank_cap == 4

    def test_probe_hold_guards(self) -> None:
        cfg = ActionConfig()
        za = decode_action(np.array([0.0, 0.0, 1.0, 1.0]), z_t=0.0, nominal_rank=2, cfg=cfg)
        assert za.probe is True
        assert za.hold is True
        za2 = decode_action(np.array([0.0, 0.0, -0.1, -0.1]), z_t=0.0, nominal_rank=2, cfg=cfg)
        assert za2.probe is False
        assert za2.hold is False

    def test_bad_shape_raises(self) -> None:
        with pytest.raises(EnvConfigError, match="4 components"):
            decode_action(np.zeros(3), z_t=0.0, nominal_rank=2, cfg=ActionConfig())


# ---------------------------------------------------------------------------
# Observation width
# ---------------------------------------------------------------------------


class TestObservationWidth:
    def test_base_width(self) -> None:
        assert _obs_width(ObservationConfig(rho_window=10)) == 16 + 3 * 10

    def test_running_bler_adds_one(self) -> None:
        base = _obs_width(ObservationConfig(rho_window=10))
        with_bler = _obs_width(ObservationConfig(rho_window=10, include_running_bler=True))
        assert with_bler == base + 1

    def test_matches_observation_space(self) -> None:
        cfg = ZTLAEnvConfig(observation=ObservationConfig(rho_window=7))
        env = _make_env(cfg=cfg)
        assert env.observation_space.shape == (16 + 3 * 7,)
        obs, _ = env.reset()
        assert obs.shape == (16 + 3 * 7,)

    def test_running_bler_widens_observation(self) -> None:
        cfg = ZTLAEnvConfig(observation=ObservationConfig(rho_window=5, include_running_bler=True))
        env = _make_env(n=8, cfg=cfg)
        obs, _ = env.reset()
        assert obs.shape == (16 + 3 * 5 + 1,)


# ---------------------------------------------------------------------------
# Sprint R1.1 -- ObservationConfig.include_fch (DEFENSE_PEER_REVIEW.md Phase R1)
# ---------------------------------------------------------------------------


def _expected_run4_obs_at_reset(replay: ScenarioReplay, *, z: float, rho_window: int) -> np.ndarray:
    """Independently assemble the Run-4 observation layout at reset (t=0).

    Pins the exact pre-R1.1 ordering -- x_hat (3), x_gNB (6), z_t (1),
    h_t (3, rolling BLER 0.0 at reset), o_t (2), d_URLLC (1), rho zeros
    (3w) -- so the default path's bit-identity is asserted against an
    implementation-independent reference, not against itself.
    """
    cols = replay.columns
    ev = replay.evidence
    t = 0
    parts = [
        float(cols["sinr_reconstructed_db_attacked"][t]),
        float(cols["cqi_attacked"][t]),
        float(cols["ri_attacked"][t]),
        float(np.asarray(ev["gnb_inferred_sinr_db"])[t]),
        float(np.asarray(ev["scheduled_rank"])[t]),
        float(np.asarray(ev["n_useful_layers"])[t]),
        float(np.asarray(ev["precoder_mismatch_db"])[t]),
        float(np.asarray(ev["per_layer_sinr_mean_db"])[t]),
        float(np.asarray(ev["per_layer_sinr_min_db"])[t]),
        float(z),
        float(cols["harq_feedback"][t]),
        float(cols["bler_predicted"][t]),
        0.0,  # rolling BLER: empty trailing window at reset
        float(cols["olla_offset_db"][t]),
        float(cols["salad_sinr_estimate_db"][t]),
        float(bool(cols["urllc_packet_present"][t])),
    ]
    parts.extend([0.0] * (3 * rho_window))  # rho window zero-padded at reset
    return np.asarray(parts, dtype=np.float32)


class TestFchObservation:
    def test_obs_width_default_unchanged(self) -> None:
        # The Run-4 width formula is untouched when include_fch is off
        # (default); the default itself must be off.
        assert ObservationConfig().include_fch is False
        assert _obs_width(ObservationConfig(rho_window=10)) == 16 + 3 * 10
        assert _obs_width(ObservationConfig(rho_window=10, include_running_bler=True)) == (
            16 + 3 * 10 + 1
        )

    def test_obs_width_plus_six_when_fch(self) -> None:
        base = _obs_width(ObservationConfig(rho_window=10))
        assert _obs_width(ObservationConfig(rho_window=10, include_fch=True)) == base + 6
        # Stacks with the running-BLER scalar (both optional blocks).
        assert (
            _obs_width(
                ObservationConfig(rho_window=10, include_running_bler=True, include_fch=True)
            )
            == base + 1 + 6
        )

    def test_fch_false_bit_identical_to_run4(self) -> None:
        # Checkpoint-loadability guarantee: with include_fch=False the
        # observation vector is bit-identical to the pre-change (Run-4)
        # layout, even when the shard carries the schema-1.5 columns.
        z = 0.3
        env = _make_env(n=10, scorer_value=z, fch=True)  # default cfg: include_fch=False
        obs, _ = env.reset()
        replay = ScenarioReplay.from_columns(
            {**_make_columns(10, seed=0), **_fch_columns(10, seed=0)},
            scenario_id="s0",
            window=10,
            is_attacked=np.zeros(10, dtype=np.int64),
        )
        expected = _expected_run4_obs_at_reset(replay, z=z, rho_window=10)
        assert obs.dtype == np.float32
        assert np.array_equal(obs, expected)

    def test_fch_appends_six_in_declaration_order(self) -> None:
        # The f_ch block is the TERMINAL six entries, in FCH_FIELDS
        # declaration order, at every step (t advances with the slot).
        cfg = ZTLAEnvConfig(observation=ObservationConfig(include_fch=True))
        env = _make_env(n=10, scorer_value=0.3, cfg=cfg, fch=True)
        fch_cols = _fch_columns(10, seed=0)

        obs, _ = env.reset()
        expected_head = _expected_run4_obs_at_reset(
            env._scenarios[0], z=0.3, rho_window=10
        )  # white-box layout pin
        expected_t0 = np.asarray(
            [float(fch_cols[name][0]) for name in FCH_FIELDS], dtype=np.float32
        )
        assert obs.shape == (16 + 3 * 10 + 6,)
        assert np.array_equal(obs[:-6], expected_head)
        assert np.array_equal(obs[-6:], expected_t0)

        obs1, _, _, _, _ = env.step(np.zeros(4, dtype=np.float32))
        expected_t1 = np.asarray(
            [float(fch_cols[name][1]) for name in FCH_FIELDS], dtype=np.float32
        )
        assert np.array_equal(obs1[-6:], expected_t1)

    def test_fch_appends_after_running_bler(self) -> None:
        # With both optional blocks on, f_ch stays terminal and the
        # running-BLER scalar sits immediately before it.
        cfg = ZTLAEnvConfig(
            observation=ObservationConfig(include_running_bler=True, include_fch=True)
        )
        env = _make_env(n=10, cfg=cfg, fch=True)
        obs, _ = env.reset()
        fch_cols = _fch_columns(10, seed=0)
        expected_t0 = np.asarray(
            [float(fch_cols[name][0]) for name in FCH_FIELDS], dtype=np.float32
        )
        assert obs.shape == (16 + 3 * 10 + 1 + 6,)
        assert np.array_equal(obs[-6:], expected_t0)
        assert obs[-7] == np.float32(0.0)  # running BLER at reset

    def test_fch_sentinel_columns_observable(self) -> None:
        # A flat-channel (sentinel) block is a legitimate observation --
        # AWGN/analytic shards carry exact sentinels, not NaNs.
        n = 8
        sentinel_cols = {
            name: np.full(n, FCH_SENTINELS[name], dtype=np.float64) for name in FCH_FIELDS
        }
        replay = ScenarioReplay.from_columns(
            {**_make_columns(n, seed=0), **sentinel_cols},
            scenario_id="s0",
            window=10,
            is_attacked=np.zeros(n, dtype=np.int64),
        )
        cfg = ZTLAEnvConfig(observation=ObservationConfig(include_fch=True))
        env = ZTLAEnv(
            [replay],
            reward=_reward(),
            trust_scorer=_StubScorer(0.3),
            theta_trust=0.5,
            rue_params=RUEParams.boccuzzi_example(),
            cfg=cfg,
            decode_model=_AnalyticDecode(),
            seed=7,
        )
        obs, _ = env.reset()
        expected = np.asarray([float(FCH_SENTINELS[name]) for name in FCH_FIELDS], np.float32)
        assert np.array_equal(obs[-6:], expected)
        assert np.all(np.isfinite(obs))

    def test_fch_enabled_missing_columns_fails_loud(self) -> None:
        # include_fch=True on a shard without the schema-1.5 columns must
        # fail at construction (never mid-rollout), naming the columns.
        cfg = ZTLAEnvConfig(observation=ObservationConfig(include_fch=True))
        with pytest.raises(EnvConfigError, match=r"include_fch=True.*sinr_selectivity_std_db"):
            _make_env(n=8, cfg=cfg, fch=False)

    def test_action_head_unchanged(self) -> None:
        # The bounded-residual action head is untouched by R1.1: with the
        # widened observation, delta_ZT=0 (the all-zeros action) is still
        # a bit-exact passthrough of the frozen host-controller MCS/rank,
        # and the decode model is never consulted (_RaisingDecode).
        cfg = ZTLAEnvConfig(observation=ObservationConfig(include_fch=True))
        env = _make_env(n=10, cfg=cfg, fch=True, decode_model=_RaisingDecode())
        base_cols = _make_columns(10, seed=0)
        env.reset()
        terminated = truncated = False
        t = 0
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
            assert info["nominal"] is True
            assert info["slot_outcome"]["mcs"] == int(base_cols["mcs"][t])
            assert info["slot_outcome"]["rank"] == int(base_cols["rank"][t])
            t += 1
        # The action space itself is unchanged (4-dim bounded Box).
        assert env.action_space.shape == (4,)


# ---------------------------------------------------------------------------
# ScenarioReplay
# ---------------------------------------------------------------------------


class TestScenarioReplay:
    def test_from_columns_reuses_verifier_features(self) -> None:
        cols = _make_columns(n=12)
        rep = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
        assert rep.n_slots == 12
        # 17 verifier features (FEATURE_NAMES); real feature builder.
        assert rep.features.shape == (12, 17)
        assert rep.oracle_mediated is True
        assert set(rep.evidence).issuperset({"gnb_inferred_sinr_db", "scheduled_rank"})

    def test_is_attacked_override(self) -> None:
        cols = _make_columns(n=6)
        labels = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
        rep = ScenarioReplay.from_columns(cols, scenario_id="s", window=10, is_attacked=labels)
        assert np.array_equal(rep.is_attacked, labels)

    def test_missing_column_raises(self) -> None:
        cols = _make_columns(n=6)
        del cols["mcs"]
        with pytest.raises(EnvConfigError, match="required columns"):
            ScenarioReplay.from_columns(cols, scenario_id="s", window=10)

    def test_length_mismatch_is_attacked_raises(self) -> None:
        cols = _make_columns(n=6)
        with pytest.raises(EnvConfigError, match="is_attacked length"):
            ScenarioReplay.from_columns(
                cols, scenario_id="s", window=10, is_attacked=np.zeros(3, dtype=np.int64)
            )


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


class TestRollout:
    def test_reset_returns_obs_and_info(self) -> None:
        env = _make_env(n=10)
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape
        assert info["scenario_id"] == "s0"
        assert info["n_slots"] == 10
        assert info["oracle_mediated"] is True

    def test_step_five_tuple_and_termination(self) -> None:
        env = _make_env(n=10)
        env.reset()
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, _info = env.step(np.zeros(4, dtype=np.float32))
            assert obs.shape == env.observation_space.shape
            assert isinstance(reward, float)
            steps += 1
        assert steps == 10
        assert terminated is True
        assert truncated is False

    def test_truncates_at_max_slots(self) -> None:
        cfg = ZTLAEnvConfig(episode=EpisodeConfig(max_slots=5))
        env = _make_env(n=20, cfg=cfg)
        env.reset()
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
            steps += 1
        assert steps == 5
        assert truncated is True
        assert terminated is False

    def test_nominal_passthrough_never_decodes(self) -> None:
        # The zero-intervention action must replay the frozen host outcome
        # byte-for-byte; the decode model is never consulted.
        env = _make_env(n=10, decode_model=_RaisingDecode())
        env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
            assert info["nominal"] is True

    def test_non_nominal_decodes(self) -> None:
        counter = _CountingDecode()
        env = _make_env(n=10, decode_model=counter)
        env.reset()
        action = np.array([0.6, 0.0, 0.0, 0.0], dtype=np.float32)  # nonzero delta
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(action)
        # Every slot is a scheduled DL slot, so each non-nominal step decodes.
        assert counter.calls == 10

    def test_rng_byte_stable(self) -> None:
        # bler == 0.5 so the decode outcome is genuinely RNG-driven.
        def run(seed: int) -> list[float]:
            env = _make_env(n=30, decode_model=_CoinDecode(), seed=seed)
            env.reset()
            rewards: list[float] = []
            terminated = truncated = False
            while not (terminated or truncated):
                _, r, terminated, truncated, _ = env.step(
                    np.array([0.6, 0.0, 0.0, 0.0], dtype=np.float32)
                )
                rewards.append(r)
            return rewards

        assert run(7) == run(7)  # same seed -> byte-identical
        assert run(7) != run(123)  # different seed -> different stream

    def test_false_reject_truth_table(self) -> None:
        def first_step_false_reject(is_attacked: int, z: float, theta: float) -> bool:
            env = _make_env(n=10, scorer_value=z, theta=theta, is_attacked=is_attacked)
            env.reset()
            _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
            return bool(info["false_reject"])

        # Honest slot flagged untrusted (z >= theta): a false reject.
        assert first_step_false_reject(0, 0.8, 0.5) is True
        # Attacked slot flagged: a true reject, not a false one.
        assert first_step_false_reject(1, 0.8, 0.5) is False
        # Honest slot trusted (z < theta): no reject.
        assert first_step_false_reject(0, 0.2, 0.5) is False

    def test_step_before_reset_raises(self) -> None:
        env = _make_env(n=10)
        with pytest.raises(EnvConfigError, match="before reset"):
            env.step(np.zeros(4, dtype=np.float32))

    def test_trust_scorer_length_mismatch_raises(self) -> None:
        class _BadScorer:
            def score(self, feature_matrix: np.ndarray) -> np.ndarray:
                return np.zeros(3, dtype=np.float64)  # wrong length

        rep = ScenarioReplay.from_columns(_make_columns(10), scenario_id="s", window=10)
        env = ZTLAEnv(
            [rep],
            reward=_reward(),
            trust_scorer=_BadScorer(),
            theta_trust=0.5,
            rue_params=RUEParams.boccuzzi_example(),
            cfg=load_env_config(_ENV_YAML),
            decode_model=_AnalyticDecode(),
            seed=0,
        )
        with pytest.raises(EnvConfigError, match="scores for"):
            env.reset()

    def test_cycle_scenarios_advances_pool(self) -> None:
        env = _make_env(n=8, scenarios=3)
        seen = []
        for _ in range(4):
            _, info = env.reset()
            seen.append(info["scenario_id"])
            terminated = truncated = False
            while not (terminated or truncated):
                _, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
        # Cycles through the ordered pool then wraps.
        assert seen == ["s0", "s1", "s2", "s0"]

    def test_empty_scenarios_raises(self) -> None:
        with pytest.raises(EnvConfigError, match="at least one scenario"):
            ZTLAEnv(
                [],
                reward=_reward(),
                trust_scorer=_StubScorer(),
                theta_trust=0.5,
                rue_params=RUEParams.boccuzzi_example(),
            )


# ---------------------------------------------------------------------------
# Default decode model (SALAD table): construction is lazy, no torch
# ---------------------------------------------------------------------------


class TestLutSelection:
    # A stand-in for the SALAD table 1 coverage (MCS 3..28), where 28 is a
    # reserved row (no code rate) that must never be selected.
    _MCS = np.arange(3, 29, dtype=np.int64)
    _USABLE = _MCS <= 27  # 28 is reserved

    def test_excludes_reserved_at_high_sinr(self) -> None:
        # Every MCS feasible (all BLER 0): the pick must be the highest
        # *usable* MCS (27), never the reserved 28.
        bler = np.zeros_like(self._MCS, dtype=np.float64)
        assert _select_lut_mcs(self._MCS, bler, self._USABLE, 0.1) == 27

    def test_reserved_never_selected_even_if_only_feasible(self) -> None:
        # Only the reserved row meets the target: fall back to the lowest
        # usable MCS rather than returning the reserved one.
        bler = np.ones_like(self._MCS, dtype=np.float64)
        bler[self._MCS == 28] = 0.0
        assert _select_lut_mcs(self._MCS, bler, self._USABLE, 0.1) == 3

    def test_picks_highest_feasible_usable(self) -> None:
        # Feasible up to MCS 20; the pick is exactly 20.
        bler = np.where(self._MCS <= 20, 0.05, 0.5)
        assert _select_lut_mcs(self._MCS, bler, self._USABLE, 0.1) == 20

    def test_none_feasible_falls_back_to_lowest_usable(self) -> None:
        bler = np.full_like(self._MCS, 0.9, dtype=np.float64)
        assert _select_lut_mcs(self._MCS, bler, self._USABLE, 0.1) == 3

    def test_monotone_nondecreasing_in_sinr(self) -> None:
        # As SINR rises, more MCS become feasible; the selected MCS must
        # never decrease. Model feasibility as a moving threshold.
        picks = []
        for thresh in range(3, 30):
            bler = np.where(thresh >= self._MCS, 0.05, 0.5)
            picks.append(_select_lut_mcs(self._MCS, bler, self._USABLE, 0.1))
        assert all(picks[i] <= picks[i + 1] for i in range(len(picks) - 1))
        assert max(picks) == 27  # saturates at the top usable MCS

    def test_no_usable_rows_raises(self) -> None:
        bler = np.zeros_like(self._MCS, dtype=np.float64)
        with pytest.raises(EnvConfigError, match="no usable"):
            _select_lut_mcs(self._MCS, bler, np.zeros_like(self._USABLE), 0.1)


class TestSigmoidDecodeModel:
    def test_construction_is_lazy(self) -> None:
        # Building the model must not read the SALAD table (so importing /
        # constructing the env is cheap on a host that never rolls out).
        model = SigmoidDecodeModel()
        assert model.bler_target == pytest.approx(0.1)

    def test_bad_bler_target_raises(self) -> None:
        with pytest.raises(EnvConfigError, match="bler_target"):
            SigmoidDecodeModel(bler_target=1.5)
