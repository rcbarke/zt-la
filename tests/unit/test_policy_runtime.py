"""Unit tests for the Phase 7 Sprint 7.5 PPO-ZT-LA inference runtime.

Covers, per OFFLINE_DEFENSE.md Sprint 7.5 + Sprint 8.5 DEF-G2:

* **DEF-G2 invariant (the headline).** Replaying a scenario under
  :class:`ZeroPolicy` yields nominal decisions on every slot, the
  emitted MCS equals the frozen host leg byte-for-byte, the decode
  model is NEVER invoked (a raising stub proves it), and
  :func:`attest_decisions` passes with zero violations.
* **Bounded path.** A non-nominal policy re-derives the MCS as
  ``LUT(gamma_auth + delta_ZT)`` (hand-recomputed), respects both
  ``z_t`` authority budgets (report clip + residual bound), and at full
  distrust (``z = 1``) the report authority vanishes
  (``gamma_auth == gamma_gNB``, ``delta_ZT == 0``).
* **Protocol conformance.** The adapter satisfies the
  runtime-checkable :class:`link_adaptation.LinkAdapter` Protocol,
  passes the caller's exact kwargs to the host, honors
  ``sinr_eff_db_reported=None`` (frozen-column fallback), and fails
  loudly when unbound, exhausted, mis-shaped, or over-horizon.
* **Determinism.** Two replays at the same seed produce identical
  decision traces.
* **Frozen checkpoint loading.** :class:`FrozenPolicy` round-trips the
  Sprint-7.4 checkpoint payload (torch-gated), enforces eval mode + a
  frozen normalizer, is deterministic, rejects malformed payloads, and
  the near-zero-init policy stays inside a tiny residual through the
  adapter.

The env / reward stack is gymnasium-gated; torch appears only in the
FrozenPolicy tests (``importorskip``), matching the Sprint 7.3/7.4
test-suite conventions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

from link_adaptation import LinkAdapter  # noqa: E402
from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.env import (  # noqa: E402
    DecodeOutcome,
    ScenarioReplay,
    ZTLAEnvConfig,
    authority_budget_db,
    load_env_config,
)
from ppo_zt_la.policy_runtime import (  # noqa: E402
    BoundedZTLAAdapter,
    FrozenColumnsHost,
    PolicyRuntimeError,
    RawPolicy,
    ZeroPolicy,
    attest_decisions,
    bounded_authority_sinr_db,
    replay_scenario,
)
from ppo_zt_la.reward import load_reward_weights  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"


# ---------------------------------------------------------------------------
# Synthetic fixtures (no torch / no SALAD table / no LFS)
# ---------------------------------------------------------------------------


def _make_columns(n: int = 12, *, seed: int = 0) -> dict[str, np.ndarray]:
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


def _replay(n: int = 12, *, seed: int = 0, scenario_id: str = "s0") -> ScenarioReplay:
    return ScenarioReplay.from_columns(
        _make_columns(n, seed=seed), scenario_id=scenario_id, window=10
    )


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


class _RaisingDecode:
    """Fails if invoked -- proves the nominal path never touches the LUT."""

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        raise AssertionError("decode model invoked on a nominal (passthrough) trace")

    def decode(self, **kwargs: Any) -> DecodeOutcome:
        raise AssertionError("decode model invoked on a nominal (passthrough) trace")


class _ConstantPolicy:
    """Fixed raw action (unit-testable non-nominal instrument)."""

    def __init__(self, raw: list[float]) -> None:
        self._raw = np.asarray(raw, dtype=np.float64)

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return self._raw.copy()


class _SpyHost:
    """Fixed-MCS host spy recording every call's kwargs."""

    def __init__(self, mcs: int = 17) -> None:
        self.mcs = int(mcs)
        self.calls: list[dict[str, Any]] = []

    def select_mcs(self, **kwargs: Any) -> np.int32:
        self.calls.append(dict(kwargs))
        return np.int32(self.mcs)


def _env_cfg() -> ZTLAEnvConfig:
    return load_env_config(_ENV_YAML)


def _adapter(
    policy: Any,
    host: Any,
    *,
    theta: float = 0.5,
    decode_model: Any = None,
    seed: int = 0,
) -> BoundedZTLAAdapter:
    return BoundedZTLAAdapter(
        policy,
        host,
        env_config=_env_cfg(),
        reward_weights=load_reward_weights(_REWARD_YAML),
        rue_params=RUEParams.boccuzzi_example(),
        theta_trust=theta,
        decode_model=decode_model if decode_model is not None else _AnalyticDecode(),
        seed=seed,
    )


def _drive(
    adapter: BoundedZTLAAdapter, replay: ScenarioReplay, *, z: float = 0.3
) -> BoundedZTLAAdapter:
    adapter.bind_scenario(replay, z_scores=np.full(replay.n_slots, z))
    cols = replay.columns
    for t in range(replay.n_slots):
        adapter.select_mcs(
            num_allocated_re=int(cols["num_allocated_re"][t]),
            sinr_eff_db_reported=float(cols["sinr_reconstructed_db_attacked"][t]),
            harq_feedback=int(cols["harq_feedback"][t]),
            mcs_table_index=1,
            mcs_category=0,
            rank=int(cols["scheduled_rank"][t]),
        )
    return adapter


# ---------------------------------------------------------------------------
# DEF-G2: delta_ZT = 0 => bit-exact nominal replay
# ---------------------------------------------------------------------------


class TestDefG2NominalInvariant:
    def test_zero_policy_replays_frozen_leg_byte_for_byte(self) -> None:
        replay = _replay(12)
        decisions = replay_scenario(
            ZeroPolicy(),
            replay,
            env_config=_env_cfg(),
            reward_weights=load_reward_weights(_REWARD_YAML),
            rue_params=RUEParams.boccuzzi_example(),
            theta_trust=0.5,
            z_scores=np.full(replay.n_slots, 0.3),
            decode_model=_RaisingDecode(),  # nominal path must never touch the LUT
        )
        assert len(decisions) == replay.n_slots
        assert all(d.nominal for d in decisions)
        frozen = replay.columns["mcs"].astype(np.int64)
        assert [d.mcs for d in decisions] == [int(m) for m in frozen]
        assert [d.host_mcs for d in decisions] == [int(m) for m in frozen]
        # Nominal slots carry no bounding evidence (never computed).
        assert all(np.isnan(d.gamma_auth_db) for d in decisions)

    def test_attestation_passes_on_the_nominal_trace(self) -> None:
        replay = _replay(10, seed=3)
        decisions = replay_scenario(
            ZeroPolicy(),
            replay,
            env_config=_env_cfg(),
            reward_weights=load_reward_weights(_REWARD_YAML),
            rue_params=RUEParams.boccuzzi_example(),
            theta_trust=0.5,
            z_scores=np.full(replay.n_slots, 0.3),
            decode_model=_RaisingDecode(),
        )
        report = attest_decisions(
            decisions,
            decode_model=_RaisingDecode(),  # no bounded slots => never invoked
            frozen_mcs=replay.columns["mcs"],
        )
        assert report["ok"] is True
        assert report["violations"] == []
        assert report["n_bounded"] == 0
        assert report["n_nominal_or_unscheduled"] == replay.n_slots

    def test_attestation_catches_a_corrupted_nominal_slot(self) -> None:
        replay = _replay(6, seed=5)
        decisions = list(
            replay_scenario(
                ZeroPolicy(),
                replay,
                env_config=_env_cfg(),
                reward_weights=load_reward_weights(_REWARD_YAML),
                rue_params=RUEParams.boccuzzi_example(),
                theta_trust=0.5,
                z_scores=np.full(replay.n_slots, 0.3),
                decode_model=_RaisingDecode(),
            )
        )
        from dataclasses import replace

        decisions[2] = replace(decisions[2], mcs=decisions[2].mcs + 1)
        report = attest_decisions(
            decisions, decode_model=_RaisingDecode(), frozen_mcs=replay.columns["mcs"]
        )
        assert report["ok"] is False
        checks = {v["check"] for v in report["violations"]}
        assert "nominal_passthrough" in checks
        assert "frozen_reference" in checks


# ---------------------------------------------------------------------------
# Bounded (non-nominal) path
# ---------------------------------------------------------------------------


class TestBoundedPath:
    def test_mcs_is_lut_of_bounded_authority_sinr(self) -> None:
        replay = _replay(8, seed=7)
        z = 0.25
        decode = _AnalyticDecode()
        host = FrozenColumnsHost(replay.columns["mcs"])
        adapter = _adapter(_ConstantPolicy([1.0, 0.0, 0.0, 0.0]), host, decode_model=decode)
        _drive(adapter, replay, z=z)
        cfg = _env_cfg().action
        for d in adapter.decisions:
            assert not d.nominal
            # Hand recomputation of the full bounding chain.
            gamma_rep = float(replay.columns["sinr_reconstructed_db_attacked"][d.t])
            gamma_gnb = float(np.asarray(replay.evidence["gnb_inferred_sinr_db"])[d.t])
            gamma_auth, b_rep = bounded_authority_sinr_db(
                gamma_rep,
                gamma_gnb,
                z_t=z,
                report_authority_max_db=cfg.report_authority_max_db,
                falloff_p=cfg.authority_falloff_p,
            )
            b_delta = authority_budget_db(
                z, max_db=cfg.delta_max_db, falloff_p=cfg.authority_falloff_p
            )
            assert d.gamma_auth_db == pytest.approx(gamma_auth)
            assert d.report_budget_db == pytest.approx(b_rep)
            assert d.delta_zt_db == pytest.approx(b_delta)  # raw delta = +1.0 saturates
            assert d.mcs == decode.mcs_from_sinr(gamma_auth + d.delta_zt_db, mcs_table_index=1)
        report = attest_decisions(adapter.decisions, decode_model=decode)
        assert report["ok"] is True
        assert report["n_bounded"] == replay.n_slots

    def test_full_distrust_strips_all_authority(self) -> None:
        replay = _replay(6, seed=11)
        decode = _AnalyticDecode()
        host = FrozenColumnsHost(replay.columns["mcs"])
        # Probe guard forces non-nominal even on rank-1 slots (where the
        # rank cap alone would decode back to the nominal action); the
        # delta and rank components are saturated positive.
        adapter = _adapter(_ConstantPolicy([1.0, 1.0, 1.0, 0.0]), host, decode_model=decode)
        _drive(adapter, replay, z=1.0)
        for d in adapter.decisions:
            assert not d.nominal
            assert d.delta_zt_db == 0.0
            assert d.report_budget_db == 0.0
            # Report authority vanished: the controller SINR is the gNB evidence.
            assert d.gamma_auth_db == pytest.approx(d.gamma_gnb_db)
            assert d.mcs == decode.mcs_from_sinr(d.gamma_gnb_db, mcs_table_index=1)
            assert d.rank == 1  # cap saturates to rank_cap_min

    def test_report_clip_discards_the_surplus_lie(self) -> None:
        replay = _replay(4, seed=13)
        # Force a huge over-report far past the authority budget.
        replay.columns["sinr_reconstructed_db_attacked"][:] = 60.0
        decode = _AnalyticDecode()
        host = FrozenColumnsHost(replay.columns["mcs"])
        adapter = _adapter(_ConstantPolicy([0.5, 0.0, 1.0, 0.0]), host, decode_model=decode)
        _drive(adapter, replay, z=0.0)
        b_rep = _env_cfg().action.report_authority_max_db  # full trust budget
        for d in adapter.decisions:
            assert d.gamma_auth_db == pytest.approx(d.gamma_gnb_db + b_rep)

    def test_unscheduled_slot_is_host_passthrough_even_when_non_nominal(self) -> None:
        replay = _replay(5, seed=17)
        replay.columns["num_allocated_re"][2] = 0
        decode = _AnalyticDecode()
        host = FrozenColumnsHost(replay.columns["mcs"])
        adapter = _adapter(_ConstantPolicy([1.0, 0.0, 0.0, 0.0]), host, decode_model=decode)
        _drive(adapter, replay, z=0.3)
        d = adapter.decisions[2]
        assert d.scheduled is False
        assert d.mcs == d.host_mcs == int(replay.columns["mcs"][2])
        report = attest_decisions(adapter.decisions, decode_model=decode)
        assert report["ok"] is True
        assert report["n_nominal_or_unscheduled"] == 1


# ---------------------------------------------------------------------------
# Protocol conformance + supply discipline
# ---------------------------------------------------------------------------


class TestProtocolConformance:
    def test_isinstance_link_adapter(self) -> None:
        adapter = _adapter(ZeroPolicy(), _SpyHost())
        assert isinstance(adapter, LinkAdapter)
        assert isinstance(ZeroPolicy(), RawPolicy)
        assert isinstance(FrozenColumnsHost([1]), LinkAdapter)

    def test_host_receives_exact_kwargs_every_slot(self) -> None:
        replay = _replay(3, seed=19)
        host = _SpyHost(mcs=9)
        adapter = _adapter(ZeroPolicy(), host, decode_model=_RaisingDecode())
        _drive(adapter, replay)
        assert len(host.calls) == replay.n_slots
        assert host.calls[0]["mcs_table_index"] == 1
        assert host.calls[0]["mcs_category"] == 0
        # Nominal action passes the live host decision through.
        assert all(d.mcs == 9 for d in adapter.decisions)

    def test_none_reported_sinr_falls_back_to_frozen_column(self) -> None:
        replay = _replay(3, seed=23)
        decode = _AnalyticDecode()
        adapter = _adapter(_ConstantPolicy([1.0, 0.0, 0.0, 0.0]), _SpyHost(), decode_model=decode)
        adapter.bind_scenario(replay, z_scores=np.full(replay.n_slots, 0.2))
        adapter.select_mcs(
            num_allocated_re=int(replay.columns["num_allocated_re"][0]),
            sinr_eff_db_reported=None,
            harq_feedback=1,
        )
        d = adapter.decisions[0]
        assert d.gamma_rep_db == pytest.approx(
            float(replay.columns["sinr_reconstructed_db_attacked"][0])
        )

    def test_unbound_and_exhausted_fail_loudly(self) -> None:
        replay = _replay(2, seed=29)
        adapter = _adapter(ZeroPolicy(), _SpyHost(), decode_model=_RaisingDecode())
        with pytest.raises(PolicyRuntimeError, match="bind_scenario"):
            adapter.select_mcs(num_allocated_re=100, sinr_eff_db_reported=10.0, harq_feedback=1)
        _drive(adapter, replay)
        with pytest.raises(PolicyRuntimeError, match="exhausted"):
            adapter.select_mcs(num_allocated_re=100, sinr_eff_db_reported=10.0, harq_feedback=1)

    def test_bad_policy_shape_fails_loudly(self) -> None:
        replay = _replay(2, seed=31)
        adapter = _adapter(_ConstantPolicy([1.0, 0.0]), _SpyHost(), decode_model=_RaisingDecode())
        adapter.bind_scenario(replay, z_scores=np.full(replay.n_slots, 0.2))
        with pytest.raises(PolicyRuntimeError, match="action shape"):
            adapter.select_mcs(num_allocated_re=100, sinr_eff_db_reported=10.0, harq_feedback=1)

    def test_bind_validation(self) -> None:
        replay = _replay(3, seed=37)
        adapter = _adapter(ZeroPolicy(), _SpyHost(), decode_model=_RaisingDecode())
        with pytest.raises(PolicyRuntimeError, match="exactly one"):
            adapter.bind_scenario(replay)
        with pytest.raises(PolicyRuntimeError, match="length"):
            adapter.bind_scenario(replay, z_scores=np.zeros(2))
        with pytest.raises(PolicyRuntimeError, match="finite"):
            adapter.bind_scenario(replay, z_scores=np.asarray([0.1, np.nan, 0.2]))

    def test_over_horizon_scenario_rejected_at_bind(self) -> None:
        from dataclasses import replace

        from ppo_zt_la.env import EpisodeConfig

        replay = _replay(8, seed=41)
        cfg = replace(_env_cfg(), episode=EpisodeConfig(max_slots=4))
        adapter = BoundedZTLAAdapter(
            ZeroPolicy(),
            _SpyHost(),
            env_config=cfg,
            reward_weights=load_reward_weights(_REWARD_YAML),
            rue_params=RUEParams.boccuzzi_example(),
            theta_trust=0.5,
            decode_model=_RaisingDecode(),
        )
        with pytest.raises(PolicyRuntimeError, match="max_slots"):
            adapter.bind_scenario(replay, z_scores=np.zeros(replay.n_slots))

    def test_constructor_validation(self) -> None:
        with pytest.raises(PolicyRuntimeError, match="RawPolicy"):
            _adapter(object(), _SpyHost())
        with pytest.raises(PolicyRuntimeError, match="select_mcs"):
            _adapter(ZeroPolicy(), object())

    def test_frozen_columns_host_exhaustion(self) -> None:
        host = FrozenColumnsHost([4])
        host.select_mcs(num_allocated_re=1, sinr_eff_db_reported=1.0, harq_feedback=1)
        with pytest.raises(PolicyRuntimeError, match="exhausted"):
            host.select_mcs(num_allocated_re=1, sinr_eff_db_reported=1.0, harq_feedback=1)


class TestDeterminism:
    def test_two_replays_identical_decisions(self) -> None:
        replay = _replay(10, seed=43)
        kwargs = {
            "env_config": _env_cfg(),
            "reward_weights": load_reward_weights(_REWARD_YAML),
            "rue_params": RUEParams.boccuzzi_example(),
            "theta_trust": 0.5,
            "z_scores": np.linspace(0.0, 1.0, replay.n_slots),
            "decode_model": _AnalyticDecode(),
            "seed": 7,
        }
        a = replay_scenario(_ConstantPolicy([0.7, 0.4, 0.0, 0.0]), replay, **kwargs)
        b = replay_scenario(_ConstantPolicy([0.7, 0.4, 0.0, 0.0]), replay, **kwargs)
        # Field-wise comparison with NaN == NaN (nominal slots carry NaN
        # bounding evidence, which dataclass equality treats as unequal).
        from dataclasses import asdict

        assert len(a) == len(b)
        for da, db in zip(a, b, strict=True):
            for key, va in asdict(da).items():
                vb = asdict(db)[key]
                if isinstance(va, float) and np.isnan(va):
                    assert isinstance(vb, float) and np.isnan(vb), key
                else:
                    assert va == vb, key


# ---------------------------------------------------------------------------
# FrozenPolicy (torch-gated Sprint-7.4 checkpoint round-trip)
# ---------------------------------------------------------------------------


class TestFrozenPolicy:
    @staticmethod
    def _write_checkpoint(tmp_path: Path, *, obs_dim: int, seed: int = 0) -> Path:
        torch = pytest.importorskip("torch")
        from ppo_zt_la.actor_critic import ActorCriticConfig, ZTActorCritic

        model = ZTActorCritic(ActorCriticConfig(obs_dim=obs_dim, hidden_dim=8, init_seed=seed))
        model.obs_normalizer.freeze()
        payload = model.to_checkpoint_payload()
        payload["duals"] = {
            "lambda_b": 0.1,
            "lambda_u": 0.0,
            "lambda_f": 0.0,
            "lambda_o": 0.0,
            "n_updates": 3,
        }
        payload["provenance"] = {
            "variant": "full_ppo_zt_la",
            "seed": seed,
            "oracle_mediated": True,
        }
        path = tmp_path / "ckpt.pt"
        torch.save(payload, path)
        return path

    def test_round_trip_and_determinism(self, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        from ppo_zt_la.policy_runtime import FrozenPolicy

        obs_dim = 46  # 16 + 3 * 10 (default env.yaml observation width)
        path = self._write_checkpoint(tmp_path, obs_dim=obs_dim)
        policy = FrozenPolicy(path)
        assert policy.obs_dim == obs_dim
        assert policy.action_dim == 4
        assert policy.variant == "full_ppo_zt_la"
        assert policy.oracle_mediated is True
        assert bool(policy.model.obs_normalizer.frozen.item()) is True
        assert policy.model.training is False
        obs = np.linspace(-1.0, 1.0, obs_dim)
        a1 = policy.raw_action(obs)
        a2 = policy.raw_action(obs)
        assert a1.shape == (4,)
        np.testing.assert_array_equal(a1, a2)

    def test_near_zero_init_stays_inside_a_tiny_residual(self, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        from ppo_zt_la.policy_runtime import FrozenPolicy

        replay = _replay(6, seed=47)
        obs_dim = 46
        path = self._write_checkpoint(tmp_path, obs_dim=obs_dim)
        host = FrozenColumnsHost(replay.columns["mcs"])
        adapter = _adapter(FrozenPolicy(path), host, decode_model=_AnalyticDecode())
        _drive(adapter, replay, z=0.3)
        # Gain-0.01 orthogonal init: the deterministic mean is near zero,
        # so any non-nominal slot carries a residual far below the budget.
        for d in adapter.decisions:
            assert abs(d.delta_zt_db) < 0.5

    def test_missing_and_malformed_checkpoints_fail_loudly(self, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        from ppo_zt_la.policy_runtime import FrozenPolicy

        with pytest.raises(PolicyRuntimeError, match="not found"):
            FrozenPolicy(tmp_path / "absent.pt")
        bad = tmp_path / "bad.pt"
        torch.save([1, 2, 3], bad)
        with pytest.raises(PolicyRuntimeError, match="state_dict"):
            FrozenPolicy(bad)
        stale = tmp_path / "stale.pt"
        torch.save({"state_dict": {}, "format_version": 999, "config": {}}, stale)
        with pytest.raises(PolicyRuntimeError, match="malformed"):
            FrozenPolicy(stale)

    def test_wrong_obs_width_fails_loudly(self, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        from ppo_zt_la.policy_runtime import FrozenPolicy

        path = self._write_checkpoint(tmp_path, obs_dim=46)
        policy = FrozenPolicy(path)
        with pytest.raises(PolicyRuntimeError, match="obs_dim"):
            policy.raw_action(np.zeros(10))
