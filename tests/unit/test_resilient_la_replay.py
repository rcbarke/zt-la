"""Integration tests for the Sprint 8.1 defended-leg reconstruction.

Wires the pieces the unit tests treat as pure -- the PPO env rollout and the
hard-guard re-decode -- the way the Phase-8 driver wires them, on a synthetic
full-schema scenario. Torch is never imported (the frozen-checkpoint path is a
heavy-dispatch concern, out of scope here); the PPO leg is driven with a
constant-action stub policy over the real :class:`ppo_zt_la.env.ZTLAEnv`.

Covered:

* **Import discipline.** The driver module is numpy-only at load (no torch /
  gymnasium / sionna), the same Sec. 0.5 contract as the rest of the codebase.
* **Schema agreement.** The driver's ``_SLOT_OUTCOME_KEYS`` (duplicated so the
  pure core stays gymnasium-free) must equal the env's authoritative
  ``_SLOT_OUTCOME_KEYS`` -- a guard against silent schema drift.
* **Additive ``info["slot_outcome"]``.** A nominal (zero) action's exposed
  outcome equals the frozen columns byte-for-byte (the DEF-G2 passthrough
  invariant, seen from the eval surface); a non-nominal action re-decodes.
* **PPO leg reconstruction.** ``_ppo_columns`` returns a full defended-column
  dict of the right length and schema, and feeds :func:`scenario_metrics`.
* **Hard-guard leg reconstruction.** Below threshold the guard passes the host
  outcome through byte-for-byte; above threshold it clamps the MCS and the leg
  is byte-reproducible across two calls (stable decode RNG).
* **Sprint R2.1 KPI columns.** Every reconstructed defended-leg bundle carries
  ``delta_zt_db`` and ``intervened`` (``_KPI_COLUMN_KEYS``) alongside the
  ``_SLOT_OUTCOME_KEYS`` schema: the PPO leg reads them off the env's per-slot
  info (``delta_zt_db`` / ``not nominal``); the hard guard stamps
  ``intervened`` as the quarantine-clamp flag with a zero residual.

The vendored SALAD sigmoid table is not required: the env and guard are driven
with an analytic decode stub (the ``tests/unit/test_policy_runtime.py`` pattern)
so this runs on a host without the LFS archive.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_SRC_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.env import _SLOT_OUTCOME_KEYS as _ENV_SLOT_KEYS  # noqa: E402
from ppo_zt_la.env import (  # noqa: E402
    DecodeOutcome,
    ScenarioReplay,
    ZTLAEnv,
    load_env_config,
)
from ppo_zt_la.reward import ZTReward, load_reward_weights  # noqa: E402

_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"


def _load_driver() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "06_eval_resilient_la.py"
    spec = importlib.util.spec_from_file_location("resilient_la_driver_it", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Analytic stubs (no vendored LUT needed)
# ---------------------------------------------------------------------------


class _StubDecode:
    """Deterministic analytic decode; independent of the SALAD sigmoid table."""

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        del mcs_table_index
        return int(max(0, min(27, int(sinr_db))))

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        del mcs_table_index
        layers = np.asarray(per_layer_sinr_db, dtype=np.float64).reshape(-1)
        eff = float(np.min(layers)) if layers.size else 0.0
        bler = float(1.0 / (1.0 + np.exp(eff - mcs)))
        return DecodeOutcome(bler=bler, decoded=bool(rng.random() >= bler), code_rate=0.5)


class _ConstantPolicy:
    def __init__(self, raw: list[float]) -> None:
        self._raw = np.asarray(raw, dtype=np.float64)

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return self._raw.copy()


class _ConstantScorer:
    """Trust scorer returning a fixed z for every slot."""

    def __init__(self, z: float, *, oracle_mediated: bool = True) -> None:
        self._z = float(z)
        self.oracle_mediated = oracle_mediated

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        return np.full(int(np.asarray(feature_matrix).shape[0]), self._z, dtype=np.float64)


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


def _env(replay: ScenarioReplay, *, z: float) -> ZTLAEnv:
    return ZTLAEnv(
        [replay],
        reward=ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example()),
        trust_scorer=_ConstantScorer(z),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=load_env_config(_ENV_YAML),
        decode_model=_StubDecode(),
        seed=0,
    )


# ---------------------------------------------------------------------------
# Import discipline
# ---------------------------------------------------------------------------


def test_driver_module_load_is_numpy_only() -> None:
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('d', "
        f"{str(_REPO_ROOT / 'scripts' / '06_eval_resilient_la.py')!r}); "
        "m = importlib.util.module_from_spec(spec); sys.modules['d'] = m; "
        "spec.loader.exec_module(m); "
        "heavy = [x for x in ('torch', 'gymnasium', 'sionna') if x in sys.modules]; "
        "sys.exit(1 if heavy else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(_SRC_ROOT) + ":" + str(_REPO_ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"driver pulled a heavy dep at load:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Schema agreement (guard against drift between driver and env)
# ---------------------------------------------------------------------------


def test_driver_slot_schema_matches_env() -> None:
    assert tuple(_DRIVER._SLOT_OUTCOME_KEYS) == tuple(_ENV_SLOT_KEYS)


# ---------------------------------------------------------------------------
# Additive info["slot_outcome"] -- nominal passthrough / non-nominal re-decode
# ---------------------------------------------------------------------------


def test_nominal_slot_outcome_matches_frozen_columns() -> None:
    cols = _make_columns(seed=1)
    replay = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
    env = _env(replay, z=0.9)
    env.reset()
    _, _, _, _, info = env.step(np.zeros(4))
    so = info["slot_outcome"]
    assert so["mcs"] == int(cols["mcs"][0])
    assert so["rank"] == int(cols["rank"][0])
    assert so["decoded"] == bool(cols["decoded"][0])
    assert so["num_allocated_re"] == int(cols["num_allocated_re"][0])
    assert so["urllc_deadline_met"] == bool(cols["urllc_deadline_met"][0])


def test_non_nominal_slot_outcome_is_present_and_redecoded() -> None:
    cols = _make_columns(seed=2)
    replay = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
    env = _env(replay, z=0.9)
    env.reset()
    _, _, _, _, info = env.step(np.asarray([0.9, 0.0, 0.0, 0.0]))
    so = info["slot_outcome"]
    assert set(so.keys()) == set(_ENV_SLOT_KEYS)
    assert isinstance(so["decoded"], bool)
    assert isinstance(so["mcs"], int)


# ---------------------------------------------------------------------------
# PPO leg reconstruction
# ---------------------------------------------------------------------------


def test_ppo_columns_shape_and_schema() -> None:
    cols = _make_columns(n=24, seed=3)
    replay = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
    defended = _DRIVER._ppo_columns(
        replay,
        _ConstantPolicy([0.6, 0.0, 0.0, 0.0]),
        env_config=load_env_config(_ENV_YAML),
        reward=ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example()),
        trust_scorer=_ConstantScorer(0.9),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        decode_model=_StubDecode(),
        seed=0,
    )
    assert set(defended.keys()) == set(_ENV_SLOT_KEYS) | set(_DRIVER._KPI_COLUMN_KEYS)
    lengths = {len(v) for v in defended.values()}
    assert lengths == {replay.n_slots}
    # The reconstructed columns feed the metric bundle without error.
    metrics = _DRIVER.scenario_metrics(
        defended, defended, tau=0.1, rue_params=RUEParams.boccuzzi_example(), window_len=10
    )
    assert set(metrics.keys()) == set(_DRIVER._METRIC_NAMES)
    # ... and the R2.1 KPI bundle consumes the same columns directly.
    kpis = _DRIVER.scenario_rl_kpis(
        defended,
        defended,
        thresholds={"tau": 0.1, "epsilon_tail": 0.01, "epsilon_fr": 0.05, "epsilon_osc": 0.1},
        rue_params=RUEParams.boccuzzi_example(),
        hard_guard_attacked_columns=None,
    )
    assert set(kpis.keys()) == set(_DRIVER._RL_KPI_METRIC_NAMES)


def test_ppo_columns_kpi_track_intervention() -> None:
    # A nonzero residual under distrust (z=0.9 > theta=0.5) is a non-nominal
    # action on every slot: the env re-decodes, and the R2.1 KPI columns must
    # record the applied residual and the engagement.
    cols = _make_columns(n=16, seed=11)
    replay = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
    common = dict(
        env_config=load_env_config(_ENV_YAML),
        reward=ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example()),
        trust_scorer=_ConstantScorer(0.9),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        decode_model=_StubDecode(),
        seed=0,
    )
    engaged = _DRIVER._ppo_columns(replay, _ConstantPolicy([0.6, 0.0, 0.0, 0.0]), **common)
    assert np.all(engaged["intervened"])
    assert np.all(engaged["delta_zt_db"] != 0.0)
    # The zero action is the nominal passthrough: no residual, no engagement.
    passthrough = _DRIVER._ppo_columns(replay, _ConstantPolicy([0.0, 0.0, 0.0, 0.0]), **common)
    assert not np.any(passthrough["intervened"])
    np.testing.assert_array_equal(passthrough["delta_zt_db"], np.zeros(replay.n_slots))


def test_ppo_columns_zero_action_matches_frozen_outcome() -> None:
    cols = _make_columns(n=16, seed=5)
    replay = ScenarioReplay.from_columns(cols, scenario_id="s0", window=10)
    defended = _DRIVER._ppo_columns(
        replay,
        _ConstantPolicy([0.0, 0.0, 0.0, 0.0]),
        env_config=load_env_config(_ENV_YAML),
        reward=ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example()),
        trust_scorer=_ConstantScorer(0.9),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        decode_model=_StubDecode(),
        seed=0,
    )
    # Zero action is the nominal passthrough: emitted MCS equals the frozen MCS.
    np.testing.assert_array_equal(defended["mcs"], np.asarray(cols["mcs"]))
    np.testing.assert_array_equal(defended["decoded"], np.asarray(cols["decoded"]).astype(bool))


# ---------------------------------------------------------------------------
# Hard-guard leg reconstruction
# ---------------------------------------------------------------------------


def test_hard_guard_below_threshold_passes_host_through() -> None:
    cols = _make_columns(n=20, seed=6)
    n = len(cols["mcs"])
    z_low = np.zeros(n)  # every slot below theta -> pure passthrough
    guarded = _DRIVER._hard_guard_columns(
        cols,
        z_low,
        theta_trust=0.5,
        conservative_mcs=0,
        conservative_rank=1,
        decode_model=_StubDecode(),
        scenario_id="s0",
        base_seed=0,
    )
    np.testing.assert_array_equal(guarded["mcs"], np.asarray(cols["mcs"]).astype(int))
    np.testing.assert_array_equal(guarded["decoded"], np.asarray(cols["decoded"]).astype(bool))


def test_hard_guard_above_threshold_clamps_and_is_reproducible() -> None:
    cols = _make_columns(n=20, seed=7)
    n = len(cols["mcs"])
    z_high = np.ones(n)  # every slot quarantined -> clamp + re-decode
    kwargs = dict(
        theta_trust=0.5,
        conservative_mcs=0,
        conservative_rank=1,
        decode_model=_StubDecode(),
        scenario_id="s0",
        base_seed=0,
    )
    a = _DRIVER._hard_guard_columns(cols, z_high, **kwargs)
    b = _DRIVER._hard_guard_columns(cols, z_high, **kwargs)
    # Every guarded slot clamps to the conservative MCS.
    assert np.all(a["mcs"] == 0)
    assert np.all(a["rank"] == 1)
    # The stable per-scenario decode RNG makes the leg byte-reproducible.
    np.testing.assert_array_equal(a["decoded"], b["decoded"])
    # R2.1 KPI columns: the clamp IS the intervention; the guard has no
    # residual path.
    assert set(a.keys()) == set(_ENV_SLOT_KEYS) | set(_DRIVER._KPI_COLUMN_KEYS)
    assert np.all(a["intervened"])
    np.testing.assert_array_equal(a["delta_zt_db"], np.zeros(n))


def test_hard_guard_kpi_columns_off_below_threshold() -> None:
    cols = _make_columns(n=12, seed=13)
    n = len(cols["mcs"])
    guarded = _DRIVER._hard_guard_columns(
        cols,
        np.zeros(n),  # every slot trusted -> pure passthrough, no engagement
        theta_trust=0.5,
        conservative_mcs=0,
        conservative_rank=1,
        decode_model=_StubDecode(),
        scenario_id="s0",
        base_seed=0,
    )
    assert not np.any(guarded["intervened"])
    np.testing.assert_array_equal(guarded["delta_zt_db"], np.zeros(n))


class _FloorEnforcingDecode:
    """Decode stub that mimics the vendored SALAD table's exact-match contract.

    Its schedulable floor is MCS 3; ``decode`` RAISES on any MCS below the
    floor, exactly as ``salad_bler_db`` does on a row not present in the sigmoid
    table. This is the stub that reproduces the reported crash: an unresolved
    ``conservative_mcs=0`` would hit ``decode(mcs=0)`` and raise here. The
    driver must resolve the clamp against the floor before decoding.
    """

    floor = 3

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        del mcs_table_index
        return self.floor if sinr_db < 0 else 27

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        del mcs_table_index
        if int(mcs) < self.floor:
            raise ValueError(f"MCS {mcs} not present in table; available MCS start at {self.floor}")
        layers = np.asarray(per_layer_sinr_db, dtype=np.float64).reshape(-1)
        eff = float(np.min(layers)) if layers.size else 0.0
        bler = float(1.0 / (1.0 + np.exp(eff - mcs)))
        return DecodeOutcome(bler=bler, decoded=bool(rng.random() >= bler), code_rate=0.5)


def test_conservative_mcs_resolves_above_table_floor_before_decode() -> None:
    # Regression for the SALAD exact-match crash: the argparse default of 0 must
    # be resolved to the decode model's floor (3) BEFORE any guarded decode, or
    # the exact-match table lookup raises. This wires the resolver + guard the
    # way main does.
    model = _FloorEnforcingDecode()
    resolved = _DRIVER._resolve_conservative_mcs(model, 0)
    assert resolved == model.floor

    cols = _make_columns(n=16, seed=9)
    n = len(cols["mcs"])
    guarded = _DRIVER._hard_guard_columns(
        cols,
        np.ones(n),  # all slots quarantined -> every slot re-decodes
        theta_trust=0.5,
        conservative_mcs=resolved,
        conservative_rank=1,
        decode_model=model,
        scenario_id="s0",
        base_seed=0,
    )
    # No slot emits below the floor, and the decode never raised.
    assert np.all(guarded["mcs"] >= model.floor)
    assert np.all(guarded["mcs"] == model.floor)


def test_unresolved_conservative_mcs_zero_would_crash_the_floor_model() -> None:
    # Proves the stub actually enforces the constraint the real SALAD table does
    # -- otherwise the regression above would pass vacuously.
    model = _FloorEnforcingDecode()
    cols = _make_columns(n=4, seed=1)
    with pytest.raises(ValueError, match="not present in table"):
        _DRIVER._hard_guard_columns(
            cols,
            np.ones(len(cols["mcs"])),
            theta_trust=0.5,
            conservative_mcs=0,  # unresolved -> below floor -> must raise
            conservative_rank=1,
            decode_model=model,
            scenario_id="s0",
            base_seed=0,
        )


def test_nominal_columns_projects_to_slot_schema() -> None:
    cols = _make_columns(n=12, seed=8)
    projected = _DRIVER._nominal_columns(cols)
    assert set(projected.keys()) == set(_ENV_SLOT_KEYS) | set(_DRIVER._KPI_COLUMN_KEYS)
    np.testing.assert_array_equal(projected["mcs"], np.asarray(cols["mcs"]))
    # R2.1: no guard exists on the nominal leg.
    assert not np.any(projected["intervened"])
    np.testing.assert_array_equal(projected["delta_zt_db"], np.zeros(12))
