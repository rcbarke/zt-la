"""Unit tests for the Sprint R2.1 RL KPI metric module (K1, K2, K4, K7).

Covers :mod:`metrics.rl_kpis` on hand-computable synthetic column dicts, plus
the torch-free / gymnasium-free driver wiring in
``scripts/06_eval_resilient_la.py`` (the per-scenario :func:`scenario_rl_kpis`
bundle, the KPI-column stamping on the nominal leg, the KPI-aware cell
assembler, and the K1 threshold resolver). The env / hard-guard column
reconstruction paths (which need gymnasium and a decode model) carry their
KPI-column assertions in ``tests/integration/test_resilient_la_replay.py``.

Sprint-mandated tests (DEFENSE_PEER_REVIEW.md Sprint R2.1):

* ``test_constraint_satisfaction_bounds`` -- K1 on a synthetic cell with
  known BLER / p99 verifies the four rates.
* ``test_intervention_rate_zero_when_passthrough`` -- a ``delta_zt = 0``
  trace reports intervention 0.0 and FR 0.0 on an honest leg.
* ``test_delta_rue_good_sign`` -- K4 positive when the controller beats the
  guard.
* ``test_non_fabrication_holds`` -- K7 flags any ``RUEgood > RUEsched`` leg
  loud.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from metrics.rl_kpis import (  # noqa: E402
    CONSTRAINT_NAMES,
    KPI_THRESHOLD_KEYS,
    GoodputFabricationError,
    RLKPIError,
    constraint_satisfaction_rates,
    delta_rue_good_above_quarantine,
    false_reject_rate,
    intervention_rate,
    non_fabrication_check,
    realized_constraints,
)
from metrics.rue import RUEParams  # noqa: E402

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")

_THRESHOLDS = {"tau": 0.1, "epsilon_tail": 0.01, "epsilon_fr": 0.05, "epsilon_osc": 0.1}

_PARAMS = RUEParams.boccuzzi_example()


def _load_driver() -> ModuleType:
    """Import ``scripts/06_eval_resilient_la.py`` as a module (torch-free path)."""
    path = _REPO_ROOT / "scripts" / "06_eval_resilient_la.py"
    spec = importlib.util.spec_from_file_location("resilient_la_driver_rl_kpis", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Synthetic column builders (defended-column schema + R2.1 KPI columns)
# ---------------------------------------------------------------------------


def _columns(
    n: int = 20,
    *,
    decoded: np.ndarray | None = None,
    mcs: np.ndarray | None = None,
    rank: np.ndarray | None = None,
    intervened: np.ndarray | None = None,
    delta_zt_db: np.ndarray | None = None,
    urllc_present: np.ndarray | None = None,
    urllc_met: np.ndarray | None = None,
    is_dl_slot: np.ndarray | None = None,
    code_rate: float = 0.5,
) -> dict[str, np.ndarray]:
    """Deterministic defended-leg bundle with every knob overridable."""

    def _default(value: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
        return np.asarray(fallback if value is None else value)

    return {
        "mcs": _default(mcs, np.full(n, 10, dtype=np.int64)),
        "rank": _default(rank, np.ones(n, dtype=np.int64)),
        "decoded": _default(decoded, np.ones(n, dtype=bool)),
        "code_rate": np.full(n, float(code_rate)),
        "num_prb": np.full(n, 20, dtype=np.int64),
        "num_data_symbols": np.full(n, 12, dtype=np.int64),
        "is_dl_slot": _default(is_dl_slot, np.ones(n, dtype=bool)),
        "num_allocated_re": np.full(n, 200, dtype=np.int64),
        "urllc_packet_present": _default(urllc_present, np.zeros(n, dtype=bool)),
        "urllc_deadline_met": _default(urllc_met, np.ones(n, dtype=bool)),
        "delta_zt_db": _default(delta_zt_db, np.zeros(n, dtype=np.float64)),
        "intervened": _default(intervened, np.zeros(n, dtype=bool)),
    }


# ---------------------------------------------------------------------------
# K2 -- intervention rate / false-reject rate
# ---------------------------------------------------------------------------


def test_intervention_rate_zero_when_passthrough() -> None:
    # Sprint-mandated: a delta_zt=0 passthrough trace reports intervention
    # 0.0, and the same bundle read as an honest leg reports FR 0.0.
    cols = _columns(n=16)
    assert intervention_rate(cols) == pytest.approx(0.0)
    assert false_reject_rate(cols) == pytest.approx(0.0)


def test_intervention_rate_counts_dl_slots_only() -> None:
    n = 10
    intervened = np.zeros(n, dtype=bool)
    intervened[:4] = True  # 4 engagements ...
    is_dl = np.ones(n, dtype=bool)
    is_dl[:2] = False  # ... two of which land on non-DL slots
    cols = _columns(n=n, intervened=intervened, is_dl_slot=is_dl)
    # 2 intervened DL slots / 8 DL slots.
    assert intervention_rate(cols) == pytest.approx(2.0 / 8.0)


def test_intervention_rate_nan_when_no_dl_slots() -> None:
    cols = _columns(n=6, is_dl_slot=np.zeros(6, dtype=bool))
    assert np.isnan(intervention_rate(cols))


def test_false_reject_rate_restricts_to_honest_slots() -> None:
    n = 10
    intervened = np.zeros(n, dtype=bool)
    intervened[0] = True  # honest slot quarantined -> the only false reject
    intervened[5] = True  # attacked slot quarantined -> NOT a false reject
    cols = _columns(n=n, intervened=intervened)
    is_attacked = np.zeros(n, dtype=np.int64)
    is_attacked[5:] = 1
    cols["is_attacked"] = is_attacked
    # 1 honest engagement / 5 honest DL slots.
    assert false_reject_rate(cols) == pytest.approx(1.0 / 5.0)


def test_missing_intervened_column_fails_loud() -> None:
    cols = _columns(n=8)
    del cols["intervened"]
    with pytest.raises(RLKPIError, match="intervened"):
        intervention_rate(cols)
    with pytest.raises(RLKPIError, match="intervened"):
        false_reject_rate(cols)


# ---------------------------------------------------------------------------
# K1 -- constraint satisfaction
# ---------------------------------------------------------------------------


def test_constraint_satisfaction_bounds() -> None:
    # Sprint-mandated: known BLER / p99 verify the four rates on a synthetic
    # cell. 20 DL slots, 2 decode failures -> J_BLER = 0.10 <= tau (pass at
    # the boundary); no URLLC packets -> J_p99 = 0.0 <= 0.01; constant MCS /
    # rank -> J_osc = 0.0 <= 0.1; honest leg never intervenes -> J_FR = 0.0.
    n = 20
    decoded = np.ones(n, dtype=bool)
    decoded[[3, 11]] = False
    attacked = _columns(n=n, decoded=decoded)
    honest = _columns(n=n)
    realized = realized_constraints(attacked, honest_columns=honest)
    assert realized["j_bler"] == pytest.approx(0.10)
    assert realized["j_p99_urllc"] == pytest.approx(0.0)
    assert realized["j_fr"] == pytest.approx(0.0)
    assert realized["j_osc"] == pytest.approx(0.0)
    sat = constraint_satisfaction_rates(attacked, _THRESHOLDS, honest_columns=honest)
    assert set(sat.keys()) == set(CONSTRAINT_NAMES)
    assert sat == {"j_bler": 1.0, "j_p99_urllc": 1.0, "j_fr": 1.0, "j_osc": 1.0}

    # Push BLER over tau: 5/20 = 0.25 > 0.1 -> j_bler unsatisfied, rest hold.
    decoded_bad = np.ones(n, dtype=bool)
    decoded_bad[:5] = False
    attacked_bad = _columns(n=n, decoded=decoded_bad)
    sat_bad = constraint_satisfaction_rates(attacked_bad, _THRESHOLDS, honest_columns=honest)
    assert sat_bad["j_bler"] == 0.0
    assert sat_bad["j_p99_urllc"] == 1.0
    assert sat_bad["j_osc"] == 1.0

    # Violate the FR bound on the honest leg: 2/20 = 0.1 > epsilon_fr = 0.05.
    fr_intervened = np.zeros(n, dtype=bool)
    fr_intervened[[0, 1]] = True
    honest_fr = _columns(n=n, intervened=fr_intervened)
    sat_fr = constraint_satisfaction_rates(attacked, _THRESHOLDS, honest_columns=honest_fr)
    assert sat_fr["j_fr"] == 0.0

    # Violate the tail bound: every URLLC packet misses -> p99 = 1.0 > 0.01.
    urllc = np.ones(n, dtype=bool)
    attacked_tail = _columns(
        n=n, urllc_present=urllc, urllc_met=np.zeros(n, dtype=bool), decoded=decoded
    )
    sat_tail = constraint_satisfaction_rates(attacked_tail, _THRESHOLDS, honest_columns=honest)
    assert sat_tail["j_p99_urllc"] == 0.0

    # Violate the oscillation bound: alternating MCS reverses every slot.
    mcs_osc = np.where(np.arange(n) % 2 == 0, 10, 20).astype(np.int64)
    attacked_osc = _columns(n=n, mcs=mcs_osc)
    sat_osc = constraint_satisfaction_rates(attacked_osc, _THRESHOLDS, honest_columns=honest)
    assert sat_osc["j_osc"] == 0.0


def test_constraint_satisfaction_nan_j_fr_propagates() -> None:
    # An unmeasurable J_FR (no honest DL slots) must be nan, never a free 1.0.
    attacked = _columns(n=8)
    honest_empty = _columns(n=8, is_dl_slot=np.zeros(8, dtype=bool))
    sat = constraint_satisfaction_rates(attacked, _THRESHOLDS, honest_columns=honest_empty)
    assert np.isnan(sat["j_fr"])
    assert sat["j_bler"] == 1.0


def test_thresholds_validation_fails_loud() -> None:
    attacked = _columns(n=8)
    with pytest.raises(RLKPIError, match="missing required key"):
        constraint_satisfaction_rates(attacked, {"tau": 0.1})
    bad_tau = dict(_THRESHOLDS)
    bad_tau["tau"] = 1.5
    with pytest.raises(RLKPIError, match="tau must be in"):
        constraint_satisfaction_rates(attacked, bad_tau)
    bad_eps = dict(_THRESHOLDS)
    bad_eps["epsilon_fr"] = -0.1
    with pytest.raises(RLKPIError, match="epsilon_fr"):
        constraint_satisfaction_rates(attacked, bad_eps)
    assert KPI_THRESHOLD_KEYS == ("tau", "epsilon_tail", "epsilon_fr", "epsilon_osc")


# ---------------------------------------------------------------------------
# K4 -- goodput recovery above quarantine
# ---------------------------------------------------------------------------


def test_delta_rue_good_sign() -> None:
    # Sprint-mandated: positive when the controller beats the guard. The
    # controller decodes every slot; the guard decodes half; the honest leg
    # cancels analytically (asserted below by swapping it out).
    n = 20
    honest = _columns(n=n)
    controller = _columns(n=n)
    guard_decoded = np.zeros(n, dtype=bool)
    guard_decoded[: n // 2] = True
    guard = _columns(n=n, decoded=guard_decoded)

    k4 = delta_rue_good_above_quarantine(honest, controller, guard, _PARAMS)
    assert k4 > 0.0

    # Antisymmetry: the guard measured against itself is exactly zero, and
    # swapping controller/guard flips the sign.
    assert delta_rue_good_above_quarantine(honest, guard, guard, _PARAMS) == pytest.approx(0.0)
    assert delta_rue_good_above_quarantine(honest, guard, controller, _PARAMS) == pytest.approx(-k4)

    # The honest leg cancels: any honest baseline yields the same K4.
    other_honest = _columns(n=n, decoded=guard_decoded)
    k4_other = delta_rue_good_above_quarantine(other_honest, controller, guard, _PARAMS)
    assert k4_other == pytest.approx(k4)


# ---------------------------------------------------------------------------
# K7 -- goodput non-fabrication (fail-loud attestation)
# ---------------------------------------------------------------------------


def test_non_fabrication_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sprint-mandated: K7 passes (returns True) on a well-formed leg and
    # flags any RUEgood > RUEsched leg loud. rue_good <= rue_sched is
    # arithmetic-impossible on shared columns (the binary q_t surrogate),
    # so the violation is injected by patching the RUE terms the checker
    # reads -- exactly the decode-accounting-bug scenario K7 exists to
    # catch, without depending on the checker's internal call order.
    cols = _columns(n=16)
    assert non_fabrication_check(cols, _PARAMS) is True

    import metrics.rl_kpis as rl_kpis_module

    monkeypatch.setattr(rl_kpis_module, "rue_good", lambda window, params: 0.9)
    monkeypatch.setattr(rl_kpis_module, "rue_sched", lambda window, params: 0.5)
    with pytest.raises(GoodputFabricationError, match="RUEgood"):
        non_fabrication_check(cols, _PARAMS, leg_id="unit-test-leg")

    # tol absorbs float64 accumulation only: a sub-tolerance excess passes.
    monkeypatch.setattr(rl_kpis_module, "rue_good", lambda window, params: 0.5 + 1e-12)
    assert non_fabrication_check(cols, _PARAMS) is True


# ---------------------------------------------------------------------------
# Driver wiring: scenario_rl_kpis
# ---------------------------------------------------------------------------


def test_scenario_rl_kpis_keys_and_hard_guard_contract() -> None:
    n = 20
    attacked = _columns(n=n, intervened=np.concatenate([np.ones(5, bool), np.zeros(15, bool)]))
    honest = _columns(n=n)
    guard_decoded = np.zeros(n, dtype=bool)
    guard_decoded[:10] = True
    guard = _columns(n=n, decoded=guard_decoded)

    kpis = _DRIVER.scenario_rl_kpis(
        attacked,
        honest,
        thresholds=_THRESHOLDS,
        rue_params=_PARAMS,
        hard_guard_attacked_columns=guard,
    )
    assert set(kpis.keys()) == set(_DRIVER._RL_KPI_METRIC_NAMES)
    assert kpis["k2_intervention_rate"] == pytest.approx(5.0 / 20.0)
    assert kpis["k2_false_reject_rate_honest"] == pytest.approx(0.0)
    assert kpis["k4_delta_rue_good_above_quarantine"] > 0.0

    # The hard guard's own K4 is 0.0 by construction.
    guard_kpis = _DRIVER.scenario_rl_kpis(
        guard,
        honest,
        thresholds=_THRESHOLDS,
        rue_params=_PARAMS,
        hard_guard_attacked_columns=guard,
        is_hard_guard=True,
    )
    assert guard_kpis["k4_delta_rue_good_above_quarantine"] == pytest.approx(0.0)

    # No hard guard dispatched -> K4 is nan (dropped by the bootstrap),
    # never a silent zero.
    no_guard = _DRIVER.scenario_rl_kpis(
        attacked,
        honest,
        thresholds=_THRESHOLDS,
        rue_params=_PARAMS,
        hard_guard_attacked_columns=None,
    )
    assert np.isnan(no_guard["k4_delta_rue_good_above_quarantine"])


# ---------------------------------------------------------------------------
# Driver wiring: KPI columns on the nominal leg
# ---------------------------------------------------------------------------


def test_nominal_columns_stamp_kpi_columns() -> None:
    n = 12
    frozen = _columns(n=n)
    # The frozen columns never carry the KPI columns; the projection
    # synthesizes them.
    del frozen["delta_zt_db"]
    del frozen["intervened"]
    projected = _DRIVER._nominal_columns(frozen)
    expected_keys = set(_DRIVER._SLOT_OUTCOME_KEYS) | set(_DRIVER._KPI_COLUMN_KEYS)
    assert set(projected.keys()) == expected_keys
    np.testing.assert_array_equal(projected["delta_zt_db"], np.zeros(n))
    np.testing.assert_array_equal(projected["intervened"], np.zeros(n, dtype=bool))
    # And the stamped bundle feeds the K2 functions directly.
    assert intervention_rate(projected) == pytest.approx(0.0)
    assert false_reject_rate(projected) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Driver wiring: KPI-aware cell assembly + K7 attestation emission
# ---------------------------------------------------------------------------


def _stratum() -> dict[str, str]:
    return {
        "channel": "awgn",
        "attack_family": "cqi_sinr_bias",
        "strength": "over_db=9",
        "baseline_controller": "olla",
        "traffic_profile": "urllc",
    }


def test_cell_emits_kpi_blocks_and_attestation() -> None:
    metrics = {name: [0.5, 0.5, 0.5] for name in _DRIVER._METRIC_NAMES}
    metrics.update({name: [1.0, 1.0, 0.0] for name in _DRIVER._RL_KPI_METRIC_NAMES})
    cell = _DRIVER.resilient_la_cell(
        stratum=_stratum(),
        stratify_by=_AXES,
        seeds=[0, 1, 2],
        per_controller_metrics={"full_ppo_zt_la": metrics},
        oracle_mediated=True,
        min_seeds_floor=3,
        attestations={"k7_non_fabrication": {"checked": 3, "passed": 3}},
    )
    block = cell["controllers"]["full_ppo_zt_la"]
    for name in _DRIVER._RL_KPI_METRIC_NAMES:
        assert name in block, f"KPI {name} missing from cell block"
        assert block[name]["mean"] == pytest.approx(2.0 / 3.0)
        assert block[name]["per_seed"] == [1.0, 1.0, 0.0]
    assert cell["attestations"] == {"k7_non_fabrication": {"checked": 3, "passed": 3}}
    # Byte-stable JSON (the checkpoint/resume discipline).
    a = json.dumps(cell, sort_keys=True, indent=2)
    b = json.dumps(cell, sort_keys=True, indent=2)
    assert a == b


def test_cell_without_kpi_vectors_is_unchanged() -> None:
    # Presence-gating: a pre-R2.1 metric mapping emits no KPI blocks and no
    # attestations key -- the Sprint-8.1 fixtures stay byte-identical.
    metrics = {name: [0.1, 0.2] for name in _DRIVER._METRIC_NAMES}
    cell = _DRIVER.resilient_la_cell(
        stratum=_stratum(),
        stratify_by=_AXES,
        seeds=[0, 1],
        per_controller_metrics={"nominal_no_defense": metrics},
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    block = cell["controllers"]["nominal_no_defense"]
    for name in _DRIVER._RL_KPI_METRIC_NAMES:
        assert name not in block
    assert "attestations" not in cell


def test_kpi_nan_seeds_dropped_by_bootstrap() -> None:
    # A K4 vector with a nan seed (hard guard absent on one dispatch) must
    # not poison the cell mean.
    metrics = {name: [0.5, 0.5] for name in _DRIVER._METRIC_NAMES}
    metrics["k4_delta_rue_good_above_quarantine"] = [0.2, float("nan")]
    cell = _DRIVER.resilient_la_cell(
        stratum=_stratum(),
        stratify_by=_AXES,
        seeds=[0, 1],
        per_controller_metrics={"full_ppo_zt_la": metrics},
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    block = cell["controllers"]["full_ppo_zt_la"]["k4_delta_rue_good_above_quarantine"]
    assert block["mean"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# Driver wiring: K1 threshold resolution
# ---------------------------------------------------------------------------


def _bundle(name: str, *, is_ppo: bool, epsilons: tuple[float, float, float] | None = None):
    reward = None
    if epsilons is not None:
        tail, fr, osc = epsilons
        reward = SimpleNamespace(
            weights=SimpleNamespace(
                reward=SimpleNamespace(tau=0.1),
                duals=SimpleNamespace(epsilon_tail=tail, epsilon_fr=fr, epsilon_osc=osc),
            )
        )
    return _DRIVER._ControllerBundle(
        name=name,
        is_ppo=is_ppo,
        policy=None,
        env_config=None,
        reward=reward,
        reward_params=None,
    )


def test_resolve_kpi_thresholds_reads_ppo_duals() -> None:
    bundles = [
        _bundle("nominal_no_defense", is_ppo=False),
        _bundle("full_ppo_zt_la", is_ppo=True, epsilons=(0.02, 0.06, 0.2)),
    ]
    th = _DRIVER._resolve_kpi_thresholds(bundles, tau=0.1)
    assert th == {"tau": 0.1, "epsilon_tail": 0.02, "epsilon_fr": 0.06, "epsilon_osc": 0.2}


def test_resolve_kpi_thresholds_defaults_without_ppo() -> None:
    bundles = [
        _bundle("nominal_no_defense", is_ppo=False),
        _bundle("hard_guard", is_ppo=False),
    ]
    th = _DRIVER._resolve_kpi_thresholds(bundles, tau=0.1)
    assert th == {"tau": 0.1, "epsilon_tail": 0.01, "epsilon_fr": 0.05, "epsilon_osc": 0.1}
    # The pinned defaults mirror ppo_zt_la.reward.DualAscentConfig.
    from ppo_zt_la.reward import DualAscentConfig

    cfg = DualAscentConfig()
    assert th["epsilon_tail"] == pytest.approx(cfg.epsilon_tail)
    assert th["epsilon_fr"] == pytest.approx(cfg.epsilon_fr)
    assert th["epsilon_osc"] == pytest.approx(cfg.epsilon_osc)
