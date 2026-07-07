"""Unit tests for the Sprint 8.1 resilient-LA eval pure core.

Exercises the torch-free / gymnasium-free surface of
``scripts/06_eval_resilient_la.py`` -- stratum resolvers, the per-scenario
metric bundle (:func:`scenario_metrics`), and the stratified cell aggregator
(:func:`resilient_la_cell`) -- on synthetic column dicts. No frozen release,
verifier checkpoint, or trained policy is required (the Sprint 8.1 DoD: the
pure stratify/aggregate core imports and tests on a host without the LFS
archive). The env / guard reconstruction paths (which need gymnasium and the
vendored SALAD LUT) are covered by the integration test.

The driver is loaded via ``importlib`` because ``06_eval_resilient_la.py`` is a
numbered CLI script, not an importable package module. It is registered in
``sys.modules`` before execution so that the module-level frozen dataclass's
``from __future__`` string annotations resolve.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")


def _load_driver() -> ModuleType:
    """Import ``scripts/06_eval_resilient_la.py`` as a module (torch-free path)."""
    path = _REPO_ROOT / "scripts" / "06_eval_resilient_la.py"
    spec = importlib.util.spec_from_file_location("resilient_la_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so the frozen dataclass's string annotations resolve.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Synthetic column builder (defended-column schema)
# ---------------------------------------------------------------------------


def _make_defended_columns(n: int = 24, *, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "mcs": rng.integers(0, 28, n),
        "rank": np.ones(n, dtype=np.int64),
        "decoded": rng.integers(0, 2, n).astype(bool),
        "code_rate": rng.uniform(0.3, 0.9, n),
        "num_prb": rng.integers(10, 50, n),
        "num_data_symbols": np.full(n, 12),
        "is_dl_slot": np.ones(n, dtype=bool),
        "num_allocated_re": rng.integers(100, 300, n),
        "urllc_packet_present": rng.integers(0, 2, n).astype(bool),
        "urllc_deadline_met": rng.integers(0, 2, n).astype(bool),
    }


# ---------------------------------------------------------------------------
# Stratum resolvers
# ---------------------------------------------------------------------------


def test_stratum_resolvers_and_key() -> None:
    tup = {
        "channel": "awgn",
        "attack": "over_report",
        "baseline": "olla",
        "traffic": "urllc",
        "strength_field": "over_db",
        "strength_value": 9.0,
    }
    stratum = _DRIVER._stratum_of_tuple(tup, _AXES)
    assert stratum["channel"] == "awgn"
    assert stratum["attack_family"] == "cqi_sinr_bias"
    assert stratum["strength"] == "over_db=9"
    assert stratum["baseline_controller"] == "olla"
    assert stratum["traffic_profile"] == "urllc"
    key = _DRIVER._stratum_key_str(stratum, _AXES)
    assert key == (
        "channel=awgn|attack_family=cqi_sinr_bias|strength=over_db=9|"
        "baseline_controller=olla|traffic_profile=urllc"
    )


def test_strength_stratum_none_and_float_quantization() -> None:
    assert _DRIVER._strength_stratum({"strength_value": None}) == "na"
    # A yaml binary-fraction wobble must not fork the strength label.
    a = _DRIVER._strength_stratum({"strength_field": "p_flip", "strength_value": 0.1 + 0.2})
    b = _DRIVER._strength_stratum({"strength_field": "p_flip", "strength_value": 0.3})
    assert a == b == "p_flip=0.3"


def test_validate_stratify_by_rejects_unknown_axis() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER._validate_stratify_by(["channel", "not_a_real_axis"])


def test_cell_shard_name_is_deterministic_and_safe() -> None:
    key = "channel=awgn|attack_family=cqi_sinr_bias"
    a = _DRIVER._cell_shard_name(key)
    b = _DRIVER._cell_shard_name(key)
    assert a == b
    assert a.startswith("cell_") and a.endswith(".json")
    assert "|" not in a and "=" not in a and "/" not in a


def test_stable_seed_is_deterministic_and_stream_distinct() -> None:
    s1 = _DRIVER._stable_seed("cellA", "full_ppo_zt_la", "empirical_bler")
    s2 = _DRIVER._stable_seed("cellA", "full_ppo_zt_la", "empirical_bler")
    s3 = _DRIVER._stable_seed("cellA", "full_ppo_zt_la", "outage_probability")
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < 2**31


# ---------------------------------------------------------------------------
# scenario_metrics
# ---------------------------------------------------------------------------


def test_scenario_metrics_keys_and_ranges() -> None:
    from metrics.rue import RUEParams

    cols = _make_defended_columns(seed=1)
    benign = _make_defended_columns(seed=2)
    # Default (defended leg): universal metrics only, no recovery key.
    m = _DRIVER.scenario_metrics(
        cols, benign, tau=0.1, rue_params=RUEParams.boccuzzi_example(), window_len=10
    )
    assert set(m.keys()) == set(_DRIVER._METRIC_NAMES)
    assert "recovery_time_slots" not in m
    assert 0.0 <= m["empirical_bler"] <= 1.0
    assert 0.0 <= m["outage_probability"] <= 1.0
    assert 0.0 <= m["deadline_miss_rate"] <= 1.0
    assert m["mcs_variance"] >= 0.0


def test_scenario_metrics_recovery_included_only_when_requested() -> None:
    from metrics.rue import RUEParams

    cols = _make_defended_columns(seed=1)
    benign = _make_defended_columns(seed=2)
    # Nominal leg: include_recovery=True adds exactly the recovery key.
    m = _DRIVER.scenario_metrics(
        cols,
        benign,
        tau=0.1,
        rue_params=RUEParams.boccuzzi_example(),
        window_len=10,
        include_recovery=True,
    )
    assert set(m.keys()) == set(_DRIVER._METRIC_NAMES) | {"recovery_time_slots"}
    assert m["recovery_time_slots"] >= 0.0


def test_scenario_metrics_recovery_nan_without_benign() -> None:
    from metrics.rue import RUEParams

    cols = _make_defended_columns(seed=3)
    # include_recovery with no benign leg -> nan recovery (key present, value nan).
    m = _DRIVER.scenario_metrics(
        cols,
        None,
        tau=0.1,
        rue_params=RUEParams.boccuzzi_example(),
        window_len=10,
        include_recovery=True,
    )
    assert np.isnan(m["recovery_time_slots"])


def test_bler_target_deviation_zero_when_under_target() -> None:
    from metrics.rue import RUEParams

    n = 20
    cols = _make_defended_columns(n=n, seed=4)
    cols["decoded"] = np.ones(n, dtype=bool)  # all decode -> empirical BLER 0
    cols["num_allocated_re"] = np.full(n, 200)
    m = _DRIVER.scenario_metrics(
        cols, None, tau=0.1, rue_params=RUEParams.boccuzzi_example(), window_len=10
    )
    assert m["empirical_bler"] == 0.0
    # bler_target_deviation is |BLER_emp - tau|; with BLER 0 and tau 0.1 it is 0.1.
    assert m["bler_target_deviation"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# resilient_la_cell aggregation
# ---------------------------------------------------------------------------


def _uniform_metric_block(value: float) -> dict[str, list[float]]:
    return {name: [value, value, value] for name in _DRIVER._METRIC_NAMES}


def test_resilient_la_cell_recovery_is_nominal_only() -> None:
    # The nominal leg's per-seed dict carries recovery_time_slots; defended legs
    # do not. resilient_la_cell must emit the recovery block for nominal only.
    nominal_block = _uniform_metric_block(0.5)
    nominal_block["recovery_time_slots"] = [12.0, 12.0, 12.0]
    cell = _DRIVER.resilient_la_cell(
        stratum={ax: "x" for ax in _AXES},
        stratify_by=_AXES,
        seeds=[0, 1, 2],
        per_controller_metrics={
            "nominal_no_defense": nominal_block,
            "hard_guard": _uniform_metric_block(0.2),
            "full_ppo_zt_la": _uniform_metric_block(0.2),
        },
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    assert "recovery_time_slots" in cell["controllers"]["nominal_no_defense"]
    assert cell["controllers"]["nominal_no_defense"]["recovery_time_slots"][
        "mean"
    ] == pytest.approx(12.0)
    assert "recovery_time_slots" not in cell["controllers"]["hard_guard"]
    assert "recovery_time_slots" not in cell["controllers"]["full_ppo_zt_la"]
    # recovery is not one of the universal metric names.
    assert "recovery_time_slots" not in _DRIVER._METRIC_NAMES
    assert _DRIVER._NOMINAL_ONLY_METRIC_NAMES == ("recovery_time_slots",)


def test_resilient_la_cell_structure_and_flags() -> None:
    stratum = {
        "channel": "awgn",
        "attack_family": "cqi_sinr_bias",
        "strength": "over_db=9",
        "baseline_controller": "olla",
        "traffic_profile": "urllc",
    }
    cell = _DRIVER.resilient_la_cell(
        stratum=stratum,
        stratify_by=_AXES,
        seeds=[0, 1, 2],
        per_controller_metrics={
            "nominal_no_defense": _uniform_metric_block(0.5),
            "full_ppo_zt_la": _uniform_metric_block(0.2),
        },
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    assert cell["n_seeds"] == 3
    assert cell["seeds"] == [0, 1, 2]
    assert cell["below_floor"] is False
    assert cell["oracle_mediated"] is True
    assert cell["bootstrap_resamples"] == 5000
    assert set(cell["controllers"]) == {"nominal_no_defense", "full_ppo_zt_la"}
    block = cell["controllers"]["full_ppo_zt_la"]["empirical_bler"]
    # A constant per-seed vector collapses to a point CI at the value.
    assert block["mean"] == pytest.approx(0.2)
    assert block["ci_lower"] == pytest.approx(0.2)
    assert block["ci_upper"] == pytest.approx(0.2)
    assert block["per_seed"] == [0.2, 0.2, 0.2]


def test_resilient_la_cell_below_floor_flag() -> None:
    cell = _DRIVER.resilient_la_cell(
        stratum={ax: "x" for ax in _AXES},
        stratify_by=_AXES,
        seeds=[7],
        per_controller_metrics={
            "nominal_no_defense": {name: [0.1] for name in _DRIVER._METRIC_NAMES}
        },
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    assert cell["n_seeds"] == 1
    assert cell["below_floor"] is True


def test_resilient_la_cell_nan_seeds_are_dropped_not_poisoning() -> None:
    metrics = {name: [0.4, float("nan"), 0.6] for name in _DRIVER._METRIC_NAMES}
    cell = _DRIVER.resilient_la_cell(
        stratum={ax: "x" for ax in _AXES},
        stratify_by=_AXES,
        seeds=[0, 1, 2],
        per_controller_metrics={"hard_guard": metrics},
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    block = cell["controllers"]["hard_guard"]["empirical_bler"]
    # Mean is over the two finite seeds (0.4, 0.6) -> 0.5; the nan is preserved
    # in the per-seed record but excluded from the bootstrap.
    assert block["mean"] == pytest.approx(0.5)
    assert any(np.isnan(v) for v in block["per_seed"])


def test_resilient_la_cell_bootstrap_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    metrics = {name: rng.uniform(0, 1, 8).tolist() for name in _DRIVER._METRIC_NAMES}
    kwargs = dict(
        stratum={ax: "x" for ax in _AXES},
        stratify_by=_AXES,
        seeds=list(range(8)),
        per_controller_metrics={"full_ppo_zt_la": metrics},
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    a = _DRIVER.resilient_la_cell(**kwargs)
    b = _DRIVER.resilient_la_cell(**kwargs)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_cell_is_byte_stable_json() -> None:
    cell = _DRIVER.resilient_la_cell(
        stratum={ax: "x" for ax in _AXES},
        stratify_by=_AXES,
        seeds=[0, 1],
        per_controller_metrics={"nominal_no_defense": _uniform_metric_block(0.33)},
        oracle_mediated=True,
        min_seeds_floor=2,
    )
    a = json.dumps(cell, sort_keys=True, indent=2)
    b = json.dumps(json.loads(a), sort_keys=True, indent=2)
    assert a == b


# ---------------------------------------------------------------------------
# tau resolution (regression: a non-PPO bundle must not be dereferenced)
# ---------------------------------------------------------------------------


def _bundle(name: str, *, is_ppo: bool, tau: float | None) -> object:
    """Construct a _ControllerBundle with just enough shape for _resolve_tau.

    A non-PPO bundle carries ``reward=None`` (the nominal / hard_guard legs);
    a PPO bundle carries a reward whose ``weights.reward.tau`` is set. Uses
    SimpleNamespace so the test needs no torch / reward-config import.
    """
    from types import SimpleNamespace

    reward = None
    if tau is not None:
        reward = SimpleNamespace(weights=SimpleNamespace(reward=SimpleNamespace(tau=tau)))
    return _DRIVER._ControllerBundle(
        name=name,
        is_ppo=is_ppo,
        policy=None,
        env_config=None,
        reward=reward,
        reward_params=None,
    )


def test_resolve_tau_skips_leading_non_ppo_bundle() -> None:
    # The dispatch order that triggered the AttributeError: nominal (reward=None)
    # first, PPO second. _resolve_tau must read tau from the PPO rung, not
    # dereference bundles[0].reward.
    bundles = [
        _bundle("nominal_no_defense", is_ppo=False, tau=None),
        _bundle("hard_guard", is_ppo=False, tau=None),
        _bundle("full_ppo_zt_la", is_ppo=True, tau=0.1),
    ]
    assert _DRIVER._resolve_tau(bundles) == pytest.approx(0.1)


def test_resolve_tau_default_when_no_ppo_bundle() -> None:
    bundles = [
        _bundle("nominal_no_defense", is_ppo=False, tau=None),
        _bundle("hard_guard", is_ppo=False, tau=None),
    ]
    assert _DRIVER._resolve_tau(bundles) == pytest.approx(0.1)
    assert _DRIVER._resolve_tau(bundles, default=0.05) == pytest.approx(0.05)


def test_resolve_tau_reads_first_ppo_rung() -> None:
    bundles = [
        _bundle("residual_lut_fixed", is_ppo=True, tau=0.2),
        _bundle("full_ppo_zt_la", is_ppo=True, tau=0.1),
    ]
    assert _DRIVER._resolve_tau(bundles) == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# conservative-MCS floor resolution (regression: SALAD table floor is MCS 3,
# not 0 -- a naive conservative_mcs=0 is unrepresentable and the exact-match
# lookup raises). The floor is derived from the decode model, not hardcoded.
# ---------------------------------------------------------------------------


class _FloorDecodeModel:
    """Decode model whose schedulable floor is MCS ``floor`` (mimics SALAD).

    ``mcs_from_sinr`` returns the floor at low SINR (the LUT fallback), matching
    the real model's contract; the driver probes exactly this to discover the
    representable floor.
    """

    def __init__(self, floor: int) -> None:
        self._floor = int(floor)

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        del mcs_table_index
        # Low SINR -> most conservative schedulable MCS (the table floor).
        return self._floor if sinr_db < 0 else self._floor + 10


def test_resolve_conservative_mcs_clamps_up_to_table_floor() -> None:
    model = _FloorDecodeModel(floor=3)
    # The reported bug: default request 0 must resolve to the table floor 3,
    # never a sub-floor MCS the exact-match lookup cannot represent.
    assert _DRIVER._resolve_conservative_mcs(model, 0) == 3
    assert _DRIVER._resolve_conservative_mcs(model, 1) == 3
    assert _DRIVER._resolve_conservative_mcs(model, 2) == 3


def test_resolve_conservative_mcs_keeps_explicit_higher_request() -> None:
    model = _FloorDecodeModel(floor=3)
    # An explicit request at or above the floor is honored verbatim.
    assert _DRIVER._resolve_conservative_mcs(model, 3) == 3
    assert _DRIVER._resolve_conservative_mcs(model, 7) == 7


def test_resolve_conservative_mcs_floor_zero_model() -> None:
    # A model whose floor is 0 (e.g. an analytic stub) leaves the default at 0.
    model = _FloorDecodeModel(floor=0)
    assert _DRIVER._resolve_conservative_mcs(model, 0) == 0


# ---------------------------------------------------------------------------
# strength-axis filter (runtime reduction: collapse the cube to the canonical
# operating point the figures report; defended metrics are strength-invariant)
# ---------------------------------------------------------------------------


class _FakeRelease:
    """Minimal release exposing ``.scenarios`` for _enumerate_attacked_cells."""

    def __init__(self, scenarios: list[dict]) -> None:
        self.scenarios = scenarios


def _scn(*, attack: str, strength: float | None, seed: int, baseline: str = "olla") -> dict:
    return {
        "scenario_tuple": {
            "channel": "awgn",
            "attack": attack,
            "attack_family": "cqi_sinr_bias",
            "strength_value": strength,
            "strength_field": "strength_db",
            "baseline": baseline,
            "traffic_profile": "urllc_low_rate_udp",
            "seed": seed,
        }
    }


def _release_with_strengths() -> _FakeRelease:
    scns = [
        _scn(attack="over_report", strength=strength, seed=seed)
        for strength in (3.0, 9.0, 21.0)
        for seed in (0, 1)
    ]
    scns.append(_scn(attack="null", strength=None, seed=0))  # null always excluded
    return _FakeRelease(scns)


def test_enumerate_strength_filter_keeps_only_requested_value() -> None:
    release = _release_with_strengths()
    cells = _DRIVER._enumerate_attacked_cells(release, stratify_by=_AXES, strength_values=[9.0])
    # Exactly one cell, and every entry in it is at 9.0 dB.
    assert len(cells) == 1
    (cell,) = cells.values()
    assert cell["coords"]["strength_value"] == pytest.approx(9.0)
    assert len(cell["entries"]) == 2  # two seeds at 9.0
    for e in cell["entries"]:
        assert e["scenario_tuple"]["strength_value"] == pytest.approx(9.0)


def test_enumerate_strength_filter_none_keeps_all_strengths() -> None:
    release = _release_with_strengths()
    cells = _DRIVER._enumerate_attacked_cells(release, stratify_by=_AXES, strength_values=None)
    strengths = {c["coords"]["strength_value"] for c in cells.values()}
    assert strengths == {3.0, 9.0, 21.0}


def test_enumerate_strength_filter_accepts_multiple_values() -> None:
    release = _release_with_strengths()
    cells = _DRIVER._enumerate_attacked_cells(
        release, stratify_by=_AXES, strength_values=[3.0, 21.0]
    )
    strengths = {c["coords"]["strength_value"] for c in cells.values()}
    assert strengths == {3.0, 21.0}


def test_enumerate_strength_filter_excludes_null_attack() -> None:
    release = _release_with_strengths()
    cells = _DRIVER._enumerate_attacked_cells(release, stratify_by=_AXES, strength_values=[9.0])
    for cell in cells.values():
        assert cell["coords"]["attack"] != "null"
