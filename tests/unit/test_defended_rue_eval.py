"""Unit tests for the Sprint 8.2 defended-RUE eval pure core.

Exercises the torch-free / release-free surface of ``scripts/07_eval_rue.py``:
the paired RUE contrast (:func:`paired_contrast`), the per-stratum Pareto ladder
verdict (:func:`ladder_verdict`), the cell builder (:func:`defended_rue_cell`),
the verdict roll-up (:func:`ladder_summary`), and the source loader's LFS-pointer
guard (:func:`load_source_metrics`). The driver is a deterministic post-process
of the Sprint 8.1 ``resilient_la_metrics.json``, so every test runs on synthetic
source cells with no frozen release, checkpoint, or heavy dependency (the Sprint
8.2 DoD).

The driver is loaded via ``importlib`` because ``07_eval_rue.py`` is a numbered
CLI script, not an importable package module (mirrors the Sprint 8.1 test).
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
    """Import ``scripts/07_eval_rue.py`` as a module (release-free path)."""
    path = _REPO_ROOT / "scripts" / "07_eval_rue.py"
    spec = importlib.util.spec_from_file_location("defended_rue_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Synthetic Sprint-8.1 source-cell builders
# ---------------------------------------------------------------------------


def _block(mean: float, per_seed: list[float] | None = None) -> dict[str, object]:
    """A Sprint-8.1 metric block: mean + point CI + per-seed vector."""
    ps = [mean, mean, mean] if per_seed is None else list(per_seed)
    return {"mean": mean, "ci_lower": mean, "ci_upper": mean, "per_seed": ps}


def _controller(
    *,
    bler: float,
    p99: float,
    rue_good: float,
    rue_waste: float,
    good_per_seed: list[float] | None = None,
    waste_per_seed: list[float] | None = None,
) -> dict[str, object]:
    """A Sprint-8.1 controller block with the four metrics 8.2 consumes."""
    return {
        "empirical_bler": _block(bler),
        "urllc_deadline_miss_p99": _block(p99),
        "rue_good": _block(rue_good, good_per_seed),
        "rue_waste": _block(rue_waste, waste_per_seed),
    }


def _source_cell(
    controllers: dict[str, dict[str, object]], *, seeds: list[int]
) -> dict[str, object]:
    return {
        "stratum": {ax: "x" for ax in _AXES},
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "below_floor": len(seeds) < 2,
        "oracle_mediated": True,
        "controllers": controllers,
    }


# ---------------------------------------------------------------------------
# paired_contrast
# ---------------------------------------------------------------------------


def test_paired_contrast_delta_good_sign() -> None:
    # delta_good = defended - nominal; positive means the defense recovered goodput.
    out = _DRIVER.paired_contrast([0.4, 0.5], [0.3, 0.3], mode="delta_good")
    assert out == pytest.approx([0.1, 0.2])


def test_paired_contrast_waste_reduction_sign() -> None:
    # waste_reduction = nominal - defended; positive means the defense cut waste.
    out = _DRIVER.paired_contrast([0.1, 0.2], [0.3, 0.3], mode="waste_reduction")
    assert out == pytest.approx([0.2, 0.1])


def test_paired_contrast_length_mismatch_raises() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.paired_contrast([0.1, 0.2, 0.3], [0.1, 0.2], mode="delta_good")


def test_paired_contrast_unknown_mode_raises() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.paired_contrast([0.1], [0.1], mode="not_a_mode")


def test_paired_contrast_nan_propagates_per_pair() -> None:
    out = _DRIVER.paired_contrast([0.4, float("nan")], [0.3, 0.3], mode="delta_good")
    assert out[0] == pytest.approx(0.1)
    assert np.isnan(out[1])


# ---------------------------------------------------------------------------
# ladder_verdict
# ---------------------------------------------------------------------------


def test_verdict_ppo_dominant_when_better_on_all_axes() -> None:
    controllers = {
        "hard_guard": _controller(bler=0.10, p99=0.10, rue_good=0.20, rue_waste=0.20),
        "full_ppo_zt_la": _controller(bler=0.05, p99=0.05, rue_good=0.40, rue_waste=0.10),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["verdict"] == "ppo_dominant"
    assert v["ladder_choice"] == "full_ppo_zt_la"
    assert v["ppo_worse_axes"] == []
    assert set(v["hard_guard_worse_axes"]) == {
        "empirical_bler",
        "urllc_deadline_miss_p99",
        "rue_good",
    }


def test_verdict_hard_guard_dominant_when_better_on_all_axes() -> None:
    controllers = {
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.30, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.40, p99=0.40, rue_good=0.10, rue_waste=0.30),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["verdict"] == "hard_guard_dominant"
    assert v["ladder_choice"] == "hard_guard"
    assert v["hard_guard_worse_axes"] == []


def test_verdict_tie_when_incomparable_defers_to_guard() -> None:
    # PPO better on rue_good, worse on BLER/p99 -> neither dominates -> tie.
    controllers = {
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.23, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.15, p99=0.22, rue_good=0.25, rue_waste=0.20),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["verdict"] == "tie"
    assert v["ladder_choice"] == "hard_guard"
    assert set(v["ppo_worse_axes"]) == {"empirical_bler", "urllc_deadline_miss_p99"}
    assert v["hard_guard_worse_axes"] == ["rue_good"]


def test_verdict_tolerance_flips_marginal_tie_to_ppo_dominant() -> None:
    # PPO's only deficit is a sub-tol p99 edge; at tol >= that edge PPO dominates.
    controllers = {
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.008, p99=0.016, rue_good=0.42, rue_waste=0.10),
    }
    assert _DRIVER.ladder_verdict(controllers, tol=0.0)["verdict"] == "tie"
    assert _DRIVER.ladder_verdict(controllers, tol=0.02)["verdict"] == "ppo_dominant"


def test_verdict_def_g2_passthrough_when_ppo_equals_nominal() -> None:
    nominal = _controller(bler=0.15, p99=0.21, rue_good=0.27, rue_waste=0.30)
    controllers = {
        "nominal_no_defense": nominal,
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.15, p99=0.21, rue_good=0.27, rue_waste=0.30),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["def_g2_passthrough"] is True


def test_verdict_no_passthrough_when_ppo_differs_from_nominal() -> None:
    nominal = _controller(bler=0.15, p99=0.21, rue_good=0.27, rue_waste=0.30)
    controllers = {
        "nominal_no_defense": nominal,
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.05, p99=0.05, rue_good=0.40, rue_waste=0.10),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["def_g2_passthrough"] is False


def test_verdict_na_when_prevention_rung_missing() -> None:
    controllers = {
        "nominal_no_defense": _controller(bler=0.15, p99=0.21, rue_good=0.27, rue_waste=0.30),
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["verdict"] == "na"
    assert v["ladder_choice"] == "na"
    assert "missing" in v["reason"]


def test_verdict_na_on_nan_objective() -> None:
    controllers = {
        "hard_guard": _controller(bler=float("nan"), p99=0.0, rue_good=0.22, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.05, p99=0.05, rue_good=0.40, rue_waste=0.10),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert v["verdict"] == "na"
    assert "nan" in v["reason"]


# ---------------------------------------------------------------------------
# defended_rue_cell
# ---------------------------------------------------------------------------


def test_defended_rue_cell_structure_and_propagation() -> None:
    controllers = {
        "nominal_no_defense": _controller(
            bler=0.15,
            p99=0.21,
            rue_good=0.30,
            rue_waste=0.25,
            good_per_seed=[0.30, 0.30, 0.30],
            waste_per_seed=[0.25, 0.25, 0.25],
        ),
        "hard_guard": _controller(
            bler=0.10,
            p99=0.10,
            rue_good=0.22,
            rue_waste=0.05,
            good_per_seed=[0.22, 0.22, 0.22],
            waste_per_seed=[0.05, 0.05, 0.05],
        ),
        "full_ppo_zt_la": _controller(
            bler=0.05,
            p99=0.05,
            rue_good=0.40,
            rue_waste=0.10,
            good_per_seed=[0.40, 0.40, 0.40],
            waste_per_seed=[0.10, 0.10, 0.10],
        ),
    }
    src = _source_cell(controllers, seeds=[0, 1, 2])
    cell = _DRIVER.defended_rue_cell(
        cell_key="k",
        source_cell=src,
        defended_controllers=("hard_guard", "full_ppo_zt_la"),
    )
    assert cell["n_seeds"] == 3
    assert cell["seeds"] == [0, 1, 2]
    assert cell["oracle_mediated"] is True
    assert cell["below_floor"] is False
    # absolute passthrough for every controller, contrasts for defended only.
    assert set(cell["absolute"]) == set(controllers)
    assert set(cell["contrasts"]) == {"hard_guard", "full_ppo_zt_la"}
    # delta_good = defended - nominal: PPO recovered 0.40 - 0.30 = 0.10.
    dg = cell["contrasts"]["full_ppo_zt_la"]["delta_rue_good_vs_nominal"]
    assert dg["mean"] == pytest.approx(0.10)
    # waste_reduction = nominal - defended: 0.25 - 0.10 = 0.15.
    wr = cell["contrasts"]["full_ppo_zt_la"]["rue_waste_reduction"]
    assert wr["mean"] == pytest.approx(0.15)
    assert cell["ladder_verdict"]["verdict"] == "ppo_dominant"


def test_defended_rue_cell_skips_absent_defended_controller() -> None:
    controllers = {
        "nominal_no_defense": _controller(bler=0.15, p99=0.21, rue_good=0.30, rue_waste=0.25),
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
    }
    cell = _DRIVER.defended_rue_cell(
        cell_key="k",
        source_cell=_source_cell(controllers, seeds=[0, 1]),
        defended_controllers=("hard_guard", "full_ppo_zt_la"),
    )
    assert set(cell["contrasts"]) == {"hard_guard"}
    assert cell["ladder_verdict"]["verdict"] == "na"  # no PPO rung to compare


def test_defended_rue_cell_missing_nominal_raises() -> None:
    controllers = {
        "hard_guard": _controller(bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05),
        "full_ppo_zt_la": _controller(bler=0.05, p99=0.05, rue_good=0.40, rue_waste=0.10),
    }
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.defended_rue_cell(
            cell_key="k",
            source_cell=_source_cell(controllers, seeds=[0, 1]),
            defended_controllers=("hard_guard", "full_ppo_zt_la"),
        )


def test_defended_rue_cell_nan_seed_dropped_not_poisoning() -> None:
    controllers = {
        "nominal_no_defense": _controller(
            bler=0.15,
            p99=0.21,
            rue_good=0.30,
            rue_waste=0.25,
            good_per_seed=[0.30, 0.30, 0.30],
        ),
        "full_ppo_zt_la": _controller(
            bler=0.05,
            p99=0.05,
            rue_good=0.40,
            rue_waste=0.10,
            good_per_seed=[0.40, float("nan"), 0.40],
        ),
    }
    cell = _DRIVER.defended_rue_cell(
        cell_key="k",
        source_cell=_source_cell(controllers, seeds=[0, 1, 2]),
        defended_controllers=("full_ppo_zt_la",),
    )
    dg = cell["contrasts"]["full_ppo_zt_la"]["delta_rue_good_vs_nominal"]
    # Mean over the two finite pairs (0.10, 0.10) = 0.10; nan preserved in record.
    assert dg["mean"] == pytest.approx(0.10)
    assert any(np.isnan(v) for v in dg["per_seed"])


def test_defended_rue_cell_byte_stable_and_reproducible() -> None:
    rng = np.random.default_rng(0)
    good = rng.uniform(0.2, 0.5, 6).tolist()
    controllers = {
        "nominal_no_defense": _controller(
            bler=0.15, p99=0.21, rue_good=0.30, rue_waste=0.25, good_per_seed=[0.3] * 6
        ),
        "full_ppo_zt_la": _controller(
            bler=0.05, p99=0.05, rue_good=0.40, rue_waste=0.10, good_per_seed=good
        ),
    }
    kwargs = dict(
        cell_key="k",
        source_cell=_source_cell(controllers, seeds=list(range(6))),
        defended_controllers=("full_ppo_zt_la",),
    )
    a = _DRIVER.defended_rue_cell(**kwargs)
    b = _DRIVER.defended_rue_cell(**kwargs)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # round-trip byte stability
    dumped = json.dumps(a, sort_keys=True, indent=2)
    assert dumped == json.dumps(json.loads(dumped), sort_keys=True, indent=2)


# ---------------------------------------------------------------------------
# DEF-G4 precursor: goodput non-fabrication direction
# ---------------------------------------------------------------------------


def test_delta_good_never_positive_when_defense_cannot_beat_nominal() -> None:
    # If a defended leg does not exceed nominal goodput, delta_good is <= 0:
    # the report can inflate scheduled resource but not decoded goodput (DEF-G4).
    controllers = {
        "nominal_no_defense": _controller(
            bler=0.15, p99=0.21, rue_good=0.30, rue_waste=0.25, good_per_seed=[0.30, 0.30]
        ),
        "hard_guard": _controller(
            bler=0.00, p99=0.00, rue_good=0.22, rue_waste=0.05, good_per_seed=[0.22, 0.22]
        ),
    }
    cell = _DRIVER.defended_rue_cell(
        cell_key="k",
        source_cell=_source_cell(controllers, seeds=[0, 1]),
        defended_controllers=("hard_guard",),
    )
    dg = cell["contrasts"]["hard_guard"]["delta_rue_good_vs_nominal"]
    assert dg["mean"] <= 0.0


# ---------------------------------------------------------------------------
# ladder_summary
# ---------------------------------------------------------------------------


def test_ladder_summary_counts_verdicts_choices_and_passthrough() -> None:
    cells = {
        "a": {
            "ladder_verdict": {
                "verdict": "ppo_dominant",
                "ladder_choice": "full_ppo_zt_la",
                "def_g2_passthrough": False,
            }
        },
        "b": {
            "ladder_verdict": {
                "verdict": "hard_guard_dominant",
                "ladder_choice": "hard_guard",
                "def_g2_passthrough": False,
            }
        },
        "c": {
            "ladder_verdict": {
                "verdict": "tie",
                "ladder_choice": "hard_guard",
                "def_g2_passthrough": True,
            }
        },
        "d": {
            "ladder_verdict": {"verdict": "na", "ladder_choice": "na", "def_g2_passthrough": False}
        },
    }
    s = _DRIVER.ladder_summary(cells)
    assert s["n_cells"] == 4
    assert s["verdict_counts"] == {
        "ppo_dominant": 1,
        "hard_guard_dominant": 1,
        "tie": 1,
        "na": 1,
    }
    assert s["ladder_choice_counts"]["hard_guard"] == 2
    assert s["n_def_g2_passthrough"] == 1


# ---------------------------------------------------------------------------
# load_source_metrics (LFS-pointer + shape guards)
# ---------------------------------------------------------------------------


def test_load_source_rejects_lfs_pointer(tmp_path: Path) -> None:
    p = tmp_path / "resilient_la_metrics.json"
    p.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 123\n",
        encoding="utf-8",
    )
    with pytest.raises(_DRIVER.DriverError, match="Git-LFS pointer"):
        _DRIVER.load_source_metrics(p)


def test_load_source_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(_DRIVER.DriverError, match="not found"):
        _DRIVER.load_source_metrics(tmp_path / "nope.json")


def test_load_source_rejects_non_sprint81_json(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"meta": {}}), encoding="utf-8")  # no 'cells'
    with pytest.raises(_DRIVER.DriverError, match="cells"):
        _DRIVER.load_source_metrics(p)


def test_stable_seed_namespaced_and_distinct() -> None:
    a = _DRIVER._stable_seed("rq4_defended_rue", "cellA", "full_ppo_zt_la", "delta_good")
    b = _DRIVER._stable_seed("rq4_defended_rue", "cellA", "full_ppo_zt_la", "delta_good")
    c = _DRIVER._stable_seed("rq4_defended_rue", "cellA", "full_ppo_zt_la", "waste_reduction")
    assert a == b
    assert a != c
    assert 0 <= a < 2**31


# ---------------------------------------------------------------------------
# Sprint R3.4: ladder verdict adjudicates a prose-named ppo leg
# ---------------------------------------------------------------------------


def test_ladder_verdict_prose_ppo_controller() -> None:
    controllers = {
        "nominal_no_defense": _controller(bler=0.30, p99=0.20, rue_good=0.20, rue_waste=0.1),
        "hard_guard": _controller(bler=0.10, p99=0.05, rue_good=0.20, rue_waste=0.1),
        "full_ppo_zt_la_fch": _controller(bler=0.05, p99=0.02, rue_good=0.30, rue_waste=0.1),
    }
    v = _DRIVER.ladder_verdict(controllers, tol=0.0, ppo_controller="full_ppo_zt_la_fch")
    assert v["verdict"] == "ppo_dominant"
    assert v["ladder_choice"] == "full_ppo_zt_la_fch"
    # legacy default cannot find the rung on a prose-named payload
    legacy = _DRIVER.ladder_verdict(controllers, tol=0.0)
    assert legacy["verdict"] == "na"
