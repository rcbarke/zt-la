"""Unit tests for the Sprint 6.2 stratified detection-eval core.

Exercises the *torch-free* pure functions of
``scripts/04_eval_detection.py`` -- the stratum resolvers, the stratify-axis
validation, and :func:`stratified_detection_cells` -- without torch or the LFS
archive (the Sprint-6.1 DoD: the pure stratify/aggregate core imports and tests
on a torch-free host). The script is loaded via ``importlib`` because it is a
numeric-prefixed CLI module, the same pattern
``tests/integration/test_generate_csi_regen_list.py`` uses.

What is asserted
----------------
* stratum resolvers map a manifest ``scenario_tuple`` to the five-axis stratum,
  with the ``strength_field=strength_value`` label, ``na`` for absent fields,
  and the ``vignette`` sentinel on the preview path;
* ``_validate_stratify_by`` fails loud on an unknown axis (YAML typo guard);
* ``_test_ids`` returns the held-out partition (disjoint from train) for both a
  blocked K-fold plan and an OOD-by-attack-family split, on a fake torch-free
  release;
* ``stratified_detection_cells`` forms one cell per stratum with the right
  ``n_scenarios``, computes the manuscript false-accept / false-reject verdicts
  correctly, flags ``insufficient_n`` below the verdict floor, always emits the
  diagnostic-only pooled cell, and is byte-identical across two runs (the RQ2
  byte-equality contract).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")


def _load_driver() -> ModuleType:
    """Import ``scripts/04_eval_detection.py`` as a module (torch-free path)."""
    path = _REPO_ROOT / "scripts" / "04_eval_detection.py"
    spec = importlib.util.spec_from_file_location("eval_detection_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Fake release (duck-typed ReleaseLike; torch-free)
# ---------------------------------------------------------------------------


class _FakeRelease:
    """Minimal ``ReleaseLike`` for the splits/stratum helpers (no HDF5)."""

    def __init__(self, scenarios: list[dict[str, Any]]) -> None:
        self._scenarios = scenarios

    @property
    def scenarios(self) -> list[dict[str, Any]]:
        return self._scenarios


def _make_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    attacks = (
        ("over_report", "over_db", 9.0),
        ("harq_tamper", "p_flip", 0.1),
        ("null", None, None),
    )
    for channel in ("awgn", "tdl_c"):
        for attack, field, value in attacks:
            for seed in range(3):
                tup = {
                    "channel": channel,
                    "attack": attack,
                    "strength_field": field,
                    "strength_value": value,
                    "baseline": "olla",
                    "traffic": "urllc_low_rate",
                    "mobility": "stationary",
                    "num_ues": 1,
                    "allocator": None,
                    "selective_target_ue_id": None,
                    "seed": seed,
                }
                sid = f"{channel}__{attack}__seed{seed}"
                scenarios.append({"scenario_id": sid, "scenario_tuple": tup})
    return scenarios


# ---------------------------------------------------------------------------
# Stratum resolvers
# ---------------------------------------------------------------------------


def test_stratum_of_tuple_full_axes() -> None:
    tup = {
        "channel": "awgn",
        "attack": "over_report",
        "strength_field": "over_db",
        "strength_value": 9.0,
        "baseline": "olla",
        "traffic": "urllc_low_rate",
    }
    stratum = _DRIVER._stratum_of_tuple(tup, _AXES)
    assert stratum == {
        "channel": "awgn",
        "attack_family": "cqi_sinr_bias",
        "strength": "over_db=9",
        "baseline_controller": "olla",
        "traffic_profile": "urllc_low_rate",
    }


def test_stratum_key_is_stable_and_sortable() -> None:
    tup = {
        "channel": "tdl_d",
        "attack": "ri_inflate",
        "strength_field": "ri_delta",
        "strength_value": 3,
    }
    stratum = _DRIVER._stratum_of_tuple(tup, _AXES)
    key = _DRIVER._stratum_key_str(stratum, _AXES)
    # Order follows the axis order and every axis appears exactly once.
    assert key.startswith("channel=tdl_d|attack_family=")
    assert key.count("|") == len(_AXES) - 1


def test_strength_na_and_benign_family() -> None:
    tup = {"channel": "awgn", "attack": "null"}
    stratum = _DRIVER._stratum_of_tuple(tup, _AXES)
    assert stratum["strength"] == "na"
    assert stratum["attack_family"] == "benign"
    assert stratum["baseline_controller"] == "na"


def test_vignette_stratum_only_family_grounded() -> None:
    stratum = _DRIVER._stratum_of_vignette("over_report", _AXES)
    assert stratum["attack_family"] == "cqi_sinr_bias"
    assert stratum["channel"] == "vignette"
    assert stratum["strength"] == "vignette"


def test_validate_stratify_by_rejects_unknown_axis() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER._validate_stratify_by(("channel", "not_a_real_axis"))
    # The shipped axis set is accepted.
    _DRIVER._validate_stratify_by(_AXES)


# ---------------------------------------------------------------------------
# Held-out test-partition selection
# ---------------------------------------------------------------------------


def test_test_ids_blocked_kfold_disjoint_from_train() -> None:
    from dataset.wheatley_csi.splits import make_splits

    release = _FakeRelease(_make_scenarios())

    class _SplitCfg:
        mode = "kfold"
        folds = 2
        seed = 0
        block_policy = "pair_group"
        test_fold = 0
        val_fold = None

    plan = make_splits(release, folds=2, seed=0, block_policy="pair_group")
    test_ids = _DRIVER._test_ids(plan, _SplitCfg())
    train_ids, _val_ids, plan_test = plan.train_val_test(0)
    assert test_ids == plan_test
    assert test_ids, "held-out test fold is non-empty"
    assert set(test_ids).isdisjoint(train_ids)


def test_test_ids_ood_returns_held_out_family() -> None:
    from dataset.wheatley_csi.splits import make_ood_attack_split

    release = _FakeRelease(_make_scenarios())

    class _SplitCfg:
        mode = "ood"

    split = make_ood_attack_split(release, ["cqi_sinr_bias"], seed=0)
    test_ids = _DRIVER._test_ids(split, _SplitCfg())
    assert set(test_ids) == set(split.test_ids)
    # No over_report (held-out family) scenario leaks into the training set.
    assert not any("over_report" in sid for sid in split.train_ids)


# ---------------------------------------------------------------------------
# stratified_detection_cells
# ---------------------------------------------------------------------------


def _synthetic_scored_bundle(*, n_slots: int = 60, rng_seed: int = 0) -> dict[str, Any]:
    """Two channels x {attacked over_report, honest null}, 2 seeds each."""
    rng = np.random.default_rng(rng_seed)
    tuples: list[dict[str, Any]] = [
        {
            "channel": channel,
            "attack": attack,
            "strength_field": field,
            "strength_value": value,
            "baseline": "olla",
            "traffic": "urllc_low_rate",
            "seed": seed,
        }
        for channel in ("awgn", "tdl_c")
        for attack, field, value in (("over_report", "over_db", 9.0), ("null", None, None))
        for seed in range(2)
    ]
    strata = [_DRIVER._stratum_of_tuple(t, _AXES) for t in tuples]

    scores_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    aid_parts: list[np.ndarray] = []
    sidx_parts: list[np.ndarray] = []
    for i, tup in enumerate(tuples):
        attacked = tup["attack"] != "null"
        # attacked -> high trust score (correctly flagged >= 0.5); honest -> low.
        z = rng.uniform(0.6, 0.95, n_slots) if attacked else rng.uniform(0.02, 0.3, n_slots)
        scores_parts.append(z)
        labels_parts.append(np.full(n_slots, 1 if attacked else 0, dtype=np.int64))
        aid_parts.append(np.zeros(n_slots, dtype=np.int64))
        sidx_parts.append(np.full(n_slots, i, dtype=np.int64))
    return {
        "scores": np.concatenate(scores_parts),
        "labels": np.concatenate(labels_parts),
        "attack_label_id": np.concatenate(aid_parts),
        "scenario_index": np.concatenate(sidx_parts),
        "strata_by_position": strata,
    }


def _run_cells(data: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "stratify_by": _AXES,
        "theta": 0.5,
        "ece_bins": 15,
        "min_verdicts_floor": 20,
        "bootstrap_resamples": 200,
        "ci_level": 0.95,
        "oracle_mediated": True,
    }
    kwargs.update(overrides)
    return _DRIVER.stratified_detection_cells(**data, **kwargs)


def test_cells_partition_by_stratum() -> None:
    data = _synthetic_scored_bundle()
    out = _run_cells(data)
    cells = out["cells"]
    # 2 channels x 2 families = 4 stratum cells.
    assert len(cells) == 4
    # Cell keys are emitted sorted.
    assert list(cells.keys()) == sorted(cells.keys())
    for cell in cells.values():
        assert cell["n_scenarios"] == 2
        assert cell["n_slots"] == 120
        assert set(cell["stratum"].keys()) == set(_AXES)


def test_false_accept_and_reject_match_labels() -> None:
    data = _synthetic_scored_bundle()
    out = _run_cells(data)
    for key, cell in out["cells"].items():
        if "attack_family=benign" in key:
            # honest cell: no attacked slots -> FA insufficient; FR well-defined.
            assert cell["false_accept_rate"]["insufficient_n"] is True
            assert cell["false_reject_rate"]["value"] == 0.0
        else:
            # attacked cell: all correctly flagged -> FA 0.0; FR insufficient.
            assert cell["false_accept_rate"]["value"] == 0.0
            assert cell["false_reject_rate"]["insufficient_n"] is True


def test_pooled_is_diagnostic_only_and_ranks() -> None:
    data = _synthetic_scored_bundle()
    out = _run_cells(data)
    pooled = out["diagnostic_pooled"]
    assert pooled["diagnostic_only"] is True
    assert "note" in pooled
    # The pooled view mixes both classes, so ROC-AUC is defined (perfect here).
    assert pooled["roc_auc"]["value"] == 1.0
    assert pooled["oracle_mediated"] is True


def test_insufficient_n_flagged_below_floor() -> None:
    data = _synthetic_scored_bundle(n_slots=5)  # 10 attacked / 10 honest verdicts per cell
    out = _run_cells(data, min_verdicts_floor=20)
    for cell in out["cells"].values():
        # Every rate metric that has a defined population is now below the floor.
        assert cell["false_accept_rate"]["insufficient_n"] or np.isnan(
            cell["false_accept_rate"]["value"]
        )


def test_byte_identical_across_runs() -> None:
    data = _synthetic_scored_bundle()
    a = _run_cells(data)
    b = _run_cells(data)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
