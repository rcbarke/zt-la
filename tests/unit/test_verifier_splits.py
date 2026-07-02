"""Unit tests for the Sprint 5.3 Wheatley-CSI split constructors.

Covers :mod:`dataset.wheatley_csi.splits`:

* blocked K-fold determinism (byte-stable provenance at fixed seed),
  fold disjointness/coverage, and the paired-leg co-location invariant
  (a null leg and every attacked leg it is paired with land in one fold);
* the ``train_val_test`` fold arithmetic;
* OOD-by-attack-family: held-out families go entirely to test, seen
  families never leak into test, benign references appear on both sides,
  and the partitions stay disjoint;
* the attack-family table and error surfaces.

Why no torch / LFS archive
--------------------------
The splitter is pure numpy + stdlib and duck-types the release
(:class:`~dataset.wheatley_csi.splits.ReleaseLike`), so these tests build
a synthetic in-memory release and run on a plain host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from dataset.wheatley_csi.splits import (
    ATTACK_FAMILIES,
    DEFAULT_BLOCK_POLICY,
    OODAttackSplit,
    SplitError,
    SplitPlan,
    attack_family,
    block_key,
    make_ood_attack_split,
    make_splits,
)

# ---------------------------------------------------------------------------
# Synthetic release
# ---------------------------------------------------------------------------


@dataclass
class _FakeRelease:
    """Minimal :class:`ReleaseLike`: exposes a ``scenarios`` list."""

    _scenarios: list[dict[str, Any]]

    @property
    def scenarios(self) -> list[dict[str, Any]]:
        return list(self._scenarios)


def _entry(
    *,
    channel: str,
    baseline: str,
    seed: int,
    attack: str,
    strength: float,
    error: Any = None,
) -> dict[str, Any]:
    sid = f"{channel}__{baseline}__{attack}__{strength}__s{seed}"
    return {
        "scenario_id": sid,
        "error": error,
        "scenario_tuple": {
            "channel": channel,
            "baseline": baseline,
            "traffic": "urllc",
            "mobility": 0,
            "num_ues": 1,
            "allocator": "none",
            "selective_target_ue_id": None,
            "attack": attack,
            "strength_field": "over_db",
            "strength_value": strength,
            "seed": seed,
        },
    }


def _synth_release(*, seeds: int = 5) -> _FakeRelease:
    """A small grid: 2 channels x 2 baselines x seeds, null + two attacks."""
    scenarios: list[dict[str, Any]] = []
    for channel in ("awgn", "tdl_c"):
        for baseline in ("olla", "salad_cqi"):
            for seed in range(seeds):
                scenarios.append(
                    _entry(
                        channel=channel,
                        baseline=baseline,
                        seed=seed,
                        attack="null",
                        strength=0.0,
                    )
                )
                for attack, strength in (("over_report", 9.0), ("oscillatory", 9.0)):
                    scenarios.append(
                        _entry(
                            channel=channel,
                            baseline=baseline,
                            seed=seed,
                            attack=attack,
                            strength=strength,
                        )
                    )
    return _FakeRelease(scenarios)


# ---------------------------------------------------------------------------
# Attack-family table
# ---------------------------------------------------------------------------


def test_attack_family_table_covers_operators() -> None:
    assert attack_family("null") == "benign"
    assert attack_family("over_report") == "cqi_sinr_bias"
    assert attack_family("under_report") == "cqi_sinr_bias"
    assert attack_family("ri_inflate") == "spatial_ri"
    assert attack_family("pmi_randomize") == "spatial_pmi"


def test_attack_family_rejects_unknown() -> None:
    with pytest.raises(SplitError, match="unknown attack operator"):
        attack_family("definitely_not_an_operator")


# ---------------------------------------------------------------------------
# block_key
# ---------------------------------------------------------------------------


def test_block_key_pair_group_excludes_attack_and_strength() -> None:
    null = _entry(channel="awgn", baseline="olla", seed=0, attack="null", strength=0.0)
    att = _entry(channel="awgn", baseline="olla", seed=0, attack="over_report", strength=9.0)
    # Same channel/baseline/seed -> same pair_group block despite different attack.
    assert block_key(null["scenario_tuple"]) == block_key(att["scenario_tuple"])


def test_block_key_scenario_policy_separates_attacks() -> None:
    null = _entry(channel="awgn", baseline="olla", seed=0, attack="null", strength=0.0)
    att = _entry(channel="awgn", baseline="olla", seed=0, attack="over_report", strength=9.0)
    k_null = block_key(null["scenario_tuple"], policy="scenario")
    k_att = block_key(att["scenario_tuple"], policy="scenario")
    assert k_null != k_att


def test_block_key_unknown_policy_raises() -> None:
    with pytest.raises(SplitError, match="unknown block policy"):
        block_key({}, policy="nope")


# ---------------------------------------------------------------------------
# Blocked K-fold
# ---------------------------------------------------------------------------


def test_make_splits_is_deterministic() -> None:
    rel = _synth_release()
    a = make_splits(rel, folds=5, seed=0)
    b = make_splits(rel, folds=5, seed=0)
    assert isinstance(a, SplitPlan)
    assert a.provenance() == b.provenance()
    assert a.scenario_fold == b.scenario_fold


def test_make_splits_folds_are_disjoint_and_cover() -> None:
    rel = _synth_release()
    plan = make_splits(rel, folds=5, seed=1)
    all_ids: set[str] = set()
    for f in range(plan.folds):
        ids = set(plan.fold_scenarios(f))
        assert all_ids.isdisjoint(ids), "folds overlap"
        all_ids |= ids
    assert len(all_ids) == plan.n_scenarios


def test_make_splits_pairs_never_straddle_a_fold() -> None:
    # Under the default pair_group policy, a null leg and its attacked
    # siblings (same channel/baseline/seed) must share one fold.
    rel = _synth_release()
    plan = make_splits(rel, folds=5, seed=2)
    by_group: dict[tuple[str, str, int], set[int]] = {}
    for entry in rel.scenarios:
        tup = entry["scenario_tuple"]
        grp = (tup["channel"], tup["baseline"], tup["seed"])
        fold = plan.scenario_fold[entry["scenario_id"]]
        by_group.setdefault(grp, set()).add(fold)
    for grp, folds in by_group.items():
        assert len(folds) == 1, f"paired group {grp} straddles folds {folds}"


def test_train_val_test_disjoint() -> None:
    rel = _synth_release()
    plan = make_splits(rel, folds=5, seed=0)
    train, val, test = plan.train_val_test(0)
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert test == plan.fold_scenarios(0)


def test_make_splits_rejects_too_many_folds() -> None:
    rel = _synth_release(seeds=1)
    with pytest.raises(SplitError, match="exceeds n_blocks"):
        make_splits(rel, folds=999, seed=0)


def test_make_splits_rejects_bad_folds() -> None:
    rel = _synth_release()
    with pytest.raises(SplitError, match="folds must be >= 2"):
        make_splits(rel, folds=1, seed=0)


def test_make_splits_drops_errored_scenarios() -> None:
    scenarios = _synth_release(seeds=2).scenarios
    scenarios[0]["error"] = "boom"
    rel = _FakeRelease(scenarios)
    plan = make_splits(rel, folds=2, seed=0)
    assert scenarios[0]["scenario_id"] not in plan.scenario_fold


def test_default_block_policy_is_pair_group() -> None:
    assert DEFAULT_BLOCK_POLICY == "pair_group"


# ---------------------------------------------------------------------------
# OOD by attack family
# ---------------------------------------------------------------------------


def test_ood_holds_out_family_entirely_to_test() -> None:
    rel = _synth_release()
    split = make_ood_attack_split(rel, ["oscillatory"], seed=0)
    assert isinstance(split, OODAttackSplit)
    # Every oscillatory scenario is in test; none in train/val.
    osc_ids = {
        e["scenario_id"] for e in rel.scenarios if e["scenario_tuple"]["attack"] == "oscillatory"
    }
    assert osc_ids <= set(split.test_ids)
    assert osc_ids.isdisjoint(split.train_ids)
    assert osc_ids.isdisjoint(split.val_ids)


def test_ood_seen_family_never_in_test() -> None:
    rel = _synth_release()
    split = make_ood_attack_split(rel, ["oscillatory"], seed=0)
    over_ids = {
        e["scenario_id"] for e in rel.scenarios if e["scenario_tuple"]["attack"] == "over_report"
    }
    assert over_ids.isdisjoint(split.test_ids)


def test_ood_partitions_disjoint_and_deterministic() -> None:
    rel = _synth_release()
    a = make_ood_attack_split(rel, ["oscillatory"], seed=3)
    b = make_ood_attack_split(rel, ["oscillatory"], seed=3)
    assert a.provenance() == b.provenance()
    assert set(a.train_ids).isdisjoint(a.test_ids)
    assert set(a.train_ids).isdisjoint(a.val_ids)
    assert set(a.val_ids).isdisjoint(a.test_ids)


def test_ood_benign_appears_on_both_sides() -> None:
    rel = _synth_release()
    split = make_ood_attack_split(rel, ["oscillatory"], seed=0, benign_test_fraction=0.2)
    benign_ids = {
        e["scenario_id"] for e in rel.scenarios if e["scenario_tuple"]["attack"] == "null"
    }
    train_val_benign = benign_ids & (set(split.train_ids) | set(split.val_ids))
    test_benign = benign_ids & set(split.test_ids)
    assert train_val_benign, "no benign references in train/val"
    assert test_benign, "no benign references in test"


def test_ood_rejects_holding_out_benign() -> None:
    rel = _synth_release()
    with pytest.raises(SplitError, match="cannot hold out"):
        make_ood_attack_split(rel, ["benign"], seed=0)


def test_ood_rejects_unknown_family() -> None:
    rel = _synth_release()
    with pytest.raises(SplitError, match="unknown held-out families"):
        make_ood_attack_split(rel, ["not_a_family"], seed=0)


def test_ood_rejects_holding_out_all_families() -> None:
    rel = _synth_release()
    all_attack_families = sorted(set(ATTACK_FAMILIES.values()) - {"benign"})
    with pytest.raises(SplitError, match="no seen attack family"):
        make_ood_attack_split(rel, all_attack_families, seed=0)


def test_empty_release_raises() -> None:
    with pytest.raises(SplitError, match="no scenarios"):
        make_splits(_FakeRelease([]), folds=2, seed=0)
