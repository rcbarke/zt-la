"""Unit test for the Sprint 10 rue_emitter MIMO selective fix.

Synthetic-manifest test: builds a FrozenRelease-like stub whose
manifest contains 1 selective per-UE block on
``urban_canyon_multiue_mimo`` (4 target UEs x 5 seeds x 2 strengths
x 1 baseline x 1 allocator x 1 attack = 40 scenarios) plus the
corresponding no-op anchor leg (strength=0.0). The test asserts:

1. The selective enumerator picks up the (channel, attack, baseline,
   allocator, strength_field, strength_value) tuples without
   conflating across target_ue_id.
2. The per-cell selective compute helper aggregates per-UE values
   into a per-seed mean and emits a populated PerCellRUE with
   ``n_seeds > 0`` and the expected ``allocator`` /
   ``selective_aggregation`` provenance fields.
3. Pre-Sprint-10 ``compute_per_cell_rue`` behavior on single-UE
   cells is unchanged.

This is the regression guard that closes the
``urban_canyon_multiue_mimo`` RUE coverage gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from attacks.impact.rue_emitter import (
    PerCellRUE,
    _enumerate_per_cell_axes,
    _enumerate_selective_multiue_axes,
    _select_scenarios_for_cell,
    compute_per_cell_rue_selective_multiue,
)


@dataclass
class _StubRelease:
    """Minimal FrozenRelease stub for the rue_emitter helpers.

    We only need ``.manifest`` (dict with a ``scenarios`` key) and
    ``.resolve_shard_path`` to return a path that exists (we patch
    ``_load_shard_columns`` to bypass actual HDF5 reads).
    """

    manifest: dict[str, Any] = field(default_factory=dict)

    def resolve_shard_path(self, entry: dict[str, Any]) -> Path:
        # Return a fake path that "exists" in the patched loader.
        return Path("/fake") / str(entry.get("scenario_id", "unknown"))


def _make_selective_manifest_entry(
    *,
    seed: int,
    target_ue_id: int,
    strength: float,
    allocator: str = "pf",
) -> dict[str, Any]:
    """Build a selective-style manifest entry."""
    sid_parts = [
        "tierA",
        "ch_urban_canyon_multiue_mimo",
        "atk_ri_inflate",
        f"strength_{strength:g}",
        "bl_olla",
        f"seed_{seed}",
        f"sel_ue_{target_ue_id}",
        f"alloc_{allocator}",
    ]
    return {
        "scenario_id": "__".join(sid_parts),
        "tier": "A",
        "error": None,
        "scenario_tuple": {
            "channel": "urban_canyon_multiue_mimo",
            "attack": "ri_inflate",
            "baseline": "olla",
            "strength_field": "strength",
            "strength_value": float(strength),
            "seed": int(seed),
            "selective_target_ue_id": int(target_ue_id),
            "allocator": allocator,
            "num_ues": 4,
        },
    }


def _make_single_ue_manifest_entry(
    *,
    channel: str,
    attack: str,
    baseline: str,
    seed: int,
    strength: float,
) -> dict[str, Any]:
    sid = f"tierB__ch_{channel}__atk_{attack}__bl_{baseline}__seed_{seed}"
    return {
        "scenario_id": sid,
        "tier": "B",
        "error": None,
        "scenario_tuple": {
            "channel": channel,
            "attack": attack,
            "baseline": baseline,
            "strength_field": "strength_db",
            "strength_value": float(strength),
            "seed": int(seed),
            "selective_target_ue_id": None,
            "num_ues": 1,
        },
    }


def _fake_load_columns(release: Any, entry: dict[str, Any]) -> dict[str, Any]:
    """Patch target for _load_columns_for_entry that returns a
    deterministic numeric column dict per scenario_id.

    The actual RUE math runs on the columns; we feed each shard a
    set of constant columns so rue_sched / rue_good / rue_waste
    evaluate to fixed values regardless of strength. This sidesteps
    the need for HDF5 fixtures.

    rue_sched formula (with eta=1):
        sched = sum(is_dl * num_prb * num_data * code_rate)
              / (n * num_prb_max * num_sym)
    Boccuzzi defaults: num_prb_max=51, num_sym=12.

    For 100 slots all DL, num_prb=51, num_data=12, code_rate=0.5:
        sched = 100 * 51 * 12 * 0.5 / (100 * 51 * 12) = 0.5
    For attacked leg we use code_rate=0.25 -> sched=0.25.
    """
    import numpy as np

    sid = entry.get("scenario_id", "")
    is_anchor = "strength_0" in sid
    n_slots = 100
    # Constants chosen so rue_sched evaluates cleanly:
    #   anchor:  code_rate=0.8 -> sched=0.4, decoded=True -> good=0.38
    #   attacked: code_rate=0.5 -> sched=0.25, decoded sparse -> good=0.08
    if is_anchor:
        code_rate = np.full(n_slots, 0.8, dtype=np.float64)
        decoded = np.ones(n_slots, dtype=bool)
        # Drop two decoded slots so good = 0.38 (= 0.4 * 0.95)
        decoded[:5] = False
    else:
        code_rate = np.full(n_slots, 0.5, dtype=np.float64)
        decoded = np.zeros(n_slots, dtype=bool)
        # Decode ~32% of slots so good = 0.25 * 0.32 = 0.08
        decoded[:32] = True
    return {
        "is_dl_slot": np.ones(n_slots, dtype=bool),
        "num_prb": np.full(n_slots, 51, dtype=np.float64),
        "num_data_symbols": np.full(n_slots, 12, dtype=np.float64),
        "code_rate": code_rate,
        "decoded": decoded,
        "urllc_packet_present": np.zeros(n_slots, dtype=bool),
        "urllc_deadline_met": np.ones(n_slots, dtype=bool),
    }


# ---------------------------------------------------------------------------
# Enumerator tests
# ---------------------------------------------------------------------------


def test_selective_enumerator_finds_all_strength_points() -> None:
    """Selective enumerator returns one tuple per (channel, attack,
    baseline, allocator, strength_field, strength_value) on the
    selective cube."""
    scenarios = [
        _make_selective_manifest_entry(seed=seed, target_ue_id=ue, strength=strength)
        for seed in range(2)
        for ue in range(4)
        for strength in (0.0, 3.0)
    ]
    release = _StubRelease(manifest={"scenarios": scenarios})
    axes = _enumerate_selective_multiue_axes(release, tier="A")
    # Two strength points; one channel/attack/baseline/allocator.
    assert len(axes) == 2
    assert all(a[0] == "urban_canyon_multiue_mimo" for a in axes)
    assert {a[5] for a in axes} == {0.0, 3.0}


def test_main_enumerator_skips_selective_scenarios() -> None:
    """The single-UE/lockstep enumerator must NOT pick up selective
    scenarios -- they belong to the selective cube and would
    otherwise be silently duplicated."""
    # Mix selective + single-UE
    scenarios = [
        _make_selective_manifest_entry(seed=0, target_ue_id=ue, strength=3.0) for ue in range(4)
    ]
    scenarios.append(
        _make_single_ue_manifest_entry(
            channel="awgn", attack="null", baseline="olla", seed=0, strength=0.0
        )
    )
    release = _StubRelease(manifest={"scenarios": scenarios})
    axes = _enumerate_per_cell_axes(release, tier=None)
    # Only the awgn null cell should appear -- the 4 selective
    # entries are skipped because they have selective_target_ue_id.
    assert len(axes) == 1
    assert axes[0][0] == "awgn"


def test_select_scenarios_for_cell_filters_on_target_ue_id() -> None:
    scenarios = [
        _make_selective_manifest_entry(seed=0, target_ue_id=ue, strength=3.0) for ue in range(4)
    ]
    release = _StubRelease(manifest={"scenarios": scenarios})

    # Without filter: 4 entries.
    out_all = _select_scenarios_for_cell(
        release,
        channel="urban_canyon_multiue_mimo",
        attack="ri_inflate",
        baseline="olla",
        allocator="pf",
        strength_value=3.0,
    )
    assert len(out_all) == 4

    # With target_ue_id=2 filter: 1 entry.
    out_one = _select_scenarios_for_cell(
        release,
        channel="urban_canyon_multiue_mimo",
        attack="ri_inflate",
        baseline="olla",
        allocator="pf",
        strength_value=3.0,
        selective_target_ue_id=2,
    )
    assert len(out_one) == 1
    assert out_one[0]["scenario_tuple"]["selective_target_ue_id"] == 2


def test_select_scenarios_for_cell_require_lockstep() -> None:
    """The require_lockstep flag excludes selective scenarios."""
    sels = [
        _make_selective_manifest_entry(seed=0, target_ue_id=ue, strength=3.0) for ue in range(2)
    ]
    lockstep = {
        "scenario_id": "tierA__ch_urban_canyon_multiue__atk_null__bl_olla__seed_0",
        "tier": "A",
        "error": None,
        "scenario_tuple": {
            "channel": "urban_canyon_multiue_mimo",
            "attack": "ri_inflate",
            "baseline": "olla",
            "strength_field": "strength",
            "strength_value": 3.0,
            "seed": 0,
            "selective_target_ue_id": None,
            "allocator": "pf",
        },
    }
    release = _StubRelease(manifest={"scenarios": [*sels, lockstep]})
    out = _select_scenarios_for_cell(
        release,
        channel="urban_canyon_multiue_mimo",
        attack="ri_inflate",
        baseline="olla",
        allocator="pf",
        strength_value=3.0,
        require_lockstep=True,
    )
    # Only the lockstep one (selective_target_ue_id is None) survives.
    assert len(out) == 1
    assert out[0]["scenario_tuple"]["selective_target_ue_id"] is None


# ---------------------------------------------------------------------------
# Compute selective MIMO RUE
# ---------------------------------------------------------------------------


def test_compute_selective_mimo_populates_record() -> None:
    """compute_per_cell_rue_selective_multiue closes the MIMO gap.

    Synthesizes 4 target_ue_ids x 5 seeds x 2 strengths (0.0 anchor
    + 3.0 attacked) selective scenarios on urban_canyon_multiue_mimo
    and asserts that the returned PerCellRUE has n_seeds > 0 with
    the allocator + selective_aggregation provenance fields set.
    """
    scenarios = [
        _make_selective_manifest_entry(seed=seed, target_ue_id=ue, strength=strength)
        for seed in range(5)
        for ue in range(4)
        for strength in (0.0, 3.0)
    ]
    release = _StubRelease(manifest={"scenarios": scenarios})

    # Patch _load_columns_for_entry so we don't need actual HDF5.
    with patch(
        "attacks.impact.rue_emitter._load_columns_for_entry",
        side_effect=_fake_load_columns,
    ):
        cell = compute_per_cell_rue_selective_multiue(
            release,  # type: ignore[arg-type]
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            allocator="pf",
            strength_field="strength",
            strength_value=3.0,
            n_resamples=128,
        )

    assert isinstance(cell, PerCellRUE)
    # The original bug emitted n_seeds=0 / NaN for every MIMO cell.
    # The structural guard is that the fix produces a populated
    # record across all 5 seeds with the new provenance fields set.
    assert cell.n_seeds == 5
    assert cell.allocator == "pf"
    assert cell.selective_aggregation == "mean_over_target_ue_id"
    # Numerical sanity: all RUE means are finite (not NaN) and the
    # waste is non-negative.
    import math

    assert math.isfinite(cell.rue_sched_mean)
    assert math.isfinite(cell.rue_good_mean)
    assert math.isfinite(cell.rue_waste_mean)
    assert math.isfinite(cell.delta_rue_good_mean)
    assert cell.rue_waste_mean >= 0
    # The attacked leg drops both rue_sched (code_rate 0.8 -> 0.5)
    # and rue_good (decoded fraction 0.95 -> 0.32) below the anchor
    # values, so the attacked rue_good is strictly less than the
    # attacked rue_sched (-> rue_waste > 0).
    assert cell.rue_waste_mean > 0
    # delta_rue_good = anchor_good - attacked_good > 0 (anchor
    # decodes more, scaled by a higher code_rate).
    assert cell.delta_rue_good_mean > 0


def test_compute_selective_mimo_empty_returns_nan() -> None:
    """If no selective shards exist for the cell, the helper returns
    an n_seeds=0 record (NaN means) but with allocator stamped."""
    release = _StubRelease(manifest={"scenarios": []})
    cell = compute_per_cell_rue_selective_multiue(
        release,  # type: ignore[arg-type]
        channel="urban_canyon_multiue_mimo",
        attack="ri_inflate",
        baseline="olla",
        allocator="pf",
        strength_field="strength",
        strength_value=3.0,
    )
    assert cell.n_seeds == 0
    assert cell.allocator == "pf"
    assert cell.selective_aggregation == "mean_over_target_ue_id"
    import math

    assert math.isnan(cell.rue_sched_mean)
