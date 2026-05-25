"""Phase 4 post-OLLA-delta_up-fix dataset diagnostic.

Why this exists
---------------
The 2026-05-25 OLLA ``delta_up`` YAML fix corrected the Sionna SYS
NACK step from the buggy ``0.111 dB`` (1/9 of the standardized
1 dB) up to the standards-compliant ``1.0 dB``. The fix is single-
line and propagates uniformly to all 4,481 OLLA scenarios under
``--regen-list``.

The fix made OLLA's NACK-driven backoff 9x faster, which has two
expected first-order consequences on the v1 release:

  1. **Gate (b) collapse on fading channels.** The Sprint 8 form
     of gate (b) measures the paired-bootstrap CI on
     ``delta_attack(OLLA) - delta_attack(SALAD)`` per Tier-B
     channel, anchored at the maximum strength of the
     ``over_report`` sweep. With the buggy 1/81 dB ACK step,
     OLLA's offset took ~80 slots to absorb a 9 dB bias, so the
     RUE-waste accumulated across the full 200-slot trace.
     With ``delta_up=1.0``, the offset absorbs the same bias in
     ~9 slots and OLLA spends most of the trace at the
     steady-state ``tau=0.1`` target. On fading channels
     (TDL-C, TDL-D) OLLA's ``rue_waste`` converges close to
     SALAD's, collapsing the directional CI lower bound.

  2. **Gate (j) cliff disappearance on TDL-C.** The Sprint 9.4
     form of gate (j) looks for an OLLA BLER cliff peak at
     ``[12, 20] dB`` over_report strength with mean BLER above
     a 0.70 floor, followed by NACK-driven adaptation that
     drops BLER to <= 50% of the peak within 3 dB. With
     ``delta_up=1.0``, OLLA's BLER stays near ``tau=0.1``
     across the 12-20 dB band because the offset absorbs the
     bias before the trace ends. There is no cliff to find at
     that operating point.

Both gate failures are evidence the fix worked correctly. Gates
need to be re-anchored, not relaxed, but the threshold choice
must be driven by what the new data actually does. This script
characterizes the new operating point so the threshold choice is
empirically grounded rather than guessed.

What it answers
---------------
  * For each Tier-B channel x (OLLA, SALAD, SALAD-CQI), what is
    the per-strength BLER curve on ``over_report``?
  * How does the BLER split between the pre-convergence window
    (slots ``[0, 20)``) and the steady-state window
    (``[20, 200)``)?
  * At each strength, what is the OLLA offset trajectory's
    final value? Is OLLA correctly absorbing the bias?
  * Per (channel, strength), what is the paired-bootstrap CI on
    ``delta_attack(OLLA) - delta_attack(SALAD)``? Where does
    the directional signature survive?
  * Where should gate (b)'s anchor strength move, and where
    should gate (j)'s cliff search window move (if anywhere)?

Output
------
  * ``results/diagnostics/olla_delta_up_fix_verification.json`` --
    full per-(channel, baseline, strength) summary plus the
    proposed gate threshold updates.
  * Console summary table.

ASCII-only, ruff-clean. Python 3.11+. Depends only on h5py and
numpy from the runtime environment; reuses the helpers in
``scripts/infra/check_dataset.py`` to guarantee per-seed
``rue_waste`` and empirical-BLER values agree with the gate
runner byte-for-byte.

Usage
-----
    python3 scripts/infra/diagnose_olla_delta_up_fix.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json

    # Optional override (defaults to results/diagnostics/):
    python3 scripts/infra/diagnose_olla_delta_up_fix.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json \\
        --output results/diagnostics/olla_delta_up_fix_verification.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Reuse the gate-runner helpers so per-seed RUE-waste and per-shard
# empirical BLER values agree with check_dataset.py byte-for-byte.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "infra"))

# Local imports after sys.path mutation -- intentional, ruff: noqa: E402.
from check_dataset import (
    _load_shard_columns,
    _paired_bootstrap_ci,
    _per_seed_rue_waste,
    _select_shards,
    load_manifest,
)

# ---------------------------------------------------------------------------
# Operating-point constants
# ---------------------------------------------------------------------------

# Tier-B channels carry the SRK-online-eligible single-UE SISO subset
# the directional CI is computed over. CDL-A is Tier-A only and is
# excluded from gate (b) by design.
_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d")

# The three baselines the three-way separation analysis compares.
_BASELINES: tuple[str, ...] = ("olla", "salad", "salad_cqi")

# Pre-convergence and steady-state windows for the split-BLER
# diagnostic. Trace length is 200 slots; the OLLA ``delta_up=1.0``
# settling time for a 9 dB constant bias is ~9 NACKs, so a 20-slot
# pre-convergence window captures the transient generously while
# leaving 180 slots in steady state.
_PRE_CONV_LAST_SLOT_EXCLUSIVE: int = 20
_STEADY_FIRST_SLOT_INCLUSIVE: int = 20

# Bootstrap configuration mirrors gate (b) so the directional CI
# values are directly comparable.
_BOOTSTRAP_RNG_SEED: int = 1


@dataclass(frozen=True)
class StrengthCell:
    """Per-(channel, baseline, strength) summary."""

    channel: str
    baseline: str
    strength: float
    n_seeds: int
    bler_full_mean: float
    bler_full_ci: tuple[float, float]
    bler_pre_conv_mean: float
    bler_steady_mean: float
    olla_offset_final_mean: float
    rue_waste_mean: float
    per_seed_rue_waste: dict[int, float]
    per_seed_bler_full: dict[int, float]


@dataclass(frozen=True)
class DirectionalCellAtStrength:
    """Per-(channel, strength) directional contrast."""

    channel: str
    strength: float
    n_seeds_common: int
    delta_olla_mean: float
    delta_salad_mean: float
    double_diff_mean: float
    double_diff_ci: tuple[float, float]
    survives: bool


# ---------------------------------------------------------------------------
# Per-shard load
# ---------------------------------------------------------------------------


def _shard_split_bler_and_offset(
    shard_path: Path,
) -> tuple[float, float, float, float] | None:
    """Return ``(bler_full, bler_pre_conv, bler_steady, olla_offset_final)``
    for one HDF5 shard. ``None`` when the shard cannot contribute
    (missing required columns or no scheduled slots in either window).

    ``bler_full`` matches ``check_dataset._shard_empirical_bler``
    semantics so the per-strength bootstrap below is byte-equal to
    gate (j)'s curve when restricted to the same shards.
    """
    try:
        columns = _load_shard_columns(shard_path)
    except (OSError, RuntimeError):
        return None
    if "decoded" not in columns or "num_allocated_re" not in columns:
        return None
    if "slot_idx" not in columns or "olla_offset_db" not in columns:
        return None

    decoded = columns["decoded"].astype(np.bool_)
    num_re = columns["num_allocated_re"].astype(np.int64)
    slot_idx = columns["slot_idx"].astype(np.int64)
    olla_offset = columns["olla_offset_db"].astype(np.float64)

    scheduled = num_re > 0
    n_sched = int(np.sum(scheduled))
    if n_sched == 0:
        return None
    bler_full = float(np.sum(scheduled & ~decoded)) / float(n_sched)

    pre_mask = scheduled & (slot_idx < _PRE_CONV_LAST_SLOT_EXCLUSIVE)
    steady_mask = scheduled & (slot_idx >= _STEADY_FIRST_SLOT_INCLUSIVE)
    n_pre = int(np.sum(pre_mask))
    n_steady = int(np.sum(steady_mask))
    bler_pre = float(np.sum(pre_mask & ~decoded)) / float(n_pre) if n_pre > 0 else float("nan")
    bler_steady = (
        float(np.sum(steady_mask & ~decoded)) / float(n_steady) if n_steady > 0 else float("nan")
    )

    # The OLLA offset is encoded as 0.0 on non-OLLA baselines per
    # the schema docstring; report the mean of the last 10% of slots
    # as the convergence anchor so a single noisy final slot does not
    # dominate.
    tail_start = max(0, int(slot_idx.max()) - int(0.1 * slot_idx.max()))
    tail_mask = slot_idx >= tail_start
    olla_offset_final = (
        float(np.mean(olla_offset[tail_mask])) if int(np.sum(tail_mask)) > 0 else 0.0
    )

    return bler_full, bler_pre, bler_steady, olla_offset_final


# ---------------------------------------------------------------------------
# Per-cell aggregation
# ---------------------------------------------------------------------------


def _aggregate_strength_cell(
    manifest: dict[str, Any],
    *,
    manifest_dir: Path,
    channel: str,
    baseline: str,
    strength: float,
    attack: str,
) -> StrengthCell | None:
    """Aggregate one (channel, baseline, attack, strength) cell.

    ``attack`` is ``"over_report"`` for the attacked leg and
    ``"null"`` for the paired control. The null leg's
    ``strength_value`` is typically 0.0 in the v1 sweep; the
    selector takes whatever is on the manifest.
    """
    shards = _select_shards(
        manifest,
        tier="B",
        channel=channel,
        attack=attack,
        baseline=baseline,
    )
    if attack != "null":
        shards = [
            s
            for s in shards
            if float(s.get("scenario_tuple", {}).get("strength_value", -1.0)) == float(strength)
        ]
    if not shards:
        return None

    # Per-seed RUE-waste reuses the gate runner's helper for
    # byte-equal numbers with gate (b).
    rue_waste_by_seed = _per_seed_rue_waste(shards, manifest_dir=manifest_dir)

    bler_full_per_seed: dict[int, float] = {}
    bler_pre_per_seed: dict[int, float] = {}
    bler_steady_per_seed: dict[int, float] = {}
    offset_final_per_seed: dict[int, float] = {}

    for entry in shards:
        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = manifest_dir / shard_path.name
        if not shard_path.is_file():
            continue
        seed = int(entry.get("scenario_tuple", {}).get("seed", -1))
        result = _shard_split_bler_and_offset(shard_path)
        if result is None:
            continue
        bler_full, bler_pre, bler_steady, offset_final = result
        bler_full_per_seed[seed] = bler_full
        bler_pre_per_seed[seed] = bler_pre
        bler_steady_per_seed[seed] = bler_steady
        offset_final_per_seed[seed] = offset_final

    common_seeds = sorted(
        set(rue_waste_by_seed)
        & set(bler_full_per_seed)
        & set(bler_pre_per_seed)
        & set(bler_steady_per_seed)
        & set(offset_final_per_seed)
    )
    if not common_seeds:
        return None

    full_vals = [bler_full_per_seed[s] for s in common_seeds]
    pre_vals = [bler_pre_per_seed[s] for s in common_seeds if not np.isnan(bler_pre_per_seed[s])]
    steady_vals = [
        bler_steady_per_seed[s] for s in common_seeds if not np.isnan(bler_steady_per_seed[s])
    ]

    full_mean, full_lo, full_hi = _paired_bootstrap_ci(full_vals, rng_seed=_BOOTSTRAP_RNG_SEED)

    return StrengthCell(
        channel=channel,
        baseline=baseline,
        strength=float(strength),
        n_seeds=len(common_seeds),
        bler_full_mean=full_mean,
        bler_full_ci=(full_lo, full_hi),
        bler_pre_conv_mean=float(np.mean(pre_vals)) if pre_vals else float("nan"),
        bler_steady_mean=float(np.mean(steady_vals)) if steady_vals else float("nan"),
        olla_offset_final_mean=float(np.mean([offset_final_per_seed[s] for s in common_seeds])),
        rue_waste_mean=float(np.mean([rue_waste_by_seed[s] for s in common_seeds])),
        per_seed_rue_waste={s: rue_waste_by_seed[s] for s in common_seeds},
        per_seed_bler_full={s: bler_full_per_seed[s] for s in common_seeds},
    )


def _enumerate_strengths(
    manifest: dict[str, Any], *, channel: str, attack: str, baseline: str
) -> list[float]:
    """Sorted list of distinct ``strength_value`` floats in the
    (channel, attack, baseline) cell.
    """
    shards = _select_shards(
        manifest,
        tier="B",
        channel=channel,
        attack=attack,
        baseline=baseline,
    )
    strengths: set[float] = set()
    for entry in shards:
        try:
            sval = float(entry.get("scenario_tuple", {}).get("strength_value"))
        except (TypeError, ValueError):
            continue
        strengths.add(sval)
    return sorted(strengths)


# ---------------------------------------------------------------------------
# Per-(channel, strength) directional contrast
# ---------------------------------------------------------------------------


def _directional_at_strength(
    *,
    olla_null: StrengthCell | None,
    olla_over: StrengthCell | None,
    salad_null: StrengthCell | None,
    salad_over: StrengthCell | None,
    channel: str,
    strength: float,
) -> DirectionalCellAtStrength | None:
    """Paired-bootstrap CI on ``delta_attack(OLLA) - delta_attack(SALAD)``
    at a specific strength. Mirrors gate (b)'s Sprint 8 form but
    swept across strength rather than locked to the max.
    """
    if olla_null is None or olla_over is None:
        return None
    if salad_null is None or salad_over is None:
        return None

    common = sorted(
        set(olla_null.per_seed_rue_waste)
        & set(olla_over.per_seed_rue_waste)
        & set(salad_null.per_seed_rue_waste)
        & set(salad_over.per_seed_rue_waste)
    )
    if not common:
        return None

    delta_olla = [olla_over.per_seed_rue_waste[s] - olla_null.per_seed_rue_waste[s] for s in common]
    delta_salad = [
        salad_over.per_seed_rue_waste[s] - salad_null.per_seed_rue_waste[s] for s in common
    ]
    double_diff = [a - b for a, b in zip(delta_olla, delta_salad, strict=True)]
    mean_dd, lo_dd, hi_dd = _paired_bootstrap_ci(double_diff, rng_seed=_BOOTSTRAP_RNG_SEED)

    return DirectionalCellAtStrength(
        channel=channel,
        strength=float(strength),
        n_seeds_common=len(common),
        delta_olla_mean=float(np.mean(delta_olla)),
        delta_salad_mean=float(np.mean(delta_salad)),
        double_diff_mean=mean_dd,
        double_diff_ci=(lo_dd, hi_dd),
        survives=lo_dd > 0.0,
    )


# ---------------------------------------------------------------------------
# Recommendation heuristics
# ---------------------------------------------------------------------------


def _recommend_gate_b_anchor(
    per_channel_strength_dir: dict[str, list[DirectionalCellAtStrength]],
) -> dict[str, Any]:
    """Find the lowest strength on each channel at which the
    directional CI lower bound exceeds 0. The recommendation is
    "anchor gate (b) at strength ``s`` on channel ``c``" when one
    exists, otherwise "restrict gate (b) to channels where the
    signature survives".
    """
    per_channel: dict[str, Any] = {}
    for channel, cells in per_channel_strength_dir.items():
        surviving = [c for c in cells if c.survives]
        if surviving:
            min_strength_survives = min(c.strength for c in surviving)
            per_channel[channel] = {
                "directional_signature_survives_at_any_strength": True,
                "min_strength_survives": min_strength_survives,
                "max_strength_double_diff_mean": max(
                    cells, key=lambda c: c.strength
                ).double_diff_mean,
                "max_strength_double_diff_ci_lower": max(
                    cells, key=lambda c: c.strength
                ).double_diff_ci[0],
            }
        else:
            per_channel[channel] = {
                "directional_signature_survives_at_any_strength": False,
                "max_strength_double_diff_mean": max(
                    cells, key=lambda c: c.strength
                ).double_diff_mean
                if cells
                else None,
                "max_strength_double_diff_ci_lower": max(
                    cells, key=lambda c: c.strength
                ).double_diff_ci[0]
                if cells
                else None,
            }
    return per_channel


def _recommend_gate_j_window(
    olla_curves_by_channel: dict[str, list[StrengthCell]],
) -> dict[str, Any]:
    """Find the lowest strength at which OLLA's full-window BLER
    exceeds 0.50 on TDL-C (gate (j)'s anchor channel). If no such
    strength exists, recommend either replacing the cliff-peak
    test with a steady-state-near-tau test or moving the cliff
    search to higher strengths.
    """
    cells = olla_curves_by_channel.get("tdl_c", [])
    if not cells:
        return {"reason": "no tdl_c+olla+over_report shards in manifest"}

    sorted_cells = sorted(cells, key=lambda c: c.strength)
    full_grid = [(c.strength, c.bler_full_mean) for c in sorted_cells]
    pre_conv_grid = [(c.strength, c.bler_pre_conv_mean) for c in sorted_cells]
    steady_grid = [(c.strength, c.bler_steady_mean) for c in sorted_cells]

    cliff_strengths = [s for s, b in full_grid if b > 0.50]
    pre_cliff_strengths = [s for s, b in pre_conv_grid if not np.isnan(b) and b > 0.50]

    if cliff_strengths:
        return {
            "cliff_found_in_full_window": True,
            "cliff_first_strength_full": min(cliff_strengths),
            "max_full_bler_in_sweep": max(b for _, b in full_grid),
            "recommendation": (
                "Move gate (j) cliff search to strengths "
                f">= {min(cliff_strengths)} dB and reanchor _GATE_J_CLIFF_PEAK_BLER_FLOOR "
                f"to ~{max(b for _, b in full_grid):.2f} - 0.05."
            ),
            "full_window_grid": full_grid,
            "pre_convergence_grid": pre_conv_grid,
            "steady_state_grid": steady_grid,
        }

    return {
        "cliff_found_in_full_window": False,
        "max_full_bler_in_sweep": max(b for _, b in full_grid),
        "pre_convergence_window_cliff_found": bool(pre_cliff_strengths),
        "pre_convergence_first_strength": (
            min(pre_cliff_strengths) if pre_cliff_strengths else None
        ),
        "max_pre_convergence_bler_in_sweep": max(
            (b for _, b in pre_conv_grid if not np.isnan(b)), default=float("nan")
        ),
        "recommendation": (
            "OLLA full-window BLER stays below 0.50 across the entire over_report "
            "sweep on tdl_c -- the cliff is gone in steady state. Choose one of: "
            "(option A) replace gate (j)'s cliff-peak test with a "
            "steady-state-convergence test (assert full-window BLER in "
            "[tau - 0.05, tau + 0.10]); (option B) move the cliff search to the "
            "pre-convergence window [0, 20) slots and re-anchor the floor to the "
            "observed pre-convergence peak; (option C) restrict gate (j) to AWGN, "
            "which retains the absorbing-barrier regime."
        ),
        "full_window_grid": full_grid,
        "pre_convergence_grid": pre_conv_grid,
        "steady_state_grid": steady_grid,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _emit_console_summary(payload: dict[str, Any]) -> None:
    print(
        "[diagnose_olla_delta_up_fix] "
        f"manifest: {payload['manifest_path']}, "
        f"shards analyzed: {payload['n_shards_analyzed']}"
    )
    print()
    for channel in _CHANNELS:
        block = payload["per_channel"].get(channel)
        if block is None:
            print(f"  channel={channel}: no Tier-B shards")
            continue
        print(f"  channel={channel}")
        olla_cells = block["curves"].get("olla", [])
        if olla_cells:
            print(
                "    OLLA over_report curve (strength dB | BLER_full | BLER[0,20) "
                "| BLER[20,200) | OLLA_offset_final dB | rue_waste)"
            )
            for cell in olla_cells:
                print(
                    f"      {cell['strength']:>5.1f} | "
                    f"{cell['bler_full_mean']:.3f} | "
                    f"{cell['bler_pre_conv_mean']:.3f} | "
                    f"{cell['bler_steady_mean']:.3f} | "
                    f"{cell['olla_offset_final_mean']:>6.2f} | "
                    f"{cell['rue_waste_mean']:.3f}"
                )
        dir_cells = block.get("directional_by_strength", [])
        if dir_cells:
            print("    directional CI per strength (delta_attack(OLLA) - delta_attack(SALAD)):")
            for d in dir_cells:
                marker = "PASS" if d["survives"] else "FAIL"
                print(
                    f"      {d['strength']:>5.1f} dB | mean={d['double_diff_mean']:+.4f} "
                    f"CI=[{d['double_diff_ci'][0]:+.4f}, {d['double_diff_ci'][1]:+.4f}] "
                    f"n={d['n_seeds_common']} {marker}"
                )
    print()
    print("[diagnose_olla_delta_up_fix] gate (b) recommendation:")
    for channel, info in payload["recommendations"]["gate_b"].items():
        print(f"  channel={channel}: {json.dumps(info, indent=2)}")
    print()
    print("[diagnose_olla_delta_up_fix] gate (j) recommendation:")
    rec = payload["recommendations"]["gate_j"]
    print(f"  {rec.get('recommendation', rec)}")


def _cell_to_json(cell: StrengthCell) -> dict[str, Any]:
    return {
        "channel": cell.channel,
        "baseline": cell.baseline,
        "strength": cell.strength,
        "n_seeds": cell.n_seeds,
        "bler_full_mean": cell.bler_full_mean,
        "bler_full_ci": list(cell.bler_full_ci),
        "bler_pre_conv_mean": cell.bler_pre_conv_mean,
        "bler_steady_mean": cell.bler_steady_mean,
        "olla_offset_final_mean": cell.olla_offset_final_mean,
        "rue_waste_mean": cell.rue_waste_mean,
    }


def _dir_to_json(d: DirectionalCellAtStrength) -> dict[str, Any]:
    return {
        "channel": d.channel,
        "strength": d.strength,
        "n_seeds_common": d.n_seeds_common,
        "delta_olla_mean": d.delta_olla_mean,
        "delta_salad_mean": d.delta_salad_mean,
        "double_diff_mean": d.double_diff_mean,
        "double_diff_ci": list(d.double_diff_ci),
        "survives": d.survives,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Characterize the v1 manifest after the OLLA delta_up fix. "
            "Emits per-(channel, baseline, strength) BLER curves, the "
            "pre-convergence vs steady-state split, OLLA offset "
            "trajectories, and per-(channel, strength) directional CIs "
            "on delta_attack(OLLA) - delta_attack(SALAD). Recommends "
            "concrete gate (b) and gate (j) threshold updates."
        ),
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="path to dataset/wheatley_csi/manifests/v1/manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "results" / "diagnostics" / "olla_delta_up_fix_verification.json",
        help="path to the emitted JSON summary",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    manifest_dir = args.manifest.resolve().parent

    per_channel_payload: dict[str, Any] = {}
    olla_curves_by_channel: dict[str, list[StrengthCell]] = {}
    per_channel_strength_dir: dict[str, list[DirectionalCellAtStrength]] = {}
    n_shards_analyzed = 0

    for channel in _CHANNELS:
        curves: dict[str, list[dict[str, Any]]] = {}
        cells_by_baseline_strength: dict[tuple[str, float], StrengthCell] = {}

        # Anchor the null leg once per (channel, baseline).
        null_cells: dict[str, StrengthCell | None] = {}
        for baseline in _BASELINES:
            null_cell = _aggregate_strength_cell(
                manifest,
                manifest_dir=manifest_dir,
                channel=channel,
                baseline=baseline,
                strength=0.0,
                attack="null",
            )
            null_cells[baseline] = null_cell
            if null_cell is not None:
                n_shards_analyzed += null_cell.n_seeds

        # Sweep the attacked-leg strengths per baseline.
        for baseline in _BASELINES:
            strengths = _enumerate_strengths(
                manifest,
                channel=channel,
                attack="over_report",
                baseline=baseline,
            )
            curves[baseline] = []
            for sval in strengths:
                cell = _aggregate_strength_cell(
                    manifest,
                    manifest_dir=manifest_dir,
                    channel=channel,
                    baseline=baseline,
                    strength=sval,
                    attack="over_report",
                )
                if cell is None:
                    continue
                cells_by_baseline_strength[(baseline, sval)] = cell
                curves[baseline].append(_cell_to_json(cell))
                n_shards_analyzed += cell.n_seeds

        olla_curves_by_channel[channel] = [
            cells_by_baseline_strength[(b, s)]
            for (b, s) in cells_by_baseline_strength
            if b == "olla"
        ]

        # Directional CIs at each over_report strength we have for OLLA.
        olla_strengths = sorted(s for (b, s) in cells_by_baseline_strength if b == "olla")
        dir_cells: list[DirectionalCellAtStrength] = []
        for sval in olla_strengths:
            dir_cell = _directional_at_strength(
                olla_null=null_cells["olla"],
                olla_over=cells_by_baseline_strength.get(("olla", sval)),
                salad_null=null_cells["salad"],
                salad_over=cells_by_baseline_strength.get(("salad", sval)),
                channel=channel,
                strength=sval,
            )
            if dir_cell is not None:
                dir_cells.append(dir_cell)
        per_channel_strength_dir[channel] = dir_cells

        per_channel_payload[channel] = {
            "curves": curves,
            "directional_by_strength": [_dir_to_json(d) for d in dir_cells],
        }

    payload: dict[str, Any] = {
        "manifest_path": str(args.manifest),
        "n_shards_analyzed": n_shards_analyzed,
        "config": {
            "channels": list(_CHANNELS),
            "baselines": list(_BASELINES),
            "pre_conv_last_slot_exclusive": _PRE_CONV_LAST_SLOT_EXCLUSIVE,
            "steady_first_slot_inclusive": _STEADY_FIRST_SLOT_INCLUSIVE,
            "bootstrap_rng_seed": _BOOTSTRAP_RNG_SEED,
        },
        "per_channel": per_channel_payload,
        "recommendations": {
            "gate_b": _recommend_gate_b_anchor(per_channel_strength_dir),
            "gate_j": _recommend_gate_j_window(olla_curves_by_channel),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[diagnose_olla_delta_up_fix] wrote {args.output}")
    print()
    _emit_console_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
