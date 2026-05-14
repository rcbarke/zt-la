"""Phase 4 Sprint 9.5 Phase A -- RT SINR root-cause diagnostic (REVISED).

Runs against the live on-disk manifest and the real LFS-pulled shards.
Confirms or refutes the three findings from the code-level RCA:

  FINDING 1 -- Global-vs-per-UE normalization
    ``normalize_cfr_to_unit_power`` applies ONE global scalar across
    the whole 7-D CFR including the UE axis. Sionna's own
    ``paths.cfr(normalize=True)`` normalizes per-receiver
    (``axis=(1,3,4,5)``, UE axis left un-reduced). Symptom in the
    shards: per-UE trajectory-mean SINR is spread across a wide band
    instead of clustered near ``mean_snr_db``.

  FINDING 2 -- dB-domain vs linear-domain trajectory averaging
    Even correct per-UE normalization only guarantees the LINEAR
    mean of per-slot SINR equals ``mean_snr_db``. A UE whose
    trajectory runs through deep NLoS shadow concentrates its energy
    in a few LoS slots; the arithmetic mean of the per-slot dB
    values is then far below ``mean_snr_db``. Symptom: large
    per-UE ``sinr_true_db`` std, and ``mean(dB) << 10*log10(mean(lin))``.

  FINDING 3 -- RT channel is seed-invariant
    ``urban_street_canyon_preset`` is invoked without ``seed_idx`` and
    the scene is purely specular (no diffuse / scattering / refraction),
    so the path solver is deterministic. Pre-fix, every sweep seed
    therefore produces the same channel. Detection is by MAGNITUDE, not
    bit-equality: even a seed-invariant channel shows tiny per-shard
    differences in ``sinr_true_db`` because the HARQ / measurement-noise
    RNGs are seeded per scenario. A diff below ``--seed-channel-
    threshold-db`` (default 0.5 dB) is that RNG jitter and means the
    channel is effectively seed-invariant; a whole-dB diff means the
    channel genuinely varies across seeds (the post-fix expectation,
    where ``seed_idx`` selects distinct trajectory variants).

Also cross-checks the round-robin / PF allocator winner-set question:
round-robin ``winner = t % n_ues`` is channel- and controller-blind,
so its ``sinr_true_db_winner`` aggregate is identical across baselines
and attacks BY CONSTRUCTION. This is expected, not a bug; the script
prints the evidence so the reviewer can confirm.

This script is READ-ONLY. It does not modify the manifest or shards.

Run:
    python scripts/infra/diagnose_rt_sinr_rca.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json \\
        --output results/rq1/rt_sinr_rca.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_TARGET_CHANNEL = "urban_canyon_multiue"
_REQUIRED_COLUMNS = ("sinr_true_db", "decoded", "num_allocated_re", "ue_id", "slot_idx")


# ---------------------------------------------------------------------------
# Shard reading
# ---------------------------------------------------------------------------
def _read_shard(shard_path: Path) -> dict[str, Any] | None:
    """Read the columns needed for the RCA. Returns None if incompatible."""
    try:
        with h5py.File(shard_path, "r") as f:
            keys = set(f.keys())
            if not set(_REQUIRED_COLUMNS).issubset(keys):
                return {
                    "status": "incompatible",
                    "missing": sorted(set(_REQUIRED_COLUMNS) - keys),
                }
            out = {
                "status": "ok",
                "sinr_true_db": np.asarray(f["sinr_true_db"][:], dtype=np.float64),
                "decoded": np.asarray(f["decoded"][:]).astype(bool),
                "num_allocated_re": np.asarray(f["num_allocated_re"][:], dtype=np.int64),
                "ue_id": np.asarray(f["ue_id"][:], dtype=np.int64),
                "slot_idx": np.asarray(f["slot_idx"][:], dtype=np.int64),
            }
            for opt in ("mcs", "bler_predicted", "is_dl_slot"):
                if opt in keys:
                    out[opt] = np.asarray(f[opt][:])
            return out
    except Exception as exc:  # pragma: no cover -- I/O path
        return {"status": "io_error", "error": repr(exc)}


def _cell_key(t: dict[str, Any]) -> tuple:
    """Cell partition WITHOUT seed -- so we can compare seeds within a cell.

    Includes every scenario-tuple axis that affects the channel-grounded
    ``sinr_true_db`` EXCEPT seed. ``mobility`` matters: for an RT scene it
    selects the trajectory regime, so two scenarios that differ only in
    ``mobility`` are genuinely different channels and must not be pooled
    into one cell -- otherwise the FINDING 3 seed comparison would pick up
    the mobility difference and misreport it as seed-driven channel
    variation. ``traffic`` and ``num_ues`` are included for the same
    "same everything except seed" hygiene even though traffic does not
    touch the channel; pooling across them would still produce spurious
    same-seed shard pairs.
    """
    return (
        t.get("channel"),
        t.get("baseline"),
        t.get("allocator"),
        t.get("attack"),
        t.get("strength_field"),
        t.get("strength_value"),
        t.get("selective_target_ue_id"),
        t.get("mobility"),
        t.get("traffic"),
        t.get("num_ues"),
        t.get("oscillatory_period_slots"),
        t.get("targeted_tail_predicate_k"),
    )


# ---------------------------------------------------------------------------
# Per-UE trajectory statistics
# ---------------------------------------------------------------------------
def _per_ue_traj_stats(shard: dict[str, Any]) -> dict[int, dict[str, float]]:
    """Per-UE SINR statistics over that UE's whole trajectory (all slots).

    The shard is a flat per-(slot, ue) record array. We group by ue_id and
    compute, per UE:
      * mean_db    -- arithmetic mean of per-slot sinr_true_db (dB domain)
      * lin_mean_db-- 10*log10(mean of linear per-slot SINR) (linear domain)
      * std_db, min_db, max_db, range_db
      * n_slots
    The gap (lin_mean_db - mean_db) is the dB-vs-linear averaging artifact
    that FINDING 2 predicts will be large for shadow-trajectory UEs.
    """
    sinr = shard["sinr_true_db"]
    ue = shard["ue_id"]
    stats: dict[int, dict[str, float]] = {}
    for u in sorted(set(ue.tolist())):
        col = sinr[ue == u]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        lin = np.power(10.0, col / 10.0)
        lin_mean = float(lin.mean())
        stats[int(u)] = {
            "n_slots": int(col.size),
            "mean_db": float(col.mean()),
            "lin_mean_db": float(10.0 * math.log10(lin_mean)) if lin_mean > 0 else float("nan"),
            "std_db": float(col.std()),
            "min_db": float(col.min()),
            "max_db": float(col.max()),
            "range_db": float(col.max() - col.min()),
        }
    return stats


# ---------------------------------------------------------------------------
# Main diagnosis
# ---------------------------------------------------------------------------
def diagnose(
    manifest_path: Path,
    *,
    max_shards_per_cell: int = 8,
    seed_channel_threshold_db: float = 0.5,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    scenarios = manifest.get("scenarios", [])

    by_cell: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
    for entry in scenarios:
        if entry.get("error") is not None:
            continue
        t = entry.get("scenario_tuple", {})
        if t.get("channel") != _TARGET_CHANNEL:
            continue
        by_cell[_cell_key(t)].append(entry)

    findings: dict[str, Any] = {
        "manifest": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "target_channel": _TARGET_CHANNEL,
        "n_target_cells": len(by_cell),
        "seed_channel_threshold_db": seed_channel_threshold_db,
        "finding_1_per_ue_spread": [],
        "finding_2_db_vs_linear": [],
        "finding_3_seed_invariance": [],
        "rr_vs_pf_winner_set": [],
        "warnings": [],
    }

    for key, entries in sorted(by_cell.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        # _cell_key returns a 12-tuple; we only need a few fields for
        # labelling the report rows.
        (
            _channel,
            baseline,
            allocator,
            attack,
            _sfield,
            sval,
            sel_ue,
            _mobility,
            _traffic,
            _num_ues,
            _osc_period,
            _tail_k,
        ) = key
        entries = sorted(entries, key=lambda e: e["scenario_tuple"].get("seed", 0))

        # Read up to max_shards_per_cell shards for this cell.
        shards: list[tuple[int, dict[str, Any]]] = []
        for entry in entries[:max_shards_per_cell]:
            sp = Path(entry["shard_path"])
            if not sp.is_absolute():
                sp = manifest_path.parent / sp
            if not sp.is_file():
                continue
            data = _read_shard(sp)
            if data is None or data.get("status") != "ok":
                if data is not None and data.get("status") == "incompatible":
                    findings["warnings"].append(
                        f"{entry['scenario_id']}: missing columns {data.get('missing')}"
                    )
                continue
            shards.append((int(entry["scenario_tuple"].get("seed", 0)), data))

        if not shards:
            continue

        # ---- FINDING 1 + 2: per-UE trajectory stats on the first shard ----
        seed0, shard0 = shards[0]
        per_ue = _per_ue_traj_stats(shard0)
        ue_means = [v["mean_db"] for v in per_ue.values()]
        ue_lin_means = [v["lin_mean_db"] for v in per_ue.values()]
        if ue_means:
            findings["finding_1_per_ue_spread"].append(
                {
                    "cell": {
                        "baseline": baseline,
                        "allocator": allocator,
                        "attack": attack,
                        "strength_value": sval,
                        "selective_target_ue_id": sel_ue,
                        "seed": seed0,
                    },
                    "per_ue_mean_db": {str(u): per_ue[u]["mean_db"] for u in per_ue},
                    "per_ue_lin_mean_db": {str(u): per_ue[u]["lin_mean_db"] for u in per_ue},
                    "per_ue_std_db": {str(u): per_ue[u]["std_db"] for u in per_ue},
                    "per_ue_range_db": {str(u): per_ue[u]["range_db"] for u in per_ue},
                    "spread_of_per_ue_mean_db": float(max(ue_means) - min(ue_means)),
                    "spread_of_per_ue_lin_mean_db": float(max(ue_lin_means) - min(ue_lin_means)),
                }
            )
            # FINDING 2: dB-vs-linear gap per UE.
            for u, v in per_ue.items():
                gap = v["lin_mean_db"] - v["mean_db"]
                findings["finding_2_db_vs_linear"].append(
                    {
                        "cell": {
                            "baseline": baseline,
                            "allocator": allocator,
                            "attack": attack,
                            "selective_target_ue_id": sel_ue,
                            "seed": seed0,
                        },
                        "ue_id": u,
                        "mean_db": v["mean_db"],
                        "lin_mean_db": v["lin_mean_db"],
                        "db_vs_linear_gap_db": float(gap),
                        "std_db": v["std_db"],
                        "range_db": v["range_db"],
                    }
                )

        # ---- FINDING 3: seed invariance ----
        # Compare sinr_true_db (sorted by (ue_id, slot_idx)) across seed
        # shards. A binary "identical" flag is the wrong model: even a
        # genuinely seed-invariant RT channel will show tiny per-shard
        # differences because (a) the HARQ / measurement-noise RNGs are
        # seeded per scenario and (b) the GPU path solver's floating-point
        # reductions are not bitwise-deterministic. The question FINDING 3
        # actually asks is "does the *channel* vary across seeds" -- and
        # that is a magnitude question. We classify each seed comparison:
        #   * byte_identical    -- max_abs_diff_db < 1e-9 (bit-equal;
        #                          only seen on a deterministic CPU
        #                          backend, never on GPU hardware)
        #   * noise_floor_only  -- < seed_channel_threshold_db; the
        #                          channel is effectively seed-invariant
        #                          and only downstream noise RNGs / GPU
        #                          float jitter vary
        #   * channel_varies    -- >= threshold; genuine channel
        #                          diversity across seeds
        # Genuine RT channel diversity (distinct trajectory variants
        # selected by seed_idx) differs by whole dB -- the post-fix
        # validator's C4 check measured a relative CFR difference of
        # ~0.73 between variants. RNG / GPU-float jitter differs by
        # hundredths of a dB. The default 0.5 dB threshold sits an order
        # of magnitude above the jitter and an order of magnitude below
        # genuine diversity, so it is robust to the exact GPU-noise
        # magnitude of the host that generated the shards.
        if len(shards) >= 2:

            def _canonical(d: dict[str, Any]) -> np.ndarray:
                order = np.lexsort((d["slot_idx"], d["ue_id"]))
                return d["sinr_true_db"][order]

            ref_seed, ref_data = shards[0]
            ref = _canonical(ref_data)
            seed_diffs = []
            for sd, data in shards[1:]:
                if int(sd) == int(ref_seed):
                    # With the tightened _cell_key this should not happen
                    # (a cell is "same everything except seed"), but guard
                    # defensively: a same-seed pair is not a seed-diversity
                    # test, so skip it rather than letting it dilute the
                    # verdict.
                    seed_diffs.append({"seed": sd, "status": "same_seed_skipped"})
                    continue
                cur = _canonical(data)
                if cur.shape != ref.shape:
                    seed_diffs.append({"seed": sd, "status": "shape_mismatch"})
                    continue
                max_abs = float(np.nanmax(np.abs(cur - ref))) if ref.size else 0.0
                if max_abs < 1e-9:
                    cls = "byte_identical"
                elif max_abs < seed_channel_threshold_db:
                    cls = "noise_floor_only"
                else:
                    cls = "channel_varies"
                seed_diffs.append(
                    {
                        "seed": sd,
                        "max_abs_diff_db": max_abs,
                        "classification": cls,
                    }
                )
            # The cell is seed-invariant (the bug) if NO seed comparison
            # shows genuine channel-level variation. ``n_seed_comparisons``
            # counts only real cross-seed comparisons; a cell with none
            # (all shards skipped / shape-mismatched) cannot test FINDING 3
            # and is reported with channel_varies_across_seeds = None.
            comparisons = [c for c in seed_diffs if "classification" in c]
            if comparisons:
                channel_varies: bool | None = any(
                    c["classification"] == "channel_varies" for c in comparisons
                )
            else:
                channel_varies = None
            findings["finding_3_seed_invariance"].append(
                {
                    "cell": {
                        "baseline": baseline,
                        "allocator": allocator,
                        "attack": attack,
                        "selective_target_ue_id": sel_ue,
                    },
                    "reference_seed": ref_seed,
                    "n_seed_shards_compared": len(shards),
                    "n_seed_comparisons": len(comparisons),
                    "seed_channel_threshold_db": seed_channel_threshold_db,
                    "seed_comparisons": seed_diffs,
                    "max_abs_diff_db_over_seeds": (
                        max((c["max_abs_diff_db"] for c in comparisons), default=0.0)
                    ),
                    "channel_varies_across_seeds": channel_varies,
                }
            )

        # ---- RR vs PF winner-set check ----
        # For the FIRST shard of this cell, record which (ue,slot) are winners.
        winner_mask = shard0["num_allocated_re"] > 0
        order = np.lexsort((shard0["slot_idx"], shard0["ue_id"]))
        winner_canonical = winner_mask[order]
        findings["rr_vs_pf_winner_set"].append(
            {
                "cell": {
                    "baseline": baseline,
                    "allocator": allocator,
                    "attack": attack,
                    "selective_target_ue_id": sel_ue,
                    "seed": seed0,
                },
                "winner_fraction": float(winner_mask.mean()),
                # Fingerprint of the winner set: hash of the canonical mask.
                # RR cells with the same n_ues/n_slots will share this hash
                # across ALL baselines/attacks; PF cells will not.
                "winner_set_fingerprint": int(hash(winner_canonical.tobytes()) & 0xFFFFFFFF),
            }
        )

    return findings


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------
def _print_summary(f: dict[str, Any]) -> None:
    print(f"manifest: {f['manifest']}  schema: {f['schema_version']}")
    print(f"target channel: {f['target_channel']}  cells analyzed: {f['n_target_cells']}")
    print()

    # FINDING 1
    print("=" * 78)
    print("FINDING 1 -- per-UE SINR spread (global normalization collapses UEs)")
    print("=" * 78)
    print("If normalization were per-UE, spread_of_per_ue_lin_mean_db ~ 0.")
    print("A large spread confirms the global-scalar normalization bug.")
    rows = f["finding_1_per_ue_spread"]
    if rows:
        worst = max(rows, key=lambda r: r["spread_of_per_ue_lin_mean_db"])
        print(f"  cells inspected: {len(rows)}")
        spreads = [r["spread_of_per_ue_lin_mean_db"] for r in rows]
        print(
            f"  spread_of_per_ue_lin_mean_db: "
            f"min={min(spreads):.2f}  median={sorted(spreads)[len(spreads) // 2]:.2f}  "
            f"max={max(spreads):.2f} dB"
        )
        c = worst["cell"]
        print(
            f"  worst cell: {c['baseline']}/{c['allocator']}/{c['attack']} "
            f"sel_ue={c['selective_target_ue_id']} seed={c['seed']}"
        )
        print(f"    per-UE lin_mean_db: {worst['per_ue_lin_mean_db']}")
        print(f"    per-UE mean_db:     {worst['per_ue_mean_db']}")
    print()

    # FINDING 2
    print("=" * 78)
    print("FINDING 2 -- dB-domain vs linear-domain trajectory averaging")
    print("=" * 78)
    print("db_vs_linear_gap_db = 10log10(mean linear SINR) - mean(SINR in dB).")
    print("A large positive gap means the UE's energy is concentrated in a few")
    print("LoS slots; the rest of the trajectory sits far below mean_snr_db.")
    rows = f["finding_2_db_vs_linear"]
    if rows:
        gaps = [r["db_vs_linear_gap_db"] for r in rows]
        print(f"  per-UE samples: {len(rows)}")
        print(
            f"  db_vs_linear_gap_db: min={min(gaps):.2f}  "
            f"median={sorted(gaps)[len(gaps) // 2]:.2f}  max={max(gaps):.2f} dB"
        )
        worst = max(rows, key=lambda r: r["db_vs_linear_gap_db"])
        c = worst["cell"]
        print(
            f"  worst: {c['baseline']}/{c['allocator']}/{c['attack']} "
            f"ue={worst['ue_id']} seed={c['seed']}: "
            f"mean_db={worst['mean_db']:.2f}  lin_mean_db={worst['lin_mean_db']:.2f}  "
            f"gap={worst['db_vs_linear_gap_db']:.2f}  std={worst['std_db']:.2f}  "
            f"range={worst['range_db']:.2f}"
        )
    print()

    # FINDING 3
    print("=" * 78)
    print("FINDING 3 -- RT channel seed invariance")
    print("=" * 78)
    thr = f.get("seed_channel_threshold_db", 0.5)
    print("The specular RT scene's path solver is deterministic, so distinct")
    print("sweep seeds should NOT change the channel pre-fix. A tiny per-shard")
    print(f"diff (< {thr} dB) is just HARQ/measurement-noise RNG jitter, NOT")
    print("channel diversity; a whole-dB diff means the channel genuinely varies.")
    rows = f["finding_3_seed_invariance"]
    if rows:
        # A cell's verdict is True/False/None. None == could not be tested
        # (no genuine cross-seed comparison available). Split three ways.
        testable = [r for r in rows if r["channel_varies_across_seeds"] is not None]
        untestable = [r for r in rows if r["channel_varies_across_seeds"] is None]
        n_varies = sum(1 for r in testable if r["channel_varies_across_seeds"])
        n_invariant = len(testable) - n_varies
        diffs = [r["max_abs_diff_db_over_seeds"] for r in testable if r["n_seed_comparisons"] > 0]
        print(f"  cells with >=2 seed shards: {len(rows)}")
        print(f"  cells with a genuine cross-seed comparison: {len(testable)}")
        if untestable:
            print(f"  cells NOT testable (no distinct-seed shard pair on disk): {len(untestable)}")
        if diffs:
            diffs_sorted = sorted(diffs)
            print(
                f"  max_abs_diff_db over seeds: min={diffs_sorted[0]:.4f}  "
                f"median={diffs_sorted[len(diffs_sorted) // 2]:.4f}  "
                f"max={diffs_sorted[-1]:.4f} dB"
            )
        print(
            f"  cells where the channel is seed-INVARIANT "
            f"(<{thr} dB jitter only): {n_invariant}/{len(testable)}"
        )
        print(
            f"  cells where the channel genuinely varies across seeds: {n_varies}/{len(testable)}"
        )
        if not testable:
            print(
                "  >>> INCONCLUSIVE: no cell had two shards with distinct "
                "seeds. Raise --max-shards-per-cell or check the manifest."
            )
        elif n_invariant == len(testable):
            print(
                "  >>> CONFIRMED (pre-fix): sweep seeds provide ZERO channel "
                "diversity; only downstream noise RNGs / GPU float jitter differ."
            )
        elif n_varies == len(testable):
            print(
                "  >>> RESOLVED (post-fix): every testable cell's channel "
                "genuinely varies across seeds."
            )
        else:
            print(
                "  >>> PARTIAL: some cells seed-invariant, some not. Inspect "
                "the JSON's finding_3_seed_invariance entries."
            )
        # Show an example that was actually testable, if one exists.
        ex = testable[0] if testable else rows[0]
        c = ex["cell"]
        print(
            f"  example: {c['baseline']}/{c['allocator']}/{c['attack']}: {ex['seed_comparisons']}"
        )
    else:
        print("  (no cells had >=2 seed shards on disk; cannot test FINDING 3)")
    print()

    # RR vs PF
    print("=" * 78)
    print("RR vs PF winner-set check")
    print("=" * 78)
    print("Round-robin winner = t % n_ues -- channel/controller-blind. All RR")
    print("cells should share ONE winner_set_fingerprint; PF cells should not.")
    rows = f["rr_vs_pf_winner_set"]
    rr = [r for r in rows if r["cell"]["allocator"] == "round_robin"]
    pf = [r for r in rows if r["cell"]["allocator"] == "pf"]
    if rr:
        rr_fps = set(r["winner_set_fingerprint"] for r in rr)
        print(f"  round_robin cells: {len(rr)}  distinct winner-set fingerprints: {len(rr_fps)}")
        if len(rr_fps) == 1:
            print("  >>> CONFIRMED: every RR cell has the identical winner set.")
            print("  >>> The RR 'SINR identical across baselines' is EXPECTED, not a bug.")
    if pf:
        pf_fps = set(r["winner_set_fingerprint"] for r in pf)
        print(f"  pf cells:          {len(pf)}  distinct winner-set fingerprints: {len(pf_fps)}")
        if len(pf_fps) > 1:
            print("  >>> PF winner sets DO vary (controller/attack-coupled). Expected.")
    print()

    if f["warnings"]:
        print(f"WARNINGS ({len(f['warnings'])}):")
        for w in f["warnings"][:10]:
            print(f"  {w}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="Path to live manifest.json")
    p.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    p.add_argument(
        "--max-shards-per-cell",
        type=int,
        default=8,
        help="Cap shards read per cell (default 8). Raise to inspect more seeds.",
    )
    p.add_argument(
        "--seed-channel-threshold-db",
        type=float,
        default=0.5,
        help=(
            "FINDING 3: max_abs_diff_db below this is treated as "
            "HARQ/measurement-noise RNG jitter (channel seed-invariant); "
            "at or above it the channel genuinely varies across seeds. "
            "Default 0.5 dB."
        ),
    )
    args = p.parse_args(argv)

    if not args.manifest.is_file():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    findings = diagnose(
        args.manifest,
        max_shards_per_cell=int(args.max_shards_per_cell),
        seed_channel_threshold_db=float(args.seed_channel_threshold_db),
    )
    _print_summary(findings)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(findings, indent=2, default=str))
        print(f"\nwrote full report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
