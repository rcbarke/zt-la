"""Phase 4 Sprint 9.5 Phase A REVISED — live-manifest diagnostic.

A simpler, schema-correct diagnostic that operates directly on the
on-disk manifest (no freeze dependency) and reads the actual shard
column names. Replaces the older ``diagnose_multiue_threshold.py``
contract that read ``sinr_eff_db`` (which doesn't exist in the
schema) and required a frozen release.

This diagnostic:

* Reads ``sinr_true_db`` (the real per-record SINR column)
* Reads ``decoded`` (per-record decode outcome; BLER = 1 - mean)
* Reads ``num_allocated_re`` to filter PF-winner records
* Bins by (channel, baseline, allocator, attack, selective_target_ue_id)
* Reports per-cell aggregates AND per-shard breakdown
* Compares urban_canyon_multiue against AWGN / TDL / CDL healthy
  references in the same manifest

Run:
    python scripts/infra/diagnose_live_manifest.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_HEALTHY_REFERENCE_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d", "cdl_a")
"""Channels treated as v1.1 healthy references. Operating SINR on
these should land within a few dB of the configured ``mean_snr_db``
(typically 12.0). Used as a control when interpreting the
urban_canyon_multiue cells: if the references pass and only
urban_canyon_multiue fails, the bug is RT-specific."""

_TARGET_CHANNEL: str = "urban_canyon_multiue"

_GATE_K_BLER_THRESHOLD: float = 0.15
"""Gate (k) PASS threshold: post-fix null cells must show mean BLER
strictly below this value on PRB-winning records."""


def _read_shard_stats(shard_path: Path) -> dict[str, Any]:
    """Read SINR + BLER stats from one shard, with the schema-correct
    column names and PF-winner filter applied.

    Returns a dict with NaN-safe statistics. If the shard is missing
    required columns, returns ``{'status': 'incompatible', ...}``
    rather than raising.
    """
    try:
        with h5py.File(shard_path, "r") as f:
            keys = set(f.keys())
            required = {"sinr_true_db", "decoded", "num_allocated_re"}
            if not required.issubset(keys):
                return {
                    "status": "incompatible",
                    "missing": sorted(required - keys),
                    "present": sorted(keys),
                }

            sinr = f["sinr_true_db"][:]
            decoded = f["decoded"][:]
            re_col = f["num_allocated_re"][:]
            mcs = f["mcs"][:] if "mcs" in keys else None
            rank = f["rank"][:] if "rank" in keys else None
    except Exception as exc:  # pragma: no cover -- I/O error path
        return {"status": "io_error", "error": repr(exc)}

    winner = re_col > 0
    n_winners = int(winner.sum())

    # NaN-safe helpers
    def _stats(arr: np.ndarray) -> dict[str, float]:
        if arr.size == 0:
            return {
                "n": 0,
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
            }
        arr = arr.astype(np.float64, copy=False)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {
                "n": int(arr.size),
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
            }
        return {
            "n": int(finite.size),
            "mean": float(finite.mean()),
            "std": float(finite.std()),
            "min": float(finite.min()),
            "max": float(finite.max()),
        }

    out: dict[str, Any] = {
        "status": "ok",
        "winner_fraction": float(winner.mean()),
        "n_records": int(re_col.size),
        "n_winner_records": n_winners,
        "sinr_true_db__all": _stats(sinr),
        "sinr_true_db__winner": _stats(sinr[winner]) if n_winners else _stats(np.array([])),
        # BLER = 1 - mean(decoded); on winner-only to dodge the
        # 1/N_UE dilution where losing UEs report decoded=0 without
        # having attempted decode.
        "decoded__winner": (
            _stats(decoded[winner].astype(np.float64)) if n_winners else _stats(np.array([]))
        ),
    }
    if mcs is not None and n_winners > 0:
        out["mcs__winner"] = _stats(mcs[winner].astype(np.float64))
    if rank is not None and n_winners > 0:
        out["rank__winner"] = _stats(rank[winner].astype(np.float64))
    return out


def _cell_key(entry: dict[str, Any]) -> tuple[str, str, str, str, Any]:
    """Cell partition: (channel, baseline, allocator, attack, selective_target_ue_id).

    Strength dimension is collapsed (so e.g., all over_report strengths in a
    given baseline/allocator are aggregated into one row). For the null
    cells gate (k) targets, there's only one strength anyway.
    """
    t = entry["scenario_tuple"]
    return (
        t.get("channel"),
        t.get("baseline"),
        t.get("allocator"),
        t.get("attack"),
        t.get("selective_target_ue_id"),
    )


def diagnose(manifest_path: Path) -> dict[str, Any]:
    """Aggregate per-cell SINR + BLER stats from the manifest."""
    manifest = json.loads(manifest_path.read_text())
    by_cell: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)

    for entry in manifest["scenarios"]:
        # Skip records that errored during materialization
        if entry.get("error") is not None:
            continue
        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = manifest_path.parent / shard_path
        if not shard_path.is_file():
            continue
        stats = _read_shard_stats(shard_path)
        if stats.get("status") != "ok":
            continue
        by_cell[_cell_key(entry)].append(
            {
                "scenario_id": entry["scenario_id"],
                "stats": stats,
            }
        )

    # Reduce per-cell across shards
    cells = []
    for key, shard_rows in by_cell.items():
        channel, baseline, allocator, attack, sel_ue = key
        per_shard_bler = []
        per_shard_sinr_mean = []
        per_shard_sinr_min = []
        per_shard_mcs_mean = []
        per_shard_winner_frac = []
        for row in shard_rows:
            s = row["stats"]
            if s["decoded__winner"]["n"] > 0:
                per_shard_bler.append(1.0 - s["decoded__winner"]["mean"])
            if s["sinr_true_db__winner"]["n"] > 0:
                per_shard_sinr_mean.append(s["sinr_true_db__winner"]["mean"])
                per_shard_sinr_min.append(s["sinr_true_db__winner"]["min"])
            if "mcs__winner" in s:
                per_shard_mcs_mean.append(s["mcs__winner"]["mean"])
            per_shard_winner_frac.append(s["winner_fraction"])

        def _agg(xs: list[float]) -> dict[str, float]:
            if not xs:
                return {
                    "n": 0,
                    "mean": float("nan"),
                    "std": float("nan"),
                    "min": float("nan"),
                    "max": float("nan"),
                }
            arr = np.asarray(xs, dtype=np.float64)
            return {
                "n": int(arr.size),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }

        cells.append(
            {
                "channel": channel,
                "baseline": baseline,
                "allocator": allocator,
                "attack": attack,
                "selective_target_ue_id": sel_ue,
                "n_shards": len(shard_rows),
                "winner_fraction": _agg(per_shard_winner_frac),
                "bler_winner": _agg(per_shard_bler),
                "sinr_true_db_winner": _agg(per_shard_sinr_mean),
                "sinr_true_db_min": _agg(per_shard_sinr_min),
                "mcs_winner": _agg(per_shard_mcs_mean),
            }
        )

    # Sort: target channel first, then healthy references
    def _sort_key(c: dict[str, Any]) -> tuple:
        ch = c["channel"]
        ch_rank = 0 if ch == _TARGET_CHANNEL else (1 if ch in _HEALTHY_REFERENCE_CHANNELS else 2)
        return (
            ch_rank,
            ch,
            c["baseline"],
            c["allocator"],
            c["attack"],
            c["selective_target_ue_id"] is not None,
            c["selective_target_ue_id"],
        )

    cells.sort(key=_sort_key)

    return {
        "manifest": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "n_scenarios_in_manifest": manifest.get("n_scenarios"),
        "n_cells": len(cells),
        "cells": cells,
    }


def _print_summary(report: dict[str, Any]) -> None:
    """Print a compact human-readable summary."""
    print(f"manifest: {report['manifest']}")
    print(f"schema: {report['schema_version']}  n_scenarios: {report['n_scenarios_in_manifest']}")
    print(f"n_cells: {report['n_cells']}")
    print()

    # Headline: gate (k) status on urban_canyon_multiue + null + sel_ue=None
    target_null_cells = [
        c
        for c in report["cells"]
        if c["channel"] == _TARGET_CHANNEL
        and c["attack"] == "null"
        and c["selective_target_ue_id"] is None
    ]
    if target_null_cells:
        print(f"=== Gate (k) candidates: {_TARGET_CHANNEL} + null + lockstep ===")
        print(
            f"{'baseline':>12s}  {'allocator':>12s}  {'n_sh':>4s}  "
            f"{'sinr_mean':>10s}  {'sinr_min':>9s}  {'bler':>7s}  {'mcs':>6s}  {'verdict':s}"
        )
        gate_k_pass = True
        for c in target_null_cells:
            bler = c["bler_winner"]["mean"]
            verdict = "PASS" if (not np.isnan(bler) and bler < _GATE_K_BLER_THRESHOLD) else "FAIL"
            if verdict == "FAIL":
                gate_k_pass = False
            print(
                f"{c['baseline']:>12s}  {c['allocator']:>12s}  "
                f"{c['n_shards']:>4d}  "
                f"{c['sinr_true_db_winner']['mean']:>10.2f}  "
                f"{c['sinr_true_db_min']['mean']:>9.2f}  "
                f"{bler:>7.4f}  "
                f"{c['mcs_winner']['mean']:>6.2f}  "
                f"{verdict}"
            )
        print(f"\nGate (k) overall: {'PASS' if gate_k_pass else 'FAIL'}\n")

    # Healthy reference channels for sanity
    print("=== Healthy reference channels (AWGN/TDL/CDL) + null ===")
    print(
        f"{'channel':>14s}  {'baseline':>12s}  {'n_sh':>4s}  " f"{'sinr_mean':>10s}  {'bler':>7s}"
    )
    ref_null = [
        c
        for c in report["cells"]
        if c["channel"] in _HEALTHY_REFERENCE_CHANNELS
        and c["attack"] == "null"
        and c["selective_target_ue_id"] is None
    ]
    for c in ref_null[:8]:  # first 8 are enough for sanity
        print(
            f"{c['channel']:>14s}  {c['baseline']:>12s}  "
            f"{c['n_shards']:>4d}  "
            f"{c['sinr_true_db_winner']['mean']:>10.2f}  "
            f"{c['bler_winner']['mean']:>7.4f}"
        )
    print()

    # Phase B selective summary
    sel_cells = [
        c
        for c in report["cells"]
        if c["channel"] == _TARGET_CHANNEL and c["selective_target_ue_id"] is not None
    ]
    if sel_cells:
        print(f"=== Phase B selective cells: {len(sel_cells)} ===")
        # Aggregate by sel_ue
        by_sel = collections.defaultdict(list)
        for c in sel_cells:
            by_sel[c["selective_target_ue_id"]].append(c["sinr_true_db_winner"]["mean"])
        print(f"{'sel_ue':>8s}  {'n_cells':>8s}  {'mean_sinr':>11s}")
        for sel_ue in sorted(by_sel):
            arr = np.asarray([x for x in by_sel[sel_ue] if not np.isnan(x)])
            if arr.size:
                print(f"{sel_ue!s:>8s}  {len(by_sel[sel_ue]):>8d}  {arr.mean():>11.2f}")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Sprint 9.5 Phase A REVISED diagnostic. Reads the on-disk "
            "manifest directly (no freeze required), inspects shard "
            "schema columns (sinr_true_db, decoded, num_allocated_re), "
            "aggregates per-cell SINR + BLER, and reports gate (k) "
            "status alongside healthy-reference channels for context."
        )
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="Path to manifest.json (on-disk live manifest, NOT a frozen release archive)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the full JSON report. "
        "If omitted, only stdout summary is printed.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip JSON output; only print the stdout summary.",
    )
    args = parser.parse_args(argv)

    if not args.manifest.is_file():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    report = diagnose(args.manifest)
    _print_summary(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str))
        print(f"wrote full report to {args.output}")

    # Exit code: 0 if gate (k) passes, 1 otherwise
    target_null_cells = [
        c
        for c in report["cells"]
        if c["channel"] == _TARGET_CHANNEL
        and c["attack"] == "null"
        and c["selective_target_ue_id"] is None
    ]
    if not target_null_cells:
        print("WARN: no urban_canyon_multiue lockstep null cells found", file=sys.stderr)
        return 0
    all_pass = all(
        (not np.isnan(c["bler_winner"]["mean"]))
        and c["bler_winner"]["mean"] < _GATE_K_BLER_THRESHOLD
        for c in target_null_cells
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
