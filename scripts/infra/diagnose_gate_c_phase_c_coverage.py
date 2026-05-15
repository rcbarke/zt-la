"""Phase 4 Sprint 9.5 Phase C -- gate (c) coverage diagnostic.

Why this script exists
----------------------
After ``configs/sweep/v1.yaml``'s ``tier_a_multiue_selective_spatial``
block was activated on ``urban_canyon_multiue_mimo``, the v1 build
runs gate (c) on 180 Tier-A ri_inflate.strength=3 shards and lands
at ``min_coverage = 0.250``, exactly 1/4. That fingerprint is the
selective-attacker convention: each Phase C shard carries 4 UEs but
only ONE of them (the ``selective_target_ue_id``) gets the real
``RIInflateAttack(strength=3)``; the other three get ``NullAttack``,
which leaves ``ri_attacked == ri_honest``. Gate (c)'s formula
``mean(ri_honest != ri_attacked)`` averages over every record in the
shard regardless of which UE produced it, so the three spared UEs
contribute zero perturbation and the mean collapses to ~1/4.

This script confirms (or refutes) that hypothesis without changing
any gate code. For every Tier-A ri_inflate.strength=3 shard it
computes:

* ``coverage_all``      -- ``mean(ri_h != ri_a)`` over every record.
                           This is exactly what gate (c) reports today.
* ``coverage_attacked`` -- ``mean(ri_h != ri_a)`` restricted to
                           records with ``is_attacked == True``. This
                           is what gate (c) *would* report if it
                           respected the Sprint 9.5 selective-attacker
                           convention. For lockstep / single-UE shards
                           (where every record is attacked) the two
                           coverages are identical by construction.
* ``coverage_target_ue`` -- ``mean(ri_h != ri_a)`` restricted to
                            records whose ``ue_id`` equals the shard's
                            ``selective_target_ue_id``. Cross-check
                            against ``coverage_attacked``; the two
                            agree on a well-formed shard.

Run
---
::

    python scripts/infra/diagnose_gate_c_phase_c_coverage.py \\
        dataset/wheatley_csi/manifests/v1/manifest.json

The script prints a per-bucket summary (single-UE / lockstep /
selective) and, for the failing bucket, the lowest-coverage shards so
the offenders are individually identifiable.

ASCII-only, ruff-clean. Python 3.11+. Depends only on numpy + h5py
(the same dependencies gate (c) itself uses).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "infra"))

# Reuse the gate's own shard loader + selector so this diagnostic
# operates on byte-identical inputs to check_dataset.py::gate_c.
from check_dataset import _load_shard_columns, _select_shards


def _bucket(entry: dict[str, Any]) -> str:
    """Classify a manifest entry by attacker convention.

    * ``single_ue``  -- the legacy 1-UE Tier-A path (cdl_a single-UE).
    * ``lockstep``   -- multi-UE shard, every UE carries the attack.
    * ``selective``  -- multi-UE shard, ``selective_target_ue_id`` set.
    """
    tup = entry.get("scenario_tuple", {})
    num_ues = int(tup.get("num_ues", 1))
    sel = tup.get("selective_target_ue_id")
    if num_ues <= 1:
        return "single_ue"
    if sel is None:
        return "lockstep"
    return "selective"


def _coverage_breakdown(
    columns: dict[str, Any],
    target_ue_id: int | None,
) -> dict[str, float | None]:
    """Compute coverage three ways for one shard's columns.

    Returns a dict with ``coverage_all`` (the current gate (c)
    formula), ``coverage_attacked`` (gate (c) restricted to records
    with ``is_attacked == True``), and ``coverage_target_ue``
    (restricted by ``ue_id == selective_target_ue_id``). Any field
    whose required column is absent comes back as ``None`` so the
    diagnostic does not crash on older-schema shards.
    """
    import numpy as np

    ri_h = columns["ri_honest"]
    ri_a = columns["ri_attacked"]
    perturbed = ri_h != ri_a

    out: dict[str, float | None] = {
        "coverage_all": float(np.mean(perturbed)),
        "coverage_attacked": None,
        "coverage_target_ue": None,
        "n_records": int(perturbed.size),
        "n_attacked_records": None,
        "n_target_ue_records": None,
    }

    if "is_attacked" in columns:
        attacked_mask = columns["is_attacked"].astype(bool)
        n_attacked = int(attacked_mask.sum())
        out["n_attacked_records"] = n_attacked
        if n_attacked > 0:
            out["coverage_attacked"] = float(np.mean(perturbed[attacked_mask]))

    if target_ue_id is not None and "ue_id" in columns:
        target_mask = columns["ue_id"].astype(np.int64) == int(target_ue_id)
        n_target = int(target_mask.sum())
        out["n_target_ue_records"] = n_target
        if n_target > 0:
            out["coverage_target_ue"] = float(np.mean(perturbed[target_mask]))

    return out


def _summarize(values: list[float]) -> dict[str, float]:
    """Min / mean / max for a non-empty list (returns NaN-equivalent if empty)."""
    if not values:
        return {"min": float("nan"), "mean": float("nan"), "max": float("nan"), "n": 0}
    return {
        "min": min(values),
        "mean": sum(values) / len(values),
        "max": max(values),
        "n": len(values),
    }


def diagnose(manifest_path: Path) -> int:
    """Walk the manifest, compute three coverage views, print a report.

    Returns 0 if the ``coverage_attacked`` fingerprint clears gate (c)'s
    0.90 floor (i.e., the selective-attacker hypothesis fully explains
    the failure and a gate-level fix would suffice); 1 otherwise.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent

    shards = _select_shards(manifest, tier="A", attack="ri_inflate", strength_value=3)
    if not shards:
        print(
            "[diagnose_gate_c] no Tier-A ri_inflate.strength=3 shards in manifest", file=sys.stderr
        )
        return 2

    # Per-bucket aggregates, plus a flat list of (entry, breakdown) for
    # the lowest-coverage section at the end.
    per_bucket: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"coverage_all": [], "coverage_attacked": [], "coverage_target_ue": []}
    )
    per_bucket_channels: dict[str, set[str]] = defaultdict(set)
    per_shard: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    schema_warnings: list[str] = []

    for entry in shards:
        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = manifest_dir / shard_path.name
        if not shard_path.is_file():
            schema_warnings.append(f"missing shard file: {entry['scenario_id']}")
            continue
        try:
            columns = _load_shard_columns(shard_path)
        except Exception as exc:
            schema_warnings.append(f"unreadable shard {entry['scenario_id']}: {exc}")
            continue
        if "ri_honest" not in columns or "ri_attacked" not in columns:
            schema_warnings.append(f"missing ri_* columns: {entry['scenario_id']}")
            continue

        tup = entry.get("scenario_tuple", {})
        target_ue = tup.get("selective_target_ue_id")
        bucket = _bucket(entry)
        breakdown = _coverage_breakdown(columns, target_ue)

        per_bucket[bucket]["coverage_all"].append(breakdown["coverage_all"])
        if breakdown["coverage_attacked"] is not None:
            per_bucket[bucket]["coverage_attacked"].append(breakdown["coverage_attacked"])
        if breakdown["coverage_target_ue"] is not None:
            per_bucket[bucket]["coverage_target_ue"].append(breakdown["coverage_target_ue"])
        per_bucket_channels[bucket].add(str(tup.get("channel", "?")))
        per_shard.append((entry, breakdown, bucket))

    # ---- top-level summary ----
    bucket_order = ["single_ue", "lockstep", "selective"]
    print(f"\n[diagnose_gate_c] manifest: {manifest_path}")
    print(f"[diagnose_gate_c] Tier-A ri_inflate.strength=3 shards: {len(per_shard)} loaded")
    if schema_warnings:
        print(f"[diagnose_gate_c] schema warnings: {len(schema_warnings)}")
        for line in schema_warnings[:5]:
            print(f"  - {line}")

    header = (
        f"\n{'bucket':<12}  {'n':>4}  {'channels':<32}  "
        f"{'coverage_all (gate c today)':<32}  "
        f"{'coverage_attacked (proposed)':<32}  "
        f"{'coverage_target_ue':<24}"
    )
    print(header)
    print("-" * len(header))

    overall_attacked: list[float] = []
    for bucket in bucket_order:
        if bucket not in per_bucket:
            continue
        agg = per_bucket[bucket]
        chans = ",".join(sorted(per_bucket_channels[bucket])) or "(none)"
        s_all = _summarize(agg["coverage_all"])
        s_att = _summarize(agg["coverage_attacked"])
        s_tgt = _summarize(agg["coverage_target_ue"])
        overall_attacked.extend(agg["coverage_attacked"] or agg["coverage_all"])
        print(
            f"{bucket:<12}  {s_all['n']:>4}  {chans:<32}  "
            f"min={s_all['min']:.3f} mean={s_all['mean']:.3f}      "
            f"min={s_att['min']:.3f} mean={s_att['mean']:.3f}      "
            f"min={s_tgt['min']:.3f} mean={s_tgt['mean']:.3f}"
        )

    # ---- gate (c) decision under each formula ----
    flat_all: list[float] = [v for agg in per_bucket.values() for v in agg["coverage_all"]]
    s_all = _summarize(flat_all)
    s_attacked_overall = _summarize(overall_attacked)
    target = 0.90
    print("\n[diagnose_gate_c] gate (c) decision under each formula:")
    print(
        f"  coverage_all (today):       min={s_all['min']:.3f} mean={s_all['mean']:.3f}  "
        f"-> {'PASS' if s_all['min'] >= target else 'FAIL'} (target min >= {target})"
    )
    print(
        f"  coverage_attacked (fixed):  min={s_attacked_overall['min']:.3f} "
        f"mean={s_attacked_overall['mean']:.3f}  "
        f"-> {'PASS' if s_attacked_overall['min'] >= target else 'FAIL'} "
        f"(target min >= {target})"
    )

    # ---- offenders: shards whose coverage_all drags the gate down ----
    offenders = sorted(per_shard, key=lambda row: row[1]["coverage_all"])[:8]
    if offenders:
        print("\n[diagnose_gate_c] 8 lowest coverage_all shards:")
        for entry, brk, bucket in offenders:
            tup = entry.get("scenario_tuple", {})
            # Pre-format the optional-coverage strings so the print
            # below works on Python 3.11 (PEP 701 quote reuse is 3.12+).
            cov_att = (
                "n/a" if brk["coverage_attacked"] is None else f"{brk['coverage_attacked']:.3f}"
            )
            cov_tgt = (
                "n/a" if brk["coverage_target_ue"] is None else f"{brk['coverage_target_ue']:.3f}"
            )
            channel = tup.get("channel", "?")
            allocator = tup.get("allocator")
            print(
                f"  bucket={bucket:<10} channel={channel!s:<28} "
                f"num_ues={int(tup.get('num_ues', 1))} "
                f"sel_ue={tup.get('selective_target_ue_id')} "
                f"alloc={allocator!s:<12} "
                f"seed={tup.get('seed')} "
                f"=> coverage_all={brk['coverage_all']:.3f}, "
                f"coverage_attacked={cov_att}, "
                f"coverage_target_ue={cov_tgt}"
            )

    # ---- verdict ----
    print()
    if (
        s_all["min"] < target
        and s_attacked_overall["n"] > 0
        and s_attacked_overall["min"] >= target
    ):
        print(
            "[diagnose_gate_c] HYPOTHESIS CONFIRMED: gate (c) fails under the "
            "current 'mean over all records' formula but the same shards CLEAR "
            "the 0.90 floor when coverage is restricted to attacked records. "
            "The right fix is at the gate, not the data: have gate_c_ri_tampering "
            "mask by ``is_attacked`` before computing the mean (the multi-UE "
            "runner stamps that column to True only on records the real "
            "operator touched, so single-UE and lockstep shards keep their "
            "current value)."
        )
        return 0
    if s_all["min"] >= target:
        print("[diagnose_gate_c] gate (c) already passes under both formulas; nothing to do.")
        return 0
    print(
        "[diagnose_gate_c] HYPOTHESIS NOT FULLY CONFIRMED: even the "
        "attacked-record formula leaves at least one shard below the 0.90 floor. "
        "Inspect the 'lowest coverage_all shards' block above and check whether "
        "the offending shard's targeted UE genuinely failed to perturb ri "
        "(physical regression) vs. a bookkeeping issue (e.g. is_attacked never "
        "stamped, ri_max clamp, or wrong selective_target_ue_id)."
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "manifest_path",
        type=Path,
        help="Path to manifest.json (e.g. dataset/wheatley_csi/manifests/v1/manifest.json).",
    )
    args = parser.parse_args(argv)
    if not args.manifest_path.is_file():
        print(f"[diagnose_gate_c] manifest not found: {args.manifest_path}", file=sys.stderr)
        return 2
    return diagnose(args.manifest_path)


if __name__ == "__main__":
    sys.exit(main())
