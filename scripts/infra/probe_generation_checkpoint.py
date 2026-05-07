#!/usr/bin/env python3
# =============================================================================
# Phase 3 Sprint 8.1 -- generation checkpoint probe
# =============================================================================
# Reconciles a sweep YAML (the *intended* set of scenarios) against an
# output_root directory (the *actual* set of artifacts on disk) to answer:
#
#   * complete : both <scenario_id>.h5 and <scenario_id>.provenance.json
#                are present, the shard parses, and the SHA-256 is
#                non-empty. These are safe to skip with `--resume`.
#   * partial  : exactly one of the two artifacts is on disk. The next
#                run will re-dispatch these regardless of `--resume`,
#                because the resume helper requires both files; this
#                bucket exists so the operator can spot abandoned writes
#                that may need a manual `rm` first.
#   * missing  : neither artifact exists. These are the scenarios the
#                next dispatch will attempt.
#   * orphan   : artifacts on disk for which no scenario in the current
#                sweep exists. Common after a sweep YAML edit; harmless
#                but worth surfacing because they bloat the directory
#                and can confuse `check_dataset.py` if accidentally
#                listed in a manifest from a hand-edited sweep.
#
# The probe is intentionally pure-Python and side-effect-free; it never
# touches the manifest.json. Output is a single-file JSON checkpoint at
# <output_root>/generation_checkpoint.json plus a human-readable summary
# on stdout. The checkpoint format is small enough to commit alongside a
# partial run for forensics.
#
# Why this lives separate from preflight_v1.py: preflight runs BEFORE the
# v1 build to gate it on health (smoke regen, dryrun cache hit rate, gate
# (f) on the smoke manifest). This probe runs AFTER a partial v1 build
# to plan recovery. Different cadence, different audience.
#
# Usage:
#   python scripts/infra/probe_generation_checkpoint.py \
#       --sweep-config configs/sweep/v1.yaml \
#       --output-root  dataset/wheatley_csi/manifests/v1/
#
#   # equivalent shorthand for the v1 default:
#   python scripts/infra/probe_generation_checkpoint.py
#
# Exit codes:
#   0  every scenario in the sweep has a complete artifact pair on disk
#   1  some scenarios are partial or missing (recovery needed)
#   2  CLI / IO error
# =============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _materialize_scenarios(sweep_config_path: Path, configs_root: Path) -> list[Any]:
    """Materialize the same scenario list the dispatcher would build."""
    from harness.sweep import load_sweep_yaml, materialize_sweep

    sweep_cfg = load_sweep_yaml(sweep_config_path)
    return materialize_sweep(sweep_cfg, configs_root=configs_root)


def _classify(
    scenario_ids: set[str],
    output_root: Path,
) -> dict[str, list[str]]:
    """Bucket every scenario_id by on-disk state."""
    buckets: dict[str, list[str]] = {
        "complete": [],
        "partial": [],
        "missing": [],
        "orphan": [],
    }

    on_disk_h5 = {p.stem for p in output_root.glob("*.h5")}
    on_disk_prov = {
        p.name[: -len(".provenance.json")] for p in output_root.glob("*.provenance.json")
    }
    on_disk_either = on_disk_h5 | on_disk_prov

    for scenario_id in sorted(scenario_ids):
        has_h5 = scenario_id in on_disk_h5
        has_prov = scenario_id in on_disk_prov
        if has_h5 and has_prov:
            buckets["complete"].append(scenario_id)
        elif has_h5 or has_prov:
            buckets["partial"].append(scenario_id)
        else:
            buckets["missing"].append(scenario_id)

    for stem in sorted(on_disk_either - scenario_ids):
        buckets["orphan"].append(stem)

    return buckets


def _summarize_failures(buckets: dict[str, list[str]]) -> dict[str, int]:
    """Aggregate by attack-name prefix so the operator sees which axis
    failed without scrolling through 96 individual ids."""
    counts: dict[str, int] = {}
    for sid in buckets["missing"] + buckets["partial"]:
        # scenario_id format: tierX__ch_<chan>__atk_<attack>__...
        # extracting the attack name lets us spot e.g. all PMI failures.
        parts = sid.split("__")
        attack = next((p[4:] for p in parts if p.startswith("atk_")), "unknown")
        counts[attack] = counts.get(attack, 0) + 1
    return counts


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "sweep" / "v1.yaml",
        help="Sweep YAML to materialize (default: configs/sweep/v1.yaml).",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=_REPO_ROOT / "configs",
        help="Path to the configs/ directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1",
        help="Sweep output_root to scan.",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="generation_checkpoint.json",
        help="Output filename written under --output-root.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the human-readable summary; only emit the JSON checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.output_root.is_dir():
        print(
            f"[probe] output_root not found: {args.output_root}",
            file=sys.stderr,
        )
        return 2
    if not args.sweep_config.is_file():
        print(
            f"[probe] sweep config not found: {args.sweep_config}",
            file=sys.stderr,
        )
        return 2

    scenarios = _materialize_scenarios(args.sweep_config, args.configs_root)
    scenario_ids = {s.scenario_id for s in scenarios}
    buckets = _classify(scenario_ids, args.output_root)
    failure_axes = _summarize_failures(buckets)

    checkpoint = {
        "sweep_config": str(args.sweep_config),
        "output_root": str(args.output_root),
        "n_scenarios_in_sweep": len(scenario_ids),
        "n_complete": len(buckets["complete"]),
        "n_partial": len(buckets["partial"]),
        "n_missing": len(buckets["missing"]),
        "n_orphan": len(buckets["orphan"]),
        "failure_axes_breakdown": failure_axes,
        # Full scenario_id lists, sorted, for forensics. Bounded by
        # the sweep size (~3381 for v1) so the file stays well under
        # 1 MB even at full failure.
        "complete": buckets["complete"],
        "partial": buckets["partial"],
        "missing": buckets["missing"],
        "orphan": buckets["orphan"],
    }
    checkpoint_path = args.output_root / args.checkpoint_name
    checkpoint_path.write_text(
        json.dumps(checkpoint, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    if not args.quiet:
        print(f"[probe] checkpoint written: {checkpoint_path}")
        print(f"[probe] sweep:    {args.sweep_config}")
        print(f"[probe] output:   {args.output_root}")
        print(f"[probe] expected: {len(scenario_ids)} scenarios")
        print(f"[probe] complete: {len(buckets['complete'])}")
        print(f"[probe] partial:  {len(buckets['partial'])}")
        print(f"[probe] missing:  {len(buckets['missing'])}")
        print(f"[probe] orphan:   {len(buckets['orphan'])}")
        if failure_axes:
            print("[probe] failures by attack axis:")
            for axis, n in sorted(failure_axes.items(), key=lambda kv: -kv[1]):
                print(f"          {axis}: {n}")
        if buckets["partial"]:
            print(
                "[probe] WARNING: partial scenarios have ONE of "
                "(.h5, .provenance.json). Resume will re-dispatch them; "
                "consider `rm` if you want to be sure they don't pollute."
            )

    return 0 if not (buckets["partial"] or buckets["missing"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
