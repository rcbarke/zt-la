#!/usr/bin/env python3
"""Phase 3 Sprint 5.5 -- Tier-A wall-clock extrapolation.

Reads the dry-run manifest produced by
``scripts/01_generate_wheatley_csi.py +sweep=dryrun_tier_a`` and
projects the full Tier-A grid wall-clock onto the per-scenario means
measured by the dry-run.

Per the Sprint 5.5 spec amended by the user request, this script
**does not gate** the v1 overnight commit. It emits two informational
signals (13 h yellow / 16 h red) so the operator can decide whether
to land the OLLA fix or revise ``seeds_tier_a`` / Tier-A ``mobility``
axes in ``configs/sweep/v1.yaml`` before the overnight kicks off.
The DEVELOPMENT.md text frames this as the gate that converts Sprint
5 smoke confidence ("the runner is correct") into v1-overnight
confidence ("the runner is correct AND finishes inside the budget");
since ``docs/reproducing_results.md`` Sec. 3.1's 9-13 h envelope is
itself a best-guess rather than a measured number, gating on a
projection from a projection would be circular. The signals below
are advisory.

Outputs (next to the dry-run manifest)
--------------------------------------

* ``extrapolation.json`` -- machine-readable projection record::

      {
        "dryrun_manifest": <str>,
        "n_dryrun_scenarios": <int>,
        "tier_a_total_scenarios": 1872,
        "joblib_n_workers": <int>,
        "per_baseline_mean_seconds": {"olla": <float>, "salad": <float>},
        "per_channel_mean_seconds": {"cdl_a": <float>, "tdl_c": <float>},
        "projected_serial_hours": <float>,
        "projected_parallel_hours": <float>,
        "signal": "green" | "yellow" | "red",
        "signal_thresholds_hours": {"green_max": 13.0, "yellow_max": 16.0}
      }

* stdout: a one-line summary tagged with ``[extrapolate_tier_a]``
  for log scraping plus a multi-line breakdown the operator can read
  before kicking off the overnight.

Tier-A scenario count (1,872) is taken verbatim from the post-smoke
``configs/sweep/v1.yaml`` annotation: ``Tier-A ~1,872 + Tier-B
~1,305``. The script also re-derives this from the v1 sweep YAML on
demand (``--v1-sweep-yaml``) so a future grid expansion does not
silently invalidate the projection.

References
----------
* DEVELOPMENT.md Phase 3 Sprint 5.5 (post-smoke revision)
* configs/sweep/v1.yaml (the projected-over grid)
* docs/reproducing_results.md Sec. 3.1 (9-13 h envelope)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

# Tier-A scenario count baked into the post-smoke v1.yaml annotation.
# A v1 grid expansion (e.g. adding a third mobility profile) would
# invalidate this number; the optional ``--v1-sweep-yaml`` argument
# re-derives it from the YAML on demand for that case.
_DEFAULT_TIER_A_TOTAL = 1872

# Informational thresholds. Per Sprint 5.5 user direction, these are
# advisory only; the script does not exit non-zero based on them.
_GREEN_MAX_HOURS = 13.0
_YELLOW_MAX_HOURS = 16.0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project full Tier-A wall-clock from a dry-run manifest and "
            "emit a 13 h / 16 h signal for the v1 overnight commit."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser.add_argument(
        "--dryrun-manifest",
        type=Path,
        default=repo_root
        / "dataset"
        / "wheatley_csi"
        / "manifests"
        / "dryrun_tier_a"
        / "manifest.json",
        help=(
            "Path to dryrun_tier_a/manifest.json. Default: "
            "<repo>/dataset/wheatley_csi/manifests/dryrun_tier_a/manifest.json"
        ),
    )
    parser.add_argument(
        "--tier-a-total-scenarios",
        type=int,
        default=_DEFAULT_TIER_A_TOTAL,
        help=(
            f"Override the projected Tier-A scenario count. "
            f"Default: {_DEFAULT_TIER_A_TOTAL} (post-smoke v1.yaml)."
        ),
    )
    parser.add_argument(
        "--v1-sweep-yaml",
        type=Path,
        default=None,
        help=(
            "Re-derive the Tier-A scenario count from a v1.yaml "
            "(overrides --tier-a-total-scenarios). Useful when the "
            "grid is expanded and the baked-in 1,872 is stale."
        ),
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help=(
            "Joblib worker count for the projected parallel wall-clock. "
            "Default: os.cpu_count() (matches joblib n_jobs=-1)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Override the extrapolation.json output path. Default: "
            "<dryrun-manifest-dir>/extrapolation.json"
        ),
    )
    return parser.parse_args(argv)


def _derive_tier_a_count_from_v1(yaml_path: Path) -> int:
    """Re-materialize v1.yaml and count Tier-A scenarios."""
    # Local imports keep the script importable without yaml when only
    # the default scenario count is needed.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
    from harness.sweep import load_sweep_yaml, materialize_sweep

    cfg = load_sweep_yaml(yaml_path)
    configs_root = yaml_path.parent.parent
    scenarios = materialize_sweep(cfg, configs_root=configs_root)
    return sum(1 for s in scenarios if s.tier == "A")


def _classify_signal(parallel_hours: float) -> str:
    """Map projected parallel hours to a green / yellow / red signal.

    Thresholds mirror ``docs/reproducing_results.md`` Sec. 3.1's
    9-13 h envelope (``green_max=13``) and the Sprint 5.5 spec's
    ``> 16 h`` revisit threshold (``yellow_max=16``). Per the Sprint
    5.5 user direction these are advisory; the script does not exit
    non-zero based on the classification.
    """
    if parallel_hours <= _GREEN_MAX_HOURS:
        return "green"
    if parallel_hours <= _YELLOW_MAX_HOURS:
        return "yellow"
    return "red"


def _project(
    summaries: list[dict[str, Any]],
    *,
    tier_a_total: int,
    n_workers: int,
) -> dict[str, Any]:
    """Build the projection record from per-scenario summary rows."""
    successes = [s for s in summaries if s.get("error") is None]
    if not successes:
        raise RuntimeError(
            "extrapolate_tier_a: no successful dry-run scenarios in manifest; cannot project."
        )

    per_baseline: dict[str, list[float]] = {}
    per_channel: dict[str, list[float]] = {}
    all_times: list[float] = []
    for s in successes:
        wc = float(s.get("wall_clock_seconds", 0.0))
        all_times.append(wc)
        sid = str(s.get("scenario_id", ""))
        # scenario_id encodes the channel + baseline; we parse them
        # back rather than expanding the manifest schema. Format is
        # ``A__<channel>__<attack>__<sval>__<baseline>__<traffic>__
        # <mobility>__seed<seed>`` per src/harness/sweep.py
        # :func:`scenario_id`.
        parts = sid.split("__")
        if len(parts) >= 5:
            ch_name = parts[1]
            bl_name = parts[4]
            per_baseline.setdefault(bl_name, []).append(wc)
            per_channel.setdefault(ch_name, []).append(wc)

    mean_overall = statistics.mean(all_times)
    per_baseline_mean = {k: float(statistics.mean(v)) for k, v in sorted(per_baseline.items())}
    per_channel_mean = {k: float(statistics.mean(v)) for k, v in sorted(per_channel.items())}

    # Serial projection: per-scenario mean times the full Tier-A
    # scenario count. This is the upper bound on wall-clock if
    # joblib's parallelism degenerates (e.g. n_jobs=1).
    projected_serial_seconds = float(mean_overall) * float(tier_a_total)
    # Parallel projection: divide by the joblib worker count. This
    # treats every worker as wall-clock-equivalent which is optimistic
    # under heterogeneous cost (the real overnight will have some
    # tail-imbalance). 0.85 is the empirical efficiency the smoke run
    # observed (30.6 s serial measured / (30.6/8)*1.0 idealized
    # parallel ~= 0.85 efficiency under loky's batching). We apply it
    # as a conservative multiplier so the signal is biased toward
    # caution rather than optimism.
    parallel_efficiency = 0.85
    n_eff_workers = max(1.0, float(n_workers) * parallel_efficiency)
    projected_parallel_seconds = projected_serial_seconds / n_eff_workers

    projected_serial_hours = projected_serial_seconds / 3600.0
    projected_parallel_hours = projected_parallel_seconds / 3600.0

    return {
        "n_dryrun_scenarios": len(successes),
        "tier_a_total_scenarios": int(tier_a_total),
        "joblib_n_workers": int(n_workers),
        "joblib_parallel_efficiency": float(parallel_efficiency),
        "per_scenario_mean_seconds": float(mean_overall),
        "per_scenario_min_seconds": float(min(all_times)),
        "per_scenario_max_seconds": float(max(all_times)),
        "per_baseline_mean_seconds": per_baseline_mean,
        "per_channel_mean_seconds": per_channel_mean,
        "projected_serial_hours": float(projected_serial_hours),
        "projected_parallel_hours": float(projected_parallel_hours),
        "signal": _classify_signal(projected_parallel_hours),
        "signal_thresholds_hours": {
            "green_max": _GREEN_MAX_HOURS,
            "yellow_max": _YELLOW_MAX_HOURS,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.dryrun_manifest.is_file():
        print(
            f"[extrapolate_tier_a] dry-run manifest not found at "
            f"{args.dryrun_manifest}. Run the dry-run sweep first: "
            f"python scripts/01_generate_wheatley_csi.py +sweep=dryrun_tier_a",
            file=sys.stderr,
            flush=True,
        )
        return 1

    manifest = json.loads(args.dryrun_manifest.read_text(encoding="utf-8"))
    summaries = list(manifest.get("scenarios", []))

    if args.v1_sweep_yaml is not None:
        tier_a_total = _derive_tier_a_count_from_v1(args.v1_sweep_yaml)
    else:
        tier_a_total = int(args.tier_a_total_scenarios)

    n_workers = int(args.n_workers if args.n_workers is not None else (os.cpu_count() or 1))

    projection = _project(
        summaries,
        tier_a_total=tier_a_total,
        n_workers=n_workers,
    )
    projection["dryrun_manifest"] = str(args.dryrun_manifest)

    output_path = (
        args.output
        if args.output is not None
        else args.dryrun_manifest.parent / "extrapolation.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(projection, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    # Operator-readable summary on stdout.
    signal = projection["signal"]
    parallel_hours = projection["projected_parallel_hours"]
    serial_hours = projection["projected_serial_hours"]
    print(
        f"[extrapolate_tier_a] signal={signal} "
        f"parallel={parallel_hours:.2f}h "
        f"serial={serial_hours:.2f}h "
        f"(workers={n_workers}, efficiency={projection['joblib_parallel_efficiency']:.2f})",
        flush=True,
    )
    print(
        f"[extrapolate_tier_a] per-scenario mean="
        f"{projection['per_scenario_mean_seconds']:.2f}s, "
        f"min={projection['per_scenario_min_seconds']:.2f}s, "
        f"max={projection['per_scenario_max_seconds']:.2f}s",
        flush=True,
    )
    print(
        f"[extrapolate_tier_a] per-baseline means: {projection['per_baseline_mean_seconds']}",
        flush=True,
    )
    print(
        f"[extrapolate_tier_a] per-channel means: {projection['per_channel_mean_seconds']}",
        flush=True,
    )
    print(
        f"[extrapolate_tier_a] thresholds: green<={_GREEN_MAX_HOURS:.1f}h, "
        f"yellow<={_YELLOW_MAX_HOURS:.1f}h, red>{_YELLOW_MAX_HOURS:.1f}h "
        f"(advisory only -- script does not gate the v1 overnight commit)",
        flush=True,
    )
    print(f"[extrapolate_tier_a] wrote {output_path}", flush=True)

    # Always exit 0 -- the signal is informational, not blocking.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
