#!/usr/bin/env python3
"""Phase 3 Sprint 6 -- batch SRK CIR translator CLI.

Thin wrapper around :func:`channel.cir_translator.batch_translate_manifest`
that reads a Wheatley-CSI sweep manifest, filters to the SRK-eligible
Tier-B subset, and writes one SRK CIR pack per
``(channel, seed, mobility, n_slots)`` partition under the chosen
output root.

Sprint 6 motivation -- the runner currently uses
:class:`StochasticSinrSource` for honest pulls; Sprint 9 will swap in
:class:`SionnaRTSinrSource` and persist per-scenario CIR companions.
This script is the bridge: once Sprint 9 produces those companions it
becomes the production path for staging SRK input. Sprint 6 lands it
now with the synthetic-CIR provider so the format-conversion side of
the pipeline can be exercised end-to-end (and so
``scripts/06_eval_resilient_la.py`` has something concrete to call
when it gains its SRK eval branch).

Design choices baked in (per the Sprint 6 design Q&A):

  * Translator input is numpy-pure ``(a, tau)`` -- the Sionna RT
    extraction is the runtime caller's responsibility, plumbed by
    :func:`channel.cir_translator.paths_to_cir_arrays`. This script
    therefore does not import Sionna RT.
  * Wall-clock budget for the full Tier-B (1305 scenarios) is 4 min
    on the reference 8-core workstation; the per-partition dispatch +
    process-local deserialization cache is what makes that achievable
    (one deserialization per partition, ~15 partitions cover all 1305
    scenarios in production).

Outputs
-------

* ``<output-root>/<channel>__<mobility>__seed<n>/{config.json,
  cirs.bin, meta.json}`` -- one pack per partition.
* ``<output-root>/translation_summary.json`` -- batch-level summary
  consumed by ``scripts/06_eval_resilient_la.py`` and by Sprint 7's
  manifest acceptance gates.
* stdout: a tagged one-liner ``[translate_cir_batch]`` for log
  scraping plus a multi-line breakdown.

Examples
--------

Translate the v1 manifest's Tier-B subset using all cores::

    python scripts/infra/translate_cir_batch.py \\
        --manifest dataset/wheatley_csi/manifests/v1/manifest.json \\
        --output-root dataset/srk_cirs/v1 \\
        --sampling-rate-hz 30.72e6 \\
        --num-taps 32

Translate a smoke subset on a single core for deterministic timing
(useful for the Sprint 6 wall-clock projection check)::

    python scripts/infra/translate_cir_batch.py \\
        --manifest dataset/wheatley_csi/manifests/smoke/manifest.json \\
        --output-root /tmp/srk_smoke \\
        --sampling-rate-hz 30.72e6 \\
        --num-taps 32 \\
        --n-jobs 1

References
----------
* DEVELOPMENT.md Phase 3 Sprint 6
* docs/srk_notes.md Sec. 3 (256-tap ceiling), Sec. 6 (round-trip)
* configs/sweep/v1.yaml (Tier-B online_eligible filter)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from channel.cir_translator import (
    SRK_TAP_CEILING,
    batch_translate_manifest,
    cir_translator_clear_cache,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Translate the SRK-eligible Tier-B subset of a Wheatley-CSI "
            "sweep manifest into SRK CIR packs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to <sweep>/manifest.json from scripts/01_generate_wheatley_csi.py.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory under which per-partition pack directories are created.",
    )
    parser.add_argument(
        "--sampling-rate-hz",
        type=float,
        required=True,
        help=(
            "Sample rate of the SRK CUDA channel emulator in Hz. "
            "Determines the tap grid: tap k -> delay k / sampling_rate_hz."
        ),
    )
    parser.add_argument(
        "--num-taps",
        type=int,
        default=32,
        help=(
            f"SRK tap count per CIR. Must be in [1, {SRK_TAP_CEILING}]; "
            "values above the ceiling raise CIRTruncationError. "
            "Default: 32."
        ),
    )
    parser.add_argument(
        "--sigma-scaling",
        type=float,
        default=0.0,
        help=(
            "Opaque SRK loader hint forwarded to config.json verbatim. "
            "Default 0.0 matches the SRK pass-through reference. "
            "Empirically this appears to be an AWGN noise-injection "
            "scaling parameter (zero = disabled) rather than a channel-"
            "gain scaling; the translator does not depend on the "
            "semantics."
        ),
    )
    parser.add_argument(
        "--sigma-max",
        type=float,
        default=0.0,
        help=("Sibling of --sigma-scaling. Default 0.0 matches the SRK pass-through reference."),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help=(
            "joblib n_jobs. -1 (default) uses all cores; pin to 1 for "
            "deterministic timing in CI (matches the Sprint 6 wall-clock "
            "extrapolation pattern)."
        ),
    )
    parser.add_argument(
        "--no-online-eligible-filter",
        action="store_true",
        help=(
            "Disable the online_eligible / Tier-B filter. Diagnostic "
            "use only -- the translator is designed for the SRK-eligible "
            "subset and translating offline-only scenarios wastes work."
        ),
    )
    return parser.parse_args(argv)


def _format_summary(summary: dict[str, Any], wall_clock_seconds: float) -> str:
    """Build the multi-line breakdown printed to stdout."""
    n_scenarios = int(summary["n_scenarios"])
    n_partitions = int(summary["n_partitions"])
    if n_scenarios == 0:
        per_scenario_ms = 0.0
        amortization_factor = 0.0
    else:
        per_scenario_ms = 1000.0 * wall_clock_seconds / n_scenarios
        amortization_factor = float(n_scenarios) / float(n_partitions) if n_partitions > 0 else 0.0

    truncated_total = sum(int(p.get("truncated_paths", 0)) for p in summary["partitions"])
    max_tap_observed = max(
        (int(p.get("max_observed_tap_index", 0)) for p in summary["partitions"]),
        default=0,
    )
    rate = summary["deserialization_hit_rate"]
    rate_str = "NaN" if rate != rate else f"{float(rate):.3f}"  # NaN check

    return (
        f"[translate_cir_batch] manifest={summary['manifest_path']} "
        f"scenarios={n_scenarios} partitions={n_partitions} "
        f"wall_clock={wall_clock_seconds:.2f}s "
        f"per_scenario={per_scenario_ms:.2f}ms\n"
        f"  output_root: {summary['output_root']}\n"
        f"  amortization_factor: {amortization_factor:.2f} scenarios/partition\n"
        f"  deserialization_call_count: {summary['deserialization_call_count']}\n"
        f"  deserialization_hit_count:  {summary['deserialization_hit_count']}\n"
        f"  deserialization_hit_rate:   {rate_str}\n"
        f"  truncated_paths_total:      {truncated_total}\n"
        f"  max_observed_tap_index:     {max_tap_observed}"
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.manifest.is_file():
        print(
            f"[translate_cir_batch] manifest not found: {args.manifest}",
            file=sys.stderr,
        )
        return 2
    if args.num_taps < 1 or args.num_taps > SRK_TAP_CEILING:
        print(
            f"[translate_cir_batch] --num-taps must be in "
            f"[1, {SRK_TAP_CEILING}], got {args.num_taps}",
            file=sys.stderr,
        )
        return 2
    if args.sampling_rate_hz <= 0.0:
        print(
            f"[translate_cir_batch] --sampling-rate-hz must be > 0, got {args.sampling_rate_hz}",
            file=sys.stderr,
        )
        return 2

    args.output_root.mkdir(parents=True, exist_ok=True)

    cir_translator_clear_cache()
    t0 = time.perf_counter()
    summary = batch_translate_manifest(
        args.manifest,
        output_root=args.output_root,
        sampling_rate=args.sampling_rate_hz,
        num_taps=args.num_taps,
        sigma_scaling=args.sigma_scaling,
        sigma_max=args.sigma_max,
        n_jobs=args.n_jobs,
        only_online_eligible=not args.no_online_eligible_filter,
    )
    wall_clock = time.perf_counter() - t0

    # Persist the summary next to the packs so Sprint 7's manifest
    # acceptance gates and ``scripts/06_eval_resilient_la.py`` can
    # consume it without re-walking the output tree.
    summary_with_meta = {
        **summary,
        "wall_clock_seconds": float(wall_clock),
        "args": {
            "manifest": str(args.manifest),
            "output_root": str(args.output_root),
            "sampling_rate_hz": float(args.sampling_rate_hz),
            "num_taps": int(args.num_taps),
            "sigma_scaling": float(args.sigma_scaling),
            "sigma_max": float(args.sigma_max),
            "n_jobs": int(args.n_jobs),
            "only_online_eligible": bool(not args.no_online_eligible_filter),
        },
        "host_cpu_count": int(os.cpu_count() or 0),
    }
    summary_path = args.output_root / "translation_summary.json"
    summary_path.write_text(
        json.dumps(summary_with_meta, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    print(_format_summary(summary, wall_clock))
    print(f"[translate_cir_batch] summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
