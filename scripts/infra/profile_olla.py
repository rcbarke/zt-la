#!/usr/bin/env python3
"""Phase 3 Sprint 5.5 -- cProfile harness for OLLA select_mcs.

Localizes the 4x OLLA-vs-SALAD per-scenario wall-clock gap surfaced
in the Sprint 5 smoke. Runs a single TDL-C + null + OLLA scenario
under cProfile for ``n_slots`` slots (default 200, matching the v1
sweep), aggregates the resulting stats, and writes two artifacts:

* ``<output_dir>/olla_profile.pstats`` -- raw cProfile output (binary,
  ``pstats.Stats``-compatible). Inspect interactively with
  ``python -m pstats olla_profile.pstats``.

* ``<output_dir>/olla_profile_summary.json`` -- parsed summary with
  per-frame ``tottime`` / ``cumtime`` / ``ncalls`` for every Python
  frame whose source file lives under ``src/`` (the trees we
  control). Each entry also carries a ``pct_of_total`` field
  expressing the frame's tottime as a fraction of the whole profile.

The Sprint 5.5 acceptance gate
(``tests/integration/test_tier_a_dryrun.py::
test_olla_profile_no_per_slot_hot_spot``) reads the JSON and asserts
no ``src/``-rooted frame exceeds ``5%`` of total tottime. Per the
DEVELOPMENT.md text: "the most likely offender per
``src/link_adaptation/olla.py`` inspection is per-slot
re-instantiation of the SINR-eff lookup table; cache it at
``__init__`` if confirmed". Inspection of the OLLALinkAdapter shows
``_phy_abstraction`` IS already cached at ``__init__`` (line ~109);
the gate's job is to surface any *other* per-slot allocation hot
spot in our Python code that the smoke timing implicated. Sionna /
torch C++ kernels legitimately dominate cumulative time but do not
count as Python-level allocation hot spots; the JSON intentionally
filters those out by pinning ``src/``-rooted frames only.

Why a separate script
---------------------
The Sprint 5.5 dry-run runner
(``scripts/01_generate_wheatley_csi.py +sweep=dryrun_tier_a``)
exercises eight scenarios under joblib's loky pool. Wrapping the
full dispatch in cProfile would intermix workers' counts with the
parent process's, and joblib's IPC layer would dominate the profile.
This script instead drives a *single* scenario in-process so the
cProfile output is a clean attribution of OLLA's per-slot work.

Usage
-----

    python scripts/infra/profile_olla.py \
        --output-dir dataset/wheatley_csi/manifests/dryrun_tier_a/ \
        --n-slots 200

The ``--output-dir`` argument matches the dry-run sweep's
``output_root`` so the profile artifact lands next to the dry-run
manifest. Both files are read by the Sprint 5.5 integration test.

References
----------
* DEVELOPMENT.md Phase 3 Sprint 5.5 (post-smoke revision)
* src/link_adaptation/olla.py -- the OLLALinkAdapter under test
* tests/integration/test_tier_a_dryrun.py -- the consumer of the JSON
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path
from typing import Any

# -- src/ on path so the script runs without ``pip install -e .`` -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "cProfile a single TDL-C + null + OLLA scenario and emit a "
            "per-frame summary the Sprint 5.5 dry-run test gates against."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "dryrun_tier_a",
        help=(
            "Directory to write olla_profile.pstats + "
            "olla_profile_summary.json. Default: "
            "<repo>/dataset/wheatley_csi/manifests/dryrun_tier_a/"
        ),
    )
    parser.add_argument(
        "--n-slots",
        type=int,
        default=200,
        help="Slot count for the profiled scenario (default: 200, matches v1).",
    )
    parser.add_argument(
        "--mean-snr-db",
        type=float,
        default=12.0,
        help="Mean SINR (dB) for the StochasticSinrSource (default: 12.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Run seed (default: 0, matches the dry-run sweep).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=40,
        help=(
            "Maximum number of src/-rooted frames to record in the "
            "JSON summary (default: 40). Frames are sorted by tottime "
            "descending; the gate only reads the top-1 entry's "
            "pct_of_total, but additional frames are recorded for "
            "post-mortem inspection."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Profiled inner -- one TDL-C + null + OLLA scenario
# ---------------------------------------------------------------------------


def _run_one_scenario(*, n_slots: int, mean_snr_db: float, seed: int) -> int:
    """Drive a single offline scenario through the harness.

    The configuration mirrors the dry-run sweep's TDL-C + null + OLLA
    cell and matches the Sprint 5 smoke's per-scenario shape so the
    cProfile output is directly attributable to the same code path
    the smoke surfaced the 4x gap on.

    Returns
    -------
    int
        Number of records produced (sanity check that the run did
        not silently no-op; the test does not consume this value).
    """
    # Local imports keep top-of-module fast and honor the same
    # deferral pattern scripts/01_generate_wheatley_csi.py uses.
    from attacks import NullAttack
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
    from harness import (
        PeriodicUrllcSchedule,
        SchedulingConfig,
        StochasticSinrSource,
        run_offline,
    )
    from harness.schema import ATTACK_LABEL_REGISTRY, BASELINE_REGISTRY, CHANNEL_REGISTRY
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    # OLLALinkAdapter is exported from the ``link_adaptation.olla``
    # submodule, not from the package root (the package's __init__.py
    # exposes only the LinkAdapter Protocol + HARQ sentinels). Match
    # the same import path scripts/01_generate_wheatley_csi.py uses
    # so a future move of the class surfaces in both places at once.
    from link_adaptation.olla import OLLALinkAdapter

    # Resolve registry IDs the same way scripts/01_*.py does.
    def _registry_id(registry: dict[int, str], name: str) -> int:
        for k, v in registry.items():
            if v == name:
                return int(k)
        raise KeyError(f"name {name!r} not in registry")

    sinr_source = StochasticSinrSource(mean_db=mean_snr_db, std_db=1.5, seed=int(seed))
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=int(seed)))
    attack = NullAttack()
    sigmoid_params = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    controller = OLLALinkAdapter(num_ut=1, bler_target=0.1, delta_up=1.0)
    sched_cfg = SchedulingConfig()
    urllc_schedule = PeriodicUrllcSchedule(period=5, offset=0)

    result = run_offline(
        n_slots=int(n_slots),
        sinr_source=sinr_source,
        reporter=reporter,
        attack=attack,
        controller=controller,
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        seed=int(seed),
        channel_id=_registry_id(CHANNEL_REGISTRY, "tdl_c"),
        baseline_id=_registry_id(BASELINE_REGISTRY, "olla"),
        attack_label_id=_registry_id(ATTACK_LABEL_REGISTRY, "null"),
        extra_metadata={"tier": "A", "online_eligible": False},
    )
    return len(list(result.records))


# ---------------------------------------------------------------------------
# pstats -> JSON summary
# ---------------------------------------------------------------------------


def _summarize_profile(
    pstats_path: Path,
    *,
    src_root: Path,
    top_n: int,
) -> dict[str, Any]:
    """Parse the cProfile binary at ``pstats_path`` into a summary
    dict the integration test reads.

    The summary fields:

    * ``total_tottime`` (float, seconds): cumulative tottime across
      ALL frames in the profile (the denominator for pct_of_total).
    * ``src_frames`` (list[dict]): top-N src/-rooted frames sorted by
      tottime descending, each with::

          filename       (str, relative to repo root)
          line_number    (int)
          function_name  (str)
          ncalls         (int)
          tottime        (float, seconds)
          cumtime        (float, seconds)
          pct_of_total   (float, fraction of total_tottime)

    * ``max_src_pct_of_total`` (float): convenience field the test
      gate reads directly. Equals ``src_frames[0]["pct_of_total"]``
      when ``src_frames`` is non-empty, else ``0.0``.
    """
    stats = pstats.Stats(str(pstats_path))
    # ``stats.stats`` keys are (filename, line, name) tuples; values
    # are (cc, nc, tt, ct, callers). cc is "primitive call count"
    # (no recursion), nc is total ncalls; we report nc so the JSON
    # numbers match what ``python -m pstats`` prints under the
    # ``ncalls`` column for non-recursive frames.
    total_tottime = float(sum(v[2] for v in stats.stats.values()))

    src_frames: list[dict[str, Any]] = []
    src_root_resolved = src_root.resolve()
    for (filename, lineno, name), (_cc, nc, tt, ct, _callers) in stats.stats.items():
        try:
            file_resolved = Path(filename).resolve()
        except (OSError, ValueError):
            # Frames whose filename does not resolve (e.g. ``<built-in>``
            # or ``<frozen importlib>``) are not in src/ by definition.
            continue
        try:
            relative = file_resolved.relative_to(src_root_resolved)
        except ValueError:
            continue  # not under src/
        src_frames.append(
            {
                "filename": str(Path("src") / relative),
                "line_number": int(lineno),
                "function_name": str(name),
                "ncalls": int(nc),
                "tottime": float(tt),
                "cumtime": float(ct),
                "pct_of_total": (float(tt) / total_tottime) if total_tottime > 0.0 else 0.0,
            }
        )
    src_frames.sort(key=lambda d: float(d["tottime"]), reverse=True)
    src_frames_top = src_frames[: int(top_n)]

    max_pct = float(src_frames_top[0]["pct_of_total"]) if src_frames_top else 0.0

    return {
        "total_tottime_seconds": total_tottime,
        "n_src_frames": len(src_frames),
        "max_src_pct_of_total": max_pct,
        "src_frames": src_frames_top,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pstats_path = args.output_dir / "olla_profile.pstats"
    summary_path = args.output_dir / "olla_profile_summary.json"

    print(
        f"[profile_olla] profiling TDL-C + null + OLLA scenario "
        f"(n_slots={args.n_slots}, seed={args.seed}); "
        f"output -> {args.output_dir}",
        flush=True,
    )

    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    try:
        n_records = _run_one_scenario(
            n_slots=int(args.n_slots),
            mean_snr_db=float(args.mean_snr_db),
            seed=int(args.seed),
        )
    finally:
        profiler.disable()
    elapsed = time.perf_counter() - t0

    profiler.dump_stats(str(pstats_path))

    summary = _summarize_profile(
        pstats_path,
        src_root=_SRC_ROOT,
        top_n=int(args.top_n),
    )
    summary["wall_clock_seconds"] = float(elapsed)
    summary["n_records"] = int(n_records)
    summary["n_slots"] = int(args.n_slots)
    summary["seed"] = int(args.seed)
    summary["scenario"] = "tdl_c+null+olla"

    summary_path.write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[profile_olla] wall_clock={elapsed:.3f}s n_records={n_records} "
        f"max_src_pct_of_total={summary['max_src_pct_of_total']:.3f}",
        flush=True,
    )
    if summary["src_frames"]:
        top = summary["src_frames"][0]
        print(
            f"[profile_olla] top src/ frame: {top['filename']}:"
            f"{top['line_number']} {top['function_name']} "
            f"tottime={top['tottime']:.4f}s pct={top['pct_of_total']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
