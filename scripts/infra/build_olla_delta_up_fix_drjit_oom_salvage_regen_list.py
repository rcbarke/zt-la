"""Build the regen list for the OLLA delta_up fix Dr.Jit OOM salvage.

Why this regen list exists
--------------------------
The 2026-05-25 OLLA ``delta_up`` regen tripped on 7 scenarios that all
share one signature: ``urban_canyon_multiue`` x ``over_report`` x
``OLLA`` x ``PF`` x ``seed_0``, at over-report strengths in
{9.0, 15.0, 16.0, 18.0, 19.0, 20.0, 21.0} dB.

Twelve ``jit_flush_malloc_cache(): Dr.Jit exhausted the available
memory`` warnings preceded a loky worker crash, after which the 7
affected scenarios surfaced as ``dr.while_loop(): encountered an
exception``. Root cause is Dr.Jit's per-process JIT compilation cache
growing past its budget when 14 workers concurrently hold the 4-vehicle
urban-canyon RT scene plus the heavy over-report tail. The fix is
dispatch-side: rerun the 7 with a smaller ``--n-jobs``.

Usage
-----
Run this script to emit the JSON::

    python3 scripts/infra/build_olla_delta_up_fix_drjit_oom_salvage_regen_list.py

Then drive the rerun with reduced concurrency::

    python3 scripts/01_generate_wheatley_csi.py \\
        --regen-list scripts/infra/olla_delta_up_fix_drjit_oom_salvage_regen_list.json \\
        --resume \\
        --n-jobs 4

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_PATH: Path = (
    _REPO_ROOT / "scripts" / "infra" / "olla_delta_up_fix_drjit_oom_salvage_regen_list.json"
)

SCENARIO_IDS: tuple[str, ...] = (
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_9_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_15_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_16_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_18_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_19_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_20_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
    "tierA__ch_urban_canyon_multiue__atk_over_report__strength_db_21_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf",
)


def main() -> int:
    scenario_ids = sorted(SCENARIO_IDS)
    payload = {
        "name": "olla_delta_up_fix_drjit_oom_salvage",
        "description": (
            "Rerun list for 7 urban_canyon_multiue / over_report / OLLA / PF "
            "scenarios that failed during the OLLA delta_up fix regen "
            "(2026-05-25) due to Dr.Jit JIT-cache exhaustion under 14-worker "
            "concurrency on the heavy over-report tail. Re-dispatch with "
            "--n-jobs 4 so the urban-canyon RT path solver fits inside the "
            "GPU's working set."
        ),
        "sweep_name": "v1",
        "filter": {
            "channel_names": ["urban_canyon_multiue"],
            "attack_names": ["over_report"],
            "baseline_names": ["olla"],
            "allocator_names": ["pf"],
            "seeds": [0],
        },
        "n_scenarios": len(scenario_ids),
        "scenario_ids": scenario_ids,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[olla-delta-up-fix-drjit-oom-salvage] wrote {payload['n_scenarios']} "
        f"scenario_ids to {OUTPUT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
