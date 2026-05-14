"""Phase 4 Sprint 9.5 Phase A -- regen list builder.

Mirrors the Sprint 9.3 ``build_sprint_9_3_phase_b_regen_list.py``
contract: emit a JSON file with a top-level ``scenario_ids`` list
that ``01_generate_wheatley_csi.py --regen-list <path>`` consumes
to pre-delete the matching shards before falling through to
materialization.

Sprint 9.5 Phase A scope
-------------------------
Every ``urban_canyon_multiue`` scenario in the current manifest --
the channel YAML's ``bs_power_dbm`` change inflates the path-
coefficient scale for every shard on that channel. The lockstep
multi-UE block (``tier_a_multiue``) materializes ~136 shards on
urban_canyon_multiue under the v1.1 grid:

    1 channel * 4 attacks * (1 null + 11 over_report + 1 oscillatory * 3 periods + 9 harq_tamper + 1 ri_inflate)
        * 3 baselines * 2 allocators * 2 seeds
        = 1 * (1 + 11 + 3 + 9 + 1) * 3 * 2 * 2 = 1 * 25 * 12 = 300 (envelope)

The exact count depends on the post-Sprint-9.4 axis extensions
materialized. The helper materializes the current v1.yaml sweep,
filters to urban_canyon_multiue, and emits the list directly --
no hardcoded count -- so a future grid tweak does not need to
update this script.

Phase B selective shards are NOT included: those scenarios do
not exist yet (they are NEW post-Sprint-9.5 materializations,
not carved-out v1.1 shards).

CLI
---
::

    # Materialize and write the regen list
    python scripts/infra/build_sprint_9_5_phase_a_regen_list.py

    # Verify a committed regen list still matches the current sweep
    python scripts/infra/build_sprint_9_5_phase_a_regen_list.py --check

The committed regen list lives at
``scripts/infra/sprint_9_5_phase_a_regen_list.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

_CHANNEL_NAME: str = "urban_canyon_multiue"
"""The channel under regeneration. Every scenario whose
``scenario_tuple.channel`` matches goes into the regen list."""

_REGEN_LIST_PATH: Path = _REPO_ROOT / "scripts" / "infra" / "sprint_9_5_phase_a_regen_list.json"


def _materialize_sweep() -> list[dict[str, Any]]:
    """Materialize the current ``configs/sweep/v1.yaml`` and return
    every scenario row whose channel matches ``_CHANNEL_NAME``.
    """
    import yaml

    from harness.sweep import materialize_sweep

    sweep_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "sweep" / "v1.yaml").read_text(encoding="utf-8")
    )
    specs = materialize_sweep(sweep_cfg, configs_root=_REPO_ROOT / "configs")
    return [s for s in specs if s.channel_name == _CHANNEL_NAME]


def _build_payload(specs: list[Any]) -> dict[str, Any]:
    """Render the regen list payload.

    The shape mirrors ``scripts/infra/sprint_9_3_phase_b_regen_list.json``:
    a top-level ``scenario_ids`` list plus a ``meta`` block that
    records the sprint, the materialized cardinality, and the
    selection criterion. Sorted by scenario_id so the file is
    byte-stable across runs.

    Sprint 9.5 Phase A REVISED (post-RCA): the carve-out covers
    BOTH lockstep multi-UE shards AND the Phase B selective shards
    on the urban_canyon_multiue channel. The original Phase A plan
    carved out only the lockstep 312 scenarios; the post-regen
    diagnostic revealed that ``compute_effective_sinr_per_slot``
    was hitting its ``eps_db = -60`` floor on RT-driven channels
    (the absolute-path-loss CFR magnitudes underflowed the unit-
    power contract the function assumed). Phase B selective shards
    inherited the same broken SINR pipeline and produced
    indistinguishable per-UE outcomes; they need to come along in
    the regen too.
    """
    matching = list(specs)  # already filtered to channel == _CHANNEL_NAME
    scenario_ids = sorted(s.scenario_id for s in matching)
    return {
        "name": "sprint_9_5_phase_a",
        "description": (
            "Sprint 9.5 Phase A carve-out (REVISED, post-RCA). "
            "Re-materializes every urban_canyon_multiue scenario "
            "(both lockstep multi-UE null/attack legs AND Phase B "
            "selective-attacker shards) under the post-Sprint-9.5 "
            "normalize_cfr_to_unit_power fix in "
            "src/channel/sionna_rt_scenes.py. The original Phase A "
            "regen of just the 312 lockstep shards was insufficient "
            "because the SINR pipeline bug also affected the "
            "selective shards. The runner pre-deletes the listed "
            "shards under --resume so they fall through to fresh "
            "materialization rather than being re-used from the "
            "broken on-disk cache."
        ),
        "scenario_ids": scenario_ids,
        "meta": {
            "channel": _CHANNEL_NAME,
            "selection_criterion": (
                "scenario_tuple.channel == 'urban_canyon_multiue' "
                "(all shards: lockstep AND selective)"
            ),
            "n_scenarios": len(scenario_ids),
        },
    }


def _write_payload(payload: dict[str, Any], path: Path) -> None:
    """Write the regen list JSON in canonical form."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _check(payload: dict[str, Any], path: Path) -> int:
    """Compare materialized payload against the committed JSON byte-for-byte."""
    if not path.is_file():
        print(f"error: committed regen list not found at {path}", file=sys.stderr)
        return 2
    on_disk = path.read_text(encoding="utf-8")
    fresh = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    if on_disk == fresh:
        print(
            f"OK: committed regen list at {path} byte-matches a fresh materialization "
            f"({payload['meta']['n_scenarios']} scenarios)."
        )
        return 0
    print(
        f"error: committed regen list at {path} does NOT byte-match a fresh "
        f"materialization. Re-run without --check to update the on-disk file.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the Sprint 9.5 Phase A regen list. Without --check, "
            "materializes the v1.yaml sweep, filters to "
            f"channel={_CHANNEL_NAME}, and writes the list to "
            f"{_REGEN_LIST_PATH.relative_to(_REPO_ROOT)}. With --check, "
            "compares a freshly-materialized list against the on-disk JSON "
            "byte-for-byte and exits non-zero on drift."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Do not write; only compare. Exits 0 if the committed regen "
            "list byte-matches a fresh materialization, 1 if not, 2 if "
            "the committed file is missing."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REGEN_LIST_PATH,
        help=(
            "Path to write (or check against). Defaults to "
            f"{_REGEN_LIST_PATH.relative_to(_REPO_ROOT)}."
        ),
    )
    args = parser.parse_args(argv)

    specs = _materialize_sweep()
    if not specs:
        print(
            f"error: no scenarios with channel={_CHANNEL_NAME!r} found in "
            "the current v1.yaml sweep. Sprint 9.5 Phase A cannot proceed "
            "without urban_canyon_multiue shards to carve out.",
            file=sys.stderr,
        )
        return 2

    payload = _build_payload(specs)

    if args.check:
        return _check(payload, args.output)

    _write_payload(payload, args.output)
    print(f"wrote regen list to {args.output} " f"({payload['meta']['n_scenarios']} scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
