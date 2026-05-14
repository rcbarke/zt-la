"""Phase 4 Sprint 9.7 Phase C -- regen list builder.

Mirrors the Sprint 9.5 ``build_sprint_9_5_phase_a_regen_list.py``
contract: emit a JSON file with a top-level ``scenario_ids`` list
that ``01_generate_wheatley_csi.py --resume --regen-list <path>``
consumes to pre-delete the matching shards before falling through
to fresh materialization.

Sprint 9.7 Phase C scope
------------------------
Every scenario whose ``baseline_name`` is ``salad`` or
``salad_cqi``, across ALL channels, attacks, strengths, traffic
profiles, mobilities, allocators, and seeds in the current v1
sweep. The Sprint 9.7 Phase B fix in
``src/link_adaptation/salad.py`` changes the per-slot MCS stream
of both SALAD adapters whenever the TDD pattern contains non-DL
slots (it consumes the per-period last-DL HARQ outcome that the
pre-fix adapter dropped), so every SALAD and SALAD-CQI shard's
content changes. ``olla`` shards are NOT in scope: the fix touches
only the two SALAD adapter classes, ``SALADOLLAAdapter`` and the
``olla.py`` controller are untouched, so OLLA shards must remain
byte-identical and are left for the runner's ``--resume`` check to
skip.

Unlike the Sprint 9.3 / 9.5 regen lists -- which carved out a
single CHANNEL -- this list carves out two BASELINES. The
selection criterion is therefore ``scenario_tuple.baseline in
{salad, salad_cqi}`` rather than a channel match.

This builder does NOT hardcode a count: it materializes the
current ``configs/sweep/v1.yaml`` sweep and filters, so a future
grid tweak does not need to update this script. Expect roughly
two-thirds of the v1 manifest (the three baselines are
``olla`` / ``salad`` / ``salad_cqi``; two of three are in scope),
modulo any baseline-restricted sweep blocks.

CLI
---
::

    # Materialize and write the regen list
    python scripts/infra/build_sprint_9_7_phase_c_regen_list.py

    # Verify a committed regen list still matches the current sweep
    python scripts/infra/build_sprint_9_7_phase_c_regen_list.py --check

The committed regen list lives at
``scripts/infra/sprint_9_7_phase_c_regen_list.json``.

Exit codes: 0 = wrote (or --check matched); 1 = --check drift;
2 = no in-scope scenarios found in the current sweep.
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

_BASELINES_IN_SCOPE: frozenset[str] = frozenset({"salad", "salad_cqi"})
"""The baselines under regeneration. Every scenario whose
``baseline_name`` is in this set goes into the regen list. ``olla``
is deliberately excluded -- the Sprint 9.7 Phase B fix does not
touch its code path, so its shards must stay byte-identical."""

_REGEN_LIST_PATH: Path = _REPO_ROOT / "scripts" / "infra" / "sprint_9_7_phase_c_regen_list.json"


def _materialize_sweep() -> list[Any]:
    """Materialize the current ``configs/sweep/v1.yaml`` and return
    every scenario row whose baseline is in ``_BASELINES_IN_SCOPE``.
    """
    import yaml

    from harness.sweep import materialize_sweep

    sweep_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "sweep" / "v1.yaml").read_text(encoding="utf-8")
    )
    specs = materialize_sweep(sweep_cfg, configs_root=_REPO_ROOT / "configs")
    return [s for s in specs if s.baseline_name in _BASELINES_IN_SCOPE]


def _build_payload(specs: list[Any]) -> dict[str, Any]:
    """Render the regen list payload.

    The shape mirrors ``sprint_9_5_phase_a_regen_list.json``: a
    top-level ``scenario_ids`` list plus a ``meta`` block recording
    the sprint, the materialized cardinality, and the selection
    criterion. Sorted by scenario_id so the file is byte-stable
    across runs.
    """
    matching = list(specs)  # already filtered to baseline in scope
    scenario_ids = sorted(s.scenario_id for s in matching)
    per_baseline: dict[str, int] = {}
    for s in matching:
        per_baseline[s.baseline_name] = per_baseline.get(s.baseline_name, 0) + 1
    return {
        "name": "sprint_9_7_phase_c",
        "description": (
            "Sprint 9.7 Phase C carve-out. Re-materializes every "
            "scenario whose baseline is salad or salad_cqi under the "
            "Sprint 9.7 Phase B HARQ-feedback-pairing fix in "
            "src/link_adaptation/salad.py. The fix makes both SALAD "
            "adapters consume the per-period last-DL HARQ outcome "
            "that the pre-fix non-scheduled-slot early-return "
            "dropped, so the per-slot MCS stream -- and every "
            "downstream metric -- of these shards changes. The "
            "runner pre-deletes the listed shards under --resume so "
            "they fall through to fresh materialization rather than "
            "being re-used from the pre-fix on-disk cache. olla "
            "shards are NOT listed: the fix does not touch OLLA's "
            "code path, so its shards must remain byte-identical and "
            "are skipped by the --resume already-done check."
        ),
        "scenario_ids": scenario_ids,
        "meta": {
            "baselines": sorted(_BASELINES_IN_SCOPE),
            "selection_criterion": (
                "scenario_tuple.baseline in {'salad', 'salad_cqi'} "
                "(all channels, attacks, strengths, traffic, "
                "mobility, allocators, seeds)"
            ),
            "n_scenarios": len(scenario_ids),
            "n_scenarios_per_baseline": per_baseline,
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
            "Build the Sprint 9.7 Phase C regen list. Without --check, "
            "materializes the v1.yaml sweep, filters to baseline in "
            "{salad, salad_cqi}, and writes the list to "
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
            "error: no scenarios with baseline in {'salad', 'salad_cqi'} "
            "found in the current v1.yaml sweep. Sprint 9.7 Phase C "
            "cannot proceed without SALAD shards to carve out.",
            file=sys.stderr,
        )
        return 2

    payload = _build_payload(specs)

    if args.check:
        return _check(payload, args.output)

    _write_payload(payload, args.output)
    print(
        f"wrote regen list to {args.output} ({payload['meta']['n_scenarios']} scenarios; "
        f"per-baseline {payload['meta']['n_scenarios_per_baseline']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
