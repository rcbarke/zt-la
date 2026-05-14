"""Phase 4 Sprint 9.5 Phase A -- comprehensive SALAD-family null-leg
BLER diagnostic across ALL channels.

Why this exists
---------------
The SALAD-CQI ``sinr_init_db`` bug was first found via ``check_dataset``
gate (k), which ONLY inspects ``urban_canyon_multiue``. But
``_build_controller`` is shared by the single-UE and multi-UE runner
paths, and ``salad_cqi`` runs on every channel in the v1 sweep
(awgn, tdl_c, tdl_d, cdl_a, urban_canyon_multiue). So the bug's
blast radius is potentially the entire ``salad_cqi`` baseline -- and
the preemptive harness also showed vanilla ``salad`` moving when
``sinr_init_db`` changed, which needs a clean (non-blunt) test.

No gate currently reports a raw per-(channel, baseline) null-leg
BLER, so there is no existing signal for whether the PHY-channel
SALAD shards are healthy in absolute terms. This script produces
exactly that signal.

What it does
------------
For every (channel, baseline) pair that the v1 sweep actually
materializes on the NULL leg, it replays the real runner twice:

  * ``production`` -- every baseline reads its REAL committed YAML
    config, untouched. This is the as-shipped behavior. No blunt
    cross-baseline override (the earlier confirm_* harness forced
    sinr_init_db for ALL baselines, which is why vanilla salad
    appeared to move -- that was a harness artifact, not a finding).
  * ``counterfactual`` -- ONLY the baseline under test has its
    ``sinr_init_db`` overridden to the candidate-correct value
    (0.0 for salad_cqi; for salad and olla the override is applied
    to THE SAME KEY THEY READ so we can see whether vanilla salad
    is genuinely sensitive to it, or whether 10.0 is fine for it).

The single-UE runner path (``_execute_scenario``) is used for the
PHY channels; the multi-UE path (``_execute_multiue_scenario``) for
``urban_canyon_multiue``. Both are the real production entrypoints,
so the controller construction under test is the real
``_build_controller``.

Read-only: never writes a shard, never touches the manifest.

Interpreting the output
-----------------------
For each (channel, baseline):
  * ``prod_bler``  -- absolute null-leg BLER as the dataset ships it.
  * ``cf_bler``    -- absolute null-leg BLER with the candidate fix.
  * A pair is FLAGGED if prod_bler is above ``--healthy-threshold``
    (default 0.15, the gate-k threshold) -- i.e. the shipped shard
    is degraded regardless of whether any gate checks it.
  * A pair is SENSITIVE if |prod_bler - cf_bler| is material -- i.e.
    the sinr_init_db value actually changes this pair's outcome.

The combination tells you the true regen scope:
  * FLAGGED + SENSITIVE -> the fix is needed AND fixes it: regenerate.
  * not FLAGGED + SENSITIVE -> shipped value happens to be ok but the
    pair depends on sinr_init_db; regenerate for correctness/consistency.
  * not FLAGGED + not SENSITIVE -> genuinely unaffected; do not regen.
  * FLAGGED + not SENSITIVE -> a DIFFERENT bug; sinr_init_db is not
    the cause for this pair -- investigate separately.

Run
---
::

    python scripts/infra/diagnose_salad_family_bler.py

    # restrict to one baseline / one channel while iterating
    python scripts/infra/diagnose_salad_family_bler.py --baseline salad_cqi
    python scripts/infra/diagnose_salad_family_bler.py --channel tdl_c

    # JSON report for programmatic scope-building
    python scripts/infra/diagnose_salad_family_bler.py --output results/rq1/salad_family_bler.json

Exit codes: 0 = ran cleanly (inspect the table for FLAGGED pairs);
2 = harness could not run (missing sweep / runner / SALAD data).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Candidate-correct sinr_init_db per baseline. salad_cqi: 0.0 is the
# gamma_tilde contract (and the class default). salad / olla: we set
# the counterfactual to the SAME value salad_cqi uses so the leg is a
# uniform probe -- if vanilla salad's production BLER does NOT move
# between prod and cf, that confirms salad's 10.0 is genuinely safe
# for it and the earlier "salad moved" observation was the blunt-
# override harness artifact. olla does not read sinr_init_db at all
# (it reads sinr_eff_init), so its cf leg should be identical to prod
# by construction -- it is the negative control.
_COUNTERFACTUAL_SINR_INIT_DB = 0.0
_HEALTHY_THRESHOLD_DEFAULT = 0.15

_SALAD_FAMILY = ("olla", "salad", "salad_cqi")


def _load_runner() -> Any:
    """Load scripts/01_generate_wheatley_csi.py by path and return the
    module. Registered in sys.modules before exec so the module-scope
    frozen dataclasses can be constructed (dataclasses introspection
    resolves cls.__module__ via sys.modules during class creation).
    """
    import importlib.util

    script_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    spec_ld = importlib.util.spec_from_file_location("_gen_wheatley_csi", script_path)
    if spec_ld is None or spec_ld.loader is None:
        raise RuntimeError(f"cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec_ld)
    sys.modules["_gen_wheatley_csi"] = mod
    spec_ld.loader.exec_module(mod)
    return mod


def _materialize_null_specs() -> list[Any]:
    """Materialize the v1 sweep; return every NULL-leg, lockstep
    (selective_target_ue_id is None) ScenarioSpec, on any channel.
    """
    import yaml

    from harness.sweep import materialize_sweep

    sweep_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "sweep" / "v1.yaml").read_text(encoding="utf-8")
    )
    specs = materialize_sweep(sweep_cfg, configs_root=_REPO_ROOT / "configs")
    return [s for s in specs if s.attack_name == "null" and s.selective_target_ue_id is None]


def _empirical_bler(records: Any) -> float:
    """Per-shard empirical BLER: (# scheduled & undecoded) / (# scheduled).
    Identical to metrics.bler_outage.empirical_bler and gate (k).
    """
    decoded = np.asarray([bool(r.decoded) for r in records], dtype=np.bool_)
    num_re = np.asarray([int(r.num_allocated_re) for r in records], dtype=np.int64)
    scheduled = num_re > 0
    n_sched = int(np.sum(scheduled))
    if n_sched == 0:
        return 0.0
    n_errors = int(np.sum(scheduled & ~decoded))
    return n_errors / n_sched


def _scenario_setup(mod: Any, spec: Any) -> dict[str, Any]:
    """Replicate _run_one_scenario's per-scenario setup (registry IDs,
    sigmoid params, scheduling config, URLLC schedule) -- the common
    prefix both the single-UE and multi-UE dispatch branches use.
    Returns a kwargs dict the dispatch helpers consume.
    """
    from harness import PeriodicUrllcSchedule, SchedulingConfig
    from harness.schema import (
        ATTACK_LABEL_REGISTRY,
        BASELINE_REGISTRY,
        CHANNEL_REGISTRY,
    )
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    channel_id = mod._registry_id(CHANNEL_REGISTRY, spec.channel_name)
    baseline_id = mod._registry_id(BASELINE_REGISTRY, spec.baseline_name)
    attack_label_id = mod._registry_id(ATTACK_LABEL_REGISTRY, spec.attack_name)
    sigmoid_params = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    sched_cfg = SchedulingConfig()
    schedule_cfg = spec.traffic_cfg.get("schedule", {})
    period = int(schedule_cfg.get("period", 5))
    offset = int(schedule_cfg.get("offset", 0))
    urllc_schedule = PeriodicUrllcSchedule(period=period, offset=offset)
    return {
        "channel_id": channel_id,
        "baseline_id": baseline_id,
        "attack_label_id": attack_label_id,
        "sigmoid_params": sigmoid_params,
        "sched_cfg": sched_cfg,
        "urllc_schedule": urllc_schedule,
    }


def _run_spec(mod: Any, spec: Any, preferred_pmi_cache: dict[str, Any]) -> float:
    """Run one ScenarioSpec through the real production runner path and
    return the resulting empirical BLER. Dispatches single-UE vs
    multi-UE exactly as _run_one_scenario does. Read-only.

    ``preferred_pmi_cache`` must be the cache ``_build_preferred_pmi_cache``
    produces for the full spec set: multi-rank channels (e.g. cdl_a,
    ue_rank=2) require it -- ``_resolve_four_stage_scheduler_args``
    raises if a multi-rank channel has no sidecar entry. SISO channels
    (awgn / tdl_c / tdl_d, ue_rank omitted) ignore it, but it is
    harmless to pass for them.
    """
    setup = _scenario_setup(mod, spec)
    if int(spec.num_ues) > 1:
        records = mod._execute_multiue_scenario(
            spec=spec,
            channel_id=setup["channel_id"],
            baseline_id=setup["baseline_id"],
            attack_label_id=setup["attack_label_id"],
            sigmoid_params=setup["sigmoid_params"],
            sched_cfg=setup["sched_cfg"],
            urllc_schedule=setup["urllc_schedule"],
            preferred_pmi_cache=preferred_pmi_cache,
        )
    else:
        records = mod._execute_scenario(spec, preferred_pmi_cache=preferred_pmi_cache)
    return _empirical_bler(records)


def _with_sinr_init_override(spec: Any, value: float) -> Any:
    """Return a spec copy whose baseline_cfg has sinr_init_db stamped
    to ``value``. The override only matters for the baseline whose
    branch in _build_controller actually reads the key (salad,
    salad_cqi); for olla it is inert (olla reads sinr_eff_init).
    """
    patched = copy.deepcopy(dict(spec.baseline_cfg))
    patched["sinr_init_db"] = float(value)
    return replace(spec, baseline_cfg=patched)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the real runner on every (channel, baseline) "
            "null-leg pair in the v1 sweep, with each baseline reading "
            "its production config, and report absolute BLER. Surfaces "
            "degraded shards no existing gate checks."
        )
    )
    parser.add_argument(
        "--baseline",
        choices=_SALAD_FAMILY,
        default=None,
        help="Restrict to one baseline (default: all three).",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="Restrict to one channel (default: all materialized channels).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sweep seed to replay (default 0).",
    )
    parser.add_argument(
        "--healthy-threshold",
        type=float,
        default=_HEALTHY_THRESHOLD_DEFAULT,
        help=(
            "Null-leg BLER at or above this flags the pair as degraded "
            f"(default {_HEALTHY_THRESHOLD_DEFAULT}, the gate-k threshold)."
        ),
    )
    parser.add_argument(
        "--sensitivity-threshold",
        type=float,
        default=0.02,
        help=(
            "|prod_bler - cf_bler| at or above this marks the pair as "
            "sensitive to sinr_init_db (default 0.02)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write a JSON report for scope-building.",
    )
    args = parser.parse_args(argv)

    try:
        mod = _load_runner()
    except (RuntimeError, AttributeError, ImportError) as exc:
        print(f"error: could not load the production runner: {exc}", file=sys.stderr)
        return 2

    try:
        null_specs = _materialize_null_specs()
    except Exception as exc:
        import traceback

        print("error: could not materialize the v1 sweep:", file=sys.stderr)
        traceback.print_exc()
        print(f"\nerror summary: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    # Build the preferred-PMI cache over the full null-spec set. The
    # production runner does this in main() before dispatch; the
    # single-UE path's _resolve_four_stage_scheduler_args RAISES for
    # any multi-rank channel (e.g. cdl_a, ue_rank=2) whose sidecar
    # entry is absent. The cache is keyed by channel name, so building
    # it once over null_specs covers every channel we will replay --
    # and the sinr_init_db counterfactual override does not change the
    # channel name, so the same cache serves the cf legs too.
    try:
        preferred_pmi_cache = mod._build_preferred_pmi_cache(
            null_specs, configs_root=_REPO_ROOT / "configs"
        )
    except Exception as exc:
        import traceback

        print("error: could not build the preferred-PMI cache:", file=sys.stderr)
        traceback.print_exc()
        print(f"\nerror summary: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    # Enumerate EVERY distinct null-leg cell, keyed by the full
    # scenario tuple -- (channel, baseline, traffic, mobility,
    # allocator). The earlier version keyed only by (channel,
    # baseline) with last-write-wins, which silently kept ONE
    # arbitrary (traffic, mobility) spec per pair: the v1 sweep
    # materializes 4-5 distinct null specs per PHY (channel,
    # baseline) -- urllc/embb x stationary/pedestrian -- so the
    # collapsed table compared, e.g., a saturating-load embb cdl_a
    # cell against a low-rate urllc tdl_c cell. Absolute BLER is not
    # comparable across traffic shapes, so that produced spurious
    # "degraded" / "other-bug" flags. Enumerating every cell keeps
    # each row internally valid (prod and cf use the SAME spec) AND
    # makes cross-row comparison honest (the traffic/mobility axes
    # are explicit columns, not a hidden arbitrary choice).
    cells: dict[tuple[Any, ...], Any] = {}
    for s in null_specs:
        if int(s.seed) != int(args.seed):
            continue
        cell_key = (
            s.channel_name,
            s.baseline_name,
            s.tier,
            s.traffic_name,
            s.mobility_name,
            getattr(s, "allocator", None),
        )
        if cell_key in cells:
            # The full tuple should be unique per seed; if not, the
            # sweep has a null-leg axis this key omits -- surface it
            # loudly rather than silently last-write-wins. (tier is
            # in the key because awgn appears in BOTH the tier_a and
            # tier_b sweep blocks, sharing the urllc/stationary cell
            # -- two distinct scenario_ids, two distinct shards.)
            raise RuntimeError(
                f"diagnostic cell key collision at {cell_key}: the v1 "
                "sweep has a null-leg axis this key does not capture. "
                f"Colliding scenario_ids: {cells[cell_key].scenario_id} "
                f"and {s.scenario_id}. Extend cell_key before trusting "
                "the table."
            )
        cells[cell_key] = s

    # Filter to requested channel / baseline.
    cell_keys = sorted(cells)
    if args.channel is not None:
        cell_keys = [k for k in cell_keys if k[0] == args.channel]
    if args.baseline is not None:
        cell_keys = [k for k in cell_keys if k[1] == args.baseline]
    if not cell_keys:
        print(
            f"error: no null-leg cells match channel={args.channel!r} "
            f"baseline={args.baseline!r} at seed {args.seed}. Available "
            f"channels: {sorted({k[0] for k in cells})}",
            file=sys.stderr,
        )
        return 2

    print("=" * 100)
    print(f"SALAD-family null-leg BLER diagnostic (seed {args.seed})")
    print(
        f"healthy threshold: BLER < {args.healthy_threshold}   "
        f"sensitivity threshold: |delta| >= {args.sensitivity_threshold}"
    )
    print(
        "NOTE: every row is one DISTINCT (channel, baseline, traffic, "
        "mobility, allocator) cell. prod and cf use the SAME spec -- only "
        "sinr_init_db differs -- so the per-row delta is always valid. "
        "Absolute BLER is only comparable WITHIN a fixed traffic shape."
    )
    print("=" * 100)
    print(
        f"  {'channel':<22} {'baseline':<10} {'tier':<5} {'traffic':<20} "
        f"{'mobility':<16} {'alloc':<12} {'prod':>8} {'cf':>8} "
        f"{'delta':>8}  flags"
    )
    print("  " + "-" * 102)

    report_rows: list[dict[str, Any]] = []
    for key in cell_keys:
        channel, baseline, tier, traffic, mobility, allocator = key
        spec = cells[key]
        prod_bler = _run_spec(mod, spec, preferred_pmi_cache)
        cf_spec = _with_sinr_init_override(spec, _COUNTERFACTUAL_SINR_INIT_DB)
        cf_bler = _run_spec(mod, cf_spec, preferred_pmi_cache)
        delta = prod_bler - cf_bler

        flagged = prod_bler >= args.healthy_threshold
        sensitive = abs(delta) >= args.sensitivity_threshold
        flags = []
        if flagged:
            flags.append("FLAGGED")
        if sensitive:
            flags.append("SENSITIVE")
        if flagged and not sensitive:
            flags.append("(other-bug?)")
        flag_str = " ".join(flags) if flags else "ok"

        print(
            f"  {channel:<22} {baseline:<10} {tier!s:<5} {traffic:<20} "
            f"{mobility:<16} {allocator!s:<12} {prod_bler:>8.4f} "
            f"{cf_bler:>8.4f} {delta:>8.4f}  {flag_str}"
        )
        report_rows.append(
            {
                "channel": channel,
                "baseline": baseline,
                "tier": tier,
                "traffic": traffic,
                "mobility": mobility,
                "allocator": allocator,
                "scenario_id": spec.scenario_id,
                "prod_bler": prod_bler,
                "cf_bler": cf_bler,
                "delta": delta,
                "flagged_degraded": flagged,
                "sensitive_to_sinr_init_db": sensitive,
            }
        )

    print("  " + "-" * 102)
    print()

    # Summary: which (channel, baseline) pairs need regeneration.
    needs_regen = [
        r
        for r in report_rows
        # A pair needs regen if the fix changes its output (sensitive)
        # AND the shipped value is either degraded OR the candidate
        # value is the contract-correct one. We treat ANY sensitivity
        # as regen-worthy: a pair whose bytes depend on sinr_init_db
        # must be regenerated under the corrected value for the
        # dataset to be internally consistent.
        if r["sensitive_to_sinr_init_db"]
    ]
    flagged_only = [
        r for r in report_rows if r["flagged_degraded"] and not r["sensitive_to_sinr_init_db"]
    ]

    print("SUMMARY")
    print("-" * 100)
    print(
        "Interpretation: the per-row DELTA (prod vs cf) is the trustworthy "
        "signal -- it isolates sinr_init_db with everything else held fixed.\n"
        "Absolute BLER level is only comparable within a fixed traffic shape, "
        "so 'FLAGGED' is reported per (traffic) group, not pooled."
    )
    print()

    if needs_regen:
        print(
            f"  {len(needs_regen)} cell(s) are SENSITIVE to sinr_init_db "
            "(|delta| >= threshold) -- the fix changes their bytes, so they "
            "must be regenerated under the corrected value:"
        )
        # Group by baseline -> channel -> list of (traffic, mobility, alloc).
        by_bl: dict[str, dict[str, list[str]]] = {}
        for r in needs_regen:
            chans = by_bl.setdefault(r["baseline"], {})
            cell_desc = f"{r['traffic']}/{r['mobility']}/{r['allocator']}"
            chans.setdefault(r["channel"], []).append(cell_desc)
        for bl, chans in sorted(by_bl.items()):
            print(f"    baseline={bl}:")
            for ch, descs in sorted(chans.items()):
                print(f"      {ch}: {sorted(descs)}")
        # Direction matters: a negative delta means cf (sinr_init_db=0.0) is
        # WORSE -- flag those explicitly, they are not a clean "fix".
        neg = [r for r in needs_regen if r["delta"] < 0]
        if neg:
            print()
            print(
                f"  CAUTION: {len(neg)} sensitive cell(s) got WORSE with "
                "sinr_init_db=0.0 (negative delta) -- 0.0 is not "
                "unambiguously the right value for these; investigate "
                "before committing a config change:"
            )
            for r in neg:
                print(
                    f"    {r['channel']} / {r['baseline']} "
                    f"({r['traffic']}/{r['mobility']}): "
                    f"prod={r['prod_bler']:.4f} -> cf={r['cf_bler']:.4f} "
                    f"(delta {r['delta']:+.4f})"
                )
    else:
        print("  No cells are sensitive to sinr_init_db (unexpected -- investigate).")

    if flagged_only:
        print()
        print(
            f"  {len(flagged_only)} cell(s) are DEGRADED (BLER >= "
            f"{args.healthy_threshold}) but NOT sensitive to sinr_init_db. "
            "sinr_init_db is not their cause. NOTE: absolute BLER varies by "
            "traffic shape -- before treating these as bugs, compare each "
            "against the SAME (traffic, mobility) cell on a known-good "
            "baseline (olla) rather than against the 0.15 constant:"
        )
        for r in sorted(flagged_only, key=lambda r: (r["traffic"], r["channel"], r["baseline"])):
            print(
                f"    {r['channel']} / {r['baseline']} "
                f"({r['traffic']}/{r['mobility']}): "
                f"prod_bler={r['prod_bler']:.4f}"
            )
    print()

    if args.output is not None:
        payload = {
            "seed": int(args.seed),
            "healthy_threshold": float(args.healthy_threshold),
            "sensitivity_threshold": float(args.sensitivity_threshold),
            "counterfactual_sinr_init_db": float(_COUNTERFACTUAL_SINR_INIT_DB),
            "rows": report_rows,
            "needs_regen_cells": [
                {
                    "channel": r["channel"],
                    "baseline": r["baseline"],
                    "tier": r["tier"],
                    "traffic": r["traffic"],
                    "mobility": r["mobility"],
                    "allocator": r["allocator"],
                    "delta": r["delta"],
                }
                for r in needs_regen
            ],
            "flagged_other_bug_cells": [
                {
                    "channel": r["channel"],
                    "baseline": r["baseline"],
                    "tier": r["tier"],
                    "traffic": r["traffic"],
                    "mobility": r["mobility"],
                    "allocator": r["allocator"],
                    "prod_bler": r["prod_bler"],
                }
                for r in flagged_only
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote JSON report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
