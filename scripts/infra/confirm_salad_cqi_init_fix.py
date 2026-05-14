"""Phase 4 Sprint 9.5 Phase A -- preemptive confirmation of the
SALAD-CQI ``sinr_init_db`` fix, BEFORE paying for a fourth regen.

Background
----------
The third regen fixed the urban_canyon_multiue channel pipeline
(FINDINGs 1/2/3 all resolved), but ``check_dataset.py`` gate (k)
still failed: 3 of 6 urban_canyon_multiue+null cells had mean
BLER >= 0.15, worst ``salad_cqi__round_robin`` at exactly 1.0.

Root cause: ``SALADCQILinkAdapter.sinr_init_db`` is the initial
bias-correction term ``gamma_tilde`` (NOT an absolute SINR estimate
as it is for vanilla ``SALADLinkAdapter``). ``configs/baselines/
salad_cqi.yaml`` carried ``sinr_init_db: 10.0`` -- copied from
salad.yaml, where the parameter has different semantics -- so every
SALAD-CQI UE ran with a persistent +10 dB effective-SINR bias that
saturated ILLA's MCS selection. The SINR-floor bug masked this
pre-existing config error; the healthy post-regen channel exposed it.

What this script does
---------------------
Replays the EXACT production multi-UE runner path for the gate (k)
null-leg cells, twice:

  * ``broken``  -- sinr_init_db forced to 10.0 (the committed-pre-fix
                   value). Reproduces the gate (k) failure from the
                   real on-disk shards WITHOUT regenerating anything.
  * ``fixed``   -- sinr_init_db = 0.0 (the corrected value, matching
                   SALADCQILinkAdapter.__init__'s own default).

Both legs run through ``_execute_multiue_scenario`` -> the real
``run_offline_multiue``, so the controller construction, allocator,
HARQ RNG seeding, and BLER pipeline are production code. The script
then computes per-cell empirical BLER with the same
``(scheduled & ~decoded) / scheduled`` definition gate (k) uses, and
asserts the fixed leg clears the 0.15 threshold.

This is READ-ONLY with respect to the dataset: it never writes a
shard or touches the manifest. It runs the channel + controller in
memory and inspects the resulting trace.

Run
---
::

    python scripts/infra/confirm_salad_cqi_init_fix.py

    # Just the worst cell, fastest smoke:
    python scripts/infra/confirm_salad_cqi_init_fix.py --worst-cell-only

Exit codes: 0 = fix confirmed (broken leg fails, fixed leg passes);
1 = the fix did not clear gate (k) (a second masked bug may remain);
2 = harness could not run (missing sweep YAML, no matching spec).
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

_CHANNEL_NAME = "urban_canyon_multiue"
_GATE_K_BLER_THRESHOLD = 0.15

# The 6 gate (k) null-leg cells, keyed (baseline, allocator).
_GATE_K_CELLS = (
    ("olla", "pf"),
    ("olla", "round_robin"),
    ("salad", "pf"),
    ("salad", "round_robin"),
    ("salad_cqi", "pf"),
    ("salad_cqi", "round_robin"),
)
_WORST_CELL = ("salad_cqi", "round_robin")


def _materialize_null_specs() -> list[Any]:
    """Materialize the v1 sweep and return every urban_canyon_multiue
    NULL-leg ScenarioSpec (one per baseline x allocator x seed).
    """
    import yaml

    from harness.sweep import materialize_sweep

    sweep_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "sweep" / "v1.yaml").read_text(encoding="utf-8")
    )
    specs = materialize_sweep(sweep_cfg, configs_root=_REPO_ROOT / "configs")
    return [
        s
        for s in specs
        if s.channel_name == _CHANNEL_NAME
        and s.attack_name == "null"
        and s.selective_target_ue_id is None
    ]


def _empirical_bler(records: Any) -> float:
    """Per-shard empirical BLER, identical to
    ``metrics.bler_outage.empirical_bler`` and the gate (k) definition:
    ``(# scheduled & undecoded) / (# scheduled)``.

    ``records`` is the list of ``WheatleyCSIRecord`` that
    ``_execute_multiue_scenario`` returns (it returns
    ``list(result.records)`` directly, not the OfflineRunResult).
    """
    decoded = np.asarray([bool(r.decoded) for r in records], dtype=np.bool_)
    num_re = np.asarray([int(r.num_allocated_re) for r in records], dtype=np.int64)
    scheduled = num_re > 0
    n_sched = int(np.sum(scheduled))
    if n_sched == 0:
        return 0.0
    n_errors = int(np.sum(scheduled & ~decoded))
    return n_errors / n_sched


def _run_spec_with_init(spec: Any, *, sinr_init_db: float) -> float:
    """Run one ScenarioSpec through the real multi-UE runner with the
    SALAD-CQI ``sinr_init_db`` overridden to the given value, and
    return the resulting empirical BLER.

    The override is applied by deep-copying the spec's baseline_cfg
    and stamping ``sinr_init_db``; ``_build_controller`` reads the
    value via ``cfg.get("sinr_init_db", ...)``, so the in-memory
    override fully controls the controller's init without touching
    any YAML on disk. For non-salad_cqi baselines the override is a
    harmless no-op (the key is simply present in the cfg dict; the
    olla / salad branches read their own keys).
    """
    from dataclasses import replace

    import scripts_01_shim as shim  # see _load_runner_entrypoint below

    patched_baseline_cfg = copy.deepcopy(dict(spec.baseline_cfg))
    patched_baseline_cfg["sinr_init_db"] = float(sinr_init_db)
    patched_spec = replace(spec, baseline_cfg=patched_baseline_cfg)

    # _execute_multiue_scenario returns list(result.records) directly.
    records = shim.execute_multiue_scenario(patched_spec)
    return _empirical_bler(records)


def _load_runner_entrypoint() -> None:
    """Expose a read-only multi-UE scenario runner under a stable name.

    ``scripts/01_generate_wheatley_csi.py`` is not an importable module
    name (leading digit). We load it by path and register a thin shim
    module ``scripts_01_shim`` exposing ``execute_multiue_scenario``,
    which replicates the exact per-scenario setup ``_run_one_scenario``
    does (registry IDs, sigmoid params, scheduling config, URLLC
    schedule) and then calls the production ``_execute_multiue_scenario``
    -- the same code path that builds the per-UE bundles via the
    ``_build_controller`` we just patched.

    Crucially this calls ``_execute_multiue_scenario`` directly, NOT
    ``_run_one_scenario`` -- the latter writes a shard + provenance
    JSON to ``output_root``. The shim stays in-memory and on-disk
    read-only, exactly as a preemptive confirmation harness must.
    """
    import importlib.util
    import types

    script_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    spec_ld = importlib.util.spec_from_file_location("_gen_wheatley_csi", script_path)
    if spec_ld is None or spec_ld.loader is None:
        raise RuntimeError(f"cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec_ld)
    # Register in sys.modules BEFORE exec_module: the script defines
    # frozen dataclasses at module scope, and dataclasses introspection
    # resolves ``cls.__module__`` via ``sys.modules`` during class
    # construction. Without this the exec fails at the first
    # ``@dataclass`` with ``AttributeError: 'NoneType' object has no
    # attribute '__dict__'``.
    sys.modules["_gen_wheatley_csi"] = mod
    spec_ld.loader.exec_module(mod)

    def execute_multiue_scenario(spec: Any) -> list[Any]:
        """Replicate _run_one_scenario's multi-UE setup, in memory.

        Mirrors scripts/01_generate_wheatley_csi.py lines ~1066-1094:
        resolve registry IDs, build sigmoid params / scheduling config
        / URLLC schedule from the spec, then call the production
        ``_execute_multiue_scenario``. No shard is written.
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

        return mod._execute_multiue_scenario(
            spec=spec,
            channel_id=channel_id,
            baseline_id=baseline_id,
            attack_label_id=attack_label_id,
            sigmoid_params=sigmoid_params,
            sched_cfg=sched_cfg,
            urllc_schedule=urllc_schedule,
            preferred_pmi_cache=None,
        )

    shim = types.ModuleType("scripts_01_shim")
    shim.execute_multiue_scenario = execute_multiue_scenario
    sys.modules["scripts_01_shim"] = shim


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preemptively confirm the SALAD-CQI sinr_init_db fix clears "
            "check_dataset gate (k), by replaying the real multi-UE "
            "runner on the null-leg cells with the broken (10.0) and "
            "fixed (0.0) init values. Read-only; regenerates nothing."
        )
    )
    parser.add_argument(
        "--worst-cell-only",
        action="store_true",
        help=(
            "Only run the worst gate (k) cell (salad_cqi / round_robin). "
            "Fastest smoke; the worst cell is the strictest single test."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sweep seed to replay (default 0; gate (k) reads seed-0 shards).",
    )
    args = parser.parse_args(argv)

    try:
        _load_runner_entrypoint()
    except (RuntimeError, AttributeError, ImportError) as exc:
        print(f"error: could not load the production runner: {exc}", file=sys.stderr)
        return 2

    try:
        null_specs = _materialize_null_specs()
    except Exception as exc:
        # Surface the FULL traceback, not just the message: a bare
        # message like "'int' object has no attribute 'column'" gives
        # no failure site, and the error may originate deep inside
        # materialize_sweep or a dependency rather than in this
        # harness. The traceback is what makes it diagnosable.
        import traceback

        print(
            "error: could not materialize the v1 sweep. Full traceback:",
            file=sys.stderr,
        )
        traceback.print_exc()
        print(f"\nerror summary: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if not null_specs:
        print(
            f"error: no {_CHANNEL_NAME} null-leg specs in the v1 sweep.",
            file=sys.stderr,
        )
        return 2

    # Index specs by (baseline, allocator) at the requested seed.
    by_cell: dict[tuple[str, str], Any] = {}
    for s in null_specs:
        if int(s.seed) != int(args.seed):
            continue
        by_cell[(s.baseline_name, s.allocator)] = s

    cells = (_WORST_CELL,) if args.worst_cell_only else _GATE_K_CELLS
    missing = [c for c in cells if c not in by_cell]
    if missing:
        print(
            f"error: no materialized spec for cell(s) {missing} at seed "
            f"{args.seed}. Available: {sorted(by_cell)}",
            file=sys.stderr,
        )
        return 2

    print("=" * 70)
    print(f"SALAD-CQI sinr_init_db fix -- preemptive gate (k) confirmation (seed {args.seed})")
    print(f"gate (k) threshold: mean BLER < {_GATE_K_BLER_THRESHOLD}")
    print("=" * 70)
    print(f"  {'cell':<28} {'broken(10.0)':>14} {'fixed(0.0)':>12}  verdict")
    print("  " + "-" * 64)

    all_fixed_pass = True
    any_broken_fail = False
    rows: list[tuple[str, float, float]] = []
    for cell in cells:
        baseline, allocator = cell
        spec = by_cell[cell]
        bler_broken = _run_spec_with_init(spec, sinr_init_db=10.0)
        bler_fixed = _run_spec_with_init(spec, sinr_init_db=0.0)
        rows.append((f"{baseline}__{allocator}", bler_broken, bler_fixed))

        broken_fails = bler_broken >= _GATE_K_BLER_THRESHOLD
        fixed_passes = bler_fixed < _GATE_K_BLER_THRESHOLD
        any_broken_fail = any_broken_fail or broken_fails
        all_fixed_pass = all_fixed_pass and fixed_passes

        if broken_fails and fixed_passes:
            verdict = "FIX CONFIRMED"
        elif not broken_fails and fixed_passes:
            verdict = "ok (was already passing)"
        elif fixed_passes:
            verdict = "fixed-ok"
        else:
            verdict = ">>> STILL FAILS <<<"
        print(
            f"  {baseline + '__' + allocator:<28} "
            f"{bler_broken:>14.4f} {bler_fixed:>12.4f}  {verdict}"
        )

    print("  " + "-" * 64)
    print()

    # The salad_cqi cells are the ones that must visibly move.
    cqi_rows = [r for r in rows if r[0].startswith("salad_cqi__")]
    for name, broken, fixed in cqi_rows:
        delta = broken - fixed
        print(f"  {name}: BLER {broken:.4f} -> {fixed:.4f} (improved by {delta:.4f})")
    print()

    if all_fixed_pass and any_broken_fail:
        print(
            ">>> FIX CONFIRMED: every replayed cell clears gate (k) with "
            "sinr_init_db=0.0, and the broken (10.0) leg reproduces the "
            "failure. Safe to apply the config fix and regenerate."
        )
        return 0
    if all_fixed_pass and not any_broken_fail:
        print(
            ">>> INCONCLUSIVE: the fixed leg passes, but the broken (10.0) "
            "leg did not reproduce a gate (k) failure in this replay. The "
            "in-memory replay may not match the on-disk shard conditions; "
            "inspect before regenerating."
        )
        return 1
    print(
        ">>> FIX INSUFFICIENT: at least one cell still has mean BLER >= "
        f"{_GATE_K_BLER_THRESHOLD} with sinr_init_db=0.0. A second masked "
        "bug may remain -- do NOT regenerate yet; investigate the still-"
        "failing cell(s) above."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
