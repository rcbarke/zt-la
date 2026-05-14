"""Phase 4 Sprint 9.5 Phase A -- per-slot SALAD controller state tracer.

Why this exists
---------------
The SALAD-family BLER diagnostic established two things:

  1. SALAD-CQI has a confirmed sinr_init_db config bug (fixed:
     configs/baselines/salad_cqi.yaml + the _build_controller fallback).
  2. Vanilla SALAD is ALSO degraded -- 2-7x OLLA's null-leg BLER on
     channels where it should be comparable -- and it is SENSITIVE to
     sinr_init_db in a CHANNEL-DEPENDENT DIRECTION (0.0 helps on the RT
     channel, HURTS on tdl_d). A single channel-independent config
     value cannot be right both places, so this is NOT a config bug.
     Vanilla SALAD's select_mcs never reads the report -- sinr_init_db
     is purely the student estimator's cold-start. If the cold-start
     still dominates 140 slots into a run, the student estimator is
     not converging. That is a controller defect.

This script does not guess at the StudentSINREstimator update rule
(the third_party/salad submodule is not always checked out, and the
estimator is vendored code). Instead it INSTRUMENTS the adapter from
outside: it wraps the controller's select_mcs in a recorder that
captures the adapter's exposed state properties after every call,
then runs a real production scenario. The output is a per-slot trace
of:

  * sinr_estimate_db   -- the student SINR estimate gamma_tilde / gamma_hat
  * last_mcs_row       -- the MCS row SALAD selected
  * integral_error     -- SALAD's integral BLER-target error E_t
  * n_acks / n_nacks   -- cumulative HARQ outcomes forwarded to SALAD
  * is_probe           -- whether SALAD probed this slot
  * decoded            -- the slot's HARQ outcome (from the trace record)

What the trace answers
----------------------
  * Does sinr_estimate_db MOVE over the run, or stay pinned near init?
    -> if pinned: the estimator is not learning. Convergence bug.
  * Does it move toward the channel's true mean SINR, or away?
    -> if away / wrong direction: the update sign or wiring is wrong.
  * Does last_mcs_row track the estimate, or saturate at a rail?
    -> if railed: ILLA is being fed a bad estimate or is mis-clamped.
  * Does integral_error grow without bound?
    -> if so: the BLER-target feedback loop is not closing.
  * Compare vanilla salad vs salad_cqi vs (control) the same trace
    structure: olla has no student, but its sinr_estimate is the
    OLLA offset -- a working reference for "what convergence looks
    like".

Read-only: never writes a shard, never touches the manifest.

Run
---
::

    # Trace one (channel, baseline) cell -- the default is the most
    # diagnostic: tdl_d / salad, where 0.0 made things WORSE.
    python scripts/infra/trace_salad_controller_state.py

    # Trace a specific cell
    python scripts/infra/trace_salad_controller_state.py \\
        --channel tdl_d --baseline salad
    python scripts/infra/trace_salad_controller_state.py \\
        --channel urban_canyon_multiue --baseline salad --allocator round_robin

    # Compare both sinr_init_db values side by side for one cell
    python scripts/infra/trace_salad_controller_state.py \\
        --channel tdl_d --baseline salad --compare-init

    # JSON trace for offline plotting
    python scripts/infra/trace_salad_controller_state.py \\
        --channel tdl_d --baseline salad --output results/rq1/salad_trace.json

Exit codes: 0 = traced cleanly; 2 = harness could not run.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Adapter state properties to capture each slot. Not every adapter
# exposes every property (olla has no integral_error / probe history),
# so the recorder probes defensively with getattr.
_TRACED_PROPERTIES = (
    "sinr_estimate_db",
    "last_mcs_row",
    "last_mcs",
    "integral_error",
    "n_acks_seen",
    "n_nacks_seen",
)


def _load_runner() -> Any:
    """Load scripts/01_generate_wheatley_csi.py by path; registered in
    sys.modules before exec so module-scope frozen dataclasses build.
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
    ScenarioSpec on any channel.
    """
    import yaml

    from harness.sweep import materialize_sweep

    sweep_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "sweep" / "v1.yaml").read_text(encoding="utf-8")
    )
    specs = materialize_sweep(sweep_cfg, configs_root=_REPO_ROOT / "configs")
    return [s for s in specs if s.attack_name == "null" and s.selective_target_ue_id is None]


class _ControllerStateRecorder:
    """Wraps a link-adaptation controller, transparently delegating
    every attribute, but intercepting ``select_mcs`` to snapshot the
    adapter's exposed state properties after each call.

    The recorder is constructed AROUND the real controller object the
    production runner builds, so the runner's per-slot loop drives the
    real adapter and the recorder just observes. Delegation via
    ``__getattr__`` means the runner sees the real adapter's full
    surface (properties, reset(), etc.) unchanged.
    """

    def __init__(self, inner: Any) -> None:
        # Bypass __setattr__ delegation for our own two fields.
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "trace", [])

    def __getattr__(self, name: str) -> Any:
        # Called only for attributes not found on the recorder itself.
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        # SALAD-CQI's select_mcs does ``self._student.sinr = ...`` on
        # the adapter? No -- it mutates self._student, an inner object,
        # reached via __getattr__. But the runner may set attributes on
        # the controller directly; forward those to the inner adapter.
        setattr(object.__getattribute__(self, "_inner"), name, value)

    def select_mcs(self, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        result = inner.select_mcs(**kwargs)
        snapshot: dict[str, Any] = {}
        for prop in _TRACED_PROPERTIES:
            try:
                snapshot[prop] = getattr(inner, prop)
            except Exception:
                # Property not exposed by this adapter (e.g. olla has
                # no integral_error) -- record None and move on.
                snapshot[prop] = None
        # Also record what the runner fed in this slot.
        snapshot["in_sinr_eff_db_reported"] = _scalarize(kwargs.get("sinr_eff_db_reported"))
        snapshot["in_harq_feedback"] = _scalarize(kwargs.get("harq_feedback"))
        snapshot["in_num_allocated_re"] = _scalarize(kwargs.get("num_allocated_re"))
        object.__getattribute__(self, "trace").append(snapshot)
        return result


def _scalarize(v: Any) -> Any:
    """Best-effort scalarize a torch tensor / numpy / python value for
    JSON-friendly logging. Leaves None as None.
    """
    if v is None:
        return None
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    if hasattr(v, "tolist"):
        try:
            return v.tolist()
        except Exception:
            pass
    try:
        return float(v)
    except (TypeError, ValueError):
        return repr(v)


def _scenario_setup(mod: Any, spec: Any) -> dict[str, Any]:
    """Replicate _run_one_scenario's per-scenario setup."""
    from harness import PeriodicUrllcSchedule, SchedulingConfig
    from harness.schema import (
        ATTACK_LABEL_REGISTRY,
        BASELINE_REGISTRY,
        CHANNEL_REGISTRY,
    )
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    return {
        "channel_id": mod._registry_id(CHANNEL_REGISTRY, spec.channel_name),
        "baseline_id": mod._registry_id(BASELINE_REGISTRY, spec.baseline_name),
        "attack_label_id": mod._registry_id(ATTACK_LABEL_REGISTRY, spec.attack_name),
        "sigmoid_params": get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000),
        "sched_cfg": SchedulingConfig(),
        "urllc_schedule": PeriodicUrllcSchedule(
            period=int(spec.traffic_cfg.get("schedule", {}).get("period", 5)),
            offset=int(spec.traffic_cfg.get("schedule", {}).get("offset", 0)),
        ),
    }


def _trace_single_ue(
    mod: Any, spec: Any, preferred_pmi_cache: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Run a single-UE scenario with the controller wrapped in a state
    recorder. Returns (per-slot controller trace, per-slot records).

    Reproduces _execute_scenario's construction but swaps the
    controller for a _ControllerStateRecorder around it. Read-only.
    """
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
    from harness import run_offline

    setup = _scenario_setup(mod, spec)
    sinr_source = mod._build_sinr_source(spec, np_random_seed=int(spec.seed))
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=int(spec.seed)))
    attack = mod._build_attack(spec)
    inner_controller = mod._build_controller(spec, sigmoid_params=setup["sigmoid_params"])
    recorder = _ControllerStateRecorder(inner_controller)

    four_stage = mod._resolve_four_stage_scheduler_args(
        spec, preferred_pmi_cache=preferred_pmi_cache
    )

    result = run_offline(
        n_slots=int(spec.n_slots),
        sinr_source=sinr_source,
        reporter=reporter,
        attack=attack,
        controller=recorder,
        sigmoid_params=setup["sigmoid_params"],
        sched_cfg=setup["sched_cfg"],
        urllc_schedule=setup["urllc_schedule"],
        seed=int(spec.seed),
        channel_id=setup["channel_id"],
        baseline_id=setup["baseline_id"],
        attack_label_id=setup["attack_label_id"],
        rank=four_stage.rank,
        rank_selection_policy=four_stage.rank_selection_policy,
        num_bs_ant=four_stage.num_bs_ant,
        codebook_name=four_stage.codebook_name,
        preferred_pmi_per_ri=(
            dict(four_stage.preferred_pmi_per_ri)
            if four_stage.preferred_pmi_per_ri is not None
            else {1: 0}
        ),
        singular_values_db=four_stage.singular_values_db,
    )
    return list(recorder.trace), list(result.records)


def _with_sinr_init_override(spec: Any, value: float) -> Any:
    """Spec copy with baseline_cfg.sinr_init_db stamped to ``value``."""
    patched = copy.deepcopy(dict(spec.baseline_cfg))
    patched["sinr_init_db"] = float(value)
    return replace(spec, baseline_cfg=patched)


def _summarize_trace(ctrl_trace: list[dict[str, Any]], records: list[Any]) -> dict[str, Any]:
    """Reduce a per-slot trace to the convergence-diagnostic summary."""
    # sinr_estimate_db trajectory.
    est = [s["sinr_estimate_db"] for s in ctrl_trace if s["sinr_estimate_db"] is not None]
    mcs_rows = [s["last_mcs_row"] for s in ctrl_trace if s["last_mcs_row"] is not None]
    # The per-slot HARQ-relevant truth: from the records, the channel-
    # grounded sinr_true_db and whether the slot decoded.
    sinr_true = [float(getattr(r, "sinr_true_db", float("nan"))) for r in records]
    sinr_true = [x for x in sinr_true if x == x]  # drop NaN
    decoded = [bool(r.decoded) for r in records]
    num_re = [int(r.num_allocated_re) for r in records]
    scheduled = [n > 0 for n in num_re]
    n_sched = sum(scheduled)
    n_err = sum(1 for d, s in zip(decoded, scheduled, strict=True) if s and not d)

    summary: dict[str, Any] = {
        "n_slots_traced": len(ctrl_trace),
        "n_scheduled_dl": n_sched,
        "empirical_bler": (n_err / n_sched) if n_sched else 0.0,
    }
    if est:
        # First vs last vs the channel's true mean: does the estimate
        # converge toward the truth?
        true_mean = statistics.mean(sinr_true) if sinr_true else None
        summary["sinr_estimate_first"] = est[0]
        summary["sinr_estimate_last"] = est[-1]
        summary["sinr_estimate_min"] = min(est)
        summary["sinr_estimate_max"] = max(est)
        summary["sinr_estimate_mean"] = statistics.mean(est)
        summary["sinr_estimate_total_drift"] = est[-1] - est[0]
        summary["channel_true_sinr_mean"] = true_mean
        if true_mean is not None:
            # How far is the FINAL estimate from the channel truth, vs
            # how far the INITIAL estimate was? If the ratio is ~1, the
            # estimator never closed the gap -- it did not converge.
            init_gap = abs(est[0] - true_mean)
            final_gap = abs(est[-1] - true_mean)
            summary["init_gap_to_truth_db"] = init_gap
            summary["final_gap_to_truth_db"] = final_gap
            summary["gap_closed_fraction"] = (
                1.0 - (final_gap / init_gap) if init_gap > 1e-9 else None
            )
        # Did the estimate move at all? Std over the run.
        summary["sinr_estimate_std"] = statistics.pstdev(est) if len(est) > 1 else 0.0
    if mcs_rows:
        summary["mcs_row_first"] = mcs_rows[0]
        summary["mcs_row_last"] = mcs_rows[-1]
        summary["mcs_row_min"] = min(mcs_rows)
        summary["mcs_row_max"] = max(mcs_rows)
        summary["mcs_row_distinct_count"] = len(set(mcs_rows))
    # integral_error endpoint, if exposed.
    ie = [s["integral_error"] for s in ctrl_trace if s["integral_error"] is not None]
    if ie:
        summary["integral_error_first"] = ie[0]
        summary["integral_error_last"] = ie[-1]
        summary["integral_error_abs_max"] = max(abs(x) for x in ie)
    # HARQ totals.
    nacks = [s["n_nacks_seen"] for s in ctrl_trace if s["n_nacks_seen"] is not None]
    if nacks:
        summary["n_nacks_final"] = nacks[-1]
    return summary


def _print_summary(label: str, summary: dict[str, Any]) -> None:
    print(f"  [{label}]")
    print(
        f"    slots traced={summary['n_slots_traced']}  "
        f"scheduled DL={summary['n_scheduled_dl']}  "
        f"empirical BLER={summary['empirical_bler']:.4f}"
    )
    if "sinr_estimate_first" in summary:
        print(
            f"    sinr_estimate: first={summary['sinr_estimate_first']:.3f}  "
            f"last={summary['sinr_estimate_last']:.3f}  "
            f"min={summary['sinr_estimate_min']:.3f}  "
            f"max={summary['sinr_estimate_max']:.3f}  "
            f"std={summary['sinr_estimate_std']:.3f}"
        )
        print(f"    total drift over run = {summary['sinr_estimate_total_drift']:+.3f} dB")
        if summary.get("channel_true_sinr_mean") is not None:
            gc = summary.get("gap_closed_fraction")
            gc_str = f"{gc:.2%}" if gc is not None else "n/a"
            print(f"    channel true SINR mean = {summary['channel_true_sinr_mean']:.3f} dB")
            print(
                f"    gap to truth: init={summary['init_gap_to_truth_db']:.3f} dB "
                f"-> final={summary['final_gap_to_truth_db']:.3f} dB  "
                f"(gap closed: {gc_str})"
            )
    if "mcs_row_first" in summary:
        print(
            f"    mcs_row: first={summary['mcs_row_first']}  "
            f"last={summary['mcs_row_last']}  "
            f"range=[{summary['mcs_row_min']}, {summary['mcs_row_max']}]  "
            f"distinct={summary['mcs_row_distinct_count']}"
        )
    if "integral_error_last" in summary:
        print(
            f"    integral_error: first={summary['integral_error_first']:.4f}  "
            f"last={summary['integral_error_last']:.4f}  "
            f"abs_max={summary['integral_error_abs_max']:.4f}"
        )
    if "n_nacks_final" in summary:
        print(f"    cumulative NACKs forwarded to SALAD = {summary['n_nacks_final']}")


def _verdict(summary: dict[str, Any]) -> str:
    """One-line interpretation of the convergence behavior."""
    if "sinr_estimate_first" not in summary:
        return "no student estimate exposed (olla-style controller)"
    drift = abs(summary["sinr_estimate_total_drift"])
    std = summary["sinr_estimate_std"]
    gc = summary.get("gap_closed_fraction")
    if std < 0.1 and drift < 0.1:
        return (
            "PINNED: sinr_estimate never moved -- the student estimator "
            "is not updating. Convergence is broken."
        )
    if gc is not None and gc < 0.25:
        return (
            f"NOT CONVERGING: estimate moved (std={std:.2f}) but closed only "
            f"{gc:.0%} of the gap to channel truth over the whole run."
        )
    if gc is not None and gc < 0:
        return (
            "DIVERGING: the estimate moved AWAY from channel truth -- the "
            "update sign or wiring is likely wrong."
        )
    return (
        f"converging: closed {gc:.0%} of the gap to truth"
        if gc is not None
        else f"estimate moved (std={std:.2f}); no channel-truth reference"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Trace a SALAD-family controller's per-slot internal state "
            "through a real production scenario, to root-cause the "
            "vanilla-SALAD convergence problem."
        )
    )
    parser.add_argument("--channel", default="tdl_d", help="Channel (default tdl_d).")
    parser.add_argument(
        "--baseline",
        default="salad",
        choices=("olla", "salad", "salad_cqi"),
        help="Baseline (default salad).",
    )
    parser.add_argument(
        "--traffic",
        default="urllc_low_rate_udp",
        help="Traffic shape (default urllc_low_rate_udp).",
    )
    parser.add_argument(
        "--mobility",
        default="stationary",
        help="Mobility profile (default stationary).",
    )
    parser.add_argument("--tier", default=None, help="Tier A/B (default: first match).")
    parser.add_argument(
        "--allocator",
        default=None,
        help="Allocator for multi-UE channels (pf / round_robin).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sweep seed (default 0).")
    parser.add_argument(
        "--compare-init",
        action="store_true",
        help=(
            "Trace the cell TWICE -- once at the production sinr_init_db, "
            "once at 0.0 -- and print both summaries side by side."
        ),
    )
    parser.add_argument(
        "--full-trace",
        action="store_true",
        help="Print the full per-slot trace, not just the summary.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path for the full per-slot trace(s).",
    )
    args = parser.parse_args(argv)

    if args.allocator is not None and args.channel != "urban_canyon_multiue":
        print(
            "note: --allocator only applies to multi-UE channels "
            "(urban_canyon_multiue); ignoring for a single-UE channel.",
            file=sys.stderr,
        )

    if args.channel == "urban_canyon_multiue":
        print(
            "error: this tracer currently instruments the single-UE "
            "runner path only. The multi-UE path builds one controller "
            "per UE inside _execute_multiue_scenario; tracing it needs a "
            "per-UE recorder injection that is not yet wired. Use a PHY "
            "channel (awgn / tdl_c / tdl_d / cdl_a) -- the vanilla-SALAD "
            "convergence question is channel-agnostic and tdl_d is the "
            "sharpest test (0.0 made it WORSE there).",
            file=sys.stderr,
        )
        return 2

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

    # Find the matching spec.
    matches = [
        s
        for s in null_specs
        if s.channel_name == args.channel
        and s.baseline_name == args.baseline
        and s.traffic_name == args.traffic
        and s.mobility_name == args.mobility
        and int(s.seed) == int(args.seed)
        and (args.tier is None or s.tier == args.tier)
    ]
    if not matches:
        print(
            f"error: no null-leg spec for channel={args.channel!r} "
            f"baseline={args.baseline!r} traffic={args.traffic!r} "
            f"mobility={args.mobility!r} tier={args.tier!r} seed={args.seed}.",
            file=sys.stderr,
        )
        return 2
    spec = matches[0]

    print("=" * 78)
    print("SALAD controller per-slot state trace")
    print(f"  cell: {spec.scenario_id}")
    print("=" * 78)

    legs: list[tuple[str, Any]] = []
    prod_init = float(spec.baseline_cfg.get("sinr_init_db", 10.0))
    legs.append((f"production (sinr_init_db={prod_init})", spec))
    if args.compare_init:
        legs.append(("counterfactual (sinr_init_db=0.0)", _with_sinr_init_override(spec, 0.0)))

    json_payload: dict[str, Any] = {"scenario_id": spec.scenario_id, "legs": []}
    for label, leg_spec in legs:
        ctrl_trace, records = _trace_single_ue(mod, leg_spec, preferred_pmi_cache)
        summary = _summarize_trace(ctrl_trace, records)
        _print_summary(label, summary)
        print(f"    VERDICT: {_verdict(summary)}")
        print()
        if args.full_trace:
            print(f"    full per-slot trace for [{label}]:")
            for i, s in enumerate(ctrl_trace):
                print(
                    f"      slot {i:3d}: est="
                    f"{_fmt(s['sinr_estimate_db'])}  "
                    f"mcs_row={_fmt(s['last_mcs_row'])}  "
                    f"int_err={_fmt(s['integral_error'])}  "
                    f"in_harq={_fmt(s['in_harq_feedback'])}  "
                    f"in_report={_fmt(s['in_sinr_eff_db_reported'])}"
                )
            print()
        json_payload["legs"].append(
            {
                "label": label,
                "sinr_init_db": float(leg_spec.baseline_cfg.get("sinr_init_db", 10.0)),
                "summary": summary,
                "per_slot_trace": ctrl_trace,
            }
        )

    if args.compare_init and len(legs) == 2:
        prod_s = json_payload["legs"][0]["summary"]
        cf_s = json_payload["legs"][1]["summary"]
        print("-" * 78)
        print("COMPARISON (production vs counterfactual sinr_init_db=0.0):")
        print(f"  empirical BLER: {prod_s['empirical_bler']:.4f} -> {cf_s['empirical_bler']:.4f}")
        if "sinr_estimate_last" in prod_s and "sinr_estimate_last" in cf_s:
            print(
                f"  final sinr_estimate: {prod_s['sinr_estimate_last']:.3f} -> "
                f"{cf_s['sinr_estimate_last']:.3f}"
            )
            print(
                f"  total drift: {prod_s['sinr_estimate_total_drift']:+.3f} -> "
                f"{cf_s['sinr_estimate_total_drift']:+.3f}"
            )
            print(
                "  -> if BOTH legs end at nearly the same final estimate, the "
                "init value is being WASHED OUT (good convergence) and BLER "
                "should NOT differ -- if it does, the bug is elsewhere.\n"
                "  -> if the two legs END at DIFFERENT estimates, the init "
                "value PERSISTS: the estimator is not converging and the "
                "init is leaking straight into steady-state behavior."
            )
        print()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(json_payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"wrote per-slot trace JSON to {args.output}")

    return 0


def _fmt(v: Any) -> str:
    """Compact fixed-width formatter for the full-trace printout."""
    if v is None:
        return "  None"
    if isinstance(v, float):
        return f"{v:6.2f}"
    return f"{v!s:>6}"


if __name__ == "__main__":
    raise SystemExit(main())
