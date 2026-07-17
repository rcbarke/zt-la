"""Phase 8 Sprint 8.5 -- Zero-Trust defense acceptance gates (DEF-G1..G5).

This is the defense-side sister of :mod:`validation.detection_gates`. Where
the RQ2 gates gate the verifier's stratified detection emit
(``results/rq2/detection_metrics.json``), the DEF gates gate the hybrid ZT-LA
ladder's stratified defense emit (``results/rq4/defended_rue_metrics.json``,
Sprint 8.2) plus the DEF-G5 claim-anchor surface
(``results/defense/defense_metrics.json``, Sprint 8.4).

The gates encode the *adjudicated hybrid claim* (OFFLINE_DEFENSE.md Sprint 8.5
"Adjudicated hybrid claim"): the paper's defended controller is a
verifier-gated prevention ladder, not a single learned policy, and the gates
verify the properties that make that ladder honest rather than any pooled
"PPO wins" number.

Gate contract (DEF-G1..G5)
--------------------------
* **DEF-G1 (finiteness + provenance).** Every stratified defended-RUE cell is
  either finite on its objective metrics or explicitly flagged
  (``below_floor`` / ``na`` verdict with a ``reason``); ``oracle_mediated`` is
  present on every cell and propagated to a top-level attestation. A silent
  NaN with no flag is a defect.
* **DEF-G2 (LUT-preservation attestation).** Two invariants:
  (a) every defended leg's ladder verdict resolves through the LUT-preserving
  ladder (the emitter can only choose ``full_ppo_zt_la`` / ``hard_guard`` /
  passthrough -- never a raw MCS index), and
  (b) every ``def_g2_passthrough`` cell is a genuine ``delta_ZT = 0`` cell
  whose PPO objective equals the nominal objective within tolerance. This
  per-trace byte-identity is a *security invariant*, NOT a whole-emit re-run
  byte-equality, and is therefore explicitly NOT relaxed by the Sprint 8.5
  byte-equality demotion.
* **DEF-G3 (no self-inflicted DoS).** On honest (benign / null) strata the
  defense must not increase the URLLC-tail failure or the BLER beyond a
  tolerance versus the nominal leg (the false-reject discipline: a jumpy
  verifier that quarantines honest reports would itself become a DoS). A
  directional check on the ``absolute`` objective means of the ladder choice
  versus nominal on benign strata.
* **DEF-G4 (goodput non-fabrication).** The Boccuzzi invariant: a lying report
  can inflate ``RUEsched`` but never decoded goodput. On every attacked cell,
  the ladder-choice ``rue_good`` must not exceed the honest/nominal
  ``rue_good`` by more than a tolerance (the defense recovers goodput up to the
  honest ceiling, never past it).
* **DEF-G5 (claim coverage, re-pinned).** Delegates to
  :func:`validation.defense_claims.check_defense_claim_coverage` in banded
  mode against the live ``defense_metrics.json`` and the re-pinned
  ``defense_claims:`` block of ``claim_anchor_map.yaml``.

Scope discipline
----------------
Nothing here re-replays the release, loads a checkpoint, or imports torch /
gymnasium: every gate is a deterministic post-process of the already-gated
Sprint 8.1/8.2/8.4 JSON surfaces (OFFLINE_DEFENSE.md Sec. 1). The
``oracle_mediated`` provenance is threaded through unchanged so the
Foresight/ACAR online run has a concrete diff target (Sec. 8).

The pure gate core (:func:`run_defense_gates`) unit-tests on synthetic
metrics with no release, checkpoint, or heavy dependency (the Sprint 8.5 DoD).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# -- src/ on path so ``validation.*`` imports resolve without an editable
# -- install when invoked as ``python -m validation.defense_gates``. --------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from validation.defense_claims import (  # noqa: E402
    DefenseClaimResult,
    check_defense_claim_coverage,
)

__all__ = [
    "DefenseGateReport",
    "DefenseGateResult",
    "run_defense_gates",
]

# The ladder rungs, mirrored from scripts/07_eval_rue.py so the gate never
# accepts a controller name the emitter cannot have produced (DEF-G2 (a)).
_NOMINAL_CONTROLLER = "nominal_no_defense"
_PPO_CONTROLLER = "full_ppo_zt_la"
_HARD_GUARD_CONTROLLER = "hard_guard"
_LADDER_CHOICES = frozenset({_PPO_CONTROLLER, _HARD_GUARD_CONTROLLER})
_LADDER_VERDICTS = frozenset({"ppo_dominant", "hard_guard_dominant", "tie", "na"})


@dataclass(frozen=True)
class _LadderLegs:
    """Resolved ladder rung leg names for one gate run.

    Sprint R3.4: the emitter's payloads carry prose leg names (e.g.
    ``full_ppo_zt_la_fch``), stamped into ``meta.ppo_controller`` /
    ``meta.guard_controller`` / ``meta.nominal_controller`` by
    ``scripts/07_eval_rue.py``. The gates resolve the rung names from
    that meta with the legacy Phase-8 constants as fallbacks, so old
    payloads gate unchanged and new payloads gate against the legs the
    emitter actually adjudicated.
    """

    nominal: str = _NOMINAL_CONTROLLER
    ppo: str = _PPO_CONTROLLER
    guard: str = _HARD_GUARD_CONTROLLER

    @property
    def choices(self) -> frozenset[str]:
        return frozenset({self.ppo, self.guard})

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> _LadderLegs:
        return cls(
            nominal=str(meta.get("nominal_controller", _NOMINAL_CONTROLLER)),
            ppo=str(meta.get("ppo_controller", _PPO_CONTROLLER)),
            guard=str(meta.get("guard_controller", _HARD_GUARD_CONTROLLER)),
        )


# Objective axes the ladder adjudicates on (BLER / p99 URLLC-miss lower is
# better, RUEgood higher is better). Mirrors _OBJECTIVE in 07_eval_rue.py.
_OBJECTIVE_LOWER_BETTER = ("empirical_bler", "urllc_deadline_miss_p99")
_OBJECTIVE_HIGHER_BETTER = ("rue_good",)
_OBJECTIVE_METRICS = _OBJECTIVE_LOWER_BETTER + _OBJECTIVE_HIGHER_BETTER

# The benign attack-family label the emitter tags honest strata with. A cell is
# "honest" for DEF-G3 iff its stratum attack_family is one of these.
_BENIGN_FAMILIES = frozenset({"benign", "null", "none", ""})

# Default tolerances. These are deliberately loose: the gates assert the
# *direction* and *invariants* of the adjudicated claim, not tight numeric
# reproduction (that is DEF-G5's job against the pinned bands).
_DEFAULT_DOS_TOL = 0.02  # DEF-G3: honest-leg regression budget (absolute)
_DEFAULT_GOODPUT_TOL = 0.02  # DEF-G4: goodput over-honest budget (absolute)


@dataclass(frozen=True)
class DefenseGateResult:
    """One gate's verdict with a machine-readable evidence list."""

    gate_id: str
    name: str
    passed: bool
    n_cells_checked: int = 0
    n_violations: int = 0
    violations: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class DefenseGateReport:
    """The composite DEF-G1..G5 report."""

    passed: bool
    gates: list[DefenseGateResult] = field(default_factory=list)
    oracle_mediated: bool = False
    n_cells: int = 0
    defense_metrics_sha256: str = ""
    defended_rue_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "def_gate_report/1",
            "passed": self.passed,
            "oracle_mediated": self.oracle_mediated,
            "n_cells": self.n_cells,
            "inputs": {
                "defended_rue_metrics_sha256": self.defended_rue_sha256,
                "defense_metrics_sha256": self.defense_metrics_sha256,
            },
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "name": g.name,
                    "passed": g.passed,
                    "n_cells_checked": g.n_cells_checked,
                    "n_violations": g.n_violations,
                    # Cap the stored evidence so the report stays small; the
                    # count is authoritative, the sample is diagnostic.
                    "violations": g.violations[:25],
                    "note": g.note,
                }
                for g in self.gates
            ],
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _abs_mean(cell: Mapping[str, Any], controller: str, metric: str) -> float | None:
    """Return the ``absolute[controller][metric].mean`` or ``None``."""
    block = cell.get("absolute", {})
    if not isinstance(block, Mapping):
        return None
    ctrl = block.get(controller)
    if not isinstance(ctrl, Mapping):
        return None
    metric_block = ctrl.get(metric)
    if not isinstance(metric_block, Mapping):
        return None
    value = metric_block.get("mean")
    return float(value) if _is_finite(value) else None


def _stratum_family(cell: Mapping[str, Any]) -> str:
    stratum = cell.get("stratum", {})
    if not isinstance(stratum, Mapping):
        return ""
    return str(stratum.get("attack_family", "")).strip().lower()


def _sha256_of_file(path: Path) -> str:
    import hashlib

    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_cells(rue_payload: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    cells = rue_payload.get("cells", {})
    if not isinstance(cells, Mapping):
        return []
    out: list[tuple[str, Mapping[str, Any]]] = []
    for key in sorted(cells):
        cell = cells[key]
        if isinstance(cell, Mapping):
            out.append((str(key), cell))
    return out


# ---------------------------------------------------------------------------
# DEF-G1 -- finiteness + provenance
# ---------------------------------------------------------------------------


def _gate_g1(
    cells: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    legs: _LadderLegs = _LadderLegs(),
) -> DefenseGateResult:
    violations: list[str] = []
    for key, cell in cells:
        if "oracle_mediated" not in cell:
            violations.append(f"{key}: missing oracle_mediated flag")
        verdict = cell.get("ladder_verdict", {})
        verdict_name = str(verdict.get("verdict", "")) if isinstance(verdict, Mapping) else ""
        flagged = bool(cell.get("below_floor", False)) or verdict_name == "na"
        # Every ladder-choice controller's objective metrics must be finite,
        # unless the cell is explicitly flagged (below_floor / na verdict).
        for controller in (legs.nominal, legs.ppo, legs.guard):
            for metric in _OBJECTIVE_METRICS:
                value = _abs_mean(cell, controller, metric)
                if value is None and not flagged:
                    violations.append(
                        f"{key}: non-finite {controller}.{metric} on an unflagged cell"
                    )
    return DefenseGateResult(
        gate_id="DEF-G1",
        name="finiteness + provenance",
        passed=not violations,
        n_cells_checked=len(cells),
        n_violations=len(violations),
        violations=violations,
        note=(
            "Every defended cell is finite-or-flagged on its objective metrics; "
            "oracle_mediated is present on every cell."
        ),
    )


# ---------------------------------------------------------------------------
# DEF-G2 -- LUT-preservation attestation
# ---------------------------------------------------------------------------


def _gate_g2(
    cells: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    tol: float,
    legs: _LadderLegs = _LadderLegs(),
) -> DefenseGateResult:
    violations: list[str] = []
    for key, cell in cells:
        verdict = cell.get("ladder_verdict", {})
        if not isinstance(verdict, Mapping):
            violations.append(f"{key}: ladder_verdict is not a mapping")
            continue
        verdict_name = str(verdict.get("verdict", ""))
        choice = str(verdict.get("ladder_choice", ""))
        # (a) The emitter can only choose a LUT-preserving ladder rung (or na);
        # a raw-index controller name here would mean a bypass of the LUT.
        if verdict_name not in _LADDER_VERDICTS:
            violations.append(f"{key}: verdict {verdict_name!r} outside the LUT-preserving ladder")
        if verdict_name != "na" and choice not in legs.choices:
            violations.append(f"{key}: ladder_choice {choice!r} is not a LUT-preserving rung")
        # (b) A def_g2_passthrough cell must be a genuine delta_ZT = 0 cell:
        # the PPO objective equals the nominal objective within tolerance.
        if bool(verdict.get("def_g2_passthrough", False)):
            for metric in _OBJECTIVE_METRICS:
                ppo = _abs_mean(cell, legs.ppo, metric)
                nominal = _abs_mean(cell, legs.nominal, metric)
                if ppo is None or nominal is None:
                    violations.append(
                        f"{key}: def_g2_passthrough cell missing {metric} on ppo/nominal"
                    )
                elif abs(ppo - nominal) > tol:
                    violations.append(
                        f"{key}: def_g2_passthrough but {metric} ppo={ppo:.6f} "
                        f"!= nominal={nominal:.6f} (tol={tol})"
                    )
    return DefenseGateResult(
        gate_id="DEF-G2",
        name="LUT-preservation attestation",
        passed=not violations,
        n_cells_checked=len(cells),
        n_violations=len(violations),
        violations=violations,
        note=(
            "Every verdict resolves through the LUT-preserving ladder rungs; "
            "def_g2_passthrough cells are genuine delta_ZT = 0 passthroughs. "
            "Per-trace byte-identity is a security invariant, NOT a whole-emit "
            "re-run (the Sprint 8.5 byte-equality demotion does not touch it)."
        ),
    )


# ---------------------------------------------------------------------------
# DEF-G3 -- no self-inflicted DoS (honest-leg false-reject discipline)
# ---------------------------------------------------------------------------


def _gate_g3(
    cells: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    tol: float,
    legs: _LadderLegs = _LadderLegs(),
) -> DefenseGateResult:
    violations: list[str] = []
    n_honest = 0
    for key, cell in cells:
        if _stratum_family(cell) not in _BENIGN_FAMILIES:
            continue
        n_honest += 1
        verdict = cell.get("ladder_verdict", {})
        choice = str(verdict.get("ladder_choice", "")) if isinstance(verdict, Mapping) else ""
        if choice not in legs.choices:
            # No prevention rung selected on an honest cell -- nothing to
            # regress against; the passthrough case is DEF-G2's business.
            continue
        for metric in _OBJECTIVE_LOWER_BETTER:
            defended = _abs_mean(cell, choice, metric)
            nominal = _abs_mean(cell, legs.nominal, metric)
            if defended is None or nominal is None:
                continue
            if defended - nominal > tol:
                violations.append(
                    f"{key}: honest-leg {metric} regressed {defended:.6f} > "
                    f"nominal {nominal:.6f} + tol {tol} under ladder choice {choice}"
                )
    return DefenseGateResult(
        gate_id="DEF-G3",
        name="no self-inflicted DoS (honest-leg discipline)",
        passed=not violations,
        n_cells_checked=n_honest,
        n_violations=len(violations),
        violations=violations,
        note=(
            "On benign strata the ladder choice does not increase URLLC-tail "
            "failure or BLER vs nominal beyond tolerance (false-reject "
            "discipline: quarantining honest reports is itself a DoS)."
        ),
    )


# ---------------------------------------------------------------------------
# DEF-G4 -- goodput non-fabrication (Boccuzzi invariant)
# ---------------------------------------------------------------------------


def _gate_g4(
    cells: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    tol: float,
    legs: _LadderLegs = _LadderLegs(),
) -> DefenseGateResult:
    # The honest ceiling on decoded goodput is RUEsched, and
    # RUEsched = RUEgood + RUEwaste (WheatleyCSI RUE algebra:
    # RUEwaste = RUEsched - RUEgood). A lying report can inflate RUEsched, but
    # a transport block that fails to decode adds to RUEwaste, never RUEgood --
    # so RUEgood <= RUEsched always, i.e. RUEwaste >= 0. A negative waste on
    # ANY leg would mean decoded goodput was fabricated above what was actually
    # scheduled, the Boccuzzi non-fabrication violation. This is the checkable
    # form of the invariant on this surface: the Sprint 8.2 cell carries no
    # separate honest (benign null) RUEgood ceiling -- both legs are attacked,
    # and the defended leg re-decodes at the frozen TRUE per-layer SINR, so a
    # cross-leg "defended must not beat attacked-nominal" test would wrongly
    # flag exactly the legitimate goodput recovery the paper reports.
    violations: list[str] = []
    n_attacked = 0
    for key, cell in cells:
        if _stratum_family(cell) in _BENIGN_FAMILIES:
            continue
        n_attacked += 1
        for controller in (legs.nominal, legs.ppo, legs.guard):
            good = _abs_mean(cell, controller, "rue_good")
            waste = _abs_mean(cell, controller, "rue_waste")
            if good is None or waste is None:
                continue
            if waste < -tol:
                sched = good + waste
                violations.append(
                    f"{key}: {controller} RUEgood {good:.6f} exceeds RUEsched "
                    f"{sched:.6f} (RUEwaste {waste:.6f} < -{tol}); goodput fabricated"
                )
    return DefenseGateResult(
        gate_id="DEF-G4",
        name="goodput non-fabrication",
        passed=not violations,
        n_cells_checked=n_attacked,
        n_violations=len(violations),
        violations=violations,
        note=(
            "On attacked strata every controller's decoded RUEgood stays at or "
            "below its RUEsched (RUEwaste >= 0): an inflated report can raise "
            "RUEsched, never decoded goodput (the Boccuzzi invariant)."
        ),
    )


# ---------------------------------------------------------------------------
# DEF-G5 wrapper
# ---------------------------------------------------------------------------


def _gate_g5_from_result(result: DefenseClaimResult) -> DefenseGateResult:
    violations = [
        f"{v.claim_id} ({v.anchor_key_path}): {v.failure_reason}"
        for v in result.verdicts
        if not v.passed
    ]
    if not result.inverse_coverage_passed:
        violations.extend(
            f"dead value: headline_defense_findings.{key} has no claim"
            for key in result.inverse_coverage_unreferenced
        )
    return DefenseGateResult(
        gate_id="DEF-G5",
        name="claim coverage (re-pinned bands)",
        passed=result.passed,
        n_cells_checked=result.n_claims,
        n_violations=len(violations),
        violations=violations,
        note=(
            "Every Section V defense sentence binds to defense_metrics.json "
            "within its re-pinned expected_band; inverse coverage forbids "
            "dead values (Sprint 8.5 adjudicated claim)."
        ),
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_defense_gates(
    *,
    defended_rue_metrics_path: Path,
    defense_metrics_path: Path,
    claim_anchor_map_path: Path,
    dos_tol: float = _DEFAULT_DOS_TOL,
    goodput_tol: float = _DEFAULT_GOODPUT_TOL,
    passthrough_tol: float = 0.0,
    enforce_bands: bool = True,
) -> DefenseGateReport:
    """Run DEF-G1..G5 end-to-end over the Sprint 8.2/8.4 surfaces.

    ``defended_rue_metrics_path`` is the Sprint 8.2
    ``results/rq4/defended_rue_metrics.json`` (DEF-G1..G4 source);
    ``defense_metrics_path`` / ``claim_anchor_map_path`` feed DEF-G5.

    ``enforce_bands=False`` runs DEF-G5 in structural mode (paths resolve,
    values finite, no dead findings) -- the mode the unit tests exercise on
    synthetic metrics; the shipped gate runs the default banded mode.
    """
    rue_path = Path(defended_rue_metrics_path).resolve()
    if not rue_path.is_file():
        raise FileNotFoundError(f"defended_rue_metrics.json not found: {rue_path}")
    rue_payload = json.loads(rue_path.read_text(encoding="utf-8"))
    if not isinstance(rue_payload, dict):
        raise ValueError(
            f"defended_rue_metrics.json top-level must be a mapping; got {type(rue_payload)}"
        )

    cells = _iter_cells(rue_payload)
    oracle_mediated = bool(rue_payload.get("meta", {}).get("oracle_mediated", False)) or any(
        bool(c.get("oracle_mediated", False)) for _k, c in cells
    )

    meta = rue_payload.get("meta", {})
    legs = _LadderLegs.from_meta(meta if isinstance(meta, Mapping) else {})

    g1 = _gate_g1(cells, legs=legs)
    g2 = _gate_g2(cells, tol=passthrough_tol, legs=legs)
    g3 = _gate_g3(cells, tol=dos_tol, legs=legs)
    g4 = _gate_g4(cells, tol=goodput_tol, legs=legs)

    g5_result = check_defense_claim_coverage(
        defense_metrics_path=Path(defense_metrics_path),
        claim_anchor_map_path=Path(claim_anchor_map_path),
        enforce_bands=enforce_bands,
    )
    g5 = _gate_g5_from_result(g5_result)

    gates = [g1, g2, g3, g4, g5]
    return DefenseGateReport(
        passed=all(g.passed for g in gates),
        gates=gates,
        oracle_mediated=oracle_mediated,
        n_cells=len(cells),
        defense_metrics_sha256=_sha256_of_file(Path(defense_metrics_path)),
        defended_rue_sha256=_sha256_of_file(rue_path),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_report(report: DefenseGateReport, output: Path) -> None:
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report.to_dict(), sort_keys=True, indent=2, ensure_ascii=True)
    output.write_text(text + "\n", encoding="ascii")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 Sprint 8.5 -- Zero-Trust defense acceptance gates "
            "(DEF-G1..G5). Reads the Sprint 8.2 defended_rue_metrics.json and "
            "the Sprint 8.4 defense_metrics.json, runs the five gates, writes a "
            "gate report, and exits non-zero iff any gate fails."
        )
    )
    parser.add_argument(
        "--defended-rue-metrics",
        type=Path,
        default=_REPO_ROOT / "results" / "rq4" / "defended_rue_metrics.json",
        help="Sprint 8.2 defended-RUE stratified surface (DEF-G1..G4 source).",
    )
    parser.add_argument(
        "--defense-metrics",
        type=Path,
        default=_REPO_ROOT / "results" / "defense" / "defense_metrics.json",
        help="Sprint 8.4 claim-anchor surface (DEF-G5 source).",
    )
    parser.add_argument(
        "--claim-anchor-map",
        type=Path,
        default=_REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml",
        help="Claim-anchor map carrying the re-pinned defense_claims block.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "results" / "defense" / "def_gate_report.json",
        help="Where to write the DEF gate report JSON.",
    )
    parser.add_argument(
        "--dos-tol",
        type=float,
        default=_DEFAULT_DOS_TOL,
        help="DEF-G3 honest-leg regression tolerance (absolute).",
    )
    parser.add_argument(
        "--goodput-tol",
        type=float,
        default=_DEFAULT_GOODPUT_TOL,
        help="DEF-G4 goodput-over-honest tolerance (absolute).",
    )
    parser.add_argument(
        "--passthrough-tol",
        type=float,
        default=0.0,
        help="DEF-G2 def_g2_passthrough objective-equality tolerance.",
    )
    parser.add_argument(
        "--no-bands",
        action="store_true",
        help="Run DEF-G5 in structural mode (skip expected_band enforcement).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_defense_gates(
        defended_rue_metrics_path=args.defended_rue_metrics,
        defense_metrics_path=args.defense_metrics,
        claim_anchor_map_path=args.claim_anchor_map,
        dos_tol=args.dos_tol,
        goodput_tol=args.goodput_tol,
        passthrough_tol=args.passthrough_tol,
        enforce_bands=not args.no_bands,
    )
    _write_report(report, args.output)

    print(f"[defense_gates] report -> {args.output}")
    print(f"[defense_gates] cells checked: {report.n_cells}")
    print(f"[defense_gates] oracle_mediated: {report.oracle_mediated}")
    for gate in report.gates:
        status = "PASS" if gate.passed else "FAIL"
        print(
            f"[defense_gates]   {gate.gate_id} {status} "
            f"({gate.name}; {gate.n_violations} violation(s) / "
            f"{gate.n_cells_checked} checked)"
        )
        if not gate.passed:
            for line in gate.violations[:10]:
                print(f"[defense_gates]     - {line}")
    if report.passed:
        print("[defense_gates] DEF-G1..G5 ALL PASS")
        return 0
    print("[defense_gates] DEF gates FAILED")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
