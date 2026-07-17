"""Phase 8 Sprint 8.2 -- defended RUE-family stratified eval driver.

Consumes the Sprint 8.1 resilient-LA surface
(``results/rq3/resilient_la_metrics.json``) and emits the Section V defense
*table* inputs: the per-stratum RUE-family contrast of each defended controller
against the no-defense reference, plus the per-stratum Pareto verdict that
decides which prevention rung the hybrid ladder selects in that cell
(OFFLINE_DEFENSE.md Sprint 8.2 + Sec. 12).

Why this driver consumes the 8.1 surface instead of re-replaying
-----------------------------------------------------------------
The RUE of the *defended* controllers is produced by the Sprint 8.1 replay
(the env / hard-guard re-decode at the frozen true per-layer SINR); it is not a
column of the frozen release, so ``attacks/impact/rue_emitter.py`` -- which
computes per-cell RUE straight from the release's paired honest-vs-attacked
legs -- cannot supply it. Sprint 8.1 already emitted, per cell and per
controller, the seed-aligned ``rue_good`` / ``rue_waste`` / ``empirical_bler``
/ ``urllc_deadline_miss_p99`` per-seed vectors. Sprint 8.2 therefore reuses the
*contrast + paired-bootstrap machinery* (:func:`metrics.paired_bootstrap.paired_bootstrap_ci`,
the same primitive ``rue_emitter`` uses, and the directional-contrast shape of
``rue_emitter.DirectionalContrast``) over those frozen per-seed vectors, rather
than standing up a parallel replay (OFFLINE_DEFENSE.md Sec. 1: "Do not create
parallel infrastructure"). The whole driver is torch-free / gymnasium-free /
release-free: it is a deterministic post-process of a frozen JSON.

What it emits
-------------
``results/rq4/defended_rue_metrics.json``: per source cell (stratified by
``channel x attack_family x strength x baseline_controller x traffic_profile``,
never pooled),

* ``absolute`` -- the passthrough ``{mean, ci_lower, ci_upper}`` for each
  controller on the table + Pareto-objective metrics (``empirical_bler``,
  ``rue_waste``, ``rue_good``, ``urllc_deadline_miss_p99``), so the cell is
  self-contained and the DEF gates / table builder need no second file;
* ``contrasts`` -- for each defended controller vs the nominal (no-defense)
  leg, the **paired per-seed** RUE contrasts, each a 5000-resample 0.95
  paired-bootstrap block:

    ``rue_waste_reduction = RUEwaste(nominal, attacked) - RUEwaste(defended, attacked)``
    (positive => the defense reduces wasted scheduled resource), and

    ``delta_rue_good_vs_nominal = RUEgood(defended, attacked) - RUEgood(nominal, attacked)``
    (positive => the defense recovers decoded goodput above the no-defense
    reference).

  Both legs here are *attacked*; the contrast isolates the controller. This
  sign convention is the "defense recovers X above no-defense" reading of
  OFFLINE_DEFENSE.md Sec. 12 ("RUEgood +0.07 to +0.21 over hard_guard"). It is
  deliberately distinct from the paper's canonical ``delta_rue_good = honest -
  test`` (attack-impact framing, ``metrics.rue.delta_rue_good``): here neither
  leg is honest, so the field is named ``delta_rue_good_vs_nominal`` to avoid
  conflation, and the sign is documented in the emitted ``meta``.

* ``ladder_verdict`` -- the per-stratum Pareto verdict of the two prevention
  rungs on the ``(empirical_bler, urllc_deadline_miss_p99, rue_good)`` objective
  (BLER lower better, p99 URLLC-miss lower better, RUEgood higher better). The
  ladder picks the learned residual only where it strictly dominates the guard;
  otherwise it defers to the verifier-gated ``hard_guard`` quarantine rung
  (OFFLINE_DEFENSE.md Sec. 12). A ``def_g2_passthrough`` flag marks cells where
  the PPO leg equals the nominal leg within tolerance (the ``delta_ZT = 0``
  byte-passthrough strata; DEF-G2).

The top-level ``ladder_summary`` reports **counts of per-cell verdicts**, never
a metric averaged across cells -- a single pooled RUE number is a bug, not a
result (OFFLINE_DEFENSE.md Sec. 9.4). ``oracle_mediated`` is propagated from
every source cell so the Foresight online run has a concrete diff target.

Scope discipline (do not overclaim the offline harness)
-------------------------------------------------------
This driver reports the same units as the attack section, per stratum, from a
frozen surface. It makes no wall-clock, online, or pooled claim. The verifier
evidence is oracle-mediated on the v1 release (``oracle_mediated: true``); the
learned residual's fading-strata deficit is a dataset-scope boundary, not a
tuning result (OFFLINE_DEFENSE.md Sec. 11 / Sec. 12). The DEF-G1..G5 gates land
in Sprint 8.5; this driver produces the gate-bindable RUE surface they consume.

Usage
-----
``python scripts/07_eval_rue.py --source results/rq3/resilient_la_metrics.json
[--output results/rq4] [--defended-controllers hard_guard full_ppo_zt_la]
[--nominal-controller nominal_no_defense] [--dominance-tol 0.0] [--dry-run]``.

The pure aggregate core (:func:`defended_rue_cell`, :func:`ladder_verdict`,
:func:`paired_contrast`) unit-tests on synthetic source cells with no release,
checkpoint, or heavy dependency (the Sprint 8.2 DoD).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# -- repo root + src/ on path so metrics.paired_bootstrap imports without an
# -- editable install. Mirrors scripts/06_eval_resilient_la.py. --------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from metrics.paired_bootstrap import paired_bootstrap_ci

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"
_DEFAULT_SOURCE_NAME = "resilient_la_metrics.json"
_DEFAULT_OUTPUT_NAME = "defended_rue_metrics.json"
_METRIC_PRECISION = 8
_BOOTSTRAP_RESAMPLES = 5000
_CI_LEVEL = 0.95

#: The no-defense reference leg every contrast is taken against.
_NOMINAL_CONTROLLER = "nominal_no_defense"

#: The two prevention rungs whose per-stratum Pareto competence the hybrid
#: ladder arbitrates (OFFLINE_DEFENSE.md Sec. 12).
_PPO_CONTROLLER = "full_ppo_zt_la"
_HARD_GUARD_CONTROLLER = "hard_guard"

_DEFAULT_DEFENDED_CONTROLLERS: tuple[str, ...] = (_HARD_GUARD_CONTROLLER, _PPO_CONTROLLER)

#: Metrics passed through verbatim (mean + CI) into the ``absolute`` block so
#: the emitted cell is self-contained for the table and the DEF gates. Union of
#: the table columns and the Pareto objective.
_ABSOLUTE_METRICS: tuple[str, ...] = (
    "empirical_bler",
    "rue_waste",
    "rue_good",
    "urllc_deadline_miss_p99",
)

#: The Pareto-dominance objective (metric -> "min" | "max"). BLER and the p99
#: URLLC deadline-miss are minimized; goodput RUE is maximized. This is the
#: exact triple RL_OPTIMIZATION.md Sec. 3 / Sec. 7 adjudicates the ladder on.
_OBJECTIVE: tuple[tuple[str, str], ...] = (
    ("empirical_bler", "min"),
    ("urllc_deadline_miss_p99", "min"),
    ("rue_good", "max"),
)

#: Bootstrap RNG namespace, distinct from the Sprint-8.1 stream so a defended
#: RUE contrast never collides with a resilient-LA metric bootstrap.
_RNG_NAMESPACE = "rq4_defended_rue"

_VERDICT_PPO = "ppo_dominant"
_VERDICT_GUARD = "hard_guard_dominant"
_VERDICT_TIE = "tie"
_VERDICT_NA = "na"

_SCOPE_NOTE = (
    "Offline, frozen-release replay; verifier evidence is oracle-mediated on "
    "the Wheatley-CSI v1 release (oracle_mediated: true). Reported per stratum "
    "in the attack section's units; no pooled metric is averaged across cells "
    "and no wall-clock or online claim is made (OFFLINE_DEFENSE.md Sec. 9, 11, "
    "12). The learned residual's frequency-selective-fading deficit is a "
    "dataset-scope boundary, not a tuning result; the hybrid ladder defers to "
    "the verifier-gated hard_guard on those strata."
)


class DriverError(RuntimeError):
    """Fail-loud driver error (bad source JSON, LFS pointer, unknown axis)."""


# ---------------------------------------------------------------------------
# Small deterministic helpers (mirror scripts/06_eval_resilient_la.py)
# ---------------------------------------------------------------------------


def _git_commit_hash() -> str:
    """Best-effort short-circuited git commit for the emit summary."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def _round(value: float, precision: int = _METRIC_PRECISION) -> float:
    """Round to fixed precision; NaN passes through (byte-stable JSON)."""
    v = float(value)
    return v if v != v else round(v, precision)


def _stable_seed(*parts: str) -> int:
    """Byte-stable 31-bit seed from a ``:``-joined tag (bootstrap streams)."""
    h = hashlib.sha256(":".join(parts).encode("ascii")).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Source-surface loading (fail loud on the LFS-pointer trap)
# ---------------------------------------------------------------------------

_LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"


def load_source_metrics(path: Path) -> dict[str, Any]:
    """Load and shape-check the Sprint 8.1 ``resilient_la_metrics.json``.

    Raises :class:`DriverError` with actionable remediation when the file is an
    unresolved Git-LFS pointer (the frozen surfaces are LFS-tracked, so a
    checkout without ``git lfs pull`` yields a 3-line pointer, not the metrics)
    or when the top-level ``cells`` block is missing.
    """
    if not path.is_file():
        raise DriverError(
            f"source metrics not found: {path}\n"
            "  Run scripts/06_eval_resilient_la.py to emit the Sprint 8.1 surface."
        )
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith(_LFS_POINTER_PREFIX):
        raise DriverError(
            f"{path} is an unresolved Git-LFS pointer, not the metrics JSON.\n"
            "  Run `git lfs pull` (or point --source at a materialized "
            "resilient_la_metrics.json) before the RUE contrast eval."
        )
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DriverError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or "cells" not in payload:
        raise DriverError(f"{path}: missing top-level 'cells' block; not a Sprint 8.1 surface.")
    return payload


# ---------------------------------------------------------------------------
# Pure contrast + verdict core (torch-free; unit-testable -- Sprint 8.2 DoD)
# ---------------------------------------------------------------------------


def _per_seed(block: Mapping[str, Any]) -> list[float]:
    """Extract a controller metric block's per-seed vector as a float list."""
    return [float(v) for v in block.get("per_seed", [])]


def _mean_of(block: Mapping[str, Any]) -> float:
    """Extract a controller metric block's mean (already computed by 8.1)."""
    return float(block.get("mean", float("nan")))


def paired_contrast(
    defended_per_seed: Sequence[float],
    nominal_per_seed: Sequence[float],
    *,
    mode: str,
) -> list[float]:
    """One RUE contrast's per-seed vector (paired: same seed index, same cell).

    ``mode="waste_reduction"`` -> ``nominal - defended`` (positive = the defense
    reduces wasted scheduled resource). ``mode="delta_good"`` -> ``defended -
    nominal`` (positive = the defense recovers decoded goodput). The two input
    vectors are the same cell's seed-aligned per-seed lists, so element ``i`` is
    the same paired shard under the two controllers.

    A pair with a NaN on either leg yields a NaN entry (the record is preserved;
    the bootstrap block drops it, matching the Sprint 8.1 discipline). Length
    mismatch is a hard error -- the two controllers must share the cell's seeds.
    """
    d = np.asarray(list(defended_per_seed), dtype=np.float64)
    n = np.asarray(list(nominal_per_seed), dtype=np.float64)
    if d.shape != n.shape:
        raise DriverError(
            f"paired_contrast length mismatch: defended n={d.shape[0]} vs "
            f"nominal n={n.shape[0]}; the two controllers must share cell seeds."
        )
    if mode == "waste_reduction":
        diff = n - d
    elif mode == "delta_good":
        diff = d - n
    else:
        raise DriverError(f"unknown contrast mode {mode!r}; expected waste_reduction|delta_good.")
    return [float(v) for v in diff.tolist()]


def _contrast_block(
    per_seed: Sequence[float],
    *,
    rng_seed: int,
    precision: int = _METRIC_PRECISION,
) -> dict[str, Any]:
    """One contrast's ``{mean, ci_lower, ci_upper, per_seed}`` bootstrap block.

    NaN pairs are dropped before bootstrapping (a metric undefined on a shard
    does not poison the cell mean); the full per-seed vector is preserved in the
    record. An all-NaN / empty vector yields a NaN block.
    """
    arr = np.asarray(list(per_seed), dtype=np.float64)
    finite = arr[~np.isnan(arr)]
    ci = paired_bootstrap_ci(
        finite,
        n_resamples=_BOOTSTRAP_RESAMPLES,
        ci_level=_CI_LEVEL,
        rng_seed=rng_seed,
    )
    return {
        "mean": _round(ci.mean, precision),
        "ci_lower": _round(ci.lower, precision),
        "ci_upper": _round(ci.upper, precision),
        "per_seed": [_round(v, precision) for v in arr.tolist()],
    }


def _absolute_block(
    block: Mapping[str, Any], *, precision: int = _METRIC_PRECISION
) -> dict[str, Any]:
    """Passthrough ``{mean, ci_lower, ci_upper}`` for a source metric block.

    Re-rounds through :func:`_round` so the emitted value is byte-stable at this
    driver's precision regardless of the source's; the per-seed vector is not
    duplicated here (it lives in the source and, for contrasts, in the contrast
    block).
    """
    return {
        "mean": _round(_mean_of(block), precision),
        "ci_lower": _round(float(block.get("ci_lower", float("nan"))), precision),
        "ci_upper": _round(float(block.get("ci_upper", float("nan"))), precision),
    }


def _objective_means(controller_block: Mapping[str, Any]) -> dict[str, float] | None:
    """The three objective means for one controller, or ``None`` if any is NaN.

    A NaN on any objective axis makes the cell incomparable (the verdict is
    ``na``); returning ``None`` lets the caller flag that cleanly rather than
    silently ranking against a NaN.
    """
    means: dict[str, float] = {}
    for metric, _direction in _OBJECTIVE:
        block = controller_block.get(metric)
        if not isinstance(block, Mapping):
            return None
        value = _mean_of(block)
        if value != value:  # NaN
            return None
        means[metric] = value
    return means


def _worse_axes(a: Mapping[str, float], b: Mapping[str, float], *, tol: float) -> list[str]:
    """Objective axes on which ``a`` is worse than ``b`` beyond ``tol``.

    For a minimized metric, ``a`` is worse when ``a > b + tol``; for a maximized
    metric, when ``a < b - tol``. An empty list means ``a`` is no worse than
    ``b`` on any axis (within tolerance) -- the precondition for ``a`` to
    dominate ``b``.
    """
    out: list[str] = []
    for metric, direction in _OBJECTIVE:
        av, bv = a[metric], b[metric]
        if (direction == "min" and av > bv + tol) or (direction == "max" and av < bv - tol):
            out.append(metric)
    return out


def ladder_verdict(
    controllers: Mapping[str, Mapping[str, Any]],
    *,
    tol: float,
    ppo_controller: str = _PPO_CONTROLLER,
    guard_controller: str = _HARD_GUARD_CONTROLLER,
    nominal_controller: str = _NOMINAL_CONTROLLER,
) -> dict[str, Any]:
    """Per-stratum Pareto verdict for the two prevention rungs.

    Compares the learned residual (``ppo_controller``) against the quarantine
    guard (``guard_controller``) on the ``(BLER, p99 URLLC-miss, RUEgood)``
    objective, and picks the ladder's controller for the cell: the learned
    residual only where it strictly dominates, otherwise the safe guard rung
    (OFFLINE_DEFENSE.md Sec. 12). ``def_g2_passthrough`` marks cells where the
    PPO leg equals the nominal leg within ``tol`` on every objective axis (the
    ``delta_ZT = 0`` byte-passthrough strata; DEF-G2). When either prevention
    rung is absent or carries a NaN objective, the verdict is ``na`` with a
    machine-readable ``reason``.
    """
    objective = [m for m, _d in _OBJECTIVE]
    ppo = controllers.get(ppo_controller)
    guard = controllers.get(guard_controller)
    if not isinstance(ppo, Mapping) or not isinstance(guard, Mapping):
        return {
            "objective": objective,
            "verdict": _VERDICT_NA,
            "ladder_choice": _VERDICT_NA,
            "def_g2_passthrough": False,
            "tol": _round(float(tol)),
            "ppo_worse_axes": [],
            "hard_guard_worse_axes": [],
            "reason": "prevention rung missing (need both ppo and hard_guard)",
        }
    ppo_means = _objective_means(ppo)
    guard_means = _objective_means(guard)
    if ppo_means is None or guard_means is None:
        return {
            "objective": objective,
            "verdict": _VERDICT_NA,
            "ladder_choice": _VERDICT_NA,
            "def_g2_passthrough": False,
            "tol": _round(float(tol)),
            "ppo_worse_axes": [],
            "hard_guard_worse_axes": [],
            "reason": "nan objective on a prevention rung",
        }
    # ``ppo_worse_axes`` are the axes blocking a PPO win; ``hard_guard_worse_axes``
    # block a hard-guard win. Emitting both makes every tie self-explanatory (which
    # marginal axis costs the dominance) and lets a reviewer recompute the verdict
    # at any tolerance from the ``absolute`` block alone.
    ppo_worse = _worse_axes(ppo_means, guard_means, tol=tol)
    guard_worse = _worse_axes(guard_means, ppo_means, tol=tol)
    if not ppo_worse and guard_worse:
        verdict = _VERDICT_PPO
        choice = ppo_controller
    elif not guard_worse and ppo_worse:
        verdict = _VERDICT_GUARD
        choice = guard_controller
    else:
        # Both have a worse axis (incomparable) or neither does (equal within
        # tol): a tie. The ladder defers to the safe quarantine rung.
        verdict = _VERDICT_TIE
        choice = guard_controller

    passthrough = False
    nominal = controllers.get(nominal_controller)
    if isinstance(nominal, Mapping):
        nominal_means = _objective_means(nominal)
        if nominal_means is not None:
            passthrough = all(abs(ppo_means[m] - nominal_means[m]) <= tol for m, _d in _OBJECTIVE)
    return {
        "objective": objective,
        "verdict": verdict,
        "ladder_choice": choice,
        "def_g2_passthrough": bool(passthrough),
        "tol": _round(float(tol)),
        "ppo_worse_axes": ppo_worse,
        "hard_guard_worse_axes": guard_worse,
        "reason": "",
    }


def defended_rue_cell(
    *,
    cell_key: str,
    source_cell: Mapping[str, Any],
    defended_controllers: Sequence[str],
    nominal_controller: str = _NOMINAL_CONTROLLER,
    dominance_tol: float = 0.0,
    precision: int = _METRIC_PRECISION,
    ppo_controller: str = _PPO_CONTROLLER,
    guard_controller: str = _HARD_GUARD_CONTROLLER,
) -> dict[str, Any]:
    """Build one Sprint 8.2 defended-RUE cell from a Sprint 8.1 source cell.

    Emits the ``absolute`` passthrough block per controller, the ``contrasts``
    block (defended vs nominal, paired per-seed, bootstrapped) per defended
    controller present, and the ``ladder_verdict``. ``n_seeds`` / ``seeds`` /
    ``below_floor`` / ``oracle_mediated`` are propagated from the source cell.

    A defended controller absent from the source cell is skipped (never
    fabricated); the nominal controller absent is a hard error, since every
    contrast is taken against it.
    """
    controllers = source_cell.get("controllers", {})
    if not isinstance(controllers, Mapping):
        raise DriverError(f"cell {cell_key!r}: source 'controllers' block is not a mapping.")
    nominal = controllers.get(nominal_controller)
    if not isinstance(nominal, Mapping):
        raise DriverError(
            f"cell {cell_key!r}: nominal leg {nominal_controller!r} missing; "
            "cannot form defended-vs-nominal contrasts."
        )

    absolute: dict[str, Any] = {}
    for name in sorted(controllers):
        block = controllers[name]
        absolute[name] = {
            metric: _absolute_block(block[metric], precision=precision)
            for metric in _ABSOLUTE_METRICS
            if isinstance(block.get(metric), Mapping)
        }

    contrasts: dict[str, Any] = {}
    for name in defended_controllers:
        block = controllers.get(name)
        if not isinstance(block, Mapping):
            continue
        good = paired_contrast(
            _per_seed(block.get("rue_good", {})),
            _per_seed(nominal.get("rue_good", {})),
            mode="delta_good",
        )
        waste = paired_contrast(
            _per_seed(block.get("rue_waste", {})),
            _per_seed(nominal.get("rue_waste", {})),
            mode="waste_reduction",
        )
        contrasts[name] = {
            "delta_rue_good_vs_nominal": _contrast_block(
                good,
                rng_seed=_stable_seed(_RNG_NAMESPACE, cell_key, name, "delta_good"),
                precision=precision,
            ),
            "rue_waste_reduction": _contrast_block(
                waste,
                rng_seed=_stable_seed(_RNG_NAMESPACE, cell_key, name, "waste_reduction"),
                precision=precision,
            ),
        }

    verdict = ladder_verdict(
        controllers,
        tol=float(dominance_tol),
        ppo_controller=ppo_controller,
        guard_controller=guard_controller,
        nominal_controller=nominal_controller,
    )

    return {
        "stratum": dict(source_cell.get("stratum", {})),
        "n_seeds": int(source_cell.get("n_seeds", 0)),
        "seeds": [int(s) for s in source_cell.get("seeds", [])],
        "below_floor": bool(source_cell.get("below_floor", False)),
        "oracle_mediated": bool(source_cell.get("oracle_mediated", False)),
        "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "ci_level": _round(_CI_LEVEL, precision),
        "absolute": absolute,
        "contrasts": contrasts,
        "ladder_verdict": verdict,
    }


def ladder_summary(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Roll up per-cell verdicts into COUNTS (never a pooled metric mean).

    Reports how many strata each verdict / ladder-choice covers, plus the count
    of DEF-G2 passthrough strata. This is the honest hybrid-ladder headline
    (OFFLINE_DEFENSE.md Sec. 12): a distribution of per-stratum verdicts, not a
    single averaged RUE number (which Sec. 9.4 forbids).
    """
    verdict_counts: dict[str, int] = {
        _VERDICT_PPO: 0,
        _VERDICT_GUARD: 0,
        _VERDICT_TIE: 0,
        _VERDICT_NA: 0,
    }
    choice_counts: dict[str, int] = {}
    n_passthrough = 0
    for cell in cells.values():
        v = cell.get("ladder_verdict", {})
        verdict = str(v.get("verdict", _VERDICT_NA))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        choice = str(v.get("ladder_choice", _VERDICT_NA))
        choice_counts[choice] = choice_counts.get(choice, 0) + 1
        if bool(v.get("def_g2_passthrough", False)):
            n_passthrough += 1
    return {
        "n_cells": len(cells),
        "objective": [m for m, _d in _OBJECTIVE],
        "verdict_counts": verdict_counts,
        "ladder_choice_counts": choice_counts,
        "n_def_g2_passthrough": n_passthrough,
        "note": (
            "Per-stratum verdict counts. No RUE metric is averaged across cells "
            "(OFFLINE_DEFENSE.md Sec. 9.4); the defended leg in each cell is the "
            "ladder_choice, and the paper narrative is the hybrid ladder (Sec. 12)."
        ),
    }


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 Sprint 8.2 defended RUE-family stratified eval. Consumes the "
            "Sprint 8.1 resilient_la_metrics.json and emits results/rq4/"
            "defended_rue_metrics.json: per-stratum RUEwaste_reduction and "
            "delta_rue_good_vs_nominal contrasts plus the per-stratum Pareto "
            "ladder verdict (the Section V defense-table inputs)."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=_REPO_ROOT / "results" / "rq3" / _DEFAULT_SOURCE_NAME,
        help=(
            "Sprint 8.1 resilient_la_metrics.json to contrast. Defaults to "
            f"results/rq3/{_DEFAULT_SOURCE_NAME}."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output dir for the metrics JSON + emit_summary.json. Defaults to results/rq4/.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=_DEFAULT_OUTPUT_NAME,
        help=f"Metrics JSON filename. Defaults to {_DEFAULT_OUTPUT_NAME}.",
    )
    parser.add_argument(
        "--nominal-controller",
        type=str,
        default=_NOMINAL_CONTROLLER,
        help="No-defense reference leg every contrast is taken against.",
    )
    parser.add_argument(
        "--defended-controllers",
        nargs="+",
        default=list(_DEFAULT_DEFENDED_CONTROLLERS),
        help="Defended controllers to contrast vs nominal. Defaults to hard_guard full_ppo_zt_la.",
    )
    parser.add_argument(
        "--ppo-controller",
        type=str,
        default=_PPO_CONTROLLER,
        help=(
            "Leg name of the learned-residual rung the per-cell ladder verdict "
            "adjudicates (default full_ppo_zt_la, the Phase-8 payload name; "
            "Sprint R3.4 prose-named payloads pass full_ppo_zt_la_fch). "
            "Stamped into meta.ppo_controller so the DEF gates resolve the "
            "same rung."
        ),
    )
    parser.add_argument(
        "--guard-controller",
        type=str,
        default=_HARD_GUARD_CONTROLLER,
        help="Leg name of the quarantine rung (default hard_guard); stamped into meta.",
    )
    parser.add_argument(
        "--dominance-tol",
        type=float,
        default=0.0,
        help=(
            "Absolute tolerance on the objective means for the Pareto verdict. "
            "A difference within tol counts as a tie (guards against ranking on "
            "bootstrap noise / floating drift). Defaults to 0.0 (strict on means)."
        ),
    )
    parser.add_argument(
        "--dataset-short-sha",
        type=str,
        default=_DEFAULT_DATASET_SHORT_SHA,
        help=f"Expected frozen-release short SHA. Defaults to {_DEFAULT_DATASET_SHORT_SHA}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load + shape-check the source and write emit_summary.json only; no contrast eval.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Provenance summary
# ---------------------------------------------------------------------------


def _resolve_output_dir(output: Path | None) -> Path:
    return output if output is not None else _REPO_ROOT / "results" / "rq4"


def _build_summary(
    *,
    args: argparse.Namespace,
    source_meta: Mapping[str, Any],
    n_cells: int,
    oracle_mediated: bool | None,
    wall_clock_s: float,
) -> dict[str, Any]:
    return {
        "task": "defended_rue_eval",
        "phase": 8,
        "sprint": "8.2",
        "source": str(args.source),
        "source_sprint": str(source_meta.get("sprint", "unknown")),
        "nominal_controller": args.nominal_controller,
        "defended_controllers": list(args.defended_controllers),
        "dominance_tol": _round(float(args.dominance_tol)),
        "dataset_short_sha": args.dataset_short_sha,
        "dry_run": bool(args.dry_run),
        "git_commit": _git_commit_hash(),
        "n_cells": int(n_cells),
        "oracle_mediated": oracle_mediated,
        "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "ci_level": _round(_CI_LEVEL),
        "objective": [m for m, _d in _OBJECTIVE],
        "stratify_by": list(source_meta.get("stratify_by", [])),
        "wall_clock_s": _round(wall_clock_s, 3),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.time()

    payload = load_source_metrics(args.source)
    source_cells = payload.get("cells", {})
    source_meta = payload.get("meta", {})
    output_dir = _resolve_output_dir(args.output)

    if args.dry_run:
        summary = _build_summary(
            args=args,
            source_meta=source_meta,
            n_cells=len(source_cells),
            oracle_mediated=source_meta.get("oracle_mediated"),
            wall_clock_s=time.time() - started,
        )
        _write_json(output_dir / "emit_summary.json", summary)
        print(f"[dry-run] source has {len(source_cells)} cells; no contrast eval performed.")
        return 0

    emitted_cells: dict[str, Any] = {}
    any_oracle = False
    for cell_key in sorted(source_cells):
        cell = defended_rue_cell(
            cell_key=cell_key,
            source_cell=source_cells[cell_key],
            defended_controllers=args.defended_controllers,
            nominal_controller=args.nominal_controller,
            dominance_tol=float(args.dominance_tol),
            ppo_controller=args.ppo_controller,
            guard_controller=args.guard_controller,
        )
        any_oracle = any_oracle or bool(cell["oracle_mediated"])
        emitted_cells[cell_key] = cell

    summary_block = ladder_summary(emitted_cells)
    out_payload = {
        "cells": emitted_cells,
        "ladder_summary": summary_block,
        "meta": {
            "phase": 8,
            "sprint": "8.2",
            "task": "defended_rue_eval",
            "source": str(args.source),
            "source_sprint": str(source_meta.get("sprint", "unknown")),
            "nominal_controller": args.nominal_controller,
            "ppo_controller": args.ppo_controller,
            "guard_controller": args.guard_controller,
            "defended_controllers": list(args.defended_controllers),
            "dominance_tol": _round(float(args.dominance_tol)),
            "objective": [m for m, _d in _OBJECTIVE],
            "contrast_sign_convention": {
                "rue_waste_reduction": (
                    "nominal_attacked - defended_attacked (positive = less waste)"
                ),
                "delta_rue_good_vs_nominal": (
                    "defended_attacked - nominal_attacked (positive = recovered goodput); "
                    "distinct from paper delta_rue_good = honest - test"
                ),
            },
            "stratify_by": list(source_meta.get("stratify_by", [])),
            "theta_trust": source_meta.get("theta_trust"),
            "tau": source_meta.get("tau"),
            "oracle_mediated": bool(any_oracle),
            "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
            "ci_level": _round(_CI_LEVEL),
            "dataset_short_sha": args.dataset_short_sha,
            "scope_note": _SCOPE_NOTE,
        },
    }
    metrics_path = _write_json(output_dir / args.output_name, out_payload)

    summary = _build_summary(
        args=args,
        source_meta=source_meta,
        n_cells=len(emitted_cells),
        oracle_mediated=bool(any_oracle),
        wall_clock_s=time.time() - started,
    )
    _write_json(output_dir / "emit_summary.json", summary)

    vc = summary_block["verdict_counts"]
    print(
        f"wrote {metrics_path} ({len(emitted_cells)} cells; "
        f"ppo_dominant={vc.get(_VERDICT_PPO, 0)}, "
        f"hard_guard_dominant={vc.get(_VERDICT_GUARD, 0)}, "
        f"tie={vc.get(_VERDICT_TIE, 0)}, na={vc.get(_VERDICT_NA, 0)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
