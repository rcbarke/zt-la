"""Phase 6 Sprint 6.3 -- RQ2 defense-gate attestation over detection_metrics.json.

Mirrors the ASR gate structure (``validate_asr.sh`` G-gates) for the
Zero-Trust CSI Verifier's stratified offline evaluation
(``OFFLINE_DEFENSE.md`` Sprint 6.3). The orchestrator is
``scripts/infra/validate_defense.sh``; this module is the gate library
plus a small CLI (``python -m validation.detection_gates``), the same
split of responsibilities as ``validate_asr.sh`` +
:mod:`validation.claim_coverage`.

Gates
-----
* **RQ2-G1 (schema / finiteness).** Every stratified cell and the
  diagnostic-pooled cell resolve to finite scalars or an explicit
  ``nan`` + ``insufficient_n`` flag; no ``None`` / ``"n/a"`` leaks.
  A ``nan`` with ``insufficient_n: false`` is accepted only where the
  Sprint-6.1 metric is *structurally undefined*: ROC-AUC / PR-AUC on a
  single-class cell (``n_positive == 0`` or ``n_negative == 0``).
* **RQ2-G1b (label coverage).** Every non-benign attack family present
  in the stratified cells contributes at least one positive-labeled
  slot at nonzero strength. This is the gate that catches the
  harq_tamper label-integrity failure mode (``is_attacked`` is a
  CSI-side flag and never fires for HARQ tampering; the authority-
  gating label must union in ``harq_tampered``).
* **RQ2-G2 (ablation directionality).** On the diagnostic-pooled view,
  ``full_fusion`` false-accept / false-reject is no worse than the best
  single-stream ablation (per-seed differences, paired-bootstrap CI,
  the same directional criterion the ASR gate (b) uses: the CI bound of
  the required sign). The per-family displaced-surface story is
  enforced as directional contrasts (e.g. ``reported_only`` misses the
  ``harq_tamper`` / ``spatial_ri`` surfaces relative to ``full_fusion``).
* **RQ2-G3 (targeted-tail integrity).** ``targeted_tail_miss_rate`` is
  computed on event-window slots only (``n == n_targeted_tail_events``
  per cell); events appear only in the configured event-bearing
  families; events never exceed positives; the pooled event count
  equals the per-cell sum; and when the frozen calibration recorded a
  ``targeted_tail_predicate_k``, the pooled event density falls inside
  the configured per-k band.
* **RQ2-G4 (oracle provenance).** Every ``(ablation, seed)`` block and
  every cell carries ``oracle_mediated`` equal to the single source of
  truth :func:`verifier.ablations.is_oracle_mediated`, so the Foresight
  cuSense online run has a concrete per-cell diff target.
* **RQ2-CLAIMS (detection claim anchors).** Every entry under
  ``detection_claims:`` in the gate map resolves to a finite scalar (or
  non-empty container) in the live ``detection_metrics.json``, with
  optional ``expected_band`` enforcement. Anchor paths may carry
  ``<ablation>`` / ``<split>`` / ``<seed>`` template tokens that expand
  across the emitted grid, so a claim written once holds across the
  Phase-6 hyperparameter-tuning sweeps (the "tuning is YAML" mandate).

Determinism
-----------
Fixed bootstrap seeds per contrast (configured in the gate map), sorted
emission, rounded floats, and no timestamps in the report body, so two
gate runs over the same inputs produce a byte-identical
``rq2_gate_report.json``. The byte-equality re-run of the *eval driver*
itself is orchestrated by ``validate_defense.sh``, not here.

Purity
------
Torch-free and Sionna-free. Lazy ``yaml`` import (same convention as
:mod:`validation.claim_coverage`); numpy enters only through
:func:`metrics.paired_bootstrap.paired_bootstrap_ci`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metrics.paired_bootstrap import paired_bootstrap_ci
from validation.claim_coverage import resolve_anchor_path
from verifier.ablations import ABLATION_ALIASES, FEATURE_ABLATIONS, is_oracle_mediated

__all__ = [
    "DEFAULT_DETECTION_METRICS_PATH",
    "DEFAULT_GATE_MAP_PATH",
    "DEFAULT_GATE_REPORT_NAME",
    "GateError",
    "GateVerdict",
    "RQ2GateReport",
    "gate_g1_finiteness",
    "gate_g1b_label_coverage",
    "gate_g2_ablation_directionality",
    "gate_g3_targeted_tail_integrity",
    "gate_g4_oracle_provenance",
    "gate_rq2_claims",
    "load_detection_metrics",
    "load_gate_map",
    "main",
    "run_rq2_gates",
]

DEFAULT_DETECTION_METRICS_PATH: Path = Path("results/rq2/detection_metrics.json")
DEFAULT_GATE_MAP_PATH: Path = Path("configs/paper/detection_gate_map.yaml")
DEFAULT_GATE_REPORT_NAME: str = "rq2_gate_report.json"

_REPORT_PRECISION = 8
_MAX_REPORTED_FAILURES_DEFAULT = 25

#: The eight Sprint-6.1 KPI blocks every cell must carry.
_METRIC_KEYS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "false_accept_rate",
    "false_reject_rate",
    "detection_delay_slots",
    "undetected_episode_fraction",
    "expected_calibration_error",
    "targeted_tail_miss_rate",
)

#: KPIs whose CI is the closed-form Wilson interval (finite whenever the
#: value is finite, even on the bootstrap-suppressed pooled cell).
_PROPORTION_METRICS: frozenset[str] = frozenset(
    {
        "false_accept_rate",
        "false_reject_rate",
        "undetected_episode_fraction",
        "targeted_tail_miss_rate",
    }
)

#: KPIs that are structurally undefined (nan with ``insufficient_n:
#: false``) on a single-class cell.
_SINGLE_CLASS_NAN_OK: frozenset[str] = frozenset({"roc_auc", "pr_auc"})


class GateError(RuntimeError):
    """A gate run could not resolve its inputs (missing file / bad schema)."""


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateVerdict:
    """One gate's verdict.

    ``failures`` is capped at the gate map's ``max_reported_failures``
    (the full count survives in ``n_failed``). ``skipped`` marks a gate
    whose preconditions were absent (e.g. a displaced-surface contrast
    whose family has no finite cells yet); a skipped gate does not block
    the composite pass but is surfaced loudly in the report.
    """

    gate_id: str
    passed: bool
    n_checked: int
    n_failed: int
    failures: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    skipped: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "passed": bool(self.passed),
            "skipped": bool(self.skipped),
            "n_checked": int(self.n_checked),
            "n_failed": int(self.n_failed),
            "failures": list(self.failures),
            "notes": list(self.notes),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RQ2GateReport:
    """Composite Sprint-6.3 result. ``passed`` is the AND over non-skipped gates."""

    passed: bool
    verdicts: tuple[GateVerdict, ...]
    detection_metrics_path: str
    gate_map_path: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": "rq2_defense_gates",
            "phase": 6,
            "sprint": "6.3",
            "passed": bool(self.passed),
            "detection_metrics": self.detection_metrics_path,
            "gate_map": self.gate_map_path,
            "gates": {v.gate_id: v.as_dict() for v in self.verdicts},
        }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_detection_metrics(path: Path) -> dict[str, Any]:
    """Load the Sprint-6.2 ``detection_metrics.json`` emit (nan-tolerant)."""
    path = Path(path)
    if not path.is_file():
        raise GateError(
            f"detection_metrics.json not found: {path}\n"
            "  Run scripts/04_eval_detection.py first (Sprint 6.2)."
        )
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:64]
    except OSError as exc:
        raise GateError(f"unreadable detection metrics JSON {path}: {exc}") from exc
    if head.startswith("version https://git-lfs.github.com/"):
        raise GateError(
            f"{path} is a git-LFS pointer, not the emitted metrics.\n"
            "  Fetch it (git lfs pull) or point --detection-metrics at the "
            "local Sprint-6.2 emit (the OFFLINE_DEFENSE.md Sec. 9.1 "
            "fail-loud LFS-pointer contract)."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"malformed detection metrics JSON {path}: {exc}") from exc
    if not isinstance(payload, dict) or "detection_grid" not in payload:
        raise GateError(f"{path} carries no 'detection_grid' (not a Sprint-6.2 emit)")
    if not isinstance(payload["detection_grid"], dict) or not payload["detection_grid"]:
        raise GateError(f"{path} 'detection_grid' is empty")
    return payload


def load_gate_map(path: Path) -> dict[str, Any]:
    """Parse the Sprint-6.3 gate-map YAML (lazy PyYAML import)."""
    import yaml  # type: ignore[import-untyped]

    path = Path(path)
    if not path.is_file():
        raise GateError(f"detection_gate_map.yaml not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GateError(f"detection_gate_map.yaml is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise GateError(f"detection_gate_map.yaml top-level must be a mapping; got {type(data)}")
    return data


# ---------------------------------------------------------------------------
# Grid walking helpers
# ---------------------------------------------------------------------------


def _iter_seed_blocks(payload: dict[str, Any]):
    """Yield ``(ablation, split_kind, seed_key, block)`` in sorted order."""
    grid = payload["detection_grid"]
    for ablation in sorted(grid):
        splits = grid[ablation]
        if not isinstance(splits, dict):
            raise GateError(f"detection_grid[{ablation!r}] is not a mapping")
        for split_kind in sorted(splits):
            seeds = splits[split_kind]
            if not isinstance(seeds, dict):
                raise GateError(f"detection_grid[{ablation!r}][{split_kind!r}] is not a mapping")
            for seed_key in sorted(seeds):
                yield ablation, split_kind, seed_key, seeds[seed_key]


def _canonical_ablation(name: str) -> str:
    canonical = ABLATION_ALIASES.get(name, name)
    if canonical not in FEATURE_ABLATIONS:
        raise GateError(
            f"unknown ablation {name!r} in detection_grid; "
            f"known: {sorted(FEATURE_ABLATIONS)!r} (+ aliases)"
        )
    return canonical


def _is_num(value: Any) -> bool:
    """Numeric scalar (nan allowed); bools / strings / None rejected."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_finite(value: Any) -> bool:
    return _is_num(value) and math.isfinite(float(value))


def _is_nan(value: Any) -> bool:
    return _is_num(value) and math.isnan(float(value))


def _round(x: float) -> float:
    xf = float(x)
    if math.isnan(xf):
        return float("nan")
    return round(xf, _REPORT_PRECISION)


def _cells_and_pooled(block: dict[str, Any]) -> list[tuple[str, dict[str, Any], bool]]:
    """``(cell_key, cell, is_pooled)`` triples for one seed block."""
    out: list[tuple[str, dict[str, Any], bool]] = []
    cells = block.get("cells")
    if isinstance(cells, dict):
        out.extend((key, cells[key], False) for key in sorted(cells))
    pooled = block.get("diagnostic_pooled")
    if isinstance(pooled, dict):
        out.append(("diagnostic_pooled", pooled, True))
    return out


# ---------------------------------------------------------------------------
# RQ2-G1 -- schema / finiteness
# ---------------------------------------------------------------------------


def _check_metric_block(
    where: str,
    metric: str,
    cell: dict[str, Any],
    *,
    pooled: bool,
) -> list[str]:
    """G1 checks for one KPI block; returns failure strings."""
    failures: list[str] = []
    block = cell.get(metric)
    if not isinstance(block, dict):
        return [f"{where}: metric {metric!r} missing or not a mapping"]
    failures.extend(
        f"{where}: {metric}.{fld} missing"
        for fld in ("value", "ci_lower", "ci_upper", "n", "insufficient_n")
        if fld not in block
    )
    if failures:
        return failures

    value, lo, hi = block["value"], block["ci_lower"], block["ci_upper"]
    n, insufficient = block["n"], block["insufficient_n"]

    for fld, val in (("value", value), ("ci_lower", lo), ("ci_upper", hi)):
        if not _is_num(val):
            failures.append(
                f"{where}: {metric}.{fld} is {val!r}, not a numeric scalar (None/'n/a' leak)"
            )
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        failures.append(f"{where}: {metric}.n is {n!r}, not a nonnegative int")
    if not isinstance(insufficient, bool):
        failures.append(f"{where}: {metric}.insufficient_n is {insufficient!r}, not a bool")
    if failures:
        return failures

    n_pos = cell.get("n_positive")
    n_neg = cell.get("n_negative")

    if insufficient:
        if not _is_nan(value):
            failures.append(
                f"{where}: {metric} flagged insufficient_n but value={value!r} is not nan"
            )
        return failures

    if _is_nan(value):
        single_class = (
            metric in _SINGLE_CLASS_NAN_OK
            and isinstance(n_pos, int)
            and isinstance(n_neg, int)
            and (n_pos == 0 or n_neg == 0)
        )
        if not single_class:
            failures.append(
                f"{where}: {metric}.value is nan without an insufficient_n flag "
                "and outside the single-class ROC/PR exemption"
            )
        return failures

    # Finite value: CI discipline.
    bootstrap = cell.get("bootstrap_resamples", 0)
    ci_required = metric in _PROPORTION_METRICS or (
        not pooled and isinstance(bootstrap, int) and bootstrap > 0
    )
    if ci_required and not (_is_finite(lo) and _is_finite(hi)):
        failures.append(
            f"{where}: {metric} has finite value {value!r} but non-finite CI "
            f"[{lo!r}, {hi!r}] (CI required for this metric class)"
        )
    if _is_finite(lo) and _is_finite(hi) and float(lo) > float(hi):
        failures.append(f"{where}: {metric} CI is inverted: [{lo!r}, {hi!r}]")
    return failures


def gate_g1_finiteness(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-G1: every cell resolves to finite scalars or explicit nan + flag."""
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))
    failures: list[str] = []
    n_checked = 0

    for ablation, split_kind, seed_key, block in _iter_seed_blocks(payload):
        prefix = f"{ablation}/{split_kind}/{seed_key}"
        if not isinstance(block, dict):
            failures.append(f"{prefix}: seed block is not a mapping")
            continue
        if not _is_finite(block.get("frozen_theta_trust")):
            failures.append(f"{prefix}: frozen_theta_trust is not a finite scalar")
        cells = block.get("cells")
        if not isinstance(cells, dict) or not cells:
            failures.append(f"{prefix}: cells missing or empty")
        if not isinstance(block.get("diagnostic_pooled"), dict):
            failures.append(f"{prefix}: diagnostic_pooled missing")

        for cell_key, cell, pooled in _cells_and_pooled(block):
            n_checked += 1
            where = f"{prefix}/{cell_key}"
            if not isinstance(cell, dict):
                failures.append(f"{where}: cell is not a mapping")
                continue
            for count_key in ("n_slots", "n_positive", "n_negative", "n_targeted_tail_events"):
                val = cell.get(count_key)
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    failures.append(f"{where}: {count_key} is {val!r}, not a nonnegative int")
            if (
                isinstance(cell.get("n_slots"), int)
                and isinstance(cell.get("n_positive"), int)
                and isinstance(cell.get("n_negative"), int)
                and cell["n_slots"] != cell["n_positive"] + cell["n_negative"]
            ):
                failures.append(
                    f"{where}: n_slots={cell['n_slots']} != "
                    f"n_positive+n_negative={cell['n_positive'] + cell['n_negative']}"
                )
            if pooled:
                if cell.get("diagnostic_only") is not True:
                    failures.append(f"{where}: pooled cell lacks diagnostic_only: true")
            else:
                stratum = cell.get("stratum")
                if not isinstance(stratum, dict) or not stratum:
                    failures.append(f"{where}: stratum missing or empty")
                elif any(not isinstance(v, str) or not v for v in stratum.values()):
                    failures.append(f"{where}: stratum carries a non-string / empty axis value")
            for metric in _METRIC_KEYS:
                failures.extend(_check_metric_block(where, metric, cell, pooled=pooled))

    return GateVerdict(
        gate_id="RQ2-G1",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
    )


# ---------------------------------------------------------------------------
# RQ2-G1b -- label coverage per attack family
# ---------------------------------------------------------------------------


def _strength_is_zero(strength: str) -> bool:
    """``strength_db=0`` / ``p_flip=0`` / ``ri_delta=0`` style axis values."""
    _, _, raw = strength.rpartition("=")
    try:
        return float(raw) == 0.0
    except ValueError:
        return False


def gate_g1b_label_coverage(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-G1b: every non-benign family has positives at nonzero strength.

    A family whose every stratified cell carries ``n_positive == 0`` means
    the authority-gating label never fires for that threat surface -- the
    verifier is silently untrained and unevaluated on it (the harq_tamper
    ``is_attacked``-only labeling failure). Families listed under
    ``label_coverage.exempt_families`` in the gate map are skipped with a
    note (never silently).
    """
    g1b_cfg = cfg.get("label_coverage", {}) if isinstance(cfg, dict) else {}
    exempt = {str(f) for f in g1b_cfg.get("exempt_families", [])}
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))

    failures: list[str] = []
    notes: list[str] = []
    n_checked = 0
    per_family: dict[str, dict[str, int]] = {}

    for ablation, split_kind, seed_key, block in _iter_seed_blocks(payload):
        cells = block.get("cells")
        if not isinstance(cells, dict):
            continue
        # Positives are label-level facts shared across ablations; checking
        # one grid cell per (split, seed) suffices, but walking all is cheap
        # and catches a per-ablation emit divergence too.
        family_pos: dict[str, int] = {}
        family_pos_nonzero_strength: dict[str, int] = {}
        for cell in cells.values():
            stratum = cell.get("stratum", {})
            fam = str(stratum.get("attack_family", ""))
            if not fam or fam == "benign":
                continue
            n_pos = cell.get("n_positive", 0)
            n_pos = n_pos if isinstance(n_pos, int) else 0
            family_pos[fam] = family_pos.get(fam, 0) + n_pos
            strength = str(stratum.get("strength", ""))
            if strength and not _strength_is_zero(strength):
                family_pos_nonzero_strength[fam] = family_pos_nonzero_strength.get(fam, 0) + n_pos
        for fam in sorted(family_pos):
            n_checked += 1
            agg = per_family.setdefault(fam, {"n_positive": 0, "n_positive_nonzero_strength": 0})
            agg["n_positive"] += family_pos[fam]
            agg["n_positive_nonzero_strength"] += family_pos_nonzero_strength.get(fam, 0)
            if fam in exempt:
                continue
            # Vignette-preview payloads collapse strength to a sentinel;
            # fall back to the any-strength count there.
            has_strength_axis = any(
                str(c.get("stratum", {}).get("strength", "")) not in ("", "vignette")
                for c in cells.values()
            )
            covered = (
                family_pos_nonzero_strength.get(fam, 0) > 0
                if has_strength_axis
                else family_pos[fam] > 0
            )
            if not covered:
                failures.append(
                    f"{ablation}/{split_kind}/{seed_key}: attack family {fam!r} has zero "
                    "positive-labeled slots at nonzero strength -- the authority-gating "
                    "label never fires for this surface. If this is harq_tamper, the "
                    "label must union in the per-slot harq_tampered column "
                    "(verifier/features.py Sprint 6.3 fix) and the verifier retrained."
                )
    notes.extend(
        f"family {fam!r} exempted from label coverage by the gate map" for fam in sorted(exempt)
    )

    return GateVerdict(
        gate_id="RQ2-G1b",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
        notes=tuple(notes),
        detail={"per_family": {k: per_family[k] for k in sorted(per_family)}},
    )


# ---------------------------------------------------------------------------
# RQ2-G2 -- ablation directionality
# ---------------------------------------------------------------------------


def _pooled_value(block: dict[str, Any], metric: str) -> float:
    pooled = block.get("diagnostic_pooled", {})
    entry = pooled.get(metric, {}) if isinstance(pooled, dict) else {}
    value = entry.get("value") if isinstance(entry, dict) else None
    return float(value) if _is_finite(value) else float("nan")


def _family_weighted_rate(block: dict[str, Any], metric: str, family: str) -> float:
    """n-weighted mean of ``metric`` over the family's finite stratified cells."""
    cells = block.get("cells", {})
    num = 0.0
    den = 0.0
    if isinstance(cells, dict):
        for cell in cells.values():
            if str(cell.get("stratum", {}).get("attack_family", "")) != family:
                continue
            entry = cell.get(metric, {})
            if not isinstance(entry, dict) or entry.get("insufficient_n"):
                continue
            value = entry.get("value")
            n = entry.get("n", 0)
            if _is_finite(value) and isinstance(n, int) and n > 0:
                num += float(value) * n
                den += n
    return num / den if den > 0 else float("nan")


def _seed_blocks_for(payload: dict[str, Any], ablation: str) -> dict[tuple[str, str], dict]:
    grid = payload["detection_grid"]
    out: dict[tuple[str, str], dict] = {}
    for split_kind, seeds in grid.get(ablation, {}).items():
        for seed_key, block in seeds.items():
            out[(split_kind, seed_key)] = block
    return out


def gate_g2_ablation_directionality(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-G2: fused-vs-single pooled contrast + displaced-surface family contrasts."""
    g2 = cfg.get("g2", {}) if isinstance(cfg, dict) else {}
    fused_name = str(g2.get("fused_ablation", "full_fusion"))
    boot = g2.get("bootstrap", {})
    n_resamples = int(boot.get("n_resamples", 5000))
    ci_level = float(boot.get("ci_level", 0.95))
    base_seed = int(boot.get("rng_seed", 63))
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))

    grid = payload["detection_grid"]
    ablations = sorted(grid)
    singles = [a for a in ablations if a != fused_name]
    failures: list[str] = []
    notes: list[str] = []
    detail: dict[str, Any] = {"pooled_contrasts": {}, "displaced_surface_contrasts": []}
    n_checked = 0

    if fused_name not in grid:
        return GateVerdict(
            gate_id="RQ2-G2",
            passed=False,
            n_checked=0,
            n_failed=1,
            failures=(f"fused ablation {fused_name!r} absent from detection_grid",),
        )
    if not singles:
        return GateVerdict(
            gate_id="RQ2-G2",
            passed=True,
            n_checked=0,
            n_failed=0,
            skipped=True,
            notes=("only the fused ablation is present; G2 is vacuous",),
        )

    fused_blocks = _seed_blocks_for(payload, fused_name)

    # -- (a) pooled diagnostic contrast: fused no worse than best single ----
    pooled_metrics = g2.get(
        "pooled_contrast_metrics",
        {"false_accept_rate": {"tolerance": 0.0}, "false_reject_rate": {"tolerance": 0.0}},
    )
    for offset, metric in enumerate(sorted(pooled_metrics)):
        tolerance = float(pooled_metrics[metric].get("tolerance", 0.0))
        diffs: list[float] = []
        per_seed: list[dict[str, Any]] = []
        for (split_kind, seed_key), fused_block in sorted(fused_blocks.items()):
            fused_val = _pooled_value(fused_block, metric)
            single_vals = {
                a: _pooled_value(grid[a][split_kind][seed_key], metric)
                for a in singles
                if split_kind in grid[a] and seed_key in grid[a][split_kind]
            }
            finite_singles = {a: v for a, v in single_vals.items() if _is_finite(v)}
            if not _is_finite(fused_val) or not finite_singles:
                notes.append(
                    f"pooled {metric}: {split_kind}/{seed_key} lacks finite fused/single "
                    "values; seed excluded from the contrast"
                )
                continue
            best_ablation = min(finite_singles, key=lambda a: finite_singles[a])
            diff = fused_val - finite_singles[best_ablation]
            diffs.append(diff)
            per_seed.append(
                {
                    "split_kind": split_kind,
                    "seed": seed_key,
                    "fused": _round(fused_val),
                    "best_single_ablation": best_ablation,
                    "best_single": _round(finite_singles[best_ablation]),
                    "diff": _round(diff),
                }
            )
        n_checked += 1
        if not diffs:
            failures.append(f"pooled {metric}: no seeds with finite fused + single values")
            continue
        ci = paired_bootstrap_ci(
            diffs, n_resamples=n_resamples, ci_level=ci_level, rng_seed=base_seed + offset
        )
        ok = _is_finite(ci.upper) and float(ci.upper) <= tolerance
        detail["pooled_contrasts"][metric] = {
            "tolerance": _round(tolerance),
            "n_seeds": len(diffs),
            "mean_diff": _round(ci.mean),
            "ci_lower": _round(ci.lower),
            "ci_upper": _round(ci.upper),
            "ci_level": _round(ci_level),
            "n_resamples": n_resamples,
            "rng_seed": base_seed + offset,
            "passed": bool(ok),
            "per_seed": per_seed,
        }
        if not ok:
            failures.append(
                f"pooled {metric}: fused-minus-best-single CI upper bound "
                f"{_round(ci.upper)} exceeds tolerance {tolerance} "
                "(full_fusion is measurably worse than a single stream)"
            )

    # -- (b) displaced-surface family contrasts ------------------------------
    contrasts = g2.get("displaced_surface_contrasts", [])
    for idx, spec in enumerate(contrasts):
        family = str(spec.get("attack_family", ""))
        blind = str(spec.get("blind_ablation", ""))
        metric = str(spec.get("metric", "false_accept_rate"))
        min_gap = float(spec.get("min_gap", 0.0))
        label = f"{family}:{blind}-vs-{fused_name}:{metric}"
        n_checked += 1
        if blind not in grid:
            failures.append(f"displaced-surface {label}: ablation {blind!r} absent from grid")
            continue
        diffs = []
        per_seed = []
        for (split_kind, seed_key), fused_block in sorted(fused_blocks.items()):
            blind_block = grid[blind].get(split_kind, {}).get(seed_key)
            if blind_block is None:
                continue
            fused_rate = _family_weighted_rate(fused_block, metric, family)
            blind_rate = _family_weighted_rate(blind_block, metric, family)
            if not (_is_finite(fused_rate) and _is_finite(blind_rate)):
                continue
            diff = blind_rate - fused_rate
            diffs.append(diff)
            per_seed.append(
                {
                    "split_kind": split_kind,
                    "seed": seed_key,
                    "blind": _round(blind_rate),
                    "fused": _round(fused_rate),
                    "diff": _round(diff),
                }
            )
        record: dict[str, Any] = {
            "attack_family": family,
            "blind_ablation": blind,
            "metric": metric,
            "min_gap": _round(min_gap),
            "n_seeds": len(diffs),
            "per_seed": per_seed,
        }
        if not diffs:
            record["skipped"] = True
            record["reason"] = (
                "no seeds carry finite family-level rates for both ablations "
                "(insufficient cells or label coverage gap -- see RQ2-G1b)"
            )
            notes.append(f"displaced-surface {label}: SKIPPED ({record['reason']})")
            detail["displaced_surface_contrasts"].append(record)
            continue
        ci = paired_bootstrap_ci(
            diffs,
            n_resamples=n_resamples,
            ci_level=ci_level,
            rng_seed=base_seed + 100 + idx,
        )
        ok = _is_finite(ci.lower) and float(ci.lower) > min_gap
        record.update(
            {
                "mean_diff": _round(ci.mean),
                "ci_lower": _round(ci.lower),
                "ci_upper": _round(ci.upper),
                "ci_level": _round(ci_level),
                "n_resamples": n_resamples,
                "rng_seed": base_seed + 100 + idx,
                "passed": bool(ok),
                "skipped": False,
            }
        )
        detail["displaced_surface_contrasts"].append(record)
        if not ok:
            failures.append(
                f"displaced-surface {label}: blind-minus-fused CI lower bound "
                f"{_round(ci.lower)} does not exceed min_gap {min_gap} -- the "
                "manuscript's displaced-surface story is not supported by this emit"
            )

    return GateVerdict(
        gate_id="RQ2-G2",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
        notes=tuple(notes),
        detail=detail,
    )


# ---------------------------------------------------------------------------
# RQ2-G3 -- targeted-tail integrity
# ---------------------------------------------------------------------------


def gate_g3_targeted_tail_integrity(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-G3: tail-miss computed on event-window slots only, density coherent."""
    g3 = cfg.get("g3", {}) if isinstance(cfg, dict) else {}
    event_families = {str(f) for f in g3.get("event_bearing_families", ["targeted_tail"])}
    density_by_k = g3.get("event_density_band_by_k", {}) or {}
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))

    failures: list[str] = []
    notes: list[str] = []
    n_checked = 0

    for ablation, split_kind, seed_key, block in _iter_seed_blocks(payload):
        prefix = f"{ablation}/{split_kind}/{seed_key}"
        cell_event_sum = 0
        tail_events = 0
        tail_positives = 0
        cells = block.get("cells", {})
        if not isinstance(cells, dict):
            continue
        for cell_key in sorted(cells):
            cell = cells[cell_key]
            n_checked += 1
            where = f"{prefix}/{cell_key}"
            events = cell.get("n_targeted_tail_events", 0)
            events = events if isinstance(events, int) else 0
            n_pos = cell.get("n_positive", 0)
            n_pos = n_pos if isinstance(n_pos, int) else 0
            cell_event_sum += events
            tail_entry = cell.get("targeted_tail_miss_rate", {})
            tail_n = tail_entry.get("n") if isinstance(tail_entry, dict) else None
            if isinstance(tail_n, int) and tail_n != events:
                failures.append(
                    f"{where}: targeted_tail_miss_rate.n={tail_n} != "
                    f"n_targeted_tail_events={events} -- the miss rate is not "
                    "scoped to event-window slots only"
                )
            fam = str(cell.get("stratum", {}).get("attack_family", ""))
            if events > 0 and fam not in event_families:
                failures.append(
                    f"{where}: family {fam!r} carries {events} targeted-tail event "
                    f"slots but only {sorted(event_families)!r} may bear events"
                )
            if events > n_pos:
                failures.append(
                    f"{where}: n_targeted_tail_events={events} exceeds n_positive={n_pos} "
                    "(events must be a subset of attacked-labeled slots)"
                )
            if fam in event_families:
                tail_events += events
                tail_positives += n_pos

        pooled = block.get("diagnostic_pooled", {})
        pooled_events = pooled.get("n_targeted_tail_events") if isinstance(pooled, dict) else None
        n_checked += 1
        if isinstance(pooled_events, int) and pooled_events != cell_event_sum:
            failures.append(
                f"{prefix}: pooled n_targeted_tail_events={pooled_events} != "
                f"sum over cells ({cell_event_sum})"
            )

        predicate_k = block.get("targeted_tail_predicate_k")
        if predicate_k is None:
            notes.append(
                f"{prefix}: calibration recorded no targeted_tail_predicate_k; "
                "event-density band check SKIPPED (freeze predicate_k in the "
                "Sprint-5.4 calibration JSON to arm it)"
            )
        elif tail_positives > 0:
            band = density_by_k.get(str(predicate_k)) or density_by_k.get(int(predicate_k))
            density = tail_events / tail_positives
            if band is None:
                notes.append(
                    f"{prefix}: predicate_k={predicate_k} has no configured density "
                    f"band (observed density {_round(density)}); band check SKIPPED"
                )
            else:
                lo, hi = float(band[0]), float(band[1])
                if not (lo <= density <= hi):
                    failures.append(
                        f"{prefix}: targeted-tail event density {_round(density)} "
                        f"outside the k={predicate_k} band [{lo}, {hi}]"
                    )

    return GateVerdict(
        gate_id="RQ2-G3",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
        notes=tuple(sorted(set(notes))),
    )


# ---------------------------------------------------------------------------
# RQ2-G4 -- oracle provenance
# ---------------------------------------------------------------------------


def gate_g4_oracle_provenance(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-G4: ``oracle_mediated`` matches :func:`verifier.ablations.is_oracle_mediated`."""
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))
    failures: list[str] = []
    n_checked = 0
    expected_map: dict[str, bool] = {}

    for ablation, split_kind, seed_key, block in _iter_seed_blocks(payload):
        prefix = f"{ablation}/{split_kind}/{seed_key}"
        canonical = _canonical_ablation(ablation)
        expected = is_oracle_mediated(canonical)
        expected_map[ablation] = expected
        for fld in ("oracle_mediated", "calibration_oracle_mediated"):
            n_checked += 1
            got = block.get(fld)
            if got is not expected:
                failures.append(
                    f"{prefix}: {fld}={got!r} but ablation {canonical!r} "
                    f"requires {expected} (verifier.ablations.is_oracle_mediated)"
                )
        for cell_key, cell, _pooled in _cells_and_pooled(block):
            n_checked += 1
            got = cell.get("oracle_mediated")
            if got is not expected:
                failures.append(
                    f"{prefix}/{cell_key}: oracle_mediated={got!r} but ablation "
                    f"{canonical!r} requires {expected} -- Foresight's cuSense "
                    "diff target would be mislabeled"
                )

    return GateVerdict(
        gate_id="RQ2-G4",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
        detail={"expected_oracle_mediated": {k: expected_map[k] for k in sorted(expected_map)}},
    )


# ---------------------------------------------------------------------------
# RQ2-CLAIMS -- detection claim anchors
# ---------------------------------------------------------------------------


def _expand_claim_paths(payload: dict[str, Any], claim: dict[str, Any]) -> list[str]:
    """Expand ``<ablation>`` / ``<split>`` / ``<seed>`` tokens across the grid."""
    template = str(claim.get("anchor_key_path", ""))
    grid = payload["detection_grid"]

    ablations = claim.get("ablations")
    ablations = (
        [str(a) for a in ablations] if isinstance(ablations, list) and ablations else sorted(grid)
    )

    paths: list[str] = []
    if "<ablation>" not in template:
        base_paths = [template]
    else:
        base_paths = [template.replace("<ablation>", a) for a in ablations]

    for base in base_paths:
        # Recover the ablation this expansion bound (for split/seed lookup).
        bound_ablation = next((a for a in sorted(grid) if f".{a}." in f".{base}."), None)
        if "<split>" in base:
            splits = sorted(grid.get(bound_ablation, {})) if bound_ablation else []
            split_paths = [base.replace("<split>", s) for s in splits] or []
        else:
            split_paths = [base]
        for sp in split_paths:
            if "<seed>" not in sp:
                paths.append(sp)
                continue
            seeds: list[str] = []
            if bound_ablation:
                for split_kind, seed_map in grid.get(bound_ablation, {}).items():
                    if f".{split_kind}." in f".{sp}.":
                        seeds = sorted(seed_map)
                        break
            paths.extend(sp.replace("<seed>", s) for s in seeds)
    return paths


def gate_rq2_claims(payload: dict[str, Any], cfg: dict[str, Any]) -> GateVerdict:
    """RQ2-CLAIMS: every detection claim anchor resolves finite (and in band)."""
    claims = cfg.get("detection_claims", []) if isinstance(cfg, dict) else []
    max_fail = int(cfg.get("max_reported_failures", _MAX_REPORTED_FAILURES_DEFAULT))
    failures: list[str] = []
    notes: list[str] = []
    n_checked = 0

    for claim in claims:
        claim_id = str(claim.get("claim_id", "<unknown>"))
        if claim.get("mechanism_required") is False:
            notes.append(f"claim {claim_id}: SKIPPED (mechanism_required: false)")
            continue
        band = claim.get("expected_band")
        paths = _expand_claim_paths(payload, claim)
        if not paths:
            failures.append(f"claim {claim_id}: anchor template expanded to zero paths")
            continue
        for path in paths:
            n_checked += 1
            resolved, value = resolve_anchor_path(payload, path)
            if not resolved:
                failures.append(f"claim {claim_id}: path {path!r} did not resolve")
                continue
            if isinstance(value, dict | list):
                if not value:
                    failures.append(
                        f"claim {claim_id}: path {path!r} resolved to an empty container"
                    )
                continue
            if not _is_finite(value):
                failures.append(f"claim {claim_id}: path {path!r} resolved to non-finite {value!r}")
                continue
            if isinstance(band, list) and len(band) == 2:
                lo, hi = float(band[0]), float(band[1])
                if not (lo <= float(value) <= hi):
                    failures.append(
                        f"claim {claim_id}: path {path!r} value {_round(float(value))} "
                        f"outside expected_band [{lo}, {hi}]"
                    )

    return GateVerdict(
        gate_id="RQ2-CLAIMS",
        passed=not failures,
        n_checked=n_checked,
        n_failed=len(failures),
        failures=tuple(failures[:max_fail]),
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Composite runner + CLI
# ---------------------------------------------------------------------------


def run_rq2_gates(
    payload: dict[str, Any],
    gate_map: dict[str, Any],
    *,
    detection_metrics_path: str = "",
    gate_map_path: str = "",
) -> RQ2GateReport:
    """Run RQ2-G1..G4 + claims; composite ``passed`` ANDs the non-skipped gates."""
    verdicts = (
        gate_g1_finiteness(payload, gate_map),
        gate_g1b_label_coverage(payload, gate_map),
        gate_g2_ablation_directionality(payload, gate_map),
        gate_g3_targeted_tail_integrity(payload, gate_map),
        gate_g4_oracle_provenance(payload, gate_map),
        gate_rq2_claims(payload, gate_map),
    )
    passed = all(v.passed for v in verdicts if not v.skipped)
    return RQ2GateReport(
        passed=passed,
        verdicts=verdicts,
        detection_metrics_path=detection_metrics_path,
        gate_map_path=gate_map_path,
    )


def _write_report(report: RQ2GateReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report.as_dict(), sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m validation.detection_gates",
        description=(
            "Sprint 6.3 RQ2 defense gates (G1 schema/finiteness, G1b label "
            "coverage, G2 ablation directionality, G3 targeted-tail integrity, "
            "G4 oracle provenance, detection claim anchors) over the Sprint-6.2 "
            "detection_metrics.json emit."
        ),
    )
    parser.add_argument(
        "--detection-metrics",
        type=Path,
        default=DEFAULT_DETECTION_METRICS_PATH,
        help="Path to detection_metrics.json (default results/rq2/detection_metrics.json).",
    )
    parser.add_argument(
        "--gate-map",
        type=Path,
        default=DEFAULT_GATE_MAP_PATH,
        help="Gate-map YAML (default configs/paper/detection_gate_map.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Gate-report JSON output path. Defaults to rq2_gate_report.json "
            "next to the detection metrics."
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-gate stdout.")
    args = parser.parse_args(argv)

    try:
        payload = load_detection_metrics(args.detection_metrics)
        gate_map = load_gate_map(args.gate_map)
        report = run_rq2_gates(
            payload,
            gate_map,
            detection_metrics_path=str(args.detection_metrics),
            gate_map_path=str(args.gate_map),
        )
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output = args.output or (Path(args.detection_metrics).parent / DEFAULT_GATE_REPORT_NAME)
    report_path = _write_report(report, output)

    if not args.quiet:
        for v in report.verdicts:
            status = "SKIP" if v.skipped else ("PASS" if v.passed else "FAIL")
            print(f"[{v.gate_id}] {status} (checked {v.n_checked}, failed {v.n_failed})")
            for f in v.failures:
                print(f"    - {f}")
            for n in v.notes:
                print(f"    * {n}")
        print(f"gate report -> {report_path}")
        print(f"RQ2 gates {'PASS' if report.passed else 'FAIL'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
