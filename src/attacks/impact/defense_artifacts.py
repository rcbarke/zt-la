"""Phase 8 Sprint 8.4 -- Section V defense artifact assembly (pure builders).

Assembles the paper's ENTIRE Phase-8 float budget -- ONE figure, ONE
table, ONE algorithm -- plus the non-float body snippets and the
``defense_metrics.json`` claim-anchor surface, from the frozen Phase 6/8
eval outputs. Nothing here replays the release, loads a checkpoint, or
imports torch / gymnasium: every builder is a deterministic post-process
of the already-gated JSON surfaces (OFFLINE_DEFENSE.md Sec. 1 "do not
create parallel infrastructure").

Float budget (hard cap -- Sprint 8.4 dispatch note)
---------------------------------------------------
* **Figure** (:func:`make_fig_defense`): the hybrid ZT-LA ladder panel
  grid -- rows = {empirical BLER, p99 URLLC deadline miss, RUE
  goodput/waste}, columns = attack families, x = channels, three bars
  per channel (nominal / hard_guard / full_ppo_zt_la) with bootstrap CI
  whiskers and the per-stratum ladder-choice marker. Source:
  ``results/rq4/defended_rue_metrics.json`` (self-contained ``absolute``
  + ``ladder_verdict`` blocks; Sprint 8.2).
* **Table** (:func:`build_verifier_table_rows` /
  :func:`emit_verifier_table`): the Zero-Trust CSI Verifier ablation
  grid -- one row per evidence-stream ablation, per-attack-family
  false-accept summaries plus false-reject and targeted-tail columns,
  each summarizing the STRATIFIED per-cell distribution as
  ``median (worst)`` -- never a single pooled accuracy (Sec. 9.4).
  Source: ``results/rq2/detection_metrics.json`` (Sprint 6.2).
* **Algorithm** (:func:`emit_ppo_zt_la_algorithm`): the PPO-ZT-LA
  inference + PPO-Lagrangian training pseudocode as a LaTeX
  ``algorithm`` float, with the authority-budget constants pulled from
  the pinned ``configs/ppo`` YAMLs so the float can never drift from
  the shipped configuration.

Everything else Phase 8 produced (ladder verdict counts, RUE recovery
ranges, the RQ5 compute envelope) is emitted as **body-paragraph .tex
snippets** (:func:`emit_defense_body_snippets`) -- prose material for
Section V, explicitly NOT floats -- rendered from the same
``defense_metrics.json`` dict so the prose numbers and the DEF-G5 claim
anchors share one source of truth.

Scope discipline (do not overclaim the offline harness)
-------------------------------------------------------
Every artifact carries the oracle-mediation and compute-envelope-only
framing verbatim (:data:`DEFENSE_SCOPE_NOTE`; the RQ5 disclaimers are
propagated from ``timing_compute_metrics.json``, never re-typed). No
pooled metric is averaged across strata; the ladder headline is a
DISTRIBUTION of per-stratum verdicts (OFFLINE_DEFENSE.md Sec. 9.4 /
Sec. 12), and the channel x family roll-up refuses to collapse
disagreeing cells (it counts them ``mixed`` instead -- fail loud, never
average).

Determinism
-----------
All JSON writes are byte-stable (``sort_keys=True, indent=2``, trailing
newline, ASCII); figures go through
:func:`attacks.impact.figures.save_figure_canonically`; tables through
:func:`attacks.impact.tables.write_table_three_formats`. Two runs over
identical inputs produce byte-identical artifacts (the Sec. 9.5
contract the Sprint-8.5 re-run gate will pin).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ALGORITHM_PPO_ZT_LA_FILENAME",
    "DEFENSE_METRICS_FILENAME",
    "DEFENSE_SCHEMA_VERSION",
    "DEFENSE_SCOPE_NOTE",
    "FIG_DEFENSE_FILENAME_STEM",
    "TABLE_4_FILENAME_STEM",
    "AlgorithmParams",
    "DefenseArtifactError",
    "VerifierTableRow",
    "build_defense_metrics",
    "build_verifier_table_rows",
    "emit_defense_body_snippets",
    "emit_ppo_zt_la_algorithm",
    "emit_verifier_table",
    "load_algorithm_params",
    "load_defended_rue_metrics",
    "load_detection_metrics",
    "load_timing_metrics",
    "make_fig_defense",
    "render_verifier_table",
    "select_defense_figure_cells",
    "write_defense_metrics",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFENSE_SCHEMA_VERSION: str = "p8s84.v1"

FIG_DEFENSE_FILENAME_STEM: str = "fig_5_defense_ladder"
TABLE_4_FILENAME_STEM: str = "table_4_zt_csi_verifier"
ALGORITHM_PPO_ZT_LA_FILENAME: str = "algorithm_ppo_zt_la.tex"
DEFENSE_METRICS_FILENAME: str = "defense_metrics.json"

_METRIC_PRECISION: int = 8

#: Canonical detection split kinds (scripts/04_eval_detection.py
#: ``_split_kind``): the held-out blocked k-fold partition and the
#: leave-one-attack-family-out OOD split. Table 4 and the RQ2
#: findings default to the held-out partition.
DEFAULT_SPLIT_KIND: str = "blocked_kfold"
OOD_SPLIT_KIND: str = "ood_by_attack_family"
_LFS_POINTER_PREFIX: str = "version https://git-lfs.github.com/spec/v1"

#: Controller legs the Sprint-8.2 surface carries. Mirrors
#: ``scripts/07_eval_rue.py`` (guard-tested there is no drift).
NOMINAL_CONTROLLER: str = "nominal_no_defense"
HARD_GUARD_CONTROLLER: str = "hard_guard"
PPO_CONTROLLER: str = "full_ppo_zt_la"

#: Ladder-verdict labels. Mirror ``scripts/07_eval_rue.py`` verbatim
#: (guard-tested in tests/unit/test_defense_artifacts.py).
VERDICT_PPO: str = "ppo_dominant"
VERDICT_GUARD: str = "hard_guard_dominant"
VERDICT_TIE: str = "tie"
VERDICT_NA: str = "na"
VERDICT_MIXED: str = "mixed"

#: Figure bar order / palette. Nominal is neutral gray; the two
#: prevention rungs use the repo's baseline blue and a high-contrast red.
_FIG_CONTROLLER_ORDER: tuple[str, ...] = (
    NOMINAL_CONTROLLER,
    HARD_GUARD_CONTROLLER,
    PPO_CONTROLLER,
)
_FIG_CONTROLLER_COLORS: dict[str, str] = {
    NOMINAL_CONTROLLER: "#7f7f7f",
    HARD_GUARD_CONTROLLER: "#1f77b4",
    PPO_CONTROLLER: "#d62728",
}
_FIG_CONTROLLER_LABELS: dict[str, str] = {
    NOMINAL_CONTROLLER: "nominal (no defense)",
    HARD_GUARD_CONTROLLER: "hard guard (quarantine)",
    PPO_CONTROLLER: "PPO-ZT-LA (learned residual)",
}

#: Figure metric rows, top to bottom. Each entry is
#: ``(metric_key, row_label, lower_is_better)``.
_FIG_METRIC_ROWS: tuple[tuple[str, str, bool], ...] = (
    ("empirical_bler", "Empirical BLER", True),
    ("urllc_deadline_miss_p99", "p99 URLLC deadline miss", True),
    ("rue_good", "RUE goodput (waste hatched)", False),
)

#: Canonical display order / labels for channels and families. Unknown
#: values fall back to alphabetical order after the known ones and an
#: upper-cased label, so a new stratum can never be silently dropped.
_CHANNEL_ORDER: tuple[str, ...] = (
    "awgn",
    "tdl_c",
    "tdl_d",
    "cdl_a",
    "urban_canyon",
    "urban_canyon_multiue",
    "urban_canyon_multiue_mimo",
)
_CHANNEL_LABELS: dict[str, str] = {
    "awgn": "AWGN",
    "tdl_c": "TDL-C",
    "tdl_d": "TDL-D",
    "cdl_a": "CDL-A",
    "urban_canyon": "UC",
    "urban_canyon_multiue": "UC-MU",
    "urban_canyon_multiue_mimo": "UC-MIMO",
}
_FAMILY_ORDER: tuple[str, ...] = (
    "cqi_sinr_bias",
    "oscillatory",
    "targeted_tail",
    "spatial_ri",
    "spatial_pmi",
    "harq_tamper",
)
_FAMILY_LABELS: dict[str, str] = {
    "cqi_sinr_bias": "CQI/SINR bias",
    "oscillatory": "Oscillatory",
    "targeted_tail": "Targeted tail",
    "spatial_ri": "Spatial RI",
    "spatial_pmi": "Spatial PMI",
    "harq_tamper": "HARQ tamper",
    "benign": "Benign",
}

#: Verifier-ablation row order + display names (the manuscript Sec. VI
#: ablation set; configs/verifier/*.yaml).
_ABLATION_ORDER: tuple[str, ...] = (
    "reported_only",
    "harq_only",
    "srs_dmrs_only",
    "four_stage_spatial_only",
    "olla_salad_state_only",
    "full_fusion",
)
_ABLATION_LABELS: dict[str, str] = {
    "reported_only": "Reported-only",
    "harq_only": "HARQ/BLER-only",
    "srs_dmrs_only": "Channel-ref (oracle)",
    "four_stage_spatial_only": "Spatial plausibility",
    "olla_salad_state_only": "Controller-state",
    "full_fusion": "Full fusion (MoE)",
}

DEFENSE_SCOPE_NOTE: str = (
    "Offline, frozen-release replay of Wheatley-CSI v1; verifier evidence is "
    "oracle-mediated on this release (oracle_mediated: true) -- the seam the "
    "Foresight/ACAR online tier replaces with cuSense DMRS delay-Doppler "
    "evidence. Reported per stratum in the attack section's units; no pooled "
    "metric is averaged across cells, and no wall-clock, online, or "
    "slot-timing claim is made (OFFLINE_DEFENSE.md Sec. 9, 11, 12). The "
    "learned residual's frequency-selective-fading deficit is a "
    "dataset-scope boundary (scalar effective SINR; no LOLLA f_ch channel-"
    "geometry features), not a tuning result; the hybrid ladder defers to "
    "the verifier-gated hard_guard on those strata."
)


class DefenseArtifactError(RuntimeError):
    """Fail-loud artifact error (LFS pointer, missing block, ambiguous axis)."""


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _round(value: float, precision: int = _METRIC_PRECISION) -> float:
    """Round to fixed precision; NaN passes through (byte-stable JSON)."""
    v = float(value)
    return v if v != v else round(v, precision)


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fmt(value: float, digits: int = 3) -> str:
    """ASCII fixed-point formatter; NaN renders as ``n/a``."""
    v = float(value)
    if v != v:
        return "n/a"
    return f"{v:.{digits}f}"


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Byte-stable ASCII JSON write (sort_keys, indent=2, trailing newline)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
        newline="\n",
    )
    return path


def _write_ascii(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", newline="\n")
    return path


def _load_defense_json(
    path: Path,
    *,
    required_keys: Sequence[str],
    producer_hint: str,
) -> dict[str, Any]:
    """Load a frozen eval surface, fail-loud on the LFS-pointer trap.

    The Phase 6/8 surfaces are Git-LFS tracked; a checkout without
    ``git lfs pull`` yields a 3-line pointer file, not the metrics. That
    failure mode gets an actionable remediation message, never a silent
    skip or a cryptic ``JSONDecodeError``.
    """
    path = Path(path)
    if not path.is_file():
        raise DefenseArtifactError(f"defense input not found: {path}\n  Run {producer_hint} first.")
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith(_LFS_POINTER_PREFIX):
        raise DefenseArtifactError(
            f"{path} is an unresolved Git-LFS pointer, not the metrics JSON.\n"
            f"  Run `git lfs pull` (or re-emit via {producer_hint}) before "
            "assembling the Section V artifacts."
        )
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DefenseArtifactError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DefenseArtifactError(f"{path}: top-level must be a mapping.")
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise DefenseArtifactError(
            f"{path}: missing top-level block(s) {missing!r}; not a surface "
            f"emitted by {producer_hint}."
        )
    return payload


def load_defended_rue_metrics(path: Path) -> dict[str, Any]:
    """Load the Sprint-8.2 ``defended_rue_metrics.json`` surface."""
    return _load_defense_json(
        path,
        required_keys=("cells", "ladder_summary", "meta"),
        producer_hint="scripts/07_eval_rue.py",
    )


def load_detection_metrics(path: Path) -> dict[str, Any]:
    """Load the Sprint-6.2 ``detection_metrics.json`` surface."""
    return _load_defense_json(
        path,
        required_keys=("detection_grid",),
        producer_hint="scripts/04_eval_detection.py",
    )


def load_timing_metrics(path: Path) -> dict[str, Any]:
    """Load the Sprint-8.3 ``timing_compute_metrics.json`` surface."""
    return _load_defense_json(
        path,
        required_keys=("compute_envelope", "disclaimers"),
        producer_hint="scripts/08_eval_timing_compute.py",
    )


# ---------------------------------------------------------------------------
# Stratum parsing (shared by the figure + defense-metrics builders)
# ---------------------------------------------------------------------------


def _stratum_of(cell: Mapping[str, Any]) -> dict[str, str]:
    stratum = cell.get("stratum")
    if not isinstance(stratum, Mapping):
        raise DefenseArtifactError("cell is missing its 'stratum' block.")
    return {str(k): str(v) for k, v in stratum.items()}


def strength_value_of(strength: str) -> float:
    """Parse the numeric operating point out of a strength stratum string.

    The Sprint-8.1 strength resolver emits either ``"<field>=<value>"``
    (e.g. ``"bias_db=9"``) or a bare ``"<value>"``; ``"na"`` maps to NaN.
    """
    token = str(strength).rsplit("=", 1)[-1].strip()
    if token in ("", "na", "none", "None"):
        return float("nan")
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _ordered(values: Sequence[str], canonical: Sequence[str]) -> list[str]:
    """Canonical-first, then alphabetical, deduplicated ordering."""
    seen = set(values)
    head = [v for v in canonical if v in seen]
    tail = sorted(v for v in seen if v not in canonical)
    return head + tail


def _channel_label(channel: str) -> str:
    return _CHANNEL_LABELS.get(channel, channel.replace("_", " ").upper())


def _family_label(family: str) -> str:
    return _FAMILY_LABELS.get(family, family.replace("_", " "))


# ---------------------------------------------------------------------------
# Figure -- the ONE Section V defense figure
# ---------------------------------------------------------------------------


def select_defense_figure_cells(
    cells: Mapping[str, Mapping[str, Any]],
    *,
    baseline_controller: str,
    strength_value: float,
    traffic_profile: str | None = None,
    strength_tol: float = 1e-6,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Select exactly one Sprint-8.2 cell per (channel, attack_family).

    Filters the stratified surface to the requested host-baseline
    controller and canonical operating strength (benign cells are
    excluded -- the figure contrasts defended legs under attack). If more
    than one traffic profile survives for the same (channel, family)
    pair, the selection FAILS listing the choices rather than silently
    picking one (fail loud; the caller passes ``traffic_profile``).
    """
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    traffic_seen: dict[tuple[str, str], set[str]] = {}
    baselines_seen: set[str] = set()
    strengths_seen: set[str] = set()
    profiles_seen: set[str] = set()

    for cell_key in sorted(cells):
        cell = cells[cell_key]
        stratum = _stratum_of(cell)
        family = stratum.get("attack_family", "na")
        if family == "benign":
            continue
        baselines_seen.add(stratum.get("baseline_controller", "na"))
        strengths_seen.add(stratum.get("strength", "na"))
        profiles_seen.add(stratum.get("traffic_profile", "na"))
        if stratum.get("baseline_controller") != baseline_controller:
            continue
        sv = strength_value_of(stratum.get("strength", "na"))
        if not (_is_finite(sv) and abs(sv - float(strength_value)) <= strength_tol):
            continue
        traffic = stratum.get("traffic_profile", "na")
        if traffic_profile is not None and traffic != traffic_profile:
            continue
        pair = (stratum.get("channel", "na"), family)
        traffic_seen.setdefault(pair, set()).add(traffic)
        if pair in selected:
            continue
        selected[pair] = dict(cell)

    ambiguous = {pair: sorted(t) for pair, t in traffic_seen.items() if len(t) > 1}
    if ambiguous:
        raise DefenseArtifactError(
            "multiple traffic profiles match the figure filter; pass "
            f"traffic_profile explicitly. Ambiguous strata: {ambiguous!r}"
        )
    if not selected:
        raise DefenseArtifactError(
            "no Sprint-8.2 cells match the figure filter "
            f"(baseline_controller={baseline_controller!r}, "
            f"strength_value={strength_value!r}, traffic_profile={traffic_profile!r}). "
            f"Baselines present: {sorted(baselines_seen)!r}; "
            f"strengths present: {sorted(strengths_seen)!r}; "
            f"traffic profiles present: {sorted(profiles_seen)!r}."
        )
    return selected


def _bar_stats(block: Mapping[str, Any]) -> tuple[float, float, float]:
    """(mean, err_lo, err_hi) from an ``absolute`` metric block."""
    mean = float(block.get("mean", float("nan")))
    lo = float(block.get("ci_lower", float("nan")))
    hi = float(block.get("ci_upper", float("nan")))
    err_lo = mean - lo if _is_finite(lo) and _is_finite(mean) else 0.0
    err_hi = hi - mean if _is_finite(hi) and _is_finite(mean) else 0.0
    return mean, max(err_lo, 0.0), max(err_hi, 0.0)


def make_fig_defense(
    *,
    defense_source: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    baseline_controller: str = "olla",
    strength_value: float = 9.0,
    traffic_profile: str | None = None,
    stem: str = FIG_DEFENSE_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit the single Section V defense figure (hybrid ZT-LA ladder).

    Layout: 3 metric rows x one column per attack family; channels on
    the x axis; three bars per channel (nominal / hard_guard /
    full_ppo_zt_la) with paired-bootstrap CI whiskers. The RUE row
    stacks the hatched ``rue_waste`` segment on top of the solid
    ``rue_good`` bar (their sum is the scheduled RUE), and carries the
    per-stratum ladder-choice star above the non-dominated prevention
    rung -- the figure IS the hybrid-ladder narrative, one verdict per
    stratum, never a pooled bar (OFFLINE_DEFENSE.md Sec. 9.4 / Sec. 12).

    Legibility contract: one figure-level legend, shared per-row y
    limits, y labels on the left column only, channel ticks on every
    panel, no per-axes legends, no overlapping annotations.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from attacks.impact.figures import (
        configure_matplotlib_for_reproducibility,
        save_figure_canonically,
        sha256_of_file,
    )

    configure_matplotlib_for_reproducibility()

    payload = load_defended_rue_metrics(Path(defense_source))
    cells = payload.get("cells", {})
    meta = payload.get("meta", {})
    tau = meta.get("tau")

    selected = select_defense_figure_cells(
        cells,
        baseline_controller=baseline_controller,
        strength_value=strength_value,
        traffic_profile=traffic_profile,
    )
    families = _ordered(sorted({f for _c, f in selected}), _FAMILY_ORDER)
    channels = _ordered(sorted({c for c, _f in selected}), _CHANNEL_ORDER)
    n_rows = len(_FIG_METRIC_ROWS)
    n_cols = len(families)

    fig = plt.figure(figsize=(max(7.4, 2.9 * n_cols + 1.0), 7.0))
    gs = fig.add_gridspec(
        n_rows,
        n_cols,
        hspace=0.28,
        wspace=0.14,
        left=0.075,
        right=0.985,
        top=0.865,
        bottom=0.085,
    )

    x = np.arange(len(channels), dtype=np.float64)
    bar_w = 0.26
    offsets = {name: (i - 1) * bar_w for i, name in enumerate(_FIG_CONTROLLER_ORDER)}
    n_curves = 0
    below_floor: list[str] = []

    # Shared per-row y ceilings (across columns) for comparability.
    row_ymax = [0.0] * n_rows

    axes: list[list[Any]] = [
        [fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_rows)
    ]

    for col, family in enumerate(families):
        for row, (metric, _label, _lower_better) in enumerate(_FIG_METRIC_ROWS):
            ax = axes[row][col]
            for controller in _FIG_CONTROLLER_ORDER:
                means: list[float] = []
                errs_lo: list[float] = []
                errs_hi: list[float] = []
                wastes: list[float] = []
                for channel in channels:
                    cell = selected.get((channel, family))
                    block = None
                    waste_mean = 0.0
                    if cell is not None:
                        absolute = cell.get("absolute", {})
                        ctrl = absolute.get(controller, {})
                        block = ctrl.get(metric)
                        if metric == "rue_good":
                            wb = ctrl.get("rue_waste")
                            if isinstance(wb, Mapping):
                                wv = float(wb.get("mean", float("nan")))
                                waste_mean = wv if _is_finite(wv) else 0.0
                        if cell.get("below_floor"):
                            tag = f"{channel}|{family}"
                            if tag not in below_floor:
                                below_floor.append(tag)
                    if isinstance(block, Mapping):
                        m, lo, hi = _bar_stats(block)
                    else:
                        m, lo, hi = float("nan"), 0.0, 0.0
                    means.append(0.0 if not _is_finite(m) else m)
                    errs_lo.append(lo)
                    errs_hi.append(hi)
                    wastes.append(waste_mean)
                xs = x + offsets[controller]
                color = _FIG_CONTROLLER_COLORS[controller]
                ax.bar(
                    xs,
                    means,
                    width=bar_w,
                    color=color,
                    edgecolor="black",
                    linewidth=0.4,
                    yerr=np.asarray([errs_lo, errs_hi], dtype=np.float64),
                    error_kw={"elinewidth": 0.7, "capsize": 1.6, "ecolor": "#333333"},
                    zorder=3,
                )
                n_curves += len(channels)
                tops = [m + e for m, e in zip(means, errs_hi, strict=True)]
                if metric == "rue_good":
                    ax.bar(
                        xs,
                        wastes,
                        width=bar_w,
                        bottom=means,
                        color=color,
                        alpha=0.30,
                        hatch="//",
                        edgecolor="black",
                        linewidth=0.3,
                        zorder=2,
                    )
                    tops = [max(t, m + w) for t, m, w in zip(tops, means, wastes, strict=True)]
                row_ymax[row] = max([row_ymax[row], *tops])

            if metric == "empirical_bler" and _is_finite(tau):
                ax.axhline(float(tau), color="#444444", linestyle="--", linewidth=0.8, zorder=1)
            if metric == "rue_good":
                for ci, channel in enumerate(channels):
                    cell = selected.get((channel, family))
                    if cell is None:
                        continue
                    verdict = cell.get("ladder_verdict", {})
                    choice = str(verdict.get("ladder_choice", VERDICT_NA))
                    if choice not in offsets:
                        continue
                    ctrl = cell.get("absolute", {}).get(choice, {})
                    good = ctrl.get("rue_good", {})
                    waste = ctrl.get("rue_waste", {})
                    gm = float(good.get("mean", float("nan"))) if isinstance(good, Mapping) else 0.0
                    wm = (
                        float(waste.get("mean", float("nan")))
                        if isinstance(waste, Mapping)
                        else 0.0
                    )
                    top = (gm if _is_finite(gm) else 0.0) + (wm if _is_finite(wm) else 0.0)
                    ax.plot(
                        [x[ci] + offsets[choice]],
                        [top],
                        marker="*",
                        markersize=7.5,
                        color="black",
                        linestyle="none",
                        zorder=5,
                    )

            ax.set_xticks(x)
            if row == n_rows - 1:
                ax.set_xticklabels(
                    [_channel_label(c) for c in channels], fontsize=7.5, rotation=25, ha="right"
                )
            else:
                ax.set_xticklabels([])
            ax.tick_params(axis="y", labelsize=7.5)
            ax.grid(axis="y", alpha=0.3, linewidth=0.5, zorder=0)
            if row == 0:
                ax.set_title(_family_label(family), fontsize=9.0)
            if col == 0:
                ax.set_ylabel(_FIG_METRIC_ROWS[row][1], fontsize=8.5)

    for row in range(n_rows):
        ceiling = row_ymax[row] * 1.12 if row_ymax[row] > 0.0 else 1.0
        for col in range(n_cols):
            axes[row][col].set_ylim(0.0, ceiling)
            if col > 0:
                axes[row][col].set_yticklabels([])

    # Figure-level legend (proxy artists; one legend for the whole grid).
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles: list[Any] = [
        Patch(
            facecolor=_FIG_CONTROLLER_COLORS[c],
            edgecolor="black",
            linewidth=0.4,
            label=_FIG_CONTROLLER_LABELS[c],
        )
        for c in _FIG_CONTROLLER_ORDER
    ]
    handles.append(
        Patch(
            facecolor="#bbbbbb",
            alpha=0.5,
            hatch="//",
            edgecolor="black",
            linewidth=0.3,
            label="RUE waste (stacked)",
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            marker="*",
            markersize=8,
            color="black",
            linestyle="none",
            label="ladder choice (per-stratum Pareto)",
        )
    )
    if _is_finite(tau):
        handles.append(
            Line2D(
                [],
                [],
                color="#444444",
                linestyle="--",
                linewidth=0.9,
                label=f"BLER target tau = {float(tau):g}",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        fontsize=7.8,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
    )
    traffic_tag = f", {traffic_profile}" if traffic_profile is not None else ""
    fig.suptitle(
        "Fig. 5 -- Hybrid ZT-LA ladder: defended controllers per stratum "
        f"({strength_value:g} dB, host baseline = {baseline_controller}"
        f"{traffic_tag}; oracle-mediated evidence)",
        fontsize=10.5,
        y=0.985,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = save_figure_canonically(fig, output_dir / stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": int(n_curves),
        "n_panels": int(n_rows * n_cols),
        "families": list(families),
        "channels": list(channels),
        "below_floor_strata": list(below_floor),
        "oracle_mediated": bool(meta.get("oracle_mediated", False)),
    }


# ---------------------------------------------------------------------------
# Table -- the ONE Section V table (Zero-Trust CSI Verifier)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierTableRow:
    """One ablation row of the Section V CSI Verifier table.

    ``far_by_family`` maps attack family -> (median, worst, n_cells)
    of the per-cell false-accept rate over every finite, sufficient
    stratified cell of that family (all seeds pooled as separate
    cells -- a distribution summary, never a pooled rate). ``frr`` and
    ``tail_miss`` follow the same (median, worst, n_cells) shape.
    """

    ablation: str
    far_by_family: dict[str, tuple[float, float, int]]
    frr: tuple[float, float, int]
    tail_miss: tuple[float, float, int]
    n_seeds: int
    oracle_mediated: bool


def _median_worst(values: Sequence[float]) -> tuple[float, float, int]:
    finite = sorted(v for v in values if _is_finite(v))
    if not finite:
        return float("nan"), float("nan"), 0
    n = len(finite)
    mid = n // 2
    median = finite[mid] if n % 2 else 0.5 * (finite[mid - 1] + finite[mid])
    return _round(median), _round(finite[-1]), n


def _scalar_ci_value(block: Any) -> float:
    """Extract a usable value from a Sprint-6.1 ScalarCI dict."""
    if not isinstance(block, Mapping) or block.get("insufficient_n"):
        return float("nan")
    value = block.get("value", float("nan"))
    return float(value) if _is_finite(value) else float("nan")


def _detection_seed_reports(
    detection_payload: Mapping[str, Any],
    *,
    ablation: str,
    split_kind: str,
) -> list[Mapping[str, Any]]:
    grid = detection_payload.get("detection_grid", {})
    ab = grid.get(ablation)
    if not isinstance(ab, Mapping):
        raise DefenseArtifactError(
            f"ablation {ablation!r} absent from detection_grid; present: {sorted(grid)!r}"
        )
    split = ab.get(split_kind)
    if not isinstance(split, Mapping) or not split:
        raise DefenseArtifactError(
            f"split kind {split_kind!r} absent for ablation {ablation!r}; "
            f"present: {sorted(k for k in ab)!r}"
        )
    return [split[k] for k in sorted(split) if isinstance(split[k], Mapping)]


def _cell_family(cell_key: str) -> str:
    for token in str(cell_key).split("|"):
        if token.startswith("attack_family="):
            return token.split("=", 1)[1]
    return "na"


def build_verifier_table_rows(
    detection_payload: Mapping[str, Any],
    *,
    split_kind: str = DEFAULT_SPLIT_KIND,
    ablations: Sequence[str] = _ABLATION_ORDER,
) -> list[VerifierTableRow]:
    """Build the CSI Verifier table rows from the Sprint-6.2 surface.

    For every ablation, pools the per-cell KPI VALUES across seeds and
    stratified cells (channel x family x strength x baseline x traffic)
    and reports the ``median (worst)`` of that distribution per attack
    family -- the stratified summary the manuscript Sec. VI table
    carries. Insufficient-n cells are skipped (they emitted ``nan`` +
    ``insufficient_n`` upstream), never imputed. Missing ablations are
    a hard error: the RQ2 ablation grid is the load-bearing claim.
    """
    rows: list[VerifierTableRow] = []
    for ablation in ablations:
        reports = _detection_seed_reports(
            detection_payload, ablation=ablation, split_kind=split_kind
        )
        far_values: dict[str, list[float]] = {}
        frr_values: list[float] = []
        tail_values: list[float] = []
        oracle = False
        for report in reports:
            oracle = oracle or bool(report.get("oracle_mediated", False))
            cells = report.get("cells", {})
            if not isinstance(cells, Mapping):
                continue
            for cell_key in sorted(cells):
                cell = cells[cell_key]
                if not isinstance(cell, Mapping):
                    continue
                family = _cell_family(cell_key)
                far = _scalar_ci_value(cell.get("false_accept_rate"))
                if family != "benign" and _is_finite(far):
                    far_values.setdefault(family, []).append(far)
                frr = _scalar_ci_value(cell.get("false_reject_rate"))
                if _is_finite(frr):
                    frr_values.append(frr)
                if family == "targeted_tail":
                    tail = _scalar_ci_value(cell.get("targeted_tail_miss_rate"))
                    if _is_finite(tail):
                        tail_values.append(tail)
        rows.append(
            VerifierTableRow(
                ablation=ablation,
                far_by_family={f: _median_worst(v) for f, v in sorted(far_values.items())},
                frr=_median_worst(frr_values),
                tail_miss=_median_worst(tail_values),
                n_seeds=len(reports),
                oracle_mediated=oracle,
            )
        )
    return rows


def _verifier_table_families(rows: Sequence[VerifierTableRow]) -> list[str]:
    seen: set[str] = set()
    for row in rows:
        seen.update(row.far_by_family)
    return _ordered(sorted(seen), _FAMILY_ORDER)


def _verifier_table_header_columns(families: Sequence[str]) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = [("ablation", "Evidence ablation")]
    headers.extend(
        (f"far_{family}", f"FAR {_family_label(family)} med (max)") for family in families
    )
    headers.append(("frr", "FRR med (max)"))
    headers.append(("tail_miss", "Tail-miss med (max)"))
    headers.append(("n_seeds", "Seeds"))
    return headers


def _mw_cell(triple: tuple[float, float, int]) -> str:
    median, worst, n = triple
    if n == 0:
        return "n/a"
    return f"{_fmt(median)} ({_fmt(worst)})"


def render_verifier_table(rows: Sequence[VerifierTableRow]) -> list[list[str]]:
    """Return the per-row string-cell matrix for the verifier table."""
    families = _verifier_table_families(rows)
    out: list[list[str]] = []
    for row in rows:
        cells = [_ABLATION_LABELS.get(row.ablation, row.ablation)]
        cells.extend(
            _mw_cell(row.far_by_family.get(family, (float("nan"), float("nan"), 0)))
            for family in families
        )
        cells.append(_mw_cell(row.frr))
        cells.append(_mw_cell(row.tail_miss))
        cells.append(str(int(row.n_seeds)))
        out.append(cells)
    return out


def emit_verifier_table(
    rows: Sequence[VerifierTableRow],
    *,
    output_dir: Path,
    split_kind: str = DEFAULT_SPLIT_KIND,
) -> Any:
    """Write ``table_4_zt_csi_verifier.{tex,csv,md}`` (three formats)."""
    from attacks.impact.tables import write_table_three_formats

    families = _verifier_table_families(rows)
    return write_table_three_formats(
        stem=TABLE_4_FILENAME_STEM,
        headers=_verifier_table_header_columns(families),
        rendered_rows=render_verifier_table(rows),
        output_dir=Path(output_dir),
        latex_caption=(
            "Zero-Trust CSI Verifier evidence-stream ablations at the frozen "
            "per-ablation theta_trust on the held-out "
            f"{split_kind} test partition. Each entry summarizes the "
            "stratified per-cell distribution (channel x attack family x "
            "strength x baseline controller x traffic profile; all seeds) as "
            "median (worst); no pooled accuracy is reported. FAR = tampered "
            "report granted authority; FRR = honest report rejected; "
            "tail-miss counted on event-window slots only. Channel-reference "
            "evidence is oracle-mediated on the v1 release."
        ),
        latex_label="tab:zt-csi-verifier",
    )


# ---------------------------------------------------------------------------
# Algorithm -- the ONE Section V algorithm float (PPO-ZT-LA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlgorithmParams:
    """Pinned constants rendered into the PPO-ZT-LA algorithm float.

    Defaults mirror ``configs/ppo/env.yaml`` + ``configs/ppo/
    reward_weights.yaml``; :func:`load_algorithm_params` reads the live
    YAMLs so the float can never drift from the shipped configuration
    (a unit test asserts the defaults match the repo configs).
    """

    delta_max_db: float = 4.0
    report_authority_max_db: float = 12.0
    authority_falloff_p: float = 1.0
    tau: float = 0.1
    window: int = 10


def load_algorithm_params(configs_root: Path) -> AlgorithmParams:
    """Read the algorithm constants from the pinned configs/ppo YAMLs."""
    import yaml

    configs_root = Path(configs_root)
    env_path = configs_root / "ppo" / "env.yaml"
    reward_path = configs_root / "ppo" / "reward_weights.yaml"
    for p in (env_path, reward_path):
        if not p.is_file():
            raise DefenseArtifactError(
                f"config not found: {p}\n  Pass --configs-root at the repo configs/ directory."
            )
    env_cfg = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}
    reward_cfg = yaml.safe_load(reward_path.read_text(encoding="utf-8")) or {}
    action = env_cfg.get("action", {}) if isinstance(env_cfg, dict) else {}
    reward = reward_cfg.get("reward", {}) if isinstance(reward_cfg, dict) else {}
    defaults = AlgorithmParams()
    return AlgorithmParams(
        delta_max_db=float(action.get("delta_max_db", defaults.delta_max_db)),
        report_authority_max_db=float(
            action.get("report_authority_max_db", defaults.report_authority_max_db)
        ),
        authority_falloff_p=float(action.get("authority_falloff_p", defaults.authority_falloff_p)),
        tau=float(reward.get("tau", defaults.tau)),
        window=int(reward.get("window", defaults.window)),
    )


def emit_ppo_zt_la_algorithm(
    output_dir: Path,
    *,
    params: AlgorithmParams | None = None,
) -> Path:
    """Write the PPO-ZT-LA LaTeX algorithm float (the ONE algorithm).

    Uses the standard ``algorithm`` + ``algorithmic`` environments
    (``\\usepackage{algorithm,algpseudocode}``). The pseudocode is the
    manuscript Sec. III controller verbatim: verifier gate, authority
    bounding, bounded LUT-preserving residual, and the PPO-Lagrangian
    dual cadence (duals move once per iteration, LOLLA Alg. 1 cadence).
    """
    p = params if params is not None else AlgorithmParams()
    lines = [
        "% Sprint 8.4 -- PPO-ZT-LA algorithm float (generated; do not hand-edit).",
        "% Requires: \\usepackage{algorithm} \\usepackage{algpseudocode}",
        "\\begin{algorithm}[t]",
        "\\caption{PPO-ZT-LA: Zero-Trust bounded-residual link adaptation}",
        "\\label{alg:ppo-zt-la}",
        "\\begin{algorithmic}[1]",
        (
            "\\Require frozen verifier $V_{\\phi}$; calibrated trust threshold "
            "$\\theta_{\\mathrm{trust}}$; SINR-to-MCS LUT; authority budgets "
            f"$\\delta_{{\\max}} = {p.delta_max_db:g}$\\,dB, "
            f"$b_{{\\max}} = {p.report_authority_max_db:g}$\\,dB, falloff "
            f"$p = {p.authority_falloff_p:g}$; BLER target "
            f"$\\tau = {p.tau:g}$; window $w = {p.window:d}$"
        ),
        "\\Statex \\textbf{Per-slot inference} (O-DU dApp; no UE instrumentation):",
        (
            "\\State $z_t \\gets V_{\\phi}(\\hat{x}_t, x^{\\mathrm{gNB}}_t, h_t, o_t)$"
            " \\Comment{trust score; higher = lower trust}"
        ),
        "\\If{$z_t < \\theta_{\\mathrm{trust}}$}",
        ("  \\State apply nominal OLLA/SALAD action \\Comment{DEF-G2: bit-exact passthrough}"),
        "\\Else",
        (
            "  \\State $b(z_t) \\gets b_{\\max}\\,(1 - z_t)^{p}$"
            " \\Comment{monotone nonincreasing authority}"
        ),
        (
            "  \\State $\\hat{\\gamma}^{\\mathrm{auth}}_t \\gets "
            "\\hat{\\gamma}^{\\mathrm{gNB}}_t + \\mathrm{clip}("
            "\\hat{\\gamma}^{\\mathrm{rep}}_t - \\hat{\\gamma}^{\\mathrm{gNB}}_t,"
            " -b(z_t), +b(z_t))$"
        ),
        (
            "  \\State $(\\delta^{\\mathrm{ZT}}_t, r^{\\max}_t, b^{\\mathrm{probe}}_t,"
            " b^{\\mathrm{hold}}_t) \\gets \\pi_{\\theta}(O_t)$,\\ "
            "$\\delta^{\\mathrm{ZT}}_t \\in [-\\delta_{\\downarrow}(z_t),"
            " +\\delta_{\\uparrow}(z_t)] \\subseteq [-\\delta_{\\max},"
            " +\\delta_{\\max}]$"
        ),
        (
            "  \\State $u^{\\mathrm{ZT}}_t \\gets \\mathrm{LUT}("
            "\\hat{\\gamma}^{\\mathrm{auth}}_t + \\delta^{\\mathrm{ZT}}_t)$;\\ "
            "$r^{\\mathrm{ZT}}_t \\le \\min(r^{\\mathrm{nom}}_t, r^{\\max}_t)$"
            " \\Comment{LUT-preserving; never a raw MCS}"
        ),
        "\\EndIf",
        "\\Statex \\textbf{Training} (offline PPO-Lagrangian; verifier frozen):",
        "\\For{iteration $k = 0, 1, \\ldots$}",
        "  \\State collect rollout batch through the frozen-release replay env",
        (
            "  \\State $r^{\\mathrm{ZT}}_t \\gets \\mathrm{RUE}^{\\mathrm{good}}_t"
            " - \\alpha_w \\mathrm{RUE}^{\\mathrm{waste}}_t"
            " - \\lambda_b[\\widehat{\\mathrm{BLER}}_t - \\tau]_{+}"
            " - \\lambda_u \\mathbf{1}\\{\\mathrm{URLLCFail}_t\\}"
            " - \\lambda_f \\mathbf{1}\\{\\mathrm{FalseReject}_t\\}"
            " - \\lambda_o V^{u,r}_{t-w:t}"
            " - \\alpha_c C(a^{\\mathrm{ZT}}_t)$"
        ),
        "  \\State update $\\pi_{\\theta}$ with the clipped PPO surrogate (GAE advantages)",
        (
            "  \\State $\\lambda_i \\gets \\mathrm{clip}(\\lambda_i + \\eta_i"
            " (\\hat{J}_i - \\epsilon_i), 0, \\lambda_{\\max})$ for "
            "$i \\in \\{b, u, f, o\\}$ \\Comment{duals move once per iteration}"
        ),
        "\\EndFor",
        "\\end{algorithmic}",
        "\\end{algorithm}",
    ]
    return _write_ascii(Path(output_dir) / ALGORITHM_PPO_ZT_LA_FILENAME, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# defense_metrics.json -- the DEF-G5 claim-anchor surface
# ---------------------------------------------------------------------------


def _channel_family_verdicts(
    cells: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Roll cell verdicts up to (channel, attack_family) strata.

    A stratum's verdict is well defined only when every underlying cell
    (across baseline controllers / strengths / traffic profiles) agrees;
    disagreeing strata are counted ``mixed`` -- surfaced, never averaged
    (the Sec. 9.4 rule applied to verdicts). Benign strata are excluded.
    A stratum is DEF-G2 passthrough only when every cell in it is.
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for cell_key in sorted(cells):
        cell = cells[cell_key]
        stratum = _stratum_of(cell)
        family = stratum.get("attack_family", "na")
        if family == "benign":
            continue
        groups.setdefault((stratum.get("channel", "na"), family), []).append(cell)

    counts = {VERDICT_PPO: 0, VERDICT_GUARD: 0, VERDICT_TIE: 0, VERDICT_NA: 0, VERDICT_MIXED: 0}
    n_passthrough = 0
    per_stratum: dict[str, str] = {}
    for (channel, family), members in sorted(groups.items()):
        verdicts = {str(m.get("ladder_verdict", {}).get("verdict", VERDICT_NA)) for m in members}
        verdict = verdicts.pop() if len(verdicts) == 1 else VERDICT_MIXED
        counts[verdict] = counts.get(verdict, 0) + 1
        if all(bool(m.get("ladder_verdict", {}).get("def_g2_passthrough")) for m in members):
            n_passthrough += 1
        per_stratum[f"{channel}|{family}"] = verdict
    return {
        "n_strata": len(groups),
        "ppo_dominant": counts[VERDICT_PPO],
        "hard_guard_dominant": counts[VERDICT_GUARD],
        "tie": counts[VERDICT_TIE],
        "na": counts[VERDICT_NA],
        "mixed": counts[VERDICT_MIXED],
        "n_def_g2_passthrough_strata": n_passthrough,
        "per_stratum": per_stratum,
        "note": (
            "Cell verdicts rolled up to channel x attack_family strata; a "
            "stratum whose cells disagree is counted 'mixed', never averaged."
        ),
    }


def _absolute_mean(cell: Mapping[str, Any], controller: str, metric: str) -> float:
    block = cell.get("absolute", {}).get(controller, {}).get(metric)
    if not isinstance(block, Mapping):
        return float("nan")
    value = block.get("mean", float("nan"))
    return float(value) if _is_finite(value) else float("nan")


def _ppo_goodput_recovery(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    deltas: list[float] = []
    for cell_key in sorted(cells):
        cell = cells[cell_key]
        verdict = cell.get("ladder_verdict", {})
        if str(verdict.get("verdict")) != VERDICT_PPO:
            continue
        ppo = _absolute_mean(cell, PPO_CONTROLLER, "rue_good")
        guard = _absolute_mean(cell, HARD_GUARD_CONTROLLER, "rue_good")
        if _is_finite(ppo) and _is_finite(guard):
            deltas.append(ppo - guard)
    if not deltas:
        return {"min": float("nan"), "max": float("nan"), "n_cells": 0}
    return {
        "min": _round(min(deltas)),
        "max": _round(max(deltas)),
        "n_cells": len(deltas),
        "note": (
            "RUEgood(full_ppo_zt_la) - RUEgood(hard_guard) mean, per "
            "ppo_dominant cell; the 'recovers goodput above the quarantine "
            "ceiling' range (OFFLINE_DEFENSE.md Sec. 12)."
        ),
    }


def _hard_guard_bler_ceiling(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    values: list[float] = []
    for cell_key in sorted(cells):
        v = _absolute_mean(cells[cell_key], HARD_GUARD_CONTROLLER, "empirical_bler")
        if _is_finite(v):
            values.append(v)
    if not values:
        return {"min": float("nan"), "max": float("nan"), "n_cells": 0}
    return {"min": _round(min(values)), "max": _round(max(values)), "n_cells": len(values)}


def _notable_rue_reduction_signatures(
    cells: Mapping[str, Mapping[str, Any]],
    *,
    cap: int = 8,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for cell_key in sorted(cells):
        cell = cells[cell_key]
        verdict = cell.get("ladder_verdict", {})
        choice = str(verdict.get("ladder_choice", VERDICT_NA))
        contrast = cell.get("contrasts", {}).get(choice, {})
        block = contrast.get("rue_waste_reduction")
        if not isinstance(block, Mapping):
            continue
        mean = block.get("mean", float("nan"))
        if not _is_finite(mean):
            continue
        stratum = _stratum_of(cell)
        entries.append(
            {
                "cell_key": cell_key,
                "channel": stratum.get("channel", "na"),
                "attack_family": stratum.get("attack_family", "na"),
                "baseline_controller": stratum.get("baseline_controller", "na"),
                "controller": choice,
                "rue_waste_reduction_mean": _round(float(mean)),
                "ci_lower": _round(float(block.get("ci_lower", float("nan")))),
                "ci_upper": _round(float(block.get("ci_upper", float("nan")))),
                "oracle_mediated": bool(cell.get("oracle_mediated", False)),
            }
        )
    entries.sort(key=lambda e: (-e["rue_waste_reduction_mean"], e["cell_key"]))
    return entries[:cap]


def _verifier_summary(
    detection_payload: Mapping[str, Any],
    *,
    ablation: str = "full_fusion",
    split_kind: str = DEFAULT_SPLIT_KIND,
) -> dict[str, Any]:
    reports = _detection_seed_reports(detection_payload, ablation=ablation, split_kind=split_kind)
    far_values: list[float] = []
    frr_values: list[float] = []
    tail_values: list[float] = []
    thetas: list[float] = []
    oracle = False
    for report in reports:
        oracle = oracle or bool(report.get("oracle_mediated", False))
        theta = report.get("frozen_theta_trust")
        if _is_finite(theta):
            thetas.append(float(theta))
        cells = report.get("cells", {})
        if not isinstance(cells, Mapping):
            continue
        for cell_key in sorted(cells):
            cell = cells[cell_key]
            if not isinstance(cell, Mapping):
                continue
            family = _cell_family(cell_key)
            far = _scalar_ci_value(cell.get("false_accept_rate"))
            if family != "benign" and _is_finite(far):
                far_values.append(far)
            frr = _scalar_ci_value(cell.get("false_reject_rate"))
            if _is_finite(frr):
                frr_values.append(frr)
            if family == "targeted_tail":
                tail = _scalar_ci_value(cell.get("targeted_tail_miss_rate"))
                if _is_finite(tail):
                    tail_values.append(tail)
    far_med, far_worst, far_n = _median_worst(far_values)
    frr_med, frr_worst, frr_n = _median_worst(frr_values)
    tail_med, tail_worst, tail_n = _median_worst(tail_values)
    theta_med, _theta_worst, theta_n = _median_worst(thetas)
    return {
        "verifier_false_accept": {"median": far_med, "worst": far_worst, "n_cells": far_n},
        "verifier_false_reject": {"median": frr_med, "worst": frr_worst, "n_cells": frr_n},
        "verifier_targeted_tail_miss": {
            "median": tail_med,
            "worst": tail_worst,
            "n_cells": tail_n,
        },
        "verifier_operating_point": {
            "ablation": ablation,
            "split_kind": split_kind,
            "theta_trust_median": theta_med,
            "n_seeds": theta_n,
            "oracle_mediated": oracle,
        },
    }


def _timing_summary(timing_payload: Mapping[str, Any]) -> dict[str, Any]:
    envelope = timing_payload.get("compute_envelope", {})
    disclaimers = timing_payload.get("disclaimers", [])
    out: dict[str, Any] = {
        "n_disclaimers": len(disclaimers),
        "unit": "microseconds",
        "note": (
            "Compute envelope ONLY (per-stage forward latency on the eval "
            "host); NOT wall-clock slot fidelity. Live timing is deferred to "
            "Foresight/ACAR; online reference: LOLLA arXiv:2606.23110 Table IV."
        ),
    }
    for stage in ("feature_extraction", "verifier", "policy"):
        report = envelope.get(stage, {})
        summary = report.get("per_slot") or report.get("per_slot_amortized") or {}
        p50 = summary.get("p50", float("nan"))
        p99 = summary.get("p99", float("nan"))
        out[f"{stage}_p50_us"] = _round(float(p50)) if _is_finite(p50) else float("nan")
        out[f"{stage}_p99_us"] = _round(float(p99)) if _is_finite(p99) else float("nan")
        out[f"{stage}_oracle_mediated"] = bool(report.get("oracle_mediated", False))
    return out


def build_defense_metrics(
    *,
    rue_payload: Mapping[str, Any],
    detection_payload: Mapping[str, Any],
    timing_payload: Mapping[str, Any],
    split_kind: str = DEFAULT_SPLIT_KIND,
) -> dict[str, Any]:
    """Assemble ``defense_metrics.json`` (the DEF-G5 claim-anchor dict).

    Every Section V defense sentence binds to a dotted path in this
    dict via the ``defense_claims:`` block of
    ``configs/paper/claim_anchor_map.yaml``; the inverse-coverage rule
    (no dead values) requires every ``headline_defense_findings`` key to
    be referenced by at least one claim (unit-tested now; gated by
    DEF-G5 in Sprint 8.5).
    """
    cells = rue_payload.get("cells", {})
    meta = rue_payload.get("meta", {})
    ladder_by_cell = dict(rue_payload.get("ladder_summary", {}))

    headline: dict[str, Any] = {
        "hybrid_ladder_verdicts_by_cell": ladder_by_cell,
        "hybrid_ladder_verdicts_by_channel_family": _channel_family_verdicts(cells),
        "ppo_goodput_recovery_over_hard_guard": _ppo_goodput_recovery(cells),
        "hard_guard_bler_ceiling": _hard_guard_bler_ceiling(cells),
        "compute_envelope_per_slot": _timing_summary(timing_payload),
        "oracle_mediation": {
            "oracle_mediated": bool(meta.get("oracle_mediated", True)),
            "evidence_source": "oracle_sinr_true",
            "note": (
                "v1 verifier evidence stands in for SRS/DMRS-derived gNB "
                "estimates; the Foresight/ACAR online run diffs against every "
                "oracle_mediated: true field."
            ),
        },
    }
    headline.update(_verifier_summary(detection_payload, split_kind=split_kind))

    return {
        "schema_version": DEFENSE_SCHEMA_VERSION,
        "phase": 8,
        "sprint": "8.4",
        "task": "section_v_defense_artifacts",
        "dataset_short_sha": str(meta.get("dataset_short_sha", "57942482e4f4")),
        "objective": list(meta.get("objective", [])),
        "theta_trust": meta.get("theta_trust"),
        "tau": meta.get("tau"),
        "scope_note": DEFENSE_SCOPE_NOTE,
        "headline_defense_findings": headline,
        "notable_rue_reduction_signatures": _notable_rue_reduction_signatures(cells),
    }


def write_defense_metrics(defense_metrics: Mapping[str, Any], *, output_dir: Path) -> Path:
    """Byte-stable write of ``defense_metrics.json``."""
    return _write_json(Path(output_dir) / DEFENSE_METRICS_FILENAME, defense_metrics)


# ---------------------------------------------------------------------------
# Body snippets (non-float .tex; Section V prose material)
# ---------------------------------------------------------------------------


def _tex_snippet(title: str, body_lines: Sequence[str]) -> str:
    lines = [
        f"% Sprint 8.4 body snippet -- {title}.",
        "% Prose material for Section V; NOT a float (the Phase-8 float",
        "% budget is one figure + one table + one algorithm). Generated from",
        "% defense_metrics.json; do not hand-edit -- numbers here and the",
        "% DEF-G5 claim anchors share one source of truth.",
        *body_lines,
    ]
    return "\n".join(lines) + "\n"


def emit_defense_body_snippets(
    defense_metrics: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the three Section V body-paragraph .tex snippets.

    * ``defense_ladder_summary.tex`` -- RQ3/RQ4 hybrid-ladder counts +
      goodput-recovery and BLER-ceiling ranges.
    * ``defense_detection_summary.tex`` -- RQ2 verifier operating point.
    * ``defense_compute_envelope.tex`` -- RQ5 compute envelope with the
      compute-envelope-only framing.
    """
    output_dir = Path(output_dir)
    headline = defense_metrics.get("headline_defense_findings", {})
    cf = headline.get("hybrid_ladder_verdicts_by_channel_family", {})
    rec = headline.get("ppo_goodput_recovery_over_hard_guard", {})
    ceil = headline.get("hard_guard_bler_ceiling", {})
    far = headline.get("verifier_false_accept", {})
    frr = headline.get("verifier_false_reject", {})
    tail = headline.get("verifier_targeted_tail_miss", {})
    op = headline.get("verifier_operating_point", {})
    env = headline.get("compute_envelope_per_slot", {})

    ladder = _tex_snippet(
        "hybrid ZT-LA ladder (RQ3/RQ4)",
        [
            (
                "Across the "
                f"{int(cf.get('n_strata', 0))} attacked channel"
                "$\\times$family strata, the per-stratum Pareto verdict on "
                "(BLER, p99 URLLC deadline miss, RUE$^{\\mathrm{good}}$) selects "
                f"the learned residual in {int(cf.get('ppo_dominant', 0))} strata, "
                f"the verifier-gated hard guard in "
                f"{int(cf.get('hard_guard_dominant', 0))} strata, and ties "
                f"(deferring to quarantine) in {int(cf.get('tie', 0))} strata "
                f"({int(cf.get('n_def_g2_passthrough_strata', 0))} of which are "
                "bit-exact DEF-G2 passthrough)."
            ),
            (
                "Where the residual dominates, it recovers "
                f"{_fmt(rec.get('min', float('nan')), 2)}--"
                f"{_fmt(rec.get('max', float('nan')), 2)}"
                " RUE$^{\\mathrm{good}}$ "
                "above the quarantine ceiling at equal or better BLER; the hard "
                "guard holds empirical BLER to "
                f"{_fmt(ceil.get('min', float('nan')), 2)}--"
                f"{_fmt(ceil.get('max', float('nan')), 2)} across every stratum. "
                "No metric is averaged across strata; the defended leg in each "
                "cell is the non-dominated rung."
            ),
        ],
    )
    detection = _tex_snippet(
        "Zero-Trust CSI Verifier operating point (RQ2)",
        [
            (
                "At the frozen per-ablation trust threshold "
                f"($\\theta_{{\\mathrm{{trust}}}} \\approx "
                f"{_fmt(op.get('theta_trust_median', float('nan')), 2)}$, "
                f"{op.get('ablation', 'full_fusion')}, held-out "
                f"{op.get('split_kind', DEFAULT_SPLIT_KIND)} partition), the stratified "
                "per-cell false-accept rate has median "
                f"{_fmt(far.get('median', float('nan')))} (worst cell "
                f"{_fmt(far.get('worst', float('nan')))}, "
                f"n={int(far.get('n_cells', 0))}); the false-reject median is "
                f"{_fmt(frr.get('median', float('nan')))} (worst "
                f"{_fmt(frr.get('worst', float('nan')))}), and the targeted-tail "
                f"miss rate, counted on event-window slots only, has median "
                f"{_fmt(tail.get('median', float('nan')))} (worst "
                f"{_fmt(tail.get('worst', float('nan')))}). Channel-reference "
                "evidence is oracle-mediated on the v1 release."
            ),
        ],
    )
    envelope = _tex_snippet(
        "ZT-LA compute envelope (RQ5)",
        [
            (
                "On the eval host, the per-slot forward-compute envelope is "
                f"{_fmt(env.get('feature_extraction_p50_us', float('nan')), 1)}\\,"
                "$\\mu$s median (p99 "
                f"{_fmt(env.get('feature_extraction_p99_us', float('nan')), 1)}\\,"
                "$\\mu$s) for feature extraction, "
                f"{_fmt(env.get('verifier_p50_us', float('nan')), 1)}\\,$\\mu$s "
                f"(p99 {_fmt(env.get('verifier_p99_us', float('nan')), 1)}\\,"
                "$\\mu$s) for the verifier forward, and "
                f"{_fmt(env.get('policy_p50_us', float('nan')), 1)}\\,$\\mu$s "
                f"(p99 {_fmt(env.get('policy_p99_us', float('nan')), 1)}\\,"
                "$\\mu$s) for the policy actor."
            ),
            (
                "This is a compute envelope only -- the offline harness has no "
                "instrumented slot execution, so no wall-clock slot-timing claim "
                "is made; the sub-500\\,$\\mu$s closed-loop slot budget is the "
                "online tier, demonstrated by LOLLA on ACAR "
                "(arXiv:2606.23110, Table~IV)."
            ),
        ],
    )

    paths = {
        "defense_ladder_summary": _write_ascii(output_dir / "defense_ladder_summary.tex", ladder),
        "defense_detection_summary": _write_ascii(
            output_dir / "defense_detection_summary.tex", detection
        ),
        "defense_compute_envelope": _write_ascii(
            output_dir / "defense_compute_envelope.tex", envelope
        ),
    }
    return paths
